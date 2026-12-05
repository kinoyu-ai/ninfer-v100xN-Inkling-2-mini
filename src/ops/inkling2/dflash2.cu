#include "ninfer/ops/inkling2.h"

#include "core/device.h"

#include <cub/block/block_radix_sort.cuh>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kHeadDim         = 128;
constexpr int kTopK            = 16;
constexpr int kTopkThreads     = 256;
constexpr int kTopkItems       = 8;
constexpr int kTopkTile        = kTopkThreads * kTopkItems; // 2048
constexpr std::uint64_t kEmptyTopkPkt = 0xFFFFFFFFFFFFFFFFULL;

using TopkPartSort   = cub::BlockRadixSort<std::uint64_t, kTopkThreads, kTopkItems>;
using TopkFinishSort = cub::BlockRadixSort<std::uint64_t, kTopkThreads, kTopK>;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float smem[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v              = warp_sum(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) { smem[0] = v; }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* p, float (&out)[8]) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p));
    const auto* b   = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(b[j]);
        out[2 * j]     = f.x;
        out[2 * j + 1] = f.y;
    }
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* p, const float (&v)[8]) {
    uint4 out;
    auto* dst = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) { dst[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]); }
    *reinterpret_cast<uint4*>(p) = out;
}

__device__ __forceinline__ void st_global_cg_u64(std::uint64_t* dst, std::uint64_t v) {
    const unsigned long long u = static_cast<unsigned long long>(v);
    asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(dst), "l"(u) : "memory");
}

__device__ __forceinline__ std::uint64_t ld_volatile_global_u64(const std::uint64_t* src) {
    unsigned long long u;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(u) : "l"(src) : "memory");
    return static_cast<std::uint64_t>(u);
}

__device__ __forceinline__ std::uint64_t shfl_xor_u64(std::uint64_t v, int mask) {
    return static_cast<std::uint64_t>(
        __shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned long long>(v), mask));
}

// Encodes (value, global_id) so descending uint64 order prefers larger float value and, on ties,
// smaller global_id. NaN is mapped to -inf so upper 32 bits never reach 0xFFFFFFFF (packet sentinel).
__device__ __forceinline__ std::uint64_t logit_key(float value, int id) {
    if (value != value) { value = -std::numeric_limits<float>::infinity(); }
    const std::uint32_t raw     = __float_as_uint(value);
    const std::uint32_t ordered = (raw & 0x80000000u) ? ~raw : (raw ^ 0x80000000u);
    return (static_cast<std::uint64_t>(ordered) << 32) | static_cast<std::uint32_t>(~id);
}

__device__ __forceinline__ float key_value(std::uint64_t key) {
    const std::uint32_t ordered = static_cast<std::uint32_t>(key >> 32);
    const std::uint32_t raw     = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(raw);
}

__device__ __forceinline__ int key_id(std::uint64_t key) {
    return static_cast<int>(~static_cast<std::uint32_t>(key));
}

// Per-head RMSNorm + NeoX RoPE (split half: x[0..63], x[64..127]), 64 threads per head.
__device__ __forceinline__ void apply_head_rmsnorm_neox_rope(const __nv_bfloat16* src,
                                                             const __nv_bfloat16* norm_w,
                                                             __nv_bfloat16* dst, int pos,
                                                             float rope_theta, float eps) {
    const int d    = threadIdx.x & 63;
    const float x0 = __bfloat162float(src[d]);
    const float x1 = __bfloat162float(src[d + 64]);

    float sq = x0 * x0 + x1 * x1;
    __shared__ float s_sq[4];
    const int half_warp_id = threadIdx.x >> 6;
    const int warp_in_head = (threadIdx.x >> 5) & 1;
    sq                     = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) { s_sq[half_warp_id * 2 + warp_in_head] = sq; }
    __syncthreads();
    const float total_sq = s_sq[half_warp_id * 2] + s_sq[half_warp_id * 2 + 1];
    const float inv_rms  = rsqrtf(total_sq / static_cast<float>(kHeadDim) + eps);

    // Match BF16 norm output before RoPE
    const float n0 = __bfloat162float(
        __float2bfloat16_rn(x0 * inv_rms * __bfloat162float(__ldg(norm_w + d))));
    const float n1 = __bfloat162float(
        __float2bfloat16_rn(x1 * inv_rms * __bfloat162float(__ldg(norm_w + d + 64))));

    const float inv_freq = powf(rope_theta, -static_cast<float>(d) / 64.0f);
    const float angle    = static_cast<float>(pos) * inv_freq;
    float s, c;
    __sincosf(angle, &s, &c);
    dst[d]      = __float2bfloat16_rn(n0 * c - n1 * s);
    dst[d + 64] = __float2bfloat16_rn(n1 * c + n0 * s);
}

__device__ __forceinline__ __nv_bfloat16* ring_kv_slot_ptr(const Inkling2KvTarget& kv, bool is_v,
                                                           int lane, int kv_head, int num_kv_heads,
                                                           int pos) {
    const int slot = pos % kv.ring_cap;
    auto* base     = static_cast<__nv_bfloat16*>(is_v ? kv.ring_v : kv.ring_k);
    const std::int64_t idx =
        ((static_cast<std::int64_t>(lane) * kv.ring_cap + slot) * num_kv_heads + kv_head) *
        kHeadDim;
    return base + idx;
}

// ---------------------------------------------------------------------------
// 1. Gather [4 * H, count] from target_caps [H, 4, max_T]
// ---------------------------------------------------------------------------

__global__ void dflash_gather_caps_u4_kernel(const __nv_bfloat16* __restrict__ target_caps,
                                             const std::int32_t* __restrict__ src_indices,
                                             __nv_bfloat16* __restrict__ flat_out, int row_u4,
                                             int count) {
    const int i = blockIdx.x;
    if (i >= count) { return; }
    const int src_t = (src_indices != nullptr) ? src_indices[i] : i;
    const auto* src = reinterpret_cast<const uint4*>(target_caps) +
                      static_cast<std::int64_t>(src_t) * row_u4;
    auto* dst = reinterpret_cast<uint4*>(flat_out) + static_cast<std::int64_t>(i) * row_u4;
    for (int u = threadIdx.x; u < row_u4; u += blockDim.x) { dst[u] = __ldg(src + u); }
}

__global__ void dflash_gather_caps_generic_kernel(const __nv_bfloat16* __restrict__ target_caps,
                                                  const std::int32_t* __restrict__ src_indices,
                                                  __nv_bfloat16* __restrict__ flat_out,
                                                  int row_elems, int count) {
    const int i = blockIdx.x;
    if (i >= count) { return; }
    const int src_t         = (src_indices != nullptr) ? src_indices[i] : i;
    const __nv_bfloat16* s  = target_caps + static_cast<std::int64_t>(src_t) * row_elems;
    __nv_bfloat16* d        = flat_out + static_cast<std::int64_t>(i) * row_elems;
    for (int e = threadIdx.x; e < row_elems; e += blockDim.x) { d[e] = __ldg(s + e); }
}

// ---------------------------------------------------------------------------
// 2. Batched 5-layer context KV K-norm + NeoX RoPE + cyclic SWA-2048 write
// ---------------------------------------------------------------------------

struct DFlashCtxKv5Pack {
    const __nv_bfloat16* kv_ctx[5];
    const __nv_bfloat16* k_norm[5];
    Inkling2KvTarget kv[5];
};

__global__ void dflash_ctx_kv_write_5_kernel(DFlashCtxKv5Pack pack,
                                             const std::int32_t* __restrict__ positions,
                                             const std::int32_t* __restrict__ lane_ids,
                                             int num_kv_heads, float rope_theta, float eps) {
    const int h       = blockIdx.x;
    const int t       = blockIdx.y;
    const int li      = blockIdx.z; // 0..4
    const int d       = threadIdx.x; // 0..63
    const int kv_dim  = num_kv_heads * kHeadDim;
    const int lane_id = (lane_ids != nullptr) ? lane_ids[t] : 0;
    const int pos     = positions[t];

    const __nv_bfloat16* kv_ctx   = pack.kv_ctx[li];
    const __nv_bfloat16* k_norm_w = pack.k_norm[li];
    const Inkling2KvTarget& kv    = pack.kv[li];

    const __nv_bfloat16* k_src = kv_ctx + static_cast<std::int64_t>(t) * (2 * kv_dim) + h * kHeadDim;
    const __nv_bfloat16* v_src = k_src + kv_dim;

    __nv_bfloat16* k_dst = ring_kv_slot_ptr(kv, false, lane_id, h, num_kv_heads, pos);
    __nv_bfloat16* v_dst = ring_kv_slot_ptr(kv, true, lane_id, h, num_kv_heads, pos);

    apply_head_rmsnorm_neox_rope(k_src, k_norm_w, k_dst, pos, rope_theta, eps);
    v_dst[d]      = v_src[d];
    v_dst[d + 64] = v_src[d + 64];
}

// ---------------------------------------------------------------------------
// 3. 2-Tap Dynamic Grouped Convolution (group_size=16, kernel_size=2)
// ---------------------------------------------------------------------------

// Vectorized BF16x8 path for H % 16 == 0 (e.g. H=2304 -> 288 threads/block, 1 block per token).
// All 8 channels of thread `tid` share the EXACT same group `g = tid >> 1`!
__global__ void dflash2_conv_vec8_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ dyn,
                                         const __nv_bfloat16* __restrict__ base,
                                         const __nv_bfloat16* __restrict__ residual_add,
                                         __nv_bfloat16* __restrict__ out, int hidden,
                                         int block_size, int side, int total_tokens) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int c0  = tid * 8;
    if (tok >= total_tokens || c0 >= hidden) { return; }

    const int t_in_blk = tok % block_size;
    const int groups   = hidden >> 4; // H / 16
    const int g        = tid >> 1;    // c0 / 16 (shared across all 8 channels)

    const std::int64_t dyn_tok_base = static_cast<std::int64_t>(tok) * (groups * 4) +
                                      static_cast<std::int64_t>(side) * (groups * 2);
    const float dyn0 = __bfloat162float(__ldg(dyn + dyn_tok_base + g));

    const __nv_bfloat16* base_side = base + static_cast<std::int64_t>(side) * (2 * hidden);
    float b0[8], x0[8];
    load_bf16x8(base_side + c0, b0);
    load_bf16x8(x + static_cast<std::int64_t>(tok) * hidden + c0, x0);

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { acc[j] = (b0[j] + dyn0) * x0[j]; }

    if (t_in_blk > 0) {
        const float dyn1 = __bfloat162float(__ldg(dyn + dyn_tok_base + groups + g));
        float b1[8], x1[8];
        load_bf16x8(base_side + hidden + c0, b1);
        load_bf16x8(x + static_cast<std::int64_t>(tok - 1) * hidden + c0, x1);
#pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j] = fmaf(b1[j] + dyn1, x1[j], acc[j]); }
    }

    if (residual_add != nullptr) {
        float r[8];
        load_bf16x8(residual_add + static_cast<std::int64_t>(tok) * hidden + c0, r);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float conv_bf16 = __bfloat162float(__float2bfloat16_rn(acc[j]));
            acc[j]                = conv_bf16 + r[j];
        }
    }

    store_bf16x8(out + static_cast<std::int64_t>(tok) * hidden + c0, acc);
}

__global__ void dflash2_conv_generic_kernel(const __nv_bfloat16* __restrict__ x,
                                            const __nv_bfloat16* __restrict__ dyn,
                                            const __nv_bfloat16* __restrict__ base,
                                            const __nv_bfloat16* __restrict__ residual_add,
                                            __nv_bfloat16* __restrict__ out, int hidden,
                                            int block_size, int side, int total_tokens) {
    const int c   = blockIdx.x * blockDim.x + threadIdx.x;
    const int tok = blockIdx.y;
    if (c >= hidden || tok >= total_tokens) { return; }

    const int t_in_blk = tok % block_size;
    const int groups   = hidden >> 4;
    const int g        = c >> 4;

    const std::int64_t dyn_tok_base = static_cast<std::int64_t>(tok) * (groups * 4) +
                                      static_cast<std::int64_t>(side) * (groups * 2);
    const __nv_bfloat16* base_side = base + static_cast<std::int64_t>(side) * (2 * hidden);

    const float c0 = __bfloat162float(__ldg(base_side + c)) +
                     __bfloat162float(__ldg(dyn + dyn_tok_base + g));
    float acc = c0 * __bfloat162float(__ldg(x + static_cast<std::int64_t>(tok) * hidden + c));
    if (t_in_blk > 0) {
        const float c1 = __bfloat162float(__ldg(base_side + hidden + c)) +
                         __bfloat162float(__ldg(dyn + dyn_tok_base + groups + g));
        acc = fmaf(c1,
                   __bfloat162float(__ldg(x + static_cast<std::int64_t>(tok - 1) * hidden + c)),
                   acc);
    }

    if (residual_add != nullptr) {
        const float conv_bf16 = __bfloat162float(__float2bfloat16_rn(acc));
        const float r =
            __bfloat162float(__ldg(residual_add + static_cast<std::int64_t>(tok) * hidden + c));
        acc = conv_bf16 + r;
    }
    out[static_cast<std::int64_t>(tok) * hidden + c] = __float2bfloat16_rn(acc);
}

// ---------------------------------------------------------------------------
// 4. Split-source Block Q/K RMSNorm + NeoX RoPE + V copy
// ---------------------------------------------------------------------------

__global__ void dflash_block_qkv_rope_kernel(const __nv_bfloat16* __restrict__ q_raw,
                                             const __nv_bfloat16* __restrict__ kv_raw,
                                             const __nv_bfloat16* __restrict__ q_norm_w,
                                             const __nv_bfloat16* __restrict__ k_norm_w,
                                             const std::int32_t* __restrict__ positions,
                                             int num_q_heads, int num_kv_heads, float rope_theta,
                                             float eps, __nv_bfloat16* __restrict__ q_out,
                                             __nv_bfloat16* __restrict__ k_out,
                                             __nv_bfloat16* __restrict__ v_out) {
    const int h_idx  = blockIdx.x;
    const int t      = blockIdx.y;
    const int d      = threadIdx.x; // 0..63
    const int q_dim  = num_q_heads * kHeadDim;
    const int kv_dim = num_kv_heads * kHeadDim;
    const int pos    = positions[t];

    if (h_idx < num_q_heads) {
        const __nv_bfloat16* src = q_raw + static_cast<std::int64_t>(t) * q_dim + h_idx * kHeadDim;
        __nv_bfloat16* dst =
            q_out + (static_cast<std::int64_t>(t) * num_q_heads + h_idx) * kHeadDim;
        apply_head_rmsnorm_neox_rope(src, q_norm_w, dst, pos, rope_theta, eps);
    } else {
        const int kvh           = h_idx - num_q_heads;
        const __nv_bfloat16* ks = kv_raw + static_cast<std::int64_t>(t) * (2 * kv_dim) + kvh * kHeadDim;
        const __nv_bfloat16* vs = ks + kv_dim;
        __nv_bfloat16* kd =
            k_out + (static_cast<std::int64_t>(t) * num_kv_heads + kvh) * kHeadDim;
        __nv_bfloat16* vd =
            v_out + (static_cast<std::int64_t>(t) * num_kv_heads + kvh) * kHeadDim;
        apply_head_rmsnorm_neox_rope(ks, k_norm_w, kd, pos, rope_theta, eps);
        vd[d]      = vs[d];
        vd[d + 64] = vs[d + 64];
    }
}

// ---------------------------------------------------------------------------
// 5. Fused Final RMSNorm + Extract slots 1..block_size-1
// ---------------------------------------------------------------------------

__global__ void dflash_final_norm_extract_h2304_kernel(const __nv_bfloat16* __restrict__ hidden_blk,
                                                       const __nv_bfloat16* __restrict__ norm_w,
                                                       float eps, int batch_size, int block_size,
                                                       __nv_bfloat16* __restrict__ draft_out) {
    __shared__ float s_warp[9];
    const int d_len = block_size - 1;
    const int col   = blockIdx.x; // 0 .. batch_size * d_len - 1
    if (col >= batch_size * d_len) { return; }

    const int b    = col / d_len;
    const int slot = 1 + (col - b * d_len);
    const int src_t = b * block_size + slot;

    const int tid  = threadIdx.x; // 0..287
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int idx  = tid * 8;

    float v[8], w[8];
    load_bf16x8(hidden_blk + static_cast<std::int64_t>(src_t) * 2304 + idx, v);
    load_bf16x8(norm_w + idx, w);

    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { sq = fmaf(v[j], v[j], sq); }
    sq = warp_sum(sq);
    if (lane == 0) { s_warp[warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 9) ? s_warp[lane] : 0.0f;
        sum       = warp_sum(sum);
        if (lane == 0) { s_warp[0] = rsqrtf(sum * (1.0f / 2304.0f) + eps); }
    }
    __syncthreads();
    const float inv = s_warp[0];
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[j] = v[j] * inv * w[j]; }
    store_bf16x8(draft_out + static_cast<std::int64_t>(col) * 2304 + idx, v);
}

__global__ void dflash_final_norm_extract_generic_kernel(
    const __nv_bfloat16* __restrict__ hidden_blk, const __nv_bfloat16* __restrict__ norm_w,
    float eps, int hidden, int batch_size, int block_size, __nv_bfloat16* __restrict__ draft_out) {
    const int d_len = block_size - 1;
    const int col   = blockIdx.x;
    if (col >= batch_size * d_len) { return; }

    const int b     = col / d_len;
    const int slot  = 1 + (col - b * d_len);
    const int src_t = b * block_size + slot;
    const int tid   = threadIdx.x;

    const __nv_bfloat16* src = hidden_blk + static_cast<std::int64_t>(src_t) * hidden;
    __nv_bfloat16* dst       = draft_out + static_cast<std::int64_t>(col) * hidden;

    float sq = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float x = __bfloat162float(__ldg(src + i));
        sq            = fmaf(x, x, sq);
    }
    const float inv = rsqrtf(block_sum_256(sq) / static_cast<float>(hidden) + eps);
    for (int i = tid; i < hidden; i += blockDim.x) {
        const float x = __bfloat162float(__ldg(src + i));
        const float w = __bfloat162float(__ldg(norm_w + i));
        dst[i]        = __float2bfloat16_rn(x * inv * w);
    }
}

// ---------------------------------------------------------------------------
// 6. Local Top-16 Key Extraction (with separate row_stride vs valid_rows)
// ---------------------------------------------------------------------------

__global__ void dflash2_local_partial_topk16_kernel(const __nv_bfloat16* __restrict__ logits,
                                                    std::uint64_t* __restrict__ partial,
                                                    int row_stride, int valid_rows, int parts,
                                                    int global_id_offset) {
    const int part  = static_cast<int>(blockIdx.x);
    const int col   = static_cast<int>(blockIdx.y);
    const int first = part * kTopkTile;

    std::uint64_t keys[kTopkItems];
    const __nv_bfloat16* col_ptr = logits + static_cast<std::size_t>(col) * row_stride;
#pragma unroll
    for (int item = 0; item < kTopkItems; ++item) {
        const int local_id = first + item * kTopkThreads + static_cast<int>(threadIdx.x);
        if (local_id < valid_rows) {
            const float val = __bfloat162float(__ldg(col_ptr + local_id));
            keys[item]      = logit_key(val, global_id_offset + local_id);
        } else {
            keys[item] = 0ULL;
        }
    }
    __shared__ typename TopkPartSort::TempStorage storage;
    TopkPartSort(storage).SortDescending(keys);
#pragma unroll
    for (int item = 0; item < kTopkItems; ++item) {
        const int rank = static_cast<int>(threadIdx.x) * kTopkItems + item;
        if (rank < kTopK) {
            partial[(static_cast<std::size_t>(col) * parts + part) * kTopK + rank] = keys[item];
        }
    }
}

__global__ void dflash2_finish_topk16_keys_kernel(const std::uint64_t* __restrict__ partial,
                                                  std::uint64_t* __restrict__ local_keys,
                                                  int parts) {
    const int col = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    std::uint64_t winners[kTopK];
#pragma unroll
    for (int i = 0; i < kTopK; ++i) { winners[i] = 0ULL; }

    const std::size_t base = static_cast<std::size_t>(col) * parts * kTopK;
    for (int item = tid; item < parts * kTopK; item += kTopkThreads) {
        const std::uint64_t key = __ldg(partial + base + item);
        int ins                 = kTopK;
#pragma unroll
        for (int i = 0; i < kTopK; ++i) {
            if (key > winners[i]) {
                ins = i;
                break;
            }
        }
        if (ins == kTopK) { continue; }
        for (int i = kTopK - 1; i > ins; --i) { winners[i] = winners[i - 1]; }
        winners[ins] = key;
    }

    __shared__ typename TopkFinishSort::TempStorage storage;
    TopkFinishSort(storage).SortDescending(winners);
#pragma unroll
    for (int i = 0; i < kTopK; ++i) {
        const int rank = tid * kTopK + i;
        if (rank < kTopK) { local_keys[static_cast<std::size_t>(col) * kTopK + rank] = winners[i]; }
    }
}

// ---------------------------------------------------------------------------
// 7. TP2 Packet Exchange + 5-Shuffle Bitonic Merge (16 + 16 -> 16)
// ---------------------------------------------------------------------------

// Merges two sorted-descending 16-key arrays `a[0..15]` and `b[0..15]` into global top-16
// descending across 1 warp (32 lanes) via 5-stage bitonic merge network!
__device__ __forceinline__ void warp_bitonic_merge_16_16(int lane, std::uint64_t a_lane,
                                                         std::uint64_t b_lane,
                                                         std::uint64_t* out_top16) {
    __shared__ std::uint64_t s_keys[32];
    if (lane < kTopK) {
        s_keys[lane]      = a_lane; // [0..15]: descending
        s_keys[31 - lane] = b_lane; // [16..31]: ascending (reversed b)
    }
    __syncwarp(0xFFFFFFFFu);
    std::uint64_t val = s_keys[lane];
#pragma unroll
    for (int stride = 16; stride >= 1; stride >>= 1) {
        const std::uint64_t other = shfl_xor_u64(val, stride);
        const bool keep_max       = ((lane & stride) == 0);
        val = keep_max ? ((val > other) ? val : other) : ((val < other) ? val : other);
    }
    if (lane < kTopK) { out_top16[lane] = val; }
}

__global__ void dflash2_tp2_packet_exchange_merge_topk16_kernel(
    const std::uint64_t* __restrict__ local_keys, void* __restrict__ pkt_local_raw,
    void* __restrict__ pkt_peer_raw, std::uint64_t* __restrict__ global_keys, int cols) {
    const int col  = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    if (col >= cols) { return; }

    auto* pkt_local = static_cast<std::uint64_t*>(pkt_local_raw);
    auto* pkt_peer  = static_cast<std::uint64_t*>(pkt_peer_raw);
    auto* epochs    = reinterpret_cast<std::uint32_t*>(
        static_cast<std::uint8_t*>(pkt_local_raw) + kInkling2DFlashTopkPktPayloadBytes);

    std::uint32_t epoch = (lane == 0) ? (epochs[col] & 1U) : 0U;
    epoch               = __shfl_sync(0xFFFFFFFFu, epoch, 0);

    std::uint64_t my_key   = 0ULL;
    std::uint64_t peer_key = 0ULL;
    if (lane < kTopK) {
        my_key = local_keys[static_cast<std::size_t>(col) * kTopK + lane];
        if (my_key == kEmptyTopkPkt) { my_key = kEmptyTopkPkt - 1ULL; }
        const std::size_t slot =
            (static_cast<std::size_t>(epoch) * kInkling2DFlashTopkPktMaxCols + col) * kTopK + lane;
        st_global_cg_u64(pkt_peer + slot, my_key);
        while (true) {
            peer_key = ld_volatile_global_u64(pkt_local + slot);
            if (peer_key != kEmptyTopkPkt) { break; }
        }
        st_global_cg_u64(pkt_local + slot, kEmptyTopkPkt);
    }
    __syncwarp(0xFFFFFFFFu);
    if (lane == 0) { epochs[col] = epoch ^ 1U; }

    warp_bitonic_merge_16_16(lane, my_key, peer_key,
                             global_keys + static_cast<std::size_t>(col) * kTopK);
}

__global__ void dflash2_merge_topk16_keys_kernel(const std::uint64_t* __restrict__ gathered_32,
                                                 std::uint64_t* __restrict__ global_16, int cols) {
    const int col  = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    if (col >= cols) { return; }

    std::uint64_t a = 0ULL;
    std::uint64_t b = 0ULL;
    if (lane < kTopK) {
        const std::uint64_t* col_ptr = gathered_32 + static_cast<std::size_t>(col) * (2 * kTopK);
        a                            = col_ptr[lane];
        b                            = col_ptr[kTopK + lane];
    }
    warp_bitonic_merge_16_16(lane, a, b, global_16 + static_cast<std::size_t>(col) * kTopK);
}

// ---------------------------------------------------------------------------
// 8. Greedy Bilinear Candidate Selector Walk (post-correction softcap)
// ---------------------------------------------------------------------------

__global__ void dflash2_selector_walk_r256_kernel(
    const std::uint64_t* __restrict__ global_keys, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook, const std::int32_t* __restrict__ anchors,
    int draft_tokens, float softcap, std::int32_t* __restrict__ out_ids) {
    constexpr int kRank = 256;
    const int b         = static_cast<int>(blockIdx.x);
    const int tid       = static_cast<int>(threadIdx.x); // 0..255
    const int warp      = tid >> 5;                      // 0..7
    const int lane      = tid & 31;                      // 0..31

    __shared__ float s_pg[kRank];
    __shared__ float s_scores[kTopK];
    __shared__ int s_selected;

    if (tid == 0) { s_selected = anchors[b]; }
    __syncthreads();

    for (int step = 0; step < draft_tokens; ++step) {
        const int col = b * draft_tokens + step;
        const int sel = s_selected;

        // All 256 threads cooperatively compute pred[sel, :] * gate[col, :] once per step!
        const float pv = __bfloat162float(
            __ldg(pred_codebook + static_cast<std::size_t>(sel) * kRank + tid));
        const float gv = __bfloat162float(
            __ldg(gate + static_cast<std::size_t>(col) * kRank + tid));
        s_pg[tid] = pv * gv;
        __syncthreads();

        // 8 warps x 2 passes = 16 candidates; each lane loads 8 contiguous BF16 (uint4) from succ!
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int cand          = warp + pass * 8;
            const std::uint64_t key = __ldg(global_keys + static_cast<std::size_t>(col) * kTopK + cand);
            if (key == 0ULL) {
                if (lane == 0) { s_scores[cand] = -std::numeric_limits<float>::infinity(); }
                continue;
            }
            const int cid = key_id(key);
            float sv[8];
            load_bf16x8(succ_codebook + static_cast<std::size_t>(cid) * kRank + lane * 8, sv);
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) { dot = fmaf(sv[j], s_pg[lane * 8 + j], dot); }
            dot = warp_sum(dot);
            if (lane == 0) {
                const float raw = key_value(key) + dot;
                s_scores[cand]  = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best         = 0;
            float best_score = s_scores[0];
#pragma unroll
            for (int c = 1; c < kTopK; ++c) {
                if (s_scores[c] > best_score) {
                    best_score = s_scores[c];
                    best       = c;
                }
            }
            const std::uint64_t win_key =
                global_keys[static_cast<std::size_t>(col) * kTopK + best];
            s_selected   = key_id(win_key);
            out_ids[col] = s_selected;
        }
        __syncthreads();
    }
}

__global__ void dflash2_selector_walk_generic_kernel(
    const std::uint64_t* __restrict__ global_keys, const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook, const std::int32_t* __restrict__ anchors,
    int draft_tokens, int rank, float softcap, std::int32_t* __restrict__ out_ids) {
    const int b    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_scores[kTopK];
    __shared__ int s_selected;

    if (tid == 0) { s_selected = anchors[b]; }
    __syncthreads();

    for (int step = 0; step < draft_tokens; ++step) {
        const int col           = b * draft_tokens + step;
        const int sel           = s_selected;
        const __nv_bfloat16* pr = pred_codebook + static_cast<std::size_t>(sel) * rank;
        const __nv_bfloat16* gr = gate + static_cast<std::size_t>(col) * rank;

        for (int pass = 0; pass < 2; ++pass) {
            const int cand          = warp + pass * 8;
            const std::uint64_t key = __ldg(global_keys + static_cast<std::size_t>(col) * kTopK + cand);
            if (key == 0ULL) {
                if (lane == 0) { s_scores[cand] = -std::numeric_limits<float>::infinity(); }
                continue;
            }
            const int cid           = key_id(key);
            const __nv_bfloat16* sr = succ_codebook + static_cast<std::size_t>(cid) * rank;
            float dot               = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                const float p = __bfloat162float(__ldg(pr + r));
                const float g = __bfloat162float(__ldg(gr + r));
                const float s = __bfloat162float(__ldg(sr + r));
                dot           = fmaf(p * g, s, dot);
            }
            dot = warp_sum(dot);
            if (lane == 0) {
                const float raw = key_value(key) + dot;
                s_scores[cand]  = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best         = 0;
            float best_score = s_scores[0];
            for (int c = 1; c < kTopK; ++c) {
                if (s_scores[c] > best_score) {
                    best_score = s_scores[c];
                    best       = c;
                }
            }
            const std::uint64_t win_key =
                global_keys[static_cast<std::size_t>(col) * kTopK + best];
            s_selected   = key_id(win_key);
            out_ids[col] = s_selected;
        }
        __syncthreads();
    }
}

} // namespace

void inkling2_dflash_gather_caps(const Tensor& target_caps, const std::int32_t* src_indices,
                                 std::int32_t count, Tensor& flat_out, cudaStream_t stream) {
    if (count <= 0) { return; }
    const int row_elems = flat_out.ne[0];
    if (row_elems % 8 == 0) {
        const int row_u4 = row_elems / 8;
        const int threads = std::min(288, row_u4);
        dflash_gather_caps_u4_kernel<<<count, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(target_caps.data), src_indices,
            static_cast<__nv_bfloat16*>(flat_out.data), row_u4, count);
    } else {
        dflash_gather_caps_generic_kernel<<<count, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(target_caps.data), src_indices,
            static_cast<__nv_bfloat16*>(flat_out.data), row_elems, count);
    }
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_dflash_ctx_kv_write_5(const Tensor* const kv_ctx[5], const Tensor* const k_norm[5],
                                    const Inkling2KvTarget kv[5], const std::int32_t* positions,
                                    const std::int32_t* lane_ids, std::int32_t tokens,
                                    std::int32_t num_kv_heads, float rope_theta, float eps,
                                    cudaStream_t stream) {
    if (tokens <= 0) { return; }
    DFlashCtxKv5Pack pack{};
    for (int i = 0; i < 5; ++i) {
        pack.kv_ctx[i] = static_cast<const __nv_bfloat16*>(kv_ctx[i]->data);
        pack.k_norm[i] = static_cast<const __nv_bfloat16*>(k_norm[i]->data);
        pack.kv[i]     = kv[i];
    }
    dflash_ctx_kv_write_5_kernel<<<dim3(num_kv_heads, tokens, 5), 64, 0, stream>>>(
        pack, positions, lane_ids, num_kv_heads, rope_theta, eps);
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_dflash2_conv(const Tensor& x, const Tensor& dyn, const Tensor& base_kernel,
                           std::int32_t side, std::int32_t batch_size, std::int32_t block_size,
                           Tensor& out, cudaStream_t stream, const Tensor* residual_add) {
    const int hidden       = x.ne[0];
    const int total_tokens = batch_size * block_size;
    if (total_tokens <= 0) { return; }
    if (hidden % 16 != 0) {
        throw std::invalid_argument("inkling2_dflash2_conv: hidden_size must be a multiple of 16");
    }
    if (x.data == out.data) {
        throw std::invalid_argument("inkling2_dflash2_conv: out must not alias x");
    }
    const auto* res_ptr =
        (residual_add != nullptr) ? static_cast<const __nv_bfloat16*>(residual_add->data) : nullptr;
    if (hidden % 8 == 0 && (hidden / 8) <= 1024) {
        dflash2_conv_vec8_kernel<<<total_tokens, hidden / 8, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(dyn.data),
            static_cast<const __nv_bfloat16*>(base_kernel.data), res_ptr,
            static_cast<__nv_bfloat16*>(out.data), hidden, block_size, side, total_tokens);
    } else {
        dflash2_conv_generic_kernel<<<dim3((hidden + 255) / 256, total_tokens), 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(dyn.data),
            static_cast<const __nv_bfloat16*>(base_kernel.data), res_ptr,
            static_cast<__nv_bfloat16*>(out.data), hidden, block_size, side, total_tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_dflash_block_qkv_rope(const Tensor& q_raw, const Tensor& kv_raw,
                                    const Tensor& q_norm_w, const Tensor& k_norm_w,
                                    const std::int32_t* positions, std::int32_t tokens,
                                    std::int32_t num_q_heads, std::int32_t num_kv_heads,
                                    float rope_theta, float eps, Tensor& q_out, Tensor& k_out,
                                    Tensor& v_out, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    dflash_block_qkv_rope_kernel<<<dim3(num_q_heads + num_kv_heads, tokens), 64, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_raw.data),
        static_cast<const __nv_bfloat16*>(kv_raw.data),
        static_cast<const __nv_bfloat16*>(q_norm_w.data),
        static_cast<const __nv_bfloat16*>(k_norm_w.data), positions, num_q_heads, num_kv_heads,
        rope_theta, eps, static_cast<__nv_bfloat16*>(q_out.data),
        static_cast<__nv_bfloat16*>(k_out.data), static_cast<__nv_bfloat16*>(v_out.data));
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_dflash_final_norm_extract(const Tensor& hidden_block, const Tensor& final_norm_w,
                                        float eps, std::int32_t batch_size,
                                        std::int32_t block_size, Tensor& draft_out,
                                        cudaStream_t stream) {
    const int hidden = hidden_block.ne[0];
    const int cols   = batch_size * (block_size - 1);
    if (cols <= 0) { return; }
    if (hidden == 2304) {
        dflash_final_norm_extract_h2304_kernel<<<cols, 288, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(hidden_block.data),
            static_cast<const __nv_bfloat16*>(final_norm_w.data), eps, batch_size, block_size,
            static_cast<__nv_bfloat16*>(draft_out.data));
    } else {
        dflash_final_norm_extract_generic_kernel<<<cols, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(hidden_block.data),
            static_cast<const __nv_bfloat16*>(final_norm_w.data), eps, hidden, batch_size,
            block_size, static_cast<__nv_bfloat16*>(draft_out.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_dflash2_local_topk16(const Tensor& unary_logits, std::int32_t valid_rows,
                                   std::int32_t global_id_offset, Tensor& partial_keys,
                                   Tensor& local_keys, cudaStream_t stream) {
    const int row_stride = unary_logits.ne[0];
    const int cols       = unary_logits.ne[1];
    if (cols <= 0 || valid_rows <= 0) { return; }
    if (valid_rows > row_stride) {
        throw std::invalid_argument("inkling2_dflash2_local_topk16: valid_rows exceeds row_stride");
    }
    const int parts = (valid_rows + kTopkTile - 1) / kTopkTile;
    dflash2_local_partial_topk16_kernel<<<dim3(parts, cols), kTopkThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(unary_logits.data),
        static_cast<std::uint64_t*>(partial_keys.data), row_stride, valid_rows, parts,
        global_id_offset);
    CUDA_CHECK(cudaGetLastError());
    dflash2_finish_topk16_keys_kernel<<<cols, kTopkThreads, 0, stream>>>(
        static_cast<const std::uint64_t*>(partial_keys.data),
        static_cast<std::uint64_t*>(local_keys.data), parts);
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_tp2_packet_exchange_merge_topk16(const Tensor& local_keys, void* pkt_local,
                                               void* pkt_peer, Tensor& global_keys,
                                               cudaStream_t stream) {
    const int cols = local_keys.ne[1];
    if (cols <= 0) { return; }
    if (static_cast<std::size_t>(cols) > kInkling2DFlashTopkPktMaxCols) {
        throw std::invalid_argument(
            "inkling2_tp2_packet_exchange_merge_topk16: cols exceeds packet capacity (64)");
    }
    dflash2_tp2_packet_exchange_merge_topk16_kernel<<<cols, 32, 0, stream>>>(
        static_cast<const std::uint64_t*>(local_keys.data), pkt_local, pkt_peer,
        static_cast<std::uint64_t*>(global_keys.data), cols);
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_dflash2_merge_topk16_keys(const Tensor& gathered_keys_32, Tensor& global_keys_16,
                                        cudaStream_t stream) {
    const int cols = gathered_keys_32.ne[1];
    if (cols <= 0) { return; }
    dflash2_merge_topk16_keys_kernel<<<cols, 32, 0, stream>>>(
        static_cast<const std::uint64_t*>(gathered_keys_32.data),
        static_cast<std::uint64_t*>(global_keys_16.data), cols);
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_dflash2_selector_walk(const Tensor& global_keys, const Tensor& gate,
                                    const Tensor& pred_codebook, const Tensor& succ_codebook,
                                    const std::int32_t* anchors, std::int32_t batch_size,
                                    std::int32_t draft_tokens, float softcap,
                                    std::int32_t* out_ids, cudaStream_t stream) {
    if (batch_size <= 0 || draft_tokens <= 0) { return; }
    const int rank = gate.ne[0];
    if (rank == 256) {
        dflash2_selector_walk_r256_kernel<<<batch_size, 256, 0, stream>>>(
            static_cast<const std::uint64_t*>(global_keys.data),
            static_cast<const __nv_bfloat16*>(gate.data),
            static_cast<const __nv_bfloat16*>(pred_codebook.data),
            static_cast<const __nv_bfloat16*>(succ_codebook.data), anchors, draft_tokens, softcap,
            out_ids);
    } else {
        dflash2_selector_walk_generic_kernel<<<batch_size, 256, 0, stream>>>(
            static_cast<const std::uint64_t*>(global_keys.data),
            static_cast<const __nv_bfloat16*>(gate.data),
            static_cast<const __nv_bfloat16*>(pred_codebook.data),
            static_cast<const __nv_bfloat16*>(succ_codebook.data), anchors, draft_tokens, rank,
            softcap, out_ids);
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace detail {
void warmup_dflash2_module() {
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, dflash_gather_caps_u4_kernel);
}
} // namespace detail

} // namespace ninfer::ops
