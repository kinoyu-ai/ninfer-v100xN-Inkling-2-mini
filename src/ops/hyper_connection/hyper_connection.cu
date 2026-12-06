// ninfer::ops - hyper-connection read/write of Qwen3.8-Flash-Next and dense Qwen4 (contract in
// include/ninfer/ops/hyper_connection.h), each geometry an instantiation of the same kernels. Four
// launches: per-stream RMSNorm into FP32 workspace, the down and inject GEMVs with their
// activations, the up GEMV with the gated stream mix, and the weighted write. Write/read fusion
// folds that write into the following norm while preserving the FP32 stack store. Every product
// accumulates in FP32. Up to eight tokens, the two GEMVs stream their weights (4.2 MB each at
// hidden 2048, 6.5 MB at 2560, 26 MB at 5120) in 16-byte vectors, specialized for the token count: every thread
// issues all of its weight loads before its first product, so a whole matrix is in flight at once;
// the down rows split K over a CTA's warps, two rows a CTA sharing each activation load, and the up
// rows of eight hidden indices are one contiguous run per stream, their low-rank input staged in
// shared memory. Q8_0 matrices take kernels of their own: a warp copies runs of 34-byte blocks into
// shared memory in 16-byte vectors, and each lane decodes four weights at a time into FP32 once and
// multiplies them with the FP32 activations of every token, the lanes' activation vectors adjacent.
// Wider calls run the down and up products as cuBLAS tensor-core GEMMs over BF16 operands (the
// normalized stack and the low-rank activation rounded to BF16, as the checkpoint's own arithmetic
// keeps them, Q8_0 matrices rounded to BF16 first) and keep the four inject rows on the FP32 GEMVs.
#include "ninfer/ops/hyper_connection.h"
#include "ops/common/direct_weight.cuh"

#include "core/device_launch.h"
#include "core/layout.h"
#include "ops/common/device_tier.h"
#include "ops/common/math.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kStreams = 4;
// Tokens one CTA accumulates at once; wider calls cover column chunks with grid.y.
constexpr int kColumnChunk = 8;
// The down GEMV: one CTA per row, its warps splitting the streams * hidden input.
constexpr int kDownWarps = 8;
// Rows of [down; inject] one narrow down CTA takes: they share each activation load.
constexpr int kDownRows = 2;
// The up GEMV: per CTA eight hidden indices, one warp per stream, four lanes per low-rank row.
constexpr int kDownQ8SmemSplits = 8;
constexpr int kUpRows           = 8;
constexpr int kUpLanes = 4;
static_assert(kUpRows * kUpLanes == 32);
static_assert(kUpRows * kColumnChunk <= kStreams * 32);

// Q8_0 matrices: 32 consecutive inputs of a row per 34-byte block, a binary16 scale d and 32
// signed codes q, value d * q. Blocks are only 2-byte aligned, so a warp copies a run of 32
// consecutive blocks (1,088 bytes, 16-byte aligned in every use below) into shared memory in
// 16-byte vectors and decodes the weights from there into FP32 values d * q, exact, before its
// products.
constexpr int kQ8Values     = 32;
constexpr int kQ8Bytes      = 34;
constexpr int kQ8RunBytes   = 32 * kQ8Bytes;
constexpr int kQ8RunVectors = kQ8RunBytes / 16; // 68
static_assert(kQ8RunBytes % 16 == 0);

// One implemented geometry: hidden 2560 with lowrank 320 (Qwen3.8-Flash-Next), hidden 2048 with
// lowrank 256 (Qwen4-35B-A3B), or hidden 5120 with lowrank 640 (dense Qwen4). Every kernel is
// instantiated for each.
template <int Hidden, int Lowrank>
struct Geometry {
    static constexpr int kHidden  = Hidden;
    static constexpr int kLowrank = Lowrank;
    static constexpr int kWidth   = kStreams * Hidden;
    // A down CTA's warp takes a slice of 1024, 1280 or 2560 inputs, four, five or ten 8-wide
    // vectors a lane.
    static constexpr int kDownSlice   = kWidth / kDownWarps;
    static constexpr int kDownVectors = kDownSlice / 256;
    static constexpr int kUpVectors   = Lowrank / 8; // 16-byte vectors of one up row
    // The norm: one thread per kNormValues values of a stream (four, or eight past 4096 values so
    // that a block stays within 1024 threads), kNormValues / 4 float4 vectors kNormThreads apart.
    static constexpr int kNormValues  = Hidden <= 4096 ? 4 : 8;
    static constexpr int kNormThreads = Hidden / kNormValues;
    static constexpr int kNormVectors = kNormValues / 4;
    // A Q8_0 row of down or inject is kWidth / 32 blocks, a row of up kLowrank / 32.
    static constexpr std::int64_t kDownQ8RowBytes = std::int64_t(kWidth) / kQ8Values * kQ8Bytes;
    static constexpr std::int64_t kUpQ8RowBytes   = std::int64_t(Lowrank) / kQ8Values * kQ8Bytes;
    // The narrow down product over Q8_0: warps stream 16-block (544-byte) chunks via ld.global.cs
    // into a tiny per-warp staging buffer (~2-4 KiB/CTA vs 34.8 KiB) for high Volta SM occupancy
    // and full SM coverage (260 CTAs at T<=2, 130 at T>=3 for MoeA3B).
    static constexpr int kDownQ8Warps       = kWidth / kQ8Values / 32;
    static constexpr int kDownQ8FastWarps   = (Hidden == 2048) ? 4 : (Hidden == 2560) ? 5 : 8;
    static constexpr int kDownQ8FastChunks  = (kWidth / kQ8Values) / (kDownQ8FastWarps * 16);
    static constexpr int kDownQ8SmemRows    = 8;
    static constexpr int kDownQ8RowGroups   = (Lowrank + kStreams + kDownQ8SmemRows - 1) / kDownQ8SmemRows;
    static constexpr int kDownQ8Counters    = Lowrank / kQ8Values + kDownQ8RowGroups;
    // The narrow up product: eight hidden indices per CTA, as hc_up_mix_kernel, a warp per stream
    // staging its eight contiguous rows, four lanes per row.
    static constexpr int kUpQ8Rows    = kUpRows;
    static constexpr int kUpQ8Bytes   = kUpQ8Rows * int(kUpQ8RowBytes);
    static constexpr int kUpQ8Vectors = kUpQ8Bytes / 16;

    static_assert(kDownSlice % 256 == 0 && kUpVectors % kUpLanes == 0);
    static_assert(Hidden % (kNormValues * 32) == 0 && kNormThreads <= 1024);
    static_assert(kDownQ8Warps * 32 * kQ8Values == kWidth);
    static_assert(kDownQ8FastWarps * kDownQ8FastChunks * 16 * kQ8Values == kWidth);
    static_assert(kUpQ8Bytes % 16 == 0 && Lowrank % (4 * kUpLanes) == 0);
    static_assert(Hidden % kUpRows == 0 && Lowrank % kQ8Values == 0);
};

using FlashNext = Geometry<2560, 320>;
using MoeA3B    = Geometry<2048, 256>;
using Dense5120 = Geometry<5120, 640>;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float to_float(float value) { return value; }
__device__ __forceinline__ float to_float(__nv_bfloat16 value) { return __bfloat162float(value); }

template <class HalfT>
__device__ __forceinline__ HalfT float_to_half(float value) {
    if constexpr (std::is_same_v<HalfT, __half>) {
        return __float2half_rn(fminf(fmaxf(value, -65504.0f), 65504.0f));
    } else {
        return __float2bfloat16_rn(value);
    }
}

template <class HalfT>
__device__ __forceinline__ void store_half4(HalfT* dst, const float4& v) {
    if constexpr (std::is_same_v<HalfT, __half>) {
        auto* out = reinterpret_cast<__half2*>(dst);
        out[0]    = __floats2half2_rn(fminf(fmaxf(v.x, -65504.0f), 65504.0f),
                                      fminf(fmaxf(v.y, -65504.0f), 65504.0f));
        out[1]    = __floats2half2_rn(fminf(fmaxf(v.z, -65504.0f), 65504.0f),
                                      fminf(fmaxf(v.w, -65504.0f), 65504.0f));
    } else {
        auto* out = reinterpret_cast<__nv_bfloat162*>(dst);
        out[0]    = __floats2bfloat162_rn(v.x, v.y);
        out[1]    = __floats2bfloat162_rn(v.z, v.w);
    }
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& v, float (&out)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    out[0] = __uint_as_float(v.x << 16);
    out[1] = __uint_as_float(v.x & 0xFFFF0000u);
    out[2] = __uint_as_float(v.y << 16);
    out[3] = __uint_as_float(v.y & 0xFFFF0000u);
    out[4] = __uint_as_float(v.z << 16);
    out[5] = __uint_as_float(v.z & 0xFFFF0000u);
    out[6] = __uint_as_float(v.w << 16);
    out[7] = __uint_as_float(v.w & 0xFFFF0000u);
#else
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(pairs[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
#endif
}

// Eight consecutive FP32 values, 32-byte aligned.
__device__ __forceinline__ void load_f32x8(const float* p, float (&out)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w;
    out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
}

// Exact-order sum of squares of four floats (FMUL + 3x FFMA) so fused and unfused norm kernels
// cannot diverge by 1 ULP from compiler FMA-operand choice.
__device__ __forceinline__ float sum_sq4(const float4& v) {
    float s = __fmul_rn(v.x, v.x);
    s       = fmaf(v.y, v.y, s);
    s       = fmaf(v.z, v.z, s);
    return fmaf(v.w, v.w, s);
}

// One block per (stream, token), G::kNormValues values per thread (float4 vectors
// G::kNormThreads apart): xn = x * rsqrt(mean x^2 + eps) * gain, and its BF16 rounding when asked
// for. The fused form first writes the block output to the FP32 stack; the register values have
// that same rounding and feed the norm without reloading.
template <class G, bool Write, typename Output = float, typename HalfT = __nv_bfloat16>
__global__ void __launch_bounds__(G::kNormThreads)
    hc_norm_kernel(float* __restrict__ stack, const Output* __restrict__ y,
                   const float* __restrict__ previous_inject, DirectWeight norm, float eps,
                   bool unit_offset, float* __restrict__ normalized,
                   HalfT* __restrict__ normalized_half, unsigned* __restrict__ group_done = nullptr) {
    constexpr int kVectors  = G::kNormVectors;
    const int c             = blockIdx.x;
    const int t             = blockIdx.y;
    if (group_done != nullptr && c == 0 && t == 0 && threadIdx.x < G::kDownQ8Counters) {
        group_done[threadIdx.x] = 0u;
    }
    const std::int64_t base = (static_cast<std::int64_t>(t) * kStreams + c) * G::kHidden;
    __shared__ float partial[G::kNormThreads / 32];
    float4 x[kVectors];
#pragma unroll
    for (int v = 0; v < kVectors; ++v) {
        const int at = threadIdx.x + v * G::kNormThreads;
        x[v]         = reinterpret_cast<const float4*>(stack + base)[at];
        if constexpr (Write) {
            const std::int64_t y_base = static_cast<std::int64_t>(t) * G::kHidden + 4 * at;
            const float weight        = previous_inject[t * kStreams + c];
            x[v].x = fmaf(to_float(y[y_base]), weight, x[v].x);
            x[v].y = fmaf(to_float(y[y_base + 1]), weight, x[v].y);
            x[v].z = fmaf(to_float(y[y_base + 2]), weight, x[v].z);
            x[v].w = fmaf(to_float(y[y_base + 3]), weight, x[v].w);
            reinterpret_cast<float4*>(stack + base)[at] = x[v];
        }
    }
    float local = sum_sq4(x[0]);
#pragma unroll
    for (int v = 1; v < kVectors; ++v) { local += sum_sq4(x[v]); }
    float sum = warp_sum(local);
    if ((threadIdx.x & 31) == 0) { partial[threadIdx.x >> 5] = sum; }
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (int w = 0; w < G::kNormThreads / 32; ++w) { sum += partial[w]; }
    const float scale  = rsqrtf(sum / G::kHidden + eps);
    const float offset = unit_offset ? 1.0f : 0.0f;
#pragma unroll
    for (int v = 0; v < kVectors; ++v) {
        const int at = threadIdx.x + v * G::kNormThreads;
        float2 g0, g1;
        if (norm.fp32) {
            const auto g = reinterpret_cast<const float4*>(static_cast<const float*>(norm.data) +
                                                           c * G::kHidden)[at];
            g0           = make_float2(g.x, g.y);
            g1           = make_float2(g.z, g.w);
        } else {
            const auto* g = reinterpret_cast<const __nv_bfloat162*>(
                                static_cast<const __nv_bfloat16*>(norm.data) + c * G::kHidden) +
                            2 * at;
            g0            = __bfloat1622float2(g[0]);
            g1            = __bfloat1622float2(g[1]);
        }
        const float4 xn =
            make_float4(x[v].x * scale * (offset + g0.x), x[v].y * scale * (offset + g0.y),
                        x[v].z * scale * (offset + g1.x), x[v].w * scale * (offset + g1.y));
        reinterpret_cast<float4*>(normalized + base)[at] = xn;
        if (normalized_half != nullptr) {
            store_half4(normalized_half + base + 4 * at, xn);
        }
    }
}

// Lock-free 16-byte float4 sentinel direct-P2P packet primitives for TP2 (tokens <= kColumnChunk).
constexpr int kTp2MaxTokens = kColumnChunk; // 8

__device__ __forceinline__ unsigned long long tp2_pkt_clock() {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__device__ __forceinline__ void tp2_pkt_store_u4(uint4* dst, uint4 v) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint4 tp2_pkt_load_u4(const uint4* src) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(src)
                 : "memory");
    return v;
}

__device__ __forceinline__ std::uint32_t tp2_sanitize_f32_bits(float v) {
    const std::uint32_t u = __float_as_uint(v);
    return u == 0xFFFFFFFFu ? 0x7FC00000u : u;
}

template <bool RoundBf16>
__device__ __forceinline__ float tp2_sum_f32(float a, float b) {
    const float s = a + b;
    if constexpr (RoundBf16) {
        return __bfloat162float(__float2bfloat16_rn(s));
    } else {
        return s;
    }
}

// Fused TP2 16-byte float4 sentinel direct-P2P AllReduce + hc_write + hc_norm (1 CTA per token).
// Fires all Hidden/4 P2P packets immediately, overlaps all 4 streams of stack/inject/norm HBM2
// reads with PCIe RTT, polls peer packets, updates stack, computes exact FP32 RMSNorm, and flips
// the per-token 1-bit epoch.
template <class G, bool RoundBf16>
__global__ void __launch_bounds__(G::kNormThreads)
    tp2_packet_ar_hc_write_norm_kernel(const float* __restrict__ my_partial,
                                       void* __restrict__ pkt_local_raw,
                                       void* __restrict__ pkt_peer_raw,
                                       float* __restrict__ stack,
                                       const float* __restrict__ previous_inject,
                                       DirectWeight norm, float eps, bool unit_offset,
                                       float* __restrict__ normalized,
                                       unsigned* __restrict__ group_done = nullptr) {
    constexpr int kVectors    = G::kNormVectors;
    constexpr int kPacks      = G::kHidden / 4;
    constexpr int kEpochPacks = kTp2MaxTokens * kPacks;
    const int t               = static_cast<int>(blockIdx.x);
    if (group_done != nullptr && t == 0 && threadIdx.x < G::kDownQ8Counters) {
        group_done[threadIdx.x] = 0u;
    }

    auto* pkt_local    = static_cast<uint4*>(pkt_local_raw);
    auto* pkt_peer     = static_cast<uint4*>(pkt_peer_raw);
    auto* epochs       = reinterpret_cast<unsigned*>(pkt_local + 2 * kEpochPacks);
    const unsigned ep  = epochs[t] & 1U;
    const int base_off = static_cast<int>(ep) * kEpochPacks + t * kPacks;

    float4 mine[kVectors];
#pragma unroll
    for (int v = 0; v < kVectors; ++v) {
        const int pack = threadIdx.x + v * G::kNormThreads;
        mine[v]        = reinterpret_cast<const float4*>(
            my_partial + static_cast<std::int64_t>(t) * G::kHidden)[pack];
        const uint4 pkt =
            make_uint4(tp2_sanitize_f32_bits(mine[v].x), tp2_sanitize_f32_bits(mine[v].y),
                       tp2_sanitize_f32_bits(mine[v].z), tp2_sanitize_f32_bits(mine[v].w));
        tp2_pkt_store_u4(pkt_peer + base_off + pack, pkt);
    }

    // Overlap HBM2 loads (4-stream stack, previous_inject, norm gain) with peer packet flight.
    float4 x[kStreams][kVectors];
    float inj[kStreams];
    float4 g[kStreams][kVectors];
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
        inj[c]                   = previous_inject[t * kStreams + c];
        const std::int64_t sbase = (static_cast<std::int64_t>(t) * kStreams + c) * G::kHidden;
#pragma unroll
        for (int v = 0; v < kVectors; ++v) {
            const int pack = threadIdx.x + v * G::kNormThreads;
            x[c][v]        = reinterpret_cast<const float4*>(stack + sbase)[pack];
            if (norm.fp32) {
                g[c][v] = reinterpret_cast<const float4*>(static_cast<const float*>(norm.data) +
                                                          c * G::kHidden)[pack];
            } else {
                const auto* gp = reinterpret_cast<const __nv_bfloat162*>(
                                     static_cast<const __nv_bfloat16*>(norm.data) +
                                     c * G::kHidden) +
                                 2 * pack;
                const float2 g0 = __bfloat1622float2(gp[0]);
                const float2 g1 = __bfloat1622float2(gp[1]);
                g[c][v]         = make_float4(g0.x, g0.y, g1.x, g1.y);
            }
        }
    }

    const uint4 emp                = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    const unsigned long long begun = tp2_pkt_clock();
    float4 y[kVectors];
#pragma unroll
    for (int v = 0; v < kVectors; ++v) {
        const int pack = threadIdx.x + v * G::kNormThreads;
        uint4 peer;
        std::uint32_t spins = 0;
        while (true) {
            peer = tp2_pkt_load_u4(pkt_local + base_off + pack);
            if (peer.x != 0xFFFFFFFFu && peer.y != 0xFFFFFFFFu && peer.z != 0xFFFFFFFFu &&
                peer.w != 0xFFFFFFFFu) {
                break;
            }
            if ((++spins & 0xFFFFu) == 0 && (tp2_pkt_clock() - begun) > 10'000'000'000ULL) {
                __trap();
            }
        }
        tp2_pkt_store_u4(pkt_local + base_off + pack, emp);
        y[v] = make_float4(tp2_sum_f32<RoundBf16>(mine[v].x, __uint_as_float(peer.x)),
                           tp2_sum_f32<RoundBf16>(mine[v].y, __uint_as_float(peer.y)),
                           tp2_sum_f32<RoundBf16>(mine[v].z, __uint_as_float(peer.z)),
                           tp2_sum_f32<RoundBf16>(mine[v].w, __uint_as_float(peer.w)));
    }

    __shared__ float partial[kStreams][G::kNormThreads / 32];
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
        const std::int64_t sbase = (static_cast<std::int64_t>(t) * kStreams + c) * G::kHidden;
#pragma unroll
        for (int v = 0; v < kVectors; ++v) {
            const int pack = threadIdx.x + v * G::kNormThreads;
            x[c][v].x      = fmaf(y[v].x, inj[c], x[c][v].x);
            x[c][v].y      = fmaf(y[v].y, inj[c], x[c][v].y);
            x[c][v].z      = fmaf(y[v].z, inj[c], x[c][v].z);
            x[c][v].w      = fmaf(y[v].w, inj[c], x[c][v].w);
            reinterpret_cast<float4*>(stack + sbase)[pack] = x[c][v];
        }
        float local = sum_sq4(x[c][0]);
#pragma unroll
        for (int v = 1; v < kVectors; ++v) { local += sum_sq4(x[c][v]); }
        const float wsum = warp_sum(local);
        if ((threadIdx.x & 31) == 0) { partial[c][threadIdx.x >> 5] = wsum; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        epochs[t] = ep ^ 1U;
    }

    const float offset = unit_offset ? 1.0f : 0.0f;
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < G::kNormThreads / 32; ++w) { sum += partial[c][w]; }
        const float scale        = rsqrtf(sum / G::kHidden + eps);
        const std::int64_t sbase = (static_cast<std::int64_t>(t) * kStreams + c) * G::kHidden;
#pragma unroll
        for (int v = 0; v < kVectors; ++v) {
            const int pack  = threadIdx.x + v * G::kNormThreads;
            const float4 xn = make_float4(x[c][v].x * scale * (offset + g[c][v].x),
                                          x[c][v].y * scale * (offset + g[c][v].y),
                                          x[c][v].z * scale * (offset + g[c][v].z),
                                          x[c][v].w * scale * (offset + g[c][v].w));
            reinterpret_cast<float4*>(normalized + sbase)[pack] = xn;
        }
    }
}

// Fused TP2 16-byte float4 sentinel direct-P2P AllReduce + hc_write (without RMSNorm, e.g. PLE).
template <class G, bool RoundBf16>
__global__ void __launch_bounds__(G::kNormThreads)
    tp2_packet_ar_hc_write_kernel(const float* __restrict__ my_partial,
                                  void* __restrict__ pkt_local_raw,
                                  void* __restrict__ pkt_peer_raw, float* __restrict__ stack,
                                  const float* __restrict__ inject_weights) {
    constexpr int kVectors    = G::kNormVectors;
    constexpr int kPacks      = G::kHidden / 4;
    constexpr int kEpochPacks = kTp2MaxTokens * kPacks;
    const int t               = static_cast<int>(blockIdx.x);

    auto* pkt_local    = static_cast<uint4*>(pkt_local_raw);
    auto* pkt_peer     = static_cast<uint4*>(pkt_peer_raw);
    auto* epochs       = reinterpret_cast<unsigned*>(pkt_local + 2 * kEpochPacks);
    const unsigned ep  = epochs[t] & 1U;
    const int base_off = static_cast<int>(ep) * kEpochPacks + t * kPacks;

    float4 mine[kVectors];
#pragma unroll
    for (int v = 0; v < kVectors; ++v) {
        const int pack = threadIdx.x + v * G::kNormThreads;
        mine[v]        = reinterpret_cast<const float4*>(
            my_partial + static_cast<std::int64_t>(t) * G::kHidden)[pack];
        const uint4 pkt =
            make_uint4(tp2_sanitize_f32_bits(mine[v].x), tp2_sanitize_f32_bits(mine[v].y),
                       tp2_sanitize_f32_bits(mine[v].z), tp2_sanitize_f32_bits(mine[v].w));
        tp2_pkt_store_u4(pkt_peer + base_off + pack, pkt);
    }

    float4 x[kStreams][kVectors];
    float inj[kStreams];
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
        inj[c]                   = inject_weights[t * kStreams + c];
        const std::int64_t sbase = (static_cast<std::int64_t>(t) * kStreams + c) * G::kHidden;
#pragma unroll
        for (int v = 0; v < kVectors; ++v) {
            const int pack = threadIdx.x + v * G::kNormThreads;
            x[c][v]        = reinterpret_cast<const float4*>(stack + sbase)[pack];
        }
    }

    const uint4 emp                = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    const unsigned long long begun = tp2_pkt_clock();
    float4 y[kVectors];
#pragma unroll
    for (int v = 0; v < kVectors; ++v) {
        const int pack = threadIdx.x + v * G::kNormThreads;
        uint4 peer;
        std::uint32_t spins = 0;
        while (true) {
            peer = tp2_pkt_load_u4(pkt_local + base_off + pack);
            if (peer.x != 0xFFFFFFFFu && peer.y != 0xFFFFFFFFu && peer.z != 0xFFFFFFFFu &&
                peer.w != 0xFFFFFFFFu) {
                break;
            }
            if ((++spins & 0xFFFFu) == 0 && (tp2_pkt_clock() - begun) > 10'000'000'000ULL) {
                __trap();
            }
        }
        tp2_pkt_store_u4(pkt_local + base_off + pack, emp);
        y[v] = make_float4(tp2_sum_f32<RoundBf16>(mine[v].x, __uint_as_float(peer.x)),
                           tp2_sum_f32<RoundBf16>(mine[v].y, __uint_as_float(peer.y)),
                           tp2_sum_f32<RoundBf16>(mine[v].z, __uint_as_float(peer.z)),
                           tp2_sum_f32<RoundBf16>(mine[v].w, __uint_as_float(peer.w)));
    }

#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
        const std::int64_t sbase = (static_cast<std::int64_t>(t) * kStreams + c) * G::kHidden;
#pragma unroll
        for (int v = 0; v < kVectors; ++v) {
            const int pack = threadIdx.x + v * G::kNormThreads;
            x[c][v].x      = fmaf(y[v].x, inj[c], x[c][v].x);
            x[c][v].y      = fmaf(y[v].y, inj[c], x[c][v].y);
            x[c][v].z      = fmaf(y[v].z, inj[c], x[c][v].z);
            x[c][v].w      = fmaf(y[v].w, inj[c], x[c][v].w);
            reinterpret_cast<float4*>(stack + sbase)[pack] = x[c][v];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        epochs[t] = ep ^ 1U;
    }
}

// One block per (row of [down; inject] from first_row on, column chunk): lowrank + streams rows
// over the streams * hidden input, each warp a G::kDownSlice-wide slice. Rows below lowrank write
// silu(v / n) to `low`; inject rows write 2 sigmoid(v / n).
template <class G>
__global__ void __launch_bounds__(kDownWarps * 32)
    hc_down_kernel(const float* __restrict__ normalized, const __nv_bfloat16* __restrict__ down,
                   const __nv_bfloat16* __restrict__ inject, int tokens, int first_row,
                   float* __restrict__ low, float* __restrict__ inject_weights) {
    __shared__ float partial[kDownWarps][kColumnChunk];
    const int row   = first_row + static_cast<int>(blockIdx.x);
    const int t0    = blockIdx.y * kColumnChunk;
    const int count = min(kColumnChunk, tokens - t0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const __nv_bfloat16* weights = row < G::kLowrank
                                       ? down + static_cast<std::int64_t>(row) * G::kWidth
                                       : inject + static_cast<std::int64_t>(row - G::kLowrank) * G::kWidth;
    const int first              = warp * G::kDownSlice;
    float acc[kColumnChunk]      = {};
#pragma unroll
    for (int i = 0; i < G::kDownSlice / 256; ++i) {
        const int k = first + 8 * (lane + 32 * i);
        float w[8];
        unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(weights + k)), w);
#pragma unroll
        for (int j = 0; j < kColumnChunk; ++j) {
            if (j < count) {
                float x[8];
                load_f32x8(normalized + static_cast<std::int64_t>(t0 + j) * G::kWidth + k, x);
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc[j] = fmaf(w[e], x[e], acc[j]); }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kColumnChunk; ++j) {
        const float v = warp_sum(acc[j]);
        if (lane == 0) { partial[warp][j] = v; }
    }
    __syncthreads();
    if (warp != 0 || lane >= count) { return; }
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < kDownWarps; ++w) { v += partial[w][lane]; }
    v /= kStreams;
    const int t = t0 + lane;
    if (row < G::kLowrank) {
        low[static_cast<std::int64_t>(t) * G::kLowrank + row] = v * sigmoid_f(v);
    } else {
        inject_weights[static_cast<std::int64_t>(t) * kStreams + row - G::kLowrank] =
            2.0f * sigmoid_f(v);
    }
}

// The narrow form of hc_down_kernel for T tokens (all of them): one block per kDownRows rows of
// [down; inject] (`rows` of them), each warp a G::kDownSlice-wide slice of every row. A thread loads
// its rows' weight vectors first and each activation vector once for all of them; every row
// accumulates in the same order as hc_down_kernel, so the two agree bit for bit.
template <class G, int T>
__global__ void __launch_bounds__(kDownWarps * 32)
    hc_down_narrow_kernel(const float* __restrict__ normalized,
                          const __nv_bfloat16* __restrict__ down,
                          const __nv_bfloat16* __restrict__ inject, int rows,
                          float* __restrict__ low, float* __restrict__ inject_weights) {
    __shared__ float partial[kDownWarps][kDownRows][T];
    const int row0 = static_cast<int>(blockIdx.x) * kDownRows;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int first = warp * G::kDownSlice;
    uint4 w[kDownRows][G::kDownVectors];
#pragma unroll
    for (int r = 0; r < kDownRows; ++r) {
        const int row = min(row0 + r, rows - 1);
        const __nv_bfloat16* weights =
            row < G::kLowrank ? down + static_cast<std::int64_t>(row) * G::kWidth
                           : inject + static_cast<std::int64_t>(row - G::kLowrank) * G::kWidth;
#pragma unroll
        for (int i = 0; i < G::kDownVectors; ++i) {
            w[r][i] = __ldg(reinterpret_cast<const uint4*>(weights + first + 8 * (lane + 32 * i)));
        }
    }
    float acc[kDownRows][T] = {};
#pragma unroll
    for (int i = 0; i < G::kDownVectors; ++i) {
        const int k = first + 8 * (lane + 32 * i);
#pragma unroll
        for (int j = 0; j < T; ++j) {
            float x[8];
            load_f32x8(normalized + static_cast<std::int64_t>(j) * G::kWidth + k, x);
#pragma unroll
            for (int r = 0; r < kDownRows; ++r) {
                float v[8];
                unpack_bf16x8(w[r][i], v);
#pragma unroll
                for (int e = 0; e < 8; ++e) { acc[r][j] = fmaf(v[e], x[e], acc[r][j]); }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kDownRows; ++r) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float v = warp_sum(acc[r][j]);
            if (lane == 0) { partial[warp][r][j] = v; }
        }
    }
    __syncthreads();
    if (threadIdx.x >= kDownRows * T) { return; }
    const int r = threadIdx.x / T, t = threadIdx.x % T;
    const int row = row0 + r;
    if (row >= rows) { return; }
    float v = 0.0f;
#pragma unroll
    for (int w8 = 0; w8 < kDownWarps; ++w8) { v += partial[w8][r][t]; }
    v /= kStreams;
    if (row < G::kLowrank) {
        low[static_cast<std::int64_t>(t) * G::kLowrank + row] = v * sigmoid_f(v);
    } else {
        inject_weights[static_cast<std::int64_t>(t) * kStreams + row - G::kLowrank] =
            2.0f * sigmoid_f(v);
    }
}

// One block per eight consecutive hidden indices, for T tokens (all of them), one warp per stream
// c: the eight gate rows c * hidden + d of `up` are contiguous (each lowrank wide), four lanes on
// each, their weight vectors loaded before the products and the low-rank input staged in shared
// memory. Then mixed[d] = (1/n) sum_c sigmoid(gate_c) xn[c, d].
template <class G, int T>
__global__ void __launch_bounds__(kStreams * 32)
    hc_up_mix_kernel(const float* __restrict__ normalized, const float* __restrict__ low,
                     const __nv_bfloat16* __restrict__ up, __nv_bfloat16* __restrict__ mixed) {
    constexpr int kVectors = G::kUpVectors / kUpLanes;
    __shared__ float gated[kStreams][kUpRows][T];
    __shared__ __align__(16) float staged[T][G::kLowrank];
    const int c    = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane / kUpLanes, part = lane % kUpLanes;
    const int d0                 = blockIdx.x * kUpRows;
    const int d                  = d0 + r;
    const __nv_bfloat16* weights = up + static_cast<std::int64_t>(c * G::kHidden + d) * G::kLowrank;
    uint4 w[kVectors];
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
        w[i] = __ldg(reinterpret_cast<const uint4*>(weights + 8 * (part + kUpLanes * i)));
    }
    for (int i = threadIdx.x; i < T * G::kLowrank / 4; i += kStreams * 32) {
        reinterpret_cast<float4*>(&staged[0][0])[i] = reinterpret_cast<const float4*>(low)[i];
    }
    __syncthreads();
    float acc[T] = {};
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
        const int v = part + kUpLanes * i;
        float wf[8];
        unpack_bf16x8(w[i], wf);
#pragma unroll
        for (int j = 0; j < T; ++j) {
            float x[8];
            load_f32x8(&staged[j][8 * v], x);
#pragma unroll
            for (int e = 0; e < 8; ++e) { acc[j] = fmaf(wf[e], x[e], acc[j]); }
        }
    }
#pragma unroll
    for (int j = 0; j < T; ++j) {
        acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 1);
        acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 2);
        if (part == 0) {
            gated[c][r][j] = sigmoid_f(acc[j]) *
                             normalized[static_cast<std::int64_t>(j) * G::kWidth + c * G::kHidden + d];
        }
    }
    __syncthreads();
    if (threadIdx.x >= kUpRows * T) { return; }
    const int row = threadIdx.x / T, j = threadIdx.x % T;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) { sum += gated[s][row][j]; }
    mixed[static_cast<std::int64_t>(j) * G::kHidden + d0 + row] = __float2bfloat16_rn(sum / kStreams);
}

// Two codes of a 16-bit word as floats: each two's-complement byte, biased by 128, becomes the low
// mantissa byte of 2^23, which leaves 2^23 + 128 + q exactly.
__device__ __forceinline__ float2 q8_pair(unsigned word) {
    const unsigned biased = word ^ 0x8080u;
    return make_float2(__uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7540)) - 8388736.0f,
                       __uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7541)) - 8388736.0f);
}

// A block in shared memory as its 32 values d * q.
__device__ __forceinline__ void decode_q8(const std::uint8_t* block, float (&w)[kQ8Values]) {
    const auto* words = reinterpret_cast<const unsigned short*>(block);
    const float d     = __half2float(__ushort_as_half(words[0]));
#pragma unroll
    for (int i = 0; i < kQ8Values / 2; ++i) {
        const float2 q = q8_pair(words[1 + i]);
        w[2 * i]       = q.x * d;
        w[2 * i + 1]   = q.y * d;
    }
}

// Values 4 quad .. 4 quad + 3 of a block in shared memory, d * q exact.
__device__ __forceinline__ float4 decode_q8x4(const std::uint8_t* block, int quad) {
    const auto* words = reinterpret_cast<const unsigned short*>(block);
    const float d     = __half2float(__ushort_as_half(words[0]));
    const float2 lo = q8_pair(words[1 + 2 * quad]), hi = q8_pair(words[2 + 2 * quad]);
    return make_float4(lo.x * d, lo.y * d, hi.x * d, hi.y * d);
}

__device__ __forceinline__ float dot4(const float4& w, const float4& x, float sum) {
    sum = fmaf(w.x, x.x, sum);
    sum = fmaf(w.y, x.y, sum);
    sum = fmaf(w.z, x.z, sum);
    return fmaf(w.w, x.w, sum);
}

// A run's three 16-byte vectors per lane (the third only on four lanes).
struct Q8Run {
    uint4 v[3];
};

__device__ __forceinline__ Q8Run load_q8_run(const std::uint8_t* run, int lane) {
    const auto* src = reinterpret_cast<const uint4*>(run);
    Q8Run out;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int at = lane + 32 * i;
        out.v[i]     = at < kQ8RunVectors ? __ldg(src + at) : uint4{};
    }
    return out;
}

__device__ __forceinline__ void store_q8_run(const Q8Run& run, std::uint8_t* staged, int lane) {
    auto* dst = reinterpret_cast<uint4*>(staged);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int at = lane + 32 * i;
        if (at < kQ8RunVectors) { dst[at] = run.v[i]; }
    }
}

// Four signed int8 codes of a 32-bit word as float4: each byte biased by 128 becomes the low
// mantissa byte of 2^23, leaving 2^23 + 128 + q exactly.
__device__ __forceinline__ float4 q8_quad(unsigned word) {
    const unsigned b = word ^ 0x80808080u;
    return make_float4(__uint_as_float(__byte_perm(b, 0x4B000000u, 0x7540)) - 8388736.0f,
                       __uint_as_float(__byte_perm(b, 0x4B000000u, 0x7541)) - 8388736.0f,
                       __uint_as_float(__byte_perm(b, 0x4B000000u, 0x7542)) - 8388736.0f,
                       __uint_as_float(__byte_perm(b, 0x4B000000u, 0x7543)) - 8388736.0f);
}

// Cache-streaming 16-byte load for one-shot weight matrices, keeping activations pinned in L2.
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// Coalesced zero-smem Q8_0 down/inject GEMV: four lanes per 32-value block (8 contiguous floats
// = 2 float4 loads per lane, 8 blocks/step per warp), DownRows rows sharing each activation load
// in exact FP32. When low_q/low_d/group_done are supplied (G::kLowrank == 256, DownRows == 2), the
// last CTA of each 32-row group also quantizes its 32 `low` outputs into q8_1 for hc_up_mix_q8_dp4a.
template <class G, int T, int DownRows>
__global__ void __launch_bounds__(G::kDownQ8FastWarps * 32)
    hc_down_narrow_q8_kernel(const float* __restrict__ normalized,
                             const std::uint8_t* __restrict__ down,
                             const std::uint8_t* __restrict__ inject, int rows,
                             float* __restrict__ low, float* __restrict__ inject_weights,
                             int* __restrict__ low_q = nullptr, float* __restrict__ low_d = nullptr,
                             unsigned* __restrict__ group_done = nullptr) {
    constexpr int kWarps         = G::kDownQ8FastWarps;
    constexpr int kBlocksPerStep = 8; // 32 lanes / 4 lanes per block
    constexpr int kSteps         = (G::kWidth / kQ8Values) / (kWarps * kBlocksPerStep);
    static_assert(kSteps * kWarps * kBlocksPerStep * kQ8Values == G::kWidth);
    __shared__ float partial[kWarps][DownRows][T];
    const int row0     = static_cast<int>(blockIdx.x) * DownRows;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int b_in     = lane >> 2;
    const int sub      = lane & 3;
    const bool odd_blk = (b_in & 1) != 0;

    const std::uint8_t* rb[DownRows];
#pragma unroll
    for (int r = 0; r < DownRows; ++r) {
        const int row = min(row0 + r, rows - 1);
        rb[r]         = row < G::kLowrank
                            ? down + std::int64_t(row) * G::kDownQ8RowBytes
                            : inject + std::int64_t(row - G::kLowrank) * G::kDownQ8RowBytes;
    }

    float acc[DownRows][T] = {};
#pragma unroll
    for (int st = 0; st < kSteps; ++st) {
        const int blk  = (warp * kSteps + st) * kBlocksPerStep + b_in;
        const int elem = blk * kQ8Values + sub * 8;
        if constexpr (T >= 4) {
            float d[DownRows];
            float4 q0[DownRows], q1[DownRows];
#pragma unroll
            for (int r = 0; r < DownRows; ++r) {
                const std::uint8_t* bp = rb[r] + std::int64_t(blk) * kQ8Bytes;
                d[r]                   = __half2float(__ldg(reinterpret_cast<const __half*>(bp)));
                std::uint32_t qw0, qw1;
                if (odd_blk) {
                    const auto* w = reinterpret_cast<const std::uint32_t*>(bp + 2 + 8 * sub);
                    qw0           = __ldg(w);
                    qw1           = __ldg(w + 1);
                } else {
                    const auto* w          = reinterpret_cast<const std::uint32_t*>(bp + 8 * sub);
                    const std::uint32_t a0 = __ldg(w), a1 = __ldg(w + 1), a2 = __ldg(w + 2);
                    qw0                    = __funnelshift_rc(a0, a1, 16);
                    qw1                    = __funnelshift_rc(a1, a2, 16);
                }
                q0[r] = q8_quad(qw0);
                q1[r] = q8_quad(qw1);
            }
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const float* xp = normalized + std::int64_t(j) * G::kWidth + elem;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
#pragma unroll
                for (int r = 0; r < DownRows; ++r) {
                    const float raw = dot4(q1[r], x1, dot4(q0[r], x0, 0.0f));
                    acc[r][j]       = fmaf(d[r], raw, acc[r][j]);
                }
            }
        } else {
            float4 x0[T], x1[T];
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const float* xp = normalized + std::int64_t(j) * G::kWidth + elem;
                x0[j]           = __ldg(reinterpret_cast<const float4*>(xp));
                x1[j]           = __ldg(reinterpret_cast<const float4*>(xp + 4));
            }
#pragma unroll
            for (int r = 0; r < DownRows; ++r) {
                const std::uint8_t* bp = rb[r] + std::int64_t(blk) * kQ8Bytes;
                const float d          = __half2float(__ldg(reinterpret_cast<const __half*>(bp)));
                std::uint32_t qw0, qw1;
                if (odd_blk) {
                    const auto* w = reinterpret_cast<const std::uint32_t*>(bp + 2 + 8 * sub);
                    qw0           = __ldg(w);
                    qw1           = __ldg(w + 1);
                } else {
                    const auto* w          = reinterpret_cast<const std::uint32_t*>(bp + 8 * sub);
                    const std::uint32_t a0 = __ldg(w), a1 = __ldg(w + 1), a2 = __ldg(w + 2);
                    qw0                    = __funnelshift_rc(a0, a1, 16);
                    qw1                    = __funnelshift_rc(a1, a2, 16);
                }
                const float4 q0 = q8_quad(qw0);
                const float4 q1 = q8_quad(qw1);
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    const float raw = dot4(q1, x1[j], dot4(q0, x0[j], 0.0f));
                    acc[r][j]       = fmaf(d, raw, acc[r][j]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < DownRows; ++r) {
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float v = warp_sum(acc[r][j]);
            if (lane == 0) { partial[warp][r][j] = v; }
        }
    }
    __syncthreads();
    if (threadIdx.x < DownRows * T) {
        const int r   = threadIdx.x / T;
        const int t   = threadIdx.x % T;
        const int row = row0 + r;
        if (row < rows) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { v += partial[w][r][t]; }
            v /= kStreams;
            if (row < G::kLowrank) {
                low[static_cast<std::int64_t>(t) * G::kLowrank + row] = v * sigmoid_f(v);
            } else {
                inject_weights[static_cast<std::int64_t>(t) * kStreams + row - G::kLowrank] =
                    2.0f * sigmoid_f(v);
            }
        }
    }
    if constexpr (G::kLowrank == 256 && DownRows == 2) {
        if (low_q != nullptr && blockIdx.x < (G::kLowrank / DownRows)) {
            constexpr int kCtasPerGroup = kQ8Values / DownRows; // 16
            const int g                 = static_cast<int>(blockIdx.x) / kCtasPerGroup;
            __threadfence();
            __syncthreads();
            __shared__ bool is_last;
            if (threadIdx.x == 0) {
                is_last = (atomicAdd(&group_done[g], 1u) == static_cast<unsigned>(kCtasPerGroup - 1));
            }
            __syncthreads();
            if (!is_last) { return; }
            for (int j = warp; j < T; j += kWarps) {
                const float v = __ldcg(low + static_cast<std::int64_t>(j) * G::kLowrank +
                                       g * kQ8Values + lane);
                float amax    = fabsf(v);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                }
                const float sc     = amax * (1.0f / 127.0f);
                const int q        = amax == 0.0f ? 0 : int(static_cast<std::int8_t>(rintf(v / sc)));
                const unsigned q0  = static_cast<unsigned>(q) & 0xFFu;
                const unsigned q1  = __shfl_xor_sync(0xffffffffu, q0, 1) & 0xFFu;
                const unsigned q2  = __shfl_xor_sync(0xffffffffu, q0, 2) & 0xFFu;
                const unsigned q3  = __shfl_xor_sync(0xffffffffu, q0, 3) & 0xFFu;
                if ((lane & 3) == 0) {
                    low_q[j * (G::kLowrank / 4) + g * 8 + (lane >> 2)] =
                        static_cast<int>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
                }
                if (lane == 0) { low_d[j * (G::kLowrank / kQ8Values) + g] = sc; }
            }
        }
    }
}

// SMEM-tiled Split-K Q8_0 down/inject GEMV for G::kLowrank == 256 (hidden 2048, width 8192):
// each CTA computes 8 rows x T tokens over 1/8 of K (one 32-block Q8_0 run = 1,088 B per warp),
// loading weights via coalesced ld.global.cs.v4.u32 and staging normalized in bank-conflict-free
// SMEM (4x less L2 traffic, 4x more active warps on Volta, zero warp divergence). The last split
// CTA of each 8-row group deterministically reduces split_partials in split order 0..7 and writes
// low/inject; when low_q is requested, the 4th 8-row group of each 32-row block quantizes low.
template <class G, int T>
__global__ void __launch_bounds__(G::kDownQ8SmemRows * 32)
    hc_down_smem_q8_kernel(const float* __restrict__ normalized,
                           const std::uint8_t* __restrict__ down,
                           const std::uint8_t* __restrict__ inject, int rows,
                           float* __restrict__ low, float* __restrict__ inject_weights,
                           float* __restrict__ split_partials, int* __restrict__ low_q,
                           float* __restrict__ low_d, unsigned* __restrict__ group_done) {
    static_assert(G::kLowrank == 256 && G::kWidth == 8192);
    constexpr int kRows    = G::kDownQ8SmemRows;   // 8
    constexpr int kSplits  = kDownQ8SmemSplits; // 8
    constexpr int kChunks  = 4;                    // 4 x 8 blocks = 32 blocks (1 Q8 run)
    constexpr int kThreads = kRows * 32;           // 256
    __shared__ __align__(16) std::uint8_t w_smem[kRows][kQ8RunBytes + 16];
    __shared__ __align__(16) float x_smem[T][8][36];
    __shared__ bool is_last;

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int b_in  = lane >> 2; // 0..7
    const int sub   = lane & 3;  // 0..3
    const int row0  = static_cast<int>(blockIdx.x) * kRows;
    const int row   = min(row0 + warp, rows - 1);
    const int split = static_cast<int>(blockIdx.y);

    const std::uint8_t* row_ptr =
        row < G::kLowrank ? (down + std::int64_t(row) * G::kDownQ8RowBytes)
                          : (inject + std::int64_t(row - G::kLowrank) * G::kDownQ8RowBytes);
    const auto* w_src = reinterpret_cast<const uint4*>(row_ptr + std::int64_t(split) * kQ8RunBytes);
    uint4 wv[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int at = lane + 32 * i;
        wv[i]        = at < kQ8RunVectors ? ld_cs_u4(w_src + at) : uint4{};
    }

    const auto load_x_chunk = [&](int chunk) {
        const int elem_base = split * (32 * kQ8Values) + chunk * 256;
#pragma unroll
        for (int idx = tid; idx < T * 64; idx += kThreads) {
            const int jt    = idx >> 6;
            const int v4    = idx & 63;
            const int blk8  = v4 >> 3;
            const int off32 = (v4 & 7) << 2;
            *reinterpret_cast<float4*>(&x_smem[jt][blk8][off32]) = __ldg(
                reinterpret_cast<const float4*>(normalized + std::int64_t(jt) * G::kWidth +
                                                elem_base + v4 * 4));
        }
    };

    load_x_chunk(0);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int at = lane + 32 * i;
        if (at < kQ8RunVectors) { reinterpret_cast<uint4*>(w_smem[warp])[at] = wv[i]; }
    }
    __syncthreads();

    float acc[T] = {};
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int blk_off       = (c * 8 + b_in) * kQ8Bytes;
        const float d           = __half2float(*reinterpret_cast<const __half*>(w_smem[warp] + blk_off));
        const int q_off         = blk_off + 2 + 8 * sub;
        const auto* qw          = reinterpret_cast<const std::uint32_t*>(w_smem[warp]) + (q_off >> 2);
        const unsigned sk       = static_cast<unsigned>((q_off & 2) * 8);
        const std::uint32_t u0  = qw[0], u1 = qw[1], u2 = qw[2];
        const float4 q0         = q8_quad(__funnelshift_rc(u0, u1, sk));
        const float4 q1         = q8_quad(__funnelshift_rc(u1, u2, sk));
#pragma unroll
        for (int j = 0; j < T; ++j) {
            const float4 x0 = *reinterpret_cast<const float4*>(&x_smem[j][b_in][sub * 8]);
            const float4 x1 = *reinterpret_cast<const float4*>(&x_smem[j][b_in][sub * 8 + 4]);
            const float raw = dot4(q1, x1, dot4(q0, x0, 0.0f));
            acc[j]          = fmaf(d, raw, acc[j]);
        }
        if (c + 1 < kChunks) {
            __syncthreads();
            load_x_chunk(c + 1);
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < T; ++j) {
        const float v = warp_sum(acc[j]);
        if (lane == 0 && (row0 + warp) < rows) {
            split_partials[(std::int64_t(row0 + warp) * kSplits + split) * T + j] = v;
        }
    }
    __threadfence();
    __syncthreads();
    unsigned* split_done = group_done + (G::kLowrank / kQ8Values);
    if (tid == 0) {
        is_last = (atomicAdd(&split_done[blockIdx.x], 1u) == static_cast<unsigned>(kSplits - 1));
    }
    __syncthreads();
    if (!is_last) { return; }
    __threadfence();

    if (tid < kRows * T) {
        const int r       = tid / T;
        const int t       = tid % T;
        const int out_row = row0 + r;
        if (out_row < rows) {
            float v = 0.0f;
#pragma unroll
            for (int s = 0; s < kSplits; ++s) {
                v += __ldcg(&split_partials[(std::int64_t(out_row) * kSplits + s) * T + t]);
            }
            v /= kStreams;
            if (out_row < G::kLowrank) {
                low[std::int64_t(t) * G::kLowrank + out_row] = v * sigmoid_f(v);
            } else {
                inject_weights[std::int64_t(t) * kStreams + out_row - G::kLowrank] =
                    2.0f * sigmoid_f(v);
            }
        }
    }
    if (low_q != nullptr && blockIdx.x < (G::kLowrank / kRows)) {
        constexpr int kCtasPerGroup = kQ8Values / kRows; // 4
        const int g                 = static_cast<int>(blockIdx.x) / kCtasPerGroup;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            is_last = (atomicAdd(&group_done[g], 1u) == static_cast<unsigned>(kCtasPerGroup - 1));
        }
        __syncthreads();
        if (!is_last) { return; }
        __threadfence();
        for (int j = warp; j < T; j += kRows) {
            const float v = __ldcg(low + std::int64_t(j) * G::kLowrank + g * kQ8Values + lane);
            float amax    = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            }
            const float sc    = amax * (1.0f / 127.0f);
            const int q       = amax == 0.0f ? 0 : int(static_cast<std::int8_t>(rintf(v / sc)));
            const unsigned q0 = static_cast<unsigned>(q) & 0xFFu;
            const unsigned q1 = __shfl_xor_sync(0xffffffffu, q0, 1) & 0xFFu;
            const unsigned q2 = __shfl_xor_sync(0xffffffffu, q0, 2) & 0xFFu;
            const unsigned q3 = __shfl_xor_sync(0xffffffffu, q0, 3) & 0xFFu;
            if ((lane & 3) == 0) {
                low_q[j * (G::kLowrank / 4) + g * 8 + (lane >> 2)] =
                    static_cast<int>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
            }
            if (lane == 0) { low_d[j * (G::kLowrank / kQ8Values) + g] = sc; }
        }
    }
}

// Coalesced SMEM-staged dp4a up+mix kernel for G::kLowrank == 256 (Q8_0 up rows): 4 hidden rows
// per CTA (512 CTAs), 1 warp per stream staging its 4 contiguous rows (1,088 B = 68 uint4) via
// ld.global.cs.v4.u32 alongside shared low_q/low_d, then 8 lanes per row = 1 Q8_0 block per lane.
template <class G, int T>
__global__ void __launch_bounds__(kStreams * 32)
    hc_up_mix_q8_dp4a_kernel(const float* __restrict__ normalized, const int* __restrict__ low_q,
                             const float* __restrict__ low_d, const std::uint8_t* __restrict__ up,
                             __nv_bfloat16* __restrict__ mixed) {
    static_assert(G::kLowrank == 256);
    constexpr int kRows    = 4;
    constexpr int kUpBytes = kRows * int(G::kUpQ8RowBytes); // 4 * 272 = 1,088
    constexpr int kUpVecs  = kUpBytes / 16;                 // 68
    static_assert(kUpBytes % 16 == 0);
    __shared__ __align__(16) std::uint8_t up_smem[kStreams][kUpBytes + 16];
    __shared__ __align__(16) int low_q_s[T][64];
    __shared__ float low_d_s[T][8];
    __shared__ float gated[kStreams][kRows][T];
    const int tid  = static_cast<int>(threadIdx.x);
    const int c    = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 3;
    const int b    = lane & 7;
    const int d0   = static_cast<int>(blockIdx.x) * kRows;

    const auto* src =
        reinterpret_cast<const uint4*>(up + std::int64_t(c * G::kHidden + d0) * G::kUpQ8RowBytes);
    uint4 uv[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int at = lane + 32 * i;
        uv[i]        = at < kUpVecs ? ld_cs_u4(src + at) : uint4{};
    }
#pragma unroll
    for (int i = tid; i < T * 16; i += kStreams * 32) {
        reinterpret_cast<int4*>(&low_q_s[0][0])[i] =
            __ldg(reinterpret_cast<const int4*>(low_q) + i);
    }
    if (tid < T * 8) { (&low_d_s[0][0])[tid] = __ldg(low_d + tid); }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int at = lane + 32 * i;
        if (at < kUpVecs) { reinterpret_cast<uint4*>(up_smem[c])[at] = uv[i]; }
    }
    __syncthreads();

    const int blk_off = r * int(G::kUpQ8RowBytes) + b * kQ8Bytes;
    const float d     = __half2float(*reinterpret_cast<const __half*>(up_smem[c] + blk_off));
    const int q_off   = blk_off + 2;
    const auto* qw    = reinterpret_cast<const std::uint32_t*>(up_smem[c]) + (q_off >> 2);
    const unsigned sk = static_cast<unsigned>((q_off & 2) * 8);
    std::uint32_t w[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) { w[i] = qw[i]; }
    int wq[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) { wq[q] = static_cast<int>(__funnelshift_rc(w[q], w[q + 1], sk)); }

    float acc[T];
#pragma unroll
    for (int j = 0; j < T; ++j) {
        const float da = low_d_s[j][b];
        const int4 q0  = *reinterpret_cast<const int4*>(&low_q_s[j][b * 8]);
        const int4 q1  = *reinterpret_cast<const int4*>(&low_q_s[j][b * 8 + 4]);
        int idot       = __dp4a(wq[0], q0.x, 0);
        idot           = __dp4a(wq[1], q0.y, idot);
        idot           = __dp4a(wq[2], q0.z, idot);
        idot           = __dp4a(wq[3], q0.w, idot);
        idot           = __dp4a(wq[4], q1.x, idot);
        idot           = __dp4a(wq[5], q1.y, idot);
        idot           = __dp4a(wq[6], q1.z, idot);
        idot           = __dp4a(wq[7], q1.w, idot);
        acc[j]         = (d * da) * float(idot);
    }
#pragma unroll
    for (int j = 0; j < T; ++j) {
        acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 1);
        acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 2);
        acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 4);
        if (b == 0) {
            gated[c][r][j] =
                sigmoid_f(acc[j]) *
                __ldg(&normalized[static_cast<std::int64_t>(j) * G::kWidth + c * G::kHidden + d0 + r]);
        }
    }
    __syncthreads();
    if (tid >= kRows * T) { return; }
    const int rr = tid / T, j = tid % T;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) { sum += gated[s][rr][j]; }
    mixed[static_cast<std::int64_t>(j) * G::kHidden + d0 + rr] = __float2bfloat16_rn(sum / kStreams);
}

// hc_up_mix_kernel over Q8_0 rows: warp c stages the eight rows c * hidden + d0.. of the CTA via
// ld.global.cs, the low-rank input staged in shared memory; when kLowrank is a multiple of 128
// (e.g. 256, 640), each lane decodes complete 32-value Q8_0 blocks via aligned 32-bit smem loads
// and hoists the FP16 scale once per block.
template <class G, int T>
__global__ void __launch_bounds__(kStreams * 32)
    hc_up_mix_q8_kernel(const float* __restrict__ normalized, const float* __restrict__ low,
                        const std::uint8_t* __restrict__ up, __nv_bfloat16* __restrict__ mixed) {
    constexpr int kLoads = (G::kUpQ8Vectors + 31) / 32;
    __shared__ __align__(16) std::uint8_t staged_rows[kStreams][G::kUpQ8Bytes + 16];
    __shared__ __align__(16) float staged[T][G::kLowrank];
    __shared__ float gated[kStreams][G::kUpQ8Rows][T];
    const int c    = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane / kUpLanes, part = lane % kUpLanes;
    const int d0 = blockIdx.x * G::kUpQ8Rows;
    const auto* src =
        reinterpret_cast<const uint4*>(up + std::int64_t(c * G::kHidden + d0) * G::kUpQ8RowBytes);
    uint4 v[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int at = lane + 32 * i;
        v[i]         = at < G::kUpQ8Vectors ? ld_cs_u4(src + at) : uint4{};
    }
    for (int i = threadIdx.x; i < T * G::kLowrank / 4; i += kStreams * 32) {
        reinterpret_cast<float4*>(&staged[0][0])[i] = reinterpret_cast<const float4*>(low)[i];
    }
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int at = lane + 32 * i;
        if (at < G::kUpQ8Vectors) { reinterpret_cast<uint4*>(staged_rows[c])[at] = v[i]; }
    }
    __syncthreads();
    const int row_byte_off = r * int(G::kUpQ8RowBytes);
    float acc[T] = {};
    if constexpr (G::kLowrank % (kQ8Values * kUpLanes) == 0) {
        constexpr int kBlocksPerLane = G::kLowrank / (kQ8Values * kUpLanes);
#pragma unroll
        for (int m = 0; m < kBlocksPerLane; ++m) {
            const int b        = part + kUpLanes * m;
            const int blk_off  = row_byte_off + b * kQ8Bytes;
            const float d      = __half2float(*reinterpret_cast<const __half*>(staged_rows[c] + blk_off));
            const int q_off    = blk_off + 2;
            const auto* qw     = reinterpret_cast<const std::uint32_t*>(staged_rows[c]) + (q_off >> 2);
            const unsigned sk  = static_cast<unsigned>((q_off & 2) * 8);
            std::uint32_t w[9];
#pragma unroll
            for (int i = 0; i < 9; ++i) { w[i] = qw[i]; }
            float raw[T] = {};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float4 wq = q8_quad(__funnelshift_rc(w[q], w[q + 1], sk));
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    raw[j] = dot4(wq, *reinterpret_cast<const float4*>(&staged[j][b * kQ8Values + 4 * q]),
                                  raw[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < T; ++j) { acc[j] = fmaf(d, raw[j], acc[j]); }
        }
    } else {
        const std::uint8_t* row = staged_rows[c] + row_byte_off;
#pragma unroll
        for (int m = 0; m < G::kLowrank / 4 / kUpLanes; ++m) {
            const int vector = part + kUpLanes * m;
            const float4 w   = decode_q8x4(row + (vector >> 3) * kQ8Bytes, vector & 7);
#pragma unroll
            for (int j = 0; j < T; ++j) {
                acc[j] = dot4(w, *reinterpret_cast<const float4*>(&staged[j][4 * vector]), acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < T; ++j) {
        acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 1);
        acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], 2);
        if (part == 0) {
            gated[c][r][j] = sigmoid_f(acc[j]) *
                             normalized[static_cast<std::int64_t>(j) * G::kWidth + c * G::kHidden + d0 + r];
        }
    }
    __syncthreads();
    if (threadIdx.x >= G::kUpQ8Rows * T) { return; }
    const int rr = threadIdx.x / T, j = threadIdx.x % T;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) { sum += gated[s][rr][j]; }
    mixed[static_cast<std::int64_t>(j) * G::kHidden + d0 + rr] = __float2bfloat16_rn(sum / kStreams);
}

// The wide path's inject rows over Q8_0, kept in FP32 like hc_down_kernel's: CTA (c, chunk) takes
// row c for up to kColumnChunk tokens, warp w its run w, lane l the run's input vectors l + 32 m.
template <class G>
__global__ void __launch_bounds__(G::kDownQ8Warps * 32)
    hc_inject_q8_kernel(const float* __restrict__ normalized, const std::uint8_t* __restrict__ inject,
                        int tokens, float* __restrict__ inject_weights) {
    __shared__ __align__(16) std::uint8_t staged[G::kDownQ8Warps][kQ8RunBytes];
    __shared__ float partial[G::kDownQ8Warps][kColumnChunk];
    const int c     = blockIdx.x;
    const int t0    = blockIdx.y * kColumnChunk;
    const int count = min(kColumnChunk, tokens - t0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    store_q8_run(load_q8_run(inject + std::int64_t(c) * G::kDownQ8RowBytes +
                                 std::int64_t(warp) * kQ8RunBytes,
                             lane),
                 staged[warp], lane);
    __syncwarp();
    float4 w[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int vector = lane + 32 * m;
        w[m]             = decode_q8x4(staged[warp] + (vector >> 3) * kQ8Bytes, vector & 7);
    }
    const float* x0 = normalized + warp * 32 * kQ8Values;
#pragma unroll
    for (int j = 0; j < kColumnChunk; ++j) {
        float v = 0.0f;
        if (j < count) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                v = dot4(w[m],
                         *reinterpret_cast<const float4*>(x0 + std::int64_t(t0 + j) * G::kWidth +
                                                          4 * (lane + 32 * m)),
                         v);
            }
        }
        v = warp_sum(v);
        if (lane == 0) { partial[warp][j] = v; }
    }
    __syncthreads();
    if (warp != 0 || lane >= count) { return; }
    float v = 0.0f;
#pragma unroll
    for (int w8 = 0; w8 < G::kDownQ8Warps; ++w8) { v += partial[w8][lane]; }
    inject_weights[static_cast<std::int64_t>(t0 + lane) * kStreams + c] =
        2.0f * sigmoid_f(v / kStreams);
}

// The wide path's 16-bit operand (BF16, or FP16 on Volta tensor cores) of a Q8_0 matrix: a warp
// per run of 32 blocks, block i's values d * q at out[32 i + k], each lane writing its 64 bytes.
template <class HalfT>
__global__ void __launch_bounds__(256)
    hc_dequantize_q8_kernel(const std::uint8_t* __restrict__ q8, HalfT* __restrict__ out,
                            std::int64_t runs) {
    __shared__ __align__(16) std::uint8_t staged[8][kQ8RunBytes];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const std::int64_t run = std::int64_t(blockIdx.x) * 8 + warp;
    if (run >= runs) { return; }
    store_q8_run(load_q8_run(q8 + run * kQ8RunBytes, lane), staged[warp], lane);
    __syncwarp();
    float w[kQ8Values];
    decode_q8(staged[warp] + lane * kQ8Bytes, w);
    HalfT* dst = out + (run * 32 + lane) * kQ8Values;
#pragma unroll
    for (int i = 0; i < kQ8Values / 4; ++i) {
        store_half4(dst + 4 * i, make_float4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]));
    }
}

__global__ void __launch_bounds__(256)
    hc_bf16_to_fp16_kernel(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out,
                           std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    out[i] = float_to_half<__half>(__bfloat162float(in[i]));
}

// The narrow read's operands: `rows` of [down; inject] (the inject rows only with an inject).
struct NarrowRead {
    const float* normalized;
    const void* down;
    const void* inject;
    int rows;
    const void* up;
    bool down_q8; // down and inject
    bool up_q8;
    float* low;
    float* inject_out;
    __nv_bfloat16* mixed;
    float* split_partials = nullptr;
    int* low_q            = nullptr;
    float* low_d          = nullptr;
    unsigned* group_done  = nullptr;
};

// The narrow read's two GEMVs for T tokens.
template <class G, int T>
void narrow_products(const NarrowRead& a, cudaStream_t stream) {
    const bool use_dp4a_up =
        (G::kLowrank == 256) && a.down_q8 && a.up_q8 && a.low_q != nullptr && a.low_d != nullptr &&
        a.group_done != nullptr;
    if (a.down_q8) {
        if constexpr (G::kLowrank == 256) {
            if (a.split_partials != nullptr && a.group_done != nullptr) {
                const dim3 grid(div_up(a.rows, G::kDownQ8SmemRows), kDownQ8SmemSplits);
                hc_down_smem_q8_kernel<G, T><<<grid, G::kDownQ8SmemRows * 32, 0, stream>>>(
                    a.normalized, static_cast<const std::uint8_t*>(a.down),
                    static_cast<const std::uint8_t*>(a.inject), a.rows, a.low, a.inject_out,
                    a.split_partials, use_dp4a_up ? a.low_q : nullptr,
                    use_dp4a_up ? a.low_d : nullptr, a.group_done);
            } else {
                constexpr int kRows = 2;
                hc_down_narrow_q8_kernel<G, T, kRows>
                    <<<div_up(a.rows, kRows), G::kDownQ8FastWarps * 32, 0, stream>>>(
                        a.normalized, static_cast<const std::uint8_t*>(a.down),
                        static_cast<const std::uint8_t*>(a.inject), a.rows, a.low, a.inject_out,
                        use_dp4a_up ? a.low_q : nullptr, use_dp4a_up ? a.low_d : nullptr,
                        use_dp4a_up ? a.group_done : nullptr);
            }
        } else {
            constexpr int kRows = 2;
            hc_down_narrow_q8_kernel<G, T, kRows>
                <<<div_up(a.rows, kRows), G::kDownQ8FastWarps * 32, 0, stream>>>(
                    a.normalized, static_cast<const std::uint8_t*>(a.down),
                    static_cast<const std::uint8_t*>(a.inject), a.rows, a.low, a.inject_out,
                    use_dp4a_up ? a.low_q : nullptr, use_dp4a_up ? a.low_d : nullptr,
                    use_dp4a_up ? a.group_done : nullptr);
        }
    } else {
        hc_down_narrow_kernel<G, T><<<div_up(a.rows, kDownRows), kDownWarps * 32, 0, stream>>>(
            a.normalized, static_cast<const __nv_bfloat16*>(a.down),
            static_cast<const __nv_bfloat16*>(a.inject), a.rows, a.low, a.inject_out);
    }
    CUDA_CHECK(cudaGetLastError());
    if (a.up_q8) {
        if constexpr (G::kLowrank == 256) {
            if (use_dp4a_up) {
                hc_up_mix_q8_dp4a_kernel<G, T><<<G::kHidden / 4, kStreams * 32, 0, stream>>>(
                    a.normalized, a.low_q, a.low_d, static_cast<const std::uint8_t*>(a.up),
                    a.mixed);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        hc_up_mix_q8_kernel<G, T><<<G::kHidden / G::kUpQ8Rows, kStreams * 32, 0, stream>>>(
            a.normalized, a.low, static_cast<const std::uint8_t*>(a.up), a.mixed);
    } else {
        hc_up_mix_kernel<G, T><<<G::kHidden / kUpRows, kStreams * 32, 0, stream>>>(
            a.normalized, a.low, static_cast<const __nv_bfloat16*>(a.up), a.mixed);
    }
    CUDA_CHECK(cudaGetLastError());
}

// The wide path's activation of the down product, v FP32 [tokens][lowrank]: silu(v / n) in BF16 or
// FP16, the up product's operand.
template <class HalfT>
__global__ void __launch_bounds__(256)
    hc_low_kernel(const float* __restrict__ v, HalfT* __restrict__ low, std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const float x = v[i] / kStreams;
    low[i]        = float_to_half<HalfT>(x * sigmoid_f(x));
}

// The wide path's mix over the up product's gate logits FP32 [tokens][streams * hidden]:
// mixed[d] = (1/n) sum_c sigmoid(gate_c) xn[c, d].
template <class G>
__global__ void __launch_bounds__(256)
    hc_mix_kernel(const float* __restrict__ normalized, const float* __restrict__ gates,
                  __nv_bfloat16* __restrict__ mixed, std::int64_t count) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const std::int64_t t = i / G::kHidden, d = i % G::kHidden;
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
        const std::int64_t at = t * G::kWidth + c * G::kHidden + d;
        sum += sigmoid_f(gates[at]) * normalized[at];
    }
    mixed[i] = __float2bfloat16_rn(sum / kStreams);
}

void check_blas(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("hyper_connection: cuBLAS ") + what + " failed (" +
                                 std::to_string(static_cast<int>(status)) + ")");
    }
}

// One handle per device, created on first use and kept: the stream is set per call.
cublasHandle_t blas_handle() {
    static constexpr int kMaxDevices = 16;
    static cublasHandle_t handles[kMaxDevices]{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= kMaxDevices) {
        throw std::runtime_error("hyper_connection: device index out of range");
    }
    if (handles[device] == nullptr) { check_blas(cublasCreate(&handles[device]), "create"); }
    return handles[device];
}

// C FP32 (m x n, column-major, ldc = m) = A^T B for A stored k-contiguous per output row
// (k x m column-major) and B k-contiguous per token (k x n column-major): BF16 on Ampere+,
// FP16 on Volta tensor cores.
template <class HalfT>
void gemm_half(cudaStream_t stream, int m, int n, int k, const HalfT* a, const HalfT* b, float* c) {
    const cublasHandle_t handle = blas_handle();
    check_blas(cublasSetStream(handle, stream), "set stream");
    const float one = 1.0f, zero = 0.0f;
    constexpr cudaDataType_t kType = std::is_same_v<HalfT, __half> ? CUDA_R_16F : CUDA_R_16BF;
    check_blas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, a, kType, k, b, kType,
                            k, &zero, c, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "GEMM");
}

template <class G, typename Output>
__global__ void __launch_bounds__(256)
    hc_write_kernel(float* __restrict__ stack, const Output* __restrict__ y,
                    const float* __restrict__ inject_weights, std::int64_t elements) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) { return; }
    const std::int64_t d      = i % G::kHidden;
    const std::int64_t column = i / G::kHidden; // t * streams + c
    const std::int64_t t      = column / kStreams;
    stack[i] = fmaf(to_float(y[t * G::kHidden + d]), inject_weights[column], stack[i]);
}

// `streams`, when given, holds each stream's own term in the stack's layout.
template <class G>
__global__ void __launch_bounds__(256)
    hc_expand_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ streams,
                     float* __restrict__ stack, std::int64_t elements) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    // stack element i is stream (i / hidden) % streams of token i / width.
    const std::int64_t token = i / G::kWidth;
    const std::int64_t d     = i % G::kHidden;
    const float shared       = __bfloat162float(x[token * G::kHidden + d]);
    stack[i]                 = streams == nullptr ? shared : __bfloat162float(streams[i]) + shared;
}

// out column t (row pitch `pitch` elements) = the streams' mean, summed in stream order in FP32.
template <class G>
__global__ void __launch_bounds__(256)
    hc_stream_mean_kernel(const float* __restrict__ stack, __nv_bfloat16* __restrict__ out,
                          std::int64_t pitch, std::int64_t elements) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const std::int64_t token = i / G::kHidden;
    const std::int64_t d     = i % G::kHidden;
    const float* column      = stack + token * G::kWidth + d;
    float sum                = column[0];
    for (int c = 1; c < kStreams; ++c) { sum += column[std::int64_t(c) * G::kHidden]; }
    out[token * pitch + d] = __float2bfloat16_rn(sum * (1.0F / kStreams));
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("hyper_connection: ") + message); }
}

bool aligned16(const void* pointer) { return reinterpret_cast<std::uintptr_t>(pointer) % 16 == 0; }

// The kernels read the weights in 16-byte vectors.
void require_norm(const Tensor* tensor, std::int32_t n0, std::int32_t n1, const char* name) {
    require(tensor != nullptr && tensor->data != nullptr && aligned16(tensor->data), name);
    require((tensor->dtype == DType::BF16 || tensor->dtype == DType::FP32) &&
                tensor->is_contiguous() && tensor->ne[0] == n0 && tensor->ne[1] == n1 &&
                tensor->ne[2] == 1 && tensor->ne[3] == 1,
            name);
}

void require_matrix(const HyperConnectionMatrix& matrix, const char* name) {
    require(matrix.data != nullptr && aligned16(matrix.data), name);
}

bool q8(const HyperConnectionMatrix& matrix) {
    return matrix.format == HyperConnectionMatrix::Format::Q8_0;
}

// A Q8_0 matrix of `values` values as BF16 or FP16 in `out`.
template <class HalfT>
void dequantize(const HyperConnectionMatrix& matrix, std::int64_t values, HalfT* out,
                cudaStream_t stream) {
    const std::int64_t runs = values / (32 * kQ8Values);
    hc_dequantize_q8_kernel<HalfT>
        <<<static_cast<unsigned>(div_up(runs, std::int64_t{8})), 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(matrix.data), out, runs);
    CUDA_CHECK(cudaGetLastError());
}

// Calls f with the geometry of `hidden` and `lowrank` (Geometry); anything else is refused.
template <class F>
decltype(auto) with_geometry(std::int32_t streams, std::int32_t hidden, std::int32_t lowrank,
                             F&& f) {
    if (streams == kStreams && hidden == FlashNext::kHidden && lowrank == FlashNext::kLowrank) {
        return f(FlashNext{});
    }
    if (streams == kStreams && hidden == MoeA3B::kHidden && lowrank == MoeA3B::kLowrank) {
        return f(MoeA3B{});
    }
    if (streams == kStreams && hidden == Dense5120::kHidden && lowrank == Dense5120::kLowrank) {
        return f(Dense5120{});
    }
    throw std::invalid_argument("hyper_connection: unsupported geometry (streams 4 with hidden "
                                "2560 and lowrank 320, 2048 and 256, or 5120 and 640 are "
                                "implemented)");
}

// The stack's geometry: its hidden width picks the lowrank.
template <class F> decltype(auto) with_stack(const Tensor& stack, F&& f) {
    require(stack.dtype == DType::FP32 && stack.is_contiguous() && stack.data != nullptr &&
                stack.ne[1] == kStreams && stack.ne[3] == 1,
            "stack must be contiguous FP32 [hidden, 4, tokens]");
    const std::int32_t hidden = stack.ne[0];
    return with_geometry(kStreams, hidden, hidden / 8, std::forward<F>(f));
}

template <class G>
void require_write_inputs(const Tensor& y, const Tensor& inject_weights, std::int32_t tokens) {
    require((y.dtype == DType::BF16 || y.dtype == DType::FP32) && y.is_contiguous() &&
                y.data != nullptr && y.ne[0] == G::kHidden && y.ne[1] == tokens &&
                y.ne[2] == 1 && y.ne[3] == 1,
            "y must be contiguous BF16 or FP32 [hidden, tokens]");
    require(inject_weights.dtype == DType::FP32 && inject_weights.is_contiguous() &&
                inject_weights.data != nullptr && inject_weights.ne[0] == kStreams &&
                inject_weights.ne[1] == tokens && inject_weights.ne[2] == 1 &&
                inject_weights.ne[3] == 1,
            "inject weights must be contiguous FP32 [4, tokens]");
}

template <class G, class HalfT = __nv_bfloat16>
void normalize(const Tensor& stack, const Tensor* y, const Tensor* previous_inject,
               const Tensor& norm, float eps, bool unit_offset, float* normalized,
               HalfT* normalized_half, cudaStream_t stream, unsigned* group_done = nullptr) {
    auto* xs = static_cast<float*>(stack.data);
    const auto norm_p = direct_weight(norm);
    const dim3 grid(kStreams, stack.ne[2]);
    if (y == nullptr) {
        hc_norm_kernel<G, false, float, HalfT><<<grid, G::kNormThreads, 0, stream>>>(
            xs, nullptr, nullptr, norm_p, eps, unit_offset, normalized, normalized_half,
            group_done);
    } else if (y->dtype == DType::FP32) {
        hc_norm_kernel<G, true, float, HalfT><<<grid, G::kNormThreads, 0, stream>>>(
            xs, static_cast<const float*>(y->data),
            static_cast<const float*>(previous_inject->data), norm_p, eps, unit_offset, normalized,
            normalized_half, group_done);
    } else {
        hc_norm_kernel<G, true, __nv_bfloat16, HalfT><<<grid, G::kNormThreads, 0, stream>>>(
            xs, static_cast<const __nv_bfloat16*>(y->data),
            static_cast<const float*>(previous_inject->data), norm_p, eps, unit_offset, normalized,
            normalized_half, group_done);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class G> std::size_t read_workspace_bytes(std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::FP32, {G::kWidth, tokens});
    (void)layout.alloc(DType::FP32, {G::kLowrank, tokens});
    (void)layout.alloc(DType::FP32, {kStreams, tokens});
    if constexpr (G::kLowrank == 256) {
        if (tokens <= kColumnChunk) {
            (void)layout.alloc(DType::FP32,
                               {kDownQ8SmemSplits * (G::kLowrank + kStreams), tokens});
            (void)layout.alloc(DType::I32, {G::kLowrank / 4, tokens});
            (void)layout.alloc(DType::FP32, {G::kLowrank / kQ8Values, tokens});
            (void)layout.alloc(DType::I32, {G::kDownQ8Counters});
        }
    }
    if (tokens > kColumnChunk) {
        (void)layout.alloc(DType::BF16, {G::kWidth, tokens});
        (void)layout.alloc(DType::BF16, {G::kLowrank, tokens});
        (void)layout.alloc(DType::FP32, {G::kWidth, tokens});
        // Q8_0 matrices' BF16 operands of the tensor-core products: down and up.
        (void)layout.alloc(DType::BF16, {G::kWidth, G::kLowrank});
        (void)layout.alloc(DType::BF16, {G::kLowrank, G::kWidth});
    }
    return layout.peak_bytes(1);
}

template <class G>
void read(const Tensor& stack, const Tensor* y, const Tensor* previous_inject,
          const HyperConnectionWeights& weights, float eps, WorkspaceArena& workspace,
          Tensor& mixed, Tensor* inject_weights, cudaStream_t stream) {
    require(aligned16(stack.data), "the read's stack must be 16-byte aligned");
    const std::int32_t tokens = stack.ne[2];
    require(tokens > 0, "tokens must be positive");
    if (y != nullptr) { require_write_inputs<G>(*y, *previous_inject, tokens); }
    require(eps > 0.0f, "eps must be positive");
    require_norm(weights.norm, G::kWidth, 1, "norm must be BF16 or FP32 [streams * hidden]");
    require_matrix(weights.down, "down must be a 16-byte aligned [streams * hidden, lowrank]");
    require_matrix(weights.up, "up must be a 16-byte aligned [lowrank, streams * hidden]");
    const bool has_inject = weights.inject.data != nullptr;
    require(has_inject == (inject_weights != nullptr),
            "inject weights and their output come together");
    if (has_inject) {
        require_matrix(weights.inject, "inject must be a 16-byte aligned [streams * hidden, 4]");
        require(inject_weights->dtype == DType::FP32 && inject_weights->is_contiguous() &&
                    inject_weights->data != nullptr && inject_weights->ne[0] == kStreams &&
                    inject_weights->ne[1] == tokens,
                "inject output must be contiguous FP32 [4, tokens]");
    }
    require(mixed.dtype == DType::BF16 && mixed.is_contiguous() && mixed.data != nullptr &&
                mixed.ne[0] == G::kHidden && mixed.ne[1] == tokens,
            "mixed must be contiguous BF16 [hidden, tokens]");

    auto scope         = workspace.scope();
    Tensor normalized  = workspace.alloc(DType::FP32, {G::kWidth, tokens});
    Tensor low         = workspace.alloc(DType::FP32, {G::kLowrank, tokens});
    Tensor scratch     = workspace.alloc(DType::FP32, {kStreams, tokens});
    float* inject_out  = inject_weights != nullptr ? static_cast<float*>(inject_weights->data)
                                                   : static_cast<float*>(scratch.data);

    auto* normalized_p   = static_cast<float*>(normalized.data);
    const int chunks     = div_up(tokens, kColumnChunk);
    if (tokens > kColumnChunk) {
        const auto run_wide = [&]<class HalfT>() {
            constexpr DType kHalfDType =
                std::is_same_v<HalfT, __half> ? DType::FP16 : DType::BF16;
            Tensor normalized_half = workspace.alloc(kHalfDType, {G::kWidth, tokens});
            Tensor low_half        = workspace.alloc(kHalfDType, {G::kLowrank, tokens});
            Tensor products        = workspace.alloc(DType::FP32, {G::kWidth, tokens});
            auto* xn16             = static_cast<HalfT*>(normalized_half.data);
            auto* low16            = static_cast<HalfT*>(low_half.data);
            auto* products_p       = static_cast<float*>(products.data);
            const auto operand = [&](const HyperConnectionMatrix& matrix, std::int32_t n0,
                                     std::int32_t n1) -> const HalfT* {
                const std::int64_t elems = std::int64_t(n0) * n1;
                if (!q8(matrix)) {
                    if constexpr (std::is_same_v<HalfT, __nv_bfloat16>) {
                        return static_cast<const __nv_bfloat16*>(matrix.data);
                    } else {
                        auto* out = static_cast<__half*>(workspace.alloc(DType::FP16, {n0, n1}).data);
                        hc_bf16_to_fp16_kernel<<<static_cast<unsigned>(div_up(elems, std::int64_t{256})),
                                                 256, 0, stream>>>(
                            static_cast<const __nv_bfloat16*>(matrix.data), out, elems);
                        CUDA_CHECK(cudaGetLastError());
                        return out;
                    }
                }
                auto* out = static_cast<HalfT*>(workspace.alloc(kHalfDType, {n0, n1}).data);
                dequantize<HalfT>(matrix, elems, out, stream);
                return out;
            };
            const HalfT* down_w = operand(weights.down, G::kWidth, G::kLowrank);
            const HalfT* up_w   = operand(weights.up, G::kLowrank, G::kWidth);
            normalize<G, HalfT>(stack, y, previous_inject, *weights.norm, eps, weights.unit_offset,
                                normalized_p, xn16, stream);
            if (has_inject && q8(weights.inject)) {
                hc_inject_q8_kernel<G><<<dim3(kStreams, chunks), G::kDownQ8Warps * 32, 0, stream>>>(
                    normalized_p, static_cast<const std::uint8_t*>(weights.inject.data), tokens,
                    inject_out);
                CUDA_CHECK(cudaGetLastError());
            } else if (has_inject) {
                hc_down_kernel<G><<<dim3(kStreams, chunks), kDownWarps * 32, 0, stream>>>(
                    normalized_p, nullptr, static_cast<const __nv_bfloat16*>(weights.inject.data),
                    tokens, G::kLowrank, nullptr, inject_out);
                CUDA_CHECK(cudaGetLastError());
            }
            // v [tokens][lowrank] = down . xn, then low = silu(v / n); the gate logits
            // [tokens][streams * hidden] = up . low reuse the same plane.
            gemm_half<HalfT>(stream, G::kLowrank, tokens, G::kWidth, down_w, xn16, products_p);
            const std::int64_t low_count = std::int64_t(G::kLowrank) * tokens;
            hc_low_kernel<HalfT><<<static_cast<unsigned>(div_up(low_count, std::int64_t{256})), 256,
                                   0, stream>>>(products_p, low16, low_count);
            CUDA_CHECK(cudaGetLastError());
            gemm_half<HalfT>(stream, G::kWidth, tokens, G::kLowrank, up_w, low16, products_p);
            const std::int64_t mixed_count = std::int64_t(G::kHidden) * tokens;
            hc_mix_kernel<G><<<static_cast<unsigned>(div_up(mixed_count, std::int64_t{256})), 256,
                               0, stream>>>(normalized_p, products_p,
                                            static_cast<__nv_bfloat16*>(mixed.data), mixed_count);
            CUDA_CHECK(cudaGetLastError());
        };
        if (current_device_volta()) {
            run_wide.template operator()<__half>();
        } else {
            run_wide.template operator()<__nv_bfloat16>();
        }
        return;
    }
    float* split_partials_p = nullptr;
    int* low_q_p            = nullptr;
    float* low_d_p          = nullptr;
    unsigned* group_done    = nullptr;
    if constexpr (G::kLowrank == 256) {
        if (q8(weights.down)) {
            split_partials_p = static_cast<float*>(
                workspace.alloc(DType::FP32,
                                {kDownQ8SmemSplits * (G::kLowrank + kStreams), tokens})
                    .data);
            if (q8(weights.up)) {
                low_q_p = static_cast<int*>(workspace.alloc(DType::I32, {G::kLowrank / 4, tokens}).data);
                low_d_p = static_cast<float*>(
                    workspace.alloc(DType::FP32, {G::kLowrank / kQ8Values, tokens}).data);
            }
            group_done = static_cast<unsigned*>(workspace.alloc(DType::I32, {G::kDownQ8Counters}).data);
        }
    }
    normalize<G, __nv_bfloat16>(stack, y, previous_inject, *weights.norm, eps, weights.unit_offset,
                                normalized_p, static_cast<__nv_bfloat16*>(nullptr), stream,
                                group_done);
    // The inject rows join the down GEMV when they share its format; an inject of the other
    // format (a BF16 prompt injection beside Q8_0 matrices) runs as the wide path's inject rows.
    const bool joined = has_inject && q8(weights.inject) == q8(weights.down);
    if (has_inject && !joined) {
        if (q8(weights.inject)) {
            hc_inject_q8_kernel<G><<<dim3(kStreams, 1), G::kDownQ8Warps * 32, 0, stream>>>(
                normalized_p, static_cast<const std::uint8_t*>(weights.inject.data), tokens,
                inject_out);
        } else {
            hc_down_kernel<G><<<dim3(kStreams, 1), kDownWarps * 32, 0, stream>>>(
                normalized_p, nullptr, static_cast<const __nv_bfloat16*>(weights.inject.data),
                tokens, G::kLowrank, nullptr, inject_out);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    const NarrowRead read{.normalized = normalized_p,
                          .down       = weights.down.data,
                          .inject     = joined ? weights.inject.data : nullptr,
                          .rows       = G::kLowrank + (joined ? kStreams : 0),
                          .up         = weights.up.data,
                          .down_q8    = q8(weights.down),
                          .up_q8      = q8(weights.up),
                          .low            = static_cast<float*>(low.data),
                          .inject_out     = inject_out,
                          .mixed          = static_cast<__nv_bfloat16*>(mixed.data),
                          .split_partials = split_partials_p,
                          .low_q          = low_q_p,
                          .low_d          = low_d_p,
                          .group_done     = group_done};
    switch (tokens) {
    case 1: return narrow_products<G, 1>(read, stream);
    case 2: return narrow_products<G, 2>(read, stream);
    case 3: return narrow_products<G, 3>(read, stream);
    case 4: return narrow_products<G, 4>(read, stream);
    case 5: return narrow_products<G, 5>(read, stream);
    case 6: return narrow_products<G, 6>(read, stream);
    case 7: return narrow_products<G, 7>(read, stream);
    default: return narrow_products<G, 8>(read, stream);
    }
}

template <class G>
void write(Tensor& stack, const Tensor& y, const Tensor& inject_weights, cudaStream_t stream) {
    const std::int32_t tokens = stack.ne[2];
    require(tokens > 0, "tokens must be positive");
    require_write_inputs<G>(y, inject_weights, tokens);
    const std::int64_t elements = static_cast<std::int64_t>(G::kWidth) * tokens;
    const auto blocks = static_cast<unsigned>(div_up(elements, std::int64_t{256}));
    if (y.dtype == DType::FP32) {
        hc_write_kernel<G><<<blocks, 256, 0, stream>>>(
            static_cast<float*>(stack.data), static_cast<const float*>(y.data),
            static_cast<const float*>(inject_weights.data), elements);
    } else {
        hc_write_kernel<G><<<blocks, 256, 0, stream>>>(
            static_cast<float*>(stack.data), static_cast<const __nv_bfloat16*>(y.data),
            static_cast<const float*>(inject_weights.data), elements);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void expand(const Tensor& x, const Tensor* streams, Tensor& stack, cudaStream_t stream) {
    const std::int32_t tokens = stack.ne[2];
    require(tokens > 0, "tokens must be positive");
    require(x.dtype == DType::BF16 && x.is_contiguous() && x.data != nullptr &&
                x.ne[0] == G::kHidden && x.ne[1] == tokens,
            "x must be contiguous BF16 [hidden, tokens]");
    if (streams != nullptr) {
        require(streams->dtype == DType::BF16 && streams->is_contiguous() &&
                    streams->data != nullptr && streams->ne[0] == G::kHidden &&
                    streams->ne[1] == kStreams && streams->ne[2] == tokens && streams->ne[3] == 1,
                "streams must be contiguous BF16 [hidden, 4, tokens]");
    }
    const std::int64_t elements = static_cast<std::int64_t>(G::kWidth) * tokens;
    hc_expand_kernel<G><<<static_cast<unsigned>(div_up(elements, std::int64_t{256})), 256, 0,
                          stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        streams != nullptr ? static_cast<const __nv_bfloat16*>(streams->data) : nullptr,
        static_cast<float*>(stack.data), elements);
    CUDA_CHECK(cudaGetLastError());
}

template <class G> void stream_mean(const Tensor& stack, Tensor& out, cudaStream_t stream) {
    const std::int32_t tokens = stack.ne[2];
    require(tokens > 0, "tokens must be positive");
    require(out.dtype == DType::BF16 && out.data != nullptr && out.ne[0] == G::kHidden &&
                out.ne[1] == tokens && out.ne[2] == 1 && out.ne[3] == 1 && out.nb[0] == 2 &&
                out.nb[1] >= std::int64_t(G::kHidden) * 2 && out.nb[1] % 2 == 0,
            "out must be BF16 [hidden, tokens] with contiguous columns");
    const std::int64_t elements = std::int64_t(G::kHidden) * tokens;
    hc_stream_mean_kernel<G><<<static_cast<unsigned>(div_up(elements, std::int64_t{256})), 256, 0,
                               stream>>>(static_cast<const float*>(stack.data),
                                         static_cast<__nv_bfloat16*>(out.data), out.nb[1] / 2,
                                         elements);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t hyper_connection_read_workspace_bytes(std::int32_t streams, std::int32_t hidden,
                                                  std::int32_t lowrank, std::int32_t tokens) {
    return with_geometry(streams, hidden, lowrank, [&](auto g) {
        require(tokens > 0, "tokens must be positive");
        return read_workspace_bytes<decltype(g)>(tokens);
    });
}

void hyper_connection_read(const Tensor& stack, const HyperConnectionWeights& weights, float eps,
                           WorkspaceArena& workspace, Tensor& mixed, Tensor* inject_weights,
                           cudaStream_t stream) {
    with_stack(stack, [&](auto g) {
        read<decltype(g)>(stack, nullptr, nullptr, weights, eps, workspace, mixed, inject_weights,
                          stream);
    });
}

void hyper_connection_write_read(Tensor& stack, const Tensor& y, const Tensor& previous_inject,
                                 const HyperConnectionWeights& weights, float eps,
                                 WorkspaceArena& workspace, Tensor& mixed, Tensor* inject_weights,
                                 cudaStream_t stream) {
    with_stack(stack, [&](auto g) {
        read<decltype(g)>(stack, &y, &previous_inject, weights, eps, workspace, mixed,
                          inject_weights, stream);
    });
}

void hyper_connection_write(Tensor& stack, const Tensor& y, const Tensor& inject_weights,
                            cudaStream_t stream) {
    with_stack(stack, [&](auto g) { write<decltype(g)>(stack, y, inject_weights, stream); });
}

void hyper_connection_expand(const Tensor& x, Tensor& stack, cudaStream_t stream) {
    with_stack(stack, [&](auto g) { expand<decltype(g)>(x, nullptr, stack, stream); });
}

void hyper_connection_expand(const Tensor& x, const Tensor& streams, Tensor& stack,
                             cudaStream_t stream) {
    with_stack(stack, [&](auto g) { expand<decltype(g)>(x, &streams, stack, stream); });
}

void hyper_connection_stream_mean(const Tensor& stack, Tensor& out, cudaStream_t stream) {
    with_stack(stack, [&](auto g) { stream_mean<decltype(g)>(stack, out, stream); });
}

namespace {

template <class G>
void tp2_ar_write_read(const Tensor& my_partial, bool round_bf16, const Tp2PacketChannel& channel,
                       Tensor& stack, const Tensor& previous_inject,
                       const HyperConnectionWeights& weights, float eps, WorkspaceArena& workspace,
                       Tensor& mixed, Tensor* inject_weights, cudaStream_t stream) {
    require(aligned16(stack.data), "the read's stack must be 16-byte aligned");
    require(aligned16(my_partial.data), "tp2 partial must be 16-byte aligned");
    require(channel.pkt_local != nullptr && channel.pkt_peer != nullptr,
            "tp2 packet channel must be initialized");
    const std::int32_t tokens = stack.ne[2];
    require(tokens > 0 && tokens <= kTp2MaxTokens, "tp2 packet ar requires 1..8 tokens");
    require(my_partial.dtype == DType::FP32 && my_partial.is_contiguous() &&
                my_partial.ne[0] == G::kHidden && my_partial.ne[1] == tokens &&
                my_partial.ne[2] == 1 && my_partial.ne[3] == 1,
            "my_partial must be contiguous FP32 [hidden, tokens]");
    require(previous_inject.dtype == DType::FP32 && previous_inject.is_contiguous() &&
                previous_inject.data != nullptr && previous_inject.ne[0] == kStreams &&
                previous_inject.ne[1] == tokens && previous_inject.ne[2] == 1 &&
                previous_inject.ne[3] == 1,
            "previous_inject must be contiguous FP32 [4, tokens]");
    require(eps > 0.0f, "eps must be positive");
    require_norm(weights.norm, G::kWidth, 1, "norm must be BF16 or FP32 [streams * hidden]");
    require_matrix(weights.down, "down must be a 16-byte aligned [streams * hidden, lowrank]");
    require_matrix(weights.up, "up must be a 16-byte aligned [lowrank, streams * hidden]");
    const bool has_inject = weights.inject.data != nullptr;
    require(has_inject == (inject_weights != nullptr),
            "inject weights and their output come together");
    if (has_inject) {
        require_matrix(weights.inject, "inject must be a 16-byte aligned [streams * hidden, 4]");
        require(inject_weights->dtype == DType::FP32 && inject_weights->is_contiguous() &&
                    inject_weights->data != nullptr && inject_weights->ne[0] == kStreams &&
                    inject_weights->ne[1] == tokens,
                "inject output must be contiguous FP32 [4, tokens]");
    }
    require(mixed.dtype == DType::BF16 && mixed.is_contiguous() && mixed.data != nullptr &&
                mixed.ne[0] == G::kHidden && mixed.ne[1] == tokens,
            "mixed must be contiguous BF16 [hidden, tokens]");

    auto scope         = workspace.scope();
    Tensor normalized  = workspace.alloc(DType::FP32, {G::kWidth, tokens});
    Tensor low         = workspace.alloc(DType::FP32, {G::kLowrank, tokens});
    Tensor scratch     = workspace.alloc(DType::FP32, {kStreams, tokens});
    float* split_partials_p = nullptr;
    int* low_q_p            = nullptr;
    float* low_d_p          = nullptr;
    unsigned* group_done    = nullptr;
    if constexpr (G::kLowrank == 256) {
        if (q8(weights.down)) {
            split_partials_p = static_cast<float*>(
                workspace.alloc(DType::FP32,
                                {kDownQ8SmemSplits * (G::kLowrank + kStreams), tokens})
                    .data);
            if (q8(weights.up)) {
                low_q_p = static_cast<int*>(workspace.alloc(DType::I32, {G::kLowrank / 4, tokens}).data);
                low_d_p = static_cast<float*>(
                    workspace.alloc(DType::FP32, {G::kLowrank / kQ8Values, tokens}).data);
            }
            group_done = static_cast<unsigned*>(workspace.alloc(DType::I32, {G::kDownQ8Counters}).data);
        }
    }
    float* inject_out  = inject_weights != nullptr ? static_cast<float*>(inject_weights->data)
                                                   : static_cast<float*>(scratch.data);
    auto* normalized_p = static_cast<float*>(normalized.data);
    const auto norm_p  = direct_weight(*weights.norm);

    if (round_bf16) {
        tp2_packet_ar_hc_write_norm_kernel<G, true>
            <<<static_cast<unsigned>(tokens), G::kNormThreads, 0, stream>>>(
                static_cast<const float*>(my_partial.data), channel.pkt_local, channel.pkt_peer,
                static_cast<float*>(stack.data), static_cast<const float*>(previous_inject.data),
                norm_p, eps, weights.unit_offset, normalized_p, group_done);
    } else {
        tp2_packet_ar_hc_write_norm_kernel<G, false>
            <<<static_cast<unsigned>(tokens), G::kNormThreads, 0, stream>>>(
                static_cast<const float*>(my_partial.data), channel.pkt_local, channel.pkt_peer,
                static_cast<float*>(stack.data), static_cast<const float*>(previous_inject.data),
                norm_p, eps, weights.unit_offset, normalized_p, group_done);
    }
    CUDA_CHECK(cudaGetLastError());

    const bool joined = has_inject && q8(weights.inject) == q8(weights.down);
    if (has_inject && !joined) {
        if (q8(weights.inject)) {
            hc_inject_q8_kernel<G><<<dim3(kStreams, 1), G::kDownQ8Warps * 32, 0, stream>>>(
                normalized_p, static_cast<const std::uint8_t*>(weights.inject.data), tokens,
                inject_out);
        } else {
            hc_down_kernel<G><<<dim3(kStreams, 1), kDownWarps * 32, 0, stream>>>(
                normalized_p, nullptr, static_cast<const __nv_bfloat16*>(weights.inject.data),
                tokens, G::kLowrank, nullptr, inject_out);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    const NarrowRead read{.normalized = normalized_p,
                          .down       = weights.down.data,
                          .inject     = joined ? weights.inject.data : nullptr,
                          .rows       = G::kLowrank + (joined ? kStreams : 0),
                          .up         = weights.up.data,
                          .down_q8    = q8(weights.down),
                          .up_q8      = q8(weights.up),
                          .low            = static_cast<float*>(low.data),
                          .inject_out     = inject_out,
                          .mixed          = static_cast<__nv_bfloat16*>(mixed.data),
                          .split_partials = split_partials_p,
                          .low_q          = low_q_p,
                          .low_d          = low_d_p,
                          .group_done     = group_done};
    switch (tokens) {
    case 1: return narrow_products<G, 1>(read, stream);
    case 2: return narrow_products<G, 2>(read, stream);
    case 3: return narrow_products<G, 3>(read, stream);
    case 4: return narrow_products<G, 4>(read, stream);
    case 5: return narrow_products<G, 5>(read, stream);
    case 6: return narrow_products<G, 6>(read, stream);
    case 7: return narrow_products<G, 7>(read, stream);
    default: return narrow_products<G, 8>(read, stream);
    }
}

template <class G>
void tp2_ar_write(const Tensor& my_partial, bool round_bf16, const Tp2PacketChannel& channel,
                  Tensor& stack, const Tensor& inject_weights, cudaStream_t stream) {
    require(aligned16(stack.data), "stack must be 16-byte aligned");
    require(aligned16(my_partial.data), "tp2 partial must be 16-byte aligned");
    require(channel.pkt_local != nullptr && channel.pkt_peer != nullptr,
            "tp2 packet channel must be initialized");
    const std::int32_t tokens = stack.ne[2];
    require(tokens > 0 && tokens <= kTp2MaxTokens, "tp2 packet ar requires 1..8 tokens");
    require(my_partial.dtype == DType::FP32 && my_partial.is_contiguous() &&
                my_partial.ne[0] == G::kHidden && my_partial.ne[1] == tokens &&
                my_partial.ne[2] == 1 && my_partial.ne[3] == 1,
            "my_partial must be contiguous FP32 [hidden, tokens]");
    require(inject_weights.dtype == DType::FP32 && inject_weights.is_contiguous() &&
                inject_weights.data != nullptr && inject_weights.ne[0] == kStreams &&
                inject_weights.ne[1] == tokens && inject_weights.ne[2] == 1 &&
                inject_weights.ne[3] == 1,
            "inject_weights must be contiguous FP32 [4, tokens]");
    if (round_bf16) {
        tp2_packet_ar_hc_write_kernel<G, true>
            <<<static_cast<unsigned>(tokens), G::kNormThreads, 0, stream>>>(
                static_cast<const float*>(my_partial.data), channel.pkt_local, channel.pkt_peer,
                static_cast<float*>(stack.data), static_cast<const float*>(inject_weights.data));
    } else {
        tp2_packet_ar_hc_write_kernel<G, false>
            <<<static_cast<unsigned>(tokens), G::kNormThreads, 0, stream>>>(
                static_cast<const float*>(my_partial.data), channel.pkt_local, channel.pkt_peer,
                static_cast<float*>(stack.data), static_cast<const float*>(inject_weights.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

std::size_t hyper_connection_tp2_packet_bytes(std::int32_t hidden) {
    return with_geometry(kStreams, hidden, hidden / 8, [&](auto g) -> std::size_t {
        using G = decltype(g);
        const std::size_t pkt_bytes =
            2ULL * static_cast<std::size_t>(kTp2MaxTokens) * static_cast<std::size_t>(G::kHidden / 4) *
            sizeof(uint4);
        const std::size_t epoch_bytes = static_cast<std::size_t>(kTp2MaxTokens) * sizeof(unsigned);
        return (pkt_bytes + epoch_bytes + 255ULL) & ~255ULL;
    });
}

void hyper_connection_tp2_packet_init(void* channel, std::int32_t hidden, cudaStream_t stream) {
    require(channel != nullptr && aligned16(channel), "tp2 packet channel must be 16-byte aligned");
    with_geometry(kStreams, hidden, hidden / 8, [&](auto g) {
        using G = decltype(g);
        const std::size_t pkt_bytes =
            2ULL * static_cast<std::size_t>(kTp2MaxTokens) * static_cast<std::size_t>(G::kHidden / 4) *
            sizeof(uint4);
        const std::size_t epoch_bytes = static_cast<std::size_t>(kTp2MaxTokens) * sizeof(unsigned);
        CUDA_CHECK(cudaMemsetAsync(channel, 0xFF, pkt_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::uint8_t*>(channel) + pkt_bytes, 0, epoch_bytes,
                                   stream));
    });
}

void hyper_connection_tp2_packet_ar_write_read(
    const Tensor& my_partial, bool round_bf16, const Tp2PacketChannel& channel, Tensor& stack,
    const Tensor& previous_inject, const HyperConnectionWeights& weights, float eps,
    WorkspaceArena& workspace, Tensor& mixed, Tensor* inject_weights, cudaStream_t stream) {
    with_stack(stack, [&](auto g) {
        tp2_ar_write_read<decltype(g)>(my_partial, round_bf16, channel, stack, previous_inject,
                                       weights, eps, workspace, mixed, inject_weights, stream);
    });
}

void hyper_connection_tp2_packet_ar_write(const Tensor& my_partial, bool round_bf16,
                                          const Tp2PacketChannel& channel, Tensor& stack,
                                          const Tensor& inject_weights, cudaStream_t stream) {
    with_stack(stack, [&](auto g) {
        tp2_ar_write<decltype(g)>(my_partial, round_bf16, channel, stack, inject_weights, stream);
    });
}

} // namespace ninfer::ops
