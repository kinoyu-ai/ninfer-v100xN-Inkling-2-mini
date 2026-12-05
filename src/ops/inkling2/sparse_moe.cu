#include "ninfer/ops/inkling2.h"

#include "core/device.h"
#include "ops/common/volta_mma.cuh"
#include "ops/inkling2/tp2_packet_epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kNumExperts   = 128;
constexpr int kTopK         = 8;
constexpr int kHidden       = 2304;
constexpr int kInterPerSlab = 576;  // 1152 / 2
constexpr int kW13RowsSlab  = 1152; // 2 * 576 interleaved (gate, up)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void warp_argmax(float& val, int& idx) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, val, offset);
        const int oi   = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 bits;
    // Evict-first streaming weight load for T=1 single-use MoE/router weights: preserves L2 for KV/AttnRes.
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(bits.x), "=r"(bits.y), "=r"(bits.z), "=r"(bits.w)
        : "l"(ptr));
    return bits;
}

__device__ __forceinline__ uint4 ld_cg_u4(const void* ptr) {
    uint4 bits;
    // Non-volatile streaming weight load: lets nvcc overlap multiple HBM2 loads in flight!
    asm("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(bits.x), "=r"(bits.y), "=r"(bits.z), "=r"(bits.w)
        : "l"(ptr));
    return bits;
}

__device__ __forceinline__ float4 ld_cg_f4_volatile(const void* ptr) {
    float4 val;
    // L2-coherent read for cross-CTA Last-CTA router handoff (bypasses stale SM L1!)
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w)
                 : "l"(ptr));
    return val;
}

__device__ __forceinline__ float4 ld_cg_f4(const void* ptr) {
    float4 val;
    asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w)
        : "l"(ptr));
    return val;
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float val;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ std::uint16_t ld_cg_u16(const void* ptr) {
    std::uint16_t val;
    asm("ld.global.cg.u16 %0, [%1];\n" : "=h"(val) : "l"(ptr));
    return val;
}

__device__ __forceinline__ void st_cg_f32(float* ptr, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(v) : "memory");
}

__device__ __forceinline__ void st_cg_u16(void* ptr, std::uint16_t v) {
    asm volatile("st.global.cg.u16 [%0], %1;\n" :: "l"(ptr), "h"(v) : "memory");
}

__device__ __forceinline__ void st_cg_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void red_add_f32(float* addr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val) : "memory");
}

__device__ __forceinline__ float fast_ex2_f32(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
    constexpr float kNegTwoLog2e = -2.8853900817779268f; // -2 * log2(e)
    const float ax = fabsf(x);
    const float e  = fast_ex2_f32(kNegTwoLog2e * ax);
    const float t  = (1.0f - e) * fast_rcp_f32(1.0f + e);
    return copysignf(t, x);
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

__device__ __forceinline__ uint4 pack_bf16x8(const float (&v)[8]) {
    uint4 out;
    auto* dst = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) { dst[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]); }
    return out;
}

__device__ __forceinline__ void grid_barrier_64(unsigned int* bar_word) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int delta = (blockIdx.x == 0) ? (0x80000001u - 64u) : 1u;
        unsigned int old, cur;
        asm volatile("atom.add.release.gpu.u32 %0, [%1], %2;\n"
                     : "=r"(old)
                     : "l"(bar_word), "r"(delta)
                     : "memory");
        do {
            asm volatile("ld.acquire.gpu.u32 %0, [%1];\n" : "=r"(cur) : "l"(bar_word) : "memory");
        } while (((cur ^ old) & 0x80000000u) == 0u);
    }
    __syncthreads();
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ float warp_reduce_64_f4(const float* __restrict__ arr64, int lane) {
    float v = 0.0f;
    if (lane < 16) {
        const float4 f = ld_cg_f4(arr64 + lane * 4);
        v              = (f.x + f.y) + (f.z + f.w);
    }
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

int get_moe_device_sm_count() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    static std::atomic<int> s_sm[16]{};
    if (dev >= 0 && dev < 16) {
        const int cached = s_sm[dev].load(std::memory_order_relaxed);
        if (cached > 0) { return cached; }
        int sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        s_sm[dev].store(sms, std::memory_order_relaxed);
        return sms;
    }
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return sms;
}

__device__ __forceinline__ float softcapped_swiglu(float g, float u, float gate_cap, float up_cap) {
    constexpr float kLog2e = 1.4426950408889634f;
    const float sig        = fast_rcp_f32(1.0f + fast_ex2_f32(fminf(-g * kLog2e, 100.0f)));
    const float gc         = gate_cap * fast_tanh_f32(g * fast_rcp_f32(gate_cap));
    const float uc         = up_cap * fast_tanh_f32(u * fast_rcp_f32(up_cap));
    return gc * sig * uc;
}

// ============================================================================
// Exact Volta Shift Decoders
// ============================================================================

__device__ __forceinline__ void nvfp4_decode8_h2(std::uint32_t q, half2 rebias16384,
                                                 half2 (&out)[4]) {
    constexpr std::uint32_t kSign = 0x80008000u;
    constexpr std::uint32_t kExpM = 0x0E000E00u;
    const std::uint32_t v0        = ((q << 12) & kSign) | ((q << 9) & kExpM);
    const std::uint32_t v1        = ((q << 8) & kSign) | ((q << 5) & kExpM);
    const std::uint32_t v2        = ((q << 4) & kSign) | ((q << 1) & kExpM);
    const std::uint32_t v3        = (q & kSign) | ((q >> 3) & kExpM);
    out[0]                        = __hmul2(*reinterpret_cast<const half2*>(&v0), rebias16384);
    out[1]                        = __hmul2(*reinterpret_cast<const half2*>(&v1), rebias16384);
    out[2]                        = __hmul2(*reinterpret_cast<const half2*>(&v2), rebias16384);
    out[3]                        = __hmul2(*reinterpret_cast<const half2*>(&v3), rebias16384);
}

__device__ __forceinline__ void nvfp4_stage8_h2(const half* seq, half2* out) {
    const auto* r    = reinterpret_cast<const std::uint32_t*>(seq);
    std::uint32_t o0 = __byte_perm(r[0], r[2], 0x5410);
    std::uint32_t o1 = __byte_perm(r[0], r[2], 0x7632);
    std::uint32_t o2 = __byte_perm(r[1], r[3], 0x5410);
    std::uint32_t o3 = __byte_perm(r[1], r[3], 0x7632);
    out[0]           = *reinterpret_cast<const half2*>(&o0);
    out[1]           = *reinterpret_cast<const half2*>(&o1);
    out[2]           = *reinterpret_cast<const half2*>(&o2);
    out[3]           = *reinterpret_cast<const half2*>(&o3);
}

__device__ __forceinline__ void bf16x8_to_staged_h2(const uint4& raw, half2 (&out)[4]) {
    const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&raw);
    half2 seq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(xb[i]);
        seq[i]         = __floats2half2_rn(f.x, f.y);
    }
    nvfp4_stage8_h2(reinterpret_cast<const half*>(seq), out);
}

__device__ __forceinline__ void bf16x8_to_h2(const uint4& raw, half2 (&out)[4]) {
    const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(xb[i]);
        out[i]         = __floats2half2_rn(f.x, f.y);
    }
}

__device__ __forceinline__ float decode_e4m3_raw(std::uint8_t b) {
    const std::uint16_t hb = static_cast<std::uint16_t>((b & 0x80u) << 8) |
                             static_cast<std::uint16_t>((b & 0x7Fu) << 7);
    return __half2float(__ushort_as_half(hb));
}

__device__ __forceinline__ half2 decode_e4m3_h2_div256(std::uint8_t b) {
    const std::uint16_t hb = static_cast<std::uint16_t>((b & 0x80u) << 8) |
                             static_cast<std::uint16_t>((b & 0x7Fu) << 7);
    return __half2half2(__ushort_as_half(hb));
}

__device__ __forceinline__ void fp8_decode4_h2_div256(std::uint32_t word, half2& lo, half2& hi) {
    constexpr std::uint32_t kSign = 0x80008000u;
    constexpr std::uint32_t kExpM = 0x3F803F80u;
    const std::uint32_t p0        = __byte_perm(word, word, 0x0110);
    const std::uint32_t p1        = __byte_perm(word, word, 0x2332);
    const std::uint32_t v0        = ((p0 << 8) & kSign) | ((p0 << 7) & kExpM);
    const std::uint32_t v1        = ((p1 << 8) & kSign) | ((p1 << 7) & kExpM);
    lo                            = *reinterpret_cast<const half2*>(&v0);
    hi                            = *reinterpret_cast<const half2*>(&v1);
}

__device__ __forceinline__ float decode_ue8m0_f32(std::uint8_t b) {
    return __uint_as_float(static_cast<std::uint32_t>(b) << 23);
}

__device__ __forceinline__ float h2_dot8_u4_f32(const uint4& a0_u4, const half2 (&b0)[4]) {
    const auto* a0 = reinterpret_cast<const half2*>(&a0_u4);
    half2 p0       = __hmul2(a0[0], b0[0]);
    half2 p1       = __hmul2(a0[1], b0[1]);
    p0             = __hfma2(a0[2], b0[2], p0);
    p1             = __hfma2(a0[3], b0[3], p1);
    const float2 f = __half22float2(__hadd2(p0, p1));
    return f.x + f.y;
}

__device__ __forceinline__ float h2_dot16_u4_f32(const uint4& a0_u4, const uint4& a1_u4,
                                                 const half2 (&b0)[4], const half2 (&b1)[4]) {
    const auto* a0 = reinterpret_cast<const half2*>(&a0_u4);
    const auto* a1 = reinterpret_cast<const half2*>(&a1_u4);
    half2 p0       = __hmul2(a0[0], b0[0]);
    half2 p1       = __hmul2(a0[1], b0[1]);
    p0             = __hfma2(a0[2], b0[2], p0);
    p1             = __hfma2(a0[3], b0[3], p1);
    p0             = __hfma2(a1[0], b1[0], p0);
    p1             = __hfma2(a1[1], b1[1], p1);
    p0             = __hfma2(a1[2], b1[2], p0);
    p1             = __hfma2(a1[3], b1[3], p1);
    const float2 f = __half22float2(__hadd2(p0, p1));
    return f.x + f.y;
}

// ============================================================================
// 1. Ultra-Fast Warp-Register Top-8 Router + Fused Grouping (ZERO __syncthreads() for T=1!)
// ============================================================================

// Single warp (32 lanes, 4 experts/lane = 128 experts!) selects Top-8 purely in registers!
__device__ __forceinline__ void warp_select_top8_128(const float* __restrict__ logits_row,
                                                     const float* __restrict__ bias,
                                                     float route_scale,
                                                     std::int32_t* __restrict__ out_ids,
                                                     float* __restrict__ out_weights,
                                                     int* __restrict__ smem_ids_row) {
    const int lane   = threadIdx.x & 31;
    const int base_e = lane * 4;
    const float4 lv  = ld_cg_f4_volatile(logits_row + base_e);
    const float4 bv  = __ldg(reinterpret_cast<const float4*>(bias + base_e));

    float raw[4] = {
        1.0f / (1.0f + expf(-lv.x)),
        1.0f / (1.0f + expf(-lv.y)),
        1.0f / (1.0f + expf(-lv.z)),
        1.0f / (1.0f + expf(-lv.w)),
    };
    float score[4] = {
        raw[0] + bv.x,
        raw[1] + bv.y,
        raw[2] + bv.z,
        raw[3] + bv.w,
    };

    int my_chosen_id = 0;
    float my_chosen_w = 0.0f;
    float wsum = 0.0f;

#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        // Local best across this lane's 4 experts
        float lv_max = score[0];
        int li_max   = 0;
        if (score[1] > lv_max) { lv_max = score[1]; li_max = 1; }
        if (score[2] > lv_max) { lv_max = score[2]; li_max = 2; }
        if (score[3] > lv_max) { lv_max = score[3]; li_max = 3; }

        float v = lv_max;
        int id  = base_e + li_max;
        warp_argmax(v, id);
        const int best_id = __shfl_sync(0xFFFFFFFFu, id, 0);

        float my_raw = 0.0f;
        if ((best_id >> 2) == lane) {
            const int sub = best_id & 3;
            if (sub == 0) {
                my_raw   = raw[0];
                score[0] = -std::numeric_limits<float>::infinity();
            } else if (sub == 1) {
                my_raw   = raw[1];
                score[1] = -std::numeric_limits<float>::infinity();
            } else if (sub == 2) {
                my_raw   = raw[2];
                score[2] = -std::numeric_limits<float>::infinity();
            } else {
                my_raw   = raw[3];
                score[3] = -std::numeric_limits<float>::infinity();
            }
        }
        const float best_raw = __shfl_sync(0xFFFFFFFFu, my_raw, best_id >> 2);
        if (lane == k) {
            my_chosen_id = best_id;
            my_chosen_w  = best_raw;
        }
        wsum += best_raw;
    }

    if (lane < kTopK) {
        const float inv   = route_scale / (wsum + 1e-20f);
        out_ids[lane]     = my_chosen_id;
        out_weights[lane] = my_chosen_w * inv;
        if (smem_ids_row != nullptr) { smem_ids_row[lane] = my_chosen_id; }
    }
}

// T == 1: 1 warp (32 threads), ZERO shared memory, ZERO __syncthreads()!
__global__ void moe_route_t1_warp_kernel(const float* __restrict__ logits,
                                         const float* __restrict__ bias, float route_scale,
                                         std::int32_t* __restrict__ topk_ids,
                                         float* __restrict__ topk_weights) {
    warp_select_top8_128(logits, bias, route_scale, topk_ids, topk_weights, nullptr);
}

// T in [2..64]: FUSED Top-8 + Expert Grouping + Optional Flat-Chunk Worklist in ONE SINGLE KERNEL (4 warps = 128 threads)!
// Eliminates 48 separate grouping launches + topk_ids global round-trip!
__global__ void moe_route_and_group_small_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, float route_scale, int tokens,
    std::int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
    std::int32_t* __restrict__ expert_counts, std::int32_t* __restrict__ expert_offsets,
    std::int32_t* __restrict__ sorted_pairs, std::int32_t* __restrict__ active_experts,
    std::int32_t* __restrict__ num_active, int chunk_size,
    std::uint32_t* __restrict__ chunk_descs, std::int32_t* __restrict__ num_chunks) {
    __shared__ int s_ids[512]; // up to 64 * 8
    __shared__ int s_wsum[4];
    __shared__ int s_wact[4];
    __shared__ int s_wch[4];

    const int e    = threadIdx.x; // 0..127
    const int warp = e >> 5;      // 0..3
    const int lane = e & 31;

    for (int t = warp; t < tokens; t += 4) {
        warp_select_top8_128(logits + static_cast<std::int64_t>(t) * kNumExperts, bias, route_scale,
                             topk_ids + t * kTopK, topk_weights + t * kTopK, s_ids + t * kTopK);
    }
    __syncthreads();

    const int total = tokens * kTopK;
    int cnt         = 0;
    for (int i = 0; i < total; ++i) { cnt += (s_ids[i] == e); }
    expert_counts[e] = cnt;

    const int n_ch = (chunk_size > 0 && cnt > 0) ? ((cnt + chunk_size - 1) / chunk_size) : 0;
    int off_inc    = cnt;
    int act_inc    = (cnt > 0) ? 1 : 0;
    int ch_inc     = n_ch;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int o = __shfl_up_sync(0xFFFFFFFFu, off_inc, d);
        const int a = __shfl_up_sync(0xFFFFFFFFu, act_inc, d);
        const int c = __shfl_up_sync(0xFFFFFFFFu, ch_inc, d);
        if (lane >= d) {
            off_inc += o;
            act_inc += a;
            ch_inc += c;
        }
    }
    if (lane == 31) {
        s_wsum[warp] = off_inc;
        s_wact[warp] = act_inc;
        s_wch[warp]  = ch_inc;
    }
    __syncthreads();

    int warp_off_base = 0;
    int warp_act_base = 0;
    int warp_ch_base  = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < warp) {
            warp_off_base += s_wsum[w];
            warp_act_base += s_wact[w];
            warp_ch_base += s_wch[w];
        }
    }
    const int my_off = warp_off_base + off_inc - cnt;
    const int my_act = warp_act_base + act_inc - ((cnt > 0) ? 1 : 0);
    const int my_ch  = warp_ch_base + ch_inc - n_ch;
    expert_offsets[e] = my_off;
    if (cnt > 0) { active_experts[my_act] = e; }
    if (n_ch > 0) {
        for (int c = 0; c < n_ch; ++c) {
            const int base = my_off + c * chunk_size;
            const int len  = min(chunk_size, cnt - c * chunk_size);
            chunk_descs[my_ch + c] = static_cast<std::uint32_t>(e) |
                                     (static_cast<std::uint32_t>(len - 1) << 7) |
                                     (static_cast<std::uint32_t>(base) << 13);
        }
    }
    if (e == 127) {
        expert_offsets[kNumExperts] = warp_off_base + off_inc;
        num_active[0]               = warp_act_base + act_inc;
        if (chunk_size > 0) { num_chunks[0] = warp_ch_base + ch_inc; }
    }

    if (cnt > 0) {
        int cursor = my_off;
        for (int i = 0; i < total; ++i) {
            if (s_ids[i] == e) { sorted_pairs[cursor++] = i; }
        }
    }
}

// ============================================================================
// 1b. 4-Warp (128t) Branchless Bitonic Top-8 of 128 Precomputed (score, raw)
//     Replaces 8-pass serial warp_argmax (cuts T==1 router tail by ~2 us/layer!)
// ============================================================================

__device__ __forceinline__ bool better_expert(float sa, int ia, float sb, int ib) {
    return (sa > sb) || (sa == sb && ia < ib);
}

__device__ __forceinline__ void cmp_exch_expert(float& s, int& id, int mask, bool want_better) {
    const float os        = __shfl_xor_sync(0xFFFFFFFFu, s, mask);
    const int oid         = __shfl_xor_sync(0xFFFFFFFFu, id, mask);
    const bool take_other = want_better ? better_expert(os, oid, s, id) : better_expert(s, id, os, oid);
    if (take_other) {
        s  = os;
        id = oid;
    }
}

__device__ __forceinline__ void bitonic_sort_8(float& s, int& id, bool desc) {
    const int lane = threadIdx.x & 31;
    const bool d2  = ((lane & 2) == 0) ? desc : !desc;
    cmp_exch_expert(s, id, 1, ((lane & 1) == 0) ? d2 : !d2);
    const bool d4 = ((lane & 4) == 0) ? desc : !desc;
    cmp_exch_expert(s, id, 2, ((lane & 2) == 0) ? d4 : !d4);
    cmp_exch_expert(s, id, 1, ((lane & 1) == 0) ? d4 : !d4);
    cmp_exch_expert(s, id, 4, ((lane & 4) == 0) ? desc : !desc);
    cmp_exch_expert(s, id, 2, ((lane & 2) == 0) ? desc : !desc);
    cmp_exch_expert(s, id, 1, ((lane & 1) == 0) ? desc : !desc);
}

__device__ __forceinline__ void bitonic_merge_8(float& s, int& id, bool desc) {
    const int lane = threadIdx.x & 31;
    cmp_exch_expert(s, id, 4, ((lane & 4) == 0) ? desc : !desc);
    cmp_exch_expert(s, id, 2, ((lane & 2) == 0) ? desc : !desc);
    cmp_exch_expert(s, id, 1, ((lane & 1) == 0) ? desc : !desc);
}

__device__ __forceinline__ void warp_bitonic_top8_of_32(float& s, int& id) {
    const int lane = threadIdx.x & 31;
    bitonic_sort_8(s, id, (lane & 8) == 0);
    cmp_exch_expert(s, id, 8, (lane & 8) == 0);
    bitonic_merge_8(s, id, (lane & 16) == 0);
    cmp_exch_expert(s, id, 16, (lane & 16) == 0);
    bitonic_merge_8(s, id, true);
}

// 4-warp (128 threads = 1 expert/thread) exact Top-8 of 128 precomputed (scores, raws).
// Caller MUST call with all threads in the CTA reaching __syncthreads()!
__device__ __forceinline__ void block_bitonic_top8_128(
    const float* __restrict__ scores, const float* __restrict__ raws, float route_scale,
    float* s_cand_s, int* s_cand_id, std::int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 128) {
        float s = ld_cg_f32(scores + tid);
        int id  = tid;
        warp_bitonic_top8_of_32(s, id);
        if (lane < 8) {
            const int dst  = warp * 8 + ((warp & 1) ? (7 - lane) : lane);
            s_cand_s[dst]  = s;
            s_cand_id[dst] = id;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float s = s_cand_s[lane];
        int id  = s_cand_id[lane];
        cmp_exch_expert(s, id, 8, (lane & 8) == 0);
        bitonic_merge_8(s, id, (lane & 16) == 0);
        cmp_exch_expert(s, id, 16, (lane & 16) == 0);
        bitonic_merge_8(s, id, true);

        const float rw = (lane < 8) ? ld_cg_f32(raws + id) : 0.0f;
        float wsum     = rw;
        wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 1, 8);
        wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 2, 8);
        wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 4, 8);
        if (lane < 8) {
            out_ids[lane]     = id;
            out_weights[lane] = rw * (route_scale / (wsum + 1e-20f));
        }
    }
}

// Branchless Bitonic Top-8 + Bitmask Grouping!
// - ActiveT <= 4: 1-pass 2-warp/token Bitonic (ALL ActiveT tokens simultaneously, 1 barrier!)
//   + 32-bit unsigned int bitmask (__popc / __ffs).
// - ActiveT in [5..8]: 2-token-parallel 8-warp Bitonic + 64-bit unsigned long long bitmask.
template <int ActiveT>
__device__ __forceinline__ void block_bitonic_top8_and_group_small_t(
    const float* __restrict__ scores_buf, const float* __restrict__ raws_buf, float route_scale,
    float* s_cs, int* s_cid, int* s_ids, int* s_wsum, int* s_wact, int* s_wch,
    std::int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
    std::int32_t* __restrict__ expert_counts, std::int32_t* __restrict__ expert_offsets,
    std::int32_t* __restrict__ sorted_pairs, std::int32_t* __restrict__ active_experts,
    std::int32_t* __restrict__ num_active, std::uint32_t* __restrict__ chunk_descs,
    std::int32_t* __restrict__ num_chunks) {
    const int tid  = threadIdx.x; // 0..287
    const int warp = tid >> 5;    // 0..8
    const int lane = tid & 31;

    if constexpr (ActiveT <= 4) {
        // ALL ActiveT tokens in parallel (2 warps/token = 2*ActiveT <= 8 warps, 64 experts/warp)
        if (warp < ActiveT * 2) {
            const int ti = warp >> 1;
            const int hw = warp & 1;
            const int e0 = hw * 64 + lane;
            const int e1 = e0 + 32;
            const float* sc_row = scores_buf + static_cast<std::int64_t>(ti) * kNumExperts;
            float s0 = ld_cg_f32(sc_row + e0);
            int id0  = e0;
            float s1 = ld_cg_f32(sc_row + e1);
            int id1  = e1;
            warp_bitonic_top8_of_32(s0, id0);
            warp_bitonic_top8_of_32(s1, id1);
            // SM70-safe unconditional shuffle across all 32 lanes!
            const int src_lane = (15 - lane) & 31;
            const float s1_rev = __shfl_sync(0xFFFFFFFFu, s1, src_lane);
            const int id1_rev  = __shfl_sync(0xFFFFFFFFu, id1, src_lane);
            float sv           = (lane < 8) ? s0 : s1_rev;
            int iv             = (lane < 8) ? id0 : id1_rev;
            cmp_exch_expert(sv, iv, 8, (lane & 8) == 0);
            bitonic_merge_8(sv, iv, true);
            if (lane < 8) {
                const int dst         = hw * 8 + (hw ? (7 - lane) : lane);
                s_cs[ti * 16 + dst]   = sv;
                s_cid[ti * 16 + dst]  = iv;
            }
        }
        __syncthreads();
        if (warp < ActiveT) {
            const int ti = warp;
            float s      = (lane < 16) ? s_cs[ti * 16 + lane] : -1e30f;
            int id       = (lane < 16) ? s_cid[ti * 16 + lane] : kNumExperts;
            cmp_exch_expert(s, id, 8, (lane & 8) == 0);
            bitonic_merge_8(s, id, true);

            const float rw =
                (lane < 8) ? ld_cg_f32(raws_buf + static_cast<std::int64_t>(ti) * kNumExperts + id)
                           : 0.0f;
            float wsum = rw;
            wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 1, 8);
            wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 2, 8);
            wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 4, 8);
            if (lane < 8) {
                topk_ids[ti * kTopK + lane]     = id;
                topk_weights[ti * kTopK + lane] = rw * (route_scale / (wsum + 1e-20f));
                s_ids[ti * kTopK + lane]        = id;
            }
        }
        __syncthreads();

        unsigned int mask = 0u;
        int cnt           = 0;
        int off_inc       = 0;
        int act_inc       = 0;
        if (tid < 128) {
            const int e         = tid;
            constexpr int total = ActiveT * kTopK;
#pragma unroll
            for (int i = 0; i < total; ++i) {
                if (s_ids[i] == e) { mask |= (1u << i); }
            }
            cnt              = __popc(mask);
            expert_counts[e] = cnt;
            off_inc          = cnt;
            act_inc          = (cnt > 0) ? 1 : 0;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int o = __shfl_up_sync(0xFFFFFFFFu, off_inc, d);
                const int a = __shfl_up_sync(0xFFFFFFFFu, act_inc, d);
                if (lane >= d) {
                    off_inc += o;
                    act_inc += a;
                }
            }
            if (lane == 31) {
                s_wsum[warp] = off_inc;
                s_wact[warp] = act_inc;
            }
        }
        __syncthreads();

        if (tid < 128) {
            const int e       = tid;
            int warp_off_base = 0;
            int warp_act_base = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w < warp) {
                    warp_off_base += s_wsum[w];
                    warp_act_base += s_wact[w];
                }
            }
            const int my_off  = warp_off_base + off_inc - cnt;
            const int my_act  = warp_act_base + act_inc - ((cnt > 0) ? 1 : 0);
            expert_offsets[e] = my_off;
            if (cnt > 0) { active_experts[my_act] = e; }
            if (e == 127) {
                expert_offsets[kNumExperts] = warp_off_base + off_inc;
                num_active[0]               = warp_act_base + act_inc;
            }
            int cursor = my_off;
            while (mask != 0u) {
                const int bit          = __ffs(mask) - 1;
                sorted_pairs[cursor++] = bit;
                mask &= (mask - 1u);
            }
        }
    } else {
        const int half  = warp >> 2; // 0 (warps 0..3), 1 (warps 4..7), 2 (warp 8)
        const int sub_w = warp & 3;  // 0..3
#pragma unroll
        for (int t_base = 0; t_base < ActiveT; t_base += 2) {
            const int ti = t_base + half;
            if (half < 2 && ti < ActiveT) {
                const int e = sub_w * 32 + lane;
                float s     = ld_cg_f32(scores_buf + static_cast<std::int64_t>(ti) * kNumExperts + e);
                int id      = e;
                warp_bitonic_top8_of_32(s, id);
                if (lane < 8) {
                    const int dst            = sub_w * 8 + ((sub_w & 1) ? (7 - lane) : lane);
                    s_cs[half * 32 + dst]    = s;
                    s_cid[half * 32 + dst]   = id;
                }
            }
            __syncthreads();
            if (half < 2 && sub_w == 0 && ti < ActiveT) {
                float s = s_cs[half * 32 + lane];
                int id  = s_cid[half * 32 + lane];
                cmp_exch_expert(s, id, 8, (lane & 8) == 0);
                bitonic_merge_8(s, id, (lane & 16) == 0);
                cmp_exch_expert(s, id, 16, (lane & 16) == 0);
                bitonic_merge_8(s, id, true);

                const float rw =
                    (lane < 8) ? ld_cg_f32(raws_buf + static_cast<std::int64_t>(ti) * kNumExperts + id)
                               : 0.0f;
                float wsum = rw;
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 1, 8);
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 2, 8);
                wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, 4, 8);
                if (lane < 8) {
                    topk_ids[ti * kTopK + lane]     = id;
                    topk_weights[ti * kTopK + lane] = rw * (route_scale / (wsum + 1e-20f));
                    s_ids[ti * kTopK + lane]        = id;
                }
            }
            __syncthreads();
        }

        unsigned long long mask = 0ULL;
        int cnt                 = 0;
        int off_inc             = 0;
        int act_inc             = 0;
        int n_ch                = 0;
        int ch_inc              = 0;
        if (tid < 128) {
            const int e         = tid;
            constexpr int total = ActiveT * kTopK;
#pragma unroll
            for (int i = 0; i < total; ++i) {
                if (s_ids[i] == e) { mask |= (1ULL << i); }
            }
            cnt              = __popcll(mask);
            expert_counts[e] = cnt;
            off_inc          = cnt;
            act_inc          = (cnt > 0) ? 1 : 0;
            n_ch             = (cnt + 3) >> 2; // ChunkSize = 4 for ActiveT in [5..8]
            ch_inc           = n_ch;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int o = __shfl_up_sync(0xFFFFFFFFu, off_inc, d);
                const int a = __shfl_up_sync(0xFFFFFFFFu, act_inc, d);
                const int c = __shfl_up_sync(0xFFFFFFFFu, ch_inc, d);
                if (lane >= d) {
                    off_inc += o;
                    act_inc += a;
                    ch_inc += c;
                }
            }
            if (lane == 31) {
                s_wsum[warp] = off_inc;
                s_wact[warp] = act_inc;
                s_wch[warp]  = ch_inc;
            }
        }
        __syncthreads();

        if (tid < 128) {
            const int e       = tid;
            int warp_off_base = 0;
            int warp_act_base = 0;
            int warp_ch_base  = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w < warp) {
                    warp_off_base += s_wsum[w];
                    warp_act_base += s_wact[w];
                    warp_ch_base += s_wch[w];
                }
            }
            const int my_off  = warp_off_base + off_inc - cnt;
            const int my_act  = warp_act_base + act_inc - ((cnt > 0) ? 1 : 0);
            const int my_ch   = warp_ch_base + ch_inc - n_ch;
            expert_offsets[e] = my_off;
            if (cnt > 0) { active_experts[my_act] = e; }
            if (n_ch > 0 && chunk_descs != nullptr) {
                for (int c = 0; c < n_ch; ++c) {
                    const int base = my_off + (c << 2);
                    const int len  = min(4, cnt - (c << 2));
                    chunk_descs[my_ch + c] = static_cast<std::uint32_t>(e) |
                                             (static_cast<std::uint32_t>(len - 1) << 7) |
                                             (static_cast<std::uint32_t>(base) << 13);
                }
            }
            if (e == 127) {
                expert_offsets[kNumExperts] = warp_off_base + off_inc;
                num_active[0]               = warp_act_base + act_inc;
                if (num_chunks != nullptr) { num_chunks[0] = warp_ch_base + ch_inc; }
            }
            int cursor = my_off;
            while (mask != 0ULL) {
                const int bit          = __ffsll(mask) - 1;
                sorted_pairs[cursor++] = bit;
                mask &= (mask - 1ULL);
            }
        }
    }
}

// T == 1 Ultra-Fast Bitonic Router (64 CTAs x 288t = 1 uint4/thread ZERO loop,
// precomputed sigmoid+bias across 64 SMs, single tid==0 fence, 4-warp Bitonic Top-8!)
template <int PrepMode>
__global__ __launch_bounds__(288, 2) void moe_router_t1_bitonic_288t_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ bias, float route_scale, float* __restrict__ router_logits,
    float* __restrict__ scores_buf, float* __restrict__ raws_buf,
    std::int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
    std::int32_t* __restrict__ done_counter, half* __restrict__ x_staged) {
    __shared__ float smem[2][9];
    __shared__ float s_cs[32];
    __shared__ int s_cid[32];
    __shared__ int s_is_last;

    const int row0  = blockIdx.x * 2;
    const int tid   = threadIdx.x; // 0..287
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const uint4* w0 = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row0) * kHidden);
    const uint4* w1 = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row0 + 1) * kHidden);
    const uint4 wv0 = ld_cs_u4(w0 + tid);
    const uint4 wv1 = ld_cs_u4(w1 + tid);
    const uint4 xv  = __ldg(reinterpret_cast<const uint4*>(x) + tid);

    float b0 = 0.0f, b1 = 0.0f;
    if (tid == 0) {
        b0 = __ldg(bias + row0);
        b1 = __ldg(bias + row0 + 1);
    }

    const auto* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const auto* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
    const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(wb0[j]);
        const float2 f1 = __bfloat1622float2(wb1[j]);
        const float2 xf = __bfloat1622float2(xb[j]);
        a0              = fmaf(f0.x, xf.x, fmaf(f0.y, xf.y, a0));
        a1              = fmaf(f1.x, xf.x, fmaf(f1.y, xf.y, a1));
    }

    if constexpr (PrepMode != 0) {
        if (blockIdx.x == 0) {
            alignas(16) half2 h[4];
            if constexpr (PrepMode == 1) {
                bf16x8_to_staged_h2(xv, h);
            } else {
                bf16x8_to_h2(xv, h);
            }
            reinterpret_cast<uint4*>(x_staged)[tid] = *reinterpret_cast<const uint4*>(h);
        }
    }

    const float ws0 = warp_sum(a0);
    const float ws1 = warp_sum(a1);
    if (lane == 0) {
        smem[0][warp] = ws0;
        smem[1][warp] = ws1;
    }
    __syncthreads();

    if (tid == 0) {
        const float s0 = (((smem[0][0] + smem[0][1]) + (smem[0][2] + smem[0][3])) +
                          ((smem[0][4] + smem[0][5]) + (smem[0][6] + smem[0][7]))) +
                         smem[0][8];
        const float s1 = (((smem[1][0] + smem[1][1]) + (smem[1][2] + smem[1][3])) +
                          ((smem[1][4] + smem[1][5]) + (smem[1][6] + smem[1][7]))) +
                         smem[1][8];
        router_logits[row0 + 0] = s0;
        router_logits[row0 + 1] = s1;
        const float r0          = 1.0f / (1.0f + expf(-s0));
        const float r1          = 1.0f / (1.0f + expf(-s1));
        st_cg_f32(&raws_buf[row0 + 0], r0);
        st_cg_f32(&raws_buf[row0 + 1], r1);
        st_cg_f32(&scores_buf[row0 + 0], r0 + b0);
        st_cg_f32(&scores_buf[row0 + 1], r1 + b1);
        __threadfence();
        s_is_last = (atomicAdd(done_counter, 1) == 63) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) { return; }
    if (tid == 0) { done_counter[0] = 0; }
    asm volatile("" ::: "memory");
    block_bitonic_top8_128(scores_buf, raws_buf, route_scale, s_cs, s_cid, topk_ids, topk_weights);
}

// Fused 128-CTA x 288t Router GEMV (1 row/CTA, 100% 80-SM saturation, ZERO loop, ZERO CCTL.IVALL!)
// + 1-Pass 2-Warp/Tok Bitonic Top-8 (ActiveT<=4) + Bitmask Grouping + Optional x_staged & accum_f32 Zero!
template <int ActiveT, int PrepMode>
__global__ __launch_bounds__(288, 2) void moe_router_fused_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ bias, float route_scale, float* __restrict__ router_logits,
    float* __restrict__ scores_buf, float* __restrict__ raws_buf,
    std::int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
    std::int32_t* __restrict__ expert_counts, std::int32_t* __restrict__ expert_offsets,
    std::int32_t* __restrict__ sorted_pairs, std::int32_t* __restrict__ active_experts,
    std::int32_t* __restrict__ num_active, std::int32_t* __restrict__ done_counter,
    half* __restrict__ x_staged, float* __restrict__ accum_f32,
    std::uint32_t* __restrict__ chunk_descs, std::int32_t* __restrict__ num_chunks) {
    constexpr int kWarps = 9;
    __shared__ float smem[ActiveT][kWarps];
    __shared__ float s_cs[64];
    __shared__ int s_cid[64];
    __shared__ int s_ids[ActiveT * kTopK];
    __shared__ int s_wsum[4];
    __shared__ int s_wact[4];
    __shared__ int s_wch[4];
    __shared__ int s_is_last;

    const int row  = static_cast<int>(blockIdx.x); // 0..127
    const int tid  = threadIdx.x;                  // 0..287
    const int warp = tid >> 5;                     // 0..8
    const int lane = tid & 31;

    if constexpr (PrepMode != 0) {
        const int g_tid = row * 288 + tid;
        if (g_tid < ActiveT * (kHidden / 8)) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x) + g_tid);
            alignas(16) half2 h[4];
            if constexpr (PrepMode == 1) {
                bf16x8_to_staged_h2(raw, h);
            } else {
                bf16x8_to_h2(raw, h);
            }
            reinterpret_cast<uint4*>(x_staged)[g_tid] = *reinterpret_cast<const uint4*>(h);
        }
        if (g_tid < ActiveT * (kHidden / 4)) {
            reinterpret_cast<float4*>(accum_f32)[g_tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const uint4 wv = ld_cs_u4(
        reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * kHidden) + tid);
    const float bval = (tid < ActiveT) ? __ldg(bias + row) : 0.0f;
    const auto* wb   = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 wf0 = __bfloat1622float2(wb[0]);
    const float2 wf1 = __bfloat1622float2(wb[1]);
    const float2 wf2 = __bfloat1622float2(wb[2]);
    const float2 wf3 = __bfloat1622float2(wb[3]);

#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        const uint4 xv  = __ldg(reinterpret_cast<const uint4*>(
                                    x + static_cast<std::int64_t>(ti) * kHidden) + tid);
        const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 x0 = __bfloat1622float2(xb[0]);
        const float2 x1 = __bfloat1622float2(xb[1]);
        const float2 x2 = __bfloat1622float2(xb[2]);
        const float2 x3 = __bfloat1622float2(xb[3]);
        const float a0  = fmaf(wf0.x, x0.x, fmaf(wf1.x, x1.x, fmaf(wf2.x, x2.x, wf3.x * x3.x)));
        const float a1  = fmaf(wf0.y, x0.y, fmaf(wf1.y, x1.y, fmaf(wf2.y, x2.y, wf3.y * x3.y)));
        const float ws  = warp_sum(a0 + a1);
        if (lane == 0) { smem[ti][warp] = ws; }
    }
    __syncthreads();

    if (tid < ActiveT) {
        const float s = (((smem[tid][0] + smem[tid][1]) + (smem[tid][2] + smem[tid][3])) +
                         ((smem[tid][4] + smem[tid][5]) + (smem[tid][6] + smem[tid][7]))) +
                        smem[tid][8];
        const std::int64_t base = static_cast<std::int64_t>(tid) * kNumExperts + row;
        router_logits[base]     = s;
        const float r           = 1.0f / (1.0f + expf(-s));
        st_cg_f32(&raws_buf[base], r);
        st_cg_f32(&scores_buf[base], r + bval);
        __threadfence();
    }
    __syncwarp(0xFFFFFFFFu);
    if (tid == 0) {
        s_is_last = (atomicAdd(done_counter, 1) == 127) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) { return; }
    if (tid == 0) { done_counter[0] = 0; }
    asm volatile("" ::: "memory");

    block_bitonic_top8_and_group_small_t<ActiveT>(
        scores_buf, raws_buf, route_scale, s_cs, s_cid, s_ids, s_wsum, s_wact, s_wch, topk_ids,
        topk_weights, expert_counts, expert_offsets, sorted_pairs, active_experts, num_active,
        chunk_descs, num_chunks);
}

// ============================================================================
// 1c. Group C & Group D Mega-Fused Pre-MoE-to-Router Kernels (T == 1, 64 CTAs x 288t)
// ============================================================================

struct MoeAttnResSources {
    const __nv_bfloat16* sources[5];
};

// Group C: ZERO-BARRIER Fused AttnRes<S, Q=1> + mlp_norm + x_staged + Router + Bitonic Top-8!
// Works on ANY GPU (0 grid barriers -> zero deadlock risk, 0 spills, 100% bit-exact!).
template <int S, int PrepMode>
__global__ __launch_bounds__(288, 2) void attn_res_moe_router_t1_kernel(
    MoeAttnResSources src_args, const float* __restrict__ query,
    const __nv_bfloat16* __restrict__ mlp_norm_w, const __nv_bfloat16* __restrict__ router_w,
    const float* __restrict__ router_bias, float route_scale, float eps,
    __nv_bfloat16* __restrict__ mlp_out, float* __restrict__ router_logits,
    float* __restrict__ scores_buf, float* __restrict__ raws_buf,
    std::int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
    std::int32_t* __restrict__ done_counter, half* __restrict__ x_staged) {
    constexpr int kWarps   = 9;
    constexpr float kScale = 0.020833333333333332f;
    __shared__ float s_red[S * 2][kWarps];
    __shared__ float s_sc[S * 2];
    __shared__ float s_cs[32];
    __shared__ int s_cid[32];
    __shared__ int s_is_last;

    const int row0  = blockIdx.x * 2;
    const int tid   = threadIdx.x; // 0..287
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int idx   = tid * 8;

    // Issue router_w + bias loads upfront so HBM2 fetches overlap AttnRes compute!
    const uint4* w0 = reinterpret_cast<const uint4*>(router_w + static_cast<std::int64_t>(row0) * kHidden);
    const uint4* w1 = reinterpret_cast<const uint4*>(router_w + static_cast<std::int64_t>(row0 + 1) * kHidden);
    const uint4 wv0 = ld_cs_u4(w0 + tid);
    const uint4 wv1 = ld_cs_u4(w1 + tid);
    float b0 = 0.0f, b1 = 0.0f;
    if (tid == 0) {
        b0 = __ldg(router_bias + row0);
        b1 = __ldg(router_bias + row0 + 1);
    }

    // 1-pass AttnRes: compute BOTH sq[s] AND raw_dot[s] in 1 __syncthreads()!
    const float4 q0 = __ldg(reinterpret_cast<const float4*>(query + idx));
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(query + idx + 4));
    float v_reg[S][8];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        load_bf16x8(src_args.sources[s] + idx, v_reg[s]);
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { sq = fmaf(v_reg[s][j], v_reg[s][j], sq); }
        float dt = fmaf(q0.x, v_reg[s][0],
                        fmaf(q0.y, v_reg[s][1], fmaf(q0.z, v_reg[s][2], q0.w * v_reg[s][3])));
        dt = fmaf(q1.x, v_reg[s][4],
                  fmaf(q1.y, v_reg[s][5], fmaf(q1.z, v_reg[s][6], fmaf(q1.w, v_reg[s][7], dt))));
        sq = warp_sum(sq);
        dt = warp_sum(dt);
        if (lane == 0) {
            s_red[s][warp]     = sq;
            s_red[S + s][warp] = dt;
        }
    }
    __syncthreads();

    for (int k = warp; k < 2 * S; k += kWarps) {
        const float sum = warp_sum((lane < kWarps) ? s_red[k][lane] : 0.0f);
        if (lane == 0) { s_sc[k] = sum; }
    }
    __syncthreads();

    float inv_s[S], sc[S], mx = -1e30f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        inv_s[s] = rsqrtf(s_sc[s] * (1.0f / 2304.0f) + eps);
        sc[s]    = s_sc[S + s] * inv_s[s] * kScale;
        mx       = fmaxf(mx, sc[s]);
    }
    float ws[S], den = 0.0f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        ws[s] = expf(sc[s] - mx);
        den += ws[s];
    }
    const float inv_d = 1.0f / den;
#pragma unroll
    for (int s = 0; s < S; ++s) { ws[s] = (ws[s] * inv_d) * inv_s[s]; }

    float mixed[8], sq_m = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s) { acc = fmaf(ws[s], v_reg[s][j], acc); }
        mixed[j] = acc;
        sq_m     = fmaf(acc, acc, sq_m);
    }
    sq_m = warp_sum(sq_m);
    if (lane == 0) { s_red[0][warp] = sq_m; }
    __syncthreads();
    if (warp == 0) {
        const float sum = warp_sum((lane < kWarps) ? s_red[0][lane] : 0.0f);
        if (lane == 0) { s_sc[0] = rsqrtf(sum * (1.0f / 2304.0f) + eps); }
    }
    __syncthreads();

    const float inv_out = s_sc[0];
    float nw[8];
    load_bf16x8(mlp_norm_w + idx, nw);
#pragma unroll
    for (int j = 0; j < 8; ++j) { mixed[j] = mixed[j] * inv_out * nw[j]; }
    const uint4 xpack = pack_bf16x8(mixed);

    if (blockIdx.x == 0) {
        reinterpret_cast<uint4*>(mlp_out)[tid] = xpack;
        if constexpr (PrepMode != 0) {
            alignas(16) half2 h[4];
            if constexpr (PrepMode == 1) {
                bf16x8_to_staged_h2(xpack, h);
            } else {
                bf16x8_to_h2(xpack, h);
            }
            reinterpret_cast<uint4*>(x_staged)[tid] = *reinterpret_cast<const uint4*>(h);
        }
    }

    const auto* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const auto* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
    const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xpack);
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(wb0[j]);
        const float2 f1 = __bfloat1622float2(wb1[j]);
        const float2 xf = __bfloat1622float2(xb[j]);
        a0              = fmaf(f0.x, xf.x, fmaf(f0.y, xf.y, a0));
        a1              = fmaf(f1.x, xf.x, fmaf(f1.y, xf.y, a1));
    }
    const float w0s = warp_sum(a0), w1s = warp_sum(a1);
    if (lane == 0) {
        s_red[0][warp] = w0s;
        s_red[1][warp] = w1s;
    }
    __syncthreads();

    if (tid == 0) {
        const float s0 = (((s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3])) +
                          ((s_red[0][4] + s_red[0][5]) + (s_red[0][6] + s_red[0][7]))) +
                         s_red[0][8];
        const float s1 = (((s_red[1][0] + s_red[1][1]) + (s_red[1][2] + s_red[1][3])) +
                          ((s_red[1][4] + s_red[1][5]) + (s_red[1][6] + s_red[1][7]))) +
                         s_red[1][8];
        router_logits[row0 + 0] = s0;
        router_logits[row0 + 1] = s1;
        const float r0          = 1.0f / (1.0f + expf(-s0));
        const float r1          = 1.0f / (1.0f + expf(-s1));
        st_cg_f32(&raws_buf[row0 + 0], r0);
        st_cg_f32(&raws_buf[row0 + 1], r1);
        st_cg_f32(&scores_buf[row0 + 0], r0 + b0);
        st_cg_f32(&scores_buf[row0 + 1], r1 + b1);
        __threadfence();
        s_is_last = (atomicAdd(done_counter, 1) == 63) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) { return; }
    if (tid == 0) { done_counter[0] = 0; }
    asm volatile("" ::: "memory");
    block_bitonic_top8_128(scores_buf, raws_buf, route_scale, s_cs, s_cid, topk_ids, topk_weights);
}

// Group D: Mega-Fused 2-Barrier 64x288 Pre-MoE Core (ALL 5 stages in ONE launch at T == 1!)
//   Phase 0+1 (0 bars): Replicated AttnRes<S,1>+Prep + Down [4608->64] (0 loops, 0 z HBM!)
//   -- Grid Barrier 1 (64 CTAs) --
//   Phase 2: UpBlend (64 CTAs x 36 ch x 8t = 288t exact!) -> y_buf + partial_sq[64]
//   -- Grid Barrier 2 (64 CTAs) --
//   Phase 3+4: PostNorm + x_staged + Router (288t x 1 uint4, 0 loops!) + Bitonic Top-8!
template <int S, int PrepMode>
__global__ __launch_bounds__(288, 2) void attn_res_loop_ctrl_moe_router_t1_kernel(
    MoeAttnResSources src_args, const float* __restrict__ query,
    const __nv_bfloat16* __restrict__ msg, const __nv_bfloat16* __restrict__ down_w,
    const __nv_bfloat16* __restrict__ gf_w, const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ router_w, const float* __restrict__ router_bias,
    float route_scale, float eps, __nv_bfloat16* __restrict__ cur_buf,
    __nv_bfloat16* __restrict__ h_buf, __nv_bfloat16* __restrict__ y_buf,
    float* __restrict__ partial_sq, __nv_bfloat16* __restrict__ mlp_out,
    unsigned int* __restrict__ bar_word, float* __restrict__ router_logits,
    float* __restrict__ scores_buf, float* __restrict__ raws_buf,
    std::int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights,
    std::int32_t* __restrict__ router_done, half* __restrict__ x_staged) {
    constexpr int kWarps   = 9;
    constexpr float kScale = 0.020833333333333332f;
    __shared__ float s_red[S * 2][kWarps];
    __shared__ float s_sc[S * 2];
    __shared__ float s_h[64];
    __shared__ float s_cs[32];
    __shared__ int s_cid[32];
    __shared__ float s_inv_y;
    __shared__ int s_is_last;

    const int bid = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, idx = tid * 8;

    // Issue down_w loads upfront so HBM2 fetches overlap AttnRes+Prep!
    const uint4* dw_ptr = reinterpret_cast<const uint4*>(down_w + static_cast<std::int64_t>(bid) * 4608);
    const uint4 dw_cur  = ld_cs_u4(dw_ptr + tid);
    const uint4 dw_msg  = ld_cs_u4(dw_ptr + 288 + tid);

    const float4 q0 = __ldg(reinterpret_cast<const float4*>(query + idx));
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(query + idx + 4));
    float v_reg[S][8];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        load_bf16x8(src_args.sources[s] + idx, v_reg[s]);
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { sq = fmaf(v_reg[s][j], v_reg[s][j], sq); }
        float dt = fmaf(q0.x, v_reg[s][0],
                        fmaf(q0.y, v_reg[s][1], fmaf(q0.z, v_reg[s][2], q0.w * v_reg[s][3])));
        dt = fmaf(q1.x, v_reg[s][4],
                  fmaf(q1.y, v_reg[s][5], fmaf(q1.z, v_reg[s][6], fmaf(q1.w, v_reg[s][7], dt))));
        sq = warp_sum(sq);
        dt = warp_sum(dt);
        if (lane == 0) {
            s_red[s][warp]     = sq;
            s_red[S + s][warp] = dt;
        }
    }
    __syncthreads();

    for (int k = warp; k < 2 * S; k += kWarps) {
        const float sum = warp_sum((lane < kWarps) ? s_red[k][lane] : 0.0f);
        if (lane == 0) { s_sc[k] = sum; }
    }
    __syncthreads();

    float inv_s[S], sc[S], mx = -1e30f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        inv_s[s] = rsqrtf(s_sc[s] * (1.0f / 2304.0f) + eps);
        sc[s]    = s_sc[S + s] * inv_s[s] * kScale;
        mx       = fmaxf(mx, sc[s]);
    }
    float ws[S], den = 0.0f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        ws[s] = expf(sc[s] - mx);
        den += ws[s];
    }
    const float inv_d = 1.0f / den;
#pragma unroll
    for (int s = 0; s < S; ++s) { ws[s] = (ws[s] * inv_d) * inv_s[s]; }

    float cur_v[8], sq_c = 0.0f;
    uint4 cur_raw;
    auto* cur_b = reinterpret_cast<__nv_bfloat162*>(&cur_raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = 0.0f, b = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s) {
            a = fmaf(ws[s], v_reg[s][2 * j], a);
            b = fmaf(ws[s], v_reg[s][2 * j + 1], b);
        }
        cur_b[j]         = __floats2bfloat162_rn(a, b);
        const float2 bf  = __bfloat1622float2(cur_b[j]);
        cur_v[2 * j]     = bf.x;
        cur_v[2 * j + 1] = bf.y;
        sq_c             = fmaf(bf.x, bf.x, fmaf(bf.y, bf.y, sq_c));
    }
    if (bid == 0) { st_cg_u4(reinterpret_cast<uint4*>(cur_buf) + tid, cur_raw); }

    float msg_v[8], sq_m = 0.0f;
    load_bf16x8(msg + idx, msg_v);
#pragma unroll
    for (int j = 0; j < 8; ++j) { sq_m = fmaf(msg_v[j], msg_v[j], sq_m); }
    sq_c = warp_sum(sq_c);
    sq_m = warp_sum(sq_m);
    if (lane == 0) {
        s_red[0][warp] = sq_c;
        s_red[1][warp] = sq_m;
    }
    __syncthreads();
    if (warp < 2) {
        const float sum = warp_sum((lane < kWarps) ? s_red[warp][lane] : 0.0f);
        if (lane == 0) { s_sc[warp] = rsqrtf(sum * (1.0f / 2304.0f) + eps); }
    }
    __syncthreads();

    // Phase 1: Down [4608->64] directly from registers (ZERO loops, ZERO z HBM!)
    const float ic  = s_sc[0], im = s_sc[1];
    const auto* wbc = reinterpret_cast<const __nv_bfloat162*>(&dw_cur);
    const auto* wbm = reinterpret_cast<const __nv_bfloat162*>(&dw_msg);
    float acc_c = 0.0f, acc_m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 wc = __bfloat1622float2(wbc[j]);
        const float2 wm = __bfloat1622float2(wbm[j]);
        acc_c           = fmaf(wc.x, cur_v[2 * j], fmaf(wc.y, cur_v[2 * j + 1], acc_c));
        acc_m           = fmaf(wm.x, msg_v[2 * j], fmaf(wm.y, msg_v[2 * j + 1], acc_m));
    }
    const float w_acc = warp_sum(acc_c * ic + acc_m * im);
    if (lane == 0) { s_red[0][warp] = w_acc; }
    __syncthreads();
    if (tid == 0) {
        const float hval = (((s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3])) +
                            ((s_red[0][4] + s_red[0][5]) + (s_red[0][6] + s_red[0][7]))) +
                           s_red[0][8];
        const __nv_bfloat16 hv = __float2bfloat16_rn(hval);
        st_cg_u16(&h_buf[bid], *reinterpret_cast<const std::uint16_t*>(&hv));
    }

    grid_barrier_64(bar_word); // Barrier 1

    // Phase 2: UpBlend (64 CTAs x 36 ch x 8t = 288t exact!)
    if (tid < 64) {
        const std::uint16_t hu = ld_cg_u16(&h_buf[tid]);
        s_h[tid]               = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&hu));
    }
    __syncthreads();

    const int ch_loc = tid >> 3, sub = tid & 7, ch = bid * 36 + ch_loc, k_off = sub * 8;
    const uint4 gw = ld_cs_u4(gf_w + static_cast<std::int64_t>(ch) * 64 + k_off);
    const uint4 fw = ld_cs_u4(gf_w + static_cast<std::int64_t>(2304 + ch) * 64 + k_off);
    const auto* gb = reinterpret_cast<const __nv_bfloat162*>(&gw);
    const auto* fb = reinterpret_cast<const __nv_bfloat162*>(&fw);
    float g_acc = 0.0f, f_acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 g0 = __bfloat1622float2(gb[j]);
        const float2 f0 = __bfloat1622float2(fb[j]);
        g_acc = fmaf(g0.x, s_h[k_off + 2 * j], fmaf(g0.y, s_h[k_off + 2 * j + 1], g_acc));
        f_acc = fmaf(f0.x, s_h[k_off + 2 * j], fmaf(f0.y, s_h[k_off + 2 * j + 1], f_acc));
    }
    g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, 1, 8);
    g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, 2, 8);
    g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, 4, 8);
    f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, 1, 8);
    f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, 2, 8);
    f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, 4, 8);

    float y_sq = 0.0f;
    if (sub == 0) {
        const std::uint16_t cu16 = ld_cg_u16(&cur_buf[ch]);
        const float cv           = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&cu16));
        const float mv           = __bfloat162float(__ldg(msg + ch));
        const float y            = (1.0f - tanhf(f_acc)) * cv + tanhf(g_acc) * mv;
        y_sq                     = y * y;
        const __nv_bfloat16 ybf  = __float2bfloat16_rn(y);
        st_cg_u16(&y_buf[ch], *reinterpret_cast<const std::uint16_t*>(&ybf));
    }
    const float wsum = warp_sum(y_sq);
    if (lane == 0) { s_red[0][warp] = wsum; }
    __syncthreads();
    if (tid == 0) {
        const float tot = (((s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3])) +
                           ((s_red[0][4] + s_red[0][5]) + (s_red[0][6] + s_red[0][7]))) +
                          s_red[0][8];
        st_cg_f32(&partial_sq[bid], tot);
    }

    grid_barrier_64(bar_word); // Barrier 2

    // Phase 3+4: PostNorm + x_staged + Router + Bitonic Top-8!
    const int row0  = bid * 2;
    const uint4* w0 = reinterpret_cast<const uint4*>(router_w + static_cast<std::int64_t>(row0) * kHidden);
    const uint4* w1 = reinterpret_cast<const uint4*>(router_w + static_cast<std::int64_t>(row0 + 1) * kHidden);
    const uint4 wv0 = ld_cs_u4(w0 + tid);
    const uint4 wv1 = ld_cs_u4(w1 + tid);
    const uint4 yv  = ld_cg_u4(reinterpret_cast<const uint4*>(y_buf) + tid);
    const uint4 nwv = __ldg(reinterpret_cast<const uint4*>(norm_w) + tid);
    float b0 = 0.0f, b1 = 0.0f;
    if (tid == 0) {
        b0 = __ldg(router_bias + row0);
        b1 = __ldg(router_bias + row0 + 1);
    }

    if (warp == 0) {
        const float acc = warp_reduce_64_f4(partial_sq, lane);
        if (lane == 0) { s_inv_y = rsqrtf(acc * (1.0f / 2304.0f) + eps); }
    }
    __syncthreads();
    const float inv_y = s_inv_y;

    uint4 xpack;
    auto* xbp       = reinterpret_cast<__nv_bfloat162*>(&xpack);
    const auto* ybp = reinterpret_cast<const __nv_bfloat162*>(&yv);
    const auto* nwp = reinterpret_cast<const __nv_bfloat162*>(&nwv);
    const auto* wb0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
    const auto* wb1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 yf  = __bfloat1622float2(ybp[j]);
        const float2 nwf = __bfloat1622float2(nwp[j]);
        xbp[j]           = __floats2bfloat162_rn(yf.x * inv_y * nwf.x, yf.y * inv_y * nwf.y);
        const float2 xf  = __bfloat1622float2(xbp[j]);
        const float2 f0  = __bfloat1622float2(wb0[j]);
        const float2 f1  = __bfloat1622float2(wb1[j]);
        a0               = fmaf(f0.x, xf.x, fmaf(f0.y, xf.y, a0));
        a1               = fmaf(f1.x, xf.x, fmaf(f1.y, xf.y, a1));
    }

    if (bid == 0) {
        reinterpret_cast<uint4*>(mlp_out)[tid] = xpack;
        if constexpr (PrepMode != 0) {
            alignas(16) half2 h[4];
            if constexpr (PrepMode == 1) {
                bf16x8_to_staged_h2(xpack, h);
            } else {
                bf16x8_to_h2(xpack, h);
            }
            reinterpret_cast<uint4*>(x_staged)[tid] = *reinterpret_cast<const uint4*>(h);
        }
    }

    const float w0s = warp_sum(a0), w1s = warp_sum(a1);
    if (lane == 0) {
        s_red[0][warp] = w0s;
        s_red[1][warp] = w1s;
    }
    __syncthreads();

    if (tid == 0) {
        const float s0 = (((s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3])) +
                          ((s_red[0][4] + s_red[0][5]) + (s_red[0][6] + s_red[0][7]))) +
                         s_red[0][8];
        const float s1 = (((s_red[1][0] + s_red[1][1]) + (s_red[1][2] + s_red[1][3])) +
                          ((s_red[1][4] + s_red[1][5]) + (s_red[1][6] + s_red[1][7]))) +
                         s_red[1][8];
        router_logits[row0 + 0] = s0;
        router_logits[row0 + 1] = s1;
        const float r0          = 1.0f / (1.0f + expf(-s0));
        const float r1          = 1.0f / (1.0f + expf(-s1));
        st_cg_f32(&raws_buf[row0 + 0], r0);
        st_cg_f32(&raws_buf[row0 + 1], r1);
        st_cg_f32(&scores_buf[row0 + 0], r0 + b0);
        st_cg_f32(&scores_buf[row0 + 1], r1 + b1);
        __threadfence();
        s_is_last = (atomicAdd(router_done, 1) == 63) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) { return; }
    if (tid == 0) { router_done[0] = 0; }
    asm volatile("" ::: "memory");
    block_bitonic_top8_128(scores_buf, raws_buf, route_scale, s_cs, s_cid, topk_ids, topk_weights);
}

// Zero-Redundancy T-CTA Pre-MoE Non-Core Prep (T in [2..8], T CTAs x 288t, 0 grid barriers!):
// Fuses AttnRes<S, Q=1> + mlp_norm + x_staged + accum_f32 zero in ONE launch without 64x redundant reads!
// Followed by 128-CTA pure GEMV + 2-token-parallel Bitonic Top-8 moe_router_fused_kernel<ActiveT, 0>.
template <int S, int PrepMode>
__global__ __launch_bounds__(288, 2) void attn_res_mlp_norm_prep_small_t_kernel(
    MoeAttnResSources src_args, const float* __restrict__ query,
    const __nv_bfloat16* __restrict__ mlp_norm_w, float eps, __nv_bfloat16* __restrict__ mlp_out,
    half* __restrict__ x_staged, float* __restrict__ accum_f32) {
    constexpr int kWarps   = 9;
    constexpr float kScale = 0.020833333333333332f;
    __shared__ float s_red[S * 2][kWarps];
    __shared__ float s_sc[S * 2];

    const int ti            = static_cast<int>(blockIdx.x);
    const int tid           = threadIdx.x; // 0..287
    const int warp          = tid >> 5;
    const int lane          = tid & 31;
    const int idx           = tid * 8;
    const std::int64_t toff = static_cast<std::int64_t>(ti) * kHidden;

    if constexpr (PrepMode != 0) {
        auto* af4 = reinterpret_cast<float4*>(accum_f32 + toff);
        af4[tid * 2 + 0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        af4[tid * 2 + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const float4 q0 = __ldg(reinterpret_cast<const float4*>(query + idx));
    const float4 q1 = __ldg(reinterpret_cast<const float4*>(query + idx + 4));
    const uint4 nwv = __ldg(reinterpret_cast<const uint4*>(mlp_norm_w) + tid);
    const auto* nwp = reinterpret_cast<const __nv_bfloat162*>(&nwv);

    uint4 s_u4[S];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        s_u4[s]         = __ldg(reinterpret_cast<const uint4*>(src_args.sources[s] + toff + idx));
        const auto* sb  = reinterpret_cast<const __nv_bfloat162*>(&s_u4[s]);
        const float2 v0 = __bfloat1622float2(sb[0]);
        const float2 v1 = __bfloat1622float2(sb[1]);
        const float2 v2 = __bfloat1622float2(sb[2]);
        const float2 v3 = __bfloat1622float2(sb[3]);
        float sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, v1.y * v1.y)));
        sq       = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, sq))));
        float dt = fmaf(q0.x, v0.x, fmaf(q0.y, v0.y, fmaf(q0.z, v1.x, q0.w * v1.y)));
        dt       = fmaf(q1.x, v2.x, fmaf(q1.y, v2.y, fmaf(q1.z, v3.x, fmaf(q1.w, v3.y, dt))));
        sq       = warp_sum(sq);
        dt       = warp_sum(dt);
        if (lane == 0) {
            s_red[s][warp]     = sq;
            s_red[S + s][warp] = dt;
        }
    }
    __syncthreads();

    for (int k = warp; k < 2 * S; k += kWarps) {
        const float sum = warp_sum((lane < kWarps) ? s_red[k][lane] : 0.0f);
        if (lane == 0) { s_sc[k] = sum; }
    }
    __syncthreads();

    float inv_s[S], sc[S], mx = -1e30f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        inv_s[s] = rsqrtf(s_sc[s] * (1.0f / 2304.0f) + eps);
        sc[s]    = s_sc[S + s] * inv_s[s] * kScale;
        mx       = fmaxf(mx, sc[s]);
    }
    float ws[S], den = 0.0f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        ws[s] = expf(sc[s] - mx);
        den += ws[s];
    }
    const float inv_d = 1.0f / den;
#pragma unroll
    for (int s = 0; s < S; ++s) { ws[s] = (ws[s] * inv_d) * inv_s[s]; }

    float mixed[8] = {};
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const auto* sb = reinterpret_cast<const __nv_bfloat162*>(&s_u4[s]);
        const float w  = ws[s];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 vf  = __bfloat1622float2(sb[j]);
            mixed[2 * j]     = fmaf(w, vf.x, mixed[2 * j]);
            mixed[2 * j + 1] = fmaf(w, vf.y, mixed[2 * j + 1]);
        }
    }
    float sq_m = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { sq_m = fmaf(mixed[j], mixed[j], sq_m); }
    sq_m = warp_sum(sq_m);
    if (lane == 0) { s_red[0][warp] = sq_m; }
    __syncthreads();
    if (warp == 0) {
        const float sum = warp_sum((lane < kWarps) ? s_red[0][lane] : 0.0f);
        if (lane == 0) { s_sc[0] = rsqrtf(sum * (1.0f / 2304.0f) + eps); }
    }
    __syncthreads();

    const float inv_out = s_sc[0];
    uint4 xpack;
    auto* xbp = reinterpret_cast<__nv_bfloat162*>(&xpack);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 nf = __bfloat1622float2(nwp[j]);
        xbp[j]          = __floats2bfloat162_rn(mixed[2 * j] * inv_out * nf.x,
                                                mixed[2 * j + 1] * inv_out * nf.y);
    }
    reinterpret_cast<uint4*>(mlp_out + toff)[tid] = xpack;
    if constexpr (PrepMode != 0) {
        alignas(16) half2 h[4];
        if constexpr (PrepMode == 1) {
            bf16x8_to_staged_h2(xpack, h);
        } else {
            bf16x8_to_h2(xpack, h);
        }
        reinterpret_cast<uint4*>(x_staged + toff)[tid] = *reinterpret_cast<const uint4*>(h);
    }
}

// Large-T (T > 64, prefill) separate topk + grouping
__global__ void moe_route_topk_large_kernel(const float* __restrict__ logits,
                                            const float* __restrict__ bias, float route_scale,
                                            std::int32_t* __restrict__ topk_ids,
                                            float* __restrict__ topk_weights, int tokens) {
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (t >= tokens) { return; }
    warp_select_top8_128(logits + static_cast<std::int64_t>(t) * kNumExperts, bias, route_scale,
                         topk_ids + t * kTopK, topk_weights + t * kTopK, nullptr);
}

__global__ void moe_group_assignments_large_kernel(
    const std::int32_t* __restrict__ topk_ids, int tokens,
    std::int32_t* __restrict__ expert_counts, std::int32_t* __restrict__ expert_offsets,
    std::int32_t* __restrict__ sorted_pairs, std::int32_t* __restrict__ active_experts,
    std::int32_t* __restrict__ num_active, int chunk_size,
    std::uint32_t* __restrict__ chunk_descs, std::int32_t* __restrict__ num_chunks) {
    __shared__ int s_cnt[kNumExperts];
    __shared__ int s_off[kNumExperts];
    __shared__ int s_ch[kNumExperts];
    __shared__ int s_wsum[4];
    __shared__ int s_wact[4];
    __shared__ int s_wch[4];

    const int tid   = static_cast<int>(threadIdx.x); // 0..511
    const int total = tokens * kTopK;

    if (tid < kNumExperts) { s_cnt[tid] = 0; }
    __syncthreads();

    for (int i = tid; i < total; i += 512) {
        const int e = __ldg(topk_ids + i);
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid < kNumExperts) {
        const int e     = tid;
        const int warp  = e >> 5;
        const int lane  = e & 31;
        const int cnt   = s_cnt[e];
        expert_counts[e] = cnt;

        const int n_ch = (chunk_size > 0 && cnt > 0) ? ((cnt + chunk_size - 1) / chunk_size) : 0;
        int off_inc    = cnt;
        int act_inc    = (cnt > 0) ? 1 : 0;
        int ch_inc     = n_ch;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int o = __shfl_up_sync(0xFFFFFFFFu, off_inc, d);
            const int a = __shfl_up_sync(0xFFFFFFFFu, act_inc, d);
            const int c = __shfl_up_sync(0xFFFFFFFFu, ch_inc, d);
            if (lane >= d) {
                off_inc += o;
                act_inc += a;
                ch_inc += c;
            }
        }
        if (lane == 31) {
            s_wsum[warp] = off_inc;
            s_wact[warp] = act_inc;
            s_wch[warp]  = ch_inc;
        }
        s_off[e] = off_inc; // temporarily hold warp-local inclusive sum
        s_ch[e]  = ch_inc;
    }
    __syncthreads();

    if (tid < kNumExperts) {
        const int e     = tid;
        const int warp  = e >> 5;
        const int cnt   = s_cnt[e];
        const int n_ch  = (chunk_size > 0 && cnt > 0) ? ((cnt + chunk_size - 1) / chunk_size) : 0;
        const int o_inc = s_off[e];
        const int c_inc = s_ch[e];
        int warp_off_base = 0;
        int warp_act_base = 0;
        int warp_ch_base  = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp) {
                warp_off_base += s_wsum[w];
                warp_act_base += s_wact[w];
                warp_ch_base += s_wch[w];
            }
        }
        // Recompute warp-local active prefix cleanly using lane ballot!
        const unsigned act_mask = __ballot_sync(0xFFFFFFFFu, cnt > 0);
        const int my_act_in_w   = __popc(act_mask & ((1u << (e & 31)) - 1u));
        const int my_off        = warp_off_base + o_inc - cnt;
        const int my_act        = warp_act_base + my_act_in_w;
        const int my_ch         = warp_ch_base + c_inc - n_ch;

        expert_offsets[e] = my_off;
        s_off[e]          = my_off;
        if (cnt > 0) { active_experts[my_act] = e; }
        if (n_ch > 0) {
            for (int c = 0; c < n_ch; ++c) {
                const int base = my_off + c * chunk_size;
                const int len  = min(chunk_size, cnt - c * chunk_size);
                chunk_descs[my_ch + c] = static_cast<std::uint32_t>(e) |
                                         (static_cast<std::uint32_t>(len - 1) << 7) |
                                         (static_cast<std::uint32_t>(base) << 13);
            }
        }
        if (e == 127) {
            expert_offsets[kNumExperts] = warp_off_base + o_inc;
            num_active[0]               = warp_act_base + __popc(act_mask);
            if (chunk_size > 0) { num_chunks[0] = warp_ch_base + c_inc; }
        }
    }
    __syncthreads();

    for (int i = tid; i < total; i += 512) {
        const int e   = __ldg(topk_ids + i);
        const int dst = atomicAdd(&s_off[e], 1);
        sorted_pairs[dst] = i;
    }
}

// ============================================================================
// 2. Warp-Aligned Zero-Spill NVFP4 T == 1 Kernels (128 threads/CTA, <=64 regs!)
//    - w13: 8 threads/row (128B exact cache line, 9 exact K-iters, 64-reg 8 blks/SM
//           -> 693 GB/s on V100!, 3 warp shuffles, 0 barriers in reduce!)
//    - w2:  288 CTAs (8 rows/CTA, 8 half-warps handle all 8 experts in parallel,
//           2 threads/row x uint4 = 32B exact HBM2 sector, 2-deep prefetch, 1 shuffle!)
// ============================================================================

__global__ __launch_bounds__(64, 8) void moe_nvfp4_t1_w13_l1_persist_kernel(
    const uint4* __restrict__ x_in, const std::uint8_t* __restrict__ w13_codes,
    const std::uint8_t* __restrict__ w13_scales, const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, int num_slabs, float gate_cap, float up_cap,
    half* __restrict__ inter_out) {
    const int tid         = threadIdx.x; // 0..63
    const int p_loc       = tid >> 3;    // 0..7 (8 pairs/CTA)
    const int k_lane      = tid & 7;     // 0..7 (128B exact cache line!)
    const int inter_local = num_slabs * kInterPerSlab;
    const int total_pairs = kTopK * inter_local;
    const half2 rebias    = __float2half2_rn(16384.0f);

    for (int pair_idx = static_cast<int>(blockIdx.x) * 8 + p_loc; pair_idx < total_pairs;
         pair_idx += static_cast<int>(gridDim.x) * 8) {
        const int slot     = pair_idx / inter_local;
        const int j_global = pair_idx - slot * inter_local;
        const int slab     = (num_slabs == 1) ? 0 : (j_global / kInterPerSlab);
        const int j_local  = (num_slabs == 1) ? j_global : (j_global - slab * kInterPerSlab);
        const int eid      = __ldg(topk_ids + slot);

        const std::int64_t row_base =
            (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kW13RowsSlab + 2 * j_local;
        const std::uint8_t* gc_ptr = w13_codes + row_base * 1152;
        const std::uint8_t* uc_ptr = gc_ptr + 1152;
        const std::uint8_t* gs_ptr = w13_scales + row_base * 144;
        const std::uint8_t* us_ptr = gs_ptr + 144;

        float acc_g      = 0.0f;
        float acc_u      = 0.0f;
        uint4 gw         = ld_cs_u4(gc_ptr + k_lane * 16);
        uint4 uw         = ld_cs_u4(uc_ptr + k_lane * 16);
        std::uint16_t gs = __ldg(reinterpret_cast<const std::uint16_t*>(gs_ptr + k_lane * 2));
        std::uint16_t us = __ldg(reinterpret_cast<const std::uint16_t*>(us_ptr + k_lane * 2));

#pragma unroll 1
        for (int it = 0; it < 9; ++it) {
            const int q  = it * 8 + k_lane;
            const int g0 = q * 2;
            uint4 gw_n{}, uw_n{};
            std::uint16_t gs_n = 0, us_n = 0;
            if (it < 8) {
                gw_n = ld_cs_u4(gc_ptr + (q + 8) * 16);
                uw_n = ld_cs_u4(uc_ptr + (q + 8) * 16);
                gs_n = __ldg(reinterpret_cast<const std::uint16_t*>(gs_ptr + (q + 8) * 2));
                us_n = __ldg(reinterpret_cast<const std::uint16_t*>(us_ptr + (q + 8) * 2));
            }

            half2 d0[4], d1[4];
            const uint4 a0 = __ldg(x_in + g0 * 2 + 0);
            const uint4 a1 = __ldg(x_in + g0 * 2 + 1);
            nvfp4_decode8_h2(gw.x, rebias, d0);
            nvfp4_decode8_h2(gw.y, rebias, d1);
            acc_g = fmaf(h2_dot16_u4_f32(a0, a1, d0, d1), decode_e4m3_raw(gs & 0xFFu), acc_g);
            nvfp4_decode8_h2(uw.x, rebias, d0);
            nvfp4_decode8_h2(uw.y, rebias, d1);
            acc_u = fmaf(h2_dot16_u4_f32(a0, a1, d0, d1), decode_e4m3_raw(us & 0xFFu), acc_u);

            const uint4 b0 = __ldg(x_in + (g0 + 1) * 2 + 0);
            const uint4 b1 = __ldg(x_in + (g0 + 1) * 2 + 1);
            nvfp4_decode8_h2(gw.z, rebias, d0);
            nvfp4_decode8_h2(gw.w, rebias, d1);
            acc_g = fmaf(h2_dot16_u4_f32(b0, b1, d0, d1), decode_e4m3_raw(gs >> 8), acc_g);
            nvfp4_decode8_h2(uw.z, rebias, d0);
            nvfp4_decode8_h2(uw.w, rebias, d1);
            acc_u = fmaf(h2_dot16_u4_f32(b0, b1, d0, d1), decode_e4m3_raw(us >> 8), acc_u);

            gw = gw_n;
            uw = uw_n;
            gs = gs_n;
            us = us_n;
        }

        acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 4, 8);
        acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 2, 8);
        acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 1, 8);
        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 4, 8);
        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 2, 8);
        acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 1, 8);

        if (k_lane == 0) {
            const float outer = (__ldg(w13_amax + eid) / __ldg(w13_denom)) * 256.0f;
            const float y     = softcapped_swiglu(acc_g * outer, acc_u * outer, gate_cap, up_cap) *
                                topk_weights[slot];
            const int blk8  = j_local & ~7;
            const int p8    = j_local & 7;
            const int dst_j = slab * kInterPerSlab + blk8 + ((p8 & 3) * 2 + (p8 >> 2));
            inter_out[static_cast<std::int64_t>(slot) * inter_local + dst_j] = __float2half_rn(y);
        }
    }
}

__global__ __launch_bounds__(128, 8) void moe_nvfp4_t1_w13_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w13_codes,
    const std::uint8_t* __restrict__ w13_scales, const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, int num_slabs, float gate_cap, float up_cap,
    half* __restrict__ inter_out) {
    __shared__ uint4 s_x[144][2];

    const int tid = threadIdx.x; // 0..127
    for (int g = tid; g < 144; g += 128) {
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(x + g * 16));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(x + g * 16 + 8));
        alignas(16) half2 xa0[4];
        alignas(16) half2 xa1[4];
        bf16x8_to_staged_h2(x0, xa0);
        bf16x8_to_staged_h2(x1, xa1);
        s_x[g][0] = *reinterpret_cast<const uint4*>(xa0);
        s_x[g][1] = *reinterpret_cast<const uint4*>(xa1);
    }
    __syncthreads();

    const int p_loc       = tid >> 3;
    const int k_lane      = tid & 7;
    const int inter_local = num_slabs * kInterPerSlab;
    const int j_global    = blockIdx.x * 16 + p_loc;
    const int slot        = blockIdx.y;
    const int slab        = j_global / kInterPerSlab;
    const int j_local     = j_global - slab * kInterPerSlab;
    const int eid         = topk_ids[slot];

    const std::int64_t row_base =
        (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kW13RowsSlab + 2 * j_local;
    const std::uint8_t* gc_ptr = w13_codes + row_base * 1152;
    const std::uint8_t* uc_ptr = gc_ptr + 1152;
    const std::uint8_t* gs_ptr = w13_scales + row_base * 144;
    const std::uint8_t* us_ptr = gs_ptr + 144;

    const half2 rebias = __float2half2_rn(16384.0f);
    float acc_g        = 0.0f;
    float acc_u        = 0.0f;

    uint4 gw         = ld_cs_u4(gc_ptr + k_lane * 16);
    uint4 uw         = ld_cs_u4(uc_ptr + k_lane * 16);
    std::uint16_t gs = __ldg(reinterpret_cast<const std::uint16_t*>(gs_ptr + k_lane * 2));
    std::uint16_t us = __ldg(reinterpret_cast<const std::uint16_t*>(us_ptr + k_lane * 2));

#pragma unroll 1
    for (int it = 0; it < 9; ++it) {
        const int q  = it * 8 + k_lane;
        const int g0 = q * 2;
        uint4 gw_n{}, uw_n{};
        std::uint16_t gs_n = 0, us_n = 0;
        if (it < 8) {
            gw_n = ld_cs_u4(gc_ptr + (q + 8) * 16);
            uw_n = ld_cs_u4(uc_ptr + (q + 8) * 16);
            gs_n = __ldg(reinterpret_cast<const std::uint16_t*>(gs_ptr + (q + 8) * 2));
            us_n = __ldg(reinterpret_cast<const std::uint16_t*>(us_ptr + (q + 8) * 2));
        }

        half2 d0[4], d1[4];
        const uint4 a0 = s_x[g0][0];
        const uint4 a1 = s_x[g0][1];
        nvfp4_decode8_h2(gw.x, rebias, d0);
        nvfp4_decode8_h2(gw.y, rebias, d1);
        acc_g = fmaf(h2_dot16_u4_f32(a0, a1, d0, d1), decode_e4m3_raw(gs & 0xFFu), acc_g);
        nvfp4_decode8_h2(uw.x, rebias, d0);
        nvfp4_decode8_h2(uw.y, rebias, d1);
        acc_u = fmaf(h2_dot16_u4_f32(a0, a1, d0, d1), decode_e4m3_raw(us & 0xFFu), acc_u);

        const uint4 b0 = s_x[g0 + 1][0];
        const uint4 b1 = s_x[g0 + 1][1];
        nvfp4_decode8_h2(gw.z, rebias, d0);
        nvfp4_decode8_h2(gw.w, rebias, d1);
        acc_g = fmaf(h2_dot16_u4_f32(b0, b1, d0, d1), decode_e4m3_raw(gs >> 8), acc_g);
        nvfp4_decode8_h2(uw.z, rebias, d0);
        nvfp4_decode8_h2(uw.w, rebias, d1);
        acc_u = fmaf(h2_dot16_u4_f32(b0, b1, d0, d1), decode_e4m3_raw(us >> 8), acc_u);

        gw = gw_n;
        uw = uw_n;
        gs = gs_n;
        us = us_n;
    }

    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 4, 8);
    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 2, 8);
    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 1, 8);
    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 4, 8);
    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 2, 8);
    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 1, 8);

    if (k_lane == 0) {
        const float outer = (__ldg(w13_amax + eid) / __ldg(w13_denom)) * 256.0f;
        const float y     = softcapped_swiglu(acc_g * outer, acc_u * outer, gate_cap, up_cap) *
                            topk_weights[slot];
        const int blk8  = j_local & ~7;
        const int p8    = j_local & 7;
        const int dst_j = slab * kInterPerSlab + blk8 + ((p8 & 3) * 2 + (p8 >> 2));
        inter_out[static_cast<std::int64_t>(slot) * inter_local + dst_j] = __float2half_rn(y);
    }
}

template <bool FusedAr>
__global__ __launch_bounds__(256, 4) void moe_nvfp4_t1_w2_kernel(
    const half* __restrict__ inter_in, const std::uint8_t* __restrict__ w2_codes,
    const std::uint8_t* __restrict__ w2_scales, const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom, const std::int32_t* __restrict__ topk_ids,
    int num_slabs, __nv_bfloat16* __restrict__ out, void* __restrict__ pkt_local,
    void* __restrict__ pkt_peer, const __nv_bfloat16* __restrict__ sconv_w,
    float* __restrict__ state_pool, const std::int32_t* __restrict__ lane_ids,
    std::size_t lane_stride, const __nv_bfloat16* __restrict__ residual_add) {
    __shared__ float s_exp[8][8];
    alignas(16) __shared__ __nv_bfloat16 s_local_bf16[8];
    __shared__ detail::Tp2Bf16x8Pack s_peer_pack;

    const int tid    = threadIdx.x;    // 0..255
    const int slot   = tid >> 5;       // 0..7 (1 warp per expert, ALL 8 experts in parallel!)
    const int r_loc  = (tid >> 2) & 7; // 0..7 (8 rows/CTA -> 288 CTAs = 3.6 CTAs/SM!)
    const int k_lane = tid & 3;        // 0..3 (4 threads x uint4 = 64B coalesced!)
    const int row    = blockIdx.x * 8 + r_loc;

    const int eid         = __ldg(topk_ids + slot);
    const float outer     = (__ldg(w2_amax + eid) / __ldg(w2_denom)) * 256.0f;
    const int inter_local = num_slabs * kInterPerSlab;
    const half2 rebias    = __float2half2_rn(16384.0f);
    float total           = 0.0f;

    for (int slab = 0; slab < num_slabs; ++slab) {
        const uint4* in_u4 = reinterpret_cast<const uint4*>(
            inter_in + static_cast<std::int64_t>(slot) * inter_local + slab * kInterPerSlab);
        const std::int64_t ridx  = (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kHidden + row;
        const std::uint8_t* cptr = w2_codes + ridx * 288;
        const std::uint8_t* sptr = w2_scales + ridx * 36;

        float acc         = 0.0f;
        uint4 w_cur       = ld_cs_u4(cptr + k_lane * 16);
        std::uint16_t s_c = __ldg(reinterpret_cast<const std::uint16_t*>(sptr + k_lane * 2));

#pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            const int q = it * 4 + k_lane; // 0..15
            uint4 w_nxt{};
            std::uint16_t s_n = 0;
            if (it < 3 || k_lane < 2) {
                w_nxt = ld_cs_u4(cptr + (q + 4) * 16);
                s_n   = __ldg(reinterpret_cast<const std::uint16_t*>(sptr + (q + 4) * 2));
            }
            half2 wd0[4], wd1[4];
            const uint4 a0 = __ldg(in_u4 + q * 4 + 0);
            const uint4 a1 = __ldg(in_u4 + q * 4 + 1);
            nvfp4_decode8_h2(w_cur.x, rebias, wd0);
            nvfp4_decode8_h2(w_cur.y, rebias, wd1);
            acc = fmaf(h2_dot16_u4_f32(a0, a1, wd0, wd1), decode_e4m3_raw(s_c & 0xFFu), acc);

            const uint4 b0 = __ldg(in_u4 + q * 4 + 2);
            const uint4 b1 = __ldg(in_u4 + q * 4 + 3);
            nvfp4_decode8_h2(w_cur.z, rebias, wd0);
            nvfp4_decode8_h2(w_cur.w, rebias, wd1);
            acc = fmaf(h2_dot16_u4_f32(b0, b1, wd0, wd1), decode_e4m3_raw(s_c >> 8), acc);

            w_cur = w_nxt;
            s_c   = s_n;
        }
        if (k_lane < 2) {
            const int q = 16 + k_lane; // 16..17
            half2 wd0[4], wd1[4];
            const uint4 a0 = __ldg(in_u4 + q * 4 + 0);
            const uint4 a1 = __ldg(in_u4 + q * 4 + 1);
            nvfp4_decode8_h2(w_cur.x, rebias, wd0);
            nvfp4_decode8_h2(w_cur.y, rebias, wd1);
            acc = fmaf(h2_dot16_u4_f32(a0, a1, wd0, wd1), decode_e4m3_raw(s_c & 0xFFu), acc);

            const uint4 b0 = __ldg(in_u4 + q * 4 + 2);
            const uint4 b1 = __ldg(in_u4 + q * 4 + 3);
            nvfp4_decode8_h2(w_cur.z, rebias, wd0);
            nvfp4_decode8_h2(w_cur.w, rebias, wd1);
            acc = fmaf(h2_dot16_u4_f32(b0, b1, wd0, wd1), decode_e4m3_raw(s_c >> 8), acc);
        }
        total = fmaf(acc, outer, total);
    }

    total += __shfl_xor_sync(0xFFFFFFFFu, total, 2, 4);
    total += __shfl_xor_sync(0xFFFFFFFFu, total, 1, 4);
    if (k_lane == 0) { s_exp[slot][r_loc] = total; }
    __syncthreads();

    if (tid < 8) {
        const float sum = ((s_exp[0][tid] + s_exp[1][tid]) + (s_exp[2][tid] + s_exp[3][tid])) +
                          ((s_exp[4][tid] + s_exp[5][tid]) + (s_exp[6][tid] + s_exp[7][tid]));
        if constexpr (FusedAr) {
            s_local_bf16[tid] = __float2bfloat16_rn(sum);
            detail::tp2_packet_ar_sconv_epilogue_w0(
                static_cast<int>(blockIdx.x), s_local_bf16, &s_peer_pack, pkt_local, pkt_peer,
                sconv_w, state_pool, lane_ids, lane_stride, out, residual_add, nullptr, nullptr);
        } else {
            out[blockIdx.x * 8 + tid] = __float2bfloat16_rn(sum);
        }
    }
}

// ============================================================================
// 3. Warp-Aligned Zero-Spill MXFP8 T == 1 Kernels (128 threads/CTA, 0 SMEM reduce!)
// ============================================================================

template <bool PreStaged>
__global__ __launch_bounds__(128, 6) void moe_mxfp8_t1_w13_kernel(
    const void* __restrict__ x_in, const std::uint8_t* __restrict__ w13_codes,
    const std::uint8_t* __restrict__ w13_scales, const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights, int num_slabs, float gate_cap, float up_cap,
    half* __restrict__ inter_out) {
    alignas(16) __shared__ half2 s_x[72][16];

    const int tid = threadIdx.x;
    if constexpr (PreStaged) {
        const auto* xp = static_cast<const uint4*>(x_in);
        auto* sx_flat  = reinterpret_cast<uint4*>(s_x);
        for (int idx = tid; idx < 288; idx += 128) { sx_flat[idx] = __ldg(xp + idx); }
    } else {
        const auto* x = static_cast<const __nv_bfloat16*>(x_in);
        for (int idx = tid; idx < 288; idx += 128) {
            const int g    = idx >> 2; // 0..71
            const int q    = idx & 3;  // 0..3
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + g * 32 + q * 8));
            alignas(16) half2 xh[4];
            bf16x8_to_h2(xv, xh);
            *reinterpret_cast<uint4*>(&s_x[g][q * 4]) = *reinterpret_cast<const uint4*>(xh);
        }
    }
    __syncthreads();

    const int p_loc       = tid >> 3; // 0..15
    const int k_lane      = tid & 7;  // 0..7
    const int inter_local = num_slabs * kInterPerSlab;
    const int j_global    = blockIdx.x * 16 + p_loc;
    const int slot        = blockIdx.y;
    const int slab        = j_global / kInterPerSlab;
    const int j_local     = j_global - slab * kInterPerSlab;
    const int eid         = topk_ids[slot];

    const std::int64_t row_base =
        (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kW13RowsSlab + 2 * j_local;
    const std::uint8_t* gc_ptr = w13_codes + row_base * 2304;
    const std::uint8_t* uc_ptr = gc_ptr + 2304;
    const std::uint8_t* gs_ptr = w13_scales + row_base * 72;
    const std::uint8_t* us_ptr = gs_ptr + 72;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    uint4 gv0        = ld_cs_u4(gc_ptr + k_lane * 32);
    uint4 gv1        = ld_cs_u4(gc_ptr + k_lane * 32 + 16);
    uint4 uv0        = ld_cs_u4(uc_ptr + k_lane * 32);
    uint4 uv1        = ld_cs_u4(uc_ptr + k_lane * 32 + 16);
    std::uint8_t gsb = __ldg(gs_ptr + k_lane);
    std::uint8_t usb = __ldg(us_ptr + k_lane);

#pragma unroll 1
    for (int it = 0; it < 9; ++it) {
        const int g = it * 8 + k_lane;
        uint4 ngv0{}, ngv1{}, nuv0{}, nuv1{};
        std::uint8_t ngsb = 0, nusb = 0;
        if (it < 8) {
            const int gn = g + 8;
            ngv0 = ld_cs_u4(gc_ptr + gn * 32);
            ngv1 = ld_cs_u4(gc_ptr + gn * 32 + 16);
            nuv0 = ld_cs_u4(uc_ptr + gn * 32);
            nuv1 = ld_cs_u4(uc_ptr + gn * 32 + 16);
            ngsb = __ldg(gs_ptr + gn);
            nusb = __ldg(us_ptr + gn);
        }
        const float gs = decode_ue8m0_f32(gsb) * 256.0f;
        const float us = decode_ue8m0_f32(usb) * 256.0f;
        half2 gp0 = __half2half2(__ushort_as_half(0));
        half2 gp1 = __half2half2(__ushort_as_half(0));
        half2 up0 = __half2half2(__ushort_as_half(0));
        half2 up1 = __half2half2(__ushort_as_half(0));

        const std::uint32_t gw[8] = {gv0.x, gv0.y, gv0.z, gv0.w, gv1.x, gv1.y, gv1.z, gv1.w};
        const std::uint32_t uw[8] = {uv0.x, uv0.y, uv0.z, uv0.w, uv1.x, uv1.y, uv1.z, uv1.w};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const half2 x0 = s_x[g][w * 2 + 0];
            const half2 x1 = s_x[g][w * 2 + 1];
            half2 lo, hi;
            fp8_decode4_h2_div256(gw[w], lo, hi);
            gp0 = __hfma2(x0, lo, gp0);
            gp1 = __hfma2(x1, hi, gp1);
            fp8_decode4_h2_div256(uw[w], lo, hi);
            up0 = __hfma2(x0, lo, up0);
            up1 = __hfma2(x1, hi, up1);
        }
        const float2 gf = __half22float2(__hadd2(gp0, gp1));
        const float2 uf = __half22float2(__hadd2(up0, up1));
        acc_g           = fmaf(gf.x + gf.y, gs, acc_g);
        acc_u           = fmaf(uf.x + uf.y, us, acc_u);

        gv0 = ngv0; gv1 = ngv1;
        uv0 = nuv0; uv1 = nuv1;
        gsb = ngsb; usb = nusb;
    }

    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 4, 8);
    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 2, 8);
    acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 1, 8);
    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 4, 8);
    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 2, 8);
    acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 1, 8);

    if (k_lane == 0) {
        const float y = softcapped_swiglu(acc_g, acc_u, gate_cap, up_cap) * topk_weights[slot];
        inter_out[static_cast<std::int64_t>(slot) * inter_local + j_global] = __float2half_rn(y);
    }
}

template <bool FusedAr>
__global__ __launch_bounds__(256, 4) void moe_mxfp8_t1_w2_kernel(
    const half* __restrict__ inter_in, const std::uint8_t* __restrict__ w2_codes,
    const std::uint8_t* __restrict__ w2_scales, const std::int32_t* __restrict__ topk_ids,
    int num_slabs, __nv_bfloat16* __restrict__ out, void* __restrict__ pkt_local,
    void* __restrict__ pkt_peer, const __nv_bfloat16* __restrict__ sconv_w,
    float* __restrict__ state_pool, const std::int32_t* __restrict__ lane_ids,
    std::size_t lane_stride, const __nv_bfloat16* __restrict__ residual_add) {
    __shared__ float s_exp[8][8];
    alignas(16) __shared__ __nv_bfloat16 s_local_bf16[8];
    __shared__ detail::Tp2Bf16x8Pack s_peer_pack;

    const int tid    = threadIdx.x;    // 0..255
    const int slot   = tid >> 5;       // 0..7 (1 warp per expert, ALL 8 experts in parallel!)
    const int r_loc  = (tid >> 2) & 7; // 0..7 (8 rows/CTA -> 288 CTAs)
    const int k_lane = tid & 3;        // 0..3 (4 threads x uint4 = 64B coalesced, 9 exact iters!)
    const int row    = blockIdx.x * 8 + r_loc;

    const int eid         = __ldg(topk_ids + slot);
    const int inter_local = num_slabs * kInterPerSlab;
    float total           = 0.0f;

    for (int slab = 0; slab < num_slabs; ++slab) {
        const uint4* in_u4 = reinterpret_cast<const uint4*>(
            inter_in + static_cast<std::int64_t>(slot) * inter_local + slab * kInterPerSlab);
        const std::int64_t ridx =
            (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kHidden + row;
        const std::uint8_t* ca = w2_codes + ridx * 576;
        const std::uint8_t* sa = w2_scales + ridx * 18;

        uint4 va         = ld_cs_u4(ca + k_lane * 16);
        std::uint8_t sab = __ldg(sa + (k_lane >> 1));

#pragma unroll 1
        for (int it = 0; it < 9; ++it) {
            const int hi = it * 4 + k_lane; // 0..35
            uint4 nva{};
            std::uint8_t nsab = 0;
            if (it < 8) {
                const int hin = hi + 4;
                nva  = ld_cs_u4(ca + hin * 16);
                nsab = __ldg(sa + (hin >> 1));
            }
            const float wa = decode_ue8m0_f32(sab) * 256.0f;
            const uint4 x0 = __ldg(in_u4 + hi * 2 + 0);
            const uint4 x1 = __ldg(in_u4 + hi * 2 + 1);
            half2 d0[4], d1[4];
            fp8_decode4_h2_div256(va.x, d0[0], d0[1]);
            fp8_decode4_h2_div256(va.y, d0[2], d0[3]);
            fp8_decode4_h2_div256(va.z, d1[0], d1[1]);
            fp8_decode4_h2_div256(va.w, d1[2], d1[3]);
            total = fmaf(h2_dot16_u4_f32(x0, x1, d0, d1), wa, total);

            va  = nva;
            sab = nsab;
        }
    }

    total += __shfl_xor_sync(0xFFFFFFFFu, total, 2, 4);
    total += __shfl_xor_sync(0xFFFFFFFFu, total, 1, 4);
    if (k_lane == 0) { s_exp[slot][r_loc] = total; }
    __syncthreads();

    if (tid < 8) {
        const float sum = ((s_exp[0][tid] + s_exp[1][tid]) + (s_exp[2][tid] + s_exp[3][tid])) +
                          ((s_exp[4][tid] + s_exp[5][tid]) + (s_exp[6][tid] + s_exp[7][tid]));
        if constexpr (FusedAr) {
            s_local_bf16[tid] = __float2bfloat16_rn(sum);
            detail::tp2_packet_ar_sconv_epilogue_w0(
                static_cast<int>(blockIdx.x), s_local_bf16, &s_peer_pack, pkt_local, pkt_peer,
                sconv_w, state_pool, lane_ids, lane_stride, out, residual_add, nullptr, nullptr);
        } else {
            out[blockIdx.x * 8 + tid] = __float2bfloat16_rn(sum);
        }
    }
}

// ============================================================================
// 4. Pre-stage x BF16 -> FP16 (staged (j, j+4) for NVFP4 or plain for MXFP8)
// ============================================================================

template <bool StageNvfp4>
__global__ void prestage_x_fp16_kernel(const __nv_bfloat16* __restrict__ x, half* __restrict__ out,
                                       int tokens) {
    const int g = threadIdx.x; // 0..287
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
        x + static_cast<std::int64_t>(t) * kHidden + g * 8));
    alignas(16) half2 h[4];
    if constexpr (StageNvfp4) {
        bf16x8_to_staged_h2(raw, h);
    } else {
        bf16x8_to_h2(raw, h);
    }
    *reinterpret_cast<uint4*>(out + static_cast<std::int64_t>(t) * kHidden + g * 8) =
        *reinterpret_cast<const uint4*>(h);
}

struct MoeXScratch {
    half* data      = nullptr;
    std::size_t cap = 0;
};

half* get_moe_x_scratch(int device, std::size_t elems) {
    static MoeXScratch sc[8];
    auto& s                = sc[device & 7];
    const std::size_t need = std::max<std::size_t>(elems, 256ULL * kHidden);
    if (s.cap < need) {
        if (s.data) { (void)cudaFree(s.data); }
        CUDA_CHECK(cudaMalloc(&s.data, need * sizeof(half)));
        s.cap = need;
    }
    return s.data;
}

struct MoeChunkScratch {
    std::uint32_t* descs     = nullptr;
    std::int32_t* num_chunks = nullptr;
    std::size_t cap          = 0;
};

constexpr int kMoeQpnMinTokens = 33;

inline int moe_chunk_size_for_tokens(int tokens) {
    if (tokens <= 4) { return 0; }
    if (tokens < kMoeQpnMinTokens) { return 4; }
    return 64;
}

inline int moe_max_chunks_for_tokens(int tokens, int chunk_size) {
    if (chunk_size <= 0) { return std::min(kNumExperts, tokens * kTopK); }
    const int pairs     = tokens * kTopK;
    const int per_exp   = (tokens + chunk_size - 1) / chunk_size;
    const int bound_exp = std::min(pairs, kNumExperts * per_exp);
    const int bound_sum = (pairs + (chunk_size - 1) * kNumExperts) / chunk_size;
    return std::min(bound_exp, bound_sum);
}

MoeChunkScratch& get_moe_chunk_scratch(int device, std::size_t min_chunks) {
    static MoeChunkScratch sc[8];
    auto& s                = sc[device & 7];
    const std::size_t need = std::max<std::size_t>(min_chunks, 4096ULL);
    if (s.cap < need) {
        if (s.descs) { (void)cudaFree(s.descs); }
        CUDA_CHECK(cudaMalloc(&s.descs, need * sizeof(std::uint32_t)));
        s.cap = need;
    }
    if (s.num_chunks == nullptr) {
        CUDA_CHECK(cudaMalloc(&s.num_chunks, sizeof(std::int32_t)));
    }
    return s;
}

// ============================================================================
// 5. Warp-Aligned ZERO-SPILL Grouped MoE for T = 2..32 (NVFP4 & MXFP8)
//    - 256t (32 pairs/CTA, 18 CTAs/expert) coalesced SMEM w13 -> 24 warps/SM (2x occupancy!)
//    - Last-CTA Fused Small-T NVFP4 w2 + TP2 AR + SConv (18 row-blocks x n_act, 128t)
//    - Zero-Atomic Fused Small-T MXFP8 w2 + TP2 AR + SConv (288 CTAs x 256t, 4tpr)
// ============================================================================

// Last-CTA Fused Small-T (ActiveT in [2..4], TP2 num_slabs == 1) Coalesced SMEM NVFP4 w2
// + TP2 direct-P2P Packet AllReduce + static SConv (+ residual_add)!
// Keeps 4.6 KB s_in SMEM (unioned with ep, avoids L1/TEX contention with w2_scales -> -13.6 us/call!)
// at 18 x max_active (only 18 Last CTAs spinning on PCIe P2P -> 1 wave at high collision, 0 spills)!
template <int ActiveT, bool IsVerify>
__global__ __launch_bounds__(128, 4) void moe_nvfp4_grouped_w2_tp2_ar_sconv_kernel(
    const half* __restrict__ inter_staged, const std::uint8_t* __restrict__ w2_codes,
    const std::uint8_t* __restrict__ w2_scales, const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom, const std::int32_t* __restrict__ active_experts,
    const std::int32_t* __restrict__ num_active, const std::int32_t* __restrict__ expert_offsets,
    const std::int32_t* __restrict__ sorted_pairs, float* __restrict__ accum_out,
    void* __restrict__ pkt_local, void* __restrict__ pkt_peer,
    const __nv_bfloat16* __restrict__ sconv_w, float* __restrict__ state_pool,
    float* __restrict__ verify_pool, const std::int32_t* __restrict__ lane_ids,
    std::size_t lane_stride, int max_verify_len, __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ residual_add) {
    const int n_act = __ldg(num_active);
    if (static_cast<int>(blockIdx.y) >= n_act) { return; }

    union {
        uint4 s_in[ActiveT][36][2];
        struct {
            alignas(16) __nv_bfloat16 local_bf16[16][ActiveT][8];
            detail::Tp2Bf16x8Pack peer_pack[16][ActiveT];
        } ep;
    } __shared__ smem;
    __shared__ int s_toks[ActiveT];
    __shared__ int s_pairs[ActiveT];
    __shared__ int s_is_last;

    const int eid   = __ldg(active_experts + blockIdx.y);
    const int start = __ldg(expert_offsets + eid);
    const int end   = __ldg(expert_offsets + eid + 1);
    const int tid   = threadIdx.x;                  // 0..127
    const int bx    = static_cast<int>(blockIdx.x); // 0..17

    if (start < end) {
        const int r_loc    = tid >> 1; // 0..63
        const int k_lane   = tid & 1;  // 0..1 (2 threads x uint4 = 32B exact sector!)
        const float outer  = (__ldg(w2_amax + eid) / __ldg(w2_denom)) * 256.0f;
        const half2 rebias = __float2half2_rn(16384.0f);

        const int m_cnt = end - start; // <= ActiveT
        if (tid < m_cnt) {
            const int pair = __ldg(sorted_pairs + start + tid);
            s_pairs[tid]   = pair;
            s_toks[tid]    = pair >> 3;
        }
        __syncthreads();

        const uint4* in_u4 = reinterpret_cast<const uint4*>(inter_staged);
        if (tid < 72) {
            for (int m = 0; m < m_cnt; ++m) {
                reinterpret_cast<uint4*>(smem.s_in[m])[tid] =
                    __ldg(in_u4 + static_cast<std::int64_t>(s_pairs[m]) * 72 + tid);
            }
        }
        __syncthreads();

#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int row           = bx * 128 + ri * 64 + r_loc;
            const std::int64_t ridx = static_cast<std::int64_t>(eid) * kHidden + row;
            const std::uint8_t* cp  = w2_codes + ridx * 288;
            const std::uint8_t* sp  = w2_scales + ridx * 36;

            if (m_cnt == 1) {
                float acc         = 0.0f;
                uint4 w_cur       = ld_cg_u4(cp + k_lane * 16);
                std::uint16_t s_c = __ldg(reinterpret_cast<const std::uint16_t*>(sp + k_lane * 2));
#pragma unroll 1
                for (int it = 0; it < 9; ++it) {
                    const int q = it * 2 + k_lane;
                    uint4 w_nxt{};
                    std::uint16_t s_n = 0;
                    if (it < 8) {
                        w_nxt = ld_cg_u4(cp + (q + 2) * 16);
                        s_n   = __ldg(reinterpret_cast<const std::uint16_t*>(sp + (q + 2) * 2));
                    }
                    half2 d0[4], d1[4];
                    nvfp4_decode8_h2(w_cur.x, rebias, d0);
                    nvfp4_decode8_h2(w_cur.y, rebias, d1);
                    acc = fmaf(h2_dot16_u4_f32(smem.s_in[0][2 * q][0], smem.s_in[0][2 * q][1], d0, d1),
                               decode_e4m3_raw(s_c & 0xFFu), acc);
                    nvfp4_decode8_h2(w_cur.z, rebias, d0);
                    nvfp4_decode8_h2(w_cur.w, rebias, d1);
                    acc = fmaf(h2_dot16_u4_f32(smem.s_in[0][2 * q + 1][0], smem.s_in[0][2 * q + 1][1], d0, d1),
                               decode_e4m3_raw(s_c >> 8), acc);
                    w_cur = w_nxt; s_c = s_n;
                }
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1, 2);
                if (k_lane == 0) {
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[0]) * kHidden + row, acc * outer);
                }
            } else if (m_cnt == 2) {
                float a0 = 0.0f, a1 = 0.0f;
                uint4 w_cur       = ld_cg_u4(cp + k_lane * 16);
                std::uint16_t s_c = __ldg(reinterpret_cast<const std::uint16_t*>(sp + k_lane * 2));
#pragma unroll 1
                for (int it = 0; it < 9; ++it) {
                    const int q = it * 2 + k_lane;
                    uint4 w_nxt{};
                    std::uint16_t s_n = 0;
                    if (it < 8) {
                        w_nxt = ld_cg_u4(cp + (q + 2) * 16);
                        s_n   = __ldg(reinterpret_cast<const std::uint16_t*>(sp + (q + 2) * 2));
                    }
                    const float fs0 = decode_e4m3_raw(s_c & 0xFFu);
                    const float fs1 = decode_e4m3_raw(s_c >> 8);
                    half2 d0[4], d1[4];
                    nvfp4_decode8_h2(w_cur.x, rebias, d0);
                    nvfp4_decode8_h2(w_cur.y, rebias, d1);
                    a0 = fmaf(h2_dot16_u4_f32(smem.s_in[0][2 * q][0], smem.s_in[0][2 * q][1], d0, d1), fs0, a0);
                    a1 = fmaf(h2_dot16_u4_f32(smem.s_in[1][2 * q][0], smem.s_in[1][2 * q][1], d0, d1), fs0, a1);
                    nvfp4_decode8_h2(w_cur.z, rebias, d0);
                    nvfp4_decode8_h2(w_cur.w, rebias, d1);
                    a0 = fmaf(h2_dot16_u4_f32(smem.s_in[0][2 * q + 1][0], smem.s_in[0][2 * q + 1][1], d0, d1), fs1, a0);
                    a1 = fmaf(h2_dot16_u4_f32(smem.s_in[1][2 * q + 1][0], smem.s_in[1][2 * q + 1][1], d0, d1), fs1, a1);
                    w_cur = w_nxt; s_c = s_n;
                }
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1, 2);
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1, 2);
                if (k_lane == 0) {
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[0]) * kHidden + row, a0 * outer);
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[1]) * kHidden + row, a1 * outer);
                }
            } else if constexpr (ActiveT >= 3) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint4 w_cur       = ld_cg_u4(cp + k_lane * 16);
                std::uint16_t s_c = __ldg(reinterpret_cast<const std::uint16_t*>(sp + k_lane * 2));
#pragma unroll 1
                for (int it = 0; it < 9; ++it) {
                    const int q = it * 2 + k_lane;
                    uint4 w_nxt{};
                    std::uint16_t s_n = 0;
                    if (it < 8) {
                        w_nxt = ld_cg_u4(cp + (q + 2) * 16);
                        s_n   = __ldg(reinterpret_cast<const std::uint16_t*>(sp + (q + 2) * 2));
                    }
                    const float fs0 = decode_e4m3_raw(s_c & 0xFFu);
                    const float fs1 = decode_e4m3_raw(s_c >> 8);
                    half2 wd[4];
                    auto dot8_g = [&](std::uint32_t wword, int gidx, int half_u4, float fs) {
                        nvfp4_decode8_h2(wword, rebias, wd);
                        a0 = fmaf(h2_dot8_u4_f32(smem.s_in[0][gidx][half_u4], wd), fs, a0);
                        a1 = fmaf(h2_dot8_u4_f32(smem.s_in[1][gidx][half_u4], wd), fs, a1);
                        a2 = fmaf(h2_dot8_u4_f32(smem.s_in[2][gidx][half_u4], wd), fs, a2);
                        if constexpr (ActiveT >= 4) {
                            if (m_cnt >= 4) {
                                a3 = fmaf(h2_dot8_u4_f32(smem.s_in[3][gidx][half_u4], wd), fs, a3);
                            }
                        }
                    };
                    dot8_g(w_cur.x, 2 * q,     0, fs0);
                    dot8_g(w_cur.y, 2 * q,     1, fs0);
                    dot8_g(w_cur.z, 2 * q + 1, 0, fs1);
                    dot8_g(w_cur.w, 2 * q + 1, 1, fs1);
                    w_cur = w_nxt; s_c = s_n;
                }
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1, 2);
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1, 2);
                a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, 1, 2);
                if constexpr (ActiveT >= 4) { a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, 1, 2); }
                if (k_lane == 0) {
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[0]) * kHidden + row, a0 * outer);
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[1]) * kHidden + row, a1 * outer);
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[2]) * kHidden + row, a2 * outer);
                    if constexpr (ActiveT >= 4) {
                        if (m_cnt >= 4) {
                            red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[3]) * kHidden + row, a3 * outer);
                        }
                    }
                }
            }
        }
    }

    // Volta-safe Last-CTA barrier (ZERO CCTL.IVALL): all warps flush atomicAdd before arrival!
    __threadfence();
    __syncthreads();
    auto* row_done = reinterpret_cast<std::int32_t*>(
        static_cast<std::uint8_t*>(pkt_local) + detail::kTp2FusedPktBytes +
        detail::kTp2FusedPacks * sizeof(unsigned));
    if (tid == 0) {
        s_is_last = (atomicAdd(row_done + bx, 1) == n_act - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) { return; }
    if (tid == 0) { row_done[bx] = 0; }

    // All 128 threads = 16 packs in parallel (4 packs/warp, 8 threads/pack)!
    const int p     = tid >> 3; // 0..15
    const int lane8 = tid & 7;  // 0..7
    const int c     = bx * 128 + tid;
#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        const float val = ld_cg_f32(accum_out + static_cast<std::int64_t>(ti) * kHidden + c);
        smem.ep.local_bf16[p][ti][lane8] = __float2bfloat16_rn(val);
    }
    detail::tp2_packet_ar_sconv_epilogue_small_t_group<ActiveT, IsVerify>(
        bx * 16 + p, lane8, smem.ep.local_bf16[p], smem.ep.peer_pack[p], pkt_local, pkt_peer,
        sconv_w, state_pool, verify_pool, lane_ids, lane_stride, max_verify_len, out, residual_add);
}

// Zero-Atomic Fused Small-T (ActiveT in [2..4], TP2 num_slabs == 1) MXFP8 w2
// + TP2 direct-P2P Packet AllReduce + static SConv (+ residual_add)!
template <int ActiveT, bool IsVerify>
__global__ __launch_bounds__(256, 4) void moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel(
    const uint4* __restrict__ inter_u4, const std::uint8_t* __restrict__ w2_codes,
    const std::uint8_t* __restrict__ w2_scales, const std::int32_t* __restrict__ active_experts,
    const std::int32_t* __restrict__ num_active, const std::int32_t* __restrict__ expert_offsets,
    const std::int32_t* __restrict__ sorted_pairs, void* __restrict__ pkt_local,
    void* __restrict__ pkt_peer, const __nv_bfloat16* __restrict__ sconv_w,
    float* __restrict__ state_pool, float* __restrict__ verify_pool,
    const std::int32_t* __restrict__ lane_ids, std::size_t lane_stride, int max_verify_len,
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ residual_add) {
    __shared__ float s_exp[8][ActiveT][8];
    alignas(16) __shared__ __nv_bfloat16 s_local_bf16[ActiveT][8];
    __shared__ detail::Tp2Bf16x8Pack s_peer_pack[ActiveT];

    const int tid    = threadIdx.x;    // 0..255
    const int warp   = tid >> 5;       // 0..7
    const int r_loc  = (tid >> 2) & 7; // 0..7
    const int k_lane = tid & 3;        // 0..3
    const int row    = static_cast<int>(blockIdx.x) * 8 + r_loc;
    const int n_act  = __ldg(num_active);

    float tok_acc0 = 0.0f;
    float tok_acc1 = 0.0f;
    float tok_acc2 = 0.0f;
    float tok_acc3 = 0.0f;

    auto add_tok = [&](int tk, float val) {
        if (tk == 0) {
            tok_acc0 += val;
        } else if constexpr (ActiveT >= 2) {
            if (tk == 1) { tok_acc1 += val; }
            else if constexpr (ActiveT >= 3) {
                if (tk == 2) { tok_acc2 += val; }
                else if constexpr (ActiveT >= 4) {
                    if (tk == 3) { tok_acc3 += val; }
                }
            }
        }
    };

    for (int ae = warp; ae < n_act; ae += 8) {
        const int eid   = __ldg(active_experts + ae);
        const int start = __ldg(expert_offsets + eid);
        const int end   = __ldg(expert_offsets + eid + 1);
        const int m_cnt = end - start;
        if (m_cnt <= 0) { continue; }

        const std::int64_t ridx = static_cast<std::int64_t>(eid) * kHidden + row;
        const std::uint8_t* ca  = w2_codes + ridx * 576;
        const std::uint8_t* sa  = w2_scales + ridx * 18;

        uint4 va         = ld_cs_u4(ca + k_lane * 16);
        std::uint8_t sab = __ldg(sa + (k_lane >> 1));

        if (m_cnt == 1) {
            const int p0   = __ldg(sorted_pairs + start);
            const int off0 = p0 * 72;
            float acc      = 0.0f;
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int hi = it * 4 + k_lane;
                uint4 nva{};
                std::uint8_t nsab = 0;
                if (it < 8) {
                    const int hin = hi + 4;
                    nva  = ld_cs_u4(ca + hin * 16);
                    nsab = __ldg(sa + (hin >> 1));
                }
                const float wa = decode_ue8m0_f32(sab) * 256.0f;
                const uint4 x0 = __ldg(inter_u4 + off0 + hi * 2 + 0);
                const uint4 x1 = __ldg(inter_u4 + off0 + hi * 2 + 1);
                half2 d0[4], d1[4];
                fp8_decode4_h2_div256(va.x, d0[0], d0[1]);
                fp8_decode4_h2_div256(va.y, d0[2], d0[3]);
                fp8_decode4_h2_div256(va.z, d1[0], d1[1]);
                fp8_decode4_h2_div256(va.w, d1[2], d1[3]);
                acc = fmaf(h2_dot16_u4_f32(x0, x1, d0, d1), wa, acc);
                va  = nva; sab = nsab;
            }
            add_tok(p0 >> 3, acc);
        } else if (m_cnt == 2) {
            const int p0   = __ldg(sorted_pairs + start + 0);
            const int p1   = __ldg(sorted_pairs + start + 1);
            const int off0 = p0 * 72;
            const int off1 = p1 * 72;
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int hi = it * 4 + k_lane;
                uint4 nva{};
                std::uint8_t nsab = 0;
                if (it < 8) {
                    const int hin = hi + 4;
                    nva  = ld_cs_u4(ca + hin * 16);
                    nsab = __ldg(sa + (hin >> 1));
                }
                const float wa = decode_ue8m0_f32(sab) * 256.0f;
                half2 d0[4], d1[4];
                fp8_decode4_h2_div256(va.x, d0[0], d0[1]);
                fp8_decode4_h2_div256(va.y, d0[2], d0[3]);
                fp8_decode4_h2_div256(va.z, d1[0], d1[1]);
                fp8_decode4_h2_div256(va.w, d1[2], d1[3]);
                a0 = fmaf(h2_dot16_u4_f32(__ldg(inter_u4 + off0 + hi * 2 + 0),
                                          __ldg(inter_u4 + off0 + hi * 2 + 1), d0, d1), wa, a0);
                a1 = fmaf(h2_dot16_u4_f32(__ldg(inter_u4 + off1 + hi * 2 + 0),
                                          __ldg(inter_u4 + off1 + hi * 2 + 1), d0, d1), wa, a1);
                va = nva; sab = nsab;
            }
            add_tok(p0 >> 3, a0);
            add_tok(p1 >> 3, a1);
        } else {
            const int p0   = __ldg(sorted_pairs + start + 0);
            const int p1   = __ldg(sorted_pairs + start + 1);
            const int p2   = __ldg(sorted_pairs + start + 2);
            const int p3   = (m_cnt >= 4) ? __ldg(sorted_pairs + start + 3) : p2;
            const int off0 = p0 * 72;
            const int off1 = p1 * 72;
            const int off2 = p2 * 72;
            const int off3 = p3 * 72;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int hi = it * 4 + k_lane;
                uint4 nva{};
                std::uint8_t nsab = 0;
                if (it < 8) {
                    const int hin = hi + 4;
                    nva  = ld_cs_u4(ca + hin * 16);
                    nsab = __ldg(sa + (hin >> 1));
                }
                const float wa = decode_ue8m0_f32(sab) * 256.0f;
                half2 d0[4], d1[4];
                fp8_decode4_h2_div256(va.x, d0[0], d0[1]);
                fp8_decode4_h2_div256(va.y, d0[2], d0[3]);
                fp8_decode4_h2_div256(va.z, d1[0], d1[1]);
                fp8_decode4_h2_div256(va.w, d1[2], d1[3]);
                a0 = fmaf(h2_dot16_u4_f32(__ldg(inter_u4 + off0 + hi * 2 + 0),
                                          __ldg(inter_u4 + off0 + hi * 2 + 1), d0, d1), wa, a0);
                a1 = fmaf(h2_dot16_u4_f32(__ldg(inter_u4 + off1 + hi * 2 + 0),
                                          __ldg(inter_u4 + off1 + hi * 2 + 1), d0, d1), wa, a1);
                a2 = fmaf(h2_dot16_u4_f32(__ldg(inter_u4 + off2 + hi * 2 + 0),
                                          __ldg(inter_u4 + off2 + hi * 2 + 1), d0, d1), wa, a2);
                if (m_cnt >= 4) {
                    a3 = fmaf(h2_dot16_u4_f32(__ldg(inter_u4 + off3 + hi * 2 + 0),
                                              __ldg(inter_u4 + off3 + hi * 2 + 1), d0, d1), wa, a3);
                }
                va = nva; sab = nsab;
            }
            add_tok(p0 >> 3, a0);
            add_tok(p1 >> 3, a1);
            add_tok(p2 >> 3, a2);
            if (m_cnt >= 4) { add_tok(p3 >> 3, a3); }
        }
    }

    auto red4 = [](float v) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1, 4);
        return v;
    };
    tok_acc0 = red4(tok_acc0);
    if (k_lane == 0) { s_exp[warp][0][r_loc] = tok_acc0; }
    if constexpr (ActiveT >= 2) {
        tok_acc1 = red4(tok_acc1);
        if (k_lane == 0) { s_exp[warp][1][r_loc] = tok_acc1; }
    }
    if constexpr (ActiveT >= 3) {
        tok_acc2 = red4(tok_acc2);
        if (k_lane == 0) { s_exp[warp][2][r_loc] = tok_acc2; }
    }
    if constexpr (ActiveT >= 4) {
        tok_acc3 = red4(tok_acc3);
        if (k_lane == 0) { s_exp[warp][3][r_loc] = tok_acc3; }
    }
    __syncthreads();

    if (tid < 32) {
        if (tid < ActiveT * 8) {
            const int ti = tid >> 3;
            const int r  = tid & 7;
            const float sum =
                ((s_exp[0][ti][r] + s_exp[1][ti][r]) + (s_exp[2][ti][r] + s_exp[3][ti][r])) +
                ((s_exp[4][ti][r] + s_exp[5][ti][r]) + (s_exp[6][ti][r] + s_exp[7][ti][r]));
            s_local_bf16[ti][r] = __float2bfloat16_rn(sum);
        }
        __syncwarp(0xFFFFFFFFu);
        if (tid < 8) {
            detail::tp2_packet_ar_sconv_epilogue_small_t_w0<ActiveT, IsVerify>(
                static_cast<int>(blockIdx.x), s_local_bf16, s_peer_pack, pkt_local, pkt_peer,
                sconv_w, state_pool, verify_pool, lane_ids, lane_stride, max_verify_len, out,
                residual_add, nullptr, nullptr);
        }
    }
}

// 1-Chunk Full-SMEM + SkipSmemM1 + Full 2-Deep (gw_n + uw_n) Coalesced NVFP4 w13 (T in [2..32]):
// - m_cnt == 1: ZERO SMEM staging, ZERO barriers, reads x_staged directly via __ldg!
// - m_cnt >= 2: 1-Chunk full s_x[MaxM][144][2] (50% carveout = 64 KB SMEM/64 KB L1 -> 0 chunk barriers,
//   continuous 9-iter 2-deep weight prefetch, 0 spills!). Strictly dominates Batch 8A on all m_cnt!
template <int MaxM, bool UseChunks>
__global__ __launch_bounds__(128, MaxM == 4 ? 3 : 4) void moe_nvfp4_grouped_w13_coalesced_kernel(
    const half* __restrict__ x_staged, const std::uint8_t* __restrict__ w13_codes,
    const std::uint8_t* __restrict__ w13_scales, const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom, const std::int32_t* __restrict__ active_experts,
    const std::int32_t* __restrict__ num_active, const std::int32_t* __restrict__ expert_offsets,
    const std::uint32_t* __restrict__ chunk_descs, const std::int32_t* __restrict__ num_chunks,
    const std::int32_t* __restrict__ sorted_pairs, const float* __restrict__ topk_weights,
    int num_slabs, float gate_cap, float up_cap, half* __restrict__ inter_out) {
    int eid = 0, start = 0, end = 0;
    if constexpr (UseChunks) {
        if (static_cast<int>(blockIdx.y) >= __ldg(num_chunks)) { return; }
        const std::uint32_t desc = __ldg(chunk_descs + blockIdx.y);
        eid                      = static_cast<int>(desc & 0x7Fu);
        const int len            = static_cast<int>((desc >> 7) & 0x3Fu) + 1;
        start                    = static_cast<int>(desc >> 13);
        end                      = start + len;
    } else {
        if (static_cast<int>(blockIdx.y) >= __ldg(num_active)) { return; }
        eid   = __ldg(active_experts + blockIdx.y);
        start = __ldg(expert_offsets + eid);
        end   = __ldg(expert_offsets + eid + 1);
        if (start >= end) { return; }
    }

    __shared__ uint4 s_x[MaxM][144][2];
    __shared__ int s_toks[MaxM];
    __shared__ int s_pairs[MaxM];
    __shared__ float s_w[MaxM];

    const int tid         = threadIdx.x; // 0..127
    const int p_loc       = tid >> 3;    // 0..15 (4 pairs/warp, 4 warps/CTA)
    const int k_lane      = tid & 7;     // 0..7  (128B exact cache line!)
    const int inter_local = num_slabs * kInterPerSlab;
    const int j_global    = static_cast<int>(blockIdx.x) * 16 + p_loc;
    const int slab        = (num_slabs == 1) ? 0 : (j_global / kInterPerSlab);
    const int j_local     = (num_slabs == 1) ? j_global : (j_global - slab * kInterPerSlab);
    const int blk8        = j_local & ~7;
    const int p8          = j_local & 7;
    const int dst_j       = slab * kInterPerSlab + blk8 + ((p8 & 3) * 2 + (p8 >> 2));

    const std::int64_t row_base =
        (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kW13RowsSlab + 2 * j_local;
    const std::uint8_t* gc_ptr = w13_codes + row_base * 1152;
    const std::uint8_t* uc_ptr = gc_ptr + 1152;
    const std::uint8_t* gs_ptr = w13_scales + row_base * 144;
    const std::uint8_t* us_ptr = gs_ptr + 144;
    const uint4* x_u4          = reinterpret_cast<const uint4*>(x_staged);

    const half2 rebias = __float2half2_rn(16384.0f);
    const float outer  = (__ldg(w13_amax + eid) / __ldg(w13_denom)) * 256.0f;

    auto finish_pair = [&](int pair, float tw, float ag, float au) {
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 4, 8);
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 2, 8);
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 1, 8);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 4, 8);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 2, 8);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 1, 8);
        if (k_lane == 0) {
            const float y = softcapped_swiglu(ag * outer, au * outer, gate_cap, up_cap) * tw;
            inter_out[static_cast<std::int64_t>(pair) * inter_local + dst_j] = __float2half_rn(y);
        }
    };

    for (int m_base = start; m_base < end; m_base += MaxM) {
        const int m_cnt = min(MaxM, end - m_base);
        if (m_cnt == 1) {
            const int pair   = __ldg(sorted_pairs + m_base);
            const uint4* xp  = x_u4 + static_cast<std::int64_t>(pair >> 3) * 288;
            uint4 gw         = ld_cg_u4(gc_ptr + k_lane * 16);
            uint4 uw         = ld_cg_u4(uc_ptr + k_lane * 16);
            std::uint16_t gs = __ldg(reinterpret_cast<const std::uint16_t*>(gs_ptr + k_lane * 2));
            std::uint16_t us = __ldg(reinterpret_cast<const std::uint16_t*>(us_ptr + k_lane * 2));
            float ag = 0.0f, au = 0.0f;
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int q  = it * 8 + k_lane;
                const int g0 = q * 2;
                uint4 gw_n{}, uw_n{};
                std::uint16_t gs_n = 0, us_n = 0;
                if (it < 8) {
                    gw_n = ld_cg_u4(gc_ptr + (q + 8) * 16);
                    uw_n = ld_cg_u4(uc_ptr + (q + 8) * 16);
                    gs_n = __ldg(reinterpret_cast<const std::uint16_t*>(gs_ptr + (q + 8) * 2));
                    us_n = __ldg(reinterpret_cast<const std::uint16_t*>(us_ptr + (q + 8) * 2));
                }

                half2 d0[4], d1[4];
                const uint4 a0 = __ldg(xp + g0 * 2 + 0);
                const uint4 a1 = __ldg(xp + g0 * 2 + 1);
                nvfp4_decode8_h2(gw.x, rebias, d0);
                nvfp4_decode8_h2(gw.y, rebias, d1);
                ag = fmaf(h2_dot16_u4_f32(a0, a1, d0, d1), decode_e4m3_raw(gs & 0xFFu), ag);
                nvfp4_decode8_h2(uw.x, rebias, d0);
                nvfp4_decode8_h2(uw.y, rebias, d1);
                au = fmaf(h2_dot16_u4_f32(a0, a1, d0, d1), decode_e4m3_raw(us & 0xFFu), au);

                const uint4 b0 = __ldg(xp + (g0 + 1) * 2 + 0);
                const uint4 b1 = __ldg(xp + (g0 + 1) * 2 + 1);
                nvfp4_decode8_h2(gw.z, rebias, d0);
                nvfp4_decode8_h2(gw.w, rebias, d1);
                ag = fmaf(h2_dot16_u4_f32(b0, b1, d0, d1), decode_e4m3_raw(gs >> 8), ag);
                nvfp4_decode8_h2(uw.z, rebias, d0);
                nvfp4_decode8_h2(uw.w, rebias, d1);
                au = fmaf(h2_dot16_u4_f32(b0, b1, d0, d1), decode_e4m3_raw(us >> 8), au);

                gw = gw_n; uw = uw_n; gs = gs_n; us = us_n;
            }
            finish_pair(pair, __ldg(topk_weights + pair), ag, au);
            continue;
        }

        if (tid < m_cnt) {
            const int pair = __ldg(sorted_pairs + m_base + tid);
            s_pairs[tid]   = pair;
            s_toks[tid]    = pair >> 3;
            s_w[tid]       = __ldg(topk_weights + pair);
        }
        __syncthreads();

        for (int m = 0; m < m_cnt; ++m) {
            const uint4* xp = x_u4 + static_cast<std::int64_t>(s_toks[m]) * 288;
            uint4* sx       = &s_x[m][0][0];
            sx[tid]         = __ldg(xp + tid);
            sx[tid + 128]   = __ldg(xp + tid + 128);
            if (tid < 32) { sx[tid + 256] = __ldg(xp + tid + 256); }
        }
        uint4 gw         = ld_cg_u4(gc_ptr + k_lane * 16);
        uint4 uw         = ld_cg_u4(uc_ptr + k_lane * 16);
        std::uint16_t gs = __ldg(reinterpret_cast<const std::uint16_t*>(gs_ptr + k_lane * 2));
        std::uint16_t us = __ldg(reinterpret_cast<const std::uint16_t*>(us_ptr + k_lane * 2));
        __syncthreads();

        if (m_cnt == 2) {
            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int q  = it * 8 + k_lane;
                const int g0 = q * 2;
                uint4 gw_n{}, uw_n{};
                std::uint16_t gs_n = 0, us_n = 0;
                if (it < 8) {
                    gw_n = ld_cg_u4(gc_ptr + (q + 8) * 16);
                    uw_n = ld_cg_u4(uc_ptr + (q + 8) * 16);
                    gs_n = __ldg(reinterpret_cast<const std::uint16_t*>(gs_ptr + (q + 8) * 2));
                    us_n = __ldg(reinterpret_cast<const std::uint16_t*>(us_ptr + (q + 8) * 2));
                }
                half2 d0[4], d1[4];
                auto dot2 = [&](std::uint32_t wlo, std::uint32_t whi, int grp, float sc,
                                float& acc0, float& acc1) {
                    nvfp4_decode8_h2(wlo, rebias, d0);
                    nvfp4_decode8_h2(whi, rebias, d1);
                    acc0 = fmaf(h2_dot16_u4_f32(s_x[0][grp][0], s_x[0][grp][1], d0, d1), sc, acc0);
                    acc1 = fmaf(h2_dot16_u4_f32(s_x[1][grp][0], s_x[1][grp][1], d0, d1), sc, acc1);
                };
                dot2(gw.x, gw.y, g0,     decode_e4m3_raw(gs & 0xFFu), ag0, ag1);
                dot2(uw.x, uw.y, g0,     decode_e4m3_raw(us & 0xFFu), au0, au1);
                dot2(gw.z, gw.w, g0 + 1, decode_e4m3_raw(gs >> 8),    ag0, ag1);
                dot2(uw.z, uw.w, g0 + 1, decode_e4m3_raw(us >> 8),    au0, au1);

                gw = gw_n; uw = uw_n; gs = gs_n; us = us_n;
            }
            finish_pair(s_pairs[0], s_w[0], ag0, au0);
            finish_pair(s_pairs[1], s_w[1], ag1, au1);
        } else if constexpr (MaxM >= 3) {
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int q  = it * 8 + k_lane;
                const int g0 = q * 2;
                uint4 gw_n{}, uw_n{};
                std::uint16_t gs_n = 0, us_n = 0;
                if (it < 8) {
                    gw_n = ld_cg_u4(gc_ptr + (q + 8) * 16);
                    uw_n = ld_cg_u4(uc_ptr + (q + 8) * 16);
                    gs_n = __ldg(reinterpret_cast<const std::uint16_t*>(gs_ptr + (q + 8) * 2));
                    us_n = __ldg(reinterpret_cast<const std::uint16_t*>(us_ptr + (q + 8) * 2));
                }
                half2 wd[4];
                auto dot4_8 = [&](std::uint32_t wword, int grp, int half_u4, float sc,
                                  float& acc0, float& acc1, float& acc2, float& acc3) {
                    nvfp4_decode8_h2(wword, rebias, wd);
                    acc0 = fmaf(h2_dot8_u4_f32(s_x[0][grp][half_u4], wd), sc, acc0);
                    acc1 = fmaf(h2_dot8_u4_f32(s_x[1][grp][half_u4], wd), sc, acc1);
                    acc2 = fmaf(h2_dot8_u4_f32(s_x[2][grp][half_u4], wd), sc, acc2);
                    if constexpr (MaxM >= 4) {
                        if (m_cnt == 4) {
                            acc3 = fmaf(h2_dot8_u4_f32(s_x[3][grp][half_u4], wd), sc, acc3);
                        }
                    }
                };
                const float gsc0 = decode_e4m3_raw(gs & 0xFFu);
                const float gsc1 = decode_e4m3_raw(gs >> 8);
                const float usc0 = decode_e4m3_raw(us & 0xFFu);
                const float usc1 = decode_e4m3_raw(us >> 8);
                dot4_8(gw.x, g0,     0, gsc0, ag0, ag1, ag2, ag3);
                dot4_8(gw.y, g0,     1, gsc0, ag0, ag1, ag2, ag3);
                dot4_8(uw.x, g0,     0, usc0, au0, au1, au2, au3);
                dot4_8(uw.y, g0,     1, usc0, au0, au1, au2, au3);
                dot4_8(gw.z, g0 + 1, 0, gsc1, ag0, ag1, ag2, ag3);
                dot4_8(gw.w, g0 + 1, 1, gsc1, ag0, ag1, ag2, ag3);
                dot4_8(uw.z, g0 + 1, 0, usc1, au0, au1, au2, au3);
                dot4_8(uw.w, g0 + 1, 1, usc1, au0, au1, au2, au3);

                gw = gw_n; uw = uw_n; gs = gs_n; us = us_n;
            }
            finish_pair(s_pairs[0], s_w[0], ag0, au0);
            finish_pair(s_pairs[1], s_w[1], ag1, au1);
            finish_pair(s_pairs[2], s_w[2], ag2, au2);
            if constexpr (MaxM >= 4) {
                if (m_cnt == 4) { finish_pair(s_pairs[3], s_w[3], ag3, au3); }
            }
        }
        if (m_base + MaxM < end) { __syncthreads(); }
    }
}

// 128 rows/CTA (RowIters=2 x 64 rows -> 18 CTAs/expert, 2x less SMEM loading + specialized mc=1/2/3..4 -> 505+ GB/s!)
template <bool UseChunks>
__global__ __launch_bounds__(128, 8) void moe_nvfp4_grouped_w2_coalesced_kernel(
    const half* __restrict__ inter_staged, const std::uint8_t* __restrict__ w2_codes,
    const std::uint8_t* __restrict__ w2_scales, const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom, const std::int32_t* __restrict__ active_experts,
    const std::int32_t* __restrict__ num_active, const std::int32_t* __restrict__ expert_offsets,
    const std::uint32_t* __restrict__ chunk_descs, const std::int32_t* __restrict__ num_chunks,
    const std::int32_t* __restrict__ sorted_pairs, int num_slabs, float* __restrict__ accum_out) {
    int eid = 0, start = 0, end = 0;
    if constexpr (UseChunks) {
        if (static_cast<int>(blockIdx.y) >= __ldg(num_chunks)) { return; }
        const std::uint32_t desc = __ldg(chunk_descs + blockIdx.y);
        eid                      = static_cast<int>(desc & 0x7Fu);
        const int len            = static_cast<int>((desc >> 7) & 0x3Fu) + 1;
        start                    = static_cast<int>(desc >> 13);
        end                      = start + len;
    } else {
        if (static_cast<int>(blockIdx.y) >= __ldg(num_active)) { return; }
        eid   = __ldg(active_experts + blockIdx.y);
        start = __ldg(expert_offsets + eid);
        end   = __ldg(expert_offsets + eid + 1);
        if (start >= end) { return; }
    }

    __shared__ uint4 s_in[4][36][2];
    __shared__ int s_toks[4];
    __shared__ int s_pairs[4];

    const int tid           = threadIdx.x; // 0..127
    const int r_loc         = tid >> 1;    // 0..63
    const int k_lane        = tid & 1;     // 0..1  (2 threads x uint4 = 32B exact sector!)
    const int blocks_per_sl = kHidden / 128; // 18
    const int slab          = static_cast<int>(blockIdx.x) / blocks_per_sl;
    const int bx            = static_cast<int>(blockIdx.x) - slab * blocks_per_sl;
    const int inter_local   = num_slabs * kInterPerSlab;

    const float outer  = (__ldg(w2_amax + eid) / __ldg(w2_denom)) * 256.0f;
    const half2 rebias = __float2half2_rn(16384.0f);

    for (int m_base = start; m_base < end; m_base += 4) {
        const int m_cnt = min(4, end - m_base);
        if (tid < m_cnt) {
            const int pair = sorted_pairs[m_base + tid];
            s_pairs[tid]   = pair;
            s_toks[tid]    = pair / kTopK;
        }
        __syncthreads();

        for (int idx = tid; idx < m_cnt * 36; idx += 128) {
            const int m     = idx / 36;
            const int g     = idx - m * 36;
            const half* src = inter_staged + static_cast<std::int64_t>(s_pairs[m]) * inter_local +
                              slab * kInterPerSlab + g * 16;
            s_in[m][g][0]   = __ldg(reinterpret_cast<const uint4*>(src));
            s_in[m][g][1]   = __ldg(reinterpret_cast<const uint4*>(src + 8));
        }
        __syncthreads();

#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int row           = bx * 128 + ri * 64 + r_loc;
            const std::int64_t ridx = (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kHidden + row;
            const std::uint8_t* cp  = w2_codes + ridx * 288;
            const std::uint8_t* sp  = w2_scales + ridx * 36;

            if (m_cnt == 1) {
                float acc         = 0.0f;
                uint4 w_cur       = ld_cg_u4(cp + k_lane * 16);
                std::uint16_t s_c = __ldg(reinterpret_cast<const std::uint16_t*>(sp + k_lane * 2));
#pragma unroll 1
                for (int it = 0; it < 9; ++it) {
                    const int q = it * 2 + k_lane;
                    uint4 w_nxt{};
                    std::uint16_t s_n = 0;
                    if (it < 8) {
                        w_nxt = ld_cg_u4(cp + (q + 2) * 16);
                        s_n   = __ldg(reinterpret_cast<const std::uint16_t*>(sp + (q + 2) * 2));
                    }
                    half2 d0[4], d1[4];
                    nvfp4_decode8_h2(w_cur.x, rebias, d0);
                    nvfp4_decode8_h2(w_cur.y, rebias, d1);
                    acc = fmaf(h2_dot16_u4_f32(s_in[0][2 * q][0], s_in[0][2 * q][1], d0, d1),
                               decode_e4m3_raw(s_c & 0xFFu), acc);

                    nvfp4_decode8_h2(w_cur.z, rebias, d0);
                    nvfp4_decode8_h2(w_cur.w, rebias, d1);
                    acc = fmaf(h2_dot16_u4_f32(s_in[0][2 * q + 1][0], s_in[0][2 * q + 1][1], d0, d1),
                               decode_e4m3_raw(s_c >> 8), acc);

                    w_cur = w_nxt;
                    s_c   = s_n;
                }
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1, 2);
                if (k_lane == 0) {
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[0]) * kHidden + row,
                                acc * outer);
                }
            } else if (m_cnt == 2) {
                float a0 = 0.0f, a1 = 0.0f;
                uint4 w_cur       = ld_cs_u4(cp + k_lane * 16);
                std::uint16_t s_c = __ldg(reinterpret_cast<const std::uint16_t*>(sp + k_lane * 2));
#pragma unroll 1
                for (int it = 0; it < 9; ++it) {
                    const int q = it * 2 + k_lane;
                    uint4 w_nxt{};
                    std::uint16_t s_n = 0;
                    if (it < 8) {
                        w_nxt = ld_cs_u4(cp + (q + 2) * 16);
                        s_n   = __ldg(reinterpret_cast<const std::uint16_t*>(sp + (q + 2) * 2));
                    }
                    const float fs0 = decode_e4m3_raw(s_c & 0xFFu);
                    const float fs1 = decode_e4m3_raw(s_c >> 8);
                    half2 d0[4], d1[4];
                    nvfp4_decode8_h2(w_cur.x, rebias, d0);
                    nvfp4_decode8_h2(w_cur.y, rebias, d1);
                    a0 = fmaf(h2_dot16_u4_f32(s_in[0][2 * q][0], s_in[0][2 * q][1], d0, d1), fs0, a0);
                    a1 = fmaf(h2_dot16_u4_f32(s_in[1][2 * q][0], s_in[1][2 * q][1], d0, d1), fs0, a1);

                    nvfp4_decode8_h2(w_cur.z, rebias, d0);
                    nvfp4_decode8_h2(w_cur.w, rebias, d1);
                    a0 = fmaf(h2_dot16_u4_f32(s_in[0][2 * q + 1][0], s_in[0][2 * q + 1][1], d0, d1), fs1, a0);
                    a1 = fmaf(h2_dot16_u4_f32(s_in[1][2 * q + 1][0], s_in[1][2 * q + 1][1], d0, d1), fs1, a1);

                    w_cur = w_nxt;
                    s_c   = s_n;
                }
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1, 2);
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1, 2);
                if (k_lane == 0) {
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[0]) * kHidden + row, a0 * outer);
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[1]) * kHidden + row, a1 * outer);
                }
            } else {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint4 w_cur       = ld_cs_u4(cp + k_lane * 16);
                std::uint16_t s_c = __ldg(reinterpret_cast<const std::uint16_t*>(sp + k_lane * 2));
#pragma unroll 1
                for (int it = 0; it < 9; ++it) {
                    const int q = it * 2 + k_lane;
                    uint4 w_nxt{};
                    std::uint16_t s_n = 0;
                    if (it < 8) {
                        w_nxt = ld_cs_u4(cp + (q + 2) * 16);
                        s_n   = __ldg(reinterpret_cast<const std::uint16_t*>(sp + (q + 2) * 2));
                    }
                    const float fs0 = decode_e4m3_raw(s_c & 0xFFu);
                    const float fs1 = decode_e4m3_raw(s_c >> 8);
                    half2 d0[4], d1[4];
                    nvfp4_decode8_h2(w_cur.x, rebias, d0);
                    nvfp4_decode8_h2(w_cur.y, rebias, d1);
                    a0 = fmaf(h2_dot16_u4_f32(s_in[0][2 * q][0], s_in[0][2 * q][1], d0, d1), fs0, a0);
                    a1 = fmaf(h2_dot16_u4_f32(s_in[1][2 * q][0], s_in[1][2 * q][1], d0, d1), fs0, a1);
                    a2 = fmaf(h2_dot16_u4_f32(s_in[2][2 * q][0], s_in[2][2 * q][1], d0, d1), fs0, a2);
                    if (m_cnt == 4) {
                        a3 = fmaf(h2_dot16_u4_f32(s_in[3][2 * q][0], s_in[3][2 * q][1], d0, d1), fs0, a3);
                    }
                    nvfp4_decode8_h2(w_cur.z, rebias, d0);
                    nvfp4_decode8_h2(w_cur.w, rebias, d1);
                    a0 = fmaf(h2_dot16_u4_f32(s_in[0][2 * q + 1][0], s_in[0][2 * q + 1][1], d0, d1), fs1, a0);
                    a1 = fmaf(h2_dot16_u4_f32(s_in[1][2 * q + 1][0], s_in[1][2 * q + 1][1], d0, d1), fs1, a1);
                    a2 = fmaf(h2_dot16_u4_f32(s_in[2][2 * q + 1][0], s_in[2][2 * q + 1][1], d0, d1), fs1, a2);
                    if (m_cnt == 4) {
                        a3 = fmaf(h2_dot16_u4_f32(s_in[3][2 * q + 1][0], s_in[3][2 * q + 1][1], d0, d1), fs1, a3);
                    }
                    w_cur = w_nxt;
                    s_c   = s_n;
                }
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1, 2);
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1, 2);
                a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, 1, 2);
                a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, 1, 2);
                if (k_lane == 0) {
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[0]) * kHidden + row, a0 * outer);
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[1]) * kHidden + row, a1 * outer);
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[2]) * kHidden + row, a2 * outer);
                    if (m_cnt == 4) {
                        red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[3]) * kHidden + row, a3 * outer);
                    }
                }
            }
        }
        if (m_base + 4 < end) { __syncthreads(); }
    }
}

// 1-Chunk Full-SMEM + SkipSmemM1 + Full 2-Deep (gv + uv) Coalesced MXFP8 w13 (T in [2..32]):
// - m_cnt == 1: ZERO SMEM staging, ZERO barriers, reads x_fp16 directly via __ldg!
// - m_cnt >= 2: 1-Chunk full s_x[MaxM][72][4] (50% carveout = 64 KB SMEM/64 KB L1 -> 0 chunk barriers)!
template <int MaxM, bool UseChunks>
__global__ __launch_bounds__(128, MaxM == 4 ? 3 : 4) void moe_mxfp8_grouped_w13_coalesced_kernel(
    const half* __restrict__ x_fp16, const std::uint8_t* __restrict__ w13_codes,
    const std::uint8_t* __restrict__ w13_scales, const std::int32_t* __restrict__ active_experts,
    const std::int32_t* __restrict__ num_active, const std::int32_t* __restrict__ expert_offsets,
    const std::uint32_t* __restrict__ chunk_descs, const std::int32_t* __restrict__ num_chunks,
    const std::int32_t* __restrict__ sorted_pairs, const float* __restrict__ topk_weights,
    int num_slabs, float gate_cap, float up_cap, half* __restrict__ inter_out) {
    int eid = 0, start = 0, end = 0;
    if constexpr (UseChunks) {
        if (static_cast<int>(blockIdx.y) >= __ldg(num_chunks)) { return; }
        const std::uint32_t desc = __ldg(chunk_descs + blockIdx.y);
        eid                      = static_cast<int>(desc & 0x7Fu);
        const int len            = static_cast<int>((desc >> 7) & 0x3Fu) + 1;
        start                    = static_cast<int>(desc >> 13);
        end                      = start + len;
    } else {
        if (static_cast<int>(blockIdx.y) >= __ldg(num_active)) { return; }
        eid   = __ldg(active_experts + blockIdx.y);
        start = __ldg(expert_offsets + eid);
        end   = __ldg(expert_offsets + eid + 1);
        if (start >= end) { return; }
    }

    __shared__ uint4 s_x[MaxM][72][4];
    __shared__ int s_toks[MaxM];
    __shared__ int s_pairs[MaxM];
    __shared__ float s_w[MaxM];

    const int tid         = threadIdx.x; // 0..127
    const int p_loc       = tid >> 3;    // 0..15
    const int k_lane      = tid & 7;     // 0..7
    const int inter_local = num_slabs * kInterPerSlab;
    const int j_global    = static_cast<int>(blockIdx.x) * 16 + p_loc;
    const int slab        = (num_slabs == 1) ? 0 : (j_global / kInterPerSlab);
    const int j_local     = (num_slabs == 1) ? j_global : (j_global - slab * kInterPerSlab);

    const std::int64_t row_base =
        (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kW13RowsSlab + 2 * j_local;
    const std::uint8_t* gc_ptr = w13_codes + row_base * 2304;
    const std::uint8_t* uc_ptr = gc_ptr + 2304;
    const std::uint8_t* gs_ptr = w13_scales + row_base * 72;
    const std::uint8_t* us_ptr = gs_ptr + 72;
    const uint4* x_u4          = reinterpret_cast<const uint4*>(x_fp16);

    auto finish_pair = [&](int pair, float tw, float ag, float au) {
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 4, 8);
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 2, 8);
        ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 1, 8);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 4, 8);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 2, 8);
        au += __shfl_xor_sync(0xFFFFFFFFu, au, 1, 8);
        if (k_lane == 0) {
            const float y = softcapped_swiglu(ag, au, gate_cap, up_cap) * tw;
            inter_out[static_cast<std::int64_t>(pair) * inter_local + j_global] = __float2half_rn(y);
        }
    };

    for (int m_base = start; m_base < end; m_base += MaxM) {
        const int m_cnt = min(MaxM, end - m_base);
        if (m_cnt == 1) {
            const int pair   = __ldg(sorted_pairs + m_base);
            const uint4* xp  = x_u4 + static_cast<std::int64_t>(pair >> 3) * 288;
            uint4 gv0        = ld_cg_u4(gc_ptr + k_lane * 32);
            uint4 gv1        = ld_cg_u4(gc_ptr + k_lane * 32 + 16);
            uint4 uv0        = ld_cg_u4(uc_ptr + k_lane * 32);
            uint4 uv1        = ld_cg_u4(uc_ptr + k_lane * 32 + 16);
            std::uint8_t gsb = __ldg(gs_ptr + k_lane);
            std::uint8_t usb = __ldg(us_ptr + k_lane);
            float ag = 0.0f, au = 0.0f;
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int g = it * 8 + k_lane;
                uint4 ngv0{}, ngv1{}, nuv0{}, nuv1{};
                std::uint8_t ngsb = 0, nusb = 0;
                if (it < 8) {
                    const int gn = g + 8;
                    ngv0 = ld_cg_u4(gc_ptr + gn * 32);
                    ngv1 = ld_cg_u4(gc_ptr + gn * 32 + 16);
                    nuv0 = ld_cg_u4(uc_ptr + gn * 32);
                    nuv1 = ld_cg_u4(uc_ptr + gn * 32 + 16);
                    ngsb = __ldg(gs_ptr + gn);
                    nusb = __ldg(us_ptr + gn);
                }
                const float gs = decode_ue8m0_f32(gsb) * 256.0f;
                const float us = decode_ue8m0_f32(usb) * 256.0f;
                half2 d0[4], d1[4];

                const uint4 x0 = __ldg(xp + g * 4 + 0);
                const uint4 x1 = __ldg(xp + g * 4 + 1);
                fp8_decode4_h2_div256(gv0.x, d0[0], d0[1]);
                fp8_decode4_h2_div256(gv0.y, d0[2], d0[3]);
                fp8_decode4_h2_div256(gv0.z, d1[0], d1[1]);
                fp8_decode4_h2_div256(gv0.w, d1[2], d1[3]);
                ag = fmaf(h2_dot16_u4_f32(x0, x1, d0, d1), gs, ag);
                fp8_decode4_h2_div256(uv0.x, d0[0], d0[1]);
                fp8_decode4_h2_div256(uv0.y, d0[2], d0[3]);
                fp8_decode4_h2_div256(uv0.z, d1[0], d1[1]);
                fp8_decode4_h2_div256(uv0.w, d1[2], d1[3]);
                au = fmaf(h2_dot16_u4_f32(x0, x1, d0, d1), us, au);

                const uint4 x2 = __ldg(xp + g * 4 + 2);
                const uint4 x3 = __ldg(xp + g * 4 + 3);
                fp8_decode4_h2_div256(gv1.x, d0[0], d0[1]);
                fp8_decode4_h2_div256(gv1.y, d0[2], d0[3]);
                fp8_decode4_h2_div256(gv1.z, d1[0], d1[1]);
                fp8_decode4_h2_div256(gv1.w, d1[2], d1[3]);
                ag = fmaf(h2_dot16_u4_f32(x2, x3, d0, d1), gs, ag);
                fp8_decode4_h2_div256(uv1.x, d0[0], d0[1]);
                fp8_decode4_h2_div256(uv1.y, d0[2], d0[3]);
                fp8_decode4_h2_div256(uv1.z, d1[0], d1[1]);
                fp8_decode4_h2_div256(uv1.w, d1[2], d1[3]);
                au = fmaf(h2_dot16_u4_f32(x2, x3, d0, d1), us, au);

                gv0 = ngv0; gv1 = ngv1; uv0 = nuv0; uv1 = nuv1; gsb = ngsb; usb = nusb;
            }
            finish_pair(pair, __ldg(topk_weights + pair), ag, au);
            continue;
        }

        if (tid < m_cnt) {
            const int pair = __ldg(sorted_pairs + m_base + tid);
            s_pairs[tid]   = pair;
            s_toks[tid]    = pair >> 3;
            s_w[tid]       = __ldg(topk_weights + pair);
        }
        __syncthreads();

        for (int m = 0; m < m_cnt; ++m) {
            const uint4* xp = x_u4 + static_cast<std::int64_t>(s_toks[m]) * 288;
            uint4* sx       = &s_x[m][0][0];
            sx[tid]         = __ldg(xp + tid);
            sx[tid + 128]   = __ldg(xp + tid + 128);
            if (tid < 32) { sx[tid + 256] = __ldg(xp + tid + 256); }
        }
        uint4 gv0        = ld_cg_u4(gc_ptr + k_lane * 32);
        uint4 gv1        = ld_cg_u4(gc_ptr + k_lane * 32 + 16);
        uint4 uv0        = ld_cg_u4(uc_ptr + k_lane * 32);
        uint4 uv1        = ld_cg_u4(uc_ptr + k_lane * 32 + 16);
        std::uint8_t gsb = __ldg(gs_ptr + k_lane);
        std::uint8_t usb = __ldg(us_ptr + k_lane);
        __syncthreads();

        if (m_cnt == 2) {
            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int g = it * 8 + k_lane;
                uint4 ngv0{}, ngv1{}, nuv0{}, nuv1{};
                std::uint8_t ngsb = 0, nusb = 0;
                if (it < 8) {
                    const int gn = g + 8;
                    ngv0 = ld_cg_u4(gc_ptr + gn * 32);
                    ngv1 = ld_cg_u4(gc_ptr + gn * 32 + 16);
                    nuv0 = ld_cg_u4(uc_ptr + gn * 32);
                    nuv1 = ld_cg_u4(uc_ptr + gn * 32 + 16);
                    ngsb = __ldg(gs_ptr + gn);
                    nusb = __ldg(us_ptr + gn);
                }
                const float gs = decode_ue8m0_f32(gsb) * 256.0f;
                const float us = decode_ue8m0_f32(usb) * 256.0f;
                half2 d0[4], d1[4];
                auto dot2 = [&](const uint4& v, int q0, float sc, float& a0, float& a1) {
                    fp8_decode4_h2_div256(v.x, d0[0], d0[1]);
                    fp8_decode4_h2_div256(v.y, d0[2], d0[3]);
                    fp8_decode4_h2_div256(v.z, d1[0], d1[1]);
                    fp8_decode4_h2_div256(v.w, d1[2], d1[3]);
                    a0 = fmaf(h2_dot16_u4_f32(s_x[0][g][q0], s_x[0][g][q0 + 1], d0, d1), sc, a0);
                    a1 = fmaf(h2_dot16_u4_f32(s_x[1][g][q0], s_x[1][g][q0 + 1], d0, d1), sc, a1);
                };
                dot2(gv0, 0, gs, ag0, ag1);
                dot2(uv0, 0, us, au0, au1);
                dot2(gv1, 2, gs, ag0, ag1);
                dot2(uv1, 2, us, au0, au1);

                gv0 = ngv0; gv1 = ngv1; uv0 = nuv0; uv1 = nuv1; gsb = ngsb; usb = nusb;
            }
            finish_pair(s_pairs[0], s_w[0], ag0, au0);
            finish_pair(s_pairs[1], s_w[1], ag1, au1);
        } else if constexpr (MaxM >= 3) {
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
#pragma unroll 1
            for (int it = 0; it < 9; ++it) {
                const int g = it * 8 + k_lane;
                uint4 ngv0{}, ngv1{}, nuv0{}, nuv1{};
                std::uint8_t ngsb = 0, nusb = 0;
                if (it < 8) {
                    const int gn = g + 8;
                    ngv0 = ld_cg_u4(gc_ptr + gn * 32);
                    ngv1 = ld_cg_u4(gc_ptr + gn * 32 + 16);
                    nuv0 = ld_cg_u4(uc_ptr + gn * 32);
                    nuv1 = ld_cg_u4(uc_ptr + gn * 32 + 16);
                    ngsb = __ldg(gs_ptr + gn);
                    nusb = __ldg(us_ptr + gn);
                }
                const float gs = decode_ue8m0_f32(gsb) * 256.0f;
                const float us = decode_ue8m0_f32(usb) * 256.0f;
                half2 wd[4];
                auto dot4_8 = [&](std::uint32_t wlo, std::uint32_t whi, int q, float sc,
                                  float& a0, float& a1, float& a2, float& a3) {
                    fp8_decode4_h2_div256(wlo, wd[0], wd[1]);
                    fp8_decode4_h2_div256(whi, wd[2], wd[3]);
                    a0 = fmaf(h2_dot8_u4_f32(s_x[0][g][q], wd), sc, a0);
                    a1 = fmaf(h2_dot8_u4_f32(s_x[1][g][q], wd), sc, a1);
                    a2 = fmaf(h2_dot8_u4_f32(s_x[2][g][q], wd), sc, a2);
                    if constexpr (MaxM >= 4) {
                        if (m_cnt == 4) { a3 = fmaf(h2_dot8_u4_f32(s_x[3][g][q], wd), sc, a3); }
                    }
                };
                dot4_8(gv0.x, gv0.y, 0, gs, ag0, ag1, ag2, ag3);
                dot4_8(gv0.z, gv0.w, 1, gs, ag0, ag1, ag2, ag3);
                dot4_8(uv0.x, uv0.y, 0, us, au0, au1, au2, au3);
                dot4_8(uv0.z, uv0.w, 1, us, au0, au1, au2, au3);
                dot4_8(gv1.x, gv1.y, 2, gs, ag0, ag1, ag2, ag3);
                dot4_8(gv1.z, gv1.w, 3, gs, ag0, ag1, ag2, ag3);
                dot4_8(uv1.x, uv1.y, 2, us, au0, au1, au2, au3);
                dot4_8(uv1.z, uv1.w, 3, us, au0, au1, au2, au3);

                gv0 = ngv0; gv1 = ngv1; uv0 = nuv0; uv1 = nuv1; gsb = ngsb; usb = nusb;
            }
            finish_pair(s_pairs[0], s_w[0], ag0, au0);
            finish_pair(s_pairs[1], s_w[1], ag1, au1);
            finish_pair(s_pairs[2], s_w[2], ag2, au2);
            if constexpr (MaxM >= 4) {
                if (m_cnt == 4) { finish_pair(s_pairs[3], s_w[3], ag3, au3); }
            }
        }
        if (m_base + MaxM < end) { __syncthreads(); }
    }
}

// 128 rows/CTA (RowIters=4 x 32 rows -> 18 CTAs/expert, 2x less SMEM loading + specialized mc=1/2/3..4 + pf2!)
template <bool UseChunks>
__global__ __launch_bounds__(128, 6) void moe_mxfp8_grouped_w2_coalesced_kernel(
    const half* __restrict__ inter_fp16, const std::uint8_t* __restrict__ w2_codes,
    const std::uint8_t* __restrict__ w2_scales, const std::int32_t* __restrict__ active_experts,
    const std::int32_t* __restrict__ num_active, const std::int32_t* __restrict__ expert_offsets,
    const std::uint32_t* __restrict__ chunk_descs, const std::int32_t* __restrict__ num_chunks,
    const std::int32_t* __restrict__ sorted_pairs, int num_slabs, float* __restrict__ accum_out) {
    int eid = 0, start = 0, end = 0;
    if constexpr (UseChunks) {
        if (static_cast<int>(blockIdx.y) >= __ldg(num_chunks)) { return; }
        const std::uint32_t desc = __ldg(chunk_descs + blockIdx.y);
        eid                      = static_cast<int>(desc & 0x7Fu);
        const int len            = static_cast<int>((desc >> 7) & 0x3Fu) + 1;
        start                    = static_cast<int>(desc >> 13);
        end                      = start + len;
    } else {
        if (static_cast<int>(blockIdx.y) >= __ldg(num_active)) { return; }
        eid   = __ldg(active_experts + blockIdx.y);
        start = __ldg(expert_offsets + eid);
        end   = __ldg(expert_offsets + eid + 1);
        if (start >= end) { return; }
    }

    __shared__ uint4 s_in[4][18][4];
    __shared__ int s_toks[4];
    __shared__ int s_pairs[4];

    const int tid           = threadIdx.x;
    const int r_loc         = tid >> 2;      // 0..31
    const int k_lane        = tid & 3;       // 0..3 (4 threads x uint4 = 64B coalesced)
    const int blocks_per_sl = kHidden / 128; // 18
    const int slab          = static_cast<int>(blockIdx.x) / blocks_per_sl;
    const int bx            = static_cast<int>(blockIdx.x) - slab * blocks_per_sl;
    const int inter_local   = num_slabs * kInterPerSlab;

    for (int m_base = start; m_base < end; m_base += 4) {
        const int m_cnt = min(4, end - m_base);
        if (tid < m_cnt) {
            const int pair = sorted_pairs[m_base + tid];
            s_pairs[tid]   = pair;
            s_toks[tid]    = pair / kTopK;
        }
        __syncthreads();

        for (int idx = tid; idx < m_cnt * 72; idx += 128) {
            const int g_flat = idx >> 2;
            const int q      = idx & 3;
            const int m      = g_flat / 18;
            const int g      = g_flat - m * 18;
            const half* src  = inter_fp16 + static_cast<std::int64_t>(s_pairs[m]) * inter_local +
                               slab * kInterPerSlab + g * 32 + q * 8;
            s_in[m][g][q]    = __ldg(reinterpret_cast<const uint4*>(src));
        }
        __syncthreads();

#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int row           = bx * 128 + ri * 32 + r_loc;
            const std::int64_t ridx = (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kHidden + row;
            const std::uint8_t* cp  = w2_codes + ridx * 576;
            const std::uint8_t* sp  = w2_scales + ridx * 18;

            uint4 v_cur        = ld_cg_u4(cp + k_lane * 16);
            std::uint8_t sc_b  = __ldg(sp + (k_lane >> 1));

            if (m_cnt == 1) {
                float acc = 0.0f;
#pragma unroll 1
                for (int it = 0; it < 9; ++it) {
                    const int hi = it * 4 + k_lane;
                    const int g  = hi >> 1;
                    const int q0 = (hi & 1) * 2;
                    uint4 v_nxt{};
                    std::uint8_t sc_n = 0;
                    if (it < 8) {
                        const int hin = hi + 4;
                        v_nxt = ld_cg_u4(cp + hin * 16);
                        sc_n  = __ldg(sp + (hin >> 1));
                    }
                    const float wsc = decode_ue8m0_f32(sc_b) * 256.0f;
                    half2 d0[4], d1[4];
                    fp8_decode4_h2_div256(v_cur.x, d0[0], d0[1]);
                    fp8_decode4_h2_div256(v_cur.y, d0[2], d0[3]);
                    fp8_decode4_h2_div256(v_cur.z, d1[0], d1[1]);
                    fp8_decode4_h2_div256(v_cur.w, d1[2], d1[3]);
                    acc   = fmaf(h2_dot16_u4_f32(s_in[0][g][q0], s_in[0][g][q0 + 1], d0, d1), wsc, acc);
                    v_cur = v_nxt;
                    sc_b  = sc_n;
                }
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2, 4);
                acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1, 4);
                if (k_lane == 0) {
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[0]) * kHidden + row, acc);
                }
            } else if (m_cnt == 2) {
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
                for (int it = 0; it < 9; ++it) {
                    const int hi = it * 4 + k_lane;
                    const int g  = hi >> 1;
                    const int q0 = (hi & 1) * 2;
                    uint4 v_nxt{};
                    std::uint8_t sc_n = 0;
                    if (it < 8) {
                        const int hin = hi + 4;
                        v_nxt = ld_cs_u4(cp + hin * 16);
                        sc_n  = __ldg(sp + (hin >> 1));
                    }
                    const float wsc = decode_ue8m0_f32(sc_b) * 256.0f;
                    half2 d0[4], d1[4];
                    fp8_decode4_h2_div256(v_cur.x, d0[0], d0[1]);
                    fp8_decode4_h2_div256(v_cur.y, d0[2], d0[3]);
                    fp8_decode4_h2_div256(v_cur.z, d1[0], d1[1]);
                    fp8_decode4_h2_div256(v_cur.w, d1[2], d1[3]);
                    a0    = fmaf(h2_dot16_u4_f32(s_in[0][g][q0], s_in[0][g][q0 + 1], d0, d1), wsc, a0);
                    a1    = fmaf(h2_dot16_u4_f32(s_in[1][g][q0], s_in[1][g][q0 + 1], d0, d1), wsc, a1);
                    v_cur = v_nxt;
                    sc_b  = sc_n;
                }
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 2, 4);
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1, 4);
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 2, 4);
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1, 4);
                if (k_lane == 0) {
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[0]) * kHidden + row, a0);
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[1]) * kHidden + row, a1);
                }
            } else {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 1
                for (int it = 0; it < 9; ++it) {
                    const int hi = it * 4 + k_lane;
                    const int g  = hi >> 1;
                    const int q0 = (hi & 1) * 2;
                    uint4 v_nxt{};
                    std::uint8_t sc_n = 0;
                    if (it < 8) {
                        const int hin = hi + 4;
                        v_nxt = ld_cs_u4(cp + hin * 16);
                        sc_n  = __ldg(sp + (hin >> 1));
                    }
                    const float wsc = decode_ue8m0_f32(sc_b) * 256.0f;
                    half2 d0[4], d1[4];
                    fp8_decode4_h2_div256(v_cur.x, d0[0], d0[1]);
                    fp8_decode4_h2_div256(v_cur.y, d0[2], d0[3]);
                    fp8_decode4_h2_div256(v_cur.z, d1[0], d1[1]);
                    fp8_decode4_h2_div256(v_cur.w, d1[2], d1[3]);
                    a0 = fmaf(h2_dot16_u4_f32(s_in[0][g][q0], s_in[0][g][q0 + 1], d0, d1), wsc, a0);
                    a1 = fmaf(h2_dot16_u4_f32(s_in[1][g][q0], s_in[1][g][q0 + 1], d0, d1), wsc, a1);
                    a2 = fmaf(h2_dot16_u4_f32(s_in[2][g][q0], s_in[2][g][q0 + 1], d0, d1), wsc, a2);
                    if (m_cnt == 4) {
                        a3 = fmaf(h2_dot16_u4_f32(s_in[3][g][q0], s_in[3][g][q0 + 1], d0, d1), wsc, a3);
                    }
                    v_cur = v_nxt;
                    sc_b  = sc_n;
                }
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 2, 4);
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1, 4);
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 2, 4);
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1, 4);
                a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, 2, 4);
                a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, 1, 4);
                a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, 2, 4);
                a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, 1, 4);
                if (k_lane == 0) {
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[0]) * kHidden + row, a0);
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[1]) * kHidden + row, a1);
                    red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[2]) * kHidden + row, a2);
                    if (m_cnt == 4) {
                        red_add_f32(accum_out + static_cast<std::int64_t>(s_toks[3]) * kHidden + row, a3);
                    }
                }
            }
        }
        if (m_base + 4 < end) { __syncthreads(); }
    }
}

// ============================================================================
// 6. Prefill (T > 32) Zero-SplitK TileM=64 (BN=128, 4-Warp, SMEM-A) Grouped QPN Kernels
//    - Decodes each NVFP4/MXFP8 weight ONCE per up to 64 tokens (8x less HBM2 & dequant ALU!)
//    - Cooperatively stages 64x64 FP16 activations into zero-bank-conflict s_a[64][9] uint4 (9 KB).
//    - Zero SplitK: (gate, up) pairs sit in adjacent regs (c[tile][2q], c[tile][2q+1]) of the
//      same thread -> direct register SwiGLU / atomicAdd epilogue with ZERO reduction SMEM!
//    - Dynamic kTiles in {8, 4, 1} avoids wasted MMAs on small experts / tail chunks.
// ============================================================================

__global__ __launch_bounds__(128, 3) void moe_nvfp4_grouped_w13_qpn_kernel(
    const half* __restrict__ x_staged, const std::uint8_t* __restrict__ w13_codes,
    const std::uint8_t* __restrict__ w13_scales, const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom, const std::uint32_t* __restrict__ chunk_descs,
    const std::int32_t* __restrict__ num_chunks, const std::int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ topk_weights, int num_slabs, float gate_cap, float up_cap,
    half* __restrict__ inter_out) {
    if (static_cast<int>(blockIdx.y) >= __ldg(num_chunks)) { return; }
    const std::uint32_t desc = __ldg(chunk_descs + blockIdx.y);
    const int eid            = static_cast<int>(desc & 0x7Fu);
    const int m_cnt          = static_cast<int>((desc >> 7) & 0x3Fu) + 1;
    const int m_base         = static_cast<int>(desc >> 13);

    const int tiles_per_slab = kW13RowsSlab / 128;
    const int slab           = static_cast<int>(blockIdx.x) / tiles_per_slab;
    const int tile_x         = static_cast<int>(blockIdx.x) % tiles_per_slab;
    const int inter_local    = num_slabs * kInterPerSlab;

    __shared__ uint4 s_a[64][9];
    __shared__ int s_toks[64];
    __shared__ int s_pairs[64];
    __shared__ float s_topk_w[64];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int col  = tile_x * 128 + warp * 32 + qp * 8 + r;

    const std::int64_t row_idx =
        (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kW13RowsSlab + col;
    const std::uint8_t* crow = w13_codes + row_idx * 1152;
    const std::uint8_t* srow = w13_scales + row_idx * 144;

    const half2 rebias = __float2half2_rn(16384.0f);
    const float outer  = (__ldg(w13_amax + eid) / __ldg(w13_denom)) * 256.0f;

    auto run_tiles = [&]<int kTiles>(int m_cnt) {
        float c[kTiles][8];
#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][i] = 0.0f; }
        }

        constexpr int kChunks = 36;
        for (int ch = 0; ch < kChunks; ++ch) {
            constexpr int kVecs = kTiles * 64;
#pragma unroll
            for (int idx = tid; idx < kVecs; idx += 128) {
                const int row = idx >> 3;
                const int c8  = idx & 7;
                const int tok = s_toks[row];
                s_a[row][c8]  = (tok >= 0)
                                    ? __ldg(reinterpret_cast<const uint4*>(
                                          x_staged + static_cast<std::int64_t>(tok) * kHidden +
                                          ch * 64 + c8 * 8))
                                    : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            const std::uint32_t sc4 = __ldg(reinterpret_cast<const std::uint32_t*>(srow + ch * 4));
            const uint4 cw0         = __ldg(reinterpret_cast<const uint4*>(crow + ch * 32));
            const uint4 cw1         = __ldg(reinterpret_cast<const uint4*>(crow + ch * 32 + 16));
            const std::uint32_t cwords[8] = {cw0.x, cw0.y, cw0.z, cw0.w,
                                             cw1.x, cw1.y, cw1.z, cw1.w};
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const half2 gs = decode_e4m3_h2_div256(
                    static_cast<std::uint8_t>((sc4 >> (grp * 8)) & 0xFFu));
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int widx = grp * 2 + sub;
                    half2 b4[4];
                    nvfp4_decode8_h2(cwords[widx], rebias, b4);
#pragma unroll
                    for (int j = 0; j < 4; ++j) { b4[j] = __hmul2(b4[j], gs); }
                    const auto* B = reinterpret_cast<const unsigned*>(b4);
#pragma unroll
                    for (int tile = 0; tile < kTiles; ++tile) {
                        const uint4 a_raw = s_a[tile * 8 + r][widx];
                        const auto* A     = reinterpret_cast<const unsigned*>(&a_raw);
                        volta_mma_qp_n(c[tile], A[0], A[1], B[0], B[1]);
                        volta_mma_qp_n(c[tile], A[2], A[3], B[2], B[3]);
                    }
                }
            }
            __syncthreads();
        }

        const int row0_off = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int row1_off = row0_off | 2;
        const int p0_loc   = ((tile_x * 128 + warp * 32 + qp * 8) >> 1) + ((lane >> 1) & 1);
        const int p1_loc   = p0_loc + 2;
        const int dst_j0   = slab * kInterPerSlab + (p0_loc & ~7) + (((p0_loc & 3) * 2) + ((p0_loc & 7) >> 2));
        const int dst_j1   = slab * kInterPerSlab + (p1_loc & ~7) + (((p1_loc & 3) * 2) + ((p1_loc & 7) >> 2));
#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
            const int r0 = tile * 8 + row0_off;
            if (r0 < m_cnt) {
                const int pair = s_pairs[r0];
                const float tw = s_topk_w[r0];
                const float y0 =
                    softcapped_swiglu(c[tile][0] * outer, c[tile][1] * outer, gate_cap, up_cap) * tw;
                const float y1 =
                    softcapped_swiglu(c[tile][4] * outer, c[tile][5] * outer, gate_cap, up_cap) * tw;
                half* dst_row   = inter_out + static_cast<std::int64_t>(pair) * inter_local;
                dst_row[dst_j0] = __float2half_rn(y0);
                dst_row[dst_j1] = __float2half_rn(y1);
            }
            const int r1 = tile * 8 + row1_off;
            if (r1 < m_cnt) {
                const int pair = s_pairs[r1];
                const float tw = s_topk_w[r1];
                const float y0 =
                    softcapped_swiglu(c[tile][2] * outer, c[tile][3] * outer, gate_cap, up_cap) * tw;
                const float y1 =
                    softcapped_swiglu(c[tile][6] * outer, c[tile][7] * outer, gate_cap, up_cap) * tw;
                half* dst_row   = inter_out + static_cast<std::int64_t>(pair) * inter_local;
                dst_row[dst_j0] = __float2half_rn(y0);
                dst_row[dst_j1] = __float2half_rn(y1);
            }
        }
    };

    if (tid < 64) {
        if (tid < m_cnt) {
            const int pair = __ldg(sorted_pairs + m_base + tid);
            s_pairs[tid]   = pair;
            s_toks[tid]    = pair / kTopK;
            s_topk_w[tid]  = __ldg(topk_weights + pair);
        } else {
            s_pairs[tid]  = -1;
            s_toks[tid]   = -1;
            s_topk_w[tid] = 0.0f;
        }
    }
    __syncthreads();

    if (m_cnt > 32) {
        run_tiles.template operator()<8>(m_cnt);
    } else if (m_cnt > 16) {
        run_tiles.template operator()<4>(m_cnt);
    } else if (m_cnt > 8) {
        run_tiles.template operator()<2>(m_cnt);
    } else {
        run_tiles.template operator()<1>(m_cnt);
    }
}

__global__ __launch_bounds__(128, 4) void moe_nvfp4_grouped_w2_qpn_kernel(
    const half* __restrict__ inter_staged, const std::uint8_t* __restrict__ w2_codes,
    const std::uint8_t* __restrict__ w2_scales, const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom, const std::uint32_t* __restrict__ chunk_descs,
    const std::int32_t* __restrict__ num_chunks, const std::int32_t* __restrict__ sorted_pairs,
    int num_slabs, float* __restrict__ accum_out) {
    if (static_cast<int>(blockIdx.y) >= __ldg(num_chunks)) { return; }
    const std::uint32_t desc = __ldg(chunk_descs + blockIdx.y);
    const int eid            = static_cast<int>(desc & 0x7Fu);
    const int m_cnt          = static_cast<int>((desc >> 7) & 0x3Fu) + 1;
    const int m_base         = static_cast<int>(desc >> 13);

    const int tiles_per_slab = kHidden / 128;
    const int slab           = static_cast<int>(blockIdx.x) / tiles_per_slab;
    const int tile_x         = static_cast<int>(blockIdx.x) % tiles_per_slab;
    const int inter_local    = num_slabs * kInterPerSlab;

    __shared__ uint4 s_a[64][9];
    __shared__ int s_pairs[64];
    __shared__ int s_toks[64];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int col  = tile_x * 128 + warp * 32 + qp * 8 + r;

    const std::int64_t row_idx =
        (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kHidden + col;
    const std::uint8_t* crow = w2_codes + row_idx * 288;
    const std::uint8_t* srow = w2_scales + row_idx * 36;

    const half2 rebias = __float2half2_rn(16384.0f);
    const float outer  = (__ldg(w2_amax + eid) / __ldg(w2_denom)) * 256.0f;

    const int row0_off = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int row1_off = row0_off | 2;
    const int col0     = tile_x * 128 + warp * 32 + qp * 8 + (((lane >> 1) & 1) << 1);
    const int col4     = col0 + 4;

    auto run_tiles = [&]<int kTiles>(int m_cnt) {
        float c[kTiles][8];
#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][i] = 0.0f; }
        }

        constexpr int kChunks = 9;
        for (int ch = 0; ch < kChunks; ++ch) {
            constexpr int kVecs = kTiles * 64;
#pragma unroll
            for (int idx = tid; idx < kVecs; idx += 128) {
                const int row  = idx >> 3;
                const int c8   = idx & 7;
                const int pair = s_pairs[row];
                s_a[row][c8]   = (pair >= 0)
                                     ? __ldg(reinterpret_cast<const uint4*>(
                                           inter_staged + static_cast<std::int64_t>(pair) * inter_local +
                                           slab * kInterPerSlab + ch * 64 + c8 * 8))
                                     : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            const std::uint32_t sc4 = __ldg(reinterpret_cast<const std::uint32_t*>(srow + ch * 4));
            const uint4 cw0         = __ldg(reinterpret_cast<const uint4*>(crow + ch * 32));
            const uint4 cw1         = __ldg(reinterpret_cast<const uint4*>(crow + ch * 32 + 16));
            const std::uint32_t cwords[8] = {cw0.x, cw0.y, cw0.z, cw0.w,
                                             cw1.x, cw1.y, cw1.z, cw1.w};
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const half2 gs =
                    decode_e4m3_h2_div256(static_cast<std::uint8_t>((sc4 >> (grp * 8)) & 0xFFu));
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int widx = grp * 2 + sub;
                    half2 b4[4];
                    nvfp4_decode8_h2(cwords[widx], rebias, b4);
#pragma unroll
                    for (int j = 0; j < 4; ++j) { b4[j] = __hmul2(b4[j], gs); }
                    const auto* B = reinterpret_cast<const unsigned*>(b4);
#pragma unroll
                    for (int tile = 0; tile < kTiles; ++tile) {
                        const uint4 a_raw = s_a[tile * 8 + r][widx];
                        const auto* A     = reinterpret_cast<const unsigned*>(&a_raw);
                        volta_mma_qp_n(c[tile], A[0], A[1], B[0], B[1]);
                        volta_mma_qp_n(c[tile], A[2], A[3], B[2], B[3]);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
            const int r0 = tile * 8 + row0_off;
            if (r0 < m_cnt) {
                float* dst = accum_out + static_cast<std::int64_t>(s_toks[r0]) * kHidden;
                red_add_f32(dst + col0 + 0, c[tile][0] * outer);
                red_add_f32(dst + col0 + 1, c[tile][1] * outer);
                red_add_f32(dst + col4 + 0, c[tile][4] * outer);
                red_add_f32(dst + col4 + 1, c[tile][5] * outer);
            }
            const int r1 = tile * 8 + row1_off;
            if (r1 < m_cnt) {
                float* dst = accum_out + static_cast<std::int64_t>(s_toks[r1]) * kHidden;
                red_add_f32(dst + col0 + 0, c[tile][2] * outer);
                red_add_f32(dst + col0 + 1, c[tile][3] * outer);
                red_add_f32(dst + col4 + 0, c[tile][6] * outer);
                red_add_f32(dst + col4 + 1, c[tile][7] * outer);
            }
        }
    };

    if (tid < 64) {
        if (tid < m_cnt) {
            const int pair = __ldg(sorted_pairs + m_base + tid);
            s_pairs[tid]   = pair;
            s_toks[tid]    = pair / kTopK;
        } else {
            s_pairs[tid] = -1;
            s_toks[tid]  = -1;
        }
    }
    __syncthreads();

    if (m_cnt > 32) {
        run_tiles.template operator()<8>(m_cnt);
    } else if (m_cnt > 16) {
        run_tiles.template operator()<4>(m_cnt);
    } else if (m_cnt > 8) {
        run_tiles.template operator()<2>(m_cnt);
    } else {
        run_tiles.template operator()<1>(m_cnt);
    }
}

__global__ __launch_bounds__(128, 4) void moe_mxfp8_grouped_w13_qpn_kernel(
    const half* __restrict__ x_fp16, const std::uint8_t* __restrict__ w13_codes,
    const std::uint8_t* __restrict__ w13_scales, const std::uint32_t* __restrict__ chunk_descs,
    const std::int32_t* __restrict__ num_chunks, const std::int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ topk_weights, int num_slabs, float gate_cap, float up_cap,
    half* __restrict__ inter_out) {
    if (static_cast<int>(blockIdx.y) >= __ldg(num_chunks)) { return; }
    const std::uint32_t desc = __ldg(chunk_descs + blockIdx.y);
    const int eid            = static_cast<int>(desc & 0x7Fu);
    const int m_cnt          = static_cast<int>((desc >> 7) & 0x3Fu) + 1;
    const int m_base         = static_cast<int>(desc >> 13);

    const int tiles_per_slab = kW13RowsSlab / 128;
    const int slab           = static_cast<int>(blockIdx.x) / tiles_per_slab;
    const int tile_x         = static_cast<int>(blockIdx.x) % tiles_per_slab;
    const int inter_local    = num_slabs * kInterPerSlab;

    __shared__ uint4 s_a[64][9];
    __shared__ int s_toks[64];
    __shared__ int s_pairs[64];
    __shared__ float s_topk_w[64];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int col  = tile_x * 128 + warp * 32 + qp * 8 + r;

    const std::int64_t row_idx =
        (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kW13RowsSlab + col;
    const std::uint8_t* crow = w13_codes + row_idx * 2304;
    const std::uint8_t* srow = w13_scales + row_idx * 72;

    const int row0_off = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int row1_off = row0_off | 2;
    const int dst_j0   = slab * kInterPerSlab + ((tile_x * 128 + warp * 32 + qp * 8) >> 1) +
                         ((lane >> 1) & 1);
    const int dst_j1   = dst_j0 + 2;

    auto run_tiles = [&]<int kTiles>(int m_cnt) {
        float c[kTiles][8];
#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][i] = 0.0f; }
        }

        constexpr int kChunks = 36; // 36 x 64 = 2304 (2 MXFP8 groups of 32 per chunk)
        for (int ch = 0; ch < kChunks; ++ch) {
            constexpr int kVecs = kTiles * 64;
#pragma unroll
            for (int idx = tid; idx < kVecs; idx += 128) {
                const int row = idx >> 3;
                const int c8  = idx & 7;
                const int tok = s_toks[row];
                s_a[row][c8]  = (tok >= 0)
                                    ? __ldg(reinterpret_cast<const uint4*>(
                                          x_fp16 + static_cast<std::int64_t>(tok) * kHidden +
                                          ch * 64 + c8 * 8))
                                    : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int grp   = ch * 2 + g;
                // Fold *256 into gs so b4 holds true weight (fp8 * scale) in normal FP16 without subnormal underflow!
                const half2 gs  = __float2half2_rn(decode_ue8m0_f32(__ldg(srow + grp)) * 256.0f);
                const uint4 cw0 = __ldg(reinterpret_cast<const uint4*>(crow + grp * 32));
                const uint4 cw1 = __ldg(reinterpret_cast<const uint4*>(crow + grp * 32 + 16));
                const std::uint32_t words[8] = {cw0.x, cw0.y, cw0.z, cw0.w,
                                                cw1.x, cw1.y, cw1.z, cw1.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int widx = g * 4 + u;
                    half2 b4[4];
                    fp8_decode4_h2_div256(words[2 * u], b4[0], b4[1]);
                    fp8_decode4_h2_div256(words[2 * u + 1], b4[2], b4[3]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) { b4[j] = __hmul2(b4[j], gs); }
                    const auto* B = reinterpret_cast<const unsigned*>(b4);
#pragma unroll
                    for (int tile = 0; tile < kTiles; ++tile) {
                        const uint4 a_raw = s_a[tile * 8 + r][widx];
                        const auto* A     = reinterpret_cast<const unsigned*>(&a_raw);
                        volta_mma_qp_n(c[tile], A[0], A[1], B[0], B[1]);
                        volta_mma_qp_n(c[tile], A[2], A[3], B[2], B[3]);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
            const int r0 = tile * 8 + row0_off;
            if (r0 < m_cnt) {
                const int pair = s_pairs[r0];
                const float tw = s_topk_w[r0];
                const float y0 = softcapped_swiglu(c[tile][0], c[tile][1], gate_cap, up_cap) * tw;
                const float y1 = softcapped_swiglu(c[tile][4], c[tile][5], gate_cap, up_cap) * tw;
                half* dst_row   = inter_out + static_cast<std::int64_t>(pair) * inter_local;
                dst_row[dst_j0] = __float2half_rn(y0);
                dst_row[dst_j1] = __float2half_rn(y1);
            }
            const int r1 = tile * 8 + row1_off;
            if (r1 < m_cnt) {
                const int pair = s_pairs[r1];
                const float tw = s_topk_w[r1];
                const float y0 = softcapped_swiglu(c[tile][2], c[tile][3], gate_cap, up_cap) * tw;
                const float y1 = softcapped_swiglu(c[tile][6], c[tile][7], gate_cap, up_cap) * tw;
                half* dst_row   = inter_out + static_cast<std::int64_t>(pair) * inter_local;
                dst_row[dst_j0] = __float2half_rn(y0);
                dst_row[dst_j1] = __float2half_rn(y1);
            }
        }
    };

    if (tid < 64) {
        if (tid < m_cnt) {
            const int pair = __ldg(sorted_pairs + m_base + tid);
            s_pairs[tid]   = pair;
            s_toks[tid]    = pair / kTopK;
            s_topk_w[tid]  = __ldg(topk_weights + pair);
        } else {
            s_pairs[tid]  = -1;
            s_toks[tid]   = -1;
            s_topk_w[tid] = 0.0f;
        }
    }
    __syncthreads();

    if (m_cnt > 32) {
        run_tiles.template operator()<8>(m_cnt);
    } else if (m_cnt > 16) {
        run_tiles.template operator()<4>(m_cnt);
    } else if (m_cnt > 8) {
        run_tiles.template operator()<2>(m_cnt);
    } else {
        run_tiles.template operator()<1>(m_cnt);
    }
}

__global__ __launch_bounds__(128, 3) void moe_mxfp8_grouped_w2_qpn_kernel(
    const half* __restrict__ inter_fp16, const std::uint8_t* __restrict__ w2_codes,
    const std::uint8_t* __restrict__ w2_scales, const std::uint32_t* __restrict__ chunk_descs,
    const std::int32_t* __restrict__ num_chunks, const std::int32_t* __restrict__ sorted_pairs,
    int num_slabs, float* __restrict__ accum_out) {
    if (static_cast<int>(blockIdx.y) >= __ldg(num_chunks)) { return; }
    const std::uint32_t desc = __ldg(chunk_descs + blockIdx.y);
    const int eid            = static_cast<int>(desc & 0x7Fu);
    const int m_cnt          = static_cast<int>((desc >> 7) & 0x3Fu) + 1;
    const int m_base         = static_cast<int>(desc >> 13);

    const int tiles_per_slab = kHidden / 128;
    const int slab           = static_cast<int>(blockIdx.x) / tiles_per_slab;
    const int tile_x         = static_cast<int>(blockIdx.x) % tiles_per_slab;
    const int inter_local    = num_slabs * kInterPerSlab;

    __shared__ uint4 s_a[64][9];
    __shared__ int s_pairs[64];
    __shared__ int s_toks[64];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int col  = tile_x * 128 + warp * 32 + qp * 8 + r;

    const std::int64_t row_idx =
        (static_cast<std::int64_t>(slab) * kNumExperts + eid) * kHidden + col;
    const std::uint8_t* crow = w2_codes + row_idx * 576;
    const std::uint8_t* srow = w2_scales + row_idx * 18;

    auto run_tiles = [&]<int kTiles>(int m_cnt) {
        float c[kTiles][8];
#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { c[tile][i] = 0.0f; }
        }

        constexpr int kChunks = 9; // 9 x 64 = 576 (2 MXFP8 groups of 32 per chunk)
        for (int ch = 0; ch < kChunks; ++ch) {
            constexpr int kVecs = kTiles * 64;
#pragma unroll
            for (int idx = tid; idx < kVecs; idx += 128) {
                const int row  = idx >> 3;
                const int c8   = idx & 7;
                const int pair = s_pairs[row];
                s_a[row][c8]   = (pair >= 0)
                                     ? __ldg(reinterpret_cast<const uint4*>(
                                           inter_fp16 + static_cast<std::int64_t>(pair) * inter_local +
                                           slab * kInterPerSlab + ch * 64 + c8 * 8))
                                     : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int grp  = ch * 2 + g;
                const half2 gs = __float2half2_rn(decode_ue8m0_f32(__ldg(srow + grp)) * 256.0f);
#pragma unroll
                for (int half_g = 0; half_g < 2; ++half_g) {
                    const uint4 cw = __ldg(reinterpret_cast<const uint4*>(crow + grp * 32 + half_g * 16));
                    const std::uint32_t words[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int widx = g * 4 + half_g * 2 + u;
                        half2 b4[4];
                        fp8_decode4_h2_div256(words[2 * u], b4[0], b4[1]);
                        fp8_decode4_h2_div256(words[2 * u + 1], b4[2], b4[3]);
#pragma unroll
                        for (int j = 0; j < 4; ++j) { b4[j] = __hmul2(b4[j], gs); }
                        const auto* B = reinterpret_cast<const unsigned*>(b4);
#pragma unroll
                        for (int tile = 0; tile < kTiles; ++tile) {
                            const uint4 a_raw = s_a[tile * 8 + r][widx];
                            const auto* A     = reinterpret_cast<const unsigned*>(&a_raw);
                            volta_mma_qp_n(c[tile], A[0], A[1], B[0], B[1]);
                            volta_mma_qp_n(c[tile], A[2], A[3], B[2], B[3]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        const int row0_off = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int row1_off = row0_off | 2;
        const int col0     = tile_x * 128 + warp * 32 + qp * 8 + (((lane >> 1) & 1) << 1);
        const int col4     = col0 + 4;
#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
            const int r0 = tile * 8 + row0_off;
            if (r0 < m_cnt) {
                float* dst = accum_out + static_cast<std::int64_t>(s_toks[r0]) * kHidden;
                red_add_f32(dst + col0 + 0, c[tile][0]);
                red_add_f32(dst + col0 + 1, c[tile][1]);
                red_add_f32(dst + col4 + 0, c[tile][4]);
                red_add_f32(dst + col4 + 1, c[tile][5]);
            }
            const int r1 = tile * 8 + row1_off;
            if (r1 < m_cnt) {
                float* dst = accum_out + static_cast<std::int64_t>(s_toks[r1]) * kHidden;
                red_add_f32(dst + col0 + 0, c[tile][2]);
                red_add_f32(dst + col0 + 1, c[tile][3]);
                red_add_f32(dst + col4 + 0, c[tile][6]);
                red_add_f32(dst + col4 + 1, c[tile][7]);
            }
        }
    };

    if (tid < 64) {
        if (tid < m_cnt) {
            const int pair = __ldg(sorted_pairs + m_base + tid);
            s_pairs[tid]   = pair;
            s_toks[tid]    = pair / kTopK;
        } else {
            s_pairs[tid] = -1;
            s_toks[tid]  = -1;
        }
    }
    __syncthreads();

    if (m_cnt > 32) {
        run_tiles.template operator()<8>(m_cnt);
    } else if (m_cnt > 16) {
        run_tiles.template operator()<4>(m_cnt);
    } else if (m_cnt > 8) {
        run_tiles.template operator()<2>(m_cnt);
    } else {
        run_tiles.template operator()<1>(m_cnt);
    }
}

__global__ void cast_f32_to_bf16_vec4_kernel(const float* __restrict__ src,
                                             __nv_bfloat16* __restrict__ dst, std::size_t n4) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) { return; }
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    uint2 out;
    auto* b = reinterpret_cast<__nv_bfloat162*>(&out);
    b[0]    = __floats2bfloat162_rn(v.x, v.y);
    b[1]    = __floats2bfloat162_rn(v.z, v.w);
    reinterpret_cast<uint2*>(dst)[i] = out;
}

void configure_moe_mxfp8_carveout_once(int /*device*/) {
    // 3-chunk 6.19 KB SMEM w13 (NVFP4 5 blks/SM = 31 KB, MXFP8 4 blks/SM = 25 KB) and
    // 4.64 KB SMEM w2 (6 blks/SM = 28 KB) all fit inside Volta's default 48 KB SMEM / 80 KB L1!
}

} // namespace

void inkling2_ensure_moe_scratch(int device, std::size_t max_tokens) {
    int prev = 0;
    CUDA_CHECK(cudaGetDevice(&prev));
    if (prev != device) { CUDA_CHECK(cudaSetDevice(device)); }
    (void)get_moe_x_scratch(device, max_tokens * kHidden);
    const std::size_t max_ch = static_cast<std::size_t>(
        moe_max_chunks_for_tokens(static_cast<int>(max_tokens), 64));
    (void)get_moe_chunk_scratch(device, std::max<std::size_t>(max_ch, 4096ULL));
    configure_moe_mxfp8_carveout_once(device);
    if (prev != device) { CUDA_CHECK(cudaSetDevice(prev)); }
}

void inkling2_moe_route(const Tensor& router_logits_f32, const Tensor& router_bias_f32,
                        float route_scale, Inkling2MoeScratch& scratch, std::int32_t tokens,
                        cudaStream_t stream) {
    if (tokens == 1) {
        moe_route_t1_warp_kernel<<<1, 32, 0, stream>>>(
            static_cast<const float*>(router_logits_f32.data),
            static_cast<const float*>(router_bias_f32.data), route_scale, scratch.topk_ids,
            scratch.topk_weights);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int chunk_size       = moe_chunk_size_for_tokens(tokens);
    std::uint32_t* chunk_descs = nullptr;
    std::int32_t* num_chunks   = nullptr;
    if (chunk_size > 0) {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        const int max_ch = moe_max_chunks_for_tokens(tokens, chunk_size);
        auto& csc        = get_moe_chunk_scratch(dev, static_cast<std::size_t>(max_ch));
        chunk_descs      = csc.descs;
        num_chunks       = csc.num_chunks;
    }
    if (tokens <= 64) {
        moe_route_and_group_small_kernel<<<1, kNumExperts, 0, stream>>>(
            static_cast<const float*>(router_logits_f32.data),
            static_cast<const float*>(router_bias_f32.data), route_scale, tokens, scratch.topk_ids,
            scratch.topk_weights, scratch.expert_counts, scratch.expert_offsets,
            scratch.sorted_pairs, scratch.active_experts, scratch.num_active, chunk_size,
            chunk_descs, num_chunks);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    moe_route_topk_large_kernel<<<(tokens + 3) / 4, 128, 0, stream>>>(
        static_cast<const float*>(router_logits_f32.data),
        static_cast<const float*>(router_bias_f32.data), route_scale, scratch.topk_ids,
        scratch.topk_weights, tokens);
    CUDA_CHECK(cudaGetLastError());
    moe_group_assignments_large_kernel<<<1, 512, 0, stream>>>(
        scratch.topk_ids, tokens, scratch.expert_counts, scratch.expert_offsets,
        scratch.sorted_pairs, scratch.active_experts, scratch.num_active, chunk_size, chunk_descs,
        num_chunks);
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_moe_router_fused(const Tensor& x, const Tensor& router_weight,
                               const Tensor& router_bias_f32, float route_scale,
                               Inkling2MoeScratch& scratch, cudaStream_t stream,
                               std::int32_t prep_mode) {
    const int k      = x.ne[0];
    const int tokens = x.ne[1];
    const int n      = router_weight.ne[1];
    if (scratch.router_done != nullptr && k == kHidden && n == kNumExperts &&
        x.dtype == DType::BF16 && router_weight.dtype == DType::BF16 &&
        tokens >= 1 && tokens <= 8) {
        const auto* xp = static_cast<const __nv_bfloat16*>(x.data);
        const auto* wp = static_cast<const __nv_bfloat16*>(router_weight.data);
        const auto* bp = static_cast<const float*>(router_bias_f32.data);
        half* x_staged = nullptr;
        const int pm   = (prep_mode == 1 || prep_mode == 2) ? prep_mode : 0;
        if (pm != 0) {
            int dev = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            x_staged = get_moe_x_scratch(dev, static_cast<std::size_t>(tokens) * kHidden);
        }
        // T == 1 ultra-fast 4-warp Bitonic Top-8 path (uses accum_f32[0..255], unused by T==1 MoE!)
        if (tokens == 1 && scratch.accum_f32 != nullptr) {
            float* scores_buf = scratch.accum_f32;
            float* raws_buf   = scratch.accum_f32 + kNumExperts;
            if (pm == 1) {
                moe_router_t1_bitonic_288t_kernel<1><<<64, 288, 0, stream>>>(
                    xp, wp, bp, route_scale, scratch.router_logits, scores_buf, raws_buf,
                    scratch.topk_ids, scratch.topk_weights, scratch.router_done, x_staged);
            } else if (pm == 2) {
                moe_router_t1_bitonic_288t_kernel<2><<<64, 288, 0, stream>>>(
                    xp, wp, bp, route_scale, scratch.router_logits, scores_buf, raws_buf,
                    scratch.topk_ids, scratch.topk_weights, scratch.router_done, x_staged);
            } else {
                moe_router_t1_bitonic_288t_kernel<0><<<64, 288, 0, stream>>>(
                    xp, wp, bp, route_scale, scratch.router_logits, scores_buf, raws_buf,
                    scratch.topk_ids, scratch.topk_weights, scratch.router_done, nullptr);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        // T in [2..8]: 128-CTA 1-row/CTA GEMV + 2-token-parallel 8-warp Bitonic Top-8 + Bitmask Grouping!
        if (tokens >= 2 && scratch.intermediate_bf16 != nullptr) {
            float* scores_buf          = reinterpret_cast<float*>(scratch.intermediate_bf16);
            float* raws_buf            = scores_buf + static_cast<std::int64_t>(tokens) * kNumExperts;
            std::uint32_t* chunk_descs = nullptr;
            std::int32_t* num_chunks   = nullptr;
            if (tokens >= 5) {
                int dev = 0;
                CUDA_CHECK(cudaGetDevice(&dev));
                auto& csc   = get_moe_chunk_scratch(dev, 128);
                chunk_descs = csc.descs;
                num_chunks  = csc.num_chunks;
            }
            auto launch = [&]<int ActiveT>() {
                if (pm == 1) {
                    moe_router_fused_kernel<ActiveT, 1><<<128, 288, 0, stream>>>(
                        xp, wp, bp, route_scale, scratch.router_logits, scores_buf, raws_buf,
                        scratch.topk_ids, scratch.topk_weights, scratch.expert_counts,
                        scratch.expert_offsets, scratch.sorted_pairs, scratch.active_experts,
                        scratch.num_active, scratch.router_done, x_staged, scratch.accum_f32,
                        chunk_descs, num_chunks);
                } else if (pm == 2) {
                    moe_router_fused_kernel<ActiveT, 2><<<128, 288, 0, stream>>>(
                        xp, wp, bp, route_scale, scratch.router_logits, scores_buf, raws_buf,
                        scratch.topk_ids, scratch.topk_weights, scratch.expert_counts,
                        scratch.expert_offsets, scratch.sorted_pairs, scratch.active_experts,
                        scratch.num_active, scratch.router_done, x_staged, scratch.accum_f32,
                        chunk_descs, num_chunks);
                } else {
                    moe_router_fused_kernel<ActiveT, 0><<<128, 288, 0, stream>>>(
                        xp, wp, bp, route_scale, scratch.router_logits, scores_buf, raws_buf,
                        scratch.topk_ids, scratch.topk_weights, scratch.expert_counts,
                        scratch.expert_offsets, scratch.sorted_pairs, scratch.active_experts,
                        scratch.num_active, scratch.router_done, nullptr, nullptr, chunk_descs,
                        num_chunks);
                }
            };
            switch (tokens) {
            case 2: launch.template operator()<2>(); break;
            case 3: launch.template operator()<3>(); break;
            case 4: launch.template operator()<4>(); break;
            case 5: launch.template operator()<5>(); break;
            case 6: launch.template operator()<6>(); break;
            case 7: launch.template operator()<7>(); break;
            case 8: launch.template operator()<8>(); break;
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    Tensor rlog(scratch.router_logits, DType::FP32, {n, tokens});
    inkling2_bf16_linear(x, router_weight, rlog, stream);
    inkling2_moe_route(rlog, router_bias_f32, route_scale, scratch, tokens, stream);
}

void inkling2_attn_res_moe_router_fused(const void* const* source_ptrs, std::int32_t num_sources,
                                        const Tensor& query_f32, const Tensor& mlp_norm_w,
                                        const Tensor& router_weight, const Tensor& router_bias_f32,
                                        float route_scale, float eps, Tensor& mlp_out,
                                        Inkling2MoeScratch& scratch, cudaStream_t stream,
                                        std::int32_t prep_mode) {
    const int hidden = mlp_out.ne[0];
    const int tokens = mlp_out.ne[1];
    if (tokens == 1 && hidden == kHidden && num_sources >= 1 && num_sources <= 5 &&
        router_weight.ne[1] == kNumExperts && scratch.router_done != nullptr &&
        scratch.accum_f32 != nullptr) {
        MoeAttnResSources sa{};
        for (int s = 0; s < num_sources; ++s) {
            sa.sources[s] = static_cast<const __nv_bfloat16*>(source_ptrs[s]);
        }
        const auto* qp = static_cast<const float*>(query_f32.data);
        const auto* np = static_cast<const __nv_bfloat16*>(mlp_norm_w.data);
        const auto* wp = static_cast<const __nv_bfloat16*>(router_weight.data);
        const auto* bp = static_cast<const float*>(router_bias_f32.data);
        auto* mo       = static_cast<__nv_bfloat16*>(mlp_out.data);
        float* sc_buf  = scratch.accum_f32;
        float* rw_buf  = scratch.accum_f32 + kNumExperts;
        const int pm   = (prep_mode == 1 || prep_mode == 2) ? prep_mode : 0;
        half* x_staged = nullptr;
        if (pm != 0) {
            int dev = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            x_staged = get_moe_x_scratch(dev, kHidden);
        }
        auto launch = [&]<int S>() {
            if (pm == 1) {
                attn_res_moe_router_t1_kernel<S, 1><<<64, 288, 0, stream>>>(
                    sa, qp, np, wp, bp, route_scale, eps, mo, scratch.router_logits, sc_buf, rw_buf,
                    scratch.topk_ids, scratch.topk_weights, scratch.router_done, x_staged);
            } else if (pm == 2) {
                attn_res_moe_router_t1_kernel<S, 2><<<64, 288, 0, stream>>>(
                    sa, qp, np, wp, bp, route_scale, eps, mo, scratch.router_logits, sc_buf, rw_buf,
                    scratch.topk_ids, scratch.topk_weights, scratch.router_done, x_staged);
            } else {
                attn_res_moe_router_t1_kernel<S, 0><<<64, 288, 0, stream>>>(
                    sa, qp, np, wp, bp, route_scale, eps, mo, scratch.router_logits, sc_buf, rw_buf,
                    scratch.topk_ids, scratch.topk_weights, scratch.router_done, nullptr);
            }
        };
        switch (num_sources) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int pm = (prep_mode == 1 || prep_mode == 2) ? prep_mode : 0;
    if (tokens >= 2 && tokens <= 8 && hidden == kHidden && num_sources >= 1 && num_sources <= 5 &&
        router_weight.ne[1] == kNumExperts && scratch.router_done != nullptr &&
        scratch.intermediate_bf16 != nullptr) {
        MoeAttnResSources sa{};
        for (int s = 0; s < num_sources; ++s) {
            sa.sources[s] = static_cast<const __nv_bfloat16*>(source_ptrs[s]);
        }
        const auto* qp = static_cast<const float*>(query_f32.data);
        const auto* np = static_cast<const __nv_bfloat16*>(mlp_norm_w.data);
        auto* mo       = static_cast<__nv_bfloat16*>(mlp_out.data);
        half* x_staged = nullptr;
        if (pm != 0) {
            int dev = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            x_staged = get_moe_x_scratch(dev, static_cast<std::size_t>(tokens) * kHidden);
        }
        auto launch_prep = [&]<int S>() {
            if (pm == 1) {
                attn_res_mlp_norm_prep_small_t_kernel<S, 1><<<tokens, 288, 0, stream>>>(
                    sa, qp, np, eps, mo, x_staged, scratch.accum_f32);
            } else if (pm == 2) {
                attn_res_mlp_norm_prep_small_t_kernel<S, 2><<<tokens, 288, 0, stream>>>(
                    sa, qp, np, eps, mo, x_staged, scratch.accum_f32);
            } else {
                attn_res_mlp_norm_prep_small_t_kernel<S, 0><<<tokens, 288, 0, stream>>>(
                    sa, qp, np, eps, mo, nullptr, nullptr);
            }
        };
        switch (num_sources) {
        case 1: launch_prep.template operator()<1>(); break;
        case 2: launch_prep.template operator()<2>(); break;
        case 3: launch_prep.template operator()<3>(); break;
        case 4: launch_prep.template operator()<4>(); break;
        case 5: launch_prep.template operator()<5>(); break;
        }
        CUDA_CHECK(cudaGetLastError());
        inkling2_moe_router_fused(mlp_out, router_weight, router_bias_f32, route_scale, scratch,
                                  stream, /*prep_mode=*/0);
        return;
    }

    const void* nw[1] = {mlp_norm_w.data};
    void* outs[1]     = {mlp_out.data};
    inkling2_attn_res_mix(source_ptrs, num_sources, query_f32, nw, outs, 1, hidden, tokens, eps,
                          stream);
    inkling2_moe_router_fused(mlp_out, router_weight, router_bias_f32, route_scale, scratch, stream,
                              prep_mode);
}

void inkling2_attn_res_loop_ctrl_moe_router_fused(
    const void* const* source_ptrs, std::int32_t num_sources, const Tensor& query_f32,
    const Tensor& msg, const Tensor& down_w, const Tensor& gain_forget_w,
    const Tensor& mlp_norm_w, const Tensor& router_weight, const Tensor& router_bias_f32,
    float route_scale, float eps, Tensor& scratch_cur, Tensor& scratch_z, Tensor& scratch_h,
    Tensor& scratch_gf, std::int32_t* ctrl_done, Tensor& mlp_out, Inkling2MoeScratch& scratch,
    cudaStream_t stream, std::int32_t prep_mode) {
    const int hidden = mlp_out.ne[0];
    const int tokens = mlp_out.ne[1];
    if (tokens == 1 && hidden == kHidden && num_sources >= 1 && num_sources <= 5 &&
        down_w.ne[1] == 64 && router_weight.ne[1] == kNumExperts && ctrl_done != nullptr &&
        scratch.router_done != nullptr && scratch.accum_f32 != nullptr &&
        scratch_gf.bytes() >= 4864 && get_moe_device_sm_count() >= 64) {
        MoeAttnResSources sa{};
        for (int s = 0; s < num_sources; ++s) {
            sa.sources[s] = static_cast<const __nv_bfloat16*>(source_ptrs[s]);
        }
        const auto* qp = static_cast<const float*>(query_f32.data);
        const auto* mp = static_cast<const __nv_bfloat16*>(msg.data);
        const auto* dp = static_cast<const __nv_bfloat16*>(down_w.data);
        const auto* gp = static_cast<const __nv_bfloat16*>(gain_forget_w.data);
        const auto* np = static_cast<const __nv_bfloat16*>(mlp_norm_w.data);
        const auto* wp = static_cast<const __nv_bfloat16*>(router_weight.data);
        const auto* bp = static_cast<const float*>(router_bias_f32.data);
        auto* cb       = static_cast<__nv_bfloat16*>(scratch_cur.data);
        auto* hb       = static_cast<__nv_bfloat16*>(scratch_h.data);
        auto* yb       = static_cast<__nv_bfloat16*>(scratch_gf.data);
        auto* psq      = reinterpret_cast<float*>(static_cast<char*>(scratch_gf.data) + 4608);
        auto* mo       = static_cast<__nv_bfloat16*>(mlp_out.data);
        auto* bar      = reinterpret_cast<unsigned int*>(ctrl_done);
        float* sc_buf  = scratch.accum_f32;
        float* rw_buf  = scratch.accum_f32 + kNumExperts;
        const int pm   = (prep_mode == 1 || prep_mode == 2) ? prep_mode : 0;
        half* x_staged = nullptr;
        if (pm != 0) {
            int dev = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            x_staged = get_moe_x_scratch(dev, kHidden);
        }
        auto launch = [&]<int S>() {
            if (pm == 1) {
                attn_res_loop_ctrl_moe_router_t1_kernel<S, 1><<<64, 288, 0, stream>>>(
                    sa, qp, mp, dp, gp, np, wp, bp, route_scale, eps, cb, hb, yb, psq, mo, bar,
                    scratch.router_logits, sc_buf, rw_buf, scratch.topk_ids, scratch.topk_weights,
                    scratch.router_done, x_staged);
            } else if (pm == 2) {
                attn_res_loop_ctrl_moe_router_t1_kernel<S, 2><<<64, 288, 0, stream>>>(
                    sa, qp, mp, dp, gp, np, wp, bp, route_scale, eps, cb, hb, yb, psq, mo, bar,
                    scratch.router_logits, sc_buf, rw_buf, scratch.topk_ids, scratch.topk_weights,
                    scratch.router_done, x_staged);
            } else {
                attn_res_loop_ctrl_moe_router_t1_kernel<S, 0><<<64, 288, 0, stream>>>(
                    sa, qp, mp, dp, gp, np, wp, bp, route_scale, eps, cb, hb, yb, psq, mo, bar,
                    scratch.router_logits, sc_buf, rw_buf, scratch.topk_ids, scratch.topk_weights,
                    scratch.router_done, nullptr);
            }
        };
        switch (num_sources) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // For T >= 2, 1-pass 4-barrier mix_and_prep + single-launch 64x288 loop_control + 128-CTA
    // 0-spin Bitonic router avoids redundant AttnRes reads and saturates all 80 SMs under 150 W!
    inkling2_attn_res_mix_and_prep(source_ptrs, num_sources, query_f32, msg, scratch_cur, scratch_z,
                                   eps, stream);
    inkling2_loop_control(scratch_cur, msg, down_w, gain_forget_w, &mlp_norm_w, scratch_z,
                          scratch_h, scratch_gf, mlp_out, eps, stream, /*skip_prep=*/true,
                          ctrl_done);
    inkling2_moe_router_fused(mlp_out, router_weight, router_bias_f32, route_scale, scratch, stream,
                              prep_mode);
}

bool inkling2_can_fuse_tp2_ar_sconv_t1_moe(int device) {
    int prev = 0;
    CUDA_CHECK(cudaGetDevice(&prev));
    if (prev != device) { CUDA_CHECK(cudaSetDevice(device)); }
    int sms       = 0;
    int bpm_nvfp4 = 0;
    int bpm_mxfp8 = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bpm_nvfp4, moe_nvfp4_t1_w2_kernel<true>, 256, 0));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bpm_mxfp8, moe_mxfp8_t1_w2_kernel<true>, 256, 0));
    if (prev != device) { CUDA_CHECK(cudaSetDevice(prev)); }
    return (bpm_nvfp4 * sms) >= detail::kTp2FusedPacks &&
           (bpm_mxfp8 * sms) >= detail::kTp2FusedPacks;
}

void ensure_w13_carveout_50(int device, cudaStream_t stream) {
    static std::uint32_t configured_mask = 0;
    const std::uint32_t bit              = 1u << (device & 31);
    if ((configured_mask & bit) != 0) { return; }
    if (stream != nullptr) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
            return;
        }
    }
    // 50% carveout = 64 KB SMEM / 64 KB L1 on Volta SM70 (3 blks/SM for MaxM=4, 4 blks/SM for MaxM=3!)
    (void)cudaFuncSetAttribute(moe_nvfp4_grouped_w13_coalesced_kernel<3, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    (void)cudaFuncSetAttribute(moe_nvfp4_grouped_w13_coalesced_kernel<4, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    (void)cudaFuncSetAttribute(moe_nvfp4_grouped_w13_coalesced_kernel<4, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    (void)cudaFuncSetAttribute(moe_mxfp8_grouped_w13_coalesced_kernel<3, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    (void)cudaFuncSetAttribute(moe_mxfp8_grouped_w13_coalesced_kernel<4, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    (void)cudaFuncSetAttribute(moe_mxfp8_grouped_w13_coalesced_kernel<4, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    // Max-L1 carveout (96 KB L1 / 32 KB SMEM) for Zero-Atomic Small-T MXFP8 w2 kernels (1.15 KB SMEM/CTA)
    (void)cudaFuncSetAttribute(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<2, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<3, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<4, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<2, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<3, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<4, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaGetLastError();
    configured_mask |= bit;
}

bool inkling2_can_fuse_tp2_ar_sconv_small_t_moe(int device) {
    int prev = 0;
    CUDA_CHECK(cudaGetDevice(&prev));
    if (prev != device) { CUDA_CHECK(cudaSetDevice(device)); }
    ensure_w13_carveout_50(device, nullptr);
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    auto check_fn = [&](const void* fn, int threads, int min_resident) -> bool {
        int bpm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpm, fn, threads, 0));
        return (bpm * sms) >= min_resident;
    };
    const bool ok =
        check_fn(reinterpret_cast<const void*>(moe_nvfp4_grouped_w2_tp2_ar_sconv_kernel<2, false>), 128, 32) &&
        check_fn(reinterpret_cast<const void*>(moe_nvfp4_grouped_w2_tp2_ar_sconv_kernel<3, false>), 128, 32) &&
        check_fn(reinterpret_cast<const void*>(moe_nvfp4_grouped_w2_tp2_ar_sconv_kernel<4, false>), 128, 32) &&
        check_fn(reinterpret_cast<const void*>(moe_nvfp4_grouped_w2_tp2_ar_sconv_kernel<2, true>), 128, 32) &&
        check_fn(reinterpret_cast<const void*>(moe_nvfp4_grouped_w2_tp2_ar_sconv_kernel<3, true>), 128, 32) &&
        check_fn(reinterpret_cast<const void*>(moe_nvfp4_grouped_w2_tp2_ar_sconv_kernel<4, true>), 128, 32) &&
        check_fn(reinterpret_cast<const void*>(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<2, false>), 256, detail::kTp2FusedPacks) &&
        check_fn(reinterpret_cast<const void*>(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<3, false>), 256, detail::kTp2FusedPacks) &&
        check_fn(reinterpret_cast<const void*>(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<4, false>), 256, detail::kTp2FusedPacks) &&
        check_fn(reinterpret_cast<const void*>(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<2, true>), 256, detail::kTp2FusedPacks) &&
        check_fn(reinterpret_cast<const void*>(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<3, true>), 256, detail::kTp2FusedPacks) &&
        check_fn(reinterpret_cast<const void*>(moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<4, true>), 256, detail::kTp2FusedPacks);
    if (prev != device) { CUDA_CHECK(cudaSetDevice(prev)); }
    return ok;
}

void inkling2_moe_nvfp4_forward(const Tensor& x, const void* w13_codes, const void* w13_scales,
                                const float* w13_amax, const float* w13_denom,
                                const void* w2_codes, const void* w2_scales,
                                const float* w2_amax, const float* w2_denom,
                                std::int32_t num_slabs, float gate_cap, float up_cap,
                                Inkling2MoeScratch& scratch, Tensor& out, cudaStream_t stream,
                                bool skip_prep, bool skip_cast_out,
                                const Inkling2Tp2ArSconvArgs* fused_ar) {
    const int tokens = x.ne[1];
    if (tokens == 1) {
        const int inter_local = num_slabs * kInterPerSlab;
        if (skip_prep) {
            int dev = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            const half* x_staged  = get_moe_x_scratch(dev, kHidden);
            const int total_pairs = kTopK * inter_local;
            const int pgrid       = std::min(640, total_pairs / 8);
            moe_nvfp4_t1_w13_l1_persist_kernel<<<pgrid, 64, 0, stream>>>(
                reinterpret_cast<const uint4*>(x_staged),
                static_cast<const std::uint8_t*>(w13_codes),
                static_cast<const std::uint8_t*>(w13_scales), w13_amax, w13_denom, scratch.topk_ids,
                scratch.topk_weights, num_slabs, gate_cap, up_cap,
                static_cast<half*>(scratch.intermediate_bf16));
        } else {
            const dim3 g1(inter_local / 16, kTopK);
            moe_nvfp4_t1_w13_bf16_kernel<<<g1, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const std::uint8_t*>(w13_codes),
                static_cast<const std::uint8_t*>(w13_scales), w13_amax, w13_denom, scratch.topk_ids,
                scratch.topk_weights, num_slabs, gate_cap, up_cap,
                static_cast<half*>(scratch.intermediate_bf16));
        }
        CUDA_CHECK(cudaGetLastError());

        if (fused_ar != nullptr) {
            moe_nvfp4_t1_w2_kernel<true><<<kHidden / 8, 256, 0, stream>>>(
                static_cast<const half*>(scratch.intermediate_bf16),
                static_cast<const std::uint8_t*>(w2_codes),
                static_cast<const std::uint8_t*>(w2_scales), w2_amax, w2_denom, scratch.topk_ids,
                num_slabs, static_cast<__nv_bfloat16*>(out.data), fused_ar->pkt_local,
                fused_ar->pkt_peer, static_cast<const __nv_bfloat16*>(fused_ar->sconv_weight),
                fused_ar->state_pool, fused_ar->lane_ids, fused_ar->lane_stride,
                static_cast<const __nv_bfloat16*>(fused_ar->residual_add));
        } else {
            moe_nvfp4_t1_w2_kernel<false><<<kHidden / 8, 256, 0, stream>>>(
                static_cast<const half*>(scratch.intermediate_bf16),
                static_cast<const std::uint8_t*>(w2_codes),
                static_cast<const std::uint8_t*>(w2_scales), w2_amax, w2_denom, scratch.topk_ids,
                num_slabs, static_cast<__nv_bfloat16*>(out.data), nullptr, nullptr, nullptr,
                nullptr, nullptr, 0, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    half* x_staged = get_moe_x_scratch(dev, static_cast<std::size_t>(tokens) * kHidden);
    if (!skip_prep) {
        prestage_x_fp16_kernel<true><<<tokens, 288, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), x_staged, tokens);
        CUDA_CHECK(cudaGetLastError());
    }

    const int max_active        = std::min(kNumExperts, tokens * kTopK);
    const std::size_t out_elems = static_cast<std::size_t>(tokens) * kHidden;

    if (tokens < kMoeQpnMinTokens) {
        ensure_w13_carveout_50(dev, stream);
        const bool use_chunks = (tokens >= 5);
        if (use_chunks) {
            const int max_ch = moe_max_chunks_for_tokens(tokens, 4);
            auto& csc        = get_moe_chunk_scratch(dev, static_cast<std::size_t>(max_ch));
            const dim3 g1(num_slabs * (kInterPerSlab / 16), max_ch);
            moe_nvfp4_grouped_w13_coalesced_kernel<4, true><<<g1, 128, 0, stream>>>(
                x_staged, static_cast<const std::uint8_t*>(w13_codes),
                static_cast<const std::uint8_t*>(w13_scales), w13_amax, w13_denom, nullptr,
                nullptr, nullptr, csc.descs, csc.num_chunks, scratch.sorted_pairs,
                scratch.topk_weights, num_slabs, gate_cap, up_cap,
                static_cast<half*>(scratch.intermediate_bf16));
            CUDA_CHECK(cudaGetLastError());

            if (!skip_prep) {
                CUDA_CHECK(cudaMemsetAsync(scratch.accum_f32, 0, out_elems * sizeof(float), stream));
            }
            const dim3 g2(num_slabs * (kHidden / 128), max_ch);
            moe_nvfp4_grouped_w2_coalesced_kernel<true><<<g2, 128, 0, stream>>>(
                static_cast<const half*>(scratch.intermediate_bf16),
                static_cast<const std::uint8_t*>(w2_codes),
                static_cast<const std::uint8_t*>(w2_scales), w2_amax, w2_denom, nullptr, nullptr,
                nullptr, csc.descs, csc.num_chunks, scratch.sorted_pairs, num_slabs,
                scratch.accum_f32);
            CUDA_CHECK(cudaGetLastError());
        } else {
            const dim3 g1(num_slabs * (kInterPerSlab / 16), max_active);
            if (tokens == 2) {
                moe_nvfp4_grouped_w13_coalesced_kernel<2, false><<<g1, 128, 0, stream>>>(
                    x_staged, static_cast<const std::uint8_t*>(w13_codes),
                    static_cast<const std::uint8_t*>(w13_scales), w13_amax, w13_denom,
                    scratch.active_experts, scratch.num_active, scratch.expert_offsets, nullptr,
                    nullptr, scratch.sorted_pairs, scratch.topk_weights, num_slabs, gate_cap,
                    up_cap, static_cast<half*>(scratch.intermediate_bf16));
            } else if (tokens == 3) {
                moe_nvfp4_grouped_w13_coalesced_kernel<3, false><<<g1, 128, 0, stream>>>(
                    x_staged, static_cast<const std::uint8_t*>(w13_codes),
                    static_cast<const std::uint8_t*>(w13_scales), w13_amax, w13_denom,
                    scratch.active_experts, scratch.num_active, scratch.expert_offsets, nullptr,
                    nullptr, scratch.sorted_pairs, scratch.topk_weights, num_slabs, gate_cap,
                    up_cap, static_cast<half*>(scratch.intermediate_bf16));
            } else {
                moe_nvfp4_grouped_w13_coalesced_kernel<4, false><<<g1, 128, 0, stream>>>(
                    x_staged, static_cast<const std::uint8_t*>(w13_codes),
                    static_cast<const std::uint8_t*>(w13_scales), w13_amax, w13_denom,
                    scratch.active_experts, scratch.num_active, scratch.expert_offsets, nullptr,
                    nullptr, scratch.sorted_pairs, scratch.topk_weights, num_slabs, gate_cap,
                    up_cap, static_cast<half*>(scratch.intermediate_bf16));
            }
            CUDA_CHECK(cudaGetLastError());

            if (fused_ar != nullptr && num_slabs == 1 && tokens <= detail::kTp2FusedMaxT) {
                const bool is_ver  = (fused_ar->verify_pool != nullptr);
                const int max_vlen = fused_ar->max_verify_len ? fused_ar->max_verify_len : tokens;
                const auto* w2c    = static_cast<const std::uint8_t*>(w2_codes);
                const auto* w2s    = static_cast<const std::uint8_t*>(w2_scales);
                const auto* scw    = static_cast<const __nv_bfloat16*>(fused_ar->sconv_weight);
                auto* op           = static_cast<__nv_bfloat16*>(out.data);
                const auto* rp     = static_cast<const __nv_bfloat16*>(fused_ar->residual_add);
                if (!skip_prep) {
                    CUDA_CHECK(cudaMemsetAsync(scratch.accum_f32, 0, out_elems * sizeof(float), stream));
                }
                const auto* ih = static_cast<const half*>(scratch.intermediate_bf16);
                const dim3 g2(kHidden / 128, max_active);
                auto launch_w2 = [&]<bool IsVerify>() {
                    switch (tokens) {
                    case 2:
                        moe_nvfp4_grouped_w2_tp2_ar_sconv_kernel<2, IsVerify><<<g2, 128, 0, stream>>>(
                            ih, w2c, w2s, w2_amax, w2_denom, scratch.active_experts, scratch.num_active,
                            scratch.expert_offsets, scratch.sorted_pairs, scratch.accum_f32,
                            fused_ar->pkt_local, fused_ar->pkt_peer, scw, fused_ar->state_pool,
                            fused_ar->verify_pool, fused_ar->lane_ids, fused_ar->lane_stride, max_vlen,
                            op, rp);
                        break;
                    case 3:
                        moe_nvfp4_grouped_w2_tp2_ar_sconv_kernel<3, IsVerify><<<g2, 128, 0, stream>>>(
                            ih, w2c, w2s, w2_amax, w2_denom, scratch.active_experts, scratch.num_active,
                            scratch.expert_offsets, scratch.sorted_pairs, scratch.accum_f32,
                            fused_ar->pkt_local, fused_ar->pkt_peer, scw, fused_ar->state_pool,
                            fused_ar->verify_pool, fused_ar->lane_ids, fused_ar->lane_stride, max_vlen,
                            op, rp);
                        break;
                    case 4:
                        moe_nvfp4_grouped_w2_tp2_ar_sconv_kernel<4, IsVerify><<<g2, 128, 0, stream>>>(
                            ih, w2c, w2s, w2_amax, w2_denom, scratch.active_experts, scratch.num_active,
                            scratch.expert_offsets, scratch.sorted_pairs, scratch.accum_f32,
                            fused_ar->pkt_local, fused_ar->pkt_peer, scw, fused_ar->state_pool,
                            fused_ar->verify_pool, fused_ar->lane_ids, fused_ar->lane_stride, max_vlen,
                            op, rp);
                        break;
                    }
                };
                if (is_ver) { launch_w2.template operator()<true>(); }
                else { launch_w2.template operator()<false>(); }
                CUDA_CHECK(cudaGetLastError());
                return;
            }

            if (!skip_prep) {
                CUDA_CHECK(cudaMemsetAsync(scratch.accum_f32, 0, out_elems * sizeof(float), stream));
            }
            const dim3 g2(num_slabs * (kHidden / 128), max_active);
            moe_nvfp4_grouped_w2_coalesced_kernel<false><<<g2, 128, 0, stream>>>(
                static_cast<const half*>(scratch.intermediate_bf16),
                static_cast<const std::uint8_t*>(w2_codes),
                static_cast<const std::uint8_t*>(w2_scales), w2_amax, w2_denom,
                scratch.active_experts, scratch.num_active, scratch.expert_offsets, nullptr,
                nullptr, scratch.sorted_pairs, num_slabs, scratch.accum_f32);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        const int max_ch = moe_max_chunks_for_tokens(tokens, 64);
        auto& csc        = get_moe_chunk_scratch(dev, static_cast<std::size_t>(max_ch));
        const dim3 g1(num_slabs * (kW13RowsSlab / 128), max_ch);
        moe_nvfp4_grouped_w13_qpn_kernel<<<g1, 128, 0, stream>>>(
            x_staged, static_cast<const std::uint8_t*>(w13_codes),
            static_cast<const std::uint8_t*>(w13_scales), w13_amax, w13_denom, csc.descs,
            csc.num_chunks, scratch.sorted_pairs, scratch.topk_weights, num_slabs, gate_cap,
            up_cap, static_cast<half*>(scratch.intermediate_bf16));
        CUDA_CHECK(cudaGetLastError());

        if (!skip_prep) {
            CUDA_CHECK(cudaMemsetAsync(scratch.accum_f32, 0, out_elems * sizeof(float), stream));
        }

        const dim3 g2(num_slabs * (kHidden / 128), max_ch);
        moe_nvfp4_grouped_w2_qpn_kernel<<<g2, 128, 0, stream>>>(
            static_cast<const half*>(scratch.intermediate_bf16),
            static_cast<const std::uint8_t*>(w2_codes),
            static_cast<const std::uint8_t*>(w2_scales), w2_amax, w2_denom, csc.descs,
            csc.num_chunks, scratch.sorted_pairs, num_slabs, scratch.accum_f32);
        CUDA_CHECK(cudaGetLastError());
    }

    if (!skip_cast_out) {
        const std::size_t n4 = out_elems / 4;
        cast_f32_to_bf16_vec4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
            scratch.accum_f32, static_cast<__nv_bfloat16*>(out.data), n4);
        CUDA_CHECK(cudaGetLastError());
    }
}

void inkling2_moe_mxfp8_forward(const Tensor& x, const void* w13_codes, const void* w13_scales,
                                const void* w2_codes, const void* w2_scales,
                                std::int32_t num_slabs, float gate_cap, float up_cap,
                                Inkling2MoeScratch& scratch, Tensor& out, cudaStream_t stream,
                                bool skip_prep, bool skip_cast_out,
                                const Inkling2Tp2ArSconvArgs* fused_ar) {
    const int tokens = x.ne[1];
    if (tokens == 1) {
        const int inter_local = num_slabs * kInterPerSlab;
        const dim3 g1(inter_local / 16, kTopK);
        if (skip_prep) {
            int dev = 0;
            CUDA_CHECK(cudaGetDevice(&dev));
            const half* x_fp16 = get_moe_x_scratch(dev, kHidden);
            moe_mxfp8_t1_w13_kernel<true><<<g1, 128, 0, stream>>>(
                x_fp16, static_cast<const std::uint8_t*>(w13_codes),
                static_cast<const std::uint8_t*>(w13_scales), scratch.topk_ids, scratch.topk_weights,
                num_slabs, gate_cap, up_cap, static_cast<half*>(scratch.intermediate_bf16));
        } else {
            moe_mxfp8_t1_w13_kernel<false><<<g1, 128, 0, stream>>>(
                x.data, static_cast<const std::uint8_t*>(w13_codes),
                static_cast<const std::uint8_t*>(w13_scales), scratch.topk_ids, scratch.topk_weights,
                num_slabs, gate_cap, up_cap, static_cast<half*>(scratch.intermediate_bf16));
        }
        CUDA_CHECK(cudaGetLastError());

        if (fused_ar != nullptr) {
            moe_mxfp8_t1_w2_kernel<true><<<kHidden / 8, 256, 0, stream>>>(
                static_cast<const half*>(scratch.intermediate_bf16),
                static_cast<const std::uint8_t*>(w2_codes),
                static_cast<const std::uint8_t*>(w2_scales), scratch.topk_ids, num_slabs,
                static_cast<__nv_bfloat16*>(out.data), fused_ar->pkt_local, fused_ar->pkt_peer,
                static_cast<const __nv_bfloat16*>(fused_ar->sconv_weight), fused_ar->state_pool,
                fused_ar->lane_ids, fused_ar->lane_stride,
                static_cast<const __nv_bfloat16*>(fused_ar->residual_add));
        } else {
            moe_mxfp8_t1_w2_kernel<false><<<kHidden / 8, 256, 0, stream>>>(
                static_cast<const half*>(scratch.intermediate_bf16),
                static_cast<const std::uint8_t*>(w2_codes),
                static_cast<const std::uint8_t*>(w2_scales), scratch.topk_ids, num_slabs,
                static_cast<__nv_bfloat16*>(out.data), nullptr, nullptr, nullptr, nullptr, nullptr,
                0, nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    half* x_fp16 = get_moe_x_scratch(dev, static_cast<std::size_t>(tokens) * kHidden);
    if (!skip_prep) {
        prestage_x_fp16_kernel<false><<<tokens, 288, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), x_fp16, tokens);
        CUDA_CHECK(cudaGetLastError());
    }

    const int max_active        = std::min(kNumExperts, tokens * kTopK);
    const std::size_t out_elems = static_cast<std::size_t>(tokens) * kHidden;

    if (tokens < kMoeQpnMinTokens) {
        ensure_w13_carveout_50(dev, stream);
        const bool use_chunks = (tokens >= 5);
        if (use_chunks) {
            const int max_ch = moe_max_chunks_for_tokens(tokens, 4);
            auto& csc        = get_moe_chunk_scratch(dev, static_cast<std::size_t>(max_ch));
            const dim3 g1(num_slabs * (kInterPerSlab / 16), max_ch);
            moe_mxfp8_grouped_w13_coalesced_kernel<4, true><<<g1, 128, 0, stream>>>(
                x_fp16, static_cast<const std::uint8_t*>(w13_codes),
                static_cast<const std::uint8_t*>(w13_scales), nullptr, nullptr, nullptr, csc.descs,
                csc.num_chunks, scratch.sorted_pairs, scratch.topk_weights, num_slabs, gate_cap,
                up_cap, static_cast<half*>(scratch.intermediate_bf16));
            CUDA_CHECK(cudaGetLastError());

            if (!skip_prep) {
                CUDA_CHECK(cudaMemsetAsync(scratch.accum_f32, 0, out_elems * sizeof(float), stream));
            }
            const dim3 g2(num_slabs * (kHidden / 128), max_ch);
            moe_mxfp8_grouped_w2_coalesced_kernel<true><<<g2, 128, 0, stream>>>(
                static_cast<const half*>(scratch.intermediate_bf16),
                static_cast<const std::uint8_t*>(w2_codes),
                static_cast<const std::uint8_t*>(w2_scales), nullptr, nullptr, nullptr, csc.descs,
                csc.num_chunks, scratch.sorted_pairs, num_slabs, scratch.accum_f32);
            CUDA_CHECK(cudaGetLastError());
        } else {
            const dim3 g1(num_slabs * (kInterPerSlab / 16), max_active);
            if (tokens == 2) {
                moe_mxfp8_grouped_w13_coalesced_kernel<2, false><<<g1, 128, 0, stream>>>(
                    x_fp16, static_cast<const std::uint8_t*>(w13_codes),
                    static_cast<const std::uint8_t*>(w13_scales), scratch.active_experts,
                    scratch.num_active, scratch.expert_offsets, nullptr, nullptr,
                    scratch.sorted_pairs, scratch.topk_weights, num_slabs, gate_cap, up_cap,
                    static_cast<half*>(scratch.intermediate_bf16));
            } else if (tokens == 3) {
                moe_mxfp8_grouped_w13_coalesced_kernel<3, false><<<g1, 128, 0, stream>>>(
                    x_fp16, static_cast<const std::uint8_t*>(w13_codes),
                    static_cast<const std::uint8_t*>(w13_scales), scratch.active_experts,
                    scratch.num_active, scratch.expert_offsets, nullptr, nullptr,
                    scratch.sorted_pairs, scratch.topk_weights, num_slabs, gate_cap, up_cap,
                    static_cast<half*>(scratch.intermediate_bf16));
            } else {
                moe_mxfp8_grouped_w13_coalesced_kernel<4, false><<<g1, 128, 0, stream>>>(
                    x_fp16, static_cast<const std::uint8_t*>(w13_codes),
                    static_cast<const std::uint8_t*>(w13_scales), scratch.active_experts,
                    scratch.num_active, scratch.expert_offsets, nullptr, nullptr,
                    scratch.sorted_pairs, scratch.topk_weights, num_slabs, gate_cap, up_cap,
                    static_cast<half*>(scratch.intermediate_bf16));
            }
            CUDA_CHECK(cudaGetLastError());

            if (fused_ar != nullptr && num_slabs == 1 && tokens <= detail::kTp2FusedMaxT) {
                const bool is_ver  = (fused_ar->verify_pool != nullptr);
                const int max_vlen = fused_ar->max_verify_len ? fused_ar->max_verify_len : tokens;
                const auto* iu4    = static_cast<const uint4*>(scratch.intermediate_bf16);
                const auto* w2c    = static_cast<const std::uint8_t*>(w2_codes);
                const auto* w2s    = static_cast<const std::uint8_t*>(w2_scales);
                const auto* scw    = static_cast<const __nv_bfloat16*>(fused_ar->sconv_weight);
                auto* op           = static_cast<__nv_bfloat16*>(out.data);
                const auto* rp     = static_cast<const __nv_bfloat16*>(fused_ar->residual_add);
                auto launch_w2 = [&]<bool IsVerify>() {
                    switch (tokens) {
                    case 2:
                        moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<2, IsVerify><<<detail::kTp2FusedPacks, 256, 0, stream>>>(
                            iu4, w2c, w2s, scratch.active_experts, scratch.num_active,
                            scratch.expert_offsets, scratch.sorted_pairs, fused_ar->pkt_local,
                            fused_ar->pkt_peer, scw, fused_ar->state_pool, fused_ar->verify_pool,
                            fused_ar->lane_ids, fused_ar->lane_stride, max_vlen, op, rp);
                        break;
                    case 3:
                        moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<3, IsVerify><<<detail::kTp2FusedPacks, 256, 0, stream>>>(
                            iu4, w2c, w2s, scratch.active_experts, scratch.num_active,
                            scratch.expert_offsets, scratch.sorted_pairs, fused_ar->pkt_local,
                            fused_ar->pkt_peer, scw, fused_ar->state_pool, fused_ar->verify_pool,
                            fused_ar->lane_ids, fused_ar->lane_stride, max_vlen, op, rp);
                        break;
                    case 4:
                        moe_mxfp8_small_t_w2_tp2_ar_sconv_kernel<4, IsVerify><<<detail::kTp2FusedPacks, 256, 0, stream>>>(
                            iu4, w2c, w2s, scratch.active_experts, scratch.num_active,
                            scratch.expert_offsets, scratch.sorted_pairs, fused_ar->pkt_local,
                            fused_ar->pkt_peer, scw, fused_ar->state_pool, fused_ar->verify_pool,
                            fused_ar->lane_ids, fused_ar->lane_stride, max_vlen, op, rp);
                        break;
                    }
                };
                if (is_ver) { launch_w2.template operator()<true>(); }
                else { launch_w2.template operator()<false>(); }
                CUDA_CHECK(cudaGetLastError());
                return;
            }

            if (!skip_prep) {
                CUDA_CHECK(cudaMemsetAsync(scratch.accum_f32, 0, out_elems * sizeof(float), stream));
            }
            const dim3 g2(num_slabs * (kHidden / 128), max_active);
            moe_mxfp8_grouped_w2_coalesced_kernel<false><<<g2, 128, 0, stream>>>(
                static_cast<const half*>(scratch.intermediate_bf16),
                static_cast<const std::uint8_t*>(w2_codes),
                static_cast<const std::uint8_t*>(w2_scales), scratch.active_experts,
                scratch.num_active, scratch.expert_offsets, nullptr, nullptr, scratch.sorted_pairs,
                num_slabs, scratch.accum_f32);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        const int max_ch = moe_max_chunks_for_tokens(tokens, 64);
        auto& csc        = get_moe_chunk_scratch(dev, static_cast<std::size_t>(max_ch));
        const dim3 g1(num_slabs * (kW13RowsSlab / 128), max_ch);
        moe_mxfp8_grouped_w13_qpn_kernel<<<g1, 128, 0, stream>>>(
            x_fp16, static_cast<const std::uint8_t*>(w13_codes),
            static_cast<const std::uint8_t*>(w13_scales), csc.descs, csc.num_chunks,
            scratch.sorted_pairs, scratch.topk_weights, num_slabs, gate_cap, up_cap,
            static_cast<half*>(scratch.intermediate_bf16));
        CUDA_CHECK(cudaGetLastError());

        if (!skip_prep) {
            CUDA_CHECK(cudaMemsetAsync(scratch.accum_f32, 0, out_elems * sizeof(float), stream));
        }

        const dim3 g2(num_slabs * (kHidden / 128), max_ch);
        moe_mxfp8_grouped_w2_qpn_kernel<<<g2, 128, 0, stream>>>(
            static_cast<const half*>(scratch.intermediate_bf16),
            static_cast<const std::uint8_t*>(w2_codes),
            static_cast<const std::uint8_t*>(w2_scales), csc.descs, csc.num_chunks,
            scratch.sorted_pairs, num_slabs, scratch.accum_f32);
        CUDA_CHECK(cudaGetLastError());
    }

    if (!skip_cast_out) {
        const std::size_t n4 = out_elems / 4;
        cast_f32_to_bf16_vec4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
            scratch.accum_f32, static_cast<__nv_bfloat16*>(out.data), n4);
        CUDA_CHECK(cudaGetLastError());
    }
}

namespace detail {
void warmup_sparse_moe_module() {
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, moe_route_t1_warp_kernel);
}
} // namespace detail

} // namespace ninfer::ops
