#include "ninfer/ops/inkling2.h"

#include "core/device.h"
#include "ops/common/volta_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kHeadDim     = 128;
constexpr int kDRel        = 16;
constexpr int kRelExt      = 1024;
constexpr int kPageSize    = 64;
constexpr float kAttnScale = 0.08838834764831844f; // 1 / sqrt(128)
constexpr float kLog2e     = 1.4426950408889634f;  // log2(e)
constexpr float kAttnScaleLog2e = kAttnScale * kLog2e;
constexpr float kInvSqrt5  = 0.44721359549995793928f;
constexpr float kInvSqrt9  = 0.33333333333333333333f;

// Branchless register-only D->P conversion (zero local stack frame on sm_70!)
__device__ __forceinline__ void attn_softmax_to_half2(half2 (&p)[4], const float (&d)[8]) {
    const bool lane_hi = ((threadIdx.x & 2) != 0);
    half2 a0 = __floats2half2_rn(d[0], d[1]);
    half2 a1 = __floats2half2_rn(d[2], d[3]);
    half2 s0 = __shfl_xor_sync(0xFFFFFFFFu, lane_hi ? a0 : a1, 2, 32);
    p[0]     = lane_hi ? s0 : a0;
    p[1]     = lane_hi ? a1 : s0;

    half2 b0 = __floats2half2_rn(d[4], d[5]);
    half2 b1 = __floats2half2_rn(d[6], d[7]);
    half2 s1 = __shfl_xor_sync(0xFFFFFFFFu, lane_hi ? b0 : b1, 2, 32);
    p[2]     = lane_hi ? s1 : b0;
    p[3]     = lane_hi ? b1 : s1;
}

__device__ __forceinline__ float ld_cg_f32_vol(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4_attn(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2_attn(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void i8x4_to_f4(std::uint32_t w, float& f0, float& f1, float& f2,
                                           float& f3) {
    f0 = static_cast<float>(static_cast<std::int8_t>(w & 0xFFu));
    f1 = static_cast<float>(static_cast<std::int8_t>((w >> 8) & 0xFFu));
    f2 = static_cast<float>(static_cast<std::int8_t>((w >> 16) & 0xFFu));
    f3 = static_cast<float>(static_cast<std::int8_t>((w >> 24) & 0xFFu));
}

__device__ __forceinline__ void i8x4_to_h2_scaled(std::uint32_t word, half2 sc_h2, half2& lo,
                                                  half2& hi) {
    const std::uint32_t ux = word ^ 0x80808080u;
    const std::uint32_t p0 = __byte_perm(ux, 0x00006464u, 0x5140);
    const std::uint32_t p1 = __byte_perm(ux, 0x00006464u, 0x5342);
    const half2 kNeg1152   = __float2half2_rn(-1152.0f);
    lo = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p0), kNeg1152), sc_h2);
    hi = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p1), kNeg1152), sc_h2);
}

__device__ __forceinline__ float exp2f_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float subwarp16_sum_all(float v) {
    const unsigned mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(mask, v, offset, 16);
    }
    return v;
}

__device__ __forceinline__ std::int64_t kv_paged_tok_idx(const Inkling2KvTarget& kv, int lane,
                                                         int kv_head, int num_kv_heads, int pos) {
    const int logical_page = pos >> 6;
    const int page_off     = pos & 63;
    const int phys_page =
        __ldg(kv.block_tables + static_cast<std::int64_t>(lane) * kv.max_logical_pages +
              logical_page);
    return (static_cast<std::int64_t>(phys_page) * num_kv_heads + kv_head) * kPageSize + page_off;
}

__device__ __forceinline__ __nv_bfloat16* kv_slot_ptr(const Inkling2KvTarget& kv, bool is_v,
                                                      int lane, int kv_head, int num_kv_heads,
                                                      int pos) {
    if (kv.is_local) {
        const int slot = ((kv.ring_cap & (kv.ring_cap - 1)) == 0) ? (pos & (kv.ring_cap - 1))
                                                                  : (pos % kv.ring_cap);
        auto* base     = static_cast<__nv_bfloat16*>(is_v ? kv.ring_v : kv.ring_k);
        const std::int64_t idx =
            ((static_cast<std::int64_t>(lane) * kv.ring_cap + slot) * num_kv_heads + kv_head) *
            kHeadDim;
        return base + idx;
    }
    auto* base = static_cast<__nv_bfloat16*>(is_v ? kv.paged_v : kv.paged_k);
    return base + kv_paged_tok_idx(kv, lane, kv_head, num_kv_heads, pos) * kHeadDim;
}

__device__ __forceinline__ void kv_load_f4(const Inkling2KvTarget& kv, bool is_v, int lane,
                                           int kv_head, int num_kv_heads, int pos, int d_base,
                                           float2& f0, float2& f1) {
    if (!kv.is_local && kv.is_int8) {
        const std::int64_t tidx = kv_paged_tok_idx(kv, lane, kv_head, num_kv_heads, pos);
        const auto* base = static_cast<const std::int8_t*>(is_v ? kv.paged_v : kv.paged_k);
        const auto* sc_p = static_cast<const half*>(is_v ? kv.paged_v_scales : kv.paged_k_scales);
        const std::uint32_t raw =
            __ldg(reinterpret_cast<const std::uint32_t*>(base + tidx * kHeadDim + d_base));
        const float sc = __half2float(__ldg(sc_p + tidx * 2 + (d_base >> 6)));
        float v0, v1, v2, v3;
        i8x4_to_f4(raw, v0, v1, v2, v3);
        f0 = make_float2(v0 * sc, v1 * sc);
        f1 = make_float2(v2 * sc, v3 * sc);
        return;
    }
    const __nv_bfloat16* p = kv_slot_ptr(kv, is_v, lane, kv_head, num_kv_heads, pos) + d_base;
    const uint2 raw        = __ldg(reinterpret_cast<const uint2*>(p));
    const auto* b          = reinterpret_cast<const __nv_bfloat162*>(&raw);
    f0                     = __bfloat1622float2(b[0]);
    f1                     = __bfloat1622float2(b[1]);
}

// ============================================================================
// 1. SINGLE-LAUNCH Fused Attention Prologue (+ Optional K/V Static/Dynamic SConv!)
//    grid = (num_q_heads + num_kv_heads, tokens), block = 128
//    - blockIdx.x < num_q_heads: Q scaled L2 clip (+tau) -> q_out AND R scaled L2 clip (+tau)
//      -> vectorized float4 rel_bias [0 .. min(1024, pos+1)) (4x fewer loads/stores!).
//    - blockIdx.x >= num_q_heads: optional K/V static/dynamic SConv (Decode or Verify in registers!)
//      + K unscaled L2 clip + V unweighted RMSNorm -> direct KV write!
// ============================================================================

template <int SconvMode> // 0=off, 1=static_decode, 2=static_verify, 3=dynamic_decode, 4=dynamic_verify
__global__ void attn_prologue_fused_kernel(
    const __nv_bfloat16* __restrict__ qgrs, const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in, const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_scale, const __nv_bfloat16* __restrict__ rel_proj,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ lane_ids,
    Inkling2KvTarget kv, int packed_stride, int r_offset, int num_q_heads, int num_kv_heads,
    bool is_local, float qk_thresh, float rel_thresh, float log_floor, float log_alpha, float eps,
    __nv_bfloat16* __restrict__ q_out, float* __restrict__ rel_bias_out,
    const __nv_bfloat16* __restrict__ kw, const __nv_bfloat16* __restrict__ vw,
    const __nv_bfloat16* __restrict__ k_dyn, const __nv_bfloat16* __restrict__ v_dyn,
    float* __restrict__ k_state, float* __restrict__ v_state,
    float* __restrict__ k_verify, float* __restrict__ v_verify,
    std::size_t state_lane_stride, int q_per_lane, int max_verify_len) {
    const int blk  = blockIdx.x;
    const int t    = blockIdx.y;
    const int d    = threadIdx.x; // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;

    if (blk < num_q_heads) {
        const int pos = positions[t];
        __shared__ float s_q[4];
        __shared__ float s_r[kDRel];

        const __nv_bfloat16* q_src =
            qgrs + static_cast<std::int64_t>(t) * packed_stride + blk * kHeadDim;
        const float qval = __bfloat162float(q_src[d]) *
                           __bfloat162float(__ldg(q_scale + blk * kHeadDim + d));
        float sq = warp_sum(qval * qval);
        if (lane == 0) { s_q[warp] = sq; }

        const float tau =
            is_local ? 1.0f : (1.0f + log_alpha * logf(fmaxf(1.0f, static_cast<float>(pos + 1) / log_floor)));

        if (d < kDRel) {
            const __nv_bfloat16* r_src =
                qgrs + static_cast<std::int64_t>(t) * packed_stride + r_offset + blk * kDRel;
            float rval = __bfloat162float(r_src[d]) *
                         __bfloat162float(__ldg(rel_scale + blk * kDRel + d));
            float rsq = rval * rval;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                rsq += __shfl_xor_sync(0x0000FFFFu, rsq, off);
            }
            float ry = rval * fminf(1.0f, rel_thresh / (sqrtf(rsq) + eps));
            if (!is_local) {
                ry = __bfloat162float(__float2bfloat16_rn(ry)) * tau;
            }
            s_r[d] = __bfloat162float(__float2bfloat16_rn(ry));
        }
        __syncthreads();

        const float total_qsq = s_q[0] + s_q[1] + s_q[2] + s_q[3];
        float qy              = qval * fminf(1.0f, qk_thresh / (sqrtf(total_qsq) + eps));
        if (!is_local) {
            qy = __bfloat162float(__float2bfloat16_rn(qy)) * tau;
        }
        q_out[(static_cast<std::int64_t>(t) * num_q_heads + blk) * kHeadDim + d] =
            __float2bfloat16_rn(qy);

        // Vectorized 4-distance/thread R @ rel_proj (128 threads x 4 = 512 distances/iter!)
        const int max_dist4 = min(kRelExt >> 2, (pos + 4) >> 2);
        float r_reg[kDRel];
#pragma unroll
        for (int i = 0; i < kDRel; ++i) { r_reg[i] = s_r[i]; }

        float4* out_row4 = reinterpret_cast<float4*>(
            rel_bias_out + (static_cast<std::int64_t>(t) * num_q_heads + blk) * kRelExt);

        for (int d4 = d; d4 < max_dist4; d4 += 128) {
            const int dist = d4 << 2;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
            for (int i = 0; i < kDRel; ++i) {
                const uint2 praw = __ldg(reinterpret_cast<const uint2*>(rel_proj + i * kRelExt + dist));
                const auto* pb   = reinterpret_cast<const __nv_bfloat162*>(&praw);
                const float2 f0  = __bfloat1622float2(pb[0]);
                const float2 f1  = __bfloat1622float2(pb[1]);
                const float rv   = r_reg[i];
                a0               = fmaf(rv, f0.x, a0);
                a1               = fmaf(rv, f0.y, a1);
                a2               = fmaf(rv, f1.x, a2);
                a3               = fmaf(rv, f1.y, a3);
            }
            out_row4[d4] = make_float4(a0, a1, a2, a3);
        }
        return;
    }

    // blk >= num_q_heads: K/V SConv (optional) + K L2-clip + V RMSNorm -> direct KV write!
    const int h        = blk - num_q_heads;
    const int channels = num_kv_heads * kHeadDim;
    const int c        = h * kHeadDim + d;
    __shared__ float sk[4];
    __shared__ float sv[4];

    auto clip_norm_write = [&](float kv_val, float vv_val, int lane_id, int pos) {
        const float sq_k = warp_sum(kv_val * kv_val);
        const float sq_v = warp_sum(vv_val * vv_val);
        if (lane == 0) {
            sk[warp] = sq_k;
            sv[warp] = sq_v;
        }
        __syncthreads();
        const float k_factor = fminf(1.0f, qk_thresh / (sqrtf(sk[0] + sk[1] + sk[2] + sk[3]) + eps));
        const float v_inv    = rsqrtf((sv[0] + sv[1] + sv[2] + sv[3]) * (1.0f / 128.0f) + eps);
        const float kf       = kv_val * k_factor;
        const float vf       = vv_val * v_inv;
        if (!kv.is_local && kv.is_int8) {
            const float km = warp_max(fabsf(kf));
            const float vm = warp_max(fabsf(vf));
            __syncthreads();
            if (lane == 0) {
                sk[warp] = km;
                sv[warp] = vm;
            }
            __syncthreads();
            const int grp      = d >> 6;
            const float k_amax = (grp == 0) ? fmaxf(sk[0], sk[1]) : fmaxf(sk[2], sk[3]);
            const float v_amax = (grp == 0) ? fmaxf(sv[0], sv[1]) : fmaxf(sv[2], sv[3]);
            const half k_sc_h  = (k_amax > 0.0f)
                                     ? __float2half_rn(fmaxf(k_amax * (1.0f / 127.0f), 1e-6f))
                                     : __ushort_as_half(0);
            const half v_sc_h  = (v_amax > 0.0f)
                                     ? __float2half_rn(fmaxf(v_amax * (1.0f / 127.0f), 1e-6f))
                                     : __ushort_as_half(0);
            const float k_inv  = (k_amax > 0.0f) ? (1.0f / __half2float(k_sc_h)) : 0.0f;
            const float v_invq = (v_amax > 0.0f) ? (1.0f / __half2float(v_sc_h)) : 0.0f;
            const int qk       = min(127, max(-127, __float2int_rn(kf * k_inv)));
            const int qv       = min(127, max(-127, __float2int_rn(vf * v_invq)));
            const std::int64_t tidx = kv_paged_tok_idx(kv, lane_id, h, num_kv_heads, pos);
            static_cast<std::int8_t*>(kv.paged_k)[tidx * kHeadDim + d] = static_cast<std::int8_t>(qk);
            static_cast<std::int8_t*>(kv.paged_v)[tidx * kHeadDim + d] = static_cast<std::int8_t>(qv);
            if ((d & 63) == 0) {
                static_cast<half*>(kv.paged_k_scales)[tidx * 2 + grp] = k_sc_h;
                static_cast<half*>(kv.paged_v_scales)[tidx * 2 + grp] = v_sc_h;
            }
            return;
        }
        __nv_bfloat16* kd = kv_slot_ptr(kv, false, lane_id, h, num_kv_heads, pos);
        __nv_bfloat16* vd = kv_slot_ptr(kv, true, lane_id, h, num_kv_heads, pos);
        kd[d]             = __float2bfloat16_rn(kf);
        vd[d]             = __float2bfloat16_rn(vf);
    };

    if constexpr (SconvMode == 0) {
        const int pos          = positions[t];
        const int lane_id      = (lane_ids != nullptr) ? lane_ids[t] : 0;
        const std::int64_t off = static_cast<std::int64_t>(t) * channels + c;
        clip_norm_write(__bfloat162float(k_in[off]), __bfloat162float(v_in[off]), lane_id, pos);
    } else if constexpr (SconvMode == 1 || SconvMode == 3) {
        // Static or Dynamic Decode (q_per_lane == 1, in-place state update)
        const int pos     = positions[t];
        const int lane_id = (lane_ids != nullptr) ? lane_ids[t] : 0;
        float* stk        = k_state + static_cast<std::size_t>(lane_id) * state_lane_stride;
        float* stv        = v_state + static_cast<std::size_t>(lane_id) * state_lane_stride;

        const uint2 kwr = __ldg(reinterpret_cast<const uint2*>(kw + c * 4));
        const uint2 vwr = __ldg(reinterpret_cast<const uint2*>(vw + c * 4));
        const auto* kwb = reinterpret_cast<const __nv_bfloat162*>(&kwr);
        const auto* vwb = reinterpret_cast<const __nv_bfloat162*>(&vwr);
        float kw0 = __low2float(kwb[0]), kw1 = __high2float(kwb[0]),
              kw2 = __low2float(kwb[1]), kw3 = __high2float(kwb[1]);
        float vw0 = __low2float(vwb[0]), vw1 = __high2float(vwb[0]),
              vw2 = __low2float(vwb[1]), vw3 = __high2float(vwb[1]);

        const float ks0 = stk[0 * channels + c], ks1 = stk[1 * channels + c], ks2 = stk[2 * channels + c];
        const float vs0 = stv[0 * channels + c], vs1 = stv[1 * channels + c], vs2 = stv[2 * channels + c];
        const std::int64_t off = static_cast<std::int64_t>(t) * channels + c;
        const float xk         = __bfloat162float(k_in[off]);
        const float xv         = __bfloat162float(v_in[off]);

        float yk, yv;
        if constexpr (SconvMode == 1) {
            yk = (kw0 * ks0 + kw1 * ks1 + kw2 * ks2 + kw3 * xk + xk) * kInvSqrt5;
            yv = (vw0 * vs0 + vw1 * vs1 + vw2 * vs2 + vw3 * xv + xv) * kInvSqrt5;
        } else {
            const __nv_bfloat16* dk = k_dyn + (static_cast<std::int64_t>(t) * num_kv_heads + h) * 4;
            const __nv_bfloat16* dv = v_dyn + (static_cast<std::int64_t>(t) * num_kv_heads + h) * 4;
            kw0 += __bfloat162float(__ldg(dk + 0));
            kw1 += __bfloat162float(__ldg(dk + 1));
            kw2 += __bfloat162float(__ldg(dk + 2));
            kw3 += __bfloat162float(__ldg(dk + 3));
            vw0 += __bfloat162float(__ldg(dv + 0));
            vw1 += __bfloat162float(__ldg(dv + 1));
            vw2 += __bfloat162float(__ldg(dv + 2));
            vw3 += __bfloat162float(__ldg(dv + 3));
            yk = (kw0 * xk + kw1 * ks2 + kw2 * ks1 + kw3 * ks0 + xk) * kInvSqrt9;
            yv = (vw0 * xv + vw1 * vs2 + vw2 * vs1 + vw3 * vs0 + xv) * kInvSqrt9;
        }
        stk[0 * channels + c] = ks1;
        stk[1 * channels + c] = ks2;
        stk[2 * channels + c] = xk;
        stv[0 * channels + c] = vs1;
        stv[1 * channels + c] = vs2;
        stv[2 * channels + c] = xv;

        // Exact BF16 boundary match with separate kv_sconv -> attn_prologue!
        const float k_bf16 = __bfloat162float(__float2bfloat16_rn(yk));
        const float v_bf16 = __bfloat162float(__float2bfloat16_rn(yv));
        clip_norm_write(k_bf16, v_bf16, lane_id, pos);
    } else {
        // Static or Dynamic Verify (SconvMode 2 or 4): sequential across v = 0..q_per_lane-1!
        if ((t % q_per_lane) != 0) { return; }
        const int lane_id = (lane_ids != nullptr) ? lane_ids[t] : 0;
        const float* stk  = k_state + static_cast<std::size_t>(lane_id) * state_lane_stride;
        const float* stv  = v_state + static_cast<std::size_t>(lane_id) * state_lane_stride;
        float* vstk_lane  = k_verify + static_cast<std::size_t>(lane_id) *
                                           static_cast<std::size_t>(max_verify_len) * state_lane_stride;
        float* vstv_lane  = v_verify + static_cast<std::size_t>(lane_id) *
                                           static_cast<std::size_t>(max_verify_len) * state_lane_stride;

        const uint2 kwr = __ldg(reinterpret_cast<const uint2*>(kw + c * 4));
        const uint2 vwr = __ldg(reinterpret_cast<const uint2*>(vw + c * 4));
        const auto* kwb = reinterpret_cast<const __nv_bfloat162*>(&kwr);
        const auto* vwb = reinterpret_cast<const __nv_bfloat162*>(&vwr);
        const float skw0 = __low2float(kwb[0]), skw1 = __high2float(kwb[0]),
                    skw2 = __low2float(kwb[1]), skw3 = __high2float(kwb[1]);
        const float svw0 = __low2float(vwb[0]), svw1 = __high2float(vwb[0]),
                    svw2 = __low2float(vwb[1]), svw3 = __high2float(vwb[1]);

        float ks0 = stk[0 * channels + c], ks1 = stk[1 * channels + c], ks2 = stk[2 * channels + c];
        float vs0 = stv[0 * channels + c], vs1 = stv[1 * channels + c], vs2 = stv[2 * channels + c];

        for (int v = 0; v < q_per_lane; ++v) {
            const int tok          = t + v;
            const int pos          = positions[tok];
            const std::int64_t off = static_cast<std::int64_t>(tok) * channels + c;
            const float xk         = __bfloat162float(k_in[off]);
            const float xv         = __bfloat162float(v_in[off]);
            float yk, yv;
            if constexpr (SconvMode == 2) {
                yk = (skw0 * ks0 + skw1 * ks1 + skw2 * ks2 + skw3 * xk + xk) * kInvSqrt5;
                yv = (svw0 * vs0 + svw1 * vs1 + svw2 * vs2 + svw3 * xv + xv) * kInvSqrt5;
            } else {
                const __nv_bfloat16* dk = k_dyn + (static_cast<std::int64_t>(tok) * num_kv_heads + h) * 4;
                const __nv_bfloat16* dv = v_dyn + (static_cast<std::int64_t>(tok) * num_kv_heads + h) * 4;
                const float kw0 = skw0 + __bfloat162float(__ldg(dk + 0));
                const float kw1 = skw1 + __bfloat162float(__ldg(dk + 1));
                const float kw2 = skw2 + __bfloat162float(__ldg(dk + 2));
                const float kw3 = skw3 + __bfloat162float(__ldg(dk + 3));
                const float vw0 = svw0 + __bfloat162float(__ldg(dv + 0));
                const float vw1 = svw1 + __bfloat162float(__ldg(dv + 1));
                const float vw2 = svw2 + __bfloat162float(__ldg(dv + 2));
                const float vw3 = svw3 + __bfloat162float(__ldg(dv + 3));
                yk = (kw0 * xk + kw1 * ks2 + kw2 * ks1 + kw3 * ks0 + xk) * kInvSqrt9;
                yv = (vw0 * xv + vw1 * vs2 + vw2 * vs1 + vw3 * vs0 + xv) * kInvSqrt9;
            }
            ks0 = ks1; ks1 = ks2; ks2 = xk;
            vs0 = vs1; vs1 = vs2; vs2 = xv;

            float* vstk            = vstk_lane + static_cast<std::size_t>(v) * state_lane_stride;
            float* vstv            = vstv_lane + static_cast<std::size_t>(v) * state_lane_stride;
            vstk[0 * channels + c] = ks0;
            vstk[1 * channels + c] = ks1;
            vstk[2 * channels + c] = ks2;
            vstv[0 * channels + c] = vs0;
            vstv[1 * channels + c] = vs1;
            vstv[2 * channels + c] = vs2;

            const float k_bf16 = __bfloat162float(__float2bfloat16_rn(yk));
            const float v_bf16 = __bfloat162float(__float2bfloat16_rn(yv));
            clip_norm_write(k_bf16, v_bf16, lane_id, pos);
            if (v + 1 < q_per_lane) { __syncthreads(); }
        }
    }
}

// Legacy single-pass kernel (kept for max_splits <= 1 or split_done == nullptr fallback)
template <int kGqaGroup, int kWarps>
__global__ void attn_decode_verify_single_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qgrs,
    const float* __restrict__ rel_bias, Inkling2KvTarget kv,
    const std::int32_t* __restrict__ lane_ids, const std::int32_t* __restrict__ q_positions,
    int batch_size, int q_per_lane, int packed_stride, int gate_offset, int sink_offset,
    int num_q_heads, int num_kv_heads, int swa_window, __nv_bfloat16* __restrict__ out) {
    const int kv_h     = blockIdx.x;
    const int tok      = blockIdx.y;
    const int b        = tok / q_per_lane;
    const int lane     = lane_ids[b];
    const int q_pos    = q_positions[tok];
    const int kv_start = kv.is_local ? max(0, q_pos - swa_window + 1) : 0;
    const int kv_end   = q_pos + 1;

    const int warp        = threadIdx.x >> 5;
    const int wlane       = threadIdx.x & 31;
    const int d_base      = wlane * 4;
    const int q_head_base = kv_h * kGqaGroup;

    float q_reg[kGqaGroup][4];
#pragma unroll
    for (int g = 0; g < kGqaGroup; ++g) {
        const __nv_bfloat16* qp =
            q + (static_cast<std::int64_t>(tok) * num_q_heads + q_head_base + g) * kHeadDim + d_base;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(qp));
        const auto* qb  = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(qb[0]);
        const float2 f1 = __bfloat1622float2(qb[1]);
        q_reg[g][0]     = f0.x * kAttnScale;
        q_reg[g][1]     = f0.y * kAttnScale;
        q_reg[g][2]     = f1.x * kAttnScale;
        q_reg[g][3]     = f1.y * kAttnScale;
    }

    float m[kGqaGroup];
    float l[kGqaGroup];
    float acc[kGqaGroup][4];
#pragma unroll
    for (int g = 0; g < kGqaGroup; ++g) {
        m[g] = -std::numeric_limits<float>::infinity();
        l[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[g][j] = 0.0f; }
    }

    for (int kpos = kv_start + warp; kpos < kv_end; kpos += kWarps) {
        float2 kf0, kf1, vf0, vf1;
        kv_load_f4(kv, false, lane, kv_h, num_kv_heads, kpos, d_base, kf0, kf1);
        kv_load_f4(kv, true, lane, kv_h, num_kv_heads, kpos, d_base, vf0, vf1);

        const int dist = q_pos - kpos;
#pragma unroll
        for (int g = 0; g < kGqaGroup; ++g) {
            float dot = q_reg[g][0] * kf0.x + q_reg[g][1] * kf0.y +
                        q_reg[g][2] * kf1.x + q_reg[g][3] * kf1.y;
            dot = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0);
            if (dist < kRelExt) {
                const float* rb =
                    rel_bias +
                    (static_cast<std::int64_t>(tok) * num_q_heads + q_head_base + g) * kRelExt;
                dot += __ldg(rb + dist);
            }
            const float new_m = fmaxf(m[g], dot);
            const float alpha = (m[g] == -std::numeric_limits<float>::infinity())
                                    ? 0.0f
                                    : expf(m[g] - new_m);
            const float p     = expf(dot - new_m);
            l[g]              = l[g] * alpha + p;
            acc[g][0]         = fmaf(p, vf0.x, acc[g][0] * alpha);
            acc[g][1]         = fmaf(p, vf0.y, acc[g][1] * alpha);
            acc[g][2]         = fmaf(p, vf1.x, acc[g][2] * alpha);
            acc[g][3]         = fmaf(p, vf1.y, acc[g][3] * alpha);
            m[g]              = new_m;
        }
    }

    __shared__ float s_m[kGqaGroup][kWarps];
    __shared__ float s_l[kGqaGroup][kWarps];
    __shared__ float s_o[kGqaGroup][kWarps][kHeadDim];

#pragma unroll
    for (int g = 0; g < kGqaGroup; ++g) {
        if (wlane == 0) {
            s_m[g][warp] = m[g];
            s_l[g][warp] = l[g];
        }
        s_o[g][warp][d_base + 0] = acc[g][0];
        s_o[g][warp][d_base + 1] = acc[g][1];
        s_o[g][warp][d_base + 2] = acc[g][2];
        s_o[g][warp][d_base + 3] = acc[g][3];
    }
    __syncthreads();

    const int d = threadIdx.x;
    if (d >= kHeadDim) { return; }
#pragma unroll
    for (int g = 0; g < kGqaGroup; ++g) {
        const int qh   = q_head_base + g;
        const float sink =
            __bfloat162float(__ldg(qgrs + static_cast<std::int64_t>(tok) * packed_stride + sink_offset + qh));
        float gm = sink;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { gm = fmaxf(gm, s_m[g][w]); }
        float gl = expf(sink - gm);
        float go = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float wm = s_m[g][w];
            if (wm > -std::numeric_limits<float>::infinity()) {
                const float sc = expf(wm - gm);
                gl += s_l[g][w] * sc;
                go += s_o[g][w][d] * sc;
            }
        }
        const float gate_raw = __bfloat162float(__ldg(
            qgrs + static_cast<std::int64_t>(tok) * packed_stride + gate_offset + qh * kHeadDim + d));
        const float gate_sig = 1.0f / (1.0f + expf(-gate_raw));
        out[(static_cast<std::int64_t>(tok) * num_q_heads + qh) * kHeadDim + d] =
            __float2bfloat16_rn((go / gl) * gate_sig);
    }
}

// ============================================================================
// 3. Split-K Decode / Verify GQA-3 FlashDecoding Kernel (for long global context / low T)
// ============================================================================

template <int kGqaGroup, int kWarps>
__global__ void attn_decode_verify_splitk_kernel(
    const __nv_bfloat16* __restrict__ q, const float* __restrict__ rel_bias,
    Inkling2KvTarget kv, const std::int32_t* __restrict__ lane_ids,
    const std::int32_t* __restrict__ q_positions, int batch_size, int q_per_lane,
    int num_q_heads, int num_kv_heads, int swa_window, int num_splits,
    float* __restrict__ split_scratch) {
    const int kv_h     = blockIdx.x;
    const int tok      = blockIdx.y;
    const int split_id = blockIdx.z;

    const int b        = tok / q_per_lane;
    const int lane     = lane_ids[b];
    const int q_pos    = q_positions[tok];
    const int kv_start = kv.is_local ? max(0, q_pos - swa_window + 1) : 0;
    const int kv_end   = q_pos + 1;
    const int total_k  = kv_end - kv_start;

    const int chunk = (total_k + num_splits - 1) / num_splits;
    const int k_beg = kv_start + split_id * chunk;
    const int k_end = min(kv_end, k_beg + chunk);

    const int warp        = threadIdx.x >> 5;
    const int wlane       = threadIdx.x & 31;
    const int d_base      = wlane * 4;
    const int q_head_base = kv_h * kGqaGroup;

    float q_reg[kGqaGroup][4];
#pragma unroll
    for (int g = 0; g < kGqaGroup; ++g) {
        const __nv_bfloat16* qp =
            q + (static_cast<std::int64_t>(tok) * num_q_heads + q_head_base + g) * kHeadDim + d_base;
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(qp));
        const auto* qb  = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(qb[0]);
        const float2 f1 = __bfloat1622float2(qb[1]);
        q_reg[g][0]     = f0.x * kAttnScale;
        q_reg[g][1]     = f0.y * kAttnScale;
        q_reg[g][2]     = f1.x * kAttnScale;
        q_reg[g][3]     = f1.y * kAttnScale;
    }

    float m[kGqaGroup];
    float l[kGqaGroup];
    float acc[kGqaGroup][4];
#pragma unroll
    for (int g = 0; g < kGqaGroup; ++g) {
        m[g] = -std::numeric_limits<float>::infinity();
        l[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[g][j] = 0.0f; }
    }

    for (int kpos = k_beg + warp; kpos < k_end; kpos += kWarps) {
        float2 kf0, kf1, vf0, vf1;
        kv_load_f4(kv, false, lane, kv_h, num_kv_heads, kpos, d_base, kf0, kf1);
        kv_load_f4(kv, true, lane, kv_h, num_kv_heads, kpos, d_base, vf0, vf1);

        const int dist = q_pos - kpos;
#pragma unroll
        for (int g = 0; g < kGqaGroup; ++g) {
            float dot = q_reg[g][0] * kf0.x + q_reg[g][1] * kf0.y +
                        q_reg[g][2] * kf1.x + q_reg[g][3] * kf1.y;
            dot = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0);
            if (dist < kRelExt) {
                const float* rb =
                    rel_bias +
                    (static_cast<std::int64_t>(tok) * num_q_heads + q_head_base + g) * kRelExt;
                dot += __ldg(rb + dist);
            }
            const float new_m = fmaxf(m[g], dot);
            const float alpha = (m[g] == -std::numeric_limits<float>::infinity())
                                    ? 0.0f
                                    : expf(m[g] - new_m);
            const float p     = expf(dot - new_m);
            l[g]              = l[g] * alpha + p;
            acc[g][0]         = fmaf(p, vf0.x, acc[g][0] * alpha);
            acc[g][1]         = fmaf(p, vf0.y, acc[g][1] * alpha);
            acc[g][2]         = fmaf(p, vf1.x, acc[g][2] * alpha);
            acc[g][3]         = fmaf(p, vf1.y, acc[g][3] * alpha);
            m[g]              = new_m;
        }
    }

    __shared__ float s_m[kGqaGroup][kWarps];
    __shared__ float s_l[kGqaGroup][kWarps];
    __shared__ float s_o[kGqaGroup][kWarps][kHeadDim];

#pragma unroll
    for (int g = 0; g < kGqaGroup; ++g) {
        if (wlane == 0) {
            s_m[g][warp] = m[g];
            s_l[g][warp] = l[g];
        }
        s_o[g][warp][d_base + 0] = acc[g][0];
        s_o[g][warp][d_base + 1] = acc[g][1];
        s_o[g][warp][d_base + 2] = acc[g][2];
        s_o[g][warp][d_base + 3] = acc[g][3];
    }
    __syncthreads();

    const int d = threadIdx.x;
#pragma unroll
    for (int g = 0; g < kGqaGroup; ++g) {
        const int qh = q_head_base + g;
        float gm     = -std::numeric_limits<float>::infinity();
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { gm = fmaxf(gm, s_m[g][w]); }
        float gl = 0.0f;
        float go = 0.0f;
        if (gm > -std::numeric_limits<float>::infinity()) {
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float wm = s_m[g][w];
                if (wm > -std::numeric_limits<float>::infinity()) {
                    const float sc = expf(wm - gm);
                    gl += s_l[g][w] * sc;
                    go += s_o[g][w][d] * sc;
                }
            }
        }
        float* dst = split_scratch +
                     ((static_cast<std::int64_t>(tok) * num_q_heads + qh) * num_splits + split_id) *
                         (kHeadDim + 2);
        dst[d] = go;
        if (d == 0) {
            dst[kHeadDim]     = gm;
            dst[kHeadDim + 1] = gl;
        }
    }
}

__global__ void attn_decode_verify_reduce_kernel(const float* __restrict__ split_scratch,
                                                 const __nv_bfloat16* __restrict__ qgrs,
                                                 __nv_bfloat16* __restrict__ out,
                                                 int packed_stride, int gate_offset,
                                                 int sink_offset, int num_q_heads,
                                                 int num_splits) {
    const int qh = blockIdx.x;
    const int t  = blockIdx.y;
    const int d  = threadIdx.x;

    const float* base =
        split_scratch + (static_cast<std::int64_t>(t) * num_q_heads + qh) * num_splits * (kHeadDim + 2);
    const float sink =
        __bfloat162float(__ldg(qgrs + static_cast<std::int64_t>(t) * packed_stride + sink_offset + qh));

    float gm = sink;
    for (int s = 0; s < num_splits; ++s) {
        gm = fmaxf(gm, base[s * (kHeadDim + 2) + kHeadDim]);
    }
    float gl = expf(sink - gm);
    float go = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float* sp = base + s * (kHeadDim + 2);
        const float sm  = sp[kHeadDim];
        if (sm > -std::numeric_limits<float>::infinity()) {
            const float sc = expf(sm - gm);
            gl += sp[kHeadDim + 1] * sc;
            go += sp[d] * sc;
        }
    }

    const float gate_raw = __bfloat162float(
        __ldg(qgrs + static_cast<std::int64_t>(t) * packed_stride + gate_offset + qh * kHeadDim + d));
    const float gate_sig = 1.0f / (1.0f + expf(-gate_raw));
    out[(static_cast<std::int64_t>(t) * num_q_heads + qh) * kHeadDim + d] =
        __float2bfloat16_rn((go / gl) * gate_sig);
}

// ============================================================================
// 4. Prefill Volta SM70 Tensor Core FlashAttention (Causal SWA/Full + RelBias + Sink + Gate)
//    - Uses Volta mma.sync.aligned.m8n8k4 for BOTH Q@K^T (FP32 acc) and P@V (FP32 acc!).
//    - GqaRep == 3: 3 warps (96t) share ONE K/V tile across all 3 Q heads -> 3x less KV HBM2!
//    - Tile-wise online softmax (1 rescale per 32 keys, 1 warp shuffle xor-2!).
//    - Fast unmasked zero-rel_bias path for dist >= 1024 (>98% of K tiles at 64K global!).
// ============================================================================

template <int GqaRep, int QBlocks, bool IsInt8 = false>
__global__ __launch_bounds__(GqaRep * QBlocks * 32, 2) void attn_prefill_volta_tc_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qgrs,
    const float* __restrict__ rel_bias, Inkling2KvTarget kv, int lane_id, int start_pos, int tokens,
    int packed_stride, int gate_offset, int sink_offset, int num_q_heads, int num_kv_heads,
    int swa_window, __nv_bfloat16* __restrict__ out) {
    constexpr int kWarps      = GqaRep * QBlocks;
    constexpr int kThreads    = kWarps * 32;
    constexpr int kBc         = 32;
    constexpr int kQStrideH2  = 65; // 64 + 1: gcd(65, 32) == 1 -> 0 bank conflicts for volta_load_qp!
    constexpr int kKvStrideH2 = 68; // 64 + 4: 0 bank conflicts for volta_load_k & volta_load_v!

    __shared__ half2 smem_q[kWarps][32][kQStrideH2];
    __shared__ half2 smem_k[kBc][kKvStrideH2];
    __shared__ half2 smem_v[kBc][kKvStrideH2];

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int wlane = tid & 31;

    const int g_idx   = (GqaRep == 1) ? 0 : (warp % GqaRep);
    const int qb_idx  = (GqaRep == 1) ? warp : (warp / GqaRep);
    const int kv_h    = (GqaRep == 1) ? (static_cast<int>(blockIdx.x) / (num_q_heads / num_kv_heads))
                                      : static_cast<int>(blockIdx.x);
    const int qh      = (GqaRep == 1) ? static_cast<int>(blockIdx.x) : (kv_h * GqaRep + g_idx);
    const int cta_qb  = static_cast<int>(blockIdx.y) * QBlocks * 32;
    const int q_block = cta_qb + qb_idx * 32;
    const bool warp_active = (q_block < tokens);

    // 1. Load & scale Q into per-warp smem_q (lane i owns row i exclusively -> no cross-lane sync!)
    {
        const int q_row = q_block + wlane;
        if (q_row < tokens) {
            const __nv_bfloat16* qp =
                q + (static_cast<std::int64_t>(q_row) * num_q_heads + qh) * kHeadDim;
#pragma unroll
            for (int u = 0; u < 16; ++u) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(qp + u * 8));
                const auto* qb  = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(qb[j]);
                    smem_q[warp][wlane][u * 4 + j] =
                        __floats2half2_rn(f.x * kAttnScaleLog2e, f.y * kAttnScaleLog2e);
                }
            }
        } else {
            const half2 z = __half2half2(__ushort_as_half(0));
#pragma unroll
            for (int c = 0; c < 64; ++c) { smem_q[warp][wlane][c] = z; }
        }
    }

    // 2. Per-lane online softmax state for its two D/O rows (r0 = wlane & ~2, r1 = r0 + 2)
    const int r0       = wlane & ~2;
    const int r1       = r0 + 2;
    const int q_local0 = q_block + r0;
    const int q_local1 = q_block + r1;
    const int q_pos0   = start_pos + q_local0;
    const int q_pos1   = start_pos + q_local1;
    const int j_base   = wlane & 2;

    float m0 = 0.0f, l0 = 1.0f;
    float m1 = 0.0f, l1 = 1.0f;
    const float* rb_row0 = nullptr;
    const float* rb_row1 = nullptr;
    if (q_local0 < tokens) {
        m0 = __bfloat162float(__ldg(qgrs + static_cast<std::int64_t>(q_local0) * packed_stride +
                                    sink_offset + qh)) *
             kLog2e;
        rb_row0 = rel_bias + (static_cast<std::int64_t>(q_local0) * num_q_heads + qh) * kRelExt;
    }
    if (q_local1 < tokens) {
        m1 = __bfloat162float(__ldg(qgrs + static_cast<std::int64_t>(q_local1) * packed_stride +
                                    sink_offset + qh)) *
             kLog2e;
        rb_row1 = rel_bias + (static_cast<std::int64_t>(q_local1) * num_q_heads + qh) * kRelExt;
    }

    float o_acc[16][8];
#pragma unroll
    for (int ds = 0; ds < 16; ++ds) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { o_acc[ds][i] = 0.0f; }
    }

    // 3. CTA-wide K/V tile range
    const int cta_q_min = start_pos + cta_qb;
    const int cta_q_max = start_pos + min(tokens - 1, cta_qb + QBlocks * 32 - 1);
    const int k_min     = kv.is_local ? max(0, cta_q_min - swa_window + 1) : 0;
    const int k_max     = cta_q_max + 1;

    const int warp_q_min = start_pos + q_block;
    const int warp_q_max = start_pos + min(tokens - 1, q_block + 31);

    for (int k_tile = k_min; k_tile < k_max; k_tile += kBc) {
        const int tile_len = min(kBc, k_max - k_tile);

        // Cooperatively load K & V [tile_len x 128] BF16 or INT8-G64 -> FP16 into smem_k / smem_v
        for (int idx = tid; idx < 512; idx += kThreads) {
            const int r  = idx >> 4;
            const int c8 = (idx & 15) * 8;
            const int c2 = (idx & 15) * 4;
            if (r < tile_len) {
                const int kpos = k_tile + r;
                if constexpr (IsInt8) {
                    const std::int64_t tidx = kv_paged_tok_idx(kv, lane_id, kv_h, num_kv_heads, kpos);
                    const int grp           = (idx >> 3) & 1;
                    const auto* pk_i8       = static_cast<const std::int8_t*>(kv.paged_k);
                    const auto* pv_i8       = static_cast<const std::int8_t*>(kv.paged_v);
                    const auto* ks_h        = static_cast<const half*>(kv.paged_k_scales);
                    const auto* vs_h        = static_cast<const half*>(kv.paged_v_scales);
                    const uint2 kraw        = __ldg(reinterpret_cast<const uint2*>(pk_i8 + tidx * kHeadDim + c8));
                    const uint2 vraw        = __ldg(reinterpret_cast<const uint2*>(pv_i8 + tidx * kHeadDim + c8));
                    const half2 ksc         = __half2half2(__ldg(ks_h + tidx * 2 + grp));
                    const half2 vsc         = __half2half2(__ldg(vs_h + tidx * 2 + grp));
                    i8x4_to_h2_scaled(kraw.x, ksc, smem_k[r][c2 + 0], smem_k[r][c2 + 1]);
                    i8x4_to_h2_scaled(kraw.y, ksc, smem_k[r][c2 + 2], smem_k[r][c2 + 3]);
                    i8x4_to_h2_scaled(vraw.x, vsc, smem_v[r][c2 + 0], smem_v[r][c2 + 1]);
                    i8x4_to_h2_scaled(vraw.y, vsc, smem_v[r][c2 + 2], smem_v[r][c2 + 3]);
                } else {
                    const __nv_bfloat16* kp = kv_slot_ptr(kv, false, lane_id, kv_h, num_kv_heads, kpos) + c8;
                    const __nv_bfloat16* vp = kv_slot_ptr(kv, true, lane_id, kv_h, num_kv_heads, kpos) + c8;
                    const uint4 kraw        = __ldg(reinterpret_cast<const uint4*>(kp));
                    const uint4 vraw        = __ldg(reinterpret_cast<const uint4*>(vp));
                    const auto* kb          = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                    const auto* vb          = reinterpret_cast<const __nv_bfloat162*>(&vraw);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 kf   = __bfloat1622float2(kb[j]);
                        const float2 vf   = __bfloat1622float2(vb[j]);
                        smem_k[r][c2 + j] = __floats2half2_rn(kf.x, kf.y);
                        smem_v[r][c2 + j] = __floats2half2_rn(vf.x, vf.y);
                    }
                }
            } else {
                const half2 z = __half2half2(__ushort_as_half(0));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    smem_k[r][c2 + j] = z;
                    smem_v[r][c2 + j] = z;
                }
            }
        }
        __syncthreads();

        if (warp_active) {
            // Skip entire tile if completely beyond causal boundary for this warp (when QBlocks > 1)
            const bool warp_skip =
                (k_tile > warp_q_max) || (kv.is_local && (warp_q_min - (k_tile + tile_len - 1) >= swa_window));
            if (!warp_skip) {
                // Step A: S[32 x 32] = Q[32 x 128] @ K[32 x 128]^T via Volta Tensor Cores (FP32 acc)
                float s_tile[4][8];
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { s_tile[kb][i] = 0.0f; }
                }
#pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    half2 q_frag[4];
                    volta_load_qp(q_frag, &smem_q[warp][0][ks * 4], kQStrideH2);
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        half2 k_frag[4];
                        volta_load_k(k_frag, &smem_k[kb * 8][ks * 4], kKvStrideH2);
                        volta_mma_qk(s_tile[kb], q_frag, k_frag);
                    }
                }

                // Step B: Relative bias (dist < 1024) + causal/SWA masking
                const bool need_mask = (tile_len < kBc) || (k_tile + kBc - 1 > warp_q_min) ||
                                       (kv.is_local && (warp_q_max - k_tile >= swa_window));
                const bool need_rb = (warp_q_min - (k_tile + kBc - 1)) < kRelExt;

                if (need_mask || need_rb) {
                    auto apply_elem = [&](float& sv, int j, int q_pos, const float* rb_row) {
                        const int dist = q_pos - (k_tile + j);
                        if (j >= tile_len || dist < 0 || (kv.is_local && dist >= swa_window)) {
                            sv = -std::numeric_limits<float>::infinity();
                        } else if (need_rb && dist < kRelExt && rb_row != nullptr) {
                            sv = fmaf(__ldg(rb_row + dist), kLog2e, sv);
                        }
                    };
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        const int j0 = kb * 8 + j_base;
                        apply_elem(s_tile[kb][0], j0 + 0, q_pos0, rb_row0);
                        apply_elem(s_tile[kb][1], j0 + 1, q_pos0, rb_row0);
                        apply_elem(s_tile[kb][4], j0 + 4, q_pos0, rb_row0);
                        apply_elem(s_tile[kb][5], j0 + 5, q_pos0, rb_row0);

                        apply_elem(s_tile[kb][2], j0 + 0, q_pos1, rb_row1);
                        apply_elem(s_tile[kb][3], j0 + 1, q_pos1, rb_row1);
                        apply_elem(s_tile[kb][6], j0 + 4, q_pos1, rb_row1);
                        apply_elem(s_tile[kb][7], j0 + 5, q_pos1, rb_row1);
                    }
                }

                // Step C: Tile-wise online softmax in base-2 (1 MUFU.EX2 per score, 1 xor-2 shuffle!)
                float tm0 = -std::numeric_limits<float>::infinity();
                float tm1 = -std::numeric_limits<float>::infinity();
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    tm0 = fmaxf(tm0, fmaxf(fmaxf(s_tile[kb][0], s_tile[kb][1]),
                                           fmaxf(s_tile[kb][4], s_tile[kb][5])));
                    tm1 = fmaxf(tm1, fmaxf(fmaxf(s_tile[kb][2], s_tile[kb][3]),
                                           fmaxf(s_tile[kb][6], s_tile[kb][7])));
                }
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

                const float new_m0 = fmaxf(m0, tm0);
                const float new_m1 = fmaxf(m1, tm1);
                const float alpha0 = exp2f(m0 - new_m0);
                const float alpha1 = exp2f(m1 - new_m1);

                if (alpha0 != 1.0f) {
#pragma unroll
                    for (int ds = 0; ds < 16; ++ds) {
                        o_acc[ds][0] *= alpha0;
                        o_acc[ds][1] *= alpha0;
                        o_acc[ds][4] *= alpha0;
                        o_acc[ds][5] *= alpha0;
                    }
                }
                if (alpha1 != 1.0f) {
#pragma unroll
                    for (int ds = 0; ds < 16; ++ds) {
                        o_acc[ds][2] *= alpha1;
                        o_acc[ds][3] *= alpha1;
                        o_acc[ds][6] *= alpha1;
                        o_acc[ds][7] *= alpha1;
                    }
                }

                float tl0 = 0.0f;
                float tl1 = 0.0f;
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    s_tile[kb][0] = exp2f(s_tile[kb][0] - new_m0);
                    s_tile[kb][1] = exp2f(s_tile[kb][1] - new_m0);
                    s_tile[kb][4] = exp2f(s_tile[kb][4] - new_m0);
                    s_tile[kb][5] = exp2f(s_tile[kb][5] - new_m0);
                    tl0 += (s_tile[kb][0] + s_tile[kb][1]) + (s_tile[kb][4] + s_tile[kb][5]);

                    s_tile[kb][2] = exp2f(s_tile[kb][2] - new_m1);
                    s_tile[kb][3] = exp2f(s_tile[kb][3] - new_m1);
                    s_tile[kb][6] = exp2f(s_tile[kb][6] - new_m1);
                    s_tile[kb][7] = exp2f(s_tile[kb][7] - new_m1);
                    tl1 += (s_tile[kb][2] + s_tile[kb][3]) + (s_tile[kb][6] + s_tile[kb][7]);

                    half2 p_frag[4];
                    attn_softmax_to_half2(p_frag, s_tile[kb]);

                    // Step D (streamed per kb -> 0 stack frame!): O += P[kb] @ V[kb] (FP32 acc!)
#pragma unroll
                    for (int ds = 0; ds < 16; ++ds) {
                        half2 v_frag[4];
                        volta_load_v(v_frag, &smem_v[kb * 8][ds * 4], kKvStrideH2);
                        volta_mma_pv_f32(o_acc[ds], p_frag, v_frag);
                    }
                }
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
                l0 = l0 * alpha0 + tl0;
                l1 = l1 * alpha1 + tl1;
                m0 = new_m0;
                m1 = new_m1;
            }
        }
        __syncthreads();
    }

    // 4. Finalize (O / l) * sigmoid(gate) -> BF16 output (aligned bf16x2 stores)
    if (q_local0 < tokens) {
        const float inv_l0 = 1.0f / l0;
        const __nv_bfloat16* gp0 =
            qgrs + static_cast<std::int64_t>(q_local0) * packed_stride + gate_offset + qh * kHeadDim;
        __nv_bfloat16* op0 =
            out + (static_cast<std::int64_t>(q_local0) * num_q_heads + qh) * kHeadDim;
#pragma unroll
        for (int ds = 0; ds < 16; ++ds) {
            const int d0    = ds * 8 + j_base;
            const int d4    = d0 + 4;
            const float2 g0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp0 + d0)));
            const float2 g4 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp0 + d4)));
            *reinterpret_cast<__nv_bfloat162*>(op0 + d0) = __floats2bfloat162_rn(
                (o_acc[ds][0] * inv_l0) / (1.0f + expf(-g0.x)),
                (o_acc[ds][1] * inv_l0) / (1.0f + expf(-g0.y)));
            *reinterpret_cast<__nv_bfloat162*>(op0 + d4) = __floats2bfloat162_rn(
                (o_acc[ds][4] * inv_l0) / (1.0f + expf(-g4.x)),
                (o_acc[ds][5] * inv_l0) / (1.0f + expf(-g4.y)));
        }
    }
    if (q_local1 < tokens) {
        const float inv_l1 = 1.0f / l1;
        const __nv_bfloat16* gp1 =
            qgrs + static_cast<std::int64_t>(q_local1) * packed_stride + gate_offset + qh * kHeadDim;
        __nv_bfloat16* op1 =
            out + (static_cast<std::int64_t>(q_local1) * num_q_heads + qh) * kHeadDim;
#pragma unroll
        for (int ds = 0; ds < 16; ++ds) {
            const int d0    = ds * 8 + j_base;
            const int d4    = d0 + 4;
            const float2 g0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp1 + d0)));
            const float2 g4 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp1 + d4)));
            *reinterpret_cast<__nv_bfloat162*>(op1 + d0) = __floats2bfloat162_rn(
                (o_acc[ds][2] * inv_l1) / (1.0f + expf(-g0.x)),
                (o_acc[ds][3] * inv_l1) / (1.0f + expf(-g0.y)));
            *reinterpret_cast<__nv_bfloat162*>(op1 + d4) = __floats2bfloat162_rn(
                (o_acc[ds][6] * inv_l1) / (1.0f + expf(-g4.x)),
                (o_acc[ds][7] * inv_l1) / (1.0f + expf(-g4.y)));
        }
    }
}

// ============================================================================
// 4b. Adaptive Single-CTA Q-Head Decode / Verify Attention (Optimal for SWA & Short Context!)
//     - 12 Q-head CTAs/tok (3x more base parallelism than 4 KV-head CTAs -> saturates 80 SMs
//       on all 36 SWA layers & short Global context < 1536 tokens!).
//     - Single-pass when eff_splits == 1; atomic Last-CTA reduction when multi-split.
// ============================================================================

template <int kWarps, bool AllowOneExp, bool FusedPrologue>
__global__ __launch_bounds__(kWarps * 32, (kWarps == 8) ? 4 : 8) void attn_qhead_adaptive_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qgrs,
    const float* __restrict__ rel_bias, Inkling2KvTarget kv,
    const std::int32_t* __restrict__ lane_ids, const std::int32_t* __restrict__ q_positions,
    int q_per_lane, int packed_stride, int gate_offset, int sink_offset, int num_q_heads,
    int num_kv_heads, int swa_window, int num_splits, int min_split_k,
    float* __restrict__ split_scratch, std::int32_t* __restrict__ split_done,
    __nv_bfloat16* __restrict__ out, Inkling2AttnFusedPrologueArgs fp) {
    constexpr int kSpStride = kHeadDim + 4; // 132 floats = 528B (16-byte aligned)

    const int qh       = blockIdx.x;
    const int tok      = blockIdx.y;
    const int split_id = blockIdx.z;

    const int q_pos      = q_positions[tok];
    const int kv_start   = kv.is_local ? max(0, q_pos - swa_window + 1) : 0;
    const int kv_end     = q_pos + 1;
    const int total_k    = kv_end - kv_start;
    const int eff_splits = max(1, min(num_splits, (total_k + min_split_k - 1) / min_split_k));
    if (split_id >= eff_splits) { return; }

    const int b     = tok / q_per_lane;
    const int lane  = lane_ids[b];
    const int chunk = (total_k + eff_splits - 1) / eff_splits;
    const int k_beg = kv_start + split_id * chunk;
    const int k_end = min(kv_end, k_beg + chunk);
    const int kv_h  = qh / (num_q_heads / num_kv_heads);

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int wlane  = tid & 31;
    const int d_base = wlane * 4;

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_sc[32];
    __shared__ float s_inv_l;
    __shared__ int s_is_last;
    __shared__ float s_qsq[FusedPrologue ? 4 : 1];
    alignas(16) __shared__ __nv_bfloat16 s_q_bf16[FusedPrologue ? kHeadDim : 1];
    __shared__ float s_r[FusedPrologue ? kDRel : 1];
    __shared__ union {
        float s_rb[FusedPrologue ? kRelExt : 1];
        float s_o[kWarps][kHeadDim];
    } smem_u;

    float q0, q1, q2, q3;
    int rb_base_dist = 0;

    if constexpr (FusedPrologue) {
        const int d_lo    = (k_beg < k_end) ? max(0, q_pos - (k_end - 1)) : kRelExt;
        const int d_hi    = (k_beg < k_end) ? min(kRelExt - 1, q_pos - k_beg) : -1;
        const bool has_rb = (d_lo <= d_hi);
        const int d4_lo   = has_rb ? (d_lo >> 2) : 0;
        const int n_d4    = has_rb ? ((d_hi >> 2) - d4_lo + 1) : 0;
        rb_base_dist      = d4_lo << 2;

        const float tau =
            kv.is_local
                ? 1.0f
                : (1.0f + fp.log_alpha *
                              logf(fmaxf(1.0f, static_cast<float>(q_pos + 1) / fp.log_floor)));

        float qval = 0.0f;
        if (tid < kHeadDim) {
            const auto* q_scale = static_cast<const __nv_bfloat16*>(fp.q_clip_scale);
            const __nv_bfloat16* q_src =
                qgrs + static_cast<std::int64_t>(tok) * packed_stride + qh * kHeadDim;
            qval = __bfloat162float(q_src[tid]) *
                   __bfloat162float(__ldg(q_scale + qh * kHeadDim + tid));
            const float sq = warp_sum(qval * qval);
            if (wlane == 0) { s_qsq[warp] = sq; }
        } else if (has_rb && tid < kHeadDim + kDRel) {
            // Warp 4 lanes 0..15 compute R-clip (+tau) in parallel with Warps 0..3 Q-clip!
            const int r_offset    = 2 * num_q_heads * kHeadDim;
            const auto* rel_scale = static_cast<const __nv_bfloat16*>(fp.rel_clip_scale);
            const __nv_bfloat16* r_src =
                qgrs + static_cast<std::int64_t>(tok) * packed_stride + r_offset + qh * kDRel;
            const float rval = __bfloat162float(r_src[wlane]) *
                               __bfloat162float(__ldg(rel_scale + qh * kDRel + wlane));
            float rsq = rval * rval;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                rsq += __shfl_xor_sync(0x0000FFFFu, rsq, off);
            }
            float ry = rval * fminf(1.0f, fp.rel_clip_threshold / (sqrtf(rsq) + fp.eps));
            if (!kv.is_local) {
                ry = __bfloat162float(__float2bfloat16_rn(ry)) * tau;
            }
            s_r[wlane] = __bfloat162float(__float2bfloat16_rn(ry));
        }
        __syncthreads();

        if (tid < kHeadDim) {
            const float total_qsq = s_qsq[0] + s_qsq[1] + s_qsq[2] + s_qsq[3];
            float qy = qval * fminf(1.0f, fp.qk_clip_threshold / (sqrtf(total_qsq) + fp.eps));
            if (!kv.is_local) {
                qy = __bfloat162float(__float2bfloat16_rn(qy)) * tau;
            }
            s_q_bf16[tid] = __float2bfloat16_rn(qy);
        }
        if (has_rb) {
            const auto* rel_proj = static_cast<const __nv_bfloat16*>(fp.rel_logits_proj);
            for (int idx4 = tid; idx4 < n_d4; idx4 += kWarps * 32) {
                const int dist = (d4_lo + idx4) << 2;
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
                for (int i = 0; i < kDRel; ++i) {
                    const uint2 praw =
                        __ldg(reinterpret_cast<const uint2*>(rel_proj + i * kRelExt + dist));
                    const auto* pb  = reinterpret_cast<const __nv_bfloat162*>(&praw);
                    const float2 f0 = __bfloat1622float2(pb[0]);
                    const float2 f1 = __bfloat1622float2(pb[1]);
                    const float rv  = s_r[i];
                    r0              = fmaf(rv, f0.x, r0);
                    r1              = fmaf(rv, f0.y, r1);
                    r2              = fmaf(rv, f1.x, r2);
                    r3              = fmaf(rv, f1.y, r3);
                }
                smem_u.s_rb[idx4 * 4 + 0] = r0;
                smem_u.s_rb[idx4 * 4 + 1] = r1;
                smem_u.s_rb[idx4 * 4 + 2] = r2;
                smem_u.s_rb[idx4 * 4 + 3] = r3;
            }
        }
        __syncthreads();

        const uint2 qraw = *reinterpret_cast<const uint2*>(s_q_bf16 + d_base);
        const auto* qb   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
        const float2 qf0 = __bfloat1622float2(qb[0]);
        const float2 qf1 = __bfloat1622float2(qb[1]);
        q0               = qf0.x * kAttnScale;
        q1               = qf0.y * kAttnScale;
        q2               = qf1.x * kAttnScale;
        q3               = qf1.y * kAttnScale;
    } else {
        const __nv_bfloat16* qp =
            q + (static_cast<std::int64_t>(tok) * num_q_heads + qh) * kHeadDim + d_base;
        const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(qp));
        const auto* qb   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
        const float2 qf0 = __bfloat1622float2(qb[0]);
        const float2 qf1 = __bfloat1622float2(qb[1]);
        q0               = qf0.x * kAttnScale;
        q1               = qf0.y * kAttnScale;
        q2               = qf1.x * kAttnScale;
        q3               = qf1.y * kAttnScale;
    }

    const float* rb_row =
        FusedPrologue
            ? nullptr
            : (rel_bias + (static_cast<std::int64_t>(tok) * num_q_heads + qh) * kRelExt);

    float m  = -std::numeric_limits<float>::infinity();
    float l  = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    auto update_online = [&](float dot, float2 vf0, float2 vf1) {
        if constexpr (AllowOneExp) {
            // Warp-uniform 1-exp online softmax (halves MUFU.EX2 & FMULs on Volta SFU!)
            if (dot > m) {
                const float alpha =
                    (m == -std::numeric_limits<float>::infinity()) ? 0.0f : __expf(m - dot);
                l  = fmaf(l, alpha, 1.0f);
                a0 = fmaf(a0, alpha, vf0.x);
                a1 = fmaf(a1, alpha, vf0.y);
                a2 = fmaf(a2, alpha, vf1.x);
                a3 = fmaf(a3, alpha, vf1.y);
                m  = dot;
            } else {
                const float p = __expf(dot - m);
                l += p;
                a0 = fmaf(p, vf0.x, a0);
                a1 = fmaf(p, vf0.y, a1);
                a2 = fmaf(p, vf1.x, a2);
                a3 = fmaf(p, vf1.y, a3);
            }
        } else {
            const float new_m = fmaxf(m, dot);
            const float alpha =
                (m == -std::numeric_limits<float>::infinity()) ? 0.0f : __expf(m - new_m);
            const float p = __expf(dot - new_m);
            l             = l * alpha + p;
            a0            = fmaf(p, vf0.x, a0 * alpha);
            a1            = fmaf(p, vf0.y, a1 * alpha);
            a2            = fmaf(p, vf1.x, a2 * alpha);
            a3            = fmaf(p, vf1.y, a3 * alpha);
            m             = new_m;
        }
    };

    int kpos = k_beg + warp;
    if (kv.is_local) {
        const auto* rk_base          = static_cast<const __nv_bfloat16*>(kv.ring_k);
        const auto* rv_base          = static_cast<const __nv_bfloat16*>(kv.ring_v);
        const std::int64_t lane_base = static_cast<std::int64_t>(lane) * kv.ring_cap;
        int slot                     = (kpos < kv.ring_cap) ? kpos : (kpos % kv.ring_cap);
        for (; kpos < k_end; kpos += kWarps) {
            const std::int64_t off =
                ((lane_base + slot) * num_kv_heads + kv_h) * kHeadDim + d_base;
            const uint2 kraw = __ldg(reinterpret_cast<const uint2*>(rk_base + off));
            const uint2 vraw = __ldg(reinterpret_cast<const uint2*>(rv_base + off));
            const auto* kb   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
            const auto* vb   = reinterpret_cast<const __nv_bfloat162*>(&vraw);
            const float2 kf0 = __bfloat1622float2(kb[0]);
            const float2 kf1 = __bfloat1622float2(kb[1]);
            const float2 vf0 = __bfloat1622float2(vb[0]);
            const float2 vf1 = __bfloat1622float2(vb[1]);

            float dot      = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
            dot            = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0);
            const int dist = q_pos - kpos;
            if (dist < kRelExt) {
                dot += FusedPrologue ? smem_u.s_rb[dist - rb_base_dist] : __ldg(rb_row + dist);
            }
            update_online(dot, vf0, vf1);

            slot += kWarps;
            if (slot >= kv.ring_cap) { slot -= kv.ring_cap; }
        }
    } else {
        const auto* pk_base = static_cast<const __nv_bfloat16*>(kv.paged_k);
        const auto* pv_base = static_cast<const __nv_bfloat16*>(kv.paged_v);
        const std::int32_t* bt =
            kv.block_tables + static_cast<std::int64_t>(lane) * kv.max_logical_pages;
        int cached_lpage          = -1;
        std::int64_t page_kv_base = 0;
        for (; kpos < k_end; kpos += kWarps) {
            const int lpage = kpos >> 6;
            if (lpage != cached_lpage) {
                cached_lpage = lpage;
                const int pp = __ldg(bt + lpage);
                page_kv_base = (static_cast<std::int64_t>(pp) * num_kv_heads + kv_h) * kPageSize;
            }
            const std::int64_t off = (page_kv_base + (kpos & 63)) * kHeadDim + d_base;
            const uint2 kraw       = __ldg(reinterpret_cast<const uint2*>(pk_base + off));
            const uint2 vraw       = __ldg(reinterpret_cast<const uint2*>(pv_base + off));
            const auto* kb         = reinterpret_cast<const __nv_bfloat162*>(&kraw);
            const auto* vb         = reinterpret_cast<const __nv_bfloat162*>(&vraw);
            const float2 kf0       = __bfloat1622float2(kb[0]);
            const float2 kf1       = __bfloat1622float2(kb[1]);
            const float2 vf0       = __bfloat1622float2(vb[0]);
            const float2 vf1       = __bfloat1622float2(vb[1]);

            float dot      = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
            dot            = __shfl_sync(0xFFFFFFFFu, warp_sum(dot), 0);
            const int dist = q_pos - kpos;
            if (dist < kRelExt) {
                dot += FusedPrologue ? smem_u.s_rb[dist - rb_base_dist] : __ldg(rb_row + dist);
            }
            update_online(dot, vf0, vf1);
        }
    }

    if constexpr (FusedPrologue) { __syncthreads(); } // finish all smem_u.s_rb reads before s_o writes!
    if (wlane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    smem_u.s_o[warp][d_base + 0] = a0;
    smem_u.s_o[warp][d_base + 1] = a1;
    smem_u.s_o[warp][d_base + 2] = a2;
    smem_u.s_o[warp][d_base + 3] = a3;
    __syncthreads();

    if (eff_splits == 1) {
        if (tid >= kHeadDim) { return; }
        // Fast short-context single-pass finish (ZERO split_scratch, ZERO atomics!)
        const float sink = __bfloat162float(
            __ldg(qgrs + static_cast<std::int64_t>(tok) * packed_stride + sink_offset + qh));
        float gm = sink;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { gm = fmaxf(gm, s_m[w]); }
        float gl = __expf(sink - gm);
        float go = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const float wm = s_m[w];
            if (wm > -std::numeric_limits<float>::infinity()) {
                const float sc = __expf(wm - gm);
                gl += s_l[w] * sc;
                go += smem_u.s_o[w][tid] * sc;
            }
        }
        const float gate_raw = __bfloat162float(__ldg(
            qgrs + static_cast<std::int64_t>(tok) * packed_stride + gate_offset +
            qh * kHeadDim + tid));
        const float gate_sig = 1.0f / (1.0f + __expf(-gate_raw));
        out[(static_cast<std::int64_t>(tok) * num_q_heads + qh) * kHeadDim + tid] =
            __float2bfloat16_rn((go / gl) * gate_sig);
        return;
    }

    // Multi-split path: write partial (go, gm, gl) to L2-hot split_scratch, Last CTA finishes!
    if (tid < kHeadDim) {
        float gm = -std::numeric_limits<float>::infinity();
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { gm = fmaxf(gm, s_m[w]); }
        float gl = 0.0f;
        float go = 0.0f;
        if (gm > -std::numeric_limits<float>::infinity()) {
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                const float wm = s_m[w];
                if (wm > -std::numeric_limits<float>::infinity()) {
                    const float sc = __expf(wm - gm);
                    gl += s_l[w] * sc;
                    go += smem_u.s_o[w][tid] * sc;
                }
            }
        }
        float* dst = split_scratch +
                     ((static_cast<std::int64_t>(tok) * num_q_heads + qh) * num_splits + split_id) *
                         kSpStride;
        dst[tid] = go;
        if (tid == 0) {
            dst[kHeadDim]     = gm;
            dst[kHeadDim + 1] = gl;
        }
    }

    __threadfence();
    __syncthreads();
    const int done_idx = tok * num_q_heads + qh;
    if (tid == 0) {
        s_is_last = (atomicAdd(split_done + done_idx, 1) == eff_splits - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) { return; }
    if (tid == 0) { split_done[done_idx] = 0; }

    // Warp 0 loads (m, l) ONCE per split and computes scale factors & inv_l into SMEM!
    const float* base = split_scratch +
                        (static_cast<std::int64_t>(tok) * num_q_heads + qh) * num_splits * kSpStride;
    if (warp == 0) {
        const float sink = __bfloat162float(
            __ldg(qgrs + static_cast<std::int64_t>(tok) * packed_stride + sink_offset + qh));
        const float my_m = (wlane < eff_splits)
                               ? ld_cg_f32_vol(base + wlane * kSpStride + kHeadDim)
                               : -std::numeric_limits<float>::infinity();
        const float my_l = (wlane < eff_splits)
                               ? ld_cg_f32_vol(base + wlane * kSpStride + kHeadDim + 1)
                               : 0.0f;
        float gm = fmaxf(sink, my_m);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
        }
        const float sc =
            (wlane < eff_splits && my_m > -std::numeric_limits<float>::infinity())
                ? __expf(my_m - gm)
                : 0.0f;
        if (wlane < eff_splits) { s_sc[wlane] = sc; }
        const float gl = __expf(sink - gm) + warp_sum(my_l * sc);
        if (wlane == 0) { s_inv_l = 1.0f / gl; }
    }
    __syncthreads();

    if (tid >= kHeadDim) { return; }
    float go = 0.0f;
    for (int s = 0; s < eff_splits; ++s) {
        const float sc = s_sc[s];
        if (sc > 0.0f) { go = fmaf(ld_cg_f32_vol(base + s * kSpStride + tid), sc, go); }
    }
    const float gate_raw = __bfloat162float(__ldg(
        qgrs + static_cast<std::int64_t>(tok) * packed_stride + gate_offset +
        qh * kHeadDim + tid));
    const float gate_sig = 1.0f / (1.0f + __expf(-gate_raw));
    out[(static_cast<std::int64_t>(tok) * num_q_heads + qh) * kHeadDim + tid] =
        __float2bfloat16_rn((go * s_inv_l) * gate_sig);
}

// ============================================================================
// 5. GQA-3 Single-CTA uint4 16-Thread Subwarp 2-Phase Decode / Verify Attention
//    - Grid: (num_kv_heads, total_tokens, num_splits), Block: 128 threads (8 subwarps of 16).
//    - Shares each 16B (uint4 = 8 BF16) K/V load across all 3 Q-heads -> 3x less HBM2 KV traffic!
//    - 2-phase inner loop: Phase 1 (dist >= 1024, zero branch / zero rel_bias) + Phase 2 tail.
//    - 4-token score batching + base-2 ex2.approx.ftz.f32 block-delayed rescaling (4x fewer rescales).
//    - SMEM block_table preload (256 pages = 16,384 tokens/split) + Last-CTA 3-warp parallel reduce.
// ============================================================================

template <int kWarps, bool FusedPrologue, bool IsInt8 = false>
__global__ __launch_bounds__(kWarps * 32, 4) void attn_kvhead_gqa3_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qgrs,
    const float* __restrict__ rel_bias, Inkling2KvTarget kv,
    const std::int32_t* __restrict__ lane_ids, const std::int32_t* __restrict__ q_positions,
    int q_per_lane, int packed_stride, int gate_offset, int sink_offset, int num_q_heads,
    int num_kv_heads, int swa_window, int num_splits, int min_split_k,
    float* __restrict__ split_scratch, std::int32_t* __restrict__ split_done,
    __nv_bfloat16* __restrict__ out, Inkling2AttnFusedPrologueArgs fp) {
    constexpr int kThreads  = kWarps * 32;
    constexpr int kSubwarps = kWarps * 2;
    constexpr int kSpStride = kHeadDim + 4; // 132 floats (16-byte aligned)

    const int kv_h     = blockIdx.x;
    const int tok      = blockIdx.y;
    const int split_id = blockIdx.z;

    const int q_pos      = q_positions[tok];
    const int kv_start   = kv.is_local ? max(0, q_pos - swa_window + 1) : 0;
    const int kv_end     = q_pos + 1;
    const int total_k    = kv_end - kv_start;
    const int eff_splits = max(1, min(num_splits, (total_k + min_split_k - 1) / min_split_k));
    if (split_id >= eff_splits) { return; }

    const int b           = tok / q_per_lane;
    const int lane        = lane_ids[b];
    const int chunk       = (total_k + eff_splits - 1) / eff_splits;
    const int k_beg       = kv_start + split_id * chunk;
    const int k_end       = min(kv_end, k_beg + chunk);
    const int q_head_base = kv_h * 3;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int wlane  = tid & 31;
    const int sw     = tid >> 4; // 0..kSubwarps-1
    const int slane  = tid & 15; // 0..15
    const int d_base = slane * 8;

    __shared__ float s_m[3][kSubwarps];
    __shared__ float s_l[3][kSubwarps];
    __shared__ float s_sc[3][32];
    __shared__ float s_inv_l[3];
    __shared__ int s_is_last;
    __shared__ int s_bt[256];
    __shared__ float s_qsq[FusedPrologue ? 3 : 1][FusedPrologue ? 4 : 1];
    alignas(16) __shared__ __nv_bfloat16 s_q_bf16[FusedPrologue ? 3 : 1][FusedPrologue ? kHeadDim : 1];
    __shared__ float s_r[FusedPrologue ? 3 : 1][FusedPrologue ? kDRel : 1];
    __shared__ union {
        float s_rb[FusedPrologue ? 3 : 1][FusedPrologue ? kRelExt : 1];
        float s_o[3][kSubwarps][kHeadDim];
    } smem_u;

    // Preload global paged block_table slice into SMEM (up to 256 pages = 16,384 tokens/split!)
    const std::int32_t* bt =
        kv.is_local ? nullptr
                    : (kv.block_tables + static_cast<std::int64_t>(lane) * kv.max_logical_pages);
    const int lp_beg     = (!kv.is_local && k_beg < k_end) ? (k_beg >> 6) : 0;
    const int lp_end     = (!kv.is_local && k_beg < k_end) ? ((k_end - 1) >> 6) : -1;
    const int num_pages  = lp_end - lp_beg + 1;
    const bool use_sm_bt = (!kv.is_local && num_pages > 0 && num_pages <= 256);
    if (use_sm_bt) {
        for (int i = tid; i < num_pages; i += kThreads) { s_bt[i] = __ldg(bt + lp_beg + i); }
    }

    float q_reg[3][8];
    int rb_base_dist = 0;

    if constexpr (FusedPrologue) {
        const int d_lo    = (k_beg < k_end) ? max(0, q_pos - (k_end - 1)) : kRelExt;
        const int d_hi    = (k_beg < k_end) ? min(kRelExt - 1, q_pos - k_beg) : -1;
        const bool has_rb = (d_lo <= d_hi);
        const int d4_lo   = has_rb ? (d_lo >> 2) : 0;
        const int n_d4    = has_rb ? ((d_hi >> 2) - d4_lo + 1) : 0;
        rb_base_dist      = d4_lo << 2;

        const float tau =
            kv.is_local
                ? 1.0f
                : (1.0f + fp.log_alpha *
                              logf(fmaxf(1.0f, static_cast<float>(q_pos + 1) / fp.log_floor)));

        float qval[3];
        const auto* q_scale = static_cast<const __nv_bfloat16*>(fp.q_clip_scale);
        if (tid < kHeadDim) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                const int qh = q_head_base + g;
                const __nv_bfloat16* q_src =
                    qgrs + static_cast<std::int64_t>(tok) * packed_stride + qh * kHeadDim;
                qval[g] = __bfloat162float(q_src[tid]) *
                          __bfloat162float(__ldg(q_scale + qh * kHeadDim + tid));
                const float sq = warp_sum(qval[g] * qval[g]);
                if (wlane == 0) { s_qsq[g][warp] = sq; }
            }
        }
        // R-clip for all 3 Q-heads in parallel across warps 0..1 (subwarps 0,1,2 -> g=0,1,2; subwarp 3 dummy)
        if (has_rb && tid < 64) {
            const int rg          = sw; // 0..3
            const int ri          = slane;
            const int r_offset    = 2 * num_q_heads * kHeadDim;
            const auto* rel_scale = static_cast<const __nv_bfloat16*>(fp.rel_clip_scale);
            float rval            = 0.0f;
            if (rg < 3) {
                const int qh = q_head_base + rg;
                const __nv_bfloat16* r_src =
                    qgrs + static_cast<std::int64_t>(tok) * packed_stride + r_offset + qh * kDRel;
                rval = __bfloat162float(r_src[ri]) *
                       __bfloat162float(__ldg(rel_scale + qh * kDRel + ri));
            }
            const float rsq = subwarp16_sum_all(rval * rval);
            if (rg < 3) {
                float ry = rval * fminf(1.0f, fp.rel_clip_threshold / (sqrtf(rsq) + fp.eps));
                if (!kv.is_local) {
                    ry = __bfloat162float(__float2bfloat16_rn(ry)) * tau;
                }
                s_r[rg][ri] = __bfloat162float(__float2bfloat16_rn(ry));
            }
        }
        __syncthreads();

        if (tid < kHeadDim) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                const float total_qsq = s_qsq[g][0] + s_qsq[g][1] + s_qsq[g][2] + s_qsq[g][3];
                float qy = qval[g] * fminf(1.0f, fp.qk_clip_threshold / (sqrtf(total_qsq) + fp.eps));
                if (!kv.is_local) {
                    qy = __bfloat162float(__float2bfloat16_rn(qy)) * tau;
                }
                s_q_bf16[g][tid] = __float2bfloat16_rn(qy);
            }
        }
        if (has_rb) {
            // Load rel_proj ONCE per (i, dist) and accumulate all 3 Q-heads simultaneously (3x less traffic!)
            const auto* rel_proj = static_cast<const __nv_bfloat16*>(fp.rel_logits_proj);
            for (int idx4 = tid; idx4 < n_d4; idx4 += kThreads) {
                const int dist = (d4_lo + idx4) << 2;
                float r0[3] = {0.0f, 0.0f, 0.0f};
                float r1[3] = {0.0f, 0.0f, 0.0f};
                float r2[3] = {0.0f, 0.0f, 0.0f};
                float r3[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int i = 0; i < kDRel; ++i) {
                    const uint2 praw =
                        __ldg(reinterpret_cast<const uint2*>(rel_proj + i * kRelExt + dist));
                    const auto* pb  = reinterpret_cast<const __nv_bfloat162*>(&praw);
                    const float2 f0 = __bfloat1622float2(pb[0]);
                    const float2 f1 = __bfloat1622float2(pb[1]);
#pragma unroll
                    for (int g = 0; g < 3; ++g) {
                        const float rv = s_r[g][i];
                        r0[g]          = fmaf(rv, f0.x, r0[g]);
                        r1[g]          = fmaf(rv, f0.y, r1[g]);
                        r2[g]          = fmaf(rv, f1.x, r2[g]);
                        r3[g]          = fmaf(rv, f1.y, r3[g]);
                    }
                }
#pragma unroll
                for (int g = 0; g < 3; ++g) {
                    smem_u.s_rb[g][idx4 * 4 + 0] = r0[g] * kLog2e;
                    smem_u.s_rb[g][idx4 * 4 + 1] = r1[g] * kLog2e;
                    smem_u.s_rb[g][idx4 * 4 + 2] = r2[g] * kLog2e;
                    smem_u.s_rb[g][idx4 * 4 + 3] = r3[g] * kLog2e;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const uint4 qraw = *reinterpret_cast<const uint4*>(s_q_bf16[g] + d_base);
            const auto* qb   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 qf  = __bfloat1622float2(qb[j]);
                q_reg[g][j * 2]     = qf.x * kAttnScaleLog2e;
                q_reg[g][j * 2 + 1] = qf.y * kAttnScaleLog2e;
            }
        }
    } else {
        if (use_sm_bt) { __syncthreads(); }
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const __nv_bfloat16* qp =
                q + (static_cast<std::int64_t>(tok) * num_q_heads + q_head_base + g) * kHeadDim +
                d_base;
            const uint4 qraw = __ldg(reinterpret_cast<const uint4*>(qp));
            const auto* qb   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 qf  = __bfloat1622float2(qb[j]);
                q_reg[g][j * 2]     = qf.x * kAttnScaleLog2e;
                q_reg[g][j * 2 + 1] = qf.y * kAttnScaleLog2e;
            }
        }
    }

    const float* rb_row0 =
        FusedPrologue
            ? nullptr
            : (rel_bias + (static_cast<std::int64_t>(tok) * num_q_heads + q_head_base + 0) * kRelExt);
    const float* rb_row1 =
        FusedPrologue
            ? nullptr
            : (rel_bias + (static_cast<std::int64_t>(tok) * num_q_heads + q_head_base + 1) * kRelExt);
    const float* rb_row2 =
        FusedPrologue
            ? nullptr
            : (rel_bias + (static_cast<std::int64_t>(tok) * num_q_heads + q_head_base + 2) * kRelExt);

    float m[3] = {-std::numeric_limits<float>::infinity(),
                  -std::numeric_limits<float>::infinity(),
                  -std::numeric_limits<float>::infinity()};
    float l[3] = {0.0f, 0.0f, 0.0f};
    float acc[3][8];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { acc[g][e] = 0.0f; }
    }

    const auto* rk_base          = static_cast<const __nv_bfloat16*>(kv.ring_k);
    const auto* rv_base          = static_cast<const __nv_bfloat16*>(kv.ring_v);
    const auto* pk_base          = static_cast<const __nv_bfloat16*>(kv.paged_k);
    const auto* pv_base          = static_cast<const __nv_bfloat16*>(kv.paged_v);
    const auto* pk_i8_base       = static_cast<const std::int8_t*>(kv.paged_k);
    const auto* pv_i8_base       = static_cast<const std::int8_t*>(kv.paged_v);
    const auto* ks_h_base        = static_cast<const half*>(kv.paged_k_scales);
    const auto* vs_h_base        = static_cast<const half*>(kv.paged_v_scales);
    const std::int64_t lane_base = static_cast<std::int64_t>(lane) * kv.ring_cap;
    const int grp_i8             = slane >> 3;

    auto get_kv_tok = [&](int pos) -> std::int64_t {
        if constexpr (!IsInt8) {
            if (kv.is_local) {
                const int slot = ((kv.ring_cap & (kv.ring_cap - 1)) == 0)
                                     ? (pos & (kv.ring_cap - 1))
                                     : (pos % kv.ring_cap);
                return (lane_base + slot) * num_kv_heads + kv_h;
            }
        }
        const int lpage = pos >> 6;
        const int pp    = use_sm_bt ? s_bt[lpage - lp_beg] : __ldg(bt + lpage);
        return (static_cast<std::int64_t>(pp) * num_kv_heads + kv_h) * kPageSize + (pos & 63);
    };

    auto load_kv_u4 = [&](const __nv_bfloat16* ptr) -> uint4 {
        if (!kv.is_local && q_per_lane == 1) {
            return ld_cs_u4_attn(ptr);
        }
        return __ldg(reinterpret_cast<const uint4*>(ptr));
    };

    auto load_kv_u2 = [&](const std::int8_t* ptr) -> uint2 {
        if (q_per_lane == 1) {
            return ld_cs_u2_attn(ptr);
        }
        return __ldg(reinterpret_cast<const uint2*>(ptr));
    };

    auto run_phase = [&]<bool HasRelBias>(int ph_beg, int ph_end) {
        const int ph_len  = ph_end - ph_beg;
        if (ph_len <= 0) { return; }
        const int n_full4 = ph_len >> 2;

        // 4-token score batching + block-delayed online softmax (4x fewer rescales & SFU ops!)
        for (int b4 = sw; b4 < n_full4; b4 += kSubwarps) {
            const int kbase = ph_beg + (b4 << 2);
            std::int64_t toks[4];
            if ((IsInt8 || !kv.is_local) && ((kbase & 63) <= 60)) {
                // Fast contiguous-page path: 1 SMEM block_table lookup for all 4 KV tokens!
                const int lpage = kbase >> 6;
                const int pp    = use_sm_bt ? s_bt[lpage - lp_beg] : __ldg(bt + lpage);
                const std::int64_t base_tok =
                    (static_cast<std::int64_t>(pp) * num_kv_heads + kv_h) * kPageSize +
                    (kbase & 63);
                toks[0] = base_tok;
                toks[1] = base_tok + 1;
                toks[2] = base_tok + 2;
                toks[3] = base_tok + 3;
            } else {
                toks[0] = get_kv_tok(kbase + 0);
                toks[1] = get_kv_tok(kbase + 1);
                toks[2] = get_kv_tok(kbase + 2);
                toks[3] = get_kv_tok(kbase + 3);
            }

            [[maybe_unused]] const __nv_bfloat16* k_src_base = kv.is_local ? rk_base : pk_base;
            [[maybe_unused]] const __nv_bfloat16* v_src_base = kv.is_local ? rv_base : pv_base;

            float dots[3][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 k0, k1, k2, k3;
                [[maybe_unused]] float k_sc = 1.0f;
                if constexpr (IsInt8) {
                    const uint2 kraw = load_kv_u2(pk_i8_base + toks[j] * kHeadDim + d_base);
                    k_sc             = __half2float(__ldg(ks_h_base + toks[j] * 2 + grp_i8));
                    i8x4_to_f4(kraw.x, k0.x, k0.y, k1.x, k1.y);
                    i8x4_to_f4(kraw.y, k2.x, k2.y, k3.x, k3.y);
                } else {
                    const uint4 kraw = load_kv_u4(k_src_base + toks[j] * kHeadDim + d_base);
                    const auto* kb   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                    k0               = __bfloat1622float2(kb[0]);
                    k1               = __bfloat1622float2(kb[1]);
                    k2               = __bfloat1622float2(kb[2]);
                    k3               = __bfloat1622float2(kb[3]);
                }

#pragma unroll
                for (int g = 0; g < 3; ++g) {
                    float d = q_reg[g][0] * k0.x + q_reg[g][1] * k0.y;
                    d       = fmaf(q_reg[g][2], k1.x, d);
                    d       = fmaf(q_reg[g][3], k1.y, d);
                    d       = fmaf(q_reg[g][4], k2.x, d);
                    d       = fmaf(q_reg[g][5], k2.y, d);
                    d       = fmaf(q_reg[g][6], k3.x, d);
                    d       = fmaf(q_reg[g][7], k3.y, d);
                    if constexpr (IsInt8) { d *= k_sc; }
                    d = subwarp16_sum_all(d);
                    if constexpr (HasRelBias) {
                        const int dist = q_pos - (kbase + j);
                        if constexpr (FusedPrologue) {
                            d += smem_u.s_rb[g][dist - rb_base_dist];
                        } else {
                            const float* rb = (g == 0) ? rb_row0 : ((g == 1) ? rb_row1 : rb_row2);
                            d               = fmaf(__ldg(rb + dist), kLog2e, d);
                        }
                    }
                    dots[g][j] = d;
                }
            }

            float p[3][4];
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                const float bm    = fmaxf(fmaxf(dots[g][0], dots[g][1]), fmaxf(dots[g][2], dots[g][3]));
                const float new_m = fmaxf(m[g], bm);
                const float alpha =
                    (m[g] == -std::numeric_limits<float>::infinity()) ? 0.0f : exp2f_approx(m[g] - new_m);
                p[g][0] = exp2f_approx(dots[g][0] - new_m);
                p[g][1] = exp2f_approx(dots[g][1] - new_m);
                p[g][2] = exp2f_approx(dots[g][2] - new_m);
                p[g][3] = exp2f_approx(dots[g][3] - new_m);
                l[g]    = l[g] * alpha + ((p[g][0] + p[g][1]) + (p[g][2] + p[g][3]));
                if (alpha != 1.0f) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { acc[g][e] *= alpha; }
                }
                m[g] = new_m;
            }

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 v0, v1, v2, v3;
                float v_sc = 1.0f;
                if constexpr (IsInt8) {
                    const uint2 vraw = load_kv_u2(pv_i8_base + toks[j] * kHeadDim + d_base);
                    v_sc             = __half2float(__ldg(vs_h_base + toks[j] * 2 + grp_i8));
                    i8x4_to_f4(vraw.x, v0.x, v0.y, v1.x, v1.y);
                    i8x4_to_f4(vraw.y, v2.x, v2.y, v3.x, v3.y);
                } else {
                    const uint4 vraw = load_kv_u4(v_src_base + toks[j] * kHeadDim + d_base);
                    const auto* vb   = reinterpret_cast<const __nv_bfloat162*>(&vraw);
                    v0               = __bfloat1622float2(vb[0]);
                    v1               = __bfloat1622float2(vb[1]);
                    v2               = __bfloat1622float2(vb[2]);
                    v3               = __bfloat1622float2(vb[3]);
                }
#pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const float pj = IsInt8 ? (p[g][j] * v_sc) : p[g][j];
                    acc[g][0]      = fmaf(pj, v0.x, acc[g][0]);
                    acc[g][1]      = fmaf(pj, v0.y, acc[g][1]);
                    acc[g][2]      = fmaf(pj, v1.x, acc[g][2]);
                    acc[g][3]      = fmaf(pj, v1.y, acc[g][3]);
                    acc[g][4]      = fmaf(pj, v2.x, acc[g][4]);
                    acc[g][5]      = fmaf(pj, v2.y, acc[g][5]);
                    acc[g][6]      = fmaf(pj, v3.x, acc[g][6]);
                    acc[g][7]      = fmaf(pj, v3.y, acc[g][7]);
                }
            }
        }

        // Remaining 0..3 tail tokens (at most 1 token per subwarp 0..2)
        const int tail_pos = ph_beg + (n_full4 << 2) + sw;
        if (tail_pos < ph_end) {
            const std::int64_t tok_idx                       = get_kv_tok(tail_pos);
            [[maybe_unused]] const __nv_bfloat16* k_src_base = kv.is_local ? rk_base : pk_base;
            [[maybe_unused]] const __nv_bfloat16* v_src_base = kv.is_local ? rv_base : pv_base;
            float2 k0, k1, k2, k3, v0, v1, v2, v3;
            [[maybe_unused]] float k_sc = 1.0f, v_sc = 1.0f;
            if constexpr (IsInt8) {
                const uint2 kraw = load_kv_u2(pk_i8_base + tok_idx * kHeadDim + d_base);
                const uint2 vraw = load_kv_u2(pv_i8_base + tok_idx * kHeadDim + d_base);
                k_sc             = __half2float(__ldg(ks_h_base + tok_idx * 2 + grp_i8));
                v_sc             = __half2float(__ldg(vs_h_base + tok_idx * 2 + grp_i8));
                i8x4_to_f4(kraw.x, k0.x, k0.y, k1.x, k1.y);
                i8x4_to_f4(kraw.y, k2.x, k2.y, k3.x, k3.y);
                i8x4_to_f4(vraw.x, v0.x, v0.y, v1.x, v1.y);
                i8x4_to_f4(vraw.y, v2.x, v2.y, v3.x, v3.y);
            } else {
                const uint4 kraw = load_kv_u4(k_src_base + tok_idx * kHeadDim + d_base);
                const uint4 vraw = load_kv_u4(v_src_base + tok_idx * kHeadDim + d_base);
                const auto* kb   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
                const auto* vb   = reinterpret_cast<const __nv_bfloat162*>(&vraw);
                k0 = __bfloat1622float2(kb[0]); k1 = __bfloat1622float2(kb[1]);
                k2 = __bfloat1622float2(kb[2]); k3 = __bfloat1622float2(kb[3]);
                v0 = __bfloat1622float2(vb[0]); v1 = __bfloat1622float2(vb[1]);
                v2 = __bfloat1622float2(vb[2]); v3 = __bfloat1622float2(vb[3]);
            }
            const int dist = q_pos - tail_pos;
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                float d = q_reg[g][0] * k0.x + q_reg[g][1] * k0.y;
                d       = fmaf(q_reg[g][2], k1.x, d);
                d       = fmaf(q_reg[g][3], k1.y, d);
                d       = fmaf(q_reg[g][4], k2.x, d);
                d       = fmaf(q_reg[g][5], k2.y, d);
                d       = fmaf(q_reg[g][6], k3.x, d);
                d       = fmaf(q_reg[g][7], k3.y, d);
                if constexpr (IsInt8) { d *= k_sc; }
                d = subwarp16_sum_all(d);
                if constexpr (HasRelBias) {
                    if constexpr (FusedPrologue) {
                        d += smem_u.s_rb[g][dist - rb_base_dist];
                    } else {
                        const float* rb = (g == 0) ? rb_row0 : ((g == 1) ? rb_row1 : rb_row2);
                        d               = fmaf(__ldg(rb + dist), kLog2e, d);
                    }
                }
                const float new_m = fmaxf(m[g], d);
                const float alpha =
                    (m[g] == -std::numeric_limits<float>::infinity()) ? 0.0f : exp2f_approx(m[g] - new_m);
                const float pj_raw = exp2f_approx(d - new_m);
                const float pj     = IsInt8 ? (pj_raw * v_sc) : pj_raw;
                l[g]               = l[g] * alpha + pj_raw;
                if (alpha != 1.0f) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) { acc[g][e] *= alpha; }
                }
                acc[g][0] = fmaf(pj, v0.x, acc[g][0]);
                acc[g][1] = fmaf(pj, v0.y, acc[g][1]);
                acc[g][2] = fmaf(pj, v1.x, acc[g][2]);
                acc[g][3] = fmaf(pj, v1.y, acc[g][3]);
                acc[g][4] = fmaf(pj, v2.x, acc[g][4]);
                acc[g][5] = fmaf(pj, v2.y, acc[g][5]);
                acc[g][6] = fmaf(pj, v3.x, acc[g][6]);
                acc[g][7] = fmaf(pj, v3.y, acc[g][7]);
                m[g]      = new_m;
            }
        }
    };

    // 2-Phase split: Phase 1 (dist >= 1024, ZERO branch, ZERO rel_bias) + Phase 2 (dist < 1024)
    const int rb_start = max(k_beg, q_pos - kRelExt + 1);
    const int k_p1_end = min(k_end, rb_start);
    const int k_p2_beg = max(k_beg, rb_start);
    if (!kv.is_local && k_beg < k_p1_end) {
        run_phase.template operator()<false>(k_beg, k_p1_end);
    }
    if (k_p2_beg < k_end) {
        run_phase.template operator()<true>(k_p2_beg, k_end);
    }

    if constexpr (FusedPrologue) { __syncthreads(); } // finish s_rb reads before s_o writes!
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (slane == 0) {
            s_m[g][sw] = m[g];
            s_l[g][sw] = l[g];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) { smem_u.s_o[g][sw][d_base + e] = acc[g][e]; }
    }
    __syncthreads();

    if (eff_splits == 1) {
        if (tid < kHeadDim) {
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                const int qh = q_head_base + g;
                const float sink_l2 =
                    __bfloat162float(__ldg(qgrs + static_cast<std::int64_t>(tok) * packed_stride +
                                           sink_offset + qh)) *
                    kLog2e;
                float gm = sink_l2;
#pragma unroll
                for (int w = 0; w < kSubwarps; ++w) { gm = fmaxf(gm, s_m[g][w]); }
                float gl = exp2f_approx(sink_l2 - gm);
                float go = 0.0f;
#pragma unroll
                for (int w = 0; w < kSubwarps; ++w) {
                    const float wm = s_m[g][w];
                    if (wm > -std::numeric_limits<float>::infinity()) {
                        const float sc = exp2f_approx(wm - gm);
                        gl += s_l[g][w] * sc;
                        go = fmaf(smem_u.s_o[g][w][tid], sc, go);
                    }
                }
                const float gate_raw = __bfloat162float(
                    __ldg(qgrs + static_cast<std::int64_t>(tok) * packed_stride + gate_offset +
                          qh * kHeadDim + tid));
                const float gate_sig = 1.0f / (1.0f + __expf(-gate_raw));
                out[(static_cast<std::int64_t>(tok) * num_q_heads + qh) * kHeadDim + tid] =
                    __float2bfloat16_rn((go / gl) * gate_sig);
            }
        }
        return;
    }

    // Multi-split: reduce subwarps per Q-head -> split_scratch, Last CTA finishes all 3 Q-heads!
    if (tid < kHeadDim) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const int qh = q_head_base + g;
            float gm     = -std::numeric_limits<float>::infinity();
#pragma unroll
            for (int w = 0; w < kSubwarps; ++w) { gm = fmaxf(gm, s_m[g][w]); }
            float gl = 0.0f;
            float go = 0.0f;
            if (gm > -std::numeric_limits<float>::infinity()) {
#pragma unroll
                for (int w = 0; w < kSubwarps; ++w) {
                    const float wm = s_m[g][w];
                    if (wm > -std::numeric_limits<float>::infinity()) {
                        const float sc = exp2f_approx(wm - gm);
                        gl += s_l[g][w] * sc;
                        go = fmaf(smem_u.s_o[g][w][tid], sc, go);
                    }
                }
            }
            float* dst = split_scratch +
                         ((static_cast<std::int64_t>(tok) * num_q_heads + qh) * num_splits +
                          split_id) *
                             kSpStride;
            dst[tid] = go;
            if (tid == 0) {
                dst[kHeadDim]     = gm; // stored in base-2 log scale
                dst[kHeadDim + 1] = gl;
            }
        }
    }

    __threadfence();
    __syncthreads();
    const int done_idx = tok * num_kv_heads + kv_h;
    if (tid == 0) {
        s_is_last = (atomicAdd(split_done + done_idx, 1) == eff_splits - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) { return; }
    if (tid == 0) { split_done[done_idx] = 0; }

    // Warps 0, 1, 2 compute scale factors & inv_l for Q-heads g = 0, 1, 2 in parallel!
    if (warp < 3) {
        const int g  = warp;
        const int qh = q_head_base + g;
        const float* base =
            split_scratch + (static_cast<std::int64_t>(tok) * num_q_heads + qh) * num_splits * kSpStride;
        const float sink_l2 =
            __bfloat162float(
                __ldg(qgrs + static_cast<std::int64_t>(tok) * packed_stride + sink_offset + qh)) *
            kLog2e;
        const float my_m = (wlane < eff_splits)
                               ? ld_cg_f32_vol(base + wlane * kSpStride + kHeadDim)
                               : -std::numeric_limits<float>::infinity();
        const float my_l = (wlane < eff_splits)
                               ? ld_cg_f32_vol(base + wlane * kSpStride + kHeadDim + 1)
                               : 0.0f;
        float gm = fmaxf(sink_l2, my_m);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
        }
        const float sc = (wlane < eff_splits && my_m > -std::numeric_limits<float>::infinity())
                             ? exp2f_approx(my_m - gm)
                             : 0.0f;
        if (wlane < eff_splits) { s_sc[g][wlane] = sc; }
        const float gl = exp2f_approx(sink_l2 - gm) + warp_sum(my_l * sc);
        if (wlane == 0) { s_inv_l[g] = 1.0f / gl; }
    }
    __syncthreads();

    if (tid >= kHeadDim) { return; }
#pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int qh = q_head_base + g;
        const float* base =
            split_scratch + (static_cast<std::int64_t>(tok) * num_q_heads + qh) * num_splits * kSpStride;
        float go = 0.0f;
        for (int s = 0; s < eff_splits; ++s) {
            const float sc = s_sc[g][s];
            if (sc > 0.0f) { go = fmaf(ld_cg_f32_vol(base + s * kSpStride + tid), sc, go); }
        }
        const float gate_raw = __bfloat162float(
            __ldg(qgrs + static_cast<std::int64_t>(tok) * packed_stride + gate_offset +
                  qh * kHeadDim + tid));
        const float gate_sig = 1.0f / (1.0f + __expf(-gate_raw));
        out[(static_cast<std::int64_t>(tok) * num_q_heads + qh) * kHeadDim + tid] =
            __float2bfloat16_rn((go * s_inv_l[g]) * gate_sig);
    }
}

// ============================================================================
// 6. Volta SM70 Tensor Core GQA-3 x T Verify Attention (q_per_lane in [3..8])
//    - Packs all 3 * q_per_lane (9..24 <= 32) query rows sharing ONE (kv_h, lane)
//      into a single 32x128 Volta MMA Q tile -> 9x..24x less HBM2 KV traffic!
//    - 4 warps (128 threads) split K-blocks [kb=warp] for Q@K^T and D-quarters
//      [ds=warp*4..+3] for P@V -> only ~70 regs/thread (0 spills!), 3 CTAs/SM!
//    - Full Split-KV (up to 32 splits) with Last-CTA parallel reduction & inline FusedPrologue!
// ============================================================================

template <bool FusedPrologue, bool IsInt8 = false>
__global__ __launch_bounds__(128, 3) void attn_verify_gqa3_volta_tc_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ qgrs,
    const float* __restrict__ rel_bias, Inkling2KvTarget kv,
    const std::int32_t* __restrict__ lane_ids, const std::int32_t* __restrict__ q_positions,
    int q_per_lane, int packed_stride, int gate_offset, int sink_offset, int num_q_heads,
    int num_kv_heads, int swa_window, int num_splits, int min_split_k,
    float* __restrict__ split_scratch, std::int32_t* __restrict__ split_done,
    __nv_bfloat16* __restrict__ out, Inkling2AttnFusedPrologueArgs fp) {
    constexpr int kBc         = 32;
    constexpr int kQStrideH2  = 65; // 64 + 1 (0 bank conflicts for volta_load_qp)
    constexpr int kKvStrideH2 = 68; // 64 + 4 (0 bank conflicts for volta_load_k/v)
    constexpr int kPStrideH2  = 17; // 16 + 1 (0 bank conflicts for volta_load_qp)
    constexpr int kSpStride   = kHeadDim + 4;

    const int kv_h     = blockIdx.x;
    const int b        = blockIdx.y;
    const int split_id = blockIdx.z;
    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int wlane    = tid & 31;

    __shared__ int s_qpos[8];
    __shared__ int s_qmin_max[2];
    if (tid < q_per_lane) { s_qpos[tid] = q_positions[b * q_per_lane + tid]; }
    __syncthreads();
    if (tid == 0) {
        int qmin = s_qpos[0];
        int qmax = s_qpos[0];
        for (int v = 1; v < q_per_lane; ++v) {
            qmin = min(qmin, s_qpos[v]);
            qmax = max(qmax, s_qpos[v]);
        }
        s_qmin_max[0] = qmin;
        s_qmin_max[1] = qmax;
    }
    __syncthreads();

    const int q_pos_min  = s_qmin_max[0];
    const int q_pos_max  = s_qmin_max[1];
    const int kv_start   = kv.is_local ? max(0, q_pos_min - swa_window + 1) : 0;
    const int kv_end     = q_pos_max + 1;
    const int total_k    = kv_end - kv_start;
    const int eff_splits = max(1, min(num_splits, (total_k + min_split_k - 1) / min_split_k));
    if (split_id >= eff_splits) { return; }

    const int lane        = lane_ids[b];
    const int chunk       = (total_k + eff_splits - 1) / eff_splits;
    const int k_beg       = kv_start + split_id * chunk;
    const int k_end       = min(kv_end, k_beg + chunk);
    const int m_rows      = 3 * q_per_lane; // 9..24 <= 32
    const int q_head_base = kv_h * 3;

    __shared__ half2 smem_q[32][kQStrideH2];
    __shared__ half2 smem_kv[kBc][kKvStrideH2]; // reused for K then V per tile!
    __shared__ float smem_s[32][33];
    __shared__ half2 smem_p[32][kPStrideH2];
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_alpha[32];
    __shared__ int s_bt[256];
    __shared__ float s_sc[4][32];
    __shared__ float s_inv_l[4];
    __shared__ int s_is_last;
    __shared__ float s_r[FusedPrologue ? 24 : 1][FusedPrologue ? kDRel : 1];

    // Preload global block_table slice into SMEM
    const std::int32_t* bt =
        kv.is_local ? nullptr
                    : (kv.block_tables + static_cast<std::int64_t>(lane) * kv.max_logical_pages);
    const int lp_beg     = (!kv.is_local && k_beg < k_end) ? (k_beg >> 6) : 0;
    const int lp_end     = (!kv.is_local && k_beg < k_end) ? ((k_end - 1) >> 6) : -1;
    const int num_pages  = lp_end - lp_beg + 1;
    const bool use_sm_bt = (!kv.is_local && num_pages > 0 && num_pages <= 256);
    if (use_sm_bt) {
        for (int i = tid; i < num_pages; i += 128) { s_bt[i] = __ldg(bt + lp_beg + i); }
    }

    if (tid < 32) {
        s_m[tid]     = -std::numeric_limits<float>::infinity();
        s_l[tid]     = 0.0f;
        s_alpha[tid] = 1.0f;
    }

    // Step 1: Load Q (and optional inline Q-clip + R-clip) into smem_q[0..31][0..63]
    const bool split_has_rb = (k_beg < k_end) && ((q_pos_min - (k_end - 1)) < kRelExt);
    for (int row = warp; row < 32; row += 4) {
        if (row < m_rows) {
            const int v   = row / 3;
            const int g   = row - v * 3;
            const int tok = b * q_per_lane + v;
            const int qh  = q_head_base + g;
            if constexpr (FusedPrologue) {
                const int q_pos = s_qpos[v];
                const float tau =
                    kv.is_local
                        ? 1.0f
                        : (1.0f +
                           fp.log_alpha *
                               logf(fmaxf(1.0f, static_cast<float>(q_pos + 1) / fp.log_floor)));
                const auto* q_scale = static_cast<const __nv_bfloat16*>(fp.q_clip_scale);
                const __nv_bfloat16* q_src =
                    qgrs + static_cast<std::int64_t>(tok) * packed_stride + qh * kHeadDim +
                    wlane * 4;
                const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(q_src));
                const uint2 sraw = __ldg(reinterpret_cast<const uint2*>(q_scale + qh * kHeadDim + wlane * 4));
                const auto* qb   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                const auto* sb   = reinterpret_cast<const __nv_bfloat162*>(&sraw);
                const float2 qf0 = __bfloat1622float2(qb[0]);
                const float2 qf1 = __bfloat1622float2(qb[1]);
                const float2 sf0 = __bfloat1622float2(sb[0]);
                const float2 sf1 = __bfloat1622float2(sb[1]);
                const float v0   = qf0.x * sf0.x;
                const float v1   = qf0.y * sf0.y;
                const float v2   = qf1.x * sf1.x;
                const float v3   = qf1.y * sf1.y;
                float qsq        = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                qsq              = __shfl_sync(0xFFFFFFFFu, warp_sum(qsq), 0);
                const float qf   = fminf(1.0f, fp.qk_clip_threshold / (sqrtf(qsq) + fp.eps));
                auto finish_q    = [&](float val) -> float {
                    float y = val * qf;
                    if (!kv.is_local) { y = __bfloat162float(__float2bfloat16_rn(y)) * tau; }
                    return __bfloat162float(__float2bfloat16_rn(y)) * kAttnScaleLog2e;
                };
                smem_q[row][wlane * 2 + 0] = __floats2half2_rn(finish_q(v0), finish_q(v1));
                smem_q[row][wlane * 2 + 1] = __floats2half2_rn(finish_q(v2), finish_q(v3));

                if (split_has_rb) {
                    const int r_offset    = 2 * num_q_heads * kHeadDim;
                    const auto* rel_scale = static_cast<const __nv_bfloat16*>(fp.rel_clip_scale);
                    float rval            = 0.0f;
                    if (wlane < kDRel) {
                        const __nv_bfloat16* r_src =
                            qgrs + static_cast<std::int64_t>(tok) * packed_stride + r_offset +
                            qh * kDRel;
                        rval = __bfloat162float(r_src[wlane]) *
                               __bfloat162float(__ldg(rel_scale + qh * kDRel + wlane));
                    }
                    const float rsq = subwarp16_sum_all(rval * rval);
                    if (wlane < kDRel) {
                        float ry = rval * fminf(1.0f, fp.rel_clip_threshold / (sqrtf(rsq) + fp.eps));
                        if (!kv.is_local) {
                            ry = __bfloat162float(__float2bfloat16_rn(ry)) * tau;
                        }
                        s_r[row][wlane] = __bfloat162float(__float2bfloat16_rn(ry));
                    }
                }
            } else {
                const __nv_bfloat16* qp =
                    q + (static_cast<std::int64_t>(tok) * num_q_heads + qh) * kHeadDim + wlane * 4;
                const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(qp));
                const auto* qb   = reinterpret_cast<const __nv_bfloat162*>(&qraw);
                const float2 f0  = __bfloat1622float2(qb[0]);
                const float2 f1  = __bfloat1622float2(qb[1]);
                smem_q[row][wlane * 2 + 0] =
                    __floats2half2_rn(f0.x * kAttnScaleLog2e, f0.y * kAttnScaleLog2e);
                smem_q[row][wlane * 2 + 1] =
                    __floats2half2_rn(f1.x * kAttnScaleLog2e, f1.y * kAttnScaleLog2e);
            }
        } else {
            const half2 z              = __half2half2(__ushort_as_half(0));
            smem_q[row][wlane * 2 + 0] = z;
            smem_q[row][wlane * 2 + 1] = z;
        }
    }
    __syncthreads();

    float o_acc[4][8];
#pragma unroll
    for (int ds = 0; ds < 4; ++ds) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { o_acc[ds][i] = 0.0f; }
    }

    const int r0     = wlane & ~2;
    const int r1     = r0 + 2;
    const int j_base = wlane & 2;

    const auto* rk_base          = static_cast<const __nv_bfloat16*>(kv.ring_k);
    const auto* rv_base          = static_cast<const __nv_bfloat16*>(kv.ring_v);
    const auto* pk_base          = static_cast<const __nv_bfloat16*>(kv.paged_k);
    const auto* pv_base          = static_cast<const __nv_bfloat16*>(kv.paged_v);
    const auto* pk_i8_base       = static_cast<const std::int8_t*>(kv.paged_k);
    const auto* pv_i8_base       = static_cast<const std::int8_t*>(kv.paged_v);
    const auto* ks_h_base        = static_cast<const half*>(kv.paged_k_scales);
    const auto* vs_h_base        = static_cast<const half*>(kv.paged_v_scales);
    const std::int64_t lane_base = static_cast<std::int64_t>(lane) * kv.ring_cap;

    auto get_kv_tok = [&](int pos) -> std::int64_t {
        if constexpr (!IsInt8) {
            if (kv.is_local) {
                const int slot = ((kv.ring_cap & (kv.ring_cap - 1)) == 0)
                                     ? (pos & (kv.ring_cap - 1))
                                     : (pos % kv.ring_cap);
                return (lane_base + slot) * num_kv_heads + kv_h;
            }
        }
        const int lpage = pos >> 6;
        const int pp    = use_sm_bt ? s_bt[lpage - lp_beg] : __ldg(bt + lpage);
        return (static_cast<std::int64_t>(pp) * num_kv_heads + kv_h) * kPageSize + (pos & 63);
    };

    const __nv_bfloat16* k_src_base = kv.is_local ? rk_base : pk_base;
    const __nv_bfloat16* v_src_base = kv.is_local ? rv_base : pv_base;

    // Step 2: Tile loop over K/V [k_beg, k_end) in blocks of kBc = 32
    for (int k_tile = k_beg; k_tile < k_end; k_tile += kBc) {
        const int tile_len = min(kBc, k_end - k_tile);

        // 2a. Load K [tile_len x 128] into smem_kv[32][68] (4 uint4 or uint2 loads/thread)
        for (int idx = tid; idx < 512; idx += 128) {
            const int r  = idx >> 4;
            const int c8 = (idx & 15) * 8;
            const int c2 = (idx & 15) * 4;
            if (r < tile_len) {
                const std::int64_t tidx = get_kv_tok(k_tile + r);
                if constexpr (IsInt8) {
                    const int grp    = (idx >> 3) & 1;
                    const uint2 kraw = ld_cs_u2_attn(pk_i8_base + tidx * kHeadDim + c8);
                    const half2 ksc  = __half2half2(__ldg(ks_h_base + tidx * 2 + grp));
                    i8x4_to_h2_scaled(kraw.x, ksc, smem_kv[r][c2 + 0], smem_kv[r][c2 + 1]);
                    i8x4_to_h2_scaled(kraw.y, ksc, smem_kv[r][c2 + 2], smem_kv[r][c2 + 3]);
                } else {
                    const std::int64_t off = tidx * kHeadDim + c8;
                    const uint4 kraw = kv.is_local ? __ldg(reinterpret_cast<const uint4*>(k_src_base + off))
                                                   : ld_cs_u4_attn(k_src_base + off);
                    const auto* kb   = reinterpret_cast<const __nv_bfloat162*>(&kraw);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 kf    = __bfloat1622float2(kb[j]);
                        smem_kv[r][c2 + j] = __floats2half2_rn(kf.x, kf.y);
                    }
                }
            } else {
                const half2 z = __half2half2(__ushort_as_half(0));
#pragma unroll
                for (int j = 0; j < 4; ++j) { smem_kv[r][c2 + j] = z; }
            }
        }
        __syncthreads();

        // 2b. Q[32x128] @ K[warp*8 .. +7]^T -> S[32x8] via Volta Tensor Cores (FP32 acc)
        float s_tile[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            half2 q_frag[4];
            half2 k_frag[4];
            volta_load_qp(q_frag, &smem_q[0][ks * 4], kQStrideH2);
            volta_load_k(k_frag, &smem_kv[warp * 8][ks * 4], kKvStrideH2);
            volta_mma_qk(s_tile, q_frag, k_frag);
        }
        const int j0           = warp * 8 + j_base;
        smem_s[r0][j0 + 0]     = s_tile[0];
        smem_s[r0][j0 + 1]     = s_tile[1];
        smem_s[r0][j0 + 4]     = s_tile[4];
        smem_s[r0][j0 + 5]     = s_tile[5];
        smem_s[r1][j0 + 0]     = s_tile[2];
        smem_s[r1][j0 + 1]     = s_tile[3];
        smem_s[r1][j0 + 4]     = s_tile[6];
        smem_s[r1][j0 + 5]     = s_tile[7];
        __syncthreads();

        // 2c. Load V [tile_len x 128] into reused smem_kv[32][68]
        for (int idx = tid; idx < 512; idx += 128) {
            const int r  = idx >> 4;
            const int c8 = (idx & 15) * 8;
            const int c2 = (idx & 15) * 4;
            if (r < tile_len) {
                const std::int64_t tidx = get_kv_tok(k_tile + r);
                if constexpr (IsInt8) {
                    const int grp    = (idx >> 3) & 1;
                    const uint2 vraw = ld_cs_u2_attn(pv_i8_base + tidx * kHeadDim + c8);
                    const half2 vsc  = __half2half2(__ldg(vs_h_base + tidx * 2 + grp));
                    i8x4_to_h2_scaled(vraw.x, vsc, smem_kv[r][c2 + 0], smem_kv[r][c2 + 1]);
                    i8x4_to_h2_scaled(vraw.y, vsc, smem_kv[r][c2 + 2], smem_kv[r][c2 + 3]);
                } else {
                    const std::int64_t off = tidx * kHeadDim + c8;
                    const uint4 vraw = kv.is_local ? __ldg(reinterpret_cast<const uint4*>(v_src_base + off))
                                                   : ld_cs_u4_attn(v_src_base + off);
                    const auto* vb   = reinterpret_cast<const __nv_bfloat162*>(&vraw);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 vf    = __bfloat1622float2(vb[j]);
                        smem_kv[r][c2 + j] = __floats2half2_rn(vf.x, vf.y);
                    }
                }
            } else {
                const half2 z = __half2half2(__ushort_as_half(0));
#pragma unroll
                for (int j = 0; j < 4; ++j) { smem_kv[r][c2 + j] = z; }
            }
        }

        // 2d. Optional masking & relative bias (skipped completely on >93% of global tiles!)
        const bool need_mask = (tile_len < kBc) || (k_tile + tile_len - 1 > q_pos_min) ||
                               (kv.is_local && (q_pos_max - k_tile >= swa_window));
        const bool need_rb = split_has_rb && ((q_pos_min - (k_tile + tile_len - 1)) < kRelExt);

        if (need_mask || need_rb) {
            const int total_vj = q_per_lane * kBc;
            for (int vj = tid; vj < total_vj; vj += 128) {
                const int v     = vj >> 5;
                const int j     = vj & 31;
                const int q_pos = s_qpos[v];
                const int dist  = q_pos - (k_tile + j);
                const int rbase = v * 3;
                if (j >= tile_len || dist < 0 || (kv.is_local && dist >= swa_window)) {
                    smem_s[rbase + 0][j] = -std::numeric_limits<float>::infinity();
                    smem_s[rbase + 1][j] = -std::numeric_limits<float>::infinity();
                    smem_s[rbase + 2][j] = -std::numeric_limits<float>::infinity();
                } else if (need_rb && dist < kRelExt) {
                    if constexpr (FusedPrologue) {
                        const auto* rel_proj = static_cast<const __nv_bfloat16*>(fp.rel_logits_proj);
                        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
#pragma unroll
                        for (int i = 0; i < kDRel; ++i) {
                            const float pv = __bfloat162float(__ldg(rel_proj + i * kRelExt + dist));
                            b0             = fmaf(s_r[rbase + 0][i], pv, b0);
                            b1             = fmaf(s_r[rbase + 1][i], pv, b1);
                            b2             = fmaf(s_r[rbase + 2][i], pv, b2);
                        }
                        smem_s[rbase + 0][j] = fmaf(b0, kLog2e, smem_s[rbase + 0][j]);
                        smem_s[rbase + 1][j] = fmaf(b1, kLog2e, smem_s[rbase + 1][j]);
                        smem_s[rbase + 2][j] = fmaf(b2, kLog2e, smem_s[rbase + 2][j]);
                    } else {
                        const int tok = b * q_per_lane + v;
#pragma unroll
                        for (int g = 0; g < 3; ++g) {
                            const float rb = __ldg(
                                rel_bias +
                                (static_cast<std::int64_t>(tok) * num_q_heads + q_head_base + g) *
                                    kRelExt +
                                dist);
                            smem_s[rbase + g][j] = fmaf(rb, kLog2e, smem_s[rbase + g][j]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // 2e. Parallel 32-row tile-wise online softmax (4 threads/row, 2 shuffles, 0 bank conflicts!)
        {
            const int s_row   = tid >> 2;
            const int s_col4  = tid & 3;
            const int j_start = s_col4 * 8;
            float sv[8];
            float tm = -std::numeric_limits<float>::infinity();
            if (s_row < m_rows) {
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    sv[c] = smem_s[s_row][j_start + c];
                    tm    = fmaxf(tm, sv[c]);
                }
            }
            // All 32 lanes in every warp execute shuffles unconditionally (no SM70 divergence!)
            tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, 1, 4));
            tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, 2, 4));

            float tl    = 0.0f;
            float alpha = 1.0f;
            float new_m = -std::numeric_limits<float>::infinity();
            if (s_row < m_rows) {
                const float old_m = s_m[s_row];
                if (tm > -std::numeric_limits<float>::infinity()) {
                    new_m = fmaxf(old_m, tm);
                    alpha = (old_m == -std::numeric_limits<float>::infinity())
                                ? 0.0f
                                : exp2f_approx(old_m - new_m);
                    float pv[8];
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        pv[c] = exp2f_approx(sv[c] - new_m);
                        tl += pv[c];
                    }
                    smem_p[s_row][s_col4 * 4 + 0] = __floats2half2_rn(pv[0], pv[1]);
                    smem_p[s_row][s_col4 * 4 + 1] = __floats2half2_rn(pv[2], pv[3]);
                    smem_p[s_row][s_col4 * 4 + 2] = __floats2half2_rn(pv[4], pv[5]);
                    smem_p[s_row][s_col4 * 4 + 3] = __floats2half2_rn(pv[6], pv[7]);
                } else {
                    new_m         = old_m;
                    const half2 z = __half2half2(__ushort_as_half(0));
                    smem_p[s_row][s_col4 * 4 + 0] = z;
                    smem_p[s_row][s_col4 * 4 + 1] = z;
                    smem_p[s_row][s_col4 * 4 + 2] = z;
                    smem_p[s_row][s_col4 * 4 + 3] = z;
                }
            } else {
                const half2 z                 = __half2half2(__ushort_as_half(0));
                smem_p[s_row][s_col4 * 4 + 0] = z;
                smem_p[s_row][s_col4 * 4 + 1] = z;
                smem_p[s_row][s_col4 * 4 + 2] = z;
                smem_p[s_row][s_col4 * 4 + 3] = z;
            }
            tl += __shfl_xor_sync(0xFFFFFFFFu, tl, 1, 4);
            tl += __shfl_xor_sync(0xFFFFFFFFu, tl, 2, 4);
            if (s_col4 == 0) {
                if (s_row < m_rows) {
                    s_m[s_row]     = new_m;
                    s_l[s_row]     = s_l[s_row] * alpha + tl;
                    s_alpha[s_row] = alpha;
                } else {
                    s_alpha[s_row] = 1.0f;
                }
            }
        }
        __syncthreads();

        // 2f. Rescale o_acc[4][8] & compute O += P[32x32] @ V[32x32_slice] via Volta Tensor Cores!
        const float a0 = s_alpha[r0];
        const float a1 = s_alpha[r1];
        if (a0 != 1.0f) {
#pragma unroll
            for (int ds = 0; ds < 4; ++ds) {
                o_acc[ds][0] *= a0;
                o_acc[ds][1] *= a0;
                o_acc[ds][4] *= a0;
                o_acc[ds][5] *= a0;
            }
        }
        if (a1 != 1.0f) {
#pragma unroll
            for (int ds = 0; ds < 4; ++ds) {
                o_acc[ds][2] *= a1;
                o_acc[ds][3] *= a1;
                o_acc[ds][6] *= a1;
                o_acc[ds][7] *= a1;
            }
        }
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            half2 p_frag[4];
            volta_load_qp(p_frag, &smem_p[0][kb * 4], kPStrideH2);
#pragma unroll
            for (int ds = 0; ds < 4; ++ds) {
                half2 v_frag[4];
                volta_load_v(v_frag, &smem_kv[kb * 8][(warp * 4 + ds) * 4], kKvStrideH2);
                volta_mma_pv_f32(o_acc[ds], p_frag, v_frag);
            }
        }
        __syncthreads();
    }

    // Step 3: Finish single-split output directly from registers (ZERO scratch / atomics!)
    if (eff_splits == 1) {
        auto write_row_direct = [&](int row, bool hi_half) {
            if (row >= m_rows) { return; }
            const int v   = row / 3;
            const int g   = row - v * 3;
            const int tok = b * q_per_lane + v;
            const int qh  = q_head_base + g;
            const float sink_l2 =
                __bfloat162float(__ldg(qgrs + static_cast<std::int64_t>(tok) * packed_stride +
                                       sink_offset + qh)) *
                kLog2e;
            const float rm = s_m[row];
            const float gm = fmaxf(sink_l2, rm);
            const float sc =
                (rm > -std::numeric_limits<float>::infinity()) ? exp2f_approx(rm - gm) : 0.0f;
            const float gl    = exp2f_approx(sink_l2 - gm) + s_l[row] * sc;
            const float scale = sc / gl;
            const __nv_bfloat16* gp =
                qgrs + static_cast<std::int64_t>(tok) * packed_stride + gate_offset + qh * kHeadDim;
            __nv_bfloat16* op =
                out + (static_cast<std::int64_t>(tok) * num_q_heads + qh) * kHeadDim;
#pragma unroll
            for (int ds = 0; ds < 4; ++ds) {
                const int d0    = (warp * 4 + ds) * 8 + j_base;
                const int d4    = d0 + 4;
                const float2 g0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp + d0)));
                const float2 g4 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(gp + d4)));
                const float o0  = hi_half ? o_acc[ds][2] : o_acc[ds][0];
                const float o1  = hi_half ? o_acc[ds][3] : o_acc[ds][1];
                const float o4  = hi_half ? o_acc[ds][6] : o_acc[ds][4];
                const float o5  = hi_half ? o_acc[ds][7] : o_acc[ds][5];
                *reinterpret_cast<__nv_bfloat162*>(op + d0) = __floats2bfloat162_rn(
                    (o0 * scale) / (1.0f + __expf(-g0.x)), (o1 * scale) / (1.0f + __expf(-g0.y)));
                *reinterpret_cast<__nv_bfloat162*>(op + d4) = __floats2bfloat162_rn(
                    (o4 * scale) / (1.0f + __expf(-g4.x)), (o5 * scale) / (1.0f + __expf(-g4.y)));
            }
        };
        write_row_direct(r0, false);
        write_row_direct(r1, true);
        return;
    }

    // Multi-split: store partial o_acc, m, l to split_scratch; Last CTA finishes all rows!
    auto store_row_split = [&](int row, bool hi_half) {
        if (row >= m_rows) { return; }
        const int v   = row / 3;
        const int g   = row - v * 3;
        const int tok = b * q_per_lane + v;
        const int qh  = q_head_base + g;
        float* dst = split_scratch +
                     ((static_cast<std::int64_t>(tok) * num_q_heads + qh) * num_splits + split_id) *
                         kSpStride;
#pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            const int d0 = (warp * 4 + ds) * 8 + j_base;
            const int d4 = d0 + 4;
            dst[d0 + 0]  = hi_half ? o_acc[ds][2] : o_acc[ds][0];
            dst[d0 + 1]  = hi_half ? o_acc[ds][3] : o_acc[ds][1];
            dst[d4 + 0]  = hi_half ? o_acc[ds][6] : o_acc[ds][4];
            dst[d4 + 1]  = hi_half ? o_acc[ds][7] : o_acc[ds][5];
        }
        if (warp == 0 && j_base == 0) {
            dst[kHeadDim]     = s_m[row];
            dst[kHeadDim + 1] = s_l[row];
        }
    };
    store_row_split(r0, false);
    store_row_split(r1, true);

    __threadfence();
    __syncthreads();
    const int done_idx = b * num_kv_heads + kv_h;
    if (tid == 0) {
        s_is_last = (atomicAdd(split_done + done_idx, 1) == eff_splits - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) { return; }
    if (tid == 0) { split_done[done_idx] = 0; }

    // Last CTA: reduce rows in parallel batches of 4 (1 warp per row for scale factors, all 128t for O)
    for (int row_base = 0; row_base < m_rows; row_base += 4) {
        const int r_w = row_base + warp;
        if (r_w < m_rows) {
            const int v   = r_w / 3;
            const int g   = r_w - v * 3;
            const int tok = b * q_per_lane + v;
            const int qh  = q_head_base + g;
            const float* base =
                split_scratch +
                (static_cast<std::int64_t>(tok) * num_q_heads + qh) * num_splits * kSpStride;
            const float sink_l2 =
                __bfloat162float(__ldg(qgrs + static_cast<std::int64_t>(tok) * packed_stride +
                                       sink_offset + qh)) *
                kLog2e;
            const float my_m = (wlane < eff_splits)
                                   ? ld_cg_f32_vol(base + wlane * kSpStride + kHeadDim)
                                   : -std::numeric_limits<float>::infinity();
            const float my_l = (wlane < eff_splits)
                                   ? ld_cg_f32_vol(base + wlane * kSpStride + kHeadDim + 1)
                                   : 0.0f;
            float gm = fmaxf(sink_l2, my_m);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, off));
            }
            const float sc = (wlane < eff_splits && my_m > -std::numeric_limits<float>::infinity())
                                 ? exp2f_approx(my_m - gm)
                                 : 0.0f;
            if (wlane < eff_splits) { s_sc[warp][wlane] = sc; }
            const float gl = exp2f_approx(sink_l2 - gm) + warp_sum(my_l * sc);
            if (wlane == 0) { s_inv_l[warp] = 1.0f / gl; }
        }
        __syncthreads();

        const int batch_rows = min(4, m_rows - row_base);
        for (int k = 0; k < batch_rows; ++k) {
            const int row = row_base + k;
            const int v   = row / 3;
            const int g   = row - v * 3;
            const int tok = b * q_per_lane + v;
            const int qh  = q_head_base + g;
            const float* base =
                split_scratch +
                (static_cast<std::int64_t>(tok) * num_q_heads + qh) * num_splits * kSpStride;
            float go = 0.0f;
            for (int s = 0; s < eff_splits; ++s) {
                const float sc = s_sc[k][s];
                if (sc > 0.0f) { go = fmaf(ld_cg_f32_vol(base + s * kSpStride + tid), sc, go); }
            }
            const float gate_raw = __bfloat162float(
                __ldg(qgrs + static_cast<std::int64_t>(tok) * packed_stride + gate_offset +
                      qh * kHeadDim + tid));
            const float gate_sig = 1.0f / (1.0f + __expf(-gate_raw));
            out[(static_cast<std::int64_t>(tok) * num_q_heads + qh) * kHeadDim + tid] =
                __float2bfloat16_rn((go * s_inv_l[k]) * gate_sig);
        }
        if (row_base + 4 < m_rows) { __syncthreads(); }
    }
}

void ensure_attn_prefill_carveout_100(cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { return; }
    static std::uint32_t configured_mask = 0;
    const std::uint32_t bit              = 1u << (dev & 31);
    if ((configured_mask & bit) != 0) { return; }
    if (stream != nullptr) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
            return;
        }
    }
    // 96 KB SMEM on Volta SM70 maximizes resident CTAs/SM for prefill, GQA-3, and TC verify kernels
    (void)cudaFuncSetAttribute(attn_prefill_volta_tc_kernel<3, 1, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(attn_prefill_volta_tc_kernel<3, 1, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(attn_prefill_volta_tc_kernel<1, 2, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(attn_prefill_volta_tc_kernel<1, 2, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(attn_kvhead_gqa3_kernel<4, true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(attn_kvhead_gqa3_kernel<4, false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(attn_kvhead_gqa3_kernel<4, true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(attn_kvhead_gqa3_kernel<4, false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(attn_verify_gqa3_volta_tc_kernel<true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(attn_verify_gqa3_volta_tc_kernel<false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(attn_verify_gqa3_volta_tc_kernel<true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(attn_verify_gqa3_volta_tc_kernel<false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    configured_mask |= bit;
}

} // namespace

void inkling2_attn_prologue(const Tensor& q_gate_r_sink, const Tensor& k_in, const Tensor& v_in,
                            const Tensor& q_clip_scale, const Tensor& rel_clip_scale,
                            const Tensor& rel_logits_proj, const std::int32_t* positions,
                            const std::int32_t* lane_ids, std::int32_t tokens,
                            std::int32_t num_q_heads, std::int32_t num_kv_heads,
                            const Inkling2KvTarget& kv, bool is_local, float qk_clip_threshold,
                            float rel_clip_threshold, float log_floor, float log_alpha, float eps,
                            Tensor& q_out, Tensor& rel_bias_out, cudaStream_t stream,
                            const Inkling2AttnSconvArgs* sconv) {
    ensure_attn_prefill_carveout_100(stream);
    const int packed_stride = q_gate_r_sink.ne[0];
    const int q_dim         = num_q_heads * kHeadDim;
    const int r_offset      = 2 * q_dim;
    const dim3 grid(num_q_heads + num_kv_heads, tokens);

    const __nv_bfloat16* kw    = sconv ? static_cast<const __nv_bfloat16*>(sconv->k_weight) : nullptr;
    const __nv_bfloat16* vw    = sconv ? static_cast<const __nv_bfloat16*>(sconv->v_weight) : nullptr;
    const __nv_bfloat16* kdyn  = sconv ? static_cast<const __nv_bfloat16*>(sconv->k_dyn) : nullptr;
    const __nv_bfloat16* vdyn  = sconv ? static_cast<const __nv_bfloat16*>(sconv->v_dyn) : nullptr;
    float* kst                 = sconv ? sconv->k_state_pool : nullptr;
    float* vst                 = sconv ? sconv->v_state_pool : nullptr;
    float* kvst                = sconv ? sconv->k_verify_pool : nullptr;
    float* vvst                = sconv ? sconv->v_verify_pool : nullptr;
    const std::size_t stride   = sconv ? sconv->lane_stride : 0;
    const int qpl              = sconv ? sconv->q_per_lane : 1;
    const int max_v            = sconv ? (sconv->max_verify_len ? sconv->max_verify_len : qpl) : 0;

    auto launch = [&]<int Mode>() {
        attn_prologue_fused_kernel<Mode><<<grid, kHeadDim, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q_gate_r_sink.data),
            static_cast<const __nv_bfloat16*>(k_in.data),
            static_cast<const __nv_bfloat16*>(v_in.data),
            static_cast<const __nv_bfloat16*>(q_clip_scale.data),
            static_cast<const __nv_bfloat16*>(rel_clip_scale.data),
            static_cast<const __nv_bfloat16*>(rel_logits_proj.data), positions, lane_ids, kv,
            packed_stride, r_offset, num_q_heads, num_kv_heads, is_local, qk_clip_threshold,
            rel_clip_threshold, log_floor, log_alpha, eps, static_cast<__nv_bfloat16*>(q_out.data),
            static_cast<float*>(rel_bias_out.data), kw, vw, kdyn, vdyn, kst, vst, kvst, vvst,
            stride, qpl, max_v);
    };

    if (sconv == nullptr) {
        launch.template operator()<0>();
    } else if (!sconv->is_dynamic) {
        if (sconv->k_verify_pool == nullptr) {
            launch.template operator()<1>();
        } else {
            launch.template operator()<2>();
        }
    } else {
        if (sconv->k_verify_pool == nullptr) {
            launch.template operator()<3>();
        } else {
            launch.template operator()<4>();
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_attn_decode_verify(const Tensor& q, const Tensor& q_gate_r_sink,
                                 const Tensor& rel_bias_f32, const Inkling2KvTarget& kv,
                                 const std::int32_t* lane_ids, const std::int32_t* q_positions,
                                 std::int32_t batch_size, std::int32_t q_per_lane,
                                 std::int32_t num_q_heads, std::int32_t num_kv_heads,
                                 std::int32_t swa_window, float* split_scratch,
                                 std::int32_t max_splits, Tensor& out, cudaStream_t stream,
                                 std::int32_t* split_done,
                                 const Inkling2AttnFusedPrologueArgs* fused_pro,
                                 bool prefer_qhead) {
    ensure_attn_prefill_carveout_100(stream);
    const int total_tokens  = batch_size * q_per_lane;
    const int gqa_group     = num_q_heads / num_kv_heads;
    const int packed_stride = q_gate_r_sink.ne[0];
    const int q_dim         = num_q_heads * kHeadDim;
    const int gate_offset   = q_dim;
    const int sink_offset   = 2 * q_dim + num_q_heads * kDRel;
    if (gqa_group != 3) {
        throw std::invalid_argument("inkling2_attn_decode_verify: expected GQA group size 3");
    }

    if (split_done != nullptr && max_splits > 1) {
        const int cap_splits = std::min(max_splits, 32);

        // Hybrid V100 SM70 dispatch:
        // - SWA layers (window <= 1024) and short Global BF16 context (prefer_qhead == true):
        //   Q-head adaptive kernel launches 3x more CTAs (12/tok) and beats GQA-3/TC by 1.3x-2.4x!
        // - Long Global context (prefer_qhead == false) and ALL Global INT8 KV:
        //   GQA-3 (1.6x) / Volta TC Verify (2.6x-4.0x) crush HBM2 KV traffic!
        if (kv.is_local || (!kv.is_int8 && prefer_qhead)) {
            const int base_q_ctas = num_q_heads * total_tokens;
            int num_splits        = 1;
            int min_split_k       = 64;
            if (fused_pro != nullptr) {
                if (base_q_ctas <= 16) {
                    num_splits  = std::min(cap_splits, 16);
                    min_split_k = 32;
                } else if (base_q_ctas <= 48) {
                    num_splits  = kv.is_local ? std::min(cap_splits, 4) : std::min(cap_splits, 8);
                    min_split_k = 64;
                } else {
                    num_splits  = kv.is_local ? std::min(cap_splits, 2) : std::min(cap_splits, 4);
                    min_split_k = 128;
                }
                attn_qhead_adaptive_kernel<8, true, true>
                    <<<dim3(num_q_heads, total_tokens, num_splits), 256, 0, stream>>>(
                        nullptr, static_cast<const __nv_bfloat16*>(q_gate_r_sink.data), nullptr, kv,
                        lane_ids, q_positions, q_per_lane, packed_stride, gate_offset, sink_offset,
                        num_q_heads, num_kv_heads, swa_window, num_splits, min_split_k, split_scratch,
                        split_done, static_cast<__nv_bfloat16*>(out.data), *fused_pro);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (base_q_ctas <= 16) {
                num_splits  = std::min(cap_splits, 16);
                min_split_k = 20;
            } else if (base_q_ctas <= 48) {
                num_splits  = kv.is_local ? std::min(cap_splits, 4) : std::min(cap_splits, 8);
                min_split_k = 64;
            } else {
                num_splits  = kv.is_local ? std::min(cap_splits, 2) : std::min(cap_splits, 4);
                min_split_k = 128;
            }
            Inkling2AttnFusedPrologueArgs empty_fp{};
            if (!kv.is_local && total_tokens >= 2) {
                attn_qhead_adaptive_kernel<4, true, false>
                    <<<dim3(num_q_heads, total_tokens, num_splits), 128, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(q.data),
                        static_cast<const __nv_bfloat16*>(q_gate_r_sink.data),
                        static_cast<const float*>(rel_bias_f32.data), kv, lane_ids, q_positions,
                        q_per_lane, packed_stride, gate_offset, sink_offset, num_q_heads, num_kv_heads,
                        swa_window, num_splits, min_split_k, split_scratch, split_done,
                        static_cast<__nv_bfloat16*>(out.data), empty_fp);
            } else {
                attn_qhead_adaptive_kernel<4, false, false>
                    <<<dim3(num_q_heads, total_tokens, num_splits), 128, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(q.data),
                        static_cast<const __nv_bfloat16*>(q_gate_r_sink.data),
                        static_cast<const float*>(rel_bias_f32.data), kv, lane_ids, q_positions,
                        q_per_lane, packed_stride, gate_offset, sink_offset, num_q_heads, num_kv_heads,
                        swa_window, num_splits, min_split_k, split_scratch, split_done,
                        static_cast<__nv_bfloat16*>(out.data), empty_fp);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        Inkling2AttnFusedPrologueArgs empty_fp{};
        const Inkling2AttnFusedPrologueArgs fp_args = fused_pro ? *fused_pro : empty_fp;

        // Volta Tensor Core GQA-3 x T Verify Attention (q_per_lane in [3..8] -> 9..24 Q rows share 1 KV load!)
        if (q_per_lane >= 3 && q_per_lane <= 8) {
            const int base_tc_ctas = num_kv_heads * batch_size;
            int num_splits         = 1;
            int min_split_k        = 64;
            if (base_tc_ctas <= 8) {
                num_splits  = kv.is_local ? std::min(cap_splits, 16) : std::min(cap_splits, 32);
                min_split_k = 64;
            } else if (base_tc_ctas <= 24) {
                num_splits  = kv.is_local ? std::min(cap_splits, 4) : std::min(cap_splits, 8);
                min_split_k = 128;
            } else {
                num_splits  = kv.is_local ? std::min(cap_splits, 2) : std::min(cap_splits, 4);
                min_split_k = 256;
            }
            const bool use_int8 = (!kv.is_local && kv.is_int8);
            auto launch_tc = [&]<bool Fp, bool I8>() {
                attn_verify_gqa3_volta_tc_kernel<Fp, I8>
                    <<<dim3(num_kv_heads, batch_size, num_splits), 128, 0, stream>>>(
                        Fp ? nullptr : static_cast<const __nv_bfloat16*>(q.data),
                        static_cast<const __nv_bfloat16*>(q_gate_r_sink.data),
                        Fp ? nullptr : static_cast<const float*>(rel_bias_f32.data), kv, lane_ids,
                        q_positions, q_per_lane, packed_stride, gate_offset, sink_offset,
                        num_q_heads, num_kv_heads, swa_window, num_splits, min_split_k,
                        split_scratch, split_done, static_cast<__nv_bfloat16*>(out.data), fp_args);
            };
            if (fused_pro != nullptr) {
                if (use_int8) { launch_tc.template operator()<true, true>(); }
                else { launch_tc.template operator()<true, false>(); }
            } else {
                if (use_int8) { launch_tc.template operator()<false, true>(); }
                else { launch_tc.template operator()<false, false>(); }
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        // GQA-3 Single-CTA uint4/uint2 16-thread subwarp 2-phase Decode / small-Verify Attention
        const int base_kv_ctas = num_kv_heads * total_tokens;
        int num_splits         = 1;
        int min_split_k        = 64;
        if (base_kv_ctas <= 8) {
            num_splits  = kv.is_local ? std::min(cap_splits, 16) : std::min(cap_splits, 32);
            min_split_k = kv.is_local ? 32 : 64;
        } else if (base_kv_ctas <= 24) {
            num_splits  = kv.is_local ? std::min(cap_splits, 4) : std::min(cap_splits, 8);
            min_split_k = 64;
        } else {
            num_splits  = kv.is_local ? std::min(cap_splits, 2) : std::min(cap_splits, 4);
            min_split_k = 128;
        }
        const bool use_int8 = (!kv.is_local && kv.is_int8);
        auto launch_gqa3 = [&]<bool Fp, bool I8>() {
            attn_kvhead_gqa3_kernel<4, Fp, I8>
                <<<dim3(num_kv_heads, total_tokens, num_splits), 128, 0, stream>>>(
                    Fp ? nullptr : static_cast<const __nv_bfloat16*>(q.data),
                    static_cast<const __nv_bfloat16*>(q_gate_r_sink.data),
                    Fp ? nullptr : static_cast<const float*>(rel_bias_f32.data), kv, lane_ids,
                    q_positions, q_per_lane, packed_stride, gate_offset, sink_offset, num_q_heads,
                    num_kv_heads, swa_window, num_splits, min_split_k, split_scratch, split_done,
                    static_cast<__nv_bfloat16*>(out.data), fp_args);
        };
        if (fused_pro != nullptr) {
            if (use_int8) { launch_gqa3.template operator()<true, true>(); }
            else { launch_gqa3.template operator()<true, false>(); }
        } else {
            if (use_int8) { launch_gqa3.template operator()<false, true>(); }
            else { launch_gqa3.template operator()<false, false>(); }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int base_ctas      = num_kv_heads * total_tokens;
    const bool use_single_pass = (max_splits <= 1) || (base_ctas >= 40);
    if (use_single_pass) {
        attn_decode_verify_single_kernel<3, 8>
            <<<dim3(num_kv_heads, total_tokens), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(q_gate_r_sink.data),
                static_cast<const float*>(rel_bias_f32.data), kv, lane_ids, q_positions, batch_size,
                q_per_lane, packed_stride, gate_offset, sink_offset, num_q_heads, num_kv_heads,
                swa_window, static_cast<__nv_bfloat16*>(out.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    int num_splits = std::max(2, std::min(max_splits, (160 + base_ctas - 1) / base_ctas));
    if (kv.is_local) { num_splits = std::min(num_splits, 8); }

    attn_decode_verify_splitk_kernel<3, 4>
        <<<dim3(num_kv_heads, total_tokens, num_splits), 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const float*>(rel_bias_f32.data), kv, lane_ids, q_positions, batch_size,
            q_per_lane, num_q_heads, num_kv_heads, swa_window, num_splits, split_scratch);
    CUDA_CHECK(cudaGetLastError());

    attn_decode_verify_reduce_kernel<<<dim3(num_q_heads, total_tokens), kHeadDim, 0, stream>>>(
        split_scratch, static_cast<const __nv_bfloat16*>(q_gate_r_sink.data),
        static_cast<__nv_bfloat16*>(out.data), packed_stride, gate_offset, sink_offset, num_q_heads,
        num_splits);
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_attn_prefill(const Tensor& q, const Tensor& q_gate_r_sink,
                           const Tensor& rel_bias_f32, const Inkling2KvTarget& kv,
                           std::int32_t lane, std::int32_t start_pos, std::int32_t tokens,
                           std::int32_t num_q_heads, std::int32_t num_kv_heads,
                           std::int32_t swa_window, Tensor& out, cudaStream_t stream) {
    ensure_attn_prefill_carveout_100(stream);
    const int packed_stride = q_gate_r_sink.ne[0];
    const int q_dim         = num_q_heads * kHeadDim;
    const int gate_offset   = q_dim;
    const int sink_offset   = 2 * q_dim + num_q_heads * kDRel;
    const bool use_int8 = (!kv.is_local && kv.is_int8);
    if (num_q_heads == num_kv_heads * 3) {
        const dim3 grid(num_kv_heads, (tokens + 31) / 32);
        if (use_int8) {
            attn_prefill_volta_tc_kernel<3, 1, true><<<grid, 96, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(q_gate_r_sink.data),
                static_cast<const float*>(rel_bias_f32.data), kv, lane, start_pos, tokens,
                packed_stride, gate_offset, sink_offset, num_q_heads, num_kv_heads, swa_window,
                static_cast<__nv_bfloat16*>(out.data));
        } else {
            attn_prefill_volta_tc_kernel<3, 1, false><<<grid, 96, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(q_gate_r_sink.data),
                static_cast<const float*>(rel_bias_f32.data), kv, lane, start_pos, tokens,
                packed_stride, gate_offset, sink_offset, num_q_heads, num_kv_heads, swa_window,
                static_cast<__nv_bfloat16*>(out.data));
        }
    } else {
        const dim3 grid(num_q_heads, (tokens + 63) / 64);
        if (use_int8) {
            attn_prefill_volta_tc_kernel<1, 2, true><<<grid, 64, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(q_gate_r_sink.data),
                static_cast<const float*>(rel_bias_f32.data), kv, lane, start_pos, tokens,
                packed_stride, gate_offset, sink_offset, num_q_heads, num_kv_heads, swa_window,
                static_cast<__nv_bfloat16*>(out.data));
        } else {
            attn_prefill_volta_tc_kernel<1, 2, false><<<grid, 64, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(q_gate_r_sink.data),
                static_cast<const float*>(rel_bias_f32.data), kv, lane, start_pos, tokens,
                packed_stride, gate_offset, sink_offset, num_q_heads, num_kv_heads, swa_window,
                static_cast<__nv_bfloat16*>(out.data));
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

namespace detail {
void warmup_attention_module() {
    ensure_attn_prefill_carveout_100(nullptr);
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, attn_qhead_adaptive_kernel<8, true, true>);
}
} // namespace detail

} // namespace ninfer::ops
