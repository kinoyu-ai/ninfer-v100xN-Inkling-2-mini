#include "ninfer/ops/inkling2.h"

#include "core/device.h"
#include "ops/common/volta_mma.cuh"
#include "ops/inkling2/tp2_packet_epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ninfer::ops {
namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float subwarp16_reduce_sum(float v) {
    const unsigned mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(mask, v, offset, 16);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int& idx) {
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

__device__ __forceinline__ uint4 ld_global_cg_u4(const void* ptr) {
    uint4 bits;
    // Evict-first streaming load: bypasses L1 and marks L2 lines evict-first so single-use
    // row-partitioned weights (GEMV/Small-T/QPN/Unembed/Markov) never evict KV, AttnRes, or mailboxes.
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(bits.x), "=r"(bits.y), "=r"(bits.z), "=r"(bits.w)
        : "l"(ptr));
    return bits;
}

__device__ __forceinline__ float ld_global_cg_bf16_vol(const __nv_bfloat16* ptr) {
    std::uint16_t raw;
    asm volatile("ld.global.cg.u16 %0, [%1];\n" : "=h"(raw) : "l"(ptr) : "memory");
    __nv_bfloat16 b;
    *reinterpret_cast<std::uint16_t*>(&b) = raw;
    return __bfloat162float(b);
}

__device__ __forceinline__ void u4_bf16_to_h2(const uint4& raw, half2 (&out)[4]) {
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(b[j]);
        out[j]         = __floats2half2_rn(f.x, f.y);
    }
}

__device__ __forceinline__ float h2_dot8_f32(const half2 (&a)[4], const half2 (&b)[4]) {
    half2 s0        = __hmul2(a[0], b[0]);
    half2 s1        = __hmul2(a[1], b[1]);
    s0              = __hfma2(a[2], b[2], s0);
    s1              = __hfma2(a[3], b[3], s1);
    const float2 f0 = __half22float2(s0);
    const float2 f1 = __half22float2(s1);
    return (f0.x + f0.y) + (f1.x + f1.y);
}

__device__ __forceinline__ std::int64_t qkv_paged_tok_idx(const Inkling2KvTarget& kv, int lane,
                                                          int kv_head, int num_kv_heads, int pos) {
    constexpr int kPs      = 64;
    const int logical_page = pos >> 6;
    const int page_off     = pos & 63;
    const int phys_page =
        __ldg(kv.block_tables + static_cast<std::int64_t>(lane) * kv.max_logical_pages +
              logical_page);
    return (static_cast<std::int64_t>(phys_page) * num_kv_heads + kv_head) * kPs + page_off;
}

__device__ __forceinline__ __nv_bfloat16* qkv_kv_slot_ptr(const Inkling2KvTarget& kv, bool is_v,
                                                          int lane, int kv_head, int num_kv_heads,
                                                          int pos) {
    constexpr int kHd = 128;
    if (kv.is_local) {
        const int slot = ((kv.ring_cap & (kv.ring_cap - 1)) == 0) ? (pos & (kv.ring_cap - 1))
                                                                  : (pos % kv.ring_cap);
        auto* base     = static_cast<__nv_bfloat16*>(is_v ? kv.ring_v : kv.ring_k);
        const std::int64_t idx =
            ((static_cast<std::int64_t>(lane) * kv.ring_cap + slot) * num_kv_heads + kv_head) *
            kHd;
        return base + idx;
    }
    auto* base = static_cast<__nv_bfloat16*>(is_v ? kv.paged_v : kv.paged_k);
    return base + qkv_paged_tok_idx(kv, lane, kv_head, num_kv_heads, pos) * kHd;
}

// Last-CTA fused K/V SConv + K L2-clip + V unweighted RMSNorm + Direct KV Write (128 threads = 1 KV head).
// Runs K and V in parallel in ONE barrier per token (`s_sq[2][4]`) for minimum tail latency!
template <bool IsDynamic, bool IsVerify, int ActiveT>
__device__ __forceinline__ void qkv_last_cta_finish_kv_head(
    int h, const __nv_bfloat16* __restrict__ k_buf, const __nv_bfloat16* __restrict__ v_buf,
    const __nv_bfloat16* __restrict__ k_dyn, const __nv_bfloat16* __restrict__ v_dyn,
    const Inkling2QkvKvWriteArgs& kw_args, float (*s_sq)[4]) {
    constexpr float kInvSqrt5 = 0.44721359549995793928f;
    constexpr float kInvSqrt9 = 0.33333333333333333333f;

    const int d            = threadIdx.x; // 0..127
    const int warp         = d >> 5;
    const int lane         = d & 31;
    const int num_kv_heads = kw_args.num_kv_heads;
    const int channels     = num_kv_heads * 128;
    const int c            = h * 128 + d;
    const float eps        = kw_args.eps;

    const auto* kw_ptr = static_cast<const __nv_bfloat16*>(kw_args.sconv.k_weight);
    const auto* vw_ptr = static_cast<const __nv_bfloat16*>(kw_args.sconv.v_weight);
    const uint2 kwr    = __ldg(reinterpret_cast<const uint2*>(kw_ptr + c * 4));
    const uint2 vwr    = __ldg(reinterpret_cast<const uint2*>(vw_ptr + c * 4));
    const auto* kwb    = reinterpret_cast<const __nv_bfloat162*>(&kwr);
    const auto* vwb    = reinterpret_cast<const __nv_bfloat162*>(&vwr);
    const float ksw0   = __low2float(kwb[0]), ksw1 = __high2float(kwb[0]),
                ksw2   = __low2float(kwb[1]), ksw3 = __high2float(kwb[1]);
    const float vsw0   = __low2float(vwb[0]), vsw1 = __high2float(vwb[0]),
                vsw2   = __low2float(vwb[1]), vsw3 = __high2float(vwb[1]);

    auto finish_kv = [&](float kval_bf, float vval_bf, int lane_id, int pos) {
        const float ksq = warp_reduce_sum(kval_bf * kval_bf);
        const float vsq = warp_reduce_sum(vval_bf * vval_bf);
        if (lane == 0) {
            s_sq[0][warp] = ksq;
            s_sq[1][warp] = vsq;
        }
        __syncthreads();
        const float ksum   = s_sq[0][0] + s_sq[0][1] + s_sq[0][2] + s_sq[0][3];
        const float vsum   = s_sq[1][0] + s_sq[1][1] + s_sq[1][2] + s_sq[1][3];
        const float kscale = fminf(1.0f, kw_args.qk_clip_threshold / (sqrtf(ksum) + eps));
        const float vscale = rsqrtf(vsum * (1.0f / 128.0f) + eps);
        const float kf     = kval_bf * kscale;
        const float vf     = vval_bf * vscale;
        if (!kw_args.kv.is_local && kw_args.kv.is_int8) {
            const float km = warp_reduce_max(fabsf(kf));
            const float vm = warp_reduce_max(fabsf(vf));
            __syncthreads();
            if (lane == 0) {
                s_sq[0][warp] = km;
                s_sq[1][warp] = vm;
            }
            __syncthreads();
            const int grp      = d >> 6;
            const float k_amax = (grp == 0) ? fmaxf(s_sq[0][0], s_sq[0][1]) : fmaxf(s_sq[0][2], s_sq[0][3]);
            const float v_amax = (grp == 0) ? fmaxf(s_sq[1][0], s_sq[1][1]) : fmaxf(s_sq[1][2], s_sq[1][3]);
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
            const std::int64_t tidx = qkv_paged_tok_idx(kw_args.kv, lane_id, h, num_kv_heads, pos);
            static_cast<std::int8_t*>(kw_args.kv.paged_k)[tidx * 128 + d] = static_cast<std::int8_t>(qk);
            static_cast<std::int8_t*>(kw_args.kv.paged_v)[tidx * 128 + d] = static_cast<std::int8_t>(qv);
            if ((d & 63) == 0) {
                static_cast<half*>(kw_args.kv.paged_k_scales)[tidx * 2 + grp] = k_sc_h;
                static_cast<half*>(kw_args.kv.paged_v_scales)[tidx * 2 + grp] = v_sc_h;
            }
            return;
        }
        qkv_kv_slot_ptr(kw_args.kv, false, lane_id, h, num_kv_heads, pos)[d] = __float2bfloat16_rn(kf);
        qkv_kv_slot_ptr(kw_args.kv, true, lane_id, h, num_kv_heads, pos)[d]  = __float2bfloat16_rn(vf);
    };

    if constexpr (!IsVerify) {
#pragma unroll 1
        for (int t = 0; t < ActiveT; ++t) {
            const int pos     = kw_args.positions[t];
            const int lane_id = (kw_args.tok_lanes != nullptr) ? kw_args.tok_lanes[t] : 0;
            const std::size_t loff =
                static_cast<std::size_t>(lane_id) * kw_args.sconv.lane_stride;
            float* kst = kw_args.sconv.k_state_pool + loff;
            float* vst = kw_args.sconv.v_state_pool + loff;

            const float ks0        = kst[0 * channels + c];
            const float ks1        = kst[1 * channels + c];
            const float ks2        = kst[2 * channels + c];
            const float vs0        = vst[0 * channels + c];
            const float vs1        = vst[1 * channels + c];
            const float vs2        = vst[2 * channels + c];
            const std::int64_t off = static_cast<std::int64_t>(t) * channels + c;
            const float kx         = ld_global_cg_bf16_vol(k_buf + off);
            const float vx         = ld_global_cg_bf16_vol(v_buf + off);

            float ky, vy;
            if constexpr (!IsDynamic) {
                ky = (ksw0 * ks0 + ksw1 * ks1 + ksw2 * ks2 + ksw3 * kx + kx) * kInvSqrt5;
                vy = (vsw0 * vs0 + vsw1 * vs1 + vsw2 * vs2 + vsw3 * vx + vx) * kInvSqrt5;
            } else {
                const std::int64_t doff = (static_cast<std::int64_t>(t) * num_kv_heads + h) * 4;
                const __nv_bfloat16* kdp = k_dyn + doff;
                const __nv_bfloat16* vdp = v_dyn + doff;
                const float kw0 = ksw0 + ld_global_cg_bf16_vol(kdp + 0);
                const float kw1 = ksw1 + ld_global_cg_bf16_vol(kdp + 1);
                const float kw2 = ksw2 + ld_global_cg_bf16_vol(kdp + 2);
                const float kw3 = ksw3 + ld_global_cg_bf16_vol(kdp + 3);
                const float vw0 = vsw0 + ld_global_cg_bf16_vol(vdp + 0);
                const float vw1 = vsw1 + ld_global_cg_bf16_vol(vdp + 1);
                const float vw2 = vsw2 + ld_global_cg_bf16_vol(vdp + 2);
                const float vw3 = vsw3 + ld_global_cg_bf16_vol(vdp + 3);
                ky = (kw0 * kx + kw1 * ks2 + kw2 * ks1 + kw3 * ks0 + kx) * kInvSqrt9;
                vy = (vw0 * vx + vw1 * vs2 + vw2 * vs1 + vw3 * vs0 + vx) * kInvSqrt9;
            }
            kst[0 * channels + c] = ks1;
            kst[1 * channels + c] = ks2;
            kst[2 * channels + c] = kx;
            vst[0 * channels + c] = vs1;
            vst[1 * channels + c] = vs2;
            vst[2 * channels + c] = vx;

            finish_kv(__bfloat162float(__float2bfloat16_rn(ky)),
                      __bfloat162float(__float2bfloat16_rn(vy)), lane_id, pos);
            if constexpr (ActiveT > 1) {
                if (t + 1 < ActiveT) { __syncthreads(); }
            }
        }
    } else {
        const int q_per_lane     = kw_args.sconv.q_per_lane;
        const int max_verify_len = kw_args.sconv.max_verify_len ? kw_args.sconv.max_verify_len : q_per_lane;
        const int batch_size     = ActiveT / q_per_lane;
        for (int b = 0; b < batch_size; ++b) {
            const int t0      = b * q_per_lane;
            const int lane_id = (kw_args.tok_lanes != nullptr) ? kw_args.tok_lanes[t0] : 0;
            const std::size_t loff =
                static_cast<std::size_t>(lane_id) * kw_args.sconv.lane_stride;
            const std::size_t vloff =
                static_cast<std::size_t>(lane_id) * static_cast<std::size_t>(max_verify_len) *
                kw_args.sconv.lane_stride;
            const float* kst  = kw_args.sconv.k_state_pool + loff;
            const float* vst  = kw_args.sconv.v_state_pool + loff;
            float* kvst_lane  = kw_args.sconv.k_verify_pool + vloff;
            float* vvst_lane  = kw_args.sconv.v_verify_pool + vloff;

            float ks0 = kst[0 * channels + c], ks1 = kst[1 * channels + c], ks2 = kst[2 * channels + c];
            float vs0 = vst[0 * channels + c], vs1 = vst[1 * channels + c], vs2 = vst[2 * channels + c];
#pragma unroll 1
            for (int v = 0; v < q_per_lane; ++v) {
                const int tok          = t0 + v;
                const int pos          = kw_args.positions[tok];
                const std::int64_t off = static_cast<std::int64_t>(tok) * channels + c;
                const float kx         = ld_global_cg_bf16_vol(k_buf + off);
                const float vx         = ld_global_cg_bf16_vol(v_buf + off);
                float ky, vy;
                if constexpr (!IsDynamic) {
                    ky = (ksw0 * ks0 + ksw1 * ks1 + ksw2 * ks2 + ksw3 * kx + kx) * kInvSqrt5;
                    vy = (vsw0 * vs0 + vsw1 * vs1 + vsw2 * vs2 + vsw3 * vx + vx) * kInvSqrt5;
                } else {
                    const std::int64_t doff  = (static_cast<std::int64_t>(tok) * num_kv_heads + h) * 4;
                    const __nv_bfloat16* kdp = k_dyn + doff;
                    const __nv_bfloat16* vdp = v_dyn + doff;
                    const float kw0 = ksw0 + ld_global_cg_bf16_vol(kdp + 0);
                    const float kw1 = ksw1 + ld_global_cg_bf16_vol(kdp + 1);
                    const float kw2 = ksw2 + ld_global_cg_bf16_vol(kdp + 2);
                    const float kw3 = ksw3 + ld_global_cg_bf16_vol(kdp + 3);
                    const float vw0 = vsw0 + ld_global_cg_bf16_vol(vdp + 0);
                    const float vw1 = vsw1 + ld_global_cg_bf16_vol(vdp + 1);
                    const float vw2 = vsw2 + ld_global_cg_bf16_vol(vdp + 2);
                    const float vw3 = vsw3 + ld_global_cg_bf16_vol(vdp + 3);
                    ky = (kw0 * kx + kw1 * ks2 + kw2 * ks1 + kw3 * ks0 + kx) * kInvSqrt9;
                    vy = (vw0 * vx + vw1 * vs2 + vw2 * vs1 + vw3 * vs0 + vx) * kInvSqrt9;
                }
                ks0 = ks1; ks1 = ks2; ks2 = kx;
                vs0 = vs1; vs1 = vs2; vs2 = vx;

                const std::size_t voff = static_cast<std::size_t>(v) * kw_args.sconv.lane_stride;
                kvst_lane[voff + 0 * channels + c] = ks0;
                kvst_lane[voff + 1 * channels + c] = ks1;
                kvst_lane[voff + 2 * channels + c] = ks2;
                vvst_lane[voff + 0 * channels + c] = vs0;
                vvst_lane[voff + 1 * channels + c] = vs1;
                vvst_lane[voff + 2 * channels + c] = vs2;

                finish_kv(__bfloat162float(__float2bfloat16_rn(ky)),
                          __bfloat162float(__float2bfloat16_rn(vy)), lane_id, pos);
                if (tok + 1 < ActiveT) { __syncthreads(); }
            }
        }
    }
}

// ============================================================================
// 1. T == 1 High-Bandwidth Volta BF16 GEMV
//    - 1 row/warp (4 rows/CTA -> 1075 CTAs QKV / 576 CTAs O-proj) + 2-deep
//      software prefetch (765 GB/s QKV, 673 GB/s O-proj on V100, <= 40 regs!).
//    - Multi-warp Split-K (WarpsPerRow=8) for small N <= 512 (saturates all 80 SMs!).
// ============================================================================

template <typename OutT>
__global__ __launch_bounds__(128, 8) void bf16_gemv_1rpw_pf2_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ out, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, int n, int k) {
    const int k8   = k >> 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n) { return; }

    const uint4* wp = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    const uint4* xp = reinterpret_cast<const uint4*>(x);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (lane < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + lane);
        uint4 x_cur = __ldg(xp + lane);
        for (int i = lane; i < k8; i += 32) {
            uint4 w_nxt{}, x_nxt{};
            if (i + 32 < k8) {
                w_nxt = ld_global_cg_u4(wp + i + 32);
                x_nxt = __ldg(xp + i + 32);
            }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&x_cur);
            const float2 w0 = __bfloat1622float2(wb[0]), x0 = __bfloat1622float2(xb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]), x1 = __bfloat1622float2(xb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]), x2 = __bfloat1622float2(xb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]), x3 = __bfloat1622float2(xb[3]);
            a0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a0));
            a1 = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a1));
            a2 = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a2));
            a3 = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a3));
            w_cur = w_nxt;
            x_cur = x_nxt;
        }
    }
    float sum = warp_reduce_sum((a0 + a1) + (a2 + a3));

    if (lane == 0) {
        if (bias != nullptr) { sum += __bfloat162float(__ldg(bias + row)); }
        if (residual != nullptr) { sum += __bfloat162float(__ldg(residual + row)); }
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            out[row] = __float2bfloat16_rn(sum);
        } else {
            out[row] = sum;
        }
    }
}

// Fused T == 1 BF16 row-parallel GEMV (N = 2304, 8 warps/CTA = 1 row/warp -> 288 CTAs = 1 CTA/pack)
// + TP2 direct-P2P Packet AllReduce + static SConv (+ optional residual_add / block_copy).
__global__ __launch_bounds__(256, 4) void bf16_oproj_tp2_ar_sconv_t1_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int k,
    void* __restrict__ pkt_local, void* __restrict__ pkt_peer,
    const __nv_bfloat16* __restrict__ sconv_w, float* __restrict__ state_pool,
    const std::int32_t* __restrict__ lane_ids, std::size_t lane_stride,
    __nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ residual_add,
    const void* __restrict__ block_copy_src, void* __restrict__ block_copy_dst) {
    alignas(16) __shared__ __nv_bfloat16 s_local_bf16[8];
    __shared__ detail::Tp2Bf16x8Pack s_peer_pack;

    const int k8   = k >> 3;
    const int pack = static_cast<int>(blockIdx.x); // 0..287
    const int warp = threadIdx.x >> 5;             // 0..7
    const int lane = threadIdx.x & 31;
    const int row  = pack * 8 + warp;

    const uint4* wp = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    const uint4* xp = reinterpret_cast<const uint4*>(x);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (lane < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + lane);
        uint4 x_cur = __ldg(xp + lane);
        for (int i = lane; i < k8; i += 32) {
            uint4 w_nxt{}, x_nxt{};
            if (i + 32 < k8) {
                w_nxt = ld_global_cg_u4(wp + i + 32);
                x_nxt = __ldg(xp + i + 32);
            }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&x_cur);
            const float2 w0 = __bfloat1622float2(wb[0]), x0 = __bfloat1622float2(xb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]), x1 = __bfloat1622float2(xb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]), x2 = __bfloat1622float2(xb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]), x3 = __bfloat1622float2(xb[3]);
            a0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a0));
            a1 = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a1));
            a2 = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a2));
            a3 = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a3));
            w_cur = w_nxt;
            x_cur = x_nxt;
        }
    }
    const float sum = warp_reduce_sum((a0 + a1) + (a2 + a3));

    if (lane == 0) { s_local_bf16[warp] = __float2bfloat16_rn(sum); }
    __syncthreads();

    if (threadIdx.x < 8) {
        detail::tp2_packet_ar_sconv_epilogue_w0(
            pack, s_local_bf16, &s_peer_pack, pkt_local, pkt_peer, sconv_w, state_pool, lane_ids,
            lane_stride, out, residual_add, block_copy_src, block_copy_dst);
    }
}

// Fused T in [2..4] BF16 row-parallel GEMM (N = 2304, 8 warps/CTA = 1 row/warp -> 288 CTAs x 256t)
// + TP2 direct-P2P Packet AllReduce + static SConv (Decode B=2..4 OR Verify B=1, V=2..4)!
template <int ActiveT, bool IsVerify>
__global__ __launch_bounds__(256, 4) void bf16_oproj_tp2_ar_sconv_small_t_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int k,
    void* __restrict__ pkt_local, void* __restrict__ pkt_peer,
    const __nv_bfloat16* __restrict__ sconv_w, float* __restrict__ state_pool,
    float* __restrict__ verify_pool, const std::int32_t* __restrict__ lane_ids,
    std::size_t lane_stride, int max_verify_len, __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ residual_add, const void* __restrict__ block_copy_src,
    void* __restrict__ block_copy_dst) {
    alignas(16) __shared__ __nv_bfloat16 s_local_bf16[ActiveT][8];
    __shared__ detail::Tp2Bf16x8Pack s_peer_pack[ActiveT];

    const int pack = static_cast<int>(blockIdx.x); // 0..287
    const int warp = threadIdx.x >> 5;             // 0..7
    const int lane = threadIdx.x & 31;
    const int row  = pack * 8 + warp;

    const int k8       = k >> 3;
    const uint4* wp    = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    const uint4* x_u4  = reinterpret_cast<const uint4*>(x);
    float acc[ActiveT] = {};

    if (lane < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + lane);
        for (int i = lane; i < k8; i += 32) {
            uint4 w_nxt{};
            if (i + 32 < k8) { w_nxt = ld_global_cg_u4(wp + i + 32); }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
            for (int ti = 0; ti < ActiveT; ++ti) {
                const uint4 xv  = __ldg(x_u4 + static_cast<std::int64_t>(ti) * k8 + i);
                const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 x0 = __bfloat1622float2(xb[0]);
                const float2 x1 = __bfloat1622float2(xb[1]);
                const float2 x2 = __bfloat1622float2(xb[2]);
                const float2 x3 = __bfloat1622float2(xb[3]);
                acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
            }
            w_cur = w_nxt;
        }
    }

#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        const float sum = warp_reduce_sum(acc[ti]);
        if (lane == 0) { s_local_bf16[ti][warp] = __float2bfloat16_rn(sum); }
    }
    __syncthreads();

    if (threadIdx.x < 8) {
        detail::tp2_packet_ar_sconv_epilogue_small_t_w0<ActiveT, IsVerify>(
            pack, s_local_bf16, s_peer_pack, pkt_local, pkt_peer, sconv_w, state_pool, verify_pool,
            lane_ids, lane_stride, max_verify_len, out, residual_add, block_copy_src,
            block_copy_dst);
    }
}

// Fused T in [2..4] BF16 row-parallel GEMM (N = 2304, 8 warps/CTA -> 288 CTAs x 256t)
// + TP2 Packet AR + residual_add!
template <int ActiveT>
__global__ __launch_bounds__(256, 4) void bf16_linear_tp2_ar_residual_small_t_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int k,
    void* __restrict__ pkt_local, void* __restrict__ pkt_peer,
    __nv_bfloat16* __restrict__ residual_inout) {
    alignas(16) __shared__ __nv_bfloat16 s_local_bf16[ActiveT][8];
    __shared__ detail::Tp2Bf16x8Pack s_peer_pack[ActiveT];

    const int pack = static_cast<int>(blockIdx.x); // 0..287
    const int warp = threadIdx.x >> 5;             // 0..7
    const int lane = threadIdx.x & 31;
    const int row  = pack * 8 + warp;

    const int k8       = k >> 3;
    const uint4* wp    = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    const uint4* x_u4  = reinterpret_cast<const uint4*>(x);
    float acc[ActiveT] = {};

    if (lane < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + lane);
        for (int i = lane; i < k8; i += 32) {
            uint4 w_nxt{};
            if (i + 32 < k8) { w_nxt = ld_global_cg_u4(wp + i + 32); }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
            for (int ti = 0; ti < ActiveT; ++ti) {
                const uint4 xv  = __ldg(x_u4 + static_cast<std::int64_t>(ti) * k8 + i);
                const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 x0 = __bfloat1622float2(xb[0]);
                const float2 x1 = __bfloat1622float2(xb[1]);
                const float2 x2 = __bfloat1622float2(xb[2]);
                const float2 x3 = __bfloat1622float2(xb[3]);
                acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
            }
            w_cur = w_nxt;
        }
    }

#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        const float sum = warp_reduce_sum(acc[ti]);
        if (lane == 0) { s_local_bf16[ti][warp] = __float2bfloat16_rn(sum); }
    }
    __syncthreads();

    if (threadIdx.x < 8) {
        detail::tp2_packet_ar_residual_epilogue_small_t_w0<ActiveT>(
            pack, s_local_bf16, s_peer_pack, pkt_local, pkt_peer, residual_inout);
    }
}

// ============================================================================
// 2. Small-T (T = 1..8) Coalesced Multi-Token SIMT Kernel
// ============================================================================

template <typename OutT, int ActiveT, int WarpsPerRow>
__global__ __launch_bounds__(WarpsPerRow * 32, 2) void bf16_small_t_splitk_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ out, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, int n, int k) {
    __shared__ float smem[ActiveT][WarpsPerRow];
    const int row  = blockIdx.x;
    if (row >= n) { return; }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const __nv_bfloat16* wrow = w + static_cast<std::int64_t>(row) * k;
    const int k8              = k >> 3;
    float acc[ActiveT]        = {};

    for (int i = threadIdx.x; i < k8; i += WarpsPerRow * 32) {
        const uint4 wv = ld_global_cg_u4(reinterpret_cast<const uint4*>(wrow) + i);
        const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(wb[j]);
            wf[2 * j]      = f.x;
            wf[2 * j + 1]  = f.y;
        }
#pragma unroll
        for (int ti = 0; ti < ActiveT; ++ti) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(ti) * k) + i);
            const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(xb[j]);
                a0              = fmaf(wf[2 * j], xf.x, a0);
                a1              = fmaf(wf[2 * j + 1], xf.y, a1);
            }
            acc[ti] += a0 + a1;
        }
    }

#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        const float ws = warp_reduce_sum(acc[ti]);
        if (lane == 0) { smem[ti][warp] = ws; }
    }
    __syncthreads();

    if (warp == 0 && lane < ActiveT) {
        const int ti = lane;
        float sum    = 0.0f;
#pragma unroll
        for (int s = 0; s < WarpsPerRow; ++s) { sum += smem[ti][s]; }
        if (bias != nullptr) { sum += __bfloat162float(__ldg(bias + row)); }
        const std::int64_t idx = static_cast<std::int64_t>(ti) * n + row;
        if (residual != nullptr) { sum += __bfloat162float(__ldg(residual + idx)); }
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            out[idx] = __float2bfloat16_rn(sum);
        } else {
            out[idx] = sum;
        }
    }
}

// 16 threads/row (8 rows/CTA, 256B coalesced, 2-deep weight prefetch, low registers)
template <typename OutT, int ActiveT>
__global__ __launch_bounds__(128, 6) void bf16_small_t_16tpr_pf2_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ out, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, int n, int k) {
    const int r_loc = threadIdx.x >> 4; // 0..7
    const int kl    = threadIdx.x & 15; // 0..15
    const int row   = blockIdx.x * 8 + r_loc;
    if (row >= n) { return; }

    const int k8       = k >> 3;
    const uint4* wp    = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    float acc[ActiveT] = {};

    if (kl < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + kl);
        for (int i = kl; i < k8; i += 16) {
            uint4 w_nxt{};
            if (i + 16 < k8) { w_nxt = ld_global_cg_u4(wp + i + 16); }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
            for (int ti = 0; ti < ActiveT; ++ti) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(ti) * k) + i);
                const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 x0 = __bfloat1622float2(xb[0]);
                const float2 x1 = __bfloat1622float2(xb[1]);
                const float2 x2 = __bfloat1622float2(xb[2]);
                const float2 x3 = __bfloat1622float2(xb[3]);
                acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
            }
            w_cur = w_nxt;
        }
    }

    const float bval = (kl == 0 && bias != nullptr) ? __bfloat162float(__ldg(bias + row)) : 0.0f;
#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        float sum = subwarp16_reduce_sum(acc[ti]);
        if (kl == 0) {
            sum += bval;
            const std::int64_t idx = static_cast<std::int64_t>(ti) * n + row;
            if (residual != nullptr) { sum += __bfloat162float(__ldg(residual + idx)); }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                out[idx] = __float2bfloat16_rn(sum);
            } else {
                out[idx] = sum;
            }
        }
    }
}

// 32 threads/row (4 rows/CTA -> 576 CTAs for O-proj!) with 2-deep weight prefetch for T <= 4
template <typename OutT, int ActiveT>
__global__ __launch_bounds__(128, 6) void bf16_small_t_32tpr_pf2_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ out, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, int n, int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n) { return; }

    const int k8       = k >> 3;
    const uint4* wp    = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    float acc[ActiveT] = {};

    if (lane < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + lane);
        for (int i = lane; i < k8; i += 32) {
            uint4 w_nxt{};
            if (i + 32 < k8) { w_nxt = ld_global_cg_u4(wp + i + 32); }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
            for (int ti = 0; ti < ActiveT; ++ti) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(ti) * k) + i);
                const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 x0 = __bfloat1622float2(xb[0]);
                const float2 x1 = __bfloat1622float2(xb[1]);
                const float2 x2 = __bfloat1622float2(xb[2]);
                const float2 x3 = __bfloat1622float2(xb[3]);
                acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
            }
            w_cur = w_nxt;
        }
    }

    const float bval = (lane == 0 && bias != nullptr) ? __bfloat162float(__ldg(bias + row)) : 0.0f;
#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        float sum = warp_reduce_sum(acc[ti]);
        if (lane == 0) {
            sum += bval;
            const std::int64_t idx = static_cast<std::int64_t>(ti) * n + row;
            if (residual != nullptr) { sum += __bfloat162float(__ldg(residual + idx)); }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                out[idx] = __float2bfloat16_rn(sum);
            } else {
                out[idx] = sum;
            }
        }
    }
}

// Coalesced T = 9..16 SIMT kernel (16tpr fallback for small/unaligned shapes)
template <typename OutT>
__global__ __launch_bounds__(128, 4) void bf16_t9_16_16tpr_pf2_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ out, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, int n, int k, int t) {
    const int r_loc = threadIdx.x >> 4;
    const int kl    = threadIdx.x & 15;
    const int row   = blockIdx.x * 8 + r_loc;
    if (row >= n) { return; }

    const int k8    = k >> 3;
    const uint4* wp = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    float acc[16]   = {};

    if (kl < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + kl);
        for (int i = kl; i < k8; i += 16) {
            uint4 w_nxt{};
            if (i + 16 < k8) { w_nxt = ld_global_cg_u4(wp + i + 16); }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]);
            for (int ti = 0; ti < t; ++ti) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(ti) * k) + i);
                const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 x0 = __bfloat1622float2(xb[0]);
                const float2 x1 = __bfloat1622float2(xb[1]);
                const float2 x2 = __bfloat1622float2(xb[2]);
                const float2 x3 = __bfloat1622float2(xb[3]);
                acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
            }
            w_cur = w_nxt;
        }
    }

    const float bval = (kl == 0 && bias != nullptr) ? __bfloat162float(__ldg(bias + row)) : 0.0f;
    for (int ti = 0; ti < t; ++ti) {
        float sum = subwarp16_reduce_sum(acc[ti]);
        if (kl == 0) {
            sum += bval;
            const std::int64_t idx = static_cast<std::int64_t>(ti) * n + row;
            if (residual != nullptr) { sum += __bfloat162float(__ldg(residual + idx)); }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                out[idx] = __float2bfloat16_rn(sum);
            } else {
                out[idx] = sum;
            }
        }
    }
}

template <typename OutT, int ActiveT>
void dispatch_bf16_small_t_fixed(const __nv_bfloat16* x, const __nv_bfloat16* w, OutT* out,
                                 const __nv_bfloat16* bias, const __nv_bfloat16* residual,
                                 int n, int k, cudaStream_t stream) {
    if (n <= 512 && k >= 512) {
        constexpr int kSplit = 8;
        bf16_small_t_splitk_kernel<OutT, ActiveT, kSplit>
            <<<n, kSplit * 32, 0, stream>>>(x, w, out, bias, residual, n, k);
    } else if (ActiveT <= 4 && n <= 2560 && k >= 1024) {
        const int blocks = (n + 3) / 4;
        bf16_small_t_32tpr_pf2_kernel<OutT, ActiveT>
            <<<blocks, 128, 0, stream>>>(x, w, out, bias, residual, n, k);
    } else {
        const int blocks = (n + 7) / 8;
        bf16_small_t_16tpr_pf2_kernel<OutT, ActiveT>
            <<<blocks, 128, 0, stream>>>(x, w, out, bias, residual, n, k);
    }
}

// ============================================================================
// 3. Medium-T (T = 17..32) Multi-Tile Volta QPN Tensor Core Kernel (hmma.884)
//    - Uses L1-cached __ldg on 128B per-lane weight lines (eliminates 8x L1-bypass penalty!).
// ============================================================================

template <typename OutT, int kTiles, int SplitK>
__global__ __launch_bounds__(
    SplitK * 32, (kTiles <= 2 ? 16 : 4) / SplitK < 1 ? 1 : (kTiles <= 2 ? 16 : 4) / SplitK)
void bf16_volta_qpn_ktiles_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ out, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, int n, int k, int t) {
    __shared__ float partial[SplitK][kTiles * 8 * 32];
    const int lane    = threadIdx.x & 31;
    const int warp    = threadIdx.x >> 5;
    const int qp      = (lane >> 2) & 3;
    const int r       = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int col     = blockIdx.x * 32 + qp * 8 + r;
    const int use_col = (col < n) ? col : 0;

    const int blocks = k / 64;
    const int begin  = warp * (blocks / SplitK) + min(warp, blocks % SplitK);
    const int end    = begin + blocks / SplitK + (warp < blocks % SplitK);

    float c[kTiles][2][8] = {};
    for (int block = begin; block < end; ++block) {
        uint4 words[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            words[e] = __ldg(reinterpret_cast<const uint4*>(
                w + static_cast<std::int64_t>(use_col) * k + block * 64 + e * 8));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            half2 bh[4];
            u4_bf16_to_h2(words[e], bh);
            const auto* bb = reinterpret_cast<const unsigned*>(bh);
#pragma unroll
            for (int tile = 0; tile < kTiles; ++tile) {
                const int t_row = tile * 8 + r;
                half2 ah[4];
                if (t_row < t) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(t_row) * k + block * 64 + e * 8));
                    u4_bf16_to_h2(raw, ah);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) { ah[j] = __half2half2(__ushort_as_half(0)); }
                }
                const auto* aa = reinterpret_cast<const unsigned*>(ah);
                volta_mma_qp_n(c[tile][0], aa[0], aa[1], bb[0], bb[1]);
                volta_mma_qp_n(c[tile][1], aa[2], aa[3], bb[2], bb[3]);
            }
        }
    }

#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cl  = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            partial[warp][(tile * 8 + row) * 32 + qp * 8 + cl] = c[tile][0][i] + c[tile][1][i];
        }
    }
    __syncthreads();

    const int gcol   = blockIdx.x * 32 + lane;
    const float bval = (gcol < n && bias != nullptr) ? __bfloat162float(bias[gcol]) : 0.0f;
    constexpr int kOut = kTiles * 8 * 32;
    for (int e = threadIdx.x; e < kOut; e += SplitK * 32) {
        const int grow = e >> 5;
        if (grow < t && gcol < n) {
            float sum = bval;
#pragma unroll
            for (int s = 0; s < SplitK; ++s) { sum += partial[s][e]; }
            const std::int64_t idx = static_cast<std::int64_t>(grow) * n + gcol;
            if (residual != nullptr) { sum += __bfloat162float(residual[idx]); }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                out[idx] = __float2bfloat16_rn(sum);
            } else {
                out[idx] = sum;
            }
        }
    }
}

// ============================================================================
// 4. Large-T (T > 32, Prefill) Double-Buffered Pipelined Volta Tensor Core GEMM
//    - Stride 17 half2 (gcd(17, 32) == 1) -> ZERO shared memory bank conflicts!
// ============================================================================

template <typename OutT, int BM, int BN, int kWarpsM, int kWarpsN, int MinBlocks>
__global__ __launch_bounds__(kWarpsM * kWarpsN * 32, MinBlocks) void bf16_volta_tiled_gemm_db_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    OutT* __restrict__ out, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, int n, int k, int t) {
    constexpr int BK             = 32;
    constexpr int kThreads       = kWarpsM * kWarpsN * 32;
    constexpr int kNb            = (BN / kWarpsN) / 8; // 4 (for 64x64) or 8 (for 128x128)
    constexpr int SMEM_STRIDE_H2 = (BK / 2) + 1;       // 17 half2 -> 0 bank conflicts!
    constexpr int kLoadStepsA    = (BM * (BK / 8)) / kThreads;
    constexpr int kLoadStepsB    = (BN * (BK / 8)) / kThreads;

    __shared__ half2 smem_a[2][BM][SMEM_STRIDE_H2];
    __shared__ half2 smem_b[2][BN][SMEM_STRIDE_H2];

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int warp_m = warp / kWarpsN;
    const int warp_n = warp % kWarpsN;

    const int bm_base = static_cast<int>(blockIdx.y) * BM;
    const int bn_base = static_cast<int>(blockIdx.x) * BN;

    float acc[kNb][8];
#pragma unroll
    for (int nb = 0; nb < kNb; ++nb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[nb][i] = 0.0f; }
    }

    auto load_gmem = [&](int bk_off, uint4 (&ra)[kLoadStepsA], uint4 (&rb)[kLoadStepsB]) {
#pragma unroll
        for (int step = 0; step < kLoadStepsA; ++step) {
            const int vec_id = tid + step * kThreads;
            const int r      = vec_id >> 2;
            const int c8     = (vec_id & 3) * 8;
            const int gr_a   = bm_base + r;
            ra[step]         = (gr_a < t)
                                   ? __ldg(reinterpret_cast<const uint4*>(
                                         x + static_cast<std::int64_t>(gr_a) * k + bk_off + c8))
                                   : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int step = 0; step < kLoadStepsB; ++step) {
            const int vec_id = tid + step * kThreads;
            const int r      = vec_id >> 2;
            const int c8     = (vec_id & 3) * 8;
            const int gr_b   = bn_base + r;
            rb[step]         = (gr_b < n)
                                   ? __ldg(reinterpret_cast<const uint4*>(
                                         w + static_cast<std::int64_t>(gr_b) * k + bk_off + c8))
                                   : make_uint4(0, 0, 0, 0);
        }
    };

    auto store_smem = [&](int stage, const uint4 (&ra)[kLoadStepsA], const uint4 (&rb)[kLoadStepsB]) {
#pragma unroll
        for (int step = 0; step < kLoadStepsA; ++step) {
            const int vec_id = tid + step * kThreads;
            const int r      = vec_id >> 2;
            const int c2     = (vec_id & 3) * 4;
            const auto* sb   = reinterpret_cast<const __nv_bfloat162*>(&ra[step]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f           = __bfloat1622float2(sb[j]);
                smem_a[stage][r][c2 + j] = __floats2half2_rn(f.x, f.y);
            }
        }
#pragma unroll
        for (int step = 0; step < kLoadStepsB; ++step) {
            const int vec_id = tid + step * kThreads;
            const int r      = vec_id >> 2;
            const int c2     = (vec_id & 3) * 4;
            const auto* sb   = reinterpret_cast<const __nv_bfloat162*>(&rb[step]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f           = __bfloat1622float2(sb[j]);
                smem_b[stage][r][c2 + j] = __floats2half2_rn(f.x, f.y);
            }
        }
    };

    // Prologue: stage bk == 0 into buffer 0
    {
        uint4 ra0[kLoadStepsA];
        uint4 rb0[kLoadStepsB];
        load_gmem(0, ra0, rb0);
        store_smem(0, ra0, rb0);
        __syncthreads();
    }

    int stage = 0;
    for (int bk = 0; bk < k; bk += BK) {
        const bool has_next = (bk + BK) < k;
        uint4 ra_nxt[kLoadStepsA];
        uint4 rb_nxt[kLoadStepsB];
        if (has_next) { load_gmem(bk + BK, ra_nxt, rb_nxt); }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            half2 a_frag[4];
            volta_load_qp(a_frag, &smem_a[stage][warp_m * 32][ks * 4], SMEM_STRIDE_H2);
#pragma unroll
            for (int nb = 0; nb < kNb; ++nb) {
                half2 b_frag[4];
                volta_load_k(b_frag, &smem_b[stage][warp_n * (kNb * 8) + nb * 8][ks * 4],
                             SMEM_STRIDE_H2);
                volta_mma_qk(acc[nb], a_frag, b_frag);
            }
        }

        if (has_next) {
            store_smem(stage ^ 1, ra_nxt, rb_nxt);
            __syncthreads();
            stage ^= 1;
        }
    }

#pragma unroll
    for (int nb = 0; nb < kNb; ++nb) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int grow = bm_base + warp_m * 32 + volta_d_get_i(l);
            const int gcol = bn_base + warp_n * (kNb * 8) + nb * 8 + volta_d_get_j(l);
            if (grow < t && gcol < n) {
                float val = acc[nb][l];
                if (bias != nullptr) { val += __bfloat162float(__ldg(bias + gcol)); }
                const std::int64_t idx = static_cast<std::int64_t>(grow) * n + gcol;
                if (residual != nullptr) { val += __bfloat162float(__ldg(residual + idx)); }
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    out[idx] = __float2bfloat16_rn(val);
                } else {
                    out[idx] = val;
                }
            }
        }
    }
}

void ensure_bf16_gemm128_carveout(cudaStream_t stream) {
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
    // 96 KB SMEM on Volta SM70 allows 2 CTAs/SM of 128x128x32 (2 x 34.8 KB = 69.6 KB -> 16 warps/SM!)
    (void)cudaFuncSetAttribute(bf16_volta_tiled_gemm_db_kernel<__nv_bfloat16, 128, 128, 4, 2, 2>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(bf16_volta_tiled_gemm_db_kernel<float, 128, 128, 4, 2, 2>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    configured_mask |= bit;
}

// ============================================================================
// 5. Fused Unembed + Exact Monotonic Softcap Argmax (ZERO Logits HBM Write, ZERO tanhf in Loop!)
//    Because f(x) = cap * tanh(x / cap) is strictly increasing for cap > 0, argmax(f(x)) == argmax(x)!
//    We find exact raw argmax across valid_cols in one pass over output_head, then apply
//    softcap * tanhf(v / softcap) ONCE per token to the winning scalar in reduce_block_argmax!
// ============================================================================

// 2-deep software-prefetched Unembed Argmax: 883 GB/s at T=1 (32tpr) & 798 GB/s at T=4 (16tpr)!
template <int ActiveT, int Tpr>
__global__ __launch_bounds__(128, 6) void unembed_small_t_argmax_pf2_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    int valid_cols, int k, int num_blocks, float* __restrict__ block_vals,
    std::int32_t* __restrict__ block_ids) {
    constexpr int Rpb = 128 / Tpr; // 4 (Tpr=32) or 8 (Tpr=16)
    __shared__ float s_val[ActiveT][Rpb];
    __shared__ int s_idx[ActiveT][Rpb];

    const int k8    = k >> 3;
    const int r_loc = threadIdx.x / Tpr;
    const int kl    = threadIdx.x & (Tpr - 1);

    float best_v[ActiveT];
    int best_id[ActiveT];
#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        best_v[ti]  = -std::numeric_limits<float>::infinity();
        best_id[ti] = 0;
    }

    const int stride_rows = num_blocks * Rpb;
    for (int row = blockIdx.x * Rpb + r_loc; row < valid_cols; row += stride_rows) {
        const uint4* wp    = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
        float acc[ActiveT] = {};
        if (kl < k8) {
            uint4 w_cur = ld_global_cg_u4(wp + kl);
            for (int i = kl; i < k8; i += Tpr) {
                uint4 w_nxt{};
                if (i + Tpr < k8) { w_nxt = ld_global_cg_u4(wp + i + Tpr); }
                const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
                const float2 w0 = __bfloat1622float2(wb[0]);
                const float2 w1 = __bfloat1622float2(wb[1]);
                const float2 w2 = __bfloat1622float2(wb[2]);
                const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
                for (int ti = 0; ti < ActiveT; ++ti) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(ti) * k) + i);
                    const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 x0 = __bfloat1622float2(xb[0]);
                    const float2 x1 = __bfloat1622float2(xb[1]);
                    const float2 x2 = __bfloat1622float2(xb[2]);
                    const float2 x3 = __bfloat1622float2(xb[3]);
                    acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                    acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                    acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                    acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
                }
                w_cur = w_nxt;
            }
        }
        const unsigned smask =
            (Tpr == 16) ? ((threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu) : 0xFFFFFFFFu;
#pragma unroll
        for (int ti = 0; ti < ActiveT; ++ti) {
            float val = acc[ti];
#pragma unroll
            for (int off = Tpr >> 1; off > 0; off >>= 1) {
                val += __shfl_xor_sync(smask, val, off, Tpr);
            }
            if (kl == 0 && (val > best_v[ti] || (val == best_v[ti] && row < best_id[ti]))) {
                best_v[ti]  = val;
                best_id[ti] = row;
            }
        }
    }

    if (kl == 0) {
#pragma unroll
        for (int ti = 0; ti < ActiveT; ++ti) {
            s_val[ti][r_loc] = best_v[ti];
            s_idx[ti][r_loc] = best_id[ti];
        }
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
#pragma unroll
        for (int ti = 0; ti < ActiveT; ++ti) {
            float v = (lane < Rpb) ? s_val[ti][lane] : -std::numeric_limits<float>::infinity();
            int id  = (lane < Rpb) ? s_idx[ti][lane] : 0;
            warp_reduce_argmax(v, id);
            if (lane == 0) {
                block_vals[static_cast<std::int64_t>(ti) * num_blocks + blockIdx.x] = v;
                block_ids[static_cast<std::int64_t>(ti) * num_blocks + blockIdx.x]  = id;
            }
        }
    }
}

// Fused Multi-Tile QPN Unembed Argmax for T = 9..32 (reads output_head ONCE for all T tokens!)
template <int kTiles, int SplitK>
__global__ __launch_bounds__(
    SplitK * 32, (kTiles <= 2 ? 16 : 4) / SplitK < 1 ? 1 : (kTiles <= 2 ? 16 : 4) / SplitK)
void unembed_qpn_argmax_kernel(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ w, int valid_cols, int k, int t,
                               int num_blocks, float* __restrict__ block_vals,
                               std::int32_t* __restrict__ block_ids) {
    __shared__ float partial[SplitK][kTiles * 8 * 32];
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int blocks = k / 64;
    const int begin  = warp * (blocks / SplitK) + min(warp, blocks % SplitK);
    const int end    = begin + blocks / SplitK + (warp < blocks % SplitK);

    // Track per-CTA best across grid-strided 32-col tiles (num_blocks = 320!)
    __shared__ float s_best_v[kTiles * 8];
    __shared__ int s_best_id[kTiles * 8];
    if (threadIdx.x < kTiles * 8) {
        s_best_v[threadIdx.x]  = -std::numeric_limits<float>::infinity();
        s_best_id[threadIdx.x] = 0;
    }
    __syncthreads();

    const int total_tiles = (valid_cols + 31) / 32;
    for (int tile_n = blockIdx.x; tile_n < total_tiles; tile_n += num_blocks) {
        const int col     = tile_n * 32 + qp * 8 + r;
        const int use_col = (col < valid_cols) ? col : 0;

        float c[kTiles][2][8] = {};
        for (int block = begin; block < end; ++block) {
            uint4 words[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                words[e] = __ldg(reinterpret_cast<const uint4*>(
                    w + static_cast<std::int64_t>(use_col) * k + block * 64 + e * 8));
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                half2 bh[4];
                u4_bf16_to_h2(words[e], bh);
                const auto* bb = reinterpret_cast<const unsigned*>(bh);
#pragma unroll
                for (int tile = 0; tile < kTiles; ++tile) {
                    const int t_row = tile * 8 + r;
                    half2 ah[4];
                    if (t_row < t) {
                        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                            x + static_cast<std::int64_t>(t_row) * k + block * 64 + e * 8));
                        u4_bf16_to_h2(raw, ah);
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { ah[j] = __half2half2(__ushort_as_half(0)); }
                    }
                    const auto* aa = reinterpret_cast<const unsigned*>(ah);
                    volta_mma_qp_n(c[tile][0], aa[0], aa[1], bb[0], bb[1]);
                    volta_mma_qp_n(c[tile][1], aa[2], aa[3], bb[2], bb[3]);
                }
            }
        }

#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cl  = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                partial[warp][(tile * 8 + row) * 32 + qp * 8 + cl] = c[tile][0][i] + c[tile][1][i];
            }
        }
        __syncthreads();

        // Each warp reduces its assigned rows (32 cols -> 1 max per row via warp_reduce_argmax!)
        for (int grow = warp; grow < t; grow += SplitK) {
            const int gcol = tile_n * 32 + lane;
            float val      = -std::numeric_limits<float>::infinity();
            if (gcol < valid_cols) {
                val = 0.0f;
#pragma unroll
                for (int s = 0; s < SplitK; ++s) { val += partial[s][grow * 32 + lane]; }
            }
            int id = gcol;
            warp_reduce_argmax(val, id);
            if (lane == 0) {
                const float prev_v = s_best_v[grow];
                const int prev_i   = s_best_id[grow];
                if (val > prev_v || (val == prev_v && id < prev_i)) {
                    s_best_v[grow]  = val;
                    s_best_id[grow] = id;
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x < t) {
        const int grow = threadIdx.x;
        block_vals[static_cast<std::int64_t>(grow) * num_blocks + blockIdx.x] = s_best_v[grow];
        block_ids[static_cast<std::int64_t>(grow) * num_blocks + blockIdx.x]  = s_best_id[grow];
    }
}

__global__ void reduce_block_argmax_kernel(const float* __restrict__ block_vals,
                                           const std::int32_t* __restrict__ block_ids,
                                           int num_blocks, int stride, float softcap,
                                           float* __restrict__ out_val,
                                           std::int32_t* __restrict__ out_id) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* bv        = block_vals + static_cast<std::int64_t>(row) * stride;
    const std::int32_t* bi = block_ids + static_cast<std::int64_t>(row) * stride;

    float v = -std::numeric_limits<float>::infinity();
    int id  = 0;
    for (int i = tid; i < num_blocks; i += 256) {
        const float cv = bv[i];
        const int ci   = bi[i];
        if (cv > v || (cv == v && ci < id)) {
            v  = cv;
            id = ci;
        }
    }
    warp_reduce_argmax(v, id);
    if (lane == 0) {
        s_val[warp] = v;
        s_idx[warp] = id;
    }
    __syncthreads();
    if (warp == 0) {
        v  = (lane < 8) ? s_val[lane] : -std::numeric_limits<float>::infinity();
        id = (lane < 8) ? s_idx[lane] : 0;
        warp_reduce_argmax(v, id);
        if (lane == 0) {
            if (softcap > 0.0f && isfinite(v)) { v = softcap * tanhf(v / softcap); }
            out_val[row] = v;
            out_id[row]  = id;
        }
    }
}

__device__ __forceinline__ __nv_bfloat16 apply_softcap_bf16(float raw, float softcap) {
    const float val = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
    return __float2bfloat16_rn(val);
}

// Fused T == 1 Unembed + Softcap + Valid-Cols Mask -> BF16
__global__ __launch_bounds__(128, 8) void unembed_bf16_1rpw_pf2_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int n, int k, float softcap, int valid_cols) {
    const int k8   = k >> 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= n) { return; }
    if (row >= valid_cols) {
        if (lane == 0) { out[row] = __float2bfloat16_rn(-std::numeric_limits<float>::infinity()); }
        return;
    }

    const uint4* wp = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    const uint4* xp = reinterpret_cast<const uint4*>(x);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (lane < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + lane);
        uint4 x_cur = __ldg(xp + lane);
        for (int i = lane; i < k8; i += 32) {
            uint4 w_nxt{}, x_nxt{};
            if (i + 32 < k8) {
                w_nxt = ld_global_cg_u4(wp + i + 32);
                x_nxt = __ldg(xp + i + 32);
            }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&x_cur);
            const float2 w0 = __bfloat1622float2(wb[0]), x0 = __bfloat1622float2(xb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]), x1 = __bfloat1622float2(xb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]), x2 = __bfloat1622float2(xb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]), x3 = __bfloat1622float2(xb[3]);
            a0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a0));
            a1 = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a1));
            a2 = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a2));
            a3 = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a3));
            w_cur = w_nxt;
            x_cur = x_nxt;
        }
    }
    const float sum = warp_reduce_sum((a0 + a1) + (a2 + a3));

    if (lane == 0) { out[row] = apply_softcap_bf16(sum, softcap); }
}

// Fused Small-T (T = 2..8) Unembed + Softcap + Valid-Cols Mask -> BF16
template <int ActiveT>
__global__ __launch_bounds__(128, 6) void unembed_bf16_small_t_16tpr_pf2_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int n, int k, float softcap, int valid_cols) {
    const int r_loc = threadIdx.x >> 4; // 0..7
    const int kl    = threadIdx.x & 15; // 0..15
    const int row   = blockIdx.x * 8 + r_loc;
    if (row >= n) { return; }
    if (row >= valid_cols) {
        if (kl == 0) {
            const __nv_bfloat16 neg_inf =
                __float2bfloat16_rn(-std::numeric_limits<float>::infinity());
#pragma unroll
            for (int ti = 0; ti < ActiveT; ++ti) {
                out[static_cast<std::int64_t>(ti) * n + row] = neg_inf;
            }
        }
        return;
    }

    const int k8       = k >> 3;
    const uint4* wp    = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    float acc[ActiveT] = {};

    if (kl < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + kl);
        for (int i = kl; i < k8; i += 16) {
            uint4 w_nxt{};
            if (i + 16 < k8) { w_nxt = ld_global_cg_u4(wp + i + 16); }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
            for (int ti = 0; ti < ActiveT; ++ti) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(ti) * k) + i);
                const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 x0 = __bfloat1622float2(xb[0]);
                const float2 x1 = __bfloat1622float2(xb[1]);
                const float2 x2 = __bfloat1622float2(xb[2]);
                const float2 x3 = __bfloat1622float2(xb[3]);
                acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
            }
            w_cur = w_nxt;
        }
    }

#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        const float sum = subwarp16_reduce_sum(acc[ti]);
        if (kl == 0) {
            out[static_cast<std::int64_t>(ti) * n + row] = apply_softcap_bf16(sum, softcap);
        }
    }
}

// Multi-CTA softcap + mask for FP32 logits when no argmax is needed (replaces 1-CTA bottleneck!)
__global__ void softcap_mask_f32_kernel(float* __restrict__ logits, int n, int t, float softcap,
                                        int valid_cols) {
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    if (row >= t || col >= n) { return; }
    float* lrow = logits + static_cast<std::int64_t>(row) * n;
    if (col < valid_cols) {
        if (softcap > 0.0f) { lrow[col] = softcap * tanhf(lrow[col] / softcap); }
    } else {
        lrow[col] = -std::numeric_limits<float>::infinity();
    }
}

__global__ void softcap_mask_argmax_f32_kernel(float* __restrict__ logits, int n, int t,
                                               float softcap, int valid_cols,
                                               float* __restrict__ out_vals,
                                               std::int32_t* __restrict__ out_ids) {
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int row  = blockIdx.x;
    if (row >= t) { return; }
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float* lrow  = logits + static_cast<std::int64_t>(row) * n;
    float best_v = -std::numeric_limits<float>::infinity();
    int best_id  = 0;

    for (int col = tid; col < n; col += 256) {
        float val;
        if (col < valid_cols) {
            const float raw = lrow[col];
            val             = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
        } else {
            val = -std::numeric_limits<float>::infinity();
        }
        lrow[col] = val;
        if (val > best_v || (val == best_v && col < best_id)) {
            best_v  = val;
            best_id = col;
        }
    }
    if (out_vals != nullptr && out_ids != nullptr) {
        warp_reduce_argmax(best_v, best_id);
        if (lane == 0) {
            s_val[warp] = best_v;
            s_idx[warp] = best_id;
        }
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_val[lane] : -std::numeric_limits<float>::infinity();
            int id  = (lane < 8) ? s_idx[lane] : 0;
            warp_reduce_argmax(v, id);
            if (lane == 0) {
                out_vals[row] = v;
                out_ids[row]  = id;
            }
        }
    }
}

// ============================================================================
// 6. Fused DSpark Markov Step: base_logits[b, v] + dot(latent[b], fold_w[v]) + fold_b[v] -> argmax
//    Supports multi-batch (B <= 8) reading fold_w [256, 100512] ONCE for ALL B lanes!
// ============================================================================

template <typename BaseT, typename LatentT, int MaxB>
__global__ __launch_bounds__(256, 2) void markov_logits_argmax_batched_kernel(
    const BaseT* __restrict__ base_logits, const LatentT* __restrict__ latent,
    const __nv_bfloat16* __restrict__ fold_w, const float* __restrict__ fold_b,
    int n_shard, int valid_cols, int batch, int base_row_stride, int base_row_offset,
    float* __restrict__ block_vals, std::int32_t* __restrict__ block_ids, int num_blocks_n) {
    constexpr int kWarps = 8;
    __shared__ float s_lat[MaxB][256];
    __shared__ float s_val[MaxB][kWarps];
    __shared__ int s_idx[MaxB][kWarps];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int b = 0; b < batch; ++b) {
        if constexpr (std::is_same_v<LatentT, __nv_bfloat16>) {
            s_lat[b][tid] = __bfloat162float(latent[static_cast<std::int64_t>(b) * 256 + tid]);
        } else {
            s_lat[b][tid] = latent[static_cast<std::int64_t>(b) * 256 + tid];
        }
    }
    __syncthreads();

    float lx[MaxB][8];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        if (b < batch) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { lx[b][j] = s_lat[b][lane * 8 + j]; }
        }
    }

    float best_v[MaxB];
    int best_id[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        best_v[b]  = -std::numeric_limits<float>::infinity();
        best_id[b] = 0;
    }

    const int rows_per_block = (valid_cols + num_blocks_n - 1) / num_blocks_n;
    const int r_begin        = blockIdx.x * rows_per_block;
    const int r_end          = min(valid_cols, r_begin + rows_per_block);

    // 4 rows/warp/iter -> 4x HBM2 MLP on fold_w + coalesced prefetch of fold_b & base_logits!
    for (int v0 = r_begin + warp * 4; v0 < r_end; v0 += kWarps * 4) {
        if (v0 + 3 < r_end) {
            const uint4 wv0 = ld_global_cg_u4(fold_w + static_cast<std::int64_t>(v0 + 0) * 256 + lane * 8);
            const uint4 wv1 = ld_global_cg_u4(fold_w + static_cast<std::int64_t>(v0 + 1) * 256 + lane * 8);
            const uint4 wv2 = ld_global_cg_u4(fold_w + static_cast<std::int64_t>(v0 + 2) * 256 + lane * 8);
            const uint4 wv3 = ld_global_cg_u4(fold_w + static_cast<std::int64_t>(v0 + 3) * 256 + lane * 8);

            // Coalesced prefetch of 4 fold_b + 4 base_logits across lanes 0..3 while fold_w streams!
            const float fb_mine = (lane < 4) ? __ldg(fold_b + v0 + lane) : 0.0f;
            float base_mine[MaxB];
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (b < batch && lane < 4) {
                    const std::int64_t brow =
                        static_cast<std::int64_t>(b) * base_row_stride + base_row_offset;
                    if constexpr (std::is_same_v<BaseT, __nv_bfloat16>) {
                        base_mine[b] = __bfloat162float(__ldg(base_logits + brow * n_shard + v0 + lane));
                    } else {
                        base_mine[b] = __ldg(base_logits + brow * n_shard + v0 + lane);
                    }
                } else {
                    base_mine[b] = 0.0f;
                }
            }

            const uint4 wvs[4] = {wv0, wv1, wv2, wv3};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wvs[r]);
                float wf[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(wb[j]);
                    wf[2 * j]      = f.x;
                    wf[2 * j + 1]  = f.y;
                }
                const float fb_r = __shfl_sync(0xFFFFFFFFu, fb_mine, r);
                const int vr     = v0 + r;
#pragma unroll
                for (int b = 0; b < MaxB; ++b) {
                    if (b < batch) {
                        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            a0 = fmaf(wf[2 * j], lx[b][2 * j], a0);
                            a1 = fmaf(wf[2 * j + 1], lx[b][2 * j + 1], a1);
                        }
                        const float acc    = warp_reduce_sum(a0 + a1);
                        const float base_r = __shfl_sync(0xFFFFFFFFu, base_mine[b], r);
                        if (lane == 0) {
                            const float total = base_r + acc + fb_r;
                            if (total > best_v[b] || (total == best_v[b] && vr < best_id[b])) {
                                best_v[b]  = total;
                                best_id[b] = vr;
                            }
                        }
                    }
                }
            }
        } else {
            for (int v = v0; v < r_end; ++v) {
                const uint4 wv = ld_global_cg_u4(
                    fold_w + static_cast<std::int64_t>(v) * 256 + lane * 8);
                const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float wf[8];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(wb[j]);
                    wf[2 * j]      = f.x;
                    wf[2 * j + 1]  = f.y;
                }
                const float fb_v = (lane == 0) ? __ldg(fold_b + v) : 0.0f;
#pragma unroll
                for (int b = 0; b < MaxB; ++b) {
                    if (b < batch) {
                        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            a0 = fmaf(wf[2 * j], lx[b][2 * j], a0);
                            a1 = fmaf(wf[2 * j + 1], lx[b][2 * j + 1], a1);
                        }
                        const float acc = warp_reduce_sum(a0 + a1);
                        if (lane == 0) {
                            const std::int64_t brow =
                                static_cast<std::int64_t>(b) * base_row_stride + base_row_offset;
                            float base_v;
                            if constexpr (std::is_same_v<BaseT, __nv_bfloat16>) {
                                base_v = __bfloat162float(__ldg(base_logits + brow * n_shard + v));
                            } else {
                                base_v = __ldg(base_logits + brow * n_shard + v);
                            }
                            const float total = base_v + acc + fb_v;
                            if (total > best_v[b] || (total == best_v[b] && v < best_id[b])) {
                                best_v[b]  = total;
                                best_id[b] = v;
                            }
                        }
                    }
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (b < batch) {
                s_val[b][warp] = best_v[b];
                s_idx[b][warp] = best_id[b];
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (b < batch) {
                float v = (lane < kWarps) ? s_val[b][lane] : -std::numeric_limits<float>::infinity();
                int id  = (lane < kWarps) ? s_idx[b][lane] : 0;
                warp_reduce_argmax(v, id);
                if (lane == 0) {
                    block_vals[static_cast<std::int64_t>(b) * num_blocks_n + blockIdx.x] = v;
                    block_ids[static_cast<std::int64_t>(b) * num_blocks_n + blockIdx.x]  = id;
                }
            }
        }
    }
}

template <typename OutT>
void dispatch_bf16_linear(const __nv_bfloat16* x, const __nv_bfloat16* w, OutT* out,
                          const __nv_bfloat16* bias, const __nv_bfloat16* residual,
                          int n, int k, int t, cudaStream_t stream) {
    if (k <= 0 || n <= 0 || t <= 0 || (k % 64 != 0)) {
        throw std::invalid_argument("inkling2_bf16_linear: requires positive N, T and K % 64 == 0");
    }
    if (t == 1) {
        if (n <= 512 && k >= 512) {
            constexpr int kSplit = 8;
            bf16_small_t_splitk_kernel<OutT, 1, kSplit>
                <<<n, kSplit * 32, 0, stream>>>(x, w, out, bias, residual, n, k);
        } else {
            const int blocks = (n + 3) / 4;
            bf16_gemv_1rpw_pf2_kernel<OutT>
                <<<blocks, 128, 0, stream>>>(x, w, out, bias, residual, n, k);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (t <= 8) {
        switch (t) {
        case 2: dispatch_bf16_small_t_fixed<OutT, 2>(x, w, out, bias, residual, n, k, stream); break;
        case 3: dispatch_bf16_small_t_fixed<OutT, 3>(x, w, out, bias, residual, n, k, stream); break;
        case 4: dispatch_bf16_small_t_fixed<OutT, 4>(x, w, out, bias, residual, n, k, stream); break;
        case 5: dispatch_bf16_small_t_fixed<OutT, 5>(x, w, out, bias, residual, n, k, stream); break;
        case 6: dispatch_bf16_small_t_fixed<OutT, 6>(x, w, out, bias, residual, n, k, stream); break;
        case 7: dispatch_bf16_small_t_fixed<OutT, 7>(x, w, out, bias, residual, n, k, stream); break;
        case 8: dispatch_bf16_small_t_fixed<OutT, 8>(x, w, out, bias, residual, n, k, stream); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (t <= 16 && k >= 512) {
        const int blocks = (n + 7) / 8;
        bf16_t9_16_16tpr_pf2_kernel<OutT>
            <<<blocks, 128, 0, stream>>>(x, w, out, bias, residual, n, k, t);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (t <= 32) {
        const int grid_x = (n + 31) / 32;
        if (k == 64) {
            if (t <= 16) {
                bf16_volta_qpn_ktiles_kernel<OutT, 2, 1><<<grid_x, 32, 0, stream>>>(x, w, out, bias, residual, n, k, t);
            } else if (t <= 24) {
                bf16_volta_qpn_ktiles_kernel<OutT, 3, 1><<<grid_x, 32, 0, stream>>>(x, w, out, bias, residual, n, k, t);
            } else {
                bf16_volta_qpn_ktiles_kernel<OutT, 4, 1><<<grid_x, 32, 0, stream>>>(x, w, out, bias, residual, n, k, t);
            }
        } else if (t <= 16) {
            if (n < 1024 && k >= 512) {
                bf16_volta_qpn_ktiles_kernel<OutT, 2, 8><<<grid_x, 256, 0, stream>>>(x, w, out, bias, residual, n, k, t);
            } else {
                bf16_volta_qpn_ktiles_kernel<OutT, 2, 4><<<grid_x, 128, 0, stream>>>(x, w, out, bias, residual, n, k, t);
            }
        } else if (t <= 24) {
            bf16_volta_qpn_ktiles_kernel<OutT, 3, 4><<<grid_x, 128, 0, stream>>>(x, w, out, bias, residual, n, k, t);
        } else {
            bf16_volta_qpn_ktiles_kernel<OutT, 4, 4><<<grid_x, 128, 0, stream>>>(x, w, out, bias, residual, n, k, t);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int gx128 = (n + 127) / 128;
    const int gy128 = (t + 127) / 128;
    if (t >= 128 && n >= 1024 && (gx128 * gy128) >= 80) {
        ensure_bf16_gemm128_carveout(stream);
        bf16_volta_tiled_gemm_db_kernel<OutT, 128, 128, 4, 2, 2>
            <<<dim3(gx128, gy128), 256, 0, stream>>>(x, w, out, bias, residual, n, k, t);
    } else {
        const dim3 grid((n + 63) / 64, (t + 63) / 64);
        bf16_volta_tiled_gemm_db_kernel<OutT, 64, 64, 2, 2, 2>
            <<<grid, 128, 0, stream>>>(x, w, out, bias, residual, n, k, t);
    }
    CUDA_CHECK(cudaGetLastError());
}

struct ArgmaxScratch {
    float* vals       = nullptr;
    std::int32_t* ids = nullptr;
    std::size_t cap   = 0;
};

ArgmaxScratch& get_argmax_scratch(int device, std::size_t needed) {
    static ArgmaxScratch scratches[8];
    ArgmaxScratch& s         = scratches[device & 7];
    const std::size_t target = std::max<std::size_t>(needed, 32768);
    if (s.cap < target) {
        if (s.vals) { (void)cudaFree(s.vals); }
        if (s.ids) { (void)cudaFree(s.ids); }
        CUDA_CHECK(cudaMalloc(&s.vals, target * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.ids, target * sizeof(std::int32_t)));
        s.cap = target;
    }
    return s;
}

template <int ActiveT>
void launch_unembed_small_t_argmax(const __nv_bfloat16* x, const __nv_bfloat16* w, int valid,
                                   int k, float softcap, ArgmaxScratch& scratch, float* max_vals,
                                   std::int32_t* max_ids, cudaStream_t stream) {
    constexpr int kTpr   = (ActiveT == 1) ? 32 : 16;
    constexpr int kRpb   = 128 / kTpr;
    const int max_blks   = (valid + kRpb - 1) / kRpb;
    const int num_blocks = std::min(480, max_blks);
    unembed_small_t_argmax_pf2_kernel<ActiveT, kTpr><<<num_blocks, 128, 0, stream>>>(
        x, w, valid, k, num_blocks, scratch.vals, scratch.ids);
    CUDA_CHECK(cudaGetLastError());
    reduce_block_argmax_kernel<<<ActiveT, 256, 0, stream>>>(
        scratch.vals, scratch.ids, num_blocks, num_blocks, softcap, max_vals, max_ids);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// 6b. Opt-In Per-Row Scaled INT8 / FP8 E4M3 LM Head Quantization & Kernels
// ============================================================================

__device__ __forceinline__ std::uint8_t float_to_e4m3fn(float x) {
    if (!isfinite(x)) { return (x < 0.0f) ? 0xFEu : 0x7Eu; }
    const std::uint32_t bits = __float_as_uint(x);
    const std::uint32_t sign = (bits >> 24) & 0x80u;
    const float ax           = fminf(fabsf(x), 448.0f);
    if (ax < 0.015625f) { // < 2^-6: subnormals m * 2^-9, m in [0..7], rounding to 8 -> 0x08
        const int m = __float2int_rn(ax * 512.0f);
        return static_cast<std::uint8_t>(sign | static_cast<std::uint32_t>(m));
    }
    const std::uint32_t ab  = __float_as_uint(ax);
    int e_e4m3              = static_cast<int>((ab >> 23) & 0xFFu) - 120;
    const std::uint32_t m32 = ab & 0x7FFFFFu;
    const std::uint32_t rem = m32 & 0xFFFFFu;
    const std::uint32_t lsb = (m32 >> 20) & 1u;
    std::uint32_t m3        = (m32 >> 20) + ((rem > 0x80000u || (rem == 0x80000u && lsb != 0u)) ? 1u : 0u);
    if (m3 == 8u) {
        m3 = 0u;
        ++e_e4m3;
    }
    std::uint32_t code = (static_cast<std::uint32_t>(e_e4m3) << 3) | m3;
    if (code > 0x7Eu) { code = 0x7Eu; }
    return static_cast<std::uint8_t>(sign | code);
}

template <bool IsFp8>
__device__ __forceinline__ void quant8_decode4_h2(std::uint32_t word, half2& lo, half2& hi) {
    if constexpr (IsFp8) {
        constexpr std::uint32_t kSign = 0x80008000u;
        constexpr std::uint32_t kExpM = 0x3F803F80u;
        const std::uint32_t p0        = __byte_perm(word, 0u, 0x4140);
        const std::uint32_t p1        = __byte_perm(word, 0u, 0x4342);
        const std::uint32_t v0        = ((p0 << 8) & kSign) | ((p0 << 7) & kExpM);
        const std::uint32_t v1        = ((p1 << 8) & kSign) | ((p1 << 7) & kExpM);
        lo                            = *reinterpret_cast<const half2*>(&v0);
        hi                            = *reinterpret_cast<const half2*>(&v1);
    } else {
        const std::uint32_t ux = word ^ 0x80808080u;
        const std::uint32_t p0 = __byte_perm(ux, 0x00006464u, 0x5140);
        const std::uint32_t p1 = __byte_perm(ux, 0x00006464u, 0x5342);
        const half2 kInv128    = __float2half2_rn(0.0078125f);
        const half2 kNeg9      = __float2half2_rn(-9.0f);
        lo                     = __hfma2(*reinterpret_cast<const half2*>(&p0), kInv128, kNeg9);
        hi                     = __hfma2(*reinterpret_cast<const half2*>(&p1), kInv128, kNeg9);
    }
}

template <bool IsFp8>
__device__ __forceinline__ constexpr float quant8_scale_mul() {
    return IsFp8 ? 256.0f : 128.0f;
}

template <bool IsFp8>
__device__ __forceinline__ constexpr float quant8_f32_scale_mul() {
    return IsFp8 ? 256.0f : 1.0f;
}

// Fast Volta SM70 decode of 8 packed INT8 or FP8-E4M3FN weights -> float[8]:
// - INT8: branchless PRMT + FP32 magic-bias FADD (exact signed int8, full-rate FP32/INT32, 0 F2F!)
// - FP8:  E4M3->FP16/256 + half2->float2 (amortized once across all ActiveT tokens!)
template <bool IsFp8>
__device__ __forceinline__ void quant8_decode8_f32(std::uint32_t w0, std::uint32_t w1,
                                                   float (&wf)[8]) {
    if constexpr (IsFp8) {
        half2 h0, h1, h2, h3;
        quant8_decode4_h2<true>(w0, h0, h1);
        quant8_decode4_h2<true>(w1, h2, h3);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
        wf[0]           = f0.x;
        wf[1]           = f0.y;
        wf[2]           = f1.x;
        wf[3]           = f1.y;
        wf[4]           = f2.x;
        wf[5]           = f2.y;
        wf[6]           = f3.x;
        wf[7]           = f3.y;
    } else {
        constexpr std::uint32_t kF32Bias = 0x4B000000u; // 2^23 = 8388608.0f
        constexpr float kSubBias         = -8388736.0f; // -(2^23 + 128)
        const std::uint32_t u0           = w0 ^ 0x80808080u;
        const std::uint32_t u1           = w1 ^ 0x80808080u;
        wf[0] = __uint_as_float(__byte_perm(u0, kF32Bias, 0x7440)) + kSubBias;
        wf[1] = __uint_as_float(__byte_perm(u0, kF32Bias, 0x7441)) + kSubBias;
        wf[2] = __uint_as_float(__byte_perm(u0, kF32Bias, 0x7442)) + kSubBias;
        wf[3] = __uint_as_float(__byte_perm(u0, kF32Bias, 0x7443)) + kSubBias;
        wf[4] = __uint_as_float(__byte_perm(u1, kF32Bias, 0x7440)) + kSubBias;
        wf[5] = __uint_as_float(__byte_perm(u1, kF32Bias, 0x7441)) + kSubBias;
        wf[6] = __uint_as_float(__byte_perm(u1, kF32Bias, 0x7442)) + kSubBias;
        wf[7] = __uint_as_float(__byte_perm(u1, kF32Bias, 0x7443)) + kSubBias;
    }
}

template <bool IsFp8>
__device__ __forceinline__ void quant8_u4_to_h2x8(const uint4& w_q, half2 (&wh0)[4], half2 (&wh1)[4]) {
    quant8_decode4_h2<IsFp8>(w_q.x, wh0[0], wh0[1]);
    quant8_decode4_h2<IsFp8>(w_q.y, wh0[2], wh0[3]);
    quant8_decode4_h2<IsFp8>(w_q.z, wh1[0], wh1[1]);
    quant8_decode4_h2<IsFp8>(w_q.w, wh1[2], wh1[3]);
}

template <bool IsFp8>
__global__ void quantize_rowwise_wave_kernel(const __nv_bfloat16* __restrict__ src_base,
                                             std::uint8_t* __restrict__ dst_base,
                                             float* __restrict__ scales_out, int row_beg,
                                             int src_row_base, int k) {
    __shared__ float s_max[4];
    const int row  = row_beg + static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* srow = src_base + static_cast<std::int64_t>(row - src_row_base) * k;
    float amax                = 0.0f;
    for (int j = tid; j < k; j += 128) {
        amax = fmaxf(amax, fabsf(__bfloat162float(srow[j])));
    }
    amax = warp_reduce_max(amax);
    if (lane == 0) { s_max[warp] = amax; }
    __syncthreads();
    const float row_amax  = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    constexpr float kMaxQ = IsFp8 ? 448.0f : 127.0f;
    const float scale     = (row_amax > 0.0f) ? (row_amax / kMaxQ) : 0.0f;
    const float inv_s     = (row_amax > 0.0f) ? (kMaxQ / row_amax) : 0.0f;
    if (tid == 0) { scales_out[row] = scale; }

    std::uint8_t* drow = dst_base + static_cast<std::int64_t>(row) * k;
    for (int j = tid; j < k; j += 128) {
        const float v = __bfloat162float(srow[j]);
        if constexpr (IsFp8) {
            drow[j] = float_to_e4m3fn(v * inv_s);
        } else {
            const int q = min(127, max(-127, __float2int_rn(v * inv_s)));
            drow[j]     = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
        }
    }
}

template <int ActiveT, bool IsFp8>
__global__ __launch_bounds__(128, 6) void unembed_quant8_small_t_argmax_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w_q,
    const float* __restrict__ w_scales, int valid_cols, int k, int num_blocks,
    float* __restrict__ block_vals, std::int32_t* __restrict__ block_ids) {
    constexpr int kTpr = 16;
    constexpr int kRpb = 8;
    __shared__ float s_val[ActiveT][kRpb];
    __shared__ int s_idx[ActiveT][kRpb];

    const int k16   = k >> 4;
    const int r_loc = static_cast<int>(threadIdx.x) >> 4;
    const int kl    = static_cast<int>(threadIdx.x) & 15;

    float best_v[ActiveT];
    int best_id[ActiveT];
#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        best_v[ti]  = -std::numeric_limits<float>::infinity();
        best_id[ti] = 0;
    }

    for (int row = static_cast<int>(blockIdx.x) * kRpb + r_loc; row < valid_cols;
         row += num_blocks * kRpb) {
        const uint4* wp    = reinterpret_cast<const uint4*>(w_q + static_cast<std::int64_t>(row) * k);
        float acc[ActiveT] = {};
        if (kl < k16) {
            uint4 w_cur = ld_global_cg_u4(wp + kl);
            for (int i = kl; i < k16; i += kTpr) {
                uint4 w_nxt{};
                if (i + kTpr < k16) { w_nxt = ld_global_cg_u4(wp + i + kTpr); }
                {
                    float wf[8];
                    quant8_decode8_f32<IsFp8>(w_cur.x, w_cur.y, wf);
#pragma unroll
                    for (int ti = 0; ti < ActiveT; ++ti) {
                        const uint4 xv = __ldg(
                            reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(ti) * k) +
                            i * 2 + 0);
                        const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        const float2 x0 = __bfloat1622float2(xb[0]);
                        const float2 x1 = __bfloat1622float2(xb[1]);
                        const float2 x2 = __bfloat1622float2(xb[2]);
                        const float2 x3 = __bfloat1622float2(xb[3]);
                        acc[ti]         = fmaf(wf[0], x0.x, fmaf(wf[1], x0.y, acc[ti]));
                        acc[ti]         = fmaf(wf[2], x1.x, fmaf(wf[3], x1.y, acc[ti]));
                        acc[ti]         = fmaf(wf[4], x2.x, fmaf(wf[5], x2.y, acc[ti]));
                        acc[ti]         = fmaf(wf[6], x3.x, fmaf(wf[7], x3.y, acc[ti]));
                    }
                }
                {
                    float wf[8];
                    quant8_decode8_f32<IsFp8>(w_cur.z, w_cur.w, wf);
#pragma unroll
                    for (int ti = 0; ti < ActiveT; ++ti) {
                        const uint4 xv = __ldg(
                            reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(ti) * k) +
                            i * 2 + 1);
                        const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        const float2 x0 = __bfloat1622float2(xb[0]);
                        const float2 x1 = __bfloat1622float2(xb[1]);
                        const float2 x2 = __bfloat1622float2(xb[2]);
                        const float2 x3 = __bfloat1622float2(xb[3]);
                        acc[ti]         = fmaf(wf[0], x0.x, fmaf(wf[1], x0.y, acc[ti]));
                        acc[ti]         = fmaf(wf[2], x1.x, fmaf(wf[3], x1.y, acc[ti]));
                        acc[ti]         = fmaf(wf[4], x2.x, fmaf(wf[5], x2.y, acc[ti]));
                        acc[ti]         = fmaf(wf[6], x3.x, fmaf(wf[7], x3.y, acc[ti]));
                    }
                }
                w_cur = w_nxt;
            }
        }
        const float rscale = __ldg(w_scales + row) * quant8_f32_scale_mul<IsFp8>();
#pragma unroll
        for (int ti = 0; ti < ActiveT; ++ti) {
            const float val = subwarp16_reduce_sum(acc[ti]) * rscale;
            if (kl == 0 && (val > best_v[ti] || (val == best_v[ti] && row < best_id[ti]))) {
                best_v[ti]  = val;
                best_id[ti] = row;
            }
        }
    }

    if (kl == 0) {
#pragma unroll
        for (int ti = 0; ti < ActiveT; ++ti) {
            s_val[ti][r_loc] = best_v[ti];
            s_idx[ti][r_loc] = best_id[ti];
        }
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        const int lane = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int ti = 0; ti < ActiveT; ++ti) {
            float v = (lane < kRpb) ? s_val[ti][lane] : -std::numeric_limits<float>::infinity();
            int id  = (lane < kRpb) ? s_idx[ti][lane] : 0;
            warp_reduce_argmax(v, id);
            if (lane == 0) {
                block_vals[static_cast<std::int64_t>(ti) * num_blocks + blockIdx.x] = v;
                block_ids[static_cast<std::int64_t>(ti) * num_blocks + blockIdx.x]  = id;
            }
        }
    }
}

template <int kTiles, int SplitK, bool IsFp8>
__global__ __launch_bounds__(
    SplitK * 32, (kTiles <= 2 ? 16 : 4) / SplitK < 1 ? 1 : (kTiles <= 2 ? 16 : 4) / SplitK)
void unembed_quant8_qpn_argmax_kernel(const __nv_bfloat16* __restrict__ x,
                                      const std::uint8_t* __restrict__ w_q,
                                      const float* __restrict__ w_scales, int valid_cols, int k,
                                      int t, int num_blocks, float* __restrict__ block_vals,
                                      std::int32_t* __restrict__ block_ids) {
    __shared__ float partial[SplitK][kTiles * 8 * 32];
    __shared__ float s_best_v[kTiles * 8];
    __shared__ int s_best_id[kTiles * 8];
    if (threadIdx.x < kTiles * 8) {
        s_best_v[threadIdx.x]  = -std::numeric_limits<float>::infinity();
        s_best_id[threadIdx.x] = 0;
    }
    __syncthreads();

    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int blocks = k / 64;
    const int begin  = warp * (blocks / SplitK) + min(warp, blocks % SplitK);
    const int end    = begin + blocks / SplitK + (warp < blocks % SplitK);

    const int total_tiles = (valid_cols + 31) / 32;
    for (int tile_n = static_cast<int>(blockIdx.x); tile_n < total_tiles; tile_n += num_blocks) {
        const int col     = tile_n * 32 + qp * 8 + r;
        const int use_col = (col < valid_cols) ? col : 0;

        float c[kTiles][2][8] = {};
        for (int block = begin; block < end; ++block) {
            uint4 words[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                words[e] = __ldg(reinterpret_cast<const uint4*>(
                    w_q + static_cast<std::int64_t>(use_col) * k + block * 64 + e * 16));
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                half2 bh[2][4];
                quant8_u4_to_h2x8<IsFp8>(words[e], bh[0], bh[1]);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k_off = block * 64 + e * 16 + sub * 8;
                    const auto* bb  = reinterpret_cast<const unsigned*>(bh[sub]);
#pragma unroll
                    for (int tile = 0; tile < kTiles; ++tile) {
                        const int t_row = tile * 8 + r;
                        half2 ah[4];
                        if (t_row < t) {
                            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                                x + static_cast<std::int64_t>(t_row) * k + k_off));
                            u4_bf16_to_h2(raw, ah);
                        } else {
#pragma unroll
                            for (int j = 0; j < 4; ++j) { ah[j] = __half2half2(__ushort_as_half(0)); }
                        }
                        const auto* aa = reinterpret_cast<const unsigned*>(ah);
                        volta_mma_qp_n(c[tile][0], aa[0], aa[1], bb[0], bb[1]);
                        volta_mma_qp_n(c[tile][1], aa[2], aa[3], bb[2], bb[3]);
                    }
                }
            }
        }

#pragma unroll
        for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cl  = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
                partial[warp][(tile * 8 + row) * 32 + qp * 8 + cl] = c[tile][0][i] + c[tile][1][i];
            }
        }
        __syncthreads();

        const int gcol     = tile_n * 32 + lane;
        const float rscale = (gcol < valid_cols) ? (__ldg(w_scales + gcol) * quant8_scale_mul<IsFp8>()) : 0.0f;
        for (int grow = warp; grow < t; grow += SplitK) {
            float val = -std::numeric_limits<float>::infinity();
            if (gcol < valid_cols) {
                val = 0.0f;
#pragma unroll
                for (int s = 0; s < SplitK; ++s) { val += partial[s][grow * 32 + lane]; }
                val *= rscale;
            }
            int id = gcol;
            warp_reduce_argmax(val, id);
            if (lane == 0) {
                const float prev_v = s_best_v[grow];
                const int prev_i   = s_best_id[grow];
                if (val > prev_v || (val == prev_v && id < prev_i)) {
                    s_best_v[grow]  = val;
                    s_best_id[grow] = id;
                }
            }
        }
        __syncthreads();
    }

    if (static_cast<int>(threadIdx.x) < t) {
        const int grow = static_cast<int>(threadIdx.x);
        block_vals[static_cast<std::int64_t>(grow) * num_blocks + blockIdx.x] = s_best_v[grow];
        block_ids[static_cast<std::int64_t>(grow) * num_blocks + blockIdx.x]  = s_best_id[grow];
    }
}

template <int ActiveT, typename OutT, bool IsFp8, bool ApplyUnembed>
__global__ __launch_bounds__(128, 6) void quant8_small_t_out_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ w_q,
    const float* __restrict__ w_scales, const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual, OutT* __restrict__ out, int n, int k,
    float softcap, int valid_cols) {
    const int k16   = k >> 4;
    const int r_loc = static_cast<int>(threadIdx.x) >> 4;
    const int kl    = static_cast<int>(threadIdx.x) & 15;
    const int row   = static_cast<int>(blockIdx.x) * 8 + r_loc;
    if (row >= n) { return; }
    if constexpr (ApplyUnembed) {
        if (row >= valid_cols) {
            if (kl == 0) {
                const float neg_inf = -std::numeric_limits<float>::infinity();
#pragma unroll
                for (int ti = 0; ti < ActiveT; ++ti) {
                    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                        out[static_cast<std::int64_t>(ti) * n + row] = __float2bfloat16_rn(neg_inf);
                    } else {
                        out[static_cast<std::int64_t>(ti) * n + row] = neg_inf;
                    }
                }
            }
            return;
        }
    }

    const uint4* wp    = reinterpret_cast<const uint4*>(w_q + static_cast<std::int64_t>(row) * k);
    float acc[ActiveT] = {};
    if (kl < k16) {
        uint4 w_cur = ld_global_cg_u4(wp + kl);
        for (int i = kl; i < k16; i += 16) {
            uint4 w_nxt{};
            if (i + 16 < k16) { w_nxt = ld_global_cg_u4(wp + i + 16); }
            {
                float wf[8];
                quant8_decode8_f32<IsFp8>(w_cur.x, w_cur.y, wf);
#pragma unroll
                for (int ti = 0; ti < ActiveT; ++ti) {
                    const uint4 xv = __ldg(
                        reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(ti) * k) +
                        i * 2 + 0);
                    const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 x0 = __bfloat1622float2(xb[0]);
                    const float2 x1 = __bfloat1622float2(xb[1]);
                    const float2 x2 = __bfloat1622float2(xb[2]);
                    const float2 x3 = __bfloat1622float2(xb[3]);
                    acc[ti]         = fmaf(wf[0], x0.x, fmaf(wf[1], x0.y, acc[ti]));
                    acc[ti]         = fmaf(wf[2], x1.x, fmaf(wf[3], x1.y, acc[ti]));
                    acc[ti]         = fmaf(wf[4], x2.x, fmaf(wf[5], x2.y, acc[ti]));
                    acc[ti]         = fmaf(wf[6], x3.x, fmaf(wf[7], x3.y, acc[ti]));
                }
            }
            {
                float wf[8];
                quant8_decode8_f32<IsFp8>(w_cur.z, w_cur.w, wf);
#pragma unroll
                for (int ti = 0; ti < ActiveT; ++ti) {
                    const uint4 xv = __ldg(
                        reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(ti) * k) +
                        i * 2 + 1);
                    const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 x0 = __bfloat1622float2(xb[0]);
                    const float2 x1 = __bfloat1622float2(xb[1]);
                    const float2 x2 = __bfloat1622float2(xb[2]);
                    const float2 x3 = __bfloat1622float2(xb[3]);
                    acc[ti]         = fmaf(wf[0], x0.x, fmaf(wf[1], x0.y, acc[ti]));
                    acc[ti]         = fmaf(wf[2], x1.x, fmaf(wf[3], x1.y, acc[ti]));
                    acc[ti]         = fmaf(wf[4], x2.x, fmaf(wf[5], x2.y, acc[ti]));
                    acc[ti]         = fmaf(wf[6], x3.x, fmaf(wf[7], x3.y, acc[ti]));
                }
            }
            w_cur = w_nxt;
        }
    }

    const float rscale = __ldg(w_scales + row) * quant8_f32_scale_mul<IsFp8>();
    const float bv     = (!ApplyUnembed && bias != nullptr) ? __bfloat162float(__ldg(bias + row)) : 0.0f;
#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        const float sum = subwarp16_reduce_sum(acc[ti]);
        if (kl == 0) {
            float val = sum * rscale;
            if constexpr (ApplyUnembed) {
                if (softcap > 0.0f) { val = softcap * tanhf(val / softcap); }
            } else {
                val += bv;
                if (residual != nullptr) {
                    val += __bfloat162float(residual[static_cast<std::int64_t>(ti) * n + row]);
                }
            }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                out[static_cast<std::int64_t>(ti) * n + row] = __float2bfloat16_rn(val);
            } else {
                out[static_cast<std::int64_t>(ti) * n + row] = val;
            }
        }
    }
}

template <int kTiles, int SplitK, typename OutT, bool IsFp8>
__global__ __launch_bounds__(
    SplitK * 32, (kTiles <= 2 ? 16 : 4) / SplitK < 1 ? 1 : (kTiles <= 2 ? 16 : 4) / SplitK)
void quant8_linear_qpn_kernel(const __nv_bfloat16* __restrict__ x,
                              const std::uint8_t* __restrict__ w_q,
                              const float* __restrict__ w_scales,
                              const __nv_bfloat16* __restrict__ bias,
                              const __nv_bfloat16* __restrict__ residual, OutT* __restrict__ out,
                              int n, int k, int t) {
    __shared__ float partial[SplitK][kTiles * 8 * 32];
    const int blk     = static_cast<int>(blockIdx.x);
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int qp      = (lane >> 2) & 3;
    const int r       = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int col     = blk * 32 + qp * 8 + r;
    const int use_col = (col < n) ? col : 0;

    const int blocks = k / 64;
    const int begin  = warp * (blocks / SplitK) + min(warp, blocks % SplitK);
    const int end    = begin + blocks / SplitK + (warp < blocks % SplitK);

    float c[kTiles][2][8] = {};
    for (int block = begin; block < end; ++block) {
        uint4 words[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            words[e] = __ldg(reinterpret_cast<const uint4*>(
                w_q + static_cast<std::int64_t>(use_col) * k + block * 64 + e * 16));
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            half2 bh[2][4];
            quant8_u4_to_h2x8<IsFp8>(words[e], bh[0], bh[1]);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int k_off = block * 64 + e * 16 + sub * 8;
                const auto* bb  = reinterpret_cast<const unsigned*>(bh[sub]);
#pragma unroll
                for (int tile = 0; tile < kTiles; ++tile) {
                    const int t_row = tile * 8 + r;
                    half2 ah[4];
                    if (t_row < t) {
                        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                            x + static_cast<std::int64_t>(t_row) * k + k_off));
                        u4_bf16_to_h2(raw, ah);
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) { ah[j] = __half2half2(__ushort_as_half(0)); }
                    }
                    const auto* aa = reinterpret_cast<const unsigned*>(ah);
                    volta_mma_qp_n(c[tile][0], aa[0], aa[1], bb[0], bb[1]);
                    volta_mma_qp_n(c[tile][1], aa[2], aa[3], bb[2], bb[3]);
                }
            }
        }
    }

#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cl  = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            partial[warp][(tile * 8 + row) * 32 + qp * 8 + cl] = c[tile][0][i] + c[tile][1][i];
        }
    }
    __syncthreads();

    const int gcol   = blk * 32 + lane;
    const float rsc  = (gcol < n) ? (__ldg(w_scales + gcol) * quant8_scale_mul<IsFp8>()) : 0.0f;
    const float bval = (gcol < n && bias != nullptr) ? __bfloat162float(bias[gcol]) : 0.0f;
    constexpr int kOut = kTiles * 8 * 32;
    for (int e = static_cast<int>(threadIdx.x); e < kOut; e += SplitK * 32) {
        const int grow = e >> 5;
        if (grow < t && gcol < n) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < SplitK; ++s) { sum += partial[s][e]; }
            sum = sum * rsc + bval;
            if (residual != nullptr) {
                sum += __bfloat162float(residual[static_cast<std::int64_t>(grow) * n + gcol]);
            }
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                out[static_cast<std::int64_t>(grow) * n + gcol] = __float2bfloat16_rn(sum);
            } else {
                out[static_cast<std::int64_t>(grow) * n + gcol] = sum;
            }
        }
    }
}

template <bool IsFp8>
__global__ __launch_bounds__(128, 4) void quant8_dequant_matmul_bf16_kernel(
    const std::uint8_t* __restrict__ w_q, const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ b_bf16, __nv_bfloat16* __restrict__ out_bf16,
    int n_w, int n_b, int k) {
    const int row_w = static_cast<int>(blockIdx.x);
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int col_b = static_cast<int>(blockIdx.y) * 4 + warp;
    if (row_w >= n_w || col_b >= n_b) { return; }

    const int k16    = k >> 4;
    const uint4* wp  = reinterpret_cast<const uint4*>(w_q + static_cast<std::int64_t>(row_w) * k);
    const uint4* bp  = reinterpret_cast<const uint4*>(b_bf16 + static_cast<std::int64_t>(col_b) * k);
    float acc        = 0.0f;
    for (int i = lane; i < k16; i += 32) {
        half2 wh0[4], wh1[4], bh0[4], bh1[4];
        quant8_u4_to_h2x8<IsFp8>(__ldg(wp + i), wh0, wh1);
        u4_bf16_to_h2(__ldg(bp + i * 2 + 0), bh0);
        u4_bf16_to_h2(__ldg(bp + i * 2 + 1), bh1);
        acc += h2_dot8_f32(wh0, bh0) + h2_dot8_f32(wh1, bh1);
    }
    const float sum = warp_reduce_sum(acc) * __ldg(w_scales + row_w) * quant8_scale_mul<IsFp8>();
    if (lane == 0) {
        out_bf16[static_cast<std::int64_t>(row_w) * n_b + col_b] = __float2bfloat16_rn(sum);
    }
}

template <typename OutT, bool IsFp8>
void dispatch_quant8_linear(const __nv_bfloat16* x, const std::uint8_t* w_q, const float* w_scales,
                            const __nv_bfloat16* bias, const __nv_bfloat16* residual, OutT* out,
                            int n, int k, int t, cudaStream_t stream) {
    if ((k & 15) != 0 || k < 16) {
        throw std::invalid_argument("inkling2_bf16_linear (quant8): k must be a positive multiple of 16");
    }
    if (t <= 8) {
        const int blocks = (n + 7) / 8;
        switch (t) {
        case 1: quant8_small_t_out_kernel<1, OutT, IsFp8, false><<<blocks, 128, 0, stream>>>(x, w_q, w_scales, bias, residual, out, n, k, 0.0f, n); break;
        case 2: quant8_small_t_out_kernel<2, OutT, IsFp8, false><<<blocks, 128, 0, stream>>>(x, w_q, w_scales, bias, residual, out, n, k, 0.0f, n); break;
        case 3: quant8_small_t_out_kernel<3, OutT, IsFp8, false><<<blocks, 128, 0, stream>>>(x, w_q, w_scales, bias, residual, out, n, k, 0.0f, n); break;
        case 4: quant8_small_t_out_kernel<4, OutT, IsFp8, false><<<blocks, 128, 0, stream>>>(x, w_q, w_scales, bias, residual, out, n, k, 0.0f, n); break;
        case 5: quant8_small_t_out_kernel<5, OutT, IsFp8, false><<<blocks, 128, 0, stream>>>(x, w_q, w_scales, bias, residual, out, n, k, 0.0f, n); break;
        case 6: quant8_small_t_out_kernel<6, OutT, IsFp8, false><<<blocks, 128, 0, stream>>>(x, w_q, w_scales, bias, residual, out, n, k, 0.0f, n); break;
        case 7: quant8_small_t_out_kernel<7, OutT, IsFp8, false><<<blocks, 128, 0, stream>>>(x, w_q, w_scales, bias, residual, out, n, k, 0.0f, n); break;
        case 8: quant8_small_t_out_kernel<8, OutT, IsFp8, false><<<blocks, 128, 0, stream>>>(x, w_q, w_scales, bias, residual, out, n, k, 0.0f, n); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if ((k % 64) == 0 && k >= 256) {
        const int blocks = (n + 31) / 32;
        for (int t0 = 0; t0 < t; t0 += 32) {
            const int tb       = std::min(32, t - t0);
            const auto* xsub   = x + static_cast<std::int64_t>(t0) * k;
            const auto* rsub   = residual ? (residual + static_cast<std::int64_t>(t0) * n) : nullptr;
            auto* osub         = out + static_cast<std::int64_t>(t0) * n;
            if (tb <= 8) {
                quant8_linear_qpn_kernel<1, 4, OutT, IsFp8><<<blocks, 128, 0, stream>>>(
                    xsub, w_q, w_scales, bias, rsub, osub, n, k, tb);
            } else if (tb <= 16) {
                quant8_linear_qpn_kernel<2, 4, OutT, IsFp8><<<blocks, 128, 0, stream>>>(
                    xsub, w_q, w_scales, bias, rsub, osub, n, k, tb);
            } else if (tb <= 24) {
                quant8_linear_qpn_kernel<3, 4, OutT, IsFp8><<<blocks, 128, 0, stream>>>(
                    xsub, w_q, w_scales, bias, rsub, osub, n, k, tb);
            } else {
                quant8_linear_qpn_kernel<4, 4, OutT, IsFp8><<<blocks, 128, 0, stream>>>(
                    xsub, w_q, w_scales, bias, rsub, osub, n, k, tb);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }
    for (int t0 = 0; t0 < t; t0 += 8) {
        const int tb = std::min(8, t - t0);
        dispatch_quant8_linear<OutT, IsFp8>(
            x + static_cast<std::int64_t>(t0) * k, w_q, w_scales, bias,
            residual ? (residual + static_cast<std::int64_t>(t0) * n) : nullptr,
            out + static_cast<std::int64_t>(t0) * n, n, k, tb, stream);
    }
}

template <bool IsFp8>
void launch_quant8_unembed_argmax(const __nv_bfloat16* xp, const std::uint8_t* wp,
                                  const float* w_scales, int valid, int k, int t, float softcap,
                                  float* mv, std::int32_t* mi, cudaStream_t stream) {
    if ((k & 15) != 0 || k < 16) {
        throw std::invalid_argument("inkling2_unembed_project (quant8): k must be a multiple of 16");
    }
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (t <= 8) {
        const int num_blocks = std::min(480, (valid + 7) / 8);
        auto& sc             = get_argmax_scratch(dev, static_cast<std::size_t>(t) * num_blocks);
        switch (t) {
        case 1: unembed_quant8_small_t_argmax_kernel<1, IsFp8><<<num_blocks, 128, 0, stream>>>(xp, wp, w_scales, valid, k, num_blocks, sc.vals, sc.ids); break;
        case 2: unembed_quant8_small_t_argmax_kernel<2, IsFp8><<<num_blocks, 128, 0, stream>>>(xp, wp, w_scales, valid, k, num_blocks, sc.vals, sc.ids); break;
        case 3: unembed_quant8_small_t_argmax_kernel<3, IsFp8><<<num_blocks, 128, 0, stream>>>(xp, wp, w_scales, valid, k, num_blocks, sc.vals, sc.ids); break;
        case 4: unembed_quant8_small_t_argmax_kernel<4, IsFp8><<<num_blocks, 128, 0, stream>>>(xp, wp, w_scales, valid, k, num_blocks, sc.vals, sc.ids); break;
        case 5: unembed_quant8_small_t_argmax_kernel<5, IsFp8><<<num_blocks, 128, 0, stream>>>(xp, wp, w_scales, valid, k, num_blocks, sc.vals, sc.ids); break;
        case 6: unembed_quant8_small_t_argmax_kernel<6, IsFp8><<<num_blocks, 128, 0, stream>>>(xp, wp, w_scales, valid, k, num_blocks, sc.vals, sc.ids); break;
        case 7: unembed_quant8_small_t_argmax_kernel<7, IsFp8><<<num_blocks, 128, 0, stream>>>(xp, wp, w_scales, valid, k, num_blocks, sc.vals, sc.ids); break;
        case 8: unembed_quant8_small_t_argmax_kernel<8, IsFp8><<<num_blocks, 128, 0, stream>>>(xp, wp, w_scales, valid, k, num_blocks, sc.vals, sc.ids); break;
        }
        CUDA_CHECK(cudaGetLastError());
        reduce_block_argmax_kernel<<<t, 256, 0, stream>>>(
            sc.vals, sc.ids, num_blocks, num_blocks, softcap, mv, mi);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if ((k % 64) != 0 || k < 256) {
        for (int t0 = 0; t0 < t; t0 += 8) {
            const int tb = std::min(8, t - t0);
            launch_quant8_unembed_argmax<IsFp8>(xp + static_cast<std::int64_t>(t0) * k, wp,
                                                w_scales, valid, k, tb, softcap, mv + t0, mi + t0,
                                                stream);
        }
        return;
    }
    for (int t0 = 0; t0 < t; t0 += 32) {
        const int tb         = std::min(32, t - t0);
        const int num_blocks = std::min(320, (valid + 31) / 32);
        auto& sc             = get_argmax_scratch(dev, static_cast<std::size_t>(tb) * num_blocks);
        const auto* xsub     = xp + static_cast<std::int64_t>(t0) * k;
        if (tb <= 8) {
            unembed_quant8_qpn_argmax_kernel<1, 4, IsFp8><<<num_blocks, 128, 0, stream>>>(
                xsub, wp, w_scales, valid, k, tb, num_blocks, sc.vals, sc.ids);
        } else if (tb <= 16) {
            unembed_quant8_qpn_argmax_kernel<2, 4, IsFp8><<<num_blocks, 128, 0, stream>>>(
                xsub, wp, w_scales, valid, k, tb, num_blocks, sc.vals, sc.ids);
        } else if (tb <= 24) {
            unembed_quant8_qpn_argmax_kernel<3, 4, IsFp8><<<num_blocks, 128, 0, stream>>>(
                xsub, wp, w_scales, valid, k, tb, num_blocks, sc.vals, sc.ids);
        } else {
            unembed_quant8_qpn_argmax_kernel<4, 4, IsFp8><<<num_blocks, 128, 0, stream>>>(
                xsub, wp, w_scales, valid, k, tb, num_blocks, sc.vals, sc.ids);
        }
        CUDA_CHECK(cudaGetLastError());
        reduce_block_argmax_kernel<<<tb, 256, 0, stream>>>(
            sc.vals, sc.ids, num_blocks, num_blocks, softcap, mv + t0, mi + t0);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

void inkling2_quantize_rowwise_inplace(Tensor& w, Tensor& scales_out, DType target_dtype,
                                       cudaStream_t stream) {
    if (w.data == nullptr || w.dtype != DType::BF16 ||
        (target_dtype != DType::I8 && target_dtype != DType::FP8_E4M3FN)) {
        throw std::invalid_argument(
            "inkling2_quantize_rowwise_inplace: requires BF16 source and I8/FP8_E4M3FN target");
    }
    const int k = w.ne[0];
    const int n = w.ne[1];
    if (k <= 0 || n <= 0 || (k & 15) != 0) {
        throw std::invalid_argument(
            "inkling2_quantize_rowwise_inplace: k must be a positive multiple of 16 and n > 0");
    }
    const std::size_t orig_bytes  = static_cast<std::size_t>(n) * static_cast<std::size_t>(k) * 2ULL;
    const std::size_t code_bytes  = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
    const std::size_t scales_off  = (code_bytes + 255ULL) & ~255ULL;
    const std::size_t scale_bytes = static_cast<std::size_t>(n) * sizeof(float);
    if (scales_off + scale_bytes > orig_bytes) {
        throw std::invalid_argument(
            "inkling2_quantize_rowwise_inplace: tensor buffer too small for in-place codes + scales");
    }

    // Transient staging: FP32 scales[N] + row-0 backup (2*K bytes) -> ~400 KiB peak, 0 resident extra VRAM!
    const std::size_t row0_off   = (scale_bytes + 255ULL) & ~255ULL;
    const std::size_t tmp_bytes  = row0_off + static_cast<std::size_t>(k) * 2ULL;
    std::byte* d_tmp             = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
    float* d_scales              = reinterpret_cast<float*>(d_tmp);
    void* d_row0                 = d_tmp + row0_off;
    auto* dst_u8                 = static_cast<std::uint8_t*>(w.data);

    // Wave 0: back up row 0 (2*K bytes) so write [0, K) never aliases read [0, 2*K)
    CUDA_CHECK(cudaMemcpyAsync(d_row0, w.data, static_cast<std::size_t>(k) * 2ULL,
                               cudaMemcpyDeviceToDevice, stream));

    auto run_waves = [&]<bool IsFp8>() {
        quantize_rowwise_wave_kernel<IsFp8><<<1, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_row0), dst_u8, d_scales, 0, 0, k);
        // Waves w >= 1: rows [row_beg, row_end) with row_end <= 2 * row_beg -> 100% disjoint read/write!
        for (int row_beg = 1; row_beg < n; row_beg <<= 1) {
            const int row_end = std::min(n, row_beg << 1);
            const int count   = row_end - row_beg;
            quantize_rowwise_wave_kernel<IsFp8><<<count, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(w.data), dst_u8, d_scales, row_beg, 0, k);
        }
    };

    if (target_dtype == DType::FP8_E4M3FN) { run_waves.template operator()<true>(); }
    else { run_waves.template operator()<false>(); }
    CUDA_CHECK(cudaGetLastError());

    // All codes now reside in [0, code_bytes); second half [scales_off, ...) is completely free!
    void* scales_dst = static_cast<std::byte*>(w.data) + scales_off;
    CUDA_CHECK(cudaMemcpyAsync(scales_dst, d_scales, scale_bytes, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_tmp));

    w          = Tensor(w.data, target_dtype, {k, n});
    scales_out = Tensor(scales_dst, DType::FP32, {n});
}

void inkling2_quant8_dequant_matmul_bf16(const Tensor& w_q, const Tensor& w_scales,
                                         const Tensor& b_bf16, Tensor& out_bf16,
                                         cudaStream_t stream) {
    const int k   = w_q.ne[0];
    const int n_w = w_q.ne[1];
    const int n_b = b_bf16.ne[1];
    if ((w_q.dtype != DType::I8 && w_q.dtype != DType::FP8_E4M3FN) ||
        w_scales.dtype != DType::FP32 || b_bf16.dtype != DType::BF16 ||
        out_bf16.dtype != DType::BF16 || b_bf16.ne[0] != k || w_scales.ne[0] != n_w ||
        out_bf16.ne[0] != n_b || out_bf16.ne[1] != n_w || (k & 15) != 0) {
        throw std::invalid_argument("inkling2_quant8_dequant_matmul_bf16: invalid arguments");
    }
    const dim3 grid(n_w, (n_b + 3) / 4);
    if (w_q.dtype == DType::FP8_E4M3FN) {
        quant8_dequant_matmul_bf16_kernel<true><<<grid, 128, 0, stream>>>(
            static_cast<const std::uint8_t*>(w_q.data), static_cast<const float*>(w_scales.data),
            static_cast<const __nv_bfloat16*>(b_bf16.data),
            static_cast<__nv_bfloat16*>(out_bf16.data), n_w, n_b, k);
    } else {
        quant8_dequant_matmul_bf16_kernel<false><<<grid, 128, 0, stream>>>(
            static_cast<const std::uint8_t*>(w_q.data), static_cast<const float*>(w_scales.data),
            static_cast<const __nv_bfloat16*>(b_bf16.data),
            static_cast<__nv_bfloat16*>(out_bf16.data), n_w, n_b, k);
    }
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_ensure_argmax_scratch(int device, std::size_t min_blocks) {
    int prev = 0;
    CUDA_CHECK(cudaGetDevice(&prev));
    if (prev != device) { CUDA_CHECK(cudaSetDevice(device)); }
    (void)get_argmax_scratch(device, min_blocks);
    if (prev != device) { CUDA_CHECK(cudaSetDevice(prev)); }
}

void inkling2_bf16_linear(const Tensor& x, const Tensor& w, Tensor& out, cudaStream_t stream,
                          const Tensor* bias, const Tensor* residual,
                          const Tensor* w_row_scales) {
    const int k = x.ne[0];
    const int t = x.ne[1];
    const int n = w.ne[1];
    if (w.ne[0] != k || out.ne[0] != n || out.ne[1] != t) {
        throw std::invalid_argument("inkling2_bf16_linear: shape mismatch");
    }
    const auto* bp = bias ? static_cast<const __nv_bfloat16*>(bias->data) : nullptr;
    const auto* rp = residual ? static_cast<const __nv_bfloat16*>(residual->data) : nullptr;

    if (w.dtype == DType::I8 || w.dtype == DType::FP8_E4M3FN) {
        if (x.dtype != DType::BF16 || w_row_scales == nullptr ||
            w_row_scales->dtype != DType::FP32 || w_row_scales->ne[0] != n) {
            throw std::invalid_argument(
                "inkling2_bf16_linear: I8/FP8_E4M3FN weights require BF16 x and FP32 w_row_scales[N]");
        }
        const auto* xp   = static_cast<const __nv_bfloat16*>(x.data);
        const auto* wp   = static_cast<const std::uint8_t*>(w.data);
        const auto* wsp  = static_cast<const float*>(w_row_scales->data);
        const bool is_f8 = (w.dtype == DType::FP8_E4M3FN);
        if (out.dtype == DType::BF16) {
            auto* op = static_cast<__nv_bfloat16*>(out.data);
            if (is_f8) { dispatch_quant8_linear<__nv_bfloat16, true>(xp, wp, wsp, bp, rp, op, n, k, t, stream); }
            else { dispatch_quant8_linear<__nv_bfloat16, false>(xp, wp, wsp, bp, rp, op, n, k, t, stream); }
        } else if (out.dtype == DType::FP32) {
            auto* op = static_cast<float*>(out.data);
            if (is_f8) { dispatch_quant8_linear<float, true>(xp, wp, wsp, bp, rp, op, n, k, t, stream); }
            else { dispatch_quant8_linear<float, false>(xp, wp, wsp, bp, rp, op, n, k, t, stream); }
        } else {
            throw std::invalid_argument("inkling2_bf16_linear: out must be BF16 or FP32");
        }
        return;
    }

    if (x.dtype != DType::BF16 || w.dtype != DType::BF16) {
        throw std::invalid_argument("inkling2_bf16_linear: x and w must be BF16");
    }
    const auto* xp = static_cast<const __nv_bfloat16*>(x.data);
    const auto* wp = static_cast<const __nv_bfloat16*>(w.data);
    if (out.dtype == DType::BF16) {
        dispatch_bf16_linear<__nv_bfloat16>(
            xp, wp, static_cast<__nv_bfloat16*>(out.data), bp, rp, n, k, t, stream);
    } else if (out.dtype == DType::FP32) {
        dispatch_bf16_linear<float>(
            xp, wp, static_cast<float*>(out.data), bp, rp, n, k, t, stream);
    } else {
        throw std::invalid_argument("inkling2_bf16_linear: out must be BF16 or FP32");
    }
}

// ============================================================================
// 7. Fused Paired & Triple BF16 Linear (eliminates tail waves & 108 launches/step!)
// ============================================================================

template <int ActiveT, int WarpsPerRow>
__global__ __launch_bounds__(WarpsPerRow * 32, 2) void bf16_pair_small_t_splitk_kernel(
    const __nv_bfloat16* __restrict__ x0, const __nv_bfloat16* __restrict__ w0,
    __nv_bfloat16* __restrict__ out0, int n0,
    const __nv_bfloat16* __restrict__ x1, const __nv_bfloat16* __restrict__ w1,
    __nv_bfloat16* __restrict__ out1, int n1, int k) {
    __shared__ float smem[ActiveT][WarpsPerRow];
    const bool second      = (static_cast<int>(blockIdx.x) >= n0);
    const int row          = second ? (static_cast<int>(blockIdx.x) - n0) : static_cast<int>(blockIdx.x);
    const int n            = second ? n1 : n0;
    if (row >= n) { return; }
    const __nv_bfloat16* x = second ? x1 : x0;
    const __nv_bfloat16* w = second ? w1 : w0;
    __nv_bfloat16* out     = second ? out1 : out0;

    const int warp            = threadIdx.x >> 5;
    const int lane            = threadIdx.x & 31;
    const __nv_bfloat16* wrow = w + static_cast<std::int64_t>(row) * k;
    const int k8              = k >> 3;
    float acc[ActiveT]        = {};

    for (int i = threadIdx.x; i < k8; i += WarpsPerRow * 32) {
        const uint4 wv = ld_global_cg_u4(reinterpret_cast<const uint4*>(wrow) + i);
        const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float wf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(wb[j]);
            wf[2 * j]      = f.x;
            wf[2 * j + 1]  = f.y;
        }
#pragma unroll
        for (int ti = 0; ti < ActiveT; ++ti) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<std::int64_t>(ti) * k) + i);
            const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xf = __bfloat1622float2(xb[j]);
                a0              = fmaf(wf[2 * j], xf.x, a0);
                a1              = fmaf(wf[2 * j + 1], xf.y, a1);
            }
            acc[ti] += a0 + a1;
        }
    }

#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        const float ws = warp_reduce_sum(acc[ti]);
        if (lane == 0) { smem[ti][warp] = ws; }
    }
    __syncthreads();

    if (warp == 0 && lane < ActiveT) {
        const int ti = lane;
        float sum    = 0.0f;
#pragma unroll
        for (int s = 0; s < WarpsPerRow; ++s) { sum += smem[ti][s]; }
        out[static_cast<std::int64_t>(ti) * n + row] = __float2bfloat16_rn(sum);
    }
}

// Flat scalar argument struct: ZERO array indexing -> ZERO 96-byte local stack frame!
struct Bf16MultiArgs {
    const __nv_bfloat16* x0;
    const __nv_bfloat16* x1;
    const __nv_bfloat16* x2;
    const __nv_bfloat16* x3;
    const __nv_bfloat16* x4;
    const __nv_bfloat16* w0;
    const __nv_bfloat16* w1;
    const __nv_bfloat16* w2;
    const __nv_bfloat16* w3;
    const __nv_bfloat16* w4;
    __nv_bfloat16* out0;
    __nv_bfloat16* out1;
    __nv_bfloat16* out2;
    __nv_bfloat16* out3;
    __nv_bfloat16* out4;
    int n0;
    int n1;
    int n2;
    int n3;
    int n4;
    int b0;
    int b01;
    int b012;
    int b0123;
};

template <int NumSegs>
__device__ __forceinline__ void select_multi_seg(const Bf16MultiArgs& args, int& blk,
                                                 const __nv_bfloat16*& x,
                                                 const __nv_bfloat16*& w,
                                                 __nv_bfloat16*& out, int& n) {
    if constexpr (NumSegs == 5) {
        if (blk >= args.b0123) {
            blk -= args.b0123;
            x = args.x4; w = args.w4; out = args.out4; n = args.n4;
            return;
        }
        if (blk >= args.b012) {
            blk -= args.b012;
            x = args.x3; w = args.w3; out = args.out3; n = args.n3;
            return;
        }
    }
    if (blk >= args.b01) {
        blk -= args.b01;
        x   = args.x2;
        w   = args.w2;
        out = args.out2;
        n   = args.n2;
    } else if (blk >= args.b0) {
        blk -= args.b0;
        x   = args.x1;
        w   = args.w1;
        out = args.out1;
        n   = args.n1;
    } else {
        x   = args.x0;
        w   = args.w0;
        out = args.out0;
        n   = args.n0;
    }
}

template <int NumSegs>
__global__ __launch_bounds__(128, 8) void bf16_multi_gemv_1rpw_pf2_kernel(
    Bf16MultiArgs args, int k) {
    int blk = blockIdx.x;
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    __nv_bfloat16* out;
    int n;
    select_multi_seg<NumSegs>(args, blk, x, w, out, n);

    const int k8   = k >> 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blk * 4 + warp;
    if (row >= n) { return; }

    const uint4* wp = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    const uint4* xp = reinterpret_cast<const uint4*>(x);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (lane < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + lane);
        uint4 x_cur = __ldg(xp + lane);
        for (int i = lane; i < k8; i += 32) {
            uint4 w_nxt{}, x_nxt{};
            if (i + 32 < k8) {
                w_nxt = ld_global_cg_u4(wp + i + 32);
                x_nxt = __ldg(xp + i + 32);
            }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&x_cur);
            const float2 w0 = __bfloat1622float2(wb[0]), x0 = __bfloat1622float2(xb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]), x1 = __bfloat1622float2(xb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]), x2 = __bfloat1622float2(xb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]), x3 = __bfloat1622float2(xb[3]);
            a0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a0));
            a1 = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a1));
            a2 = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a2));
            a3 = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a3));
            w_cur = w_nxt;
            x_cur = x_nxt;
        }
    }
    const float sum = warp_reduce_sum((a0 + a1) + (a2 + a3));
    if (lane == 0) { out[row] = __float2bfloat16_rn(sum); }
}

// Fused T == 1 QKV + Last-CTA K/V SConv + K-clip + V-RMSNorm + Direct KV Write!
template <int NumSegs>
__global__ __launch_bounds__(128, 6) void bf16_multi_gemv_kv_1rpw_pf2_kernel(
    Bf16MultiArgs args, int k, Inkling2QkvKvWriteArgs kw_args) {
    __shared__ float s_sq[2][4];
    __shared__ int s_is_last;

    const int gblk = static_cast<int>(blockIdx.x);
    int blk        = gblk;
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    __nv_bfloat16* out;
    int n;
    select_multi_seg<NumSegs>(args, blk, x, w, out, n);

    const int k8   = k >> 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blk * 4 + warp;
    if (row < n) {
        const uint4* wp = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
        const uint4* xp = reinterpret_cast<const uint4*>(x);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (lane < k8) {
            uint4 w_cur = ld_global_cg_u4(wp + lane);
            uint4 x_cur = __ldg(xp + lane);
            for (int i = lane; i < k8; i += 32) {
                uint4 w_nxt{}, x_nxt{};
                if (i + 32 < k8) {
                    w_nxt = ld_global_cg_u4(wp + i + 32);
                    x_nxt = __ldg(xp + i + 32);
                }
                const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
                const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&x_cur);
                const float2 w0 = __bfloat1622float2(wb[0]), x0 = __bfloat1622float2(xb[0]);
                const float2 w1 = __bfloat1622float2(wb[1]), x1 = __bfloat1622float2(xb[1]);
                const float2 w2 = __bfloat1622float2(wb[2]), x2 = __bfloat1622float2(xb[2]);
                const float2 w3 = __bfloat1622float2(wb[3]), x3 = __bfloat1622float2(xb[3]);
                a0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, a0));
                a1 = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, a1));
                a2 = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, a2));
                a3 = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, a3));
                w_cur = w_nxt;
                x_cur = x_nxt;
            }
        }
        const float sum = warp_reduce_sum((a0 + a1) + (a2 + a3));
        if (lane == 0) { out[row] = __float2bfloat16_rn(sum); }
    }

    const int kv_end_blk = (NumSegs == 3) ? args.b01 : args.b0123;
    if (gblk >= kv_end_blk) { return; }

    __threadfence();
    __syncthreads();
    const int h               = (gblk < args.b01) ? (blk >> 5) : blk;
    constexpr int kTargetBlks = (NumSegs == 3) ? 64 : 66;
    if (threadIdx.x == 0) {
        s_is_last = (atomicAdd(kw_args.kv_done + h, 1) == kTargetBlks - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) { return; }
    if (threadIdx.x == 0) { kw_args.kv_done[h] = 0; }

    qkv_last_cta_finish_kv_head<(NumSegs == 5), false, 1>(
        h, args.out0, args.out1, (NumSegs == 5) ? args.out2 : nullptr,
        (NumSegs == 5) ? args.out3 : nullptr, kw_args, s_sq);
}

// Fused T in [2..4] QKV + Last-CTA K/V SConv + K-clip + V-RMSNorm + Direct KV Write!
template <int NumSegs, int ActiveT, bool IsVerify>
__global__ __launch_bounds__(128, 6) void bf16_multi_small_t_kv_32tpr_pf2_kernel(
    Bf16MultiArgs args, int k, Inkling2QkvKvWriteArgs kw_args) {
    __shared__ float s_sq[2][4];
    __shared__ int s_is_last;

    const int gblk = static_cast<int>(blockIdx.x);
    int blk        = gblk;
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    __nv_bfloat16* out;
    int n;
    select_multi_seg<NumSegs>(args, blk, x, w, out, n);

    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31; // 0..31
    const int row  = blk * 4 + warp;
    if (row < n) {
        const int k8       = k >> 3;
        const uint4* wp_it = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k) + lane;
        const uint4* xp_it = reinterpret_cast<const uint4*>(x) + lane;
        float acc[ActiveT] = {};

        if (lane < k8) {
            uint4 w_cur = ld_global_cg_u4(wp_it);
            int rem     = k8 - lane;
            for (; rem > 0; rem -= 32) {
                uint4 w_nxt{};
                if (rem > 32) { w_nxt = ld_global_cg_u4(wp_it + 32); }
                wp_it += 32;
                const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
                const float2 w0 = __bfloat1622float2(wb[0]);
                const float2 w1 = __bfloat1622float2(wb[1]);
                const float2 w2 = __bfloat1622float2(wb[2]);
                const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
                for (int ti = 0; ti < ActiveT; ++ti) {
                    const uint4 xv  = __ldg(xp_it + static_cast<std::int64_t>(ti) * k8);
                    const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 x0 = __bfloat1622float2(xb[0]);
                    const float2 x1 = __bfloat1622float2(xb[1]);
                    const float2 x2 = __bfloat1622float2(xb[2]);
                    const float2 x3 = __bfloat1622float2(xb[3]);
                    acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                    acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                    acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                    acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
                }
                xp_it += 32;
                w_cur = w_nxt;
            }
        }

#pragma unroll
        for (int ti = 0; ti < ActiveT; ++ti) {
            const float sum = warp_reduce_sum(acc[ti]);
            if (lane == 0) { out[static_cast<std::int64_t>(ti) * n + row] = __float2bfloat16_rn(sum); }
        }
    }

    const int kv_end_blk = (NumSegs == 3) ? args.b01 : args.b0123;
    if (gblk >= kv_end_blk) { return; }

    __threadfence();
    __syncthreads();
    const int h               = (gblk < args.b01) ? (blk >> 5) : blk;
    constexpr int kTargetBlks = (NumSegs == 3) ? 64 : 66;
    if (threadIdx.x == 0) {
        s_is_last = (atomicAdd(kw_args.kv_done + h, 1) == kTargetBlks - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) { return; }
    if (threadIdx.x == 0) { kw_args.kv_done[h] = 0; }

    qkv_last_cta_finish_kv_head<(NumSegs == 5), IsVerify, ActiveT>(
        h, args.out0, args.out1, (NumSegs == 5) ? args.out2 : nullptr,
        (NumSegs == 5) ? args.out3 : nullptr, kw_args, s_sq);
}

// Fused T in [2..8] QKV + Last-CTA K/V SConv + Direct KV Write!
template <int NumSegs, int ActiveT, bool IsVerify>
__global__ __launch_bounds__(128, ActiveT <= 4 ? 6 : 4) void bf16_multi_small_t_kv_16tpr_pf2_kernel(
    Bf16MultiArgs args, int k, Inkling2QkvKvWriteArgs kw_args) {
    __shared__ float s_sq[2][4];
    __shared__ int s_is_last;

    const int gblk = static_cast<int>(blockIdx.x);
    int blk        = gblk;
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    __nv_bfloat16* out;
    int n;
    select_multi_seg<NumSegs>(args, blk, x, w, out, n);

    const int r_loc = threadIdx.x >> 4;
    const int kl    = threadIdx.x & 15;
    const int row   = blk * 8 + r_loc;
    if (row < n) {
        const int k8       = k >> 3;
        const uint4* wp_it = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k) + kl;
        const uint4* xp_it = reinterpret_cast<const uint4*>(x) + kl;
        float acc[ActiveT] = {};

        if (kl < k8) {
            uint4 w_cur = ld_global_cg_u4(wp_it);
            int rem     = k8 - kl;
            for (; rem > 0; rem -= 16) {
                uint4 w_nxt{};
                if (rem > 16) { w_nxt = ld_global_cg_u4(wp_it + 16); }
                wp_it += 16;
                const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
                const float2 w0 = __bfloat1622float2(wb[0]);
                const float2 w1 = __bfloat1622float2(wb[1]);
                const float2 w2 = __bfloat1622float2(wb[2]);
                const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
                for (int ti = 0; ti < ActiveT; ++ti) {
                    const uint4 xv  = __ldg(xp_it + static_cast<std::int64_t>(ti) * k8);
                    const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 x0 = __bfloat1622float2(xb[0]);
                    const float2 x1 = __bfloat1622float2(xb[1]);
                    const float2 x2 = __bfloat1622float2(xb[2]);
                    const float2 x3 = __bfloat1622float2(xb[3]);
                    acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                    acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                    acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                    acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
                }
                xp_it += 16;
                w_cur = w_nxt;
            }
        }

#pragma unroll
        for (int ti = 0; ti < ActiveT; ++ti) {
            const float sum = subwarp16_reduce_sum(acc[ti]);
            if (kl == 0) { out[static_cast<std::int64_t>(ti) * n + row] = __float2bfloat16_rn(sum); }
        }
    }

    const int kv_end_blk = (NumSegs == 3) ? args.b01 : args.b0123;
    if (gblk >= kv_end_blk) { return; }

    __threadfence();
    __syncthreads();
    constexpr int kTargetBlks = (NumSegs == 3) ? 32 : 34;

    const int h_start = (gblk < args.b01) ? (blk >> 4) : (blk * 2);
    const int h_cnt   = (NumSegs == 5 && gblk >= args.b01) ? 2 : 1;
#pragma unroll 1
    for (int dh = 0; dh < h_cnt; ++dh) {
        const int h = h_start + dh;
        if (threadIdx.x == 0) {
            s_is_last = (atomicAdd(kw_args.kv_done + h, 1) == kTargetBlks - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last) {
            if (threadIdx.x == 0) { kw_args.kv_done[h] = 0; }
            qkv_last_cta_finish_kv_head<(NumSegs == 5), IsVerify, ActiveT>(
                h, args.out0, args.out1, (NumSegs == 5) ? args.out2 : nullptr,
                (NumSegs == 5) ? args.out3 : nullptr, kw_args, s_sq);
        }
        if (dh + 1 < h_cnt) { __syncthreads(); }
    }
}

template <int NumSegs, int ActiveT>
__global__ __launch_bounds__(128, 6) void bf16_multi_small_t_32tpr_pf2_kernel(
    Bf16MultiArgs args, int k) {
    int blk = blockIdx.x;
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    __nv_bfloat16* out;
    int n;
    select_multi_seg<NumSegs>(args, blk, x, w, out, n);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blk * 4 + warp;
    if (row >= n) { return; }

    const int k8       = k >> 3;
    const uint4* wp_it = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k) + lane;
    const uint4* xp_it = reinterpret_cast<const uint4*>(x) + lane;
    float acc[ActiveT] = {};

    if (lane < k8) {
        uint4 w_cur = ld_global_cg_u4(wp_it);
        int rem     = k8 - lane;
        for (; rem > 0; rem -= 32) {
            uint4 w_nxt{};
            if (rem > 32) { w_nxt = ld_global_cg_u4(wp_it + 32); }
            wp_it += 32;
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
            for (int ti = 0; ti < ActiveT; ++ti) {
                const uint4 xv  = __ldg(xp_it + static_cast<std::int64_t>(ti) * k8);
                const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 x0 = __bfloat1622float2(xb[0]);
                const float2 x1 = __bfloat1622float2(xb[1]);
                const float2 x2 = __bfloat1622float2(xb[2]);
                const float2 x3 = __bfloat1622float2(xb[3]);
                acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
            }
            xp_it += 32;
            w_cur = w_nxt;
        }
    }

#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        const float sum = warp_reduce_sum(acc[ti]);
        if (lane == 0) { out[static_cast<std::int64_t>(ti) * n + row] = __float2bfloat16_rn(sum); }
    }
}

template <int NumSegs, int ActiveT>
__global__ __launch_bounds__(128, 6) void bf16_multi_small_t_16tpr_pf2_kernel(
    Bf16MultiArgs args, int k) {
    int blk = blockIdx.x;
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    __nv_bfloat16* out;
    int n;
    select_multi_seg<NumSegs>(args, blk, x, w, out, n);

    const int r_loc = threadIdx.x >> 4;
    const int kl    = threadIdx.x & 15;
    const int row   = blk * 8 + r_loc;
    if (row >= n) { return; }

    const int k8       = k >> 3;
    const uint4* wp    = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    float acc[ActiveT] = {};

    if (kl < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + kl);
        for (int i = kl; i < k8; i += 16) {
            uint4 w_nxt{};
            if (i + 16 < k8) { w_nxt = ld_global_cg_u4(wp + i + 16); }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]);
#pragma unroll
            for (int ti = 0; ti < ActiveT; ++ti) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(ti) * k) + i);
                const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 x0 = __bfloat1622float2(xb[0]);
                const float2 x1 = __bfloat1622float2(xb[1]);
                const float2 x2 = __bfloat1622float2(xb[2]);
                const float2 x3 = __bfloat1622float2(xb[3]);
                acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
            }
            w_cur = w_nxt;
        }
    }

#pragma unroll
    for (int ti = 0; ti < ActiveT; ++ti) {
        const float sum = subwarp16_reduce_sum(acc[ti]);
        if (kl == 0) { out[static_cast<std::int64_t>(ti) * n + row] = __float2bfloat16_rn(sum); }
    }
}

template <int NumSegs>
__global__ __launch_bounds__(128, 4) void bf16_multi_t9_16_16tpr_pf2_kernel(
    Bf16MultiArgs args, int k, int t) {
    int blk = blockIdx.x;
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    __nv_bfloat16* out;
    int n;
    select_multi_seg<NumSegs>(args, blk, x, w, out, n);

    const int r_loc = threadIdx.x >> 4;
    const int kl    = threadIdx.x & 15;
    const int row   = blk * 8 + r_loc;
    if (row >= n) { return; }

    const int k8    = k >> 3;
    const uint4* wp = reinterpret_cast<const uint4*>(w + static_cast<std::int64_t>(row) * k);
    float acc[16]   = {};

    if (kl < k8) {
        uint4 w_cur = ld_global_cg_u4(wp + kl);
        for (int i = kl; i < k8; i += 16) {
            uint4 w_nxt{};
            if (i + 16 < k8) { w_nxt = ld_global_cg_u4(wp + i + 16); }
            const auto* wb  = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
            const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]);
            for (int ti = 0; ti < t; ++ti) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(ti) * k) + i);
                const auto* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 x0 = __bfloat1622float2(xb[0]);
                const float2 x1 = __bfloat1622float2(xb[1]);
                const float2 x2 = __bfloat1622float2(xb[2]);
                const float2 x3 = __bfloat1622float2(xb[3]);
                acc[ti] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[ti]));
                acc[ti] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[ti]));
                acc[ti] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[ti]));
                acc[ti] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[ti]));
            }
            w_cur = w_nxt;
        }
    }

    for (int ti = 0; ti < t; ++ti) {
        const float sum = subwarp16_reduce_sum(acc[ti]);
        if (kl == 0) { out[static_cast<std::int64_t>(ti) * n + row] = __float2bfloat16_rn(sum); }
    }
}

template <int NumSegs, int kTiles, int SplitK>
__global__ __launch_bounds__(
    SplitK * 32, (kTiles <= 2 ? 16 : 4) / SplitK < 1 ? 1 : (kTiles <= 2 ? 16 : 4) / SplitK)
void bf16_multi_volta_qpn_ktiles_kernel(Bf16MultiArgs args, int k, int t) {
    __shared__ float partial[SplitK][kTiles * 8 * 32];
    int blk = blockIdx.x;
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    __nv_bfloat16* out;
    int n;
    select_multi_seg<NumSegs>(args, blk, x, w, out, n);

    const int lane    = threadIdx.x & 31;
    const int warp    = threadIdx.x >> 5;
    const int qp      = (lane >> 2) & 3;
    const int r       = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int col     = blk * 32 + qp * 8 + r;
    const int use_col = (col < n) ? col : 0;

    const int blocks = k / 64;
    const int begin  = warp * (blocks / SplitK) + min(warp, blocks % SplitK);
    const int end    = begin + blocks / SplitK + (warp < blocks % SplitK);

    float c[kTiles][2][8] = {};
    for (int block = begin; block < end; ++block) {
        uint4 words[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            words[e] = __ldg(reinterpret_cast<const uint4*>(
                w + static_cast<std::int64_t>(use_col) * k + block * 64 + e * 8));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            half2 bh[4];
            u4_bf16_to_h2(words[e], bh);
            const auto* bb = reinterpret_cast<const unsigned*>(bh);
#pragma unroll
            for (int tile = 0; tile < kTiles; ++tile) {
                const int t_row = tile * 8 + r;
                half2 ah[4];
                if (t_row < t) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                        x + static_cast<std::int64_t>(t_row) * k + block * 64 + e * 8));
                    u4_bf16_to_h2(raw, ah);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j) { ah[j] = __half2half2(__ushort_as_half(0)); }
                }
                const auto* aa = reinterpret_cast<const unsigned*>(ah);
                volta_mma_qp_n(c[tile][0], aa[0], aa[1], bb[0], bb[1]);
                volta_mma_qp_n(c[tile][1], aa[2], aa[3], bb[2], bb[3]);
            }
        }
    }

#pragma unroll
    for (int tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cl  = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            partial[warp][(tile * 8 + row) * 32 + qp * 8 + cl] = c[tile][0][i] + c[tile][1][i];
        }
    }
    __syncthreads();

    constexpr int kOut = kTiles * 8 * 32;
    for (int e = threadIdx.x; e < kOut; e += SplitK * 32) {
        const int grow = e >> 5;
        const int cl   = e & 31;
        const int gcol = blk * 32 + cl;
        if (grow < t && gcol < n) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < SplitK; ++s) { sum += partial[s][e]; }
            out[static_cast<std::int64_t>(grow) * n + gcol] = __float2bfloat16_rn(sum);
        }
    }
}

template <int NumSegs>
void dispatch_bf16_multi(const Bf16MultiArgs& base_args, int k, int t, cudaStream_t stream) {
    auto set_blocks = [&](Bf16MultiArgs& a, int rows_per_blk) -> int {
        a.b0         = (a.n0 + rows_per_blk - 1) / rows_per_blk;
        const int b1 = (a.n1 + rows_per_blk - 1) / rows_per_blk;
        const int b2 = (a.n2 + rows_per_blk - 1) / rows_per_blk;
        a.b01        = a.b0 + b1;
        if constexpr (NumSegs == 3) {
            return a.b01 + b2;
        } else {
            a.b012       = a.b01 + b2;
            const int b3 = (a.n3 + rows_per_blk - 1) / rows_per_blk;
            const int b4 = (a.n4 + rows_per_blk - 1) / rows_per_blk;
            a.b0123      = a.b012 + b3;
            return a.b0123 + b4;
        }
    };

    Bf16MultiArgs args = base_args;
    if (t == 1) {
        const int g = set_blocks(args, 4);
        bf16_multi_gemv_1rpw_pf2_kernel<NumSegs><<<g, 128, 0, stream>>>(args, k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (t <= 4) {
        const int g = set_blocks(args, 4);
        switch (t) {
        case 2: bf16_multi_small_t_32tpr_pf2_kernel<NumSegs, 2><<<g, 128, 0, stream>>>(args, k); break;
        case 3: bf16_multi_small_t_32tpr_pf2_kernel<NumSegs, 3><<<g, 128, 0, stream>>>(args, k); break;
        case 4: bf16_multi_small_t_32tpr_pf2_kernel<NumSegs, 4><<<g, 128, 0, stream>>>(args, k); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (t <= 8) {
        const int g = set_blocks(args, 8);
        switch (t) {
        case 5: bf16_multi_small_t_16tpr_pf2_kernel<NumSegs, 5><<<g, 128, 0, stream>>>(args, k); break;
        case 6: bf16_multi_small_t_16tpr_pf2_kernel<NumSegs, 6><<<g, 128, 0, stream>>>(args, k); break;
        case 7: bf16_multi_small_t_16tpr_pf2_kernel<NumSegs, 7><<<g, 128, 0, stream>>>(args, k); break;
        case 8: bf16_multi_small_t_16tpr_pf2_kernel<NumSegs, 8><<<g, 128, 0, stream>>>(args, k); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (t <= 16) {
        const int g = set_blocks(args, 8);
        bf16_multi_t9_16_16tpr_pf2_kernel<NumSegs><<<g, 128, 0, stream>>>(args, k, t);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int g = set_blocks(args, 32);
    if (t <= 24) {
        bf16_multi_volta_qpn_ktiles_kernel<NumSegs, 3, 4><<<g, 128, 0, stream>>>(args, k, t);
    } else {
        bf16_multi_volta_qpn_ktiles_kernel<NumSegs, 4, 4><<<g, 128, 0, stream>>>(args, k, t);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int NumSegs>
void dispatch_bf16_multi_kv(const Bf16MultiArgs& base_args, int k, int t,
                            const Inkling2QkvKvWriteArgs& kw_args, cudaStream_t stream) {
    auto set_blocks = [&](Bf16MultiArgs& a, int rows_per_blk) -> int {
        a.b0         = (a.n0 + rows_per_blk - 1) / rows_per_blk;
        const int b1 = (a.n1 + rows_per_blk - 1) / rows_per_blk;
        const int b2 = (a.n2 + rows_per_blk - 1) / rows_per_blk;
        a.b01        = a.b0 + b1;
        if constexpr (NumSegs == 3) {
            return a.b01 + b2;
        } else {
            a.b012       = a.b01 + b2;
            const int b3 = (a.n3 + rows_per_blk - 1) / rows_per_blk;
            const int b4 = (a.n4 + rows_per_blk - 1) / rows_per_blk;
            a.b0123      = a.b012 + b3;
            return a.b0123 + b4;
        }
    };

    Bf16MultiArgs args = base_args;
    if (t == 1) {
        const int g = set_blocks(args, 4);
        bf16_multi_gemv_kv_1rpw_pf2_kernel<NumSegs><<<g, 128, 0, stream>>>(args, k, kw_args);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool is_ver = (kw_args.sconv.k_verify_pool != nullptr);
    if (t <= 4) {
        const int g           = set_blocks(args, 4);
        auto launch_small_32t = [&]<bool IsVerify>() {
            switch (t) {
            case 2: bf16_multi_small_t_kv_32tpr_pf2_kernel<NumSegs, 2, IsVerify><<<g, 128, 0, stream>>>(args, k, kw_args); break;
            case 3: bf16_multi_small_t_kv_32tpr_pf2_kernel<NumSegs, 3, IsVerify><<<g, 128, 0, stream>>>(args, k, kw_args); break;
            case 4: bf16_multi_small_t_kv_32tpr_pf2_kernel<NumSegs, 4, IsVerify><<<g, 128, 0, stream>>>(args, k, kw_args); break;
            }
        };
        if (is_ver) {
            launch_small_32t.template operator()<true>();
        } else {
            launch_small_32t.template operator()<false>();
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int g         = set_blocks(args, 8);
    auto launch_small_t = [&]<bool IsVerify>() {
        switch (t) {
        case 5: bf16_multi_small_t_kv_16tpr_pf2_kernel<NumSegs, 5, IsVerify><<<g, 128, 0, stream>>>(args, k, kw_args); break;
        case 6: bf16_multi_small_t_kv_16tpr_pf2_kernel<NumSegs, 6, IsVerify><<<g, 128, 0, stream>>>(args, k, kw_args); break;
        case 7: bf16_multi_small_t_kv_16tpr_pf2_kernel<NumSegs, 7, IsVerify><<<g, 128, 0, stream>>>(args, k, kw_args); break;
        case 8: bf16_multi_small_t_kv_16tpr_pf2_kernel<NumSegs, 8, IsVerify><<<g, 128, 0, stream>>>(args, k, kw_args); break;
        }
    };
    if (is_ver) {
        launch_small_t.template operator()<true>();
    } else {
        launch_small_t.template operator()<false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_bf16_linear_pair(const Tensor& x0, const Tensor& w0, Tensor& out0,
                               const Tensor& x1, const Tensor& w1, Tensor& out1,
                               cudaStream_t stream) {
    const int k  = x0.ne[0];
    const int t  = x0.ne[1];
    const int n0 = w0.ne[1];
    const int n1 = w1.ne[1];
    if (x0.dtype == DType::BF16 && x1.dtype == DType::BF16 && out0.dtype == DType::BF16 &&
        out1.dtype == DType::BF16 && w0.dtype == DType::BF16 && w1.dtype == DType::BF16 &&
        x1.ne[0] == k && x1.ne[1] == t && (k % 64 == 0) &&
        t >= 1 && t <= 8 && n0 <= 512 && n1 <= 512 && k >= 512) {
        const auto* xp0 = static_cast<const __nv_bfloat16*>(x0.data);
        const auto* wp0 = static_cast<const __nv_bfloat16*>(w0.data);
        auto* op0       = static_cast<__nv_bfloat16*>(out0.data);
        const auto* xp1 = static_cast<const __nv_bfloat16*>(x1.data);
        const auto* wp1 = static_cast<const __nv_bfloat16*>(w1.data);
        auto* op1       = static_cast<__nv_bfloat16*>(out1.data);
        const int grid  = n0 + n1;
        switch (t) {
        case 1: bf16_pair_small_t_splitk_kernel<1, 8><<<grid, 256, 0, stream>>>(xp0, wp0, op0, n0, xp1, wp1, op1, n1, k); break;
        case 2: bf16_pair_small_t_splitk_kernel<2, 8><<<grid, 256, 0, stream>>>(xp0, wp0, op0, n0, xp1, wp1, op1, n1, k); break;
        case 3: bf16_pair_small_t_splitk_kernel<3, 8><<<grid, 256, 0, stream>>>(xp0, wp0, op0, n0, xp1, wp1, op1, n1, k); break;
        case 4: bf16_pair_small_t_splitk_kernel<4, 8><<<grid, 256, 0, stream>>>(xp0, wp0, op0, n0, xp1, wp1, op1, n1, k); break;
        case 5: bf16_pair_small_t_splitk_kernel<5, 8><<<grid, 256, 0, stream>>>(xp0, wp0, op0, n0, xp1, wp1, op1, n1, k); break;
        case 6: bf16_pair_small_t_splitk_kernel<6, 8><<<grid, 256, 0, stream>>>(xp0, wp0, op0, n0, xp1, wp1, op1, n1, k); break;
        case 7: bf16_pair_small_t_splitk_kernel<7, 8><<<grid, 256, 0, stream>>>(xp0, wp0, op0, n0, xp1, wp1, op1, n1, k); break;
        case 8: bf16_pair_small_t_splitk_kernel<8, 8><<<grid, 256, 0, stream>>>(xp0, wp0, op0, n0, xp1, wp1, op1, n1, k); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    inkling2_bf16_linear(x0, w0, out0, stream);
    inkling2_bf16_linear(x1, w1, out1, stream);
}

void inkling2_bf16_linear_triple(const Tensor& x0, const Tensor& w0, Tensor& out0,
                                 const Tensor& x1, const Tensor& w1, Tensor& out1,
                                 const Tensor& x2, const Tensor& w2, Tensor& out2,
                                 cudaStream_t stream,
                                 const Inkling2QkvKvWriteArgs* kv_write) {
    const int k = x0.ne[0];
    const int t = x0.ne[1];
    if (x0.dtype == DType::BF16 && x1.dtype == DType::BF16 && x2.dtype == DType::BF16 &&
        out0.dtype == DType::BF16 && out1.dtype == DType::BF16 && out2.dtype == DType::BF16 &&
        w0.dtype == DType::BF16 && w1.dtype == DType::BF16 && w2.dtype == DType::BF16 &&
        x1.ne[0] == k && x2.ne[0] == k && x1.ne[1] == t && x2.ne[1] == t &&
        (k % 64 == 0) && t >= 1 && t <= 32) {
        if (kv_write != nullptr && kv_write->kv_done != nullptr &&
            kv_write->sconv.k_weight != nullptr && kv_write->sconv.v_weight != nullptr &&
            kv_write->num_kv_heads > 0 && t <= 8 &&
            w1.ne[1] == kv_write->num_kv_heads * 128 && w2.ne[1] == kv_write->num_kv_heads * 128) {
            Bf16MultiArgs args{};
            args.x0   = static_cast<const __nv_bfloat16*>(x1.data);
            args.x1   = static_cast<const __nv_bfloat16*>(x2.data);
            args.x2   = static_cast<const __nv_bfloat16*>(x0.data);
            args.w0   = static_cast<const __nv_bfloat16*>(w1.data);
            args.w1   = static_cast<const __nv_bfloat16*>(w2.data);
            args.w2   = static_cast<const __nv_bfloat16*>(w0.data);
            args.out0 = static_cast<__nv_bfloat16*>(out1.data);
            args.out1 = static_cast<__nv_bfloat16*>(out2.data);
            args.out2 = static_cast<__nv_bfloat16*>(out0.data);
            args.n0   = w1.ne[1];
            args.n1   = w2.ne[1];
            args.n2   = w0.ne[1];
            dispatch_bf16_multi_kv<3>(args, k, t, *kv_write, stream);
            return;
        }
        Bf16MultiArgs args{};
        args.x0   = static_cast<const __nv_bfloat16*>(x0.data);
        args.x1   = static_cast<const __nv_bfloat16*>(x1.data);
        args.x2   = static_cast<const __nv_bfloat16*>(x2.data);
        args.w0   = static_cast<const __nv_bfloat16*>(w0.data);
        args.w1   = static_cast<const __nv_bfloat16*>(w1.data);
        args.w2   = static_cast<const __nv_bfloat16*>(w2.data);
        args.out0 = static_cast<__nv_bfloat16*>(out0.data);
        args.out1 = static_cast<__nv_bfloat16*>(out1.data);
        args.out2 = static_cast<__nv_bfloat16*>(out2.data);
        args.n0   = w0.ne[1];
        args.n1   = w1.ne[1];
        args.n2   = w2.ne[1];
        dispatch_bf16_multi<3>(args, k, t, stream);
        return;
    }
    if (kv_write != nullptr) {
        throw std::invalid_argument("inkling2_bf16_linear_triple: kv_write unsupported for given shapes");
    }
    inkling2_bf16_linear(x0, w0, out0, stream);
    inkling2_bf16_linear(x1, w1, out1, stream);
    inkling2_bf16_linear(x2, w2, out2, stream);
}

void inkling2_bf16_linear_5way(const Tensor& x0, const Tensor& w0, Tensor& out0,
                               const Tensor& x1, const Tensor& w1, Tensor& out1,
                               const Tensor& x2, const Tensor& w2, Tensor& out2,
                               const Tensor& x3, const Tensor& w3, Tensor& out3,
                               const Tensor& x4, const Tensor& w4, Tensor& out4,
                               cudaStream_t stream,
                               const Inkling2QkvKvWriteArgs* kv_write) {
    const int k = x0.ne[0];
    const int t = x0.ne[1];
    if (x0.dtype == DType::BF16 && x1.dtype == DType::BF16 && x2.dtype == DType::BF16 &&
        x3.dtype == DType::BF16 && x4.dtype == DType::BF16 &&
        out0.dtype == DType::BF16 && out1.dtype == DType::BF16 && out2.dtype == DType::BF16 &&
        out3.dtype == DType::BF16 && out4.dtype == DType::BF16 &&
        w0.dtype == DType::BF16 && w1.dtype == DType::BF16 && w2.dtype == DType::BF16 &&
        w3.dtype == DType::BF16 && w4.dtype == DType::BF16 &&
        x1.ne[0] == k && x2.ne[0] == k && x3.ne[0] == k && x4.ne[0] == k &&
        x1.ne[1] == t && x2.ne[1] == t && x3.ne[1] == t && x4.ne[1] == t &&
        (k % 64 == 0) && t >= 1 && t <= 32) {
        if (kv_write != nullptr && kv_write->kv_done != nullptr &&
            kv_write->sconv.k_weight != nullptr && kv_write->sconv.v_weight != nullptr &&
            kv_write->num_kv_heads > 0 && t <= 8 &&
            (t == 1 || (kv_write->num_kv_heads & 1) == 0) &&
            w1.ne[1] == kv_write->num_kv_heads * 128 && w2.ne[1] == kv_write->num_kv_heads * 128 &&
            w3.ne[1] == kv_write->num_kv_heads * 4 && w4.ne[1] == kv_write->num_kv_heads * 4) {
            Bf16MultiArgs args{};
            args.x0   = static_cast<const __nv_bfloat16*>(x1.data);
            args.x1   = static_cast<const __nv_bfloat16*>(x2.data);
            args.x2   = static_cast<const __nv_bfloat16*>(x3.data);
            args.x3   = static_cast<const __nv_bfloat16*>(x4.data);
            args.x4   = static_cast<const __nv_bfloat16*>(x0.data);
            args.w0   = static_cast<const __nv_bfloat16*>(w1.data);
            args.w1   = static_cast<const __nv_bfloat16*>(w2.data);
            args.w2   = static_cast<const __nv_bfloat16*>(w3.data);
            args.w3   = static_cast<const __nv_bfloat16*>(w4.data);
            args.w4   = static_cast<const __nv_bfloat16*>(w0.data);
            args.out0 = static_cast<__nv_bfloat16*>(out1.data);
            args.out1 = static_cast<__nv_bfloat16*>(out2.data);
            args.out2 = static_cast<__nv_bfloat16*>(out3.data);
            args.out3 = static_cast<__nv_bfloat16*>(out4.data);
            args.out4 = static_cast<__nv_bfloat16*>(out0.data);
            args.n0   = w1.ne[1];
            args.n1   = w2.ne[1];
            args.n2   = w3.ne[1];
            args.n3   = w4.ne[1];
            args.n4   = w0.ne[1];
            dispatch_bf16_multi_kv<5>(args, k, t, *kv_write, stream);
            return;
        }
        Bf16MultiArgs args{};
        args.x0   = static_cast<const __nv_bfloat16*>(x0.data);
        args.x1   = static_cast<const __nv_bfloat16*>(x1.data);
        args.x2   = static_cast<const __nv_bfloat16*>(x2.data);
        args.x3   = static_cast<const __nv_bfloat16*>(x3.data);
        args.x4   = static_cast<const __nv_bfloat16*>(x4.data);
        args.w0   = static_cast<const __nv_bfloat16*>(w0.data);
        args.w1   = static_cast<const __nv_bfloat16*>(w1.data);
        args.w2   = static_cast<const __nv_bfloat16*>(w2.data);
        args.w3   = static_cast<const __nv_bfloat16*>(w3.data);
        args.w4   = static_cast<const __nv_bfloat16*>(w4.data);
        args.out0 = static_cast<__nv_bfloat16*>(out0.data);
        args.out1 = static_cast<__nv_bfloat16*>(out1.data);
        args.out2 = static_cast<__nv_bfloat16*>(out2.data);
        args.out3 = static_cast<__nv_bfloat16*>(out3.data);
        args.out4 = static_cast<__nv_bfloat16*>(out4.data);
        args.n0   = w0.ne[1];
        args.n1   = w1.ne[1];
        args.n2   = w2.ne[1];
        args.n3   = w3.ne[1];
        args.n4   = w4.ne[1];
        dispatch_bf16_multi<5>(args, k, t, stream);
        return;
    }
    if (kv_write != nullptr) {
        throw std::invalid_argument("inkling2_bf16_linear_5way: kv_write unsupported for given shapes");
    }
    inkling2_bf16_linear_triple(x0, w0, out0, x1, w1, out1, x2, w2, out2, stream);
    inkling2_bf16_linear_pair(x3, w3, out3, x4, w4, out4, stream);
}

bool inkling2_can_fuse_tp2_ar_sconv_t1_oproj(int device) {
    int prev = 0;
    CUDA_CHECK(cudaGetDevice(&prev));
    if (prev != device) { CUDA_CHECK(cudaSetDevice(device)); }
    int sms = 0;
    int bpm = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bpm, bf16_oproj_tp2_ar_sconv_t1_kernel, 256, 0));
    if (prev != device) { CUDA_CHECK(cudaSetDevice(prev)); }
    return (bpm * sms) >= detail::kTp2FusedPacks;
}

bool inkling2_can_fuse_tp2_ar_sconv_small_t_oproj(int device) {
    int prev = 0;
    CUDA_CHECK(cudaGetDevice(&prev));
    if (prev != device) { CUDA_CHECK(cudaSetDevice(device)); }
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    auto check_kernel = [&](const void* fn) -> bool {
        int bpm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpm, fn, 256, 0));
        return (bpm * sms) >= detail::kTp2FusedPacks;
    };
    const bool ok =
        check_kernel(reinterpret_cast<const void*>(bf16_oproj_tp2_ar_sconv_small_t_kernel<2, false>)) &&
        check_kernel(reinterpret_cast<const void*>(bf16_oproj_tp2_ar_sconv_small_t_kernel<3, false>)) &&
        check_kernel(reinterpret_cast<const void*>(bf16_oproj_tp2_ar_sconv_small_t_kernel<4, false>)) &&
        check_kernel(reinterpret_cast<const void*>(bf16_oproj_tp2_ar_sconv_small_t_kernel<2, true>)) &&
        check_kernel(reinterpret_cast<const void*>(bf16_oproj_tp2_ar_sconv_small_t_kernel<3, true>)) &&
        check_kernel(reinterpret_cast<const void*>(bf16_oproj_tp2_ar_sconv_small_t_kernel<4, true>)) &&
        check_kernel(reinterpret_cast<const void*>(bf16_linear_tp2_ar_residual_small_t_kernel<2>)) &&
        check_kernel(reinterpret_cast<const void*>(bf16_linear_tp2_ar_residual_small_t_kernel<3>)) &&
        check_kernel(reinterpret_cast<const void*>(bf16_linear_tp2_ar_residual_small_t_kernel<4>));
    if (prev != device) { CUDA_CHECK(cudaSetDevice(prev)); }
    return ok;
}

void inkling2_bf16_linear_tp2_ar_sconv_t1(const Tensor& x, const Tensor& w,
                                          const Inkling2Tp2ArSconvArgs& ar, Tensor& out,
                                          cudaStream_t stream) {
    const int k = x.ne[0];
    const int t = x.ne[1];
    const int n = w.ne[1];
    if (t != 1 || n != detail::kTp2FusedHidden || (k & 7) != 0 || k <= 0 ||
        x.dtype != DType::BF16 || w.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        w.ne[0] != k || out.ne[0] != n || out.ne[1] != 1 ||
        ar.pkt_local == nullptr || ar.pkt_peer == nullptr || ar.sconv_weight == nullptr ||
        ar.state_pool == nullptr || ar.lane_ids == nullptr) {
        throw std::invalid_argument("inkling2_bf16_linear_tp2_ar_sconv_t1: invalid arguments");
    }
    bf16_oproj_tp2_ar_sconv_t1_kernel<<<detail::kTp2FusedPacks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(w.data), k,
        ar.pkt_local, ar.pkt_peer, static_cast<const __nv_bfloat16*>(ar.sconv_weight),
        ar.state_pool, ar.lane_ids, ar.lane_stride, static_cast<__nv_bfloat16*>(out.data),
        static_cast<const __nv_bfloat16*>(ar.residual_add), ar.block_copy_src, ar.block_copy_dst);
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_bf16_linear_tp2_ar_sconv_small_t(const Tensor& x, const Tensor& w,
                                               const Inkling2Tp2ArSconvArgs& ar,
                                               std::int32_t batch_size, Tensor& out,
                                               cudaStream_t stream) {
    const int k        = x.ne[0];
    const int t        = x.ne[1];
    const int n        = w.ne[1];
    const bool is_ver  = (ar.verify_pool != nullptr);
    const int max_vlen = ar.max_verify_len ? ar.max_verify_len : t;
    if (t < 2 || t > detail::kTp2FusedMaxT || n != detail::kTp2FusedHidden || (k & 7) != 0 ||
        k <= 0 || x.dtype != DType::BF16 || w.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        w.ne[0] != k || out.ne[0] != n || out.ne[1] != t ||
        ar.pkt_local == nullptr || ar.pkt_peer == nullptr || ar.sconv_weight == nullptr ||
        ar.state_pool == nullptr || ar.lane_ids == nullptr ||
        (is_ver && batch_size != 1) || (!is_ver && batch_size != t)) {
        throw std::invalid_argument("inkling2_bf16_linear_tp2_ar_sconv_small_t: invalid arguments");
    }
    const auto* xp  = static_cast<const __nv_bfloat16*>(x.data);
    const auto* wp  = static_cast<const __nv_bfloat16*>(w.data);
    const auto* scw = static_cast<const __nv_bfloat16*>(ar.sconv_weight);
    auto* op        = static_cast<__nv_bfloat16*>(out.data);
    const auto* rp  = static_cast<const __nv_bfloat16*>(ar.residual_add);

    auto launch = [&]<bool IsVerify>() {
        switch (t) {
        case 2:
            bf16_oproj_tp2_ar_sconv_small_t_kernel<2, IsVerify><<<detail::kTp2FusedPacks, 256, 0, stream>>>(
                xp, wp, k, ar.pkt_local, ar.pkt_peer, scw, ar.state_pool, ar.verify_pool,
                ar.lane_ids, ar.lane_stride, max_vlen, op, rp, ar.block_copy_src, ar.block_copy_dst);
            break;
        case 3:
            bf16_oproj_tp2_ar_sconv_small_t_kernel<3, IsVerify><<<detail::kTp2FusedPacks, 256, 0, stream>>>(
                xp, wp, k, ar.pkt_local, ar.pkt_peer, scw, ar.state_pool, ar.verify_pool,
                ar.lane_ids, ar.lane_stride, max_vlen, op, rp, ar.block_copy_src, ar.block_copy_dst);
            break;
        case 4:
            bf16_oproj_tp2_ar_sconv_small_t_kernel<4, IsVerify><<<detail::kTp2FusedPacks, 256, 0, stream>>>(
                xp, wp, k, ar.pkt_local, ar.pkt_peer, scw, ar.state_pool, ar.verify_pool,
                ar.lane_ids, ar.lane_stride, max_vlen, op, rp, ar.block_copy_src, ar.block_copy_dst);
            break;
        }
    };
    if (is_ver) { launch.template operator()<true>(); }
    else { launch.template operator()<false>(); }
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_bf16_linear_tp2_ar_residual_small_t(const Tensor& x, const Tensor& w,
                                                  void* pkt_local, void* pkt_peer,
                                                  Tensor& residual_inout, cudaStream_t stream) {
    const int k = x.ne[0];
    const int t = x.ne[1];
    const int n = w.ne[1];
    if (t < 2 || t > detail::kTp2FusedMaxT || n != detail::kTp2FusedHidden || (k & 7) != 0 ||
        k <= 0 || x.dtype != DType::BF16 || w.dtype != DType::BF16 ||
        residual_inout.dtype != DType::BF16 || w.ne[0] != k || residual_inout.ne[0] != n ||
        residual_inout.ne[1] != t || pkt_local == nullptr || pkt_peer == nullptr) {
        throw std::invalid_argument("inkling2_bf16_linear_tp2_ar_residual_small_t: invalid arguments");
    }
    const auto* xp = static_cast<const __nv_bfloat16*>(x.data);
    const auto* wp = static_cast<const __nv_bfloat16*>(w.data);
    auto* rp       = static_cast<__nv_bfloat16*>(residual_inout.data);
    switch (t) {
    case 2:
        bf16_linear_tp2_ar_residual_small_t_kernel<2><<<detail::kTp2FusedPacks, 256, 0, stream>>>(
            xp, wp, k, pkt_local, pkt_peer, rp);
        break;
    case 3:
        bf16_linear_tp2_ar_residual_small_t_kernel<3><<<detail::kTp2FusedPacks, 256, 0, stream>>>(
            xp, wp, k, pkt_local, pkt_peer, rp);
        break;
    case 4:
        bf16_linear_tp2_ar_residual_small_t_kernel<4><<<detail::kTp2FusedPacks, 256, 0, stream>>>(
            xp, wp, k, pkt_local, pkt_peer, rp);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_unembed_project(const Tensor& x, const Tensor& w, float softcap,
                              std::int32_t valid_shard_cols, Tensor* logits_out,
                              Tensor* max_vals, Tensor* max_ids, cudaStream_t stream,
                              const Tensor* w_row_scales) {
    const int k     = x.ne[0];
    const int t     = x.ne[1];
    const int n     = w.ne[1];
    const int valid = std::max(0, std::min(valid_shard_cols, n));
    const auto* xp  = static_cast<const __nv_bfloat16*>(x.data);

    if (w.dtype == DType::I8 || w.dtype == DType::FP8_E4M3FN) {
        if (x.dtype != DType::BF16 || w.ne[0] != k || w_row_scales == nullptr ||
            w_row_scales->dtype != DType::FP32 || w_row_scales->ne[0] != n) {
            throw std::invalid_argument(
                "inkling2_unembed_project: I8/FP8_E4M3FN w requires BF16 x and FP32 w_row_scales[N]");
        }
        const auto* wp   = static_cast<const std::uint8_t*>(w.data);
        const auto* wsp  = static_cast<const float*>(w_row_scales->data);
        const bool is_f8 = (w.dtype == DType::FP8_E4M3FN);
        if (logits_out == nullptr && max_vals != nullptr && max_ids != nullptr) {
            auto* mv = static_cast<float*>(max_vals->data);
            auto* mi = static_cast<std::int32_t*>(max_ids->data);
            if (is_f8) { launch_quant8_unembed_argmax<true>(xp, wp, wsp, valid, k, t, softcap, mv, mi, stream); }
            else { launch_quant8_unembed_argmax<false>(xp, wp, wsp, valid, k, t, softcap, mv, mi, stream); }
            return;
        }
        if (logits_out == nullptr) {
            throw std::invalid_argument(
                "inkling2_unembed_project: requires FP32/BF16 logits_out or argmax outputs");
        }
        if (logits_out->dtype == DType::BF16) {
            if (max_vals != nullptr || max_ids != nullptr) {
                throw std::invalid_argument(
                    "inkling2_unembed_project: BF16 logits_out does not combine with argmax outputs");
            }
            if (logits_out->ne[0] != n || logits_out->ne[1] != t || (k & 15) != 0 || k < 16) {
                throw std::invalid_argument("inkling2_unembed_project: invalid BF16 logits_out shape");
            }
            auto* out_bf16   = static_cast<__nv_bfloat16*>(logits_out->data);
            const int blocks = (n + 7) / 8;
            auto launch_bf   = [&]<bool IsFp8>() {
                for (int t0 = 0; t0 < t; t0 += 8) {
                    const int tb     = std::min(8, t - t0);
                    const auto* xsub = xp + static_cast<std::int64_t>(t0) * k;
                    auto* osub       = out_bf16 + static_cast<std::int64_t>(t0) * n;
                    switch (tb) {
                    case 1: quant8_small_t_out_kernel<1, __nv_bfloat16, IsFp8, true><<<blocks, 128, 0, stream>>>(xsub, wp, wsp, nullptr, nullptr, osub, n, k, softcap, valid); break;
                    case 2: quant8_small_t_out_kernel<2, __nv_bfloat16, IsFp8, true><<<blocks, 128, 0, stream>>>(xsub, wp, wsp, nullptr, nullptr, osub, n, k, softcap, valid); break;
                    case 3: quant8_small_t_out_kernel<3, __nv_bfloat16, IsFp8, true><<<blocks, 128, 0, stream>>>(xsub, wp, wsp, nullptr, nullptr, osub, n, k, softcap, valid); break;
                    case 4: quant8_small_t_out_kernel<4, __nv_bfloat16, IsFp8, true><<<blocks, 128, 0, stream>>>(xsub, wp, wsp, nullptr, nullptr, osub, n, k, softcap, valid); break;
                    case 5: quant8_small_t_out_kernel<5, __nv_bfloat16, IsFp8, true><<<blocks, 128, 0, stream>>>(xsub, wp, wsp, nullptr, nullptr, osub, n, k, softcap, valid); break;
                    case 6: quant8_small_t_out_kernel<6, __nv_bfloat16, IsFp8, true><<<blocks, 128, 0, stream>>>(xsub, wp, wsp, nullptr, nullptr, osub, n, k, softcap, valid); break;
                    case 7: quant8_small_t_out_kernel<7, __nv_bfloat16, IsFp8, true><<<blocks, 128, 0, stream>>>(xsub, wp, wsp, nullptr, nullptr, osub, n, k, softcap, valid); break;
                    case 8: quant8_small_t_out_kernel<8, __nv_bfloat16, IsFp8, true><<<blocks, 128, 0, stream>>>(xsub, wp, wsp, nullptr, nullptr, osub, n, k, softcap, valid); break;
                    }
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            if (is_f8) { launch_bf.template operator()<true>(); }
            else { launch_bf.template operator()<false>(); }
            return;
        }
        if (logits_out->dtype != DType::FP32) {
            throw std::invalid_argument(
                "inkling2_unembed_project: requires FP32/BF16 logits_out or argmax outputs");
        }
        auto* out_f32 = static_cast<float*>(logits_out->data);
        if (is_f8) { dispatch_quant8_linear<float, true>(xp, wp, wsp, nullptr, nullptr, out_f32, n, k, t, stream); }
        else { dispatch_quant8_linear<float, false>(xp, wp, wsp, nullptr, nullptr, out_f32, n, k, t, stream); }
        if (max_vals == nullptr && max_ids == nullptr) {
            softcap_mask_f32_kernel<<<dim3((n + 255) / 256, t), 256, 0, stream>>>(
                out_f32, n, t, softcap, valid);
        } else {
            softcap_mask_argmax_f32_kernel<<<t, 256, 0, stream>>>(
                out_f32, n, t, softcap, valid,
                max_vals ? static_cast<float*>(max_vals->data) : nullptr,
                max_ids ? static_cast<std::int32_t*>(max_ids->data) : nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (x.dtype != DType::BF16 || w.dtype != DType::BF16 || w.ne[0] != k) {
        throw std::invalid_argument("inkling2_unembed_project: invalid x/w");
    }

    const auto* wp = static_cast<const __nv_bfloat16*>(w.data);
    if (logits_out == nullptr && max_vals != nullptr && max_ids != nullptr) {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        auto* mv = static_cast<float*>(max_vals->data);
        auto* mi = static_cast<std::int32_t*>(max_ids->data);
        if (t <= 8) {
            auto& sc = get_argmax_scratch(dev, static_cast<std::size_t>(t) * 480);
            switch (t) {
            case 1: launch_unembed_small_t_argmax<1>(xp, wp, valid, k, softcap, sc, mv, mi, stream); return;
            case 2: launch_unembed_small_t_argmax<2>(xp, wp, valid, k, softcap, sc, mv, mi, stream); return;
            case 3: launch_unembed_small_t_argmax<3>(xp, wp, valid, k, softcap, sc, mv, mi, stream); return;
            case 4: launch_unembed_small_t_argmax<4>(xp, wp, valid, k, softcap, sc, mv, mi, stream); return;
            case 5: launch_unembed_small_t_argmax<5>(xp, wp, valid, k, softcap, sc, mv, mi, stream); return;
            case 6: launch_unembed_small_t_argmax<6>(xp, wp, valid, k, softcap, sc, mv, mi, stream); return;
            case 7: launch_unembed_small_t_argmax<7>(xp, wp, valid, k, softcap, sc, mv, mi, stream); return;
            case 8: launch_unembed_small_t_argmax<8>(xp, wp, valid, k, softcap, sc, mv, mi, stream); return;
            }
        }
        for (int t0 = 0; t0 < t; t0 += 32) {
            const int tb         = std::min(32, t - t0);
            const int num_blocks = std::min(320, (valid + 31) / 32);
            auto& sc             = get_argmax_scratch(dev, static_cast<std::size_t>(tb) * num_blocks);
            const auto* xsub     = xp + static_cast<std::int64_t>(t0) * k;
            if (tb <= 8) {
                unembed_qpn_argmax_kernel<1, 4><<<num_blocks, 128, 0, stream>>>(
                    xsub, wp, valid, k, tb, num_blocks, sc.vals, sc.ids);
            } else if (tb <= 16) {
                unembed_qpn_argmax_kernel<2, 4><<<num_blocks, 128, 0, stream>>>(
                    xsub, wp, valid, k, tb, num_blocks, sc.vals, sc.ids);
            } else if (tb <= 24) {
                unembed_qpn_argmax_kernel<3, 4><<<num_blocks, 128, 0, stream>>>(
                    xsub, wp, valid, k, tb, num_blocks, sc.vals, sc.ids);
            } else {
                unembed_qpn_argmax_kernel<4, 4><<<num_blocks, 128, 0, stream>>>(
                    xsub, wp, valid, k, tb, num_blocks, sc.vals, sc.ids);
            }
            CUDA_CHECK(cudaGetLastError());
            reduce_block_argmax_kernel<<<tb, 256, 0, stream>>>(
                sc.vals, sc.ids, num_blocks, num_blocks, softcap, mv + t0, mi + t0);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }

    if (logits_out == nullptr) {
        throw std::invalid_argument(
            "inkling2_unembed_project: requires FP32/BF16 logits_out or argmax outputs");
    }

    if (logits_out->dtype == DType::BF16) {
        if (max_vals != nullptr || max_ids != nullptr) {
            throw std::invalid_argument(
                "inkling2_unembed_project: BF16 logits_out does not combine with argmax outputs");
        }
        if (logits_out->ne[0] != n || logits_out->ne[1] != t || (k & 7) != 0 || k < 8) {
            throw std::invalid_argument("inkling2_unembed_project: invalid BF16 logits_out shape");
        }
        auto* out_bf16 = static_cast<__nv_bfloat16*>(logits_out->data);
        for (int t0 = 0; t0 < t; t0 += 8) {
            const int tb     = std::min(8, t - t0);
            const auto* xsub = xp + static_cast<std::int64_t>(t0) * k;
            auto* osub       = out_bf16 + static_cast<std::int64_t>(t0) * n;
            if (tb == 1) {
                unembed_bf16_1rpw_pf2_kernel<<<(n + 3) / 4, 128, 0, stream>>>(
                    xsub, wp, osub, n, k, softcap, valid);
            } else {
                const int blocks = (n + 7) / 8;
                switch (tb) {
                case 2: unembed_bf16_small_t_16tpr_pf2_kernel<2><<<blocks, 128, 0, stream>>>(xsub, wp, osub, n, k, softcap, valid); break;
                case 3: unembed_bf16_small_t_16tpr_pf2_kernel<3><<<blocks, 128, 0, stream>>>(xsub, wp, osub, n, k, softcap, valid); break;
                case 4: unembed_bf16_small_t_16tpr_pf2_kernel<4><<<blocks, 128, 0, stream>>>(xsub, wp, osub, n, k, softcap, valid); break;
                case 5: unembed_bf16_small_t_16tpr_pf2_kernel<5><<<blocks, 128, 0, stream>>>(xsub, wp, osub, n, k, softcap, valid); break;
                case 6: unembed_bf16_small_t_16tpr_pf2_kernel<6><<<blocks, 128, 0, stream>>>(xsub, wp, osub, n, k, softcap, valid); break;
                case 7: unembed_bf16_small_t_16tpr_pf2_kernel<7><<<blocks, 128, 0, stream>>>(xsub, wp, osub, n, k, softcap, valid); break;
                case 8: unembed_bf16_small_t_16tpr_pf2_kernel<8><<<blocks, 128, 0, stream>>>(xsub, wp, osub, n, k, softcap, valid); break;
                }
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }

    if (logits_out->dtype != DType::FP32) {
        throw std::invalid_argument(
            "inkling2_unembed_project: requires FP32/BF16 logits_out or argmax outputs");
    }
    dispatch_bf16_linear<float>(xp, wp, static_cast<float*>(logits_out->data), nullptr, nullptr, n, k, t, stream);
    if (max_vals == nullptr && max_ids == nullptr) {
        softcap_mask_f32_kernel<<<dim3((n + 255) / 256, t), 256, 0, stream>>>(
            static_cast<float*>(logits_out->data), n, t, softcap, valid);
    } else {
        softcap_mask_argmax_f32_kernel<<<t, 256, 0, stream>>>(
            static_cast<float*>(logits_out->data), n, t, softcap, valid,
            max_vals ? static_cast<float*>(max_vals->data) : nullptr,
            max_ids ? static_cast<std::int32_t*>(max_ids->data) : nullptr);
    }
    CUDA_CHECK(cudaGetLastError());
}

void inkling2_markov_logits_argmax(const Tensor& base_logits, const Tensor& latent,
                                   const Tensor& fold_w, const Tensor& fold_b,
                                   std::int32_t valid_shard_cols, Tensor& max_vals,
                                   Tensor& max_ids, cudaStream_t stream) {
    inkling2_markov_logits_argmax_strided(base_logits, latent, fold_w, fold_b, valid_shard_cols,
                                          1, 0, max_vals, max_ids, stream);
}

void inkling2_markov_logits_argmax_strided(const Tensor& base_logits, const Tensor& latent,
                                           const Tensor& fold_w, const Tensor& fold_b,
                                           std::int32_t valid_shard_cols,
                                           std::int32_t base_row_stride,
                                           std::int32_t base_row_offset, Tensor& max_vals,
                                           Tensor& max_ids, cudaStream_t stream) {
    const int n_shard = base_logits.ne[0];
    const int batch   = latent.ne[1];
    const int valid   = std::max(0, std::min(valid_shard_cols, n_shard));
    if (latent.ne[0] != 256 || batch <= 0 || batch > 8 || fold_w.ne[0] != 256 ||
        fold_w.ne[1] != n_shard || fold_b.ne[0] != n_shard || fold_b.dtype != DType::FP32) {
        throw std::invalid_argument("inkling2_markov_logits_argmax: shape/dtype mismatch");
    }
    constexpr int kBlocksN = 160;
    int dev                = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    auto& scratch = get_argmax_scratch(dev, static_cast<std::size_t>(batch) * kBlocksN);

    const auto* fw = static_cast<const __nv_bfloat16*>(fold_w.data);
    const auto* fb = static_cast<const float*>(fold_b.data);

    auto launch = [&]<typename BaseT, typename LatentT>() {
        const auto* bp = static_cast<const BaseT*>(base_logits.data);
        const auto* lp = static_cast<const LatentT*>(latent.data);
        if (batch == 1) {
            markov_logits_argmax_batched_kernel<BaseT, LatentT, 1><<<kBlocksN, 256, 0, stream>>>(
                bp, lp, fw, fb, n_shard, valid, batch, base_row_stride, base_row_offset,
                scratch.vals, scratch.ids, kBlocksN);
        } else if (batch <= 4) {
            markov_logits_argmax_batched_kernel<BaseT, LatentT, 4><<<kBlocksN, 256, 0, stream>>>(
                bp, lp, fw, fb, n_shard, valid, batch, base_row_stride, base_row_offset,
                scratch.vals, scratch.ids, kBlocksN);
        } else {
            markov_logits_argmax_batched_kernel<BaseT, LatentT, 8><<<kBlocksN, 256, 0, stream>>>(
                bp, lp, fw, fb, n_shard, valid, batch, base_row_stride, base_row_offset,
                scratch.vals, scratch.ids, kBlocksN);
        }
    };

    if (base_logits.dtype == DType::BF16 && latent.dtype == DType::BF16) {
        launch.template operator()<__nv_bfloat16, __nv_bfloat16>();
    } else if (base_logits.dtype == DType::FP32 && latent.dtype == DType::BF16) {
        launch.template operator()<float, __nv_bfloat16>();
    } else if (base_logits.dtype == DType::FP32 && latent.dtype == DType::FP32) {
        launch.template operator()<float, float>();
    } else {
        launch.template operator()<__nv_bfloat16, float>();
    }
    CUDA_CHECK(cudaGetLastError());

    reduce_block_argmax_kernel<<<batch, 256, 0, stream>>>(
        scratch.vals, scratch.ids, kBlocksN, kBlocksN, 0.0f, static_cast<float*>(max_vals.data),
        static_cast<std::int32_t*>(max_ids.data));
    CUDA_CHECK(cudaGetLastError());
}

namespace detail {
void warmup_attention_module();
void warmup_sparse_moe_module();
void warmup_attn_res_module();
void warmup_sconv_module();
void warmup_dspark_module();
void warmup_dflash2_module();
} // namespace detail

void inkling2_warmup_modules(int device) {
    int prev = 0;
    CUDA_CHECK(cudaGetDevice(&prev));
    if (prev != device) { CUDA_CHECK(cudaSetDevice(device)); }
    cudaFuncAttributes attr{};
    (void)cudaFuncGetAttributes(&attr, bf16_gemv_1rpw_pf2_kernel<__nv_bfloat16>);
    ensure_bf16_gemm128_carveout(nullptr);
    detail::warmup_attention_module();
    detail::warmup_sparse_moe_module();
    detail::warmup_attn_res_module();
    detail::warmup_sconv_module();
    detail::warmup_dspark_module();
    detail::warmup_dflash2_module();
    (void)cudaGetLastError();
    if (prev != device) { CUDA_CHECK(cudaSetDevice(prev)); }
}

} // namespace ninfer::ops
