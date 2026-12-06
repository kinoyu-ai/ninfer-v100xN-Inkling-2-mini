#pragma once

#include "ops/softmax_attention/common/context_query.cuh"
#include "core/pdl.cuh"

namespace ninfer::ops {

template <class G>
struct SlidingWindowAttentionPolicy {
    using Heads                      = G;
    static constexpr bool PageMapped = false;

    const std::int32_t* positions;
    int padded_context;
    int window_mask;
    // Causal: a query row sees the query rows at or before it; otherwise every live query row.
    bool causal;

    __device__ __forceinline__ int context_count(int value) const { return min(value, window_mask); }

    __device__ __forceinline__ int query_position(int token) const { return positions[token]; }

    __device__ __forceinline__ bool allow_context(int query, int key) const {
        return key >= query - (window_mask);
    }

    __device__ __forceinline__ bool allow_query(int query_token, int key_token) const {
        return !causal || key_token <= query_token;
    }

    __device__ __forceinline__ std::int64_t context_tile(int kv_head, int, int) const {
        return static_cast<std::int64_t>(kContextQueryHeadDim) * padded_context * kv_head;
    }

    __device__ __forceinline__ std::int64_t context_index(std::int64_t tile, int d, int position,
                                                          int) const {
        const int slot = position & (window_mask);
        return tile + d + static_cast<std::int64_t>(kContextQueryHeadDim) * slot;
    }

    template <int Tokens, int KeyBlock>
    __device__ __forceinline__ void prime(int, int, int, int) {}
};

template <class G, int Tokens, int WarpsPerCta, int KeyBlock, bool DirectOutput>
__launch_bounds__(WarpsPerCta * 32, 2) __global__
    void sliding_window_attention_split_partial_kernel(
        const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ query_k,
        const __nv_bfloat16* __restrict__ query_v, const std::int32_t* __restrict__ positions,
        const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ lanes,
        const __nv_bfloat16* __restrict__ context_k, const __nv_bfloat16* __restrict__ context_v,
        int padded_context, int window_mask, bool causal, int max_context, int split_capacity,
        float scale, float* __restrict__ partial_acc, float* __restrict__ partial_m,
        float* __restrict__ partial_l, __nv_bfloat16* __restrict__ out) {
    pdl::enter_streaming();
    const int batch = static_cast<int>(blockIdx.z);
    const std::int64_t lane_elements =
        static_cast<std::int64_t>(kContextQueryHeadDim) * padded_context * G::kKV;
    context_k += lane_elements * lanes[batch];
    context_v += lane_elements * lanes[batch];
    const std::int32_t* batch_positions = positions + static_cast<std::int64_t>(Tokens) * batch;
    SlidingWindowAttentionPolicy<G> policy{
        .positions      = batch_positions,
        .padded_context = padded_context,
        .window_mask    = window_mask,
        .causal         = causal,
    };
    context_query_split_partial_body<SlidingWindowAttentionPolicy<G>, Tokens, WarpsPerCta, KeyBlock,
                                     DirectOutput>(
        q, query_k, query_v, valid_columns, context_k, context_v, policy,
        DirectOutput && valid_columns[batch] == 0 ? 0 : batch_positions[0], max_context,
        split_capacity, scale, partial_acc, partial_m, partial_l, out);
}

__device__ __forceinline__ void swa_sm70_unpack_bf16x8(uint4 v, float (&out)[8]) {
    out[0] = __uint_as_float(v.x << 16);
    out[1] = __uint_as_float(v.x & 0xFFFF0000u);
    out[2] = __uint_as_float(v.y << 16);
    out[3] = __uint_as_float(v.y & 0xFFFF0000u);
    out[4] = __uint_as_float(v.z << 16);
    out[5] = __uint_as_float(v.z & 0xFFFF0000u);
    out[6] = __uint_as_float(v.w << 16);
    out[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ float swa_sm70_subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
    return v;
}

// Native Volta (sm_70) FlashDecoding split-KV kernel: avoids pre-sm80 BF16 MMA / ldmatrix
// software emulation. 4 warps = 16 query rows per CTA (8 lanes per query row, 16 dims per lane
// split as d = 8*l and d = 64 + 8*l for bank-conflict-free shared broadcast), 4-key tiled online
// softmax in FP32. Writes the exact same partial/direct layout as the MMA path.
template <class G, int Tokens, int KeyBlock, bool DirectOutput>
__launch_bounds__(128, 4) __global__
    void sliding_window_attention_sm70_split_partial_kernel(
        const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ query_k,
        const __nv_bfloat16* __restrict__ query_v, const std::int32_t* __restrict__ positions,
        const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ lanes,
        const __nv_bfloat16* __restrict__ context_k, const __nv_bfloat16* __restrict__ context_v,
        int padded_context, int window_mask, bool causal, int max_context, int split_capacity,
        float scale, float* __restrict__ partial_acc, float* __restrict__ partial_m,
        float* __restrict__ partial_l, __nv_bfloat16* __restrict__ out) {
    constexpr int D            = kContextQueryHeadDim;
    constexpr int RowCount     = Tokens * G::kGroup;
    constexpr int RowTiles     = (RowCount + 15) / 16;
    constexpr int VecsPerRow   = D / 8; // 16
    constexpr float Log2E      = 1.4426950408889634074f;
    static_assert(D == 128 && KeyBlock == 32);

    const int kv_head = static_cast<int>(blockIdx.x) / RowTiles;
    const int rt      = static_cast<int>(blockIdx.x) - kv_head * RowTiles;
    const int split   = static_cast<int>(blockIdx.y);
    const int batch   = static_cast<int>(blockIdx.z);
    const int tid     = static_cast<int>(threadIdx.x);
    const int sub_row = tid >> 3; // 0..15
    const int lane8   = tid & 7;  // 0..7
    const int d0      = lane8 * 8;
    const int d1      = 64 + d0;
    const int row     = rt * 16 + sub_row;

    constexpr std::int64_t QueryElements   = static_cast<std::int64_t>(D) * G::kQ * Tokens;
    constexpr std::int64_t QueryKvElements = static_cast<std::int64_t>(D) * G::kKV * Tokens;
    constexpr std::int64_t StatElements    = static_cast<std::int64_t>(G::kQ) * Tokens;
    const std::int64_t lane_elements =
        static_cast<std::int64_t>(D) * padded_context * G::kKV;
    context_k += lane_elements * lanes[batch];
    context_v += lane_elements * lanes[batch];
    const std::int32_t* batch_positions = positions + static_cast<std::int64_t>(Tokens) * batch;
    q += QueryElements * batch;
    query_k += QueryKvElements * batch;
    query_v += QueryKvElements * batch;
    out += QueryElements * batch;
    if constexpr (!DirectOutput) {
        partial_acc += QueryElements * split_capacity * batch;
        partial_m += StatElements * split_capacity * batch;
        partial_l += StatElements * split_capacity * batch;
    }

    const int valid  = valid_columns[batch];
    const int length = DirectOutput && valid == 0 ? 0 : batch_positions[0];
    if (kv_head >= G::kKV || split >= split_capacity || length < 0 || length > max_context ||
        valid < 0 || valid > Tokens) {
        return;
    }

    const bool row_in_range = row < RowCount;
    int q_head = 0, token = 0;
    if (row_in_range) { context_query_row_to_qt<G>(row, kv_head, q_head, token); }

    if (valid == 0) {
        if constexpr (DirectOutput) {
            if (row_in_range) {
                store_vec(&out[context_query_q_index<G>(q_head, d0, token)], make_uint4(0, 0, 0, 0));
                store_vec(&out[context_query_q_index<G>(q_head, d1, token)], make_uint4(0, 0, 0, 0));
            }
        }
        return;
    }

    const int context_count = min(length, window_mask);
    const int context_start = length - context_count;
    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;
    if (split >= active_splits) { return; }

    const int tile_begin =
        static_cast<int>((static_cast<std::int64_t>(context_tiles) * split) / active_splits);
    const int tile_end =
        static_cast<int>((static_cast<std::int64_t>(context_tiles) * (split + 1)) / active_splits);
    const bool owns_query        = split == active_splits - 1;
    const int context_tile_count = tile_end - tile_begin;
    const int iterations         = context_tile_count + (owns_query ? 1 : 0);

    const bool live_row = row_in_range && token < valid;
    const int q_pos     = live_row ? batch_positions[token] : 0;

    float q0[8], q1[8];
    if (live_row) {
        swa_sm70_unpack_bf16x8(load_vec<uint4>(&q[context_query_q_index<G>(q_head, d0, token)]), q0);
        swa_sm70_unpack_bf16x8(load_vec<uint4>(&q[context_query_q_index<G>(q_head, d1, token)]), q1);
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q0[i] = 0.0f;
            q1[i] = 0.0f;
        }
    }

    float acc0[8] = {}, acc1[8] = {};
    float m = -CUDART_INF_F;
    float l = 0.0f;

    extern __shared__ __align__(16) __nv_bfloat16 shared[];
    __nv_bfloat16* k_s = shared;
    __nv_bfloat16* v_s = shared + KeyBlock * D;

    const std::int64_t context_tile_base =
        static_cast<std::int64_t>(D) * padded_context * kv_head;

    for (int iter = 0; iter < iterations; ++iter) {
        const bool is_query = iter >= context_tile_count;
        const int key0      = is_query ? 0 : (context_start + (tile_begin + iter) * KeyBlock);
        const int valid_k   = is_query ? valid : min(KeyBlock, length - key0);

#pragma unroll
        for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += 128) {
            const int kr = chunk >> 4;
            const int kd = (chunk & 15) << 3;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kr < valid_k) {
                if (is_query) {
                    const std::int64_t idx = context_query_query_kv_index<G>(kv_head, kd, kr);
                    kv                     = __ldcg(reinterpret_cast<const uint4*>(query_k + idx));
                    vv                     = __ldcg(reinterpret_cast<const uint4*>(query_v + idx));
                } else {
                    const int slot         = (key0 + kr) & window_mask;
                    const std::int64_t idx = context_tile_base + kd + static_cast<std::int64_t>(D) * slot;
                    kv                     = __ldcg(reinterpret_cast<const uint4*>(context_k + idx));
                    vv                     = __ldcg(reinterpret_cast<const uint4*>(context_v + idx));
                }
            }
            store_vec(&k_s[kr * D + kd], kv);
            store_vec(&v_s[kr * D + kd], vv);
        }
        __syncthreads();

        const int k_groups = (valid_k + 3) >> 2;
        for (int kg = 0; kg < k_groups; ++kg) {
            const int kb = kg * 4;
            float s[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k_idx = kb + j;
                float k0[8], k1[8];
                swa_sm70_unpack_bf16x8(load_vec<uint4>(&k_s[k_idx * D + d0]), k0);
                swa_sm70_unpack_bf16x8(load_vec<uint4>(&k_s[k_idx * D + d1]), k1);
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot = fmaf(q0[i], k0[i], dot);
                    dot = fmaf(q1[i], k1[i], dot);
                }
                dot = swa_sm70_subwarp8_sum(dot);
                const bool allow =
                    live_row && (k_idx < valid_k) &&
                    (is_query ? (!causal || k_idx <= token) : (key0 + k_idx >= q_pos - window_mask));
                s[j] = allow ? dot * scale : -CUDART_INF_F;
            }

            const float block_m = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
            const float next_m  = fmaxf(m, block_m);
            if (next_m > -CUDART_INF_F) {
                const float alpha = m == -CUDART_INF_F ? 0.0f : exp2_approx((m - next_m) * Log2E);
                float p[4];
                float block_l = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p[j] = s[j] > -CUDART_INF_F ? exp2_approx((s[j] - next_m) * Log2E) : 0.0f;
                    block_l += p[j];
                }
                l = l * alpha + block_l;
                m = next_m;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc0[i] *= alpha;
                    acc1[i] *= alpha;
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int k_idx = kb + j;
                    float v0[8], v1[8];
                    swa_sm70_unpack_bf16x8(load_vec<uint4>(&v_s[k_idx * D + d0]), v0);
                    swa_sm70_unpack_bf16x8(load_vec<uint4>(&v_s[k_idx * D + d1]), v1);
                    const float pj = p[j];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc0[i] = fmaf(pj, v0[i], acc0[i]);
                        acc1[i] = fmaf(pj, v1[i], acc1[i]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!row_in_range) { return; }
    if constexpr (DirectOutput) {
        if (live_row) {
            const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
            const uint4 out0  = make_uint4(
                pack_bf16x2(acc0[0] * inv_l, acc0[1] * inv_l),
                pack_bf16x2(acc0[2] * inv_l, acc0[3] * inv_l),
                pack_bf16x2(acc0[4] * inv_l, acc0[5] * inv_l),
                pack_bf16x2(acc0[6] * inv_l, acc0[7] * inv_l));
            const uint4 out1  = make_uint4(
                pack_bf16x2(acc1[0] * inv_l, acc1[1] * inv_l),
                pack_bf16x2(acc1[2] * inv_l, acc1[3] * inv_l),
                pack_bf16x2(acc1[4] * inv_l, acc1[5] * inv_l),
                pack_bf16x2(acc1[6] * inv_l, acc1[7] * inv_l));
            store_vec(&out[context_query_q_index<G>(q_head, d0, token)], out0);
            store_vec(&out[context_query_q_index<G>(q_head, d1, token)], out1);
        } else {
            store_vec(&out[context_query_q_index<G>(q_head, d0, token)], make_uint4(0, 0, 0, 0));
            store_vec(&out[context_query_q_index<G>(q_head, d1, token)], make_uint4(0, 0, 0, 0));
        }
    } else {
        if (lane8 == 0) {
            const auto stat = context_query_stat_index<Tokens, G>(q_head, token, split);
            partial_m[stat] = live_row ? m : -CUDART_INF_F;
            partial_l[stat] = live_row ? l : 0.0f;
        }
        const auto p0 = context_query_partial_index<Tokens, G>(q_head, d0, token, split);
        const auto p1 = context_query_partial_index<Tokens, G>(q_head, d1, token, split);
        store_vec(&partial_acc[p0], make_float4(acc0[0], acc0[1], acc0[2], acc0[3]));
        store_vec(&partial_acc[p0 + 4], make_float4(acc0[4], acc0[5], acc0[6], acc0[7]));
        store_vec(&partial_acc[p1], make_float4(acc1[0], acc1[1], acc1[2], acc1[3]));
        store_vec(&partial_acc[p1 + 4], make_float4(acc1[4], acc1[5], acc1[6], acc1[7]));
    }
}

template <class G, int Tokens, int KeyBlock, int WarpsPerBlock>
__launch_bounds__(WarpsPerBlock * 32, 2) __global__ void sliding_window_attention_reduce_kernel(
    const float* __restrict__ partial_acc, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ valid_columns, int window_mask, int max_context,
    int split_capacity, __nv_bfloat16* __restrict__ out) {
    pdl::enter();
    static_assert(WarpsPerBlock >= 1 && WarpsPerBlock <= 8);
    constexpr int MaxSplits = 32;
    constexpr unsigned Mask = 0xffffffffu;
    __shared__ float weights[WarpsPerBlock][MaxSplits];

    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int batch      = static_cast<int>(blockIdx.z);
    const int output_row = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp;
    const int token      = output_row / G::kQ;
    const int q_head     = output_row - token * G::kQ;
    if (warp >= WarpsPerBlock || token >= Tokens) return;

    constexpr std::int64_t QueryElements =
        static_cast<std::int64_t>(kContextQueryHeadDim) * G::kQ * Tokens;
    constexpr std::int64_t StatElements = static_cast<std::int64_t>(G::kQ) * Tokens;
    partial_acc += QueryElements * split_capacity * batch;
    partial_m += StatElements * split_capacity * batch;
    partial_l += StatElements * split_capacity * batch;
    positions += static_cast<std::int64_t>(Tokens) * batch;
    out += QueryElements * batch;

    const int length = positions[0];
    if (length < 0 || length > max_context || token >= valid_columns[batch]) {
#pragma unroll
        for (int item = 0; item < 4; ++item) {
            const int d                                  = lane + item * 32;
            out[context_query_q_index<G>(q_head, d, token)] = __float2bfloat16(0.0f);
        }
        return;
    }
    const int context_count = min(length, window_mask);
    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;

    float local_m = -CUDART_INF_F;
    for (int split = lane; split < active_splits; split += 32) {
        local_m =
            fmaxf(local_m, partial_m[context_query_stat_index<Tokens, G>(q_head, token, split)]);
    }
    const float global_m = warp_max<32>(local_m, Mask);

    float local_l = 0.0f;
    for (int split = lane; split < active_splits; split += 32) {
        const auto stat      = context_query_stat_index<Tokens, G>(q_head, token, split);
        const float weight   = expf(partial_m[stat] - global_m);
        weights[warp][split] = weight;
        local_l += partial_l[stat] * weight;
    }
    const float global_l = warp_sum<32>(local_l, Mask);
    __syncwarp(Mask);

#pragma unroll
    for (int item = 0; item < 4; ++item) {
        const int d     = lane + item * 32;
        float numerator = 0.0f;
        for (int split = 0; split < active_splits; ++split) {
            numerator +=
                partial_acc[context_query_partial_index<Tokens, G>(q_head, d, token, split)] *
                weights[warp][split];
        }
        const float value = global_l > 0.0f ? numerator / global_l : 0.0f;
        out[context_query_q_index<G>(q_head, d, token)] = __float2bfloat16(value);
    }
}

} // namespace ninfer::ops
