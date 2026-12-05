#include <ninfer/targets/inkling2_mini/runtime.h>

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/cast.h"
#include "ninfer/ops/inkling2.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/sampling.h"
#include "targets/inkling2_mini/impl/artifact/model_view.h"
#include "targets/inkling2_mini/impl/config.h"
#include "targets/inkling2_mini/impl/runtime/spec_controller.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::targets::inkling2_mini {
namespace {

using Clock = std::chrono::steady_clock;
using namespace detail;

constexpr std::size_t kGraphAllowanceBytes = 64ULL << 20;

std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept {
    if (tokens == 0) { return 0; }
    return 1U + (tokens - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

void ensure_kv_tokens(PagedKVAllocation& alloc, std::uint32_t tokens, cudaStream_t stream) {
    const std::uint32_t needed = pages_for_tokens(tokens);
    if (needed > alloc.mapped_page_count()) { alloc.materialize_pages(needed, stream); }
}

std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

struct SequenceLayoutSpec {
    int tp                          = 1;
    std::uint32_t max_context       = 2048;
    std::uint32_t max_concurrency   = 1;
    std::uint32_t prefill_chunk     = 1024;
    std::uint32_t main_page_groups  = 32;
    KvCacheStorage kv_cache         = KvCacheStorage::BFloat16;
    SpecMode spec_mode              = SpecMode::None;
    bool mtp_enabled                = false;
    std::uint32_t draft_tokens      = 0;
    bool use_cuda_graph             = true;
    SpeculativeBackend spec_backend = SpeculativeBackend::None;

    [[nodiscard]] bool is_dspark() const noexcept { return spec_mode == SpecMode::DSpark; }
    [[nodiscard]] bool is_dflash2() const noexcept { return spec_mode == SpecMode::DFlash2; }
};

struct SequenceRegions {
    PagedKVPoolLayout main_kv;
    std::array<TensorRegion, kNumLocalLogicalLayers> swa_k{};
    std::array<TensorRegion, kNumLocalLogicalLayers> swa_v{};
    TensorRegion sconv_state;
    TensorRegion sconv_verify;
    TensorRegion cross_pass_4q;
    TensorRegion token_counts;

    // Optional DSpark MTP persistent regions
    PagedKVPoolLayout mtp_global_kv;
    std::array<TensorRegion, 2> mtp_swa_k{};
    std::array<TensorRegion, 2> mtp_swa_v{};
    TensorRegion mtp_fold_w;
    TensorRegion mtp_fold_b;
    TensorRegion mtp_f_rnn;

    // Optional Inkling-2-Mini-DFlash2 persistent regions (zero global KV!)
    std::array<TensorRegion, kDFlashNumLayers> dflash_swa_k{};
    std::array<TensorRegion, kDFlashNumLayers> dflash_swa_v{};
    TensorRegion dflash_mask_embed;
    std::int32_t dflash_swa_ring_cap = kDFlashSwaRingCap;

    // Fixed-address round metadata buffers (CUDA Graph capturable)
    TensorRegion round_token_ids;
    TensorRegion round_positions;
    TensorRegion round_tok_lanes;
    TensorRegion round_batch_lanes;
    TensorRegion round_ctx_lens;
    TensorRegion round_acc_counts;
    TensorRegion round_anchor_ids;
    TensorRegion round_draft_out; // I32 [max_concurrency, 7]
    TensorRegion round_winner_ids;
    TensorRegion round_local_max_val;
    TensorRegion round_local_max_id;
    TensorRegion round_gather_vals;
    TensorRegion round_gather_ids;
    TensorRegion round_sampled_ids;
    TensorRegion round_sample_pos;
    TensorRegion round_sampling_cfg;
    TensorRegion round_mtp_src_idx;
    TensorRegion round_mtp_last_src;
    TensorRegion round_mtp_last_dst;
    TensorRegion round_dec_meta;       // coalesced single-H2D packet for Decode/Verify
    TensorRegion round_res_draft_meta; // coalesced single-H2D packet for B=1 fused resolve+draft

    std::int32_t swa_ring_cap     = kSwaRingCap;
    std::size_t lane_sconv_floats = 0;
    std::size_t total_bytes       = 0;
};

struct alignas(16) DecodeMetaPacket {
    static constexpr int kMaxB = static_cast<int>(kMaximumConcurrency);
    static constexpr int kMaxT = kMaxB * kMtpMaxBlockSize;
    std::int32_t positions[kMaxT];
    std::int32_t tok_lanes[kMaxT];
    std::int32_t batch_lanes[kMaxB];
    std::int32_t token_ids[kMaxT]; // token_ids[0] = anchor; token_ids[1..D] written directly by resolve_draft_graph!
};

struct alignas(16) ResolveDraftMetaPacket {
    std::int32_t commit_lane;
    std::int32_t commit_acc;
    std::int32_t ctx_src_idx[kMtpMaxBlockSize];
    std::int32_t ctx_pos[kMtpMaxBlockSize];
    std::int32_t ctx_tok_lanes[kMtpMaxBlockSize];
    std::int32_t ctx_last_src;
    std::int32_t ctx_last_dst;
    std::int32_t draft_anchor;
    std::int32_t draft_lane;
    std::int32_t draft_ctx_len;
    std::int32_t draft_blk_pos[kMtpMaxBlockSize];
};

struct WorkspaceRegions {
    TensorRegion cur;
    TensorRegion prelude;
    TensorRegion ffn_inp;
    std::array<TensorRegion, 4> blocks{};
    TensorRegion bank0;
    TensorRegion bank_out;
    std::array<TensorRegion, 4> msgs{};
    TensorRegion q_in;
    TensorRegion k_in;
    TensorRegion v_in;
    TensorRegion mlp_in;
    TensorRegion attn_out;
    TensorRegion moe_out;
    TensorRegion ar_staging;
    TensorRegion final_h;

    TensorRegion q_gate_r_sink;
    TensorRegion k_buf;
    TensorRegion v_buf;
    TensorRegion k_dyn;
    TensorRegion v_dyn;
    TensorRegion q_clip;
    TensorRegion rel_bias_f32;
    TensorRegion attn_val;
    TensorRegion split_scratch;
    TensorRegion attn_split_done;
    TensorRegion kv_done;

    TensorRegion ctrl_z;
    TensorRegion ctrl_h;
    TensorRegion ctrl_gf;
    TensorRegion ctrl_done;

    // MoE scratch
    TensorRegion moe_router_logits;
    TensorRegion moe_topk_ids;
    TensorRegion moe_topk_weights;
    TensorRegion moe_expert_counts;
    TensorRegion moe_expert_offsets;
    TensorRegion moe_sorted_pairs;
    TensorRegion moe_active_experts;
    TensorRegion moe_num_active;
    TensorRegion moe_inter_bf16;
    TensorRegion moe_accum_f32;
    TensorRegion moe_router_done;

    // Output head / sampling
    TensorRegion logits_shard_f32;
    TensorRegion logits_shard_bf16;
    TensorRegion logits_full_bf16;
    TensorRegion fused_tp2_pkt;
    TensorRegion argmax_tp2_pkt;

    // DSpark MTP scratch
    TensorRegion mtp_target_caps; // [H, 4, max_T]
    TensorRegion mtp_ctx_h;       // [H, max_T]
    TensorRegion mtp_kv_ctx;      // [2 * kv_dim, max_T]
    TensorRegion mtp_h;           // [H, max_B * 8]
    TensorRegion mtp_norm;        // [H, max_B * 8]
    TensorRegion mtp_qkv;         // [5120/tp, max_B * 8]
    TensorRegion mtp_q;           // [128, n_q, max_B * 8]
    TensorRegion mtp_kb;          // [128, n_kv, max_B * 8]
    TensorRegion mtp_vb;          // [128, n_kv, max_B * 8]
    TensorRegion mtp_attn_val;    // [q_dim, max_B * 8]
    TensorRegion mtp_attn_out;    // [H, max_B * 8]
    TensorRegion mtp_gate_up;     // [18432/tp, max_B * 8]
    TensorRegion mtp_mlp_act;     // [9216/tp, max_B * 8]
    TensorRegion mtp_mlp_out;     // [H, max_B * 8]
    TensorRegion mtp_draft_h;     // [H, max_B * 7]
    TensorRegion mtp_base_logits; // BF16 [vocab_rows, max_B * 7]
    TensorRegion mtp_rnn_state;   // BF16 [256, max_B]
    TensorRegion mtp_rnn_z;       // BF16 [5120, max_B]
    TensorRegion mtp_rnn_proj;    // BF16 [768, max_B]
    TensorRegion mtp_rnn_latent;  // BF16 [256, max_B]
    TensorRegion mtp_anchor_emb;  // BF16 [H, max_B]

    // Inkling-2-Mini-DFlash2 scratch
    TensorRegion dflash_flat_caps;    // BF16 [4*H, max_dec_T]
    TensorRegion dflash_ctx_h;        // BF16 [H, max_T]
    TensorRegion dflash_kv_ctx;       // BF16 [2*kv_dim, 5*max_T]
    TensorRegion dflash_conv_dyn;     // BF16 [576, max_B * 8]
    TensorRegion dflash_conv_in;      // BF16 [H, max_B * 8]
    TensorRegion dflash_q_raw;        // BF16 [4096/tp, max_B * 8]
    TensorRegion dflash_kv_raw;       // BF16 [2*kv_dim, max_B * 8]
    TensorRegion dflash_q;            // BF16 [128, 32/tp, max_B * 8]
    TensorRegion dflash_attn_val;     // BF16 [4096/tp, max_B * 8]
    TensorRegion dflash_gate_up;      // BF16 [13824/tp, max_B * 8]
    TensorRegion dflash_mlp_act;      // BF16 [6912/tp, max_B * 8]
    TensorRegion dflash_sel_gate;     // BF16 [256, max_B * 7]
    TensorRegion dflash_topk_partial; // I64  [16, topk_parts, max_B * 7]
    TensorRegion dflash_topk_local;   // I64  [16, max_B * 7]
    TensorRegion dflash_topk_global;  // I64  [16, max_B * 7]
    TensorRegion dflash_topk_gather;  // I64  [32, max_B * 7] (non-P2P TP2 fallback)
    TensorRegion dflash_topk_pkt;     // U8   [kInkling2DFlashTopkPktTotalBytes] (TP2 P2P)

    std::size_t total_bytes = 0;
};

SequenceRegions build_sequence_regions(const SequenceLayoutSpec& spec) {
    LayoutBuilder b;
    SequenceRegions r;
    const std::int32_t num_kv = kNumKVHeads / spec.tp;
    const std::int32_t kv_dim = num_kv * kHeadDim;
    const std::int32_t B      = static_cast<std::int32_t>(spec.max_concurrency);
    const std::int32_t max_T = std::max<std::int32_t>(
        {static_cast<std::int32_t>(spec.prefill_chunk), B * kMtpMaxBlockSize,
         spec.mtp_enabled ? kMtpMarkovRank : 1});
    const std::int32_t max_dec_T = B * (spec.mtp_enabled ? kMtpMaxBlockSize : 1);
    const std::uint32_t logical_pages = pages_for_tokens(spec.max_context);

    PagedKVPoolSpec main_spec;
    main_spec.page_group_count      = spec.main_page_groups;
    main_spec.logical_page_capacity = logical_pages;
    main_spec.table_rows            = B;
    main_spec.plane_order           = PagedKVPlaneOrder::PageMajor;
    if (spec.kv_cache == KvCacheStorage::Int8Group64) {
        main_spec.planes.reserve(kNumGlobalLogicalLayers * 4);
        for (int i = 0; i < kNumGlobalLogicalLayers; ++i) {
            main_spec.planes.push_back(PagedKVPlaneSpec{
                .dtype          = DType::I8,
                .leading_extent = kHeadDim,
                .head_extent    = num_kv,
                .alignment      = 256,
            });
            main_spec.planes.push_back(PagedKVPlaneSpec{
                .dtype          = DType::FP16,
                .leading_extent = kHeadDim / 64,
                .head_extent    = num_kv,
                .alignment      = 256,
            });
            main_spec.planes.push_back(PagedKVPlaneSpec{
                .dtype          = DType::I8,
                .leading_extent = kHeadDim,
                .head_extent    = num_kv,
                .alignment      = 256,
            });
            main_spec.planes.push_back(PagedKVPlaneSpec{
                .dtype          = DType::FP16,
                .leading_extent = kHeadDim / 64,
                .head_extent    = num_kv,
                .alignment      = 256,
            });
        }
    } else {
        main_spec.planes.reserve(kNumGlobalLogicalLayers * 2);
        for (int i = 0; i < kNumGlobalLogicalLayers * 2; ++i) {
            main_spec.planes.push_back(PagedKVPlaneSpec{
                .dtype          = DType::BF16,
                .leading_extent = kHeadDim,
                .head_extent    = num_kv,
                .alignment      = 256,
            });
        }
    }
    r.main_kv = plan_paged_kv_pool(b, main_spec);

    // Must hold kSwaWindow + prefill_chunk so chunked prefill attn_prologue never overwrites
    // ring slots still inside the first token's SWA window [start_pos - kSwaWindow + 1, start_pos]!
    r.swa_ring_cap = std::max<std::int32_t>(
        kSwaRingCap, kSwaWindow + static_cast<std::int32_t>(spec.prefill_chunk));
    for (int i = 0; i < kNumLocalLogicalLayers; ++i) {
        r.swa_k[static_cast<std::size_t>(i)] =
            b.add_tensor(DType::BF16, {kHeadDim, num_kv, r.swa_ring_cap, B}, 256, "swa_k");
        r.swa_v[static_cast<std::size_t>(i)] =
            b.add_tensor(DType::BF16, {kHeadDim, num_kv, r.swa_ring_cap, B}, 256, "swa_v");
    }

    r.lane_sconv_floats = static_cast<std::size_t>(kNumLogicalLayers) * 3ULL *
                          static_cast<std::size_t>(2 * kv_dim + 2 * kHiddenSize);
    r.sconv_state = b.add_tensor(
        DType::FP32, {static_cast<std::int32_t>(r.lane_sconv_floats), B}, 256, "sconv_state");
    r.cross_pass_4q = b.add_tensor(DType::FP32, {kHiddenSize, 4, kCoreLen}, 256, "cross_pass_4q");
    r.token_counts  = b.add_tensor(DType::I32, {kUnpaddedVocab, B}, 256, "token_counts");

    if (spec.mtp_enabled) {
        r.sconv_verify = b.add_tensor(
            DType::FP32,
            {static_cast<std::int32_t>(r.lane_sconv_floats), kMtpMaxBlockSize, B}, 256,
            "sconv_verify");

        if (spec.is_dspark()) {
            PagedKVPoolSpec mtp_spec;
            mtp_spec.page_group_count      = spec.main_page_groups;
            mtp_spec.logical_page_capacity = logical_pages;
            mtp_spec.table_rows            = B;
            mtp_spec.plane_order           = PagedKVPlaneOrder::PageMajor;
            for (int i = 0; i < 2; ++i) {
                mtp_spec.planes.push_back(PagedKVPlaneSpec{
                    .dtype          = DType::BF16,
                    .leading_extent = kHeadDim,
                    .head_extent    = num_kv,
                    .alignment      = 256,
                });
            }
            r.mtp_global_kv = plan_paged_kv_pool(b, mtp_spec);
            for (int i = 0; i < 2; ++i) {
                r.mtp_swa_k[static_cast<std::size_t>(i)] =
                    b.add_tensor(DType::BF16, {kHeadDim, num_kv, r.swa_ring_cap, B}, 256,
                                 "mtp_swa_k");
                r.mtp_swa_v[static_cast<std::size_t>(i)] =
                    b.add_tensor(DType::BF16, {kHeadDim, num_kv, r.swa_ring_cap, B}, 256,
                                 "mtp_swa_v");
            }
            const std::int32_t vrows = kPaddedVocabSize / spec.tp;
            r.mtp_fold_w = b.add_tensor(DType::BF16, {kMtpMarkovRank, vrows}, 256, "mtp_fold_w");
            r.mtp_fold_b = b.add_tensor(DType::FP32, {vrows}, 256, "mtp_fold_b");
            r.mtp_f_rnn  = b.add_tensor(DType::BF16, {kHiddenSize, B}, 256, "mtp_f_rnn");
        } else if (spec.is_dflash2()) {
            r.dflash_swa_ring_cap = kDFlashSwaRingCap;
            for (int i = 0; i < kDFlashNumLayers; ++i) {
                r.dflash_swa_k[static_cast<std::size_t>(i)] = b.add_tensor(
                    DType::BF16, {kDFlashHeadDim, num_kv, r.dflash_swa_ring_cap, B}, 256,
                    "dflash_swa_k");
                r.dflash_swa_v[static_cast<std::size_t>(i)] = b.add_tensor(
                    DType::BF16, {kDFlashHeadDim, num_kv, r.dflash_swa_ring_cap, B}, 256,
                    "dflash_swa_v");
            }
            r.dflash_mask_embed =
                b.add_tensor(DType::BF16, {kHiddenSize}, 256, "dflash_mask_embed");
        }
    }

    r.round_token_ids    = b.add_tensor(DType::I32, {max_T}, 256, "round_token_ids");
    r.round_positions    = b.add_tensor(DType::I32, {max_T}, 256, "round_positions");
    r.round_tok_lanes    = b.add_tensor(DType::I32, {max_T}, 256, "round_tok_lanes");
    r.round_batch_lanes  = b.add_tensor(DType::I32, {B}, 256, "round_batch_lanes");
    r.round_ctx_lens     = b.add_tensor(DType::I32, {B}, 256, "round_ctx_lens");
    r.round_acc_counts   = b.add_tensor(DType::I32, {B}, 256, "round_acc_counts");
    r.round_anchor_ids   = b.add_tensor(DType::I32, {B}, 256, "round_anchor_ids");
    r.round_draft_out    = b.add_tensor(DType::I32, {B, 7}, 256, "round_draft_out");
    r.round_winner_ids   = b.add_tensor(DType::I32, {max_dec_T}, 256, "round_winner_ids");
    r.round_local_max_val = b.add_tensor(DType::FP32, {1, max_dec_T}, 256, "round_local_max_val");
    r.round_local_max_id = b.add_tensor(DType::I32, {1, max_dec_T}, 256, "round_local_max_id");
    r.round_gather_vals  = b.add_tensor(DType::FP32, {2, max_dec_T}, 256, "round_gather_vals");
    r.round_gather_ids   = b.add_tensor(DType::I32, {2, max_dec_T}, 256, "round_gather_ids");
    r.round_sampled_ids  = b.add_tensor(DType::I32, {B}, 256, "round_sampled_ids");
    r.round_sample_pos   = b.add_tensor(DType::I32, {B}, 256, "round_sample_pos");
    r.round_sampling_cfg = b.add_tensor(
        DType::U8, {static_cast<std::int32_t>(sizeof(ops::SamplingConfig)) * B}, 256,
        "round_sampling_cfg");
    r.round_mtp_src_idx  = b.add_tensor(DType::I32, {max_dec_T}, 256, "round_mtp_src_idx");
    r.round_mtp_last_src = b.add_tensor(DType::I32, {B}, 256, "round_mtp_last_src");
    r.round_mtp_last_dst = b.add_tensor(DType::I32, {B}, 256, "round_mtp_last_dst");
    r.round_dec_meta =
        b.add_tensor(DType::U8, {static_cast<std::int32_t>(sizeof(DecodeMetaPacket))}, 256,
                     "round_dec_meta");
    r.round_res_draft_meta =
        b.add_tensor(DType::U8, {static_cast<std::int32_t>(sizeof(ResolveDraftMetaPacket))}, 256,
                     "round_res_draft_meta");

    r.total_bytes = b.finish(256, "inkling2_seq");
    return r;
}

WorkspaceRegions build_workspace_regions(const SequenceLayoutSpec& spec) {
    LayoutBuilder b;
    WorkspaceRegions w;
    const std::int32_t num_q  = kNumQHeads / spec.tp;
    const std::int32_t num_kv = kNumKVHeads / spec.tp;
    const std::int32_t q_dim  = num_q * kHeadDim;
    const std::int32_t kv_dim = num_kv * kHeadDim;
    const std::int32_t qgrs   = 6552 / spec.tp;
    const std::int32_t slabs  = 2 / spec.tp;
    const std::int32_t vrows  = kPaddedVocabSize / spec.tp;
    const std::int32_t B      = static_cast<std::int32_t>(spec.max_concurrency);
    const std::int32_t max_T = std::max<std::int32_t>(
        {static_cast<std::int32_t>(spec.prefill_chunk), B * kMtpMaxBlockSize,
         spec.mtp_enabled ? kMtpMarkovRank : 1});
    const std::int32_t max_dec_T = B * (spec.mtp_enabled ? kMtpMaxBlockSize : 1);

    w.cur        = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "cur");
    w.prelude    = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "prelude");
    w.ffn_inp    = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "ffn_inp");
    for (int i = 0; i < 4; ++i) {
        w.blocks[static_cast<std::size_t>(i)] =
            b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "block");
    }
    w.bank0    = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "bank0");
    w.bank_out = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "bank_out");
    for (int i = 0; i < 4; ++i) {
        w.msgs[static_cast<std::size_t>(i)] =
            b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "msg");
    }
    w.q_in       = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "q_in");
    w.k_in       = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "k_in");
    w.v_in       = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "v_in");
    w.mlp_in     = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "mlp_in");
    w.attn_out   = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "attn_out");
    w.moe_out    = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "moe_out");
    w.ar_staging = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "ar_staging");
    w.final_h    = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "final_h");

    w.q_gate_r_sink = b.add_tensor(DType::BF16, {qgrs, max_T}, 256, "qgrs");
    w.k_buf         = b.add_tensor(DType::BF16, {kv_dim, max_T}, 256, "k_buf");
    w.v_buf         = b.add_tensor(DType::BF16, {kv_dim, max_T}, 256, "v_buf");
    w.k_dyn         = b.add_tensor(DType::BF16, {4 * num_kv, max_T}, 256, "k_dyn");
    w.v_dyn         = b.add_tensor(DType::BF16, {4 * num_kv, max_T}, 256, "v_dyn");
    w.q_clip        = b.add_tensor(DType::BF16, {kHeadDim, num_q, max_T}, 256, "q_clip");
    w.rel_bias_f32  = b.add_tensor(DType::FP32, {kRelExtent, num_q, max_T}, 256, "rel_bias");
    w.attn_val      = b.add_tensor(DType::BF16, {q_dim, max_T}, 256, "attn_val");
    const std::int32_t max_attn_q =
        spec.is_dflash2() ? std::max(num_q, kDFlashNumQHeads / spec.tp) : num_q;
    const std::int32_t split_slots =
        std::max<std::int32_t>(32 * std::min<std::int32_t>(max_dec_T, 8), 16 * max_dec_T);
    w.split_scratch =
        b.add_tensor(DType::FP32, {kHeadDim + 4, max_attn_q, split_slots}, 256, "split_scratch");
    w.attn_split_done = b.add_tensor(DType::I32, {max_attn_q * max_dec_T}, 256, "attn_split_done");
    w.kv_done         = b.add_tensor(DType::I32, {num_kv}, 256, "kv_done");

    w.ctrl_z    = b.add_tensor(DType::BF16, {2 * kHiddenSize, 3 * max_T}, 256, "ctrl_z");
    w.ctrl_h    = b.add_tensor(DType::BF16, {kGateRank, 3 * max_T}, 256, "ctrl_h");
    w.ctrl_gf   = b.add_tensor(DType::BF16, {2 * kHiddenSize, 3 * max_T}, 256, "ctrl_gf");
    w.ctrl_done = b.add_tensor(DType::I32, {3}, 256, "ctrl_done");

    w.moe_router_logits  = b.add_tensor(DType::FP32, {kNumExperts, max_T}, 256, "moe_rlog");
    w.moe_topk_ids       = b.add_tensor(DType::I32, {kTopK, max_T}, 256, "moe_tids");
    w.moe_topk_weights   = b.add_tensor(DType::FP32, {kTopK, max_T}, 256, "moe_tw");
    w.moe_expert_counts  = b.add_tensor(DType::I32, {kNumExperts}, 256, "moe_ecnt");
    w.moe_expert_offsets = b.add_tensor(DType::I32, {kNumExperts + 1}, 256, "moe_eoff");
    w.moe_sorted_pairs   = b.add_tensor(DType::I32, {max_T * kTopK}, 256, "moe_spairs");
    w.moe_active_experts = b.add_tensor(DType::I32, {kNumExperts}, 256, "moe_aexp");
    w.moe_num_active     = b.add_tensor(DType::I32, {1}, 256, "moe_nact");
    w.moe_inter_bf16 =
        b.add_tensor(DType::BF16, {slabs * kMoeInterPerSlab, max_T * kTopK}, 256, "moe_inter");
    w.moe_accum_f32   = b.add_tensor(DType::FP32, {kHiddenSize, max_T}, 256, "moe_accum");
    w.moe_router_done = b.add_tensor(DType::I32, {1}, 256, "moe_rdone");

    w.logits_shard_f32  = b.add_tensor(DType::FP32, {vrows, max_dec_T}, 256, "logits_shard_f32");
    w.logits_shard_bf16 = b.add_tensor(DType::BF16, {vrows, B}, 256, "logits_shard_bf16");
    w.logits_full_bf16  = b.add_tensor(DType::BF16, {kPaddedVocabSize, B}, 256, "logits_full_bf16");
    if (spec.tp == 2) {
        w.fused_tp2_pkt = b.add_tensor(
            DType::U8, {static_cast<std::int32_t>(ops::kInkling2FusedTp2PktTotalBytes)}, 256,
            "fused_tp2_pkt");
        w.argmax_tp2_pkt = b.add_tensor(
            DType::U8, {static_cast<std::int32_t>(ops::kInkling2ArgmaxPktTotalBytes)}, 256,
            "argmax_tp2_pkt");
    }

    if (spec.mtp_enabled) {
        const std::int32_t blk_T = B * kMtpMaxBlockSize;
        const std::int32_t drf_T = B * (kMtpMaxBlockSize - 1);
        w.mtp_target_caps = b.add_tensor(DType::BF16, {kHiddenSize, 4, max_T}, 256, "mtp_caps");
        w.mtp_h           = b.add_tensor(DType::BF16, {kHiddenSize, blk_T}, 256, "mtp_h");
        w.mtp_norm        = b.add_tensor(DType::BF16, {kHiddenSize, blk_T}, 256, "mtp_norm");
        w.mtp_kb          = b.add_tensor(DType::BF16, {kHeadDim, num_kv, blk_T}, 256, "mtp_kb");
        w.mtp_vb          = b.add_tensor(DType::BF16, {kHeadDim, num_kv, blk_T}, 256, "mtp_vb");
        w.mtp_attn_out    = b.add_tensor(DType::BF16, {kHiddenSize, blk_T}, 256, "mtp_attn_out");
        w.mtp_mlp_out     = b.add_tensor(DType::BF16, {kHiddenSize, blk_T}, 256, "mtp_mlp_out");
        w.mtp_draft_h     = b.add_tensor(DType::BF16, {kHiddenSize, drf_T}, 256, "mtp_draft_h");
        w.mtp_base_logits = b.add_tensor(DType::BF16, {vrows, drf_T}, 256, "mtp_base_logits");
        w.mtp_anchor_emb  = b.add_tensor(DType::BF16, {kHiddenSize, B}, 256, "mtp_anchor_emb");

        if (spec.is_dspark()) {
            w.mtp_ctx_h    = b.add_tensor(DType::BF16, {kHiddenSize, 3 * max_T}, 256, "mtp_ctx_h");
            w.mtp_kv_ctx   = b.add_tensor(DType::BF16, {2 * kv_dim, 3 * max_T}, 256, "mtp_kv_ctx");
            w.mtp_qkv      = b.add_tensor(DType::BF16, {5120 / spec.tp, blk_T}, 256, "mtp_qkv");
            w.mtp_q        = b.add_tensor(DType::BF16, {kHeadDim, num_q, blk_T}, 256, "mtp_q");
            w.mtp_attn_val = b.add_tensor(DType::BF16, {q_dim, blk_T}, 256, "mtp_attn_val");
            w.mtp_gate_up =
                b.add_tensor(DType::BF16, {(2 * kMtpInterSize) / spec.tp, blk_T}, 256, "mtp_gu");
            w.mtp_mlp_act =
                b.add_tensor(DType::BF16, {kMtpInterSize / spec.tp, blk_T}, 256, "mtp_act");
            w.mtp_rnn_state =
                b.add_tensor(DType::BF16, {kMtpMarkovRank, B, 2}, 256, "mtp_rnn_state");
            w.mtp_rnn_z = b.add_tensor(
                DType::BF16, {2 * kMtpMarkovRank + 2 * kHiddenSize, B}, 256, "mtp_rnn_z");
            w.mtp_rnn_proj =
                b.add_tensor(DType::BF16, {3 * kMtpMarkovRank, B}, 256, "mtp_rnn_proj");
            w.mtp_rnn_latent =
                b.add_tensor(DType::BF16, {kMtpMarkovRank, B}, 256, "mtp_rnn_lat");
        } else if (spec.is_dflash2()) {
            const std::int32_t df_num_q   = kDFlashNumQHeads / spec.tp;
            const std::int32_t df_q_dim   = df_num_q * kDFlashHeadDim;
            const std::int32_t topk_parts = (vrows + 2047) / 2048;
            w.dflash_flat_caps =
                b.add_tensor(DType::BF16, {4 * kHiddenSize, max_dec_T}, 256, "df_fcaps");
            w.dflash_ctx_h = b.add_tensor(DType::BF16, {kHiddenSize, max_T}, 256, "df_ctx_h");
            w.dflash_kv_ctx =
                b.add_tensor(DType::BF16, {2 * kv_dim, kDFlashNumLayers * max_T}, 256, "df_kv_ctx");
            w.dflash_conv_dyn =
                b.add_tensor(DType::BF16, {kDFlashConvProjRows, blk_T}, 256, "df_cdyn");
            w.dflash_conv_in = b.add_tensor(DType::BF16, {kHiddenSize, blk_T}, 256, "df_cin");
            w.dflash_q_raw   = b.add_tensor(DType::BF16, {df_q_dim, blk_T}, 256, "df_q_raw");
            w.dflash_kv_raw  = b.add_tensor(DType::BF16, {2 * kv_dim, blk_T}, 256, "df_kv_raw");
            w.dflash_q =
                b.add_tensor(DType::BF16, {kDFlashHeadDim, df_num_q, blk_T}, 256, "df_q");
            w.dflash_attn_val = b.add_tensor(DType::BF16, {df_q_dim, blk_T}, 256, "df_aval");
            w.dflash_gate_up =
                b.add_tensor(DType::BF16, {(2 * kDFlashInterSize) / spec.tp, blk_T}, 256, "df_gu");
            w.dflash_mlp_act =
                b.add_tensor(DType::BF16, {kDFlashInterSize / spec.tp, blk_T}, 256, "df_act");
            w.dflash_sel_gate =
                b.add_tensor(DType::BF16, {kDFlashSelectorRank, drf_T}, 256, "df_sgate");
            w.dflash_topk_partial = b.add_tensor(
                DType::I64, {kDFlashSelectorTopK, topk_parts, drf_T}, 256, "df_tkp");
            w.dflash_topk_local =
                b.add_tensor(DType::I64, {kDFlashSelectorTopK, drf_T}, 256, "df_tkl");
            w.dflash_topk_global =
                b.add_tensor(DType::I64, {kDFlashSelectorTopK, drf_T}, 256, "df_tkg");
            if (spec.tp == 2) {
                w.dflash_topk_gather =
                    b.add_tensor(DType::I64, {2 * kDFlashSelectorTopK, drf_T}, 256, "df_tkga");
                w.dflash_topk_pkt = b.add_tensor(
                    DType::U8, {static_cast<std::int32_t>(ops::kInkling2DFlashTopkPktTotalBytes)},
                    256, "df_tkpkt");
            }
        }
    }

    w.total_bytes = b.finish(256, "inkling2_ws");
    return w;
}

std::size_t sampling_ws_bytes(std::uint32_t max_concurrency) {
    return ops::sampling_workspace_capacity_bytes(
        kUnpaddedVocab, 1, static_cast<std::int32_t>(max_concurrency));
}

} // namespace

namespace detail {

struct SequencePlanImpl {
    SequenceLayoutSpec spec;
    SequenceRegions seq_regions;
    WorkspaceRegions ws_regions;
    std::size_t sample_ws_bytes = 0;
    std::size_t reservation_bytes = 0;
};

struct SequencePlannerImpl {
    SequenceLayoutSpec base_spec;
    runtime::SequenceCapacityCurve curve;
};

struct RequestBasePlanImpl {
    runtime::RequestPlanSummary summary;
    runtime::ResolvedExecutionOptions options;
};

struct RequestPlanImpl {
    runtime::RequestPlanSummary summary;
    runtime::ResolvedExecutionOptions options;
    std::uint32_t target_lane = 0;
};

// ---------------------------------------------------------------------------
// Per-rank runtime storage
// ---------------------------------------------------------------------------

struct RankState {
    int rank = 0;
    DeviceContext* dev = nullptr;
    const RankModelView* model = nullptr;

    std::unique_ptr<DeviceArena> seq_arena;
    std::unique_ptr<DeviceArena> ws_arena;
    std::unique_ptr<WorkspaceArena> sample_ws;
    std::unique_ptr<PagedKVPool> main_kv;
    std::unique_ptr<PagedKVPool> mtp_global_kv;

    std::array<Tensor, kNumLocalLogicalLayers> swa_k{};
    std::array<Tensor, kNumLocalLogicalLayers> swa_v{};
    Tensor sconv_state;
    Tensor sconv_verify;
    Tensor cross_pass_4q;
    Tensor token_counts;

    std::array<Tensor, 2> mtp_swa_k{};
    std::array<Tensor, 2> mtp_swa_v{};
    Tensor mtp_fold_w;
    Tensor mtp_fold_b;
    Tensor mtp_f_rnn;

    std::array<Tensor, kDFlashNumLayers> dflash_swa_k{};
    std::array<Tensor, kDFlashNumLayers> dflash_swa_v{};
    Tensor dflash_mask_embed;

    Tensor round_token_ids;
    Tensor round_positions;
    Tensor round_tok_lanes;
    Tensor round_batch_lanes;
    Tensor round_ctx_lens;
    Tensor round_acc_counts;
    Tensor round_anchor_ids;
    Tensor round_draft_out;
    Tensor round_winner_ids;
    Tensor round_local_max_val;
    Tensor round_local_max_id;
    Tensor round_gather_vals;
    Tensor round_gather_ids;
    Tensor round_sampled_ids;
    Tensor round_sample_pos;
    Tensor round_sampling_cfg;
    Tensor round_mtp_src_idx;
    Tensor round_mtp_last_src;
    Tensor round_mtp_last_dst;
    DecodeMetaPacket* dec_meta              = nullptr;
    ResolveDraftMetaPacket* res_draft_meta  = nullptr;

    // Workspace bound tensors
    Tensor cur, prelude, ffn_inp, bank0, bank_out, q_in, k_in, v_in, mlp_in, attn_out, moe_out,
        ar_staging, final_h;
    std::array<Tensor, 4> blocks{};
    std::array<Tensor, 4> msgs{};
    Tensor q_gate_r_sink, k_buf, v_buf, k_dyn, v_dyn, q_clip, rel_bias_f32, attn_val, split_scratch;
    Tensor ctrl_z, ctrl_h, ctrl_gf;
    std::int32_t* attn_split_done = nullptr;
    std::int32_t* kv_done         = nullptr;
    std::int32_t* ctrl_done       = nullptr;
    ops::Inkling2MoeScratch moe_sc{};
    Tensor moe_router_logits, moe_inter_bf16;
    Tensor logits_shard_f32, logits_shard_bf16, logits_full_bf16;
    Tensor fused_tp2_pkt;
    Tensor argmax_tp2_pkt;

    // MTP / DFlash2 workspace
    Tensor mtp_target_caps, mtp_ctx_h, mtp_kv_ctx, mtp_h, mtp_norm, mtp_qkv, mtp_q, mtp_kb, mtp_vb,
        mtp_attn_val, mtp_attn_out, mtp_gate_up, mtp_mlp_act, mtp_mlp_out, mtp_draft_h,
        mtp_base_logits, mtp_rnn_state, mtp_rnn_z, mtp_rnn_proj, mtp_rnn_latent, mtp_anchor_emb;
    Tensor dflash_flat_caps, dflash_ctx_h, dflash_kv_ctx, dflash_conv_dyn, dflash_conv_in,
        dflash_q_raw, dflash_kv_raw, dflash_q, dflash_attn_val, dflash_gate_up, dflash_mlp_act,
        dflash_sel_gate, dflash_topk_partial, dflash_topk_local, dflash_topk_global,
        dflash_topk_gather, dflash_topk_pkt;
};

struct SingleDeviceGraph {
    int device           = 0;
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;

    SingleDeviceGraph() = default;
    ~SingleDeviceGraph() noexcept { reset(); }
    SingleDeviceGraph(const SingleDeviceGraph&)            = delete;
    SingleDeviceGraph& operator=(const SingleDeviceGraph&) = delete;
    SingleDeviceGraph(SingleDeviceGraph&& o) noexcept
        : device(o.device), graph(o.graph), exec(o.exec) {
        o.graph = nullptr;
        o.exec  = nullptr;
    }
    SingleDeviceGraph& operator=(SingleDeviceGraph&& o) noexcept {
        if (this != &o) {
            reset();
            device  = o.device;
            graph   = o.graph;
            exec    = o.exec;
            o.graph = nullptr;
            o.exec  = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (exec != nullptr || graph != nullptr) {
            int prev_dev = 0;
            (void)cudaGetDevice(&prev_dev);
            (void)cudaSetDevice(device);
            if (exec != nullptr) {
                (void)cudaGraphExecDestroy(exec);
                exec = nullptr;
            }
            if (graph != nullptr) {
                (void)cudaGraphDestroy(graph);
                graph = nullptr;
            }
            (void)cudaSetDevice(prev_dev);
        }
    }
};

struct GraphSlot {
    DecodeGraphDefinition def;
    DecodeGraphExecutable exec;
    std::array<SingleDeviceGraph, 2> split{};
    bool is_split = false;
    bool captured = false;
};

class ProgramImpl {
public:
    ProgramImpl(const LoadedModelData& model, SequencePlanImpl plan, ExecutionContext& execution)
        : model_(model), plan_(std::move(plan)), ec_(execution), tp_(plan_.spec.tp),
          max_concurrency_(plan_.spec.max_concurrency), max_context_(plan_.spec.max_context),
          prefill_chunk_(plan_.spec.prefill_chunk), spec_mode_(plan_.spec.spec_mode),
          mtp_enabled_(plan_.spec.mtp_enabled),
          dspark_enabled_(plan_.spec.spec_mode == SpecMode::DSpark),
          dflash_enabled_(plan_.spec.spec_mode == SpecMode::DFlash2),
          draft_tokens_(plan_.spec.draft_tokens), use_cuda_graph_(plan_.spec.use_cuda_graph) {
        if (ec_.device_count != tp_) {
            throw std::invalid_argument("inkling2 ProgramImpl: ExecutionContext width != tp");
        }
        if (model_.spec_mode != plan_.spec.spec_mode) {
            throw std::logic_error(
                "inkling2 ProgramImpl: SequencePlan spec_mode does not match LoadedModelData");
        }
        if (tp_ == 2) {
            const bool p2p = ops::enable_peer_access(ec_);
            peer_events_.emplace(ec_, p2p);
            peer_bridge_.emplace(ec_.dev[0]->device, ec_.dev[1]->device);
        }

        for (int r = 0; r < tp_; ++r) {
            auto& rs = ranks_[static_cast<std::size_t>(r)];
            rs.rank  = r;
            rs.dev   = &(*ec_.dev[static_cast<std::size_t>(r)]);
            rs.model = &model_.view(r);
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            ops::inkling2_warmup_modules(rs.dev->device);
            ops::inkling2_ensure_argmax_scratch(rs.dev->device, 32768);
            ops::inkling2_ensure_moe_scratch(rs.dev->device,
                                             std::max<std::size_t>(prefill_chunk_, 256));

            rs.seq_arena = std::make_unique<DeviceArena>(plan_.seq_regions.total_bytes);
            rs.ws_arena  = std::make_unique<DeviceArena>(plan_.ws_regions.total_bytes);
            if (r == 0 && plan_.sample_ws_bytes > 0) {
                rs.sample_ws = std::make_unique<WorkspaceArena>(plan_.sample_ws_bytes);
            }
            const DeviceSpan s_span = rs.seq_arena->alloc_bytes(plan_.seq_regions.total_bytes, 256);
            const DeviceSpan w_span = rs.ws_arena->alloc_bytes(plan_.ws_regions.total_bytes, 256);

            const auto& sr = plan_.seq_regions;
            rs.main_kv     = std::make_unique<PagedKVPool>(s_span, sr.main_kv);
            for (int i = 0; i < kNumLocalLogicalLayers; ++i) {
                rs.swa_k[static_cast<std::size_t>(i)] = sr.swa_k[static_cast<std::size_t>(i)].bind(s_span);
                rs.swa_v[static_cast<std::size_t>(i)] = sr.swa_v[static_cast<std::size_t>(i)].bind(s_span);
            }
            rs.sconv_state   = sr.sconv_state.bind(s_span);
            rs.cross_pass_4q = sr.cross_pass_4q.bind(s_span);
            rs.token_counts  = sr.token_counts.bind(s_span);

            rs.round_token_ids    = sr.round_token_ids.bind(s_span);
            rs.round_positions    = sr.round_positions.bind(s_span);
            rs.round_tok_lanes    = sr.round_tok_lanes.bind(s_span);
            rs.round_batch_lanes  = sr.round_batch_lanes.bind(s_span);
            rs.round_ctx_lens     = sr.round_ctx_lens.bind(s_span);
            rs.round_acc_counts   = sr.round_acc_counts.bind(s_span);
            rs.round_anchor_ids   = sr.round_anchor_ids.bind(s_span);
            rs.round_draft_out    = sr.round_draft_out.bind(s_span);
            rs.round_winner_ids   = sr.round_winner_ids.bind(s_span);
            rs.round_local_max_val = sr.round_local_max_val.bind(s_span);
            rs.round_local_max_id = sr.round_local_max_id.bind(s_span);
            rs.round_gather_vals  = sr.round_gather_vals.bind(s_span);
            rs.round_gather_ids   = sr.round_gather_ids.bind(s_span);
            rs.round_sampled_ids  = sr.round_sampled_ids.bind(s_span);
            rs.round_sample_pos   = sr.round_sample_pos.bind(s_span);
            rs.round_sampling_cfg = sr.round_sampling_cfg.bind(s_span);
            rs.round_mtp_src_idx  = sr.round_mtp_src_idx.bind(s_span);
            rs.round_mtp_last_src = sr.round_mtp_last_src.bind(s_span);
            rs.round_mtp_last_dst = sr.round_mtp_last_dst.bind(s_span);
            rs.dec_meta = static_cast<DecodeMetaPacket*>(sr.round_dec_meta.bind(s_span).data);
            rs.res_draft_meta =
                static_cast<ResolveDraftMetaPacket*>(sr.round_res_draft_meta.bind(s_span).data);

            const auto& wr = plan_.ws_regions;
            rs.cur        = wr.cur.bind(w_span);
            rs.prelude    = wr.prelude.bind(w_span);
            rs.ffn_inp    = wr.ffn_inp.bind(w_span);
            for (int i = 0; i < 4; ++i) {
                rs.blocks[static_cast<std::size_t>(i)] = wr.blocks[static_cast<std::size_t>(i)].bind(w_span);
                rs.msgs[static_cast<std::size_t>(i)]   = wr.msgs[static_cast<std::size_t>(i)].bind(w_span);
            }
            rs.bank0         = wr.bank0.bind(w_span);
            rs.bank_out      = wr.bank_out.bind(w_span);
            rs.q_in          = wr.q_in.bind(w_span);
            rs.k_in          = wr.k_in.bind(w_span);
            rs.v_in          = wr.v_in.bind(w_span);
            rs.mlp_in        = wr.mlp_in.bind(w_span);
            rs.attn_out      = wr.attn_out.bind(w_span);
            rs.moe_out       = wr.moe_out.bind(w_span);
            rs.ar_staging    = wr.ar_staging.bind(w_span);
            rs.final_h       = wr.final_h.bind(w_span);
            rs.q_gate_r_sink = wr.q_gate_r_sink.bind(w_span);
            rs.k_buf         = wr.k_buf.bind(w_span);
            rs.v_buf         = wr.v_buf.bind(w_span);
            rs.k_dyn         = wr.k_dyn.bind(w_span);
            rs.v_dyn         = wr.v_dyn.bind(w_span);
            rs.q_clip        = wr.q_clip.bind(w_span);
            rs.rel_bias_f32  = wr.rel_bias_f32.bind(w_span);
            rs.attn_val        = wr.attn_val.bind(w_span);
            rs.split_scratch   = wr.split_scratch.bind(w_span);
            Tensor asd         = wr.attn_split_done.bind(w_span);
            rs.attn_split_done = static_cast<std::int32_t*>(asd.data);
            CUDA_CHECK(cudaMemsetAsync(rs.attn_split_done, 0, asd.bytes(), rs.dev->stream));
            Tensor kd  = wr.kv_done.bind(w_span);
            rs.kv_done = static_cast<std::int32_t*>(kd.data);
            CUDA_CHECK(cudaMemsetAsync(rs.kv_done, 0, kd.bytes(), rs.dev->stream));
            rs.ctrl_z    = wr.ctrl_z.bind(w_span);
            rs.ctrl_h    = wr.ctrl_h.bind(w_span);
            rs.ctrl_gf   = wr.ctrl_gf.bind(w_span);
            Tensor cd    = wr.ctrl_done.bind(w_span);
            rs.ctrl_done = static_cast<std::int32_t*>(cd.data);
            CUDA_CHECK(cudaMemsetAsync(rs.ctrl_done, 0, cd.bytes(), rs.dev->stream));

            rs.moe_router_logits       = wr.moe_router_logits.bind(w_span);
            rs.moe_inter_bf16          = wr.moe_inter_bf16.bind(w_span);
            rs.moe_sc.router_logits    = static_cast<float*>(rs.moe_router_logits.data);
            rs.moe_sc.topk_ids         = static_cast<std::int32_t*>(wr.moe_topk_ids.bind(w_span).data);
            rs.moe_sc.topk_weights     = static_cast<float*>(wr.moe_topk_weights.bind(w_span).data);
            rs.moe_sc.expert_counts    = static_cast<std::int32_t*>(wr.moe_expert_counts.bind(w_span).data);
            rs.moe_sc.expert_offsets   = static_cast<std::int32_t*>(wr.moe_expert_offsets.bind(w_span).data);
            rs.moe_sc.sorted_pairs     = static_cast<std::int32_t*>(wr.moe_sorted_pairs.bind(w_span).data);
            rs.moe_sc.active_experts   = static_cast<std::int32_t*>(wr.moe_active_experts.bind(w_span).data);
            rs.moe_sc.num_active       = static_cast<std::int32_t*>(wr.moe_num_active.bind(w_span).data);
            rs.moe_sc.intermediate_bf16 = rs.moe_inter_bf16.data;
            rs.moe_sc.accum_f32        = static_cast<float*>(wr.moe_accum_f32.bind(w_span).data);
            rs.moe_sc.router_done      = static_cast<std::int32_t*>(wr.moe_router_done.bind(w_span).data);
            CUDA_CHECK(cudaMemsetAsync(rs.moe_sc.router_done, 0, sizeof(std::int32_t), rs.dev->stream));

            rs.logits_shard_f32  = wr.logits_shard_f32.bind(w_span);
            rs.logits_shard_bf16 = wr.logits_shard_bf16.bind(w_span);
            rs.logits_full_bf16  = wr.logits_full_bf16.bind(w_span);
            if (tp_ == 2) {
                rs.fused_tp2_pkt = wr.fused_tp2_pkt.bind(w_span);
                CUDA_CHECK(cudaMemsetAsync(rs.fused_tp2_pkt.data, 0xff,
                                           ops::kInkling2FusedTp2PktPayloadBytes, rs.dev->stream));
                CUDA_CHECK(cudaMemsetAsync(
                    static_cast<std::uint8_t*>(rs.fused_tp2_pkt.data) +
                        ops::kInkling2FusedTp2PktPayloadBytes,
                    0, ops::kInkling2FusedTp2PktEpochBytes, rs.dev->stream));

                rs.argmax_tp2_pkt = wr.argmax_tp2_pkt.bind(w_span);
                CUDA_CHECK(cudaMemsetAsync(rs.argmax_tp2_pkt.data, 0xff,
                                           ops::kInkling2ArgmaxPktPayloadBytes, rs.dev->stream));
                CUDA_CHECK(cudaMemsetAsync(
                    static_cast<std::uint8_t*>(rs.argmax_tp2_pkt.data) +
                        ops::kInkling2ArgmaxPktPayloadBytes,
                    0, ops::kInkling2ArgmaxPktEpochBytes, rs.dev->stream));
            }

            // Build pre-rearranged cross-pass query blocks [4, 2304] per core layer (idx 0..11)
            const std::size_t q_bytes = static_cast<std::size_t>(kHiddenSize) * sizeof(float);
            auto* dst_base            = static_cast<std::byte*>(rs.cross_pass_4q.data);
            const auto* qc_base       = static_cast<const std::byte*>(rs.model->cross_pass_queries.data);
            const auto* qkv_base      = static_cast<const std::byte*>(rs.model->cross_pass_kv_queries.data);
            for (int idx = 0; idx < kCoreLen; ++idx) {
                std::byte* blk = dst_base + static_cast<std::size_t>(idx) * 4 * q_bytes;
                CUDA_CHECK(cudaMemcpyAsync(blk + 0 * q_bytes, qc_base + (2 * idx) * q_bytes,
                                           q_bytes, cudaMemcpyDeviceToDevice, rs.dev->stream));
                CUDA_CHECK(cudaMemcpyAsync(blk + 1 * q_bytes, qkv_base + (2 * idx) * q_bytes,
                                           q_bytes, cudaMemcpyDeviceToDevice, rs.dev->stream));
                CUDA_CHECK(cudaMemcpyAsync(blk + 2 * q_bytes, qkv_base + (2 * idx + 1) * q_bytes,
                                           q_bytes, cudaMemcpyDeviceToDevice, rs.dev->stream));
                CUDA_CHECK(cudaMemcpyAsync(blk + 3 * q_bytes, qc_base + (2 * idx + 1) * q_bytes,
                                           q_bytes, cudaMemcpyDeviceToDevice, rs.dev->stream));
            }

            if (mtp_enabled_) {
                rs.sconv_verify    = sr.sconv_verify.bind(s_span);
                rs.mtp_target_caps = wr.mtp_target_caps.bind(w_span);
                rs.mtp_h           = wr.mtp_h.bind(w_span);
                rs.mtp_norm        = wr.mtp_norm.bind(w_span);
                rs.mtp_kb          = wr.mtp_kb.bind(w_span);
                rs.mtp_vb          = wr.mtp_vb.bind(w_span);
                rs.mtp_attn_out    = wr.mtp_attn_out.bind(w_span);
                rs.mtp_mlp_out     = wr.mtp_mlp_out.bind(w_span);
                rs.mtp_draft_h     = wr.mtp_draft_h.bind(w_span);
                rs.mtp_base_logits = wr.mtp_base_logits.bind(w_span);
                rs.mtp_anchor_emb  = wr.mtp_anchor_emb.bind(w_span);

                if (dspark_enabled_) {
                    rs.mtp_global_kv = std::make_unique<PagedKVPool>(s_span, sr.mtp_global_kv);
                    for (int i = 0; i < 2; ++i) {
                        rs.mtp_swa_k[static_cast<std::size_t>(i)] =
                            sr.mtp_swa_k[static_cast<std::size_t>(i)].bind(s_span);
                        rs.mtp_swa_v[static_cast<std::size_t>(i)] =
                            sr.mtp_swa_v[static_cast<std::size_t>(i)].bind(s_span);
                    }
                    rs.mtp_fold_w = sr.mtp_fold_w.bind(s_span);
                    rs.mtp_fold_b = sr.mtp_fold_b.bind(s_span);
                    rs.mtp_f_rnn  = sr.mtp_f_rnn.bind(s_span);

                    rs.mtp_ctx_h      = wr.mtp_ctx_h.bind(w_span);
                    rs.mtp_kv_ctx     = wr.mtp_kv_ctx.bind(w_span);
                    rs.mtp_qkv        = wr.mtp_qkv.bind(w_span);
                    rs.mtp_q          = wr.mtp_q.bind(w_span);
                    rs.mtp_attn_val   = wr.mtp_attn_val.bind(w_span);
                    rs.mtp_gate_up    = wr.mtp_gate_up.bind(w_span);
                    rs.mtp_mlp_act    = wr.mtp_mlp_act.bind(w_span);
                    rs.mtp_rnn_state  = wr.mtp_rnn_state.bind(w_span);
                    rs.mtp_rnn_z      = wr.mtp_rnn_z.bind(w_span);
                    rs.mtp_rnn_proj   = wr.mtp_rnn_proj.bind(w_span);
                    rs.mtp_rnn_latent = wr.mtp_rnn_latent.bind(w_span);

                    // Precompute folded Markov head on GPU once:
                    // fold_w [256, vocab_rows] = output_head [2304, vocab_rows] @ hidden_out_weight^T
                    // fold_b [vocab_rows]      = output_head [2304, vocab_rows] @ hidden_out_bias
                    Tensor wt_tmp(rs.ar_staging.data, DType::BF16, {kHiddenSize, kMtpMarkovRank});
                    ops::inkling2_bf16_transpose_2d(rs.model->mtp.markov_hidden_out_weight, wt_tmp,
                                                    rs.dev->stream);
                    const Tensor* oh_scales =
                        (rs.model->output_head_scales.data != nullptr) ? &rs.model->output_head_scales
                                                                       : nullptr;
                    if (oh_scales != nullptr) {
                        ops::inkling2_quant8_dequant_matmul_bf16(
                            rs.model->output_head, *oh_scales, wt_tmp, rs.mtp_fold_w, rs.dev->stream);
                    } else {
                        ops::inkling2_bf16_linear(rs.model->output_head, wt_tmp, rs.mtp_fold_w,
                                                  rs.dev->stream);
                    }
                    Tensor b_in(rs.model->mtp.markov_hidden_out_bias.data, DType::BF16,
                                {kHiddenSize, 1});
                    Tensor b_out(rs.mtp_fold_b.data, DType::FP32, {rs.model->vocab_rows, 1});
                    ops::inkling2_bf16_linear(b_in, rs.model->output_head, b_out, rs.dev->stream,
                                              nullptr, nullptr, oh_scales);
                } else if (dflash_enabled_) {
                    for (int i = 0; i < kDFlashNumLayers; ++i) {
                        rs.dflash_swa_k[static_cast<std::size_t>(i)] =
                            sr.dflash_swa_k[static_cast<std::size_t>(i)].bind(s_span);
                        rs.dflash_swa_v[static_cast<std::size_t>(i)] =
                            sr.dflash_swa_v[static_cast<std::size_t>(i)].bind(s_span);
                    }
                    rs.dflash_mask_embed = sr.dflash_mask_embed.bind(s_span);

                    rs.dflash_flat_caps    = wr.dflash_flat_caps.bind(w_span);
                    rs.dflash_ctx_h        = wr.dflash_ctx_h.bind(w_span);
                    rs.dflash_kv_ctx       = wr.dflash_kv_ctx.bind(w_span);
                    rs.dflash_conv_dyn     = wr.dflash_conv_dyn.bind(w_span);
                    rs.dflash_conv_in      = wr.dflash_conv_in.bind(w_span);
                    rs.dflash_q_raw        = wr.dflash_q_raw.bind(w_span);
                    rs.dflash_kv_raw       = wr.dflash_kv_raw.bind(w_span);
                    rs.dflash_q            = wr.dflash_q.bind(w_span);
                    rs.dflash_attn_val     = wr.dflash_attn_val.bind(w_span);
                    rs.dflash_gate_up      = wr.dflash_gate_up.bind(w_span);
                    rs.dflash_mlp_act      = wr.dflash_mlp_act.bind(w_span);
                    rs.dflash_sel_gate     = wr.dflash_sel_gate.bind(w_span);
                    rs.dflash_topk_partial = wr.dflash_topk_partial.bind(w_span);
                    rs.dflash_topk_local   = wr.dflash_topk_local.bind(w_span);
                    rs.dflash_topk_global  = wr.dflash_topk_global.bind(w_span);
                    if (tp_ == 2) {
                        rs.dflash_topk_gather = wr.dflash_topk_gather.bind(w_span);
                        rs.dflash_topk_pkt    = wr.dflash_topk_pkt.bind(w_span);
                        CUDA_CHECK(cudaMemsetAsync(rs.dflash_topk_pkt.data, 0xff,
                                                   ops::kInkling2DFlashTopkPktPayloadBytes,
                                                   rs.dev->stream));
                        CUDA_CHECK(cudaMemsetAsync(
                            static_cast<std::uint8_t*>(rs.dflash_topk_pkt.data) +
                                ops::kInkling2DFlashTopkPktPayloadBytes,
                            0, ops::kInkling2DFlashTopkPktEpochBytes, rs.dev->stream));
                    }
                }
            }
            rs.dev->synchronize();
        }
        if (dflash_enabled_) {
            // Precompute exact target mask token embedding once on all ranks:
            // dflash_mask_embed = embed_norm(embed_tokens(kDFlashMaskTokenId=200056)).
            const std::int32_t h_mask_id = kDFlashMaskTokenId;
            std::array<Tensor, 2> mask_pair{}, ar_1_pair{};
            for (int r = 0; r < tp_; ++r) {
                auto& rs = ranks_[static_cast<std::size_t>(r)];
                CUDA_CHECK(cudaSetDevice(rs.dev->device));
                CUDA_CHECK(cudaMemcpyAsync(rs.round_anchor_ids.data, &h_mask_id,
                                           sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                           rs.dev->stream));
                Tensor mid(rs.round_anchor_ids.data, DType::I32, {1});
                mask_pair[r] = Tensor(rs.dflash_mask_embed.data, DType::BF16, {kHiddenSize, 1});
                ar_1_pair[r] = Tensor(rs.ar_staging.data, DType::BF16, {kHiddenSize, 1});
                ops::inkling2_embed_gather_shard(mid, rs.model->embed, rs.model->vocab_off,
                                                 rs.model->vocab_rows, mask_pair[r], rs.dev->stream);
            }
            allreduce_bf16(mask_pair, ar_1_pair);
            for (int r = 0; r < tp_; ++r) {
                auto& rs = ranks_[static_cast<std::size_t>(r)];
                CUDA_CHECK(cudaSetDevice(rs.dev->device));
                ops::inkling2_rmsnorm(mask_pair[r], &rs.model->embed_norm, mask_pair[r],
                                      kRmsNormEps, rs.dev->stream);
                rs.dev->synchronize();
            }
        } else if (tp_ == 2) {
            // Eagerly warm up the ninfer_ops collective module on both ranks during Program init
            // so the first prefill chunk pays zero CUDA 12 lazy module loading latency.
            std::array<Tensor, 2> cur_1_pair{}, ar_1_pair{};
            for (int r = 0; r < tp_; ++r) {
                auto& rs = ranks_[static_cast<std::size_t>(r)];
                CUDA_CHECK(cudaSetDevice(rs.dev->device));
                cur_1_pair[r] = Tensor(rs.cur.data, DType::BF16, {kHiddenSize, 1});
                ar_1_pair[r]  = Tensor(rs.ar_staging.data, DType::BF16, {kHiddenSize, 1});
                CUDA_CHECK(cudaMemsetAsync(cur_1_pair[r].data, 0, cur_1_pair[r].bytes(),
                                           rs.dev->stream));
            }
            allreduce_bf16(cur_1_pair, ar_1_pair);
            for (int r = 0; r < tp_; ++r) {
                CUDA_CHECK(cudaSetDevice(ranks_[static_cast<std::size_t>(r)].dev->device));
                ranks_[static_cast<std::size_t>(r)].dev->synchronize();
            }
        }
        if (tp_ == 2 && peer_events_.has_value() && peer_events_->packet_storage(0) != nullptr) {
            can_fuse_t1_oproj_ar_sconv_ =
                ops::inkling2_can_fuse_tp2_ar_sconv_t1_oproj(ranks_[0].dev->device) &&
                ops::inkling2_can_fuse_tp2_ar_sconv_t1_oproj(ranks_[1].dev->device);
            can_fuse_small_t_oproj_ar_sconv_ =
                ops::inkling2_can_fuse_tp2_ar_sconv_small_t_oproj(ranks_[0].dev->device) &&
                ops::inkling2_can_fuse_tp2_ar_sconv_small_t_oproj(ranks_[1].dev->device);
            can_fuse_t1_moe_ar_sconv_ =
                ops::inkling2_can_fuse_tp2_ar_sconv_t1_moe(ranks_[0].dev->device) &&
                ops::inkling2_can_fuse_tp2_ar_sconv_t1_moe(ranks_[1].dev->device);
            can_fuse_small_t_moe_ar_sconv_ =
                ops::inkling2_can_fuse_tp2_ar_sconv_small_t_moe(ranks_[0].dev->device) &&
                ops::inkling2_can_fuse_tp2_ar_sconv_small_t_moe(ranks_[1].dev->device);
            if (peer_events_->direct_peer_access()) {
                can_packet_argmax_   = true;
                can_split_tp2_graph_ = use_cuda_graph_;
            }
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));
        CUDA_CHECK(cudaHostAlloc(&pinned_io_, sizeof(PinnedRoundIO), cudaHostAllocDefault));
    }

    ~ProgramImpl() noexcept {
        for (int r = tp_ - 1; r >= 0; --r) {
            try {
                ranks_[static_cast<std::size_t>(r)].dev->synchronize();
            } catch (...) {}
        }
        if (pinned_io_ != nullptr) {
            (void)cudaFreeHost(pinned_io_);
            pinned_io_ = nullptr;
        }
    }

    // ---- Admission / Request Planning ----
    runtime::AdmissionResources admission_capacity() const noexcept {
        return runtime::AdmissionResources{
            .active_lanes     = max_concurrency_,
            .main_kv_pages    = ranks_[0].main_kv->page_group_count(),
            .backend_kv_pages = 0,
        };
    }

    RequestBasePlan plan_request_base(const PreparedPrompt& prompt,
                                      const runtime::ResolvedExecutionOptions& options) {
        const auto& data = PreparedPromptAccess::view(prompt);
        const auto prompt_tokens = static_cast<std::uint32_t>(data.token_ids.size());
        if (prompt_tokens == 0 || prompt_tokens >= max_context_) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "prompt length exceeds inkling2-mini max_context");
        }
        const std::uint32_t remaining = max_context_ - prompt_tokens;
        const bool user_limited =
            options.requested_output_tokens != 0 && options.requested_output_tokens <= remaining;
        const std::uint32_t effective_out =
            user_limited ? options.requested_output_tokens : remaining;
        const FinishReason limit_reason =
            user_limited ? FinishReason::OutputLimit : FinishReason::ContextCapacity;

        const std::uint32_t spec_headroom = mtp_enabled_ ? draft_tokens_ : 0U;
        const std::uint32_t total_tokens =
            std::min(max_context_, prompt_tokens + effective_out + spec_headroom);
        const std::uint32_t needed_pages = pages_for_tokens(total_tokens);
        const std::uint32_t chunks =
            (prompt_tokens + prefill_chunk_ - 1) / prefill_chunk_;

        auto impl     = std::make_unique<RequestBasePlanImpl>();
        impl->options = options;
        impl->summary = runtime::RequestPlanSummary{
            .prompt_tokens           = prompt_tokens,
            .reusable_prompt_tokens  = 0,
            .requested_output_tokens = options.requested_output_tokens,
            .effective_output_tokens = effective_out,
            .effective_limit_reason  = limit_reason,
            .transient_bytes         = 0,
            .transient_alignment     = 1,
            .admission =
                runtime::AdmissionResources{
                    .active_lanes     = 1,
                    .main_kv_pages    = needed_pages,
                    .backend_kv_pages = 0,
                },
            .service_work_quanta = static_cast<std::uint64_t>(chunks) +
                                   static_cast<std::uint64_t>(effective_out > 0 ? effective_out - 1 : 0),
        };
        return RequestBasePlan(std::move(impl));
    }

    RequestPlan plan_request_for_lane(std::uint32_t lane, const PreparedPrompt& /*prompt*/,
                                      const RequestBasePlan& base) {
        auto impl         = std::make_unique<RequestPlanImpl>();
        impl->summary     = base.impl_->summary;
        impl->options     = base.impl_->options;
        impl->target_lane = lane;
        return RequestPlan(std::move(impl));
    }

    bool can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const noexcept {
        if (lane >= max_concurrency_ || lanes_[lane].active) { return false; }
        const std::uint32_t pages = plan.impl_->summary.admission.main_kv_pages;
        for (int r = 0; r < tp_; ++r) {
            if (!ranks_[static_cast<std::size_t>(r)].main_kv->can_reserve(pages)) { return false; }
            if (dspark_enabled_ &&
                !ranks_[static_cast<std::size_t>(r)].mtp_global_kv->can_reserve(pages)) {
                return false;
            }
        }
        return true;
    }

    bool can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                const RequestPlan& plan) const noexcept {
        return can_admit_lane(lane, plan);
    }

    // ---- Prefill ----
    runtime::PrefillStepResult start_prefill_lane(std::uint32_t lane, PreparedPrompt&& prompt,
                                                  RequestPlan&& plan,
                                                  runtime::TransientRegion /*transient*/) {
        flush_in_flight_draft(lanes_[0]);
        auto& st = lanes_[lane];
        clear_lane(lane);
        st.active            = true;
        st.prefilling        = true;
        st.prompt_tokens     = PreparedPromptAccess::take(std::move(prompt)).token_ids;
        st.options           = plan.impl_->options;
        st.reserved_pages    = plan.impl_->summary.admission.main_kv_pages;
        st.prefill_cursor    = 0;
        st.seq_len           = 0;
        st.timings           = {};
        st.spec_stats        = {};
        st.spec_stats.backend      = mtp_enabled_ ? plan_.spec.spec_backend : SpeculativeBackend::None;
        st.spec_stats.enabled      = mtp_enabled_;
        st.spec_stats.draft_window = mtp_enabled_ ? draft_tokens_ : 0;
        if (mtp_enabled_) {
            st.spec_stats.accepted_per_position.assign(draft_tokens_, 0);
            st.ngram.reset();
            st.ngram.push_tokens(st.prompt_tokens);
            st.adaptive.reset(static_cast<int>(draft_tokens_), dflash_enabled_);
            st.active_draft_len     = 0;
            st.draft_from_ngram     = false;
            st.last_ngram_match_len = 0;
            st.prev_resolve_ms      = 0.0f;
            st.prev_resolve_cold    = false;
        }

        // Reserve & bind Paged KV allocations on every rank, zero sconv states & token counts
        for (int r = 0; r < tp_; ++r) {
            auto& rs = ranks_[static_cast<std::size_t>(r)];
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            st.kv_alloc[static_cast<std::size_t>(r)] = rs.main_kv->reserve(st.reserved_pages);
            st.kv_alloc[static_cast<std::size_t>(r)].bind_row(static_cast<std::int32_t>(lane),
                                                              rs.dev->stream);
            if (dspark_enabled_) {
                st.mtp_kv_alloc[static_cast<std::size_t>(r)] =
                    rs.mtp_global_kv->reserve(st.reserved_pages);
                st.mtp_kv_alloc[static_cast<std::size_t>(r)].bind_row(
                    static_cast<std::int32_t>(lane), rs.dev->stream);
            }
            const std::size_t lane_bytes = plan_.seq_regions.lane_sconv_floats * sizeof(float);
            CUDA_CHECK(cudaMemsetAsync(
                static_cast<std::byte*>(rs.sconv_state.data) + lane * lane_bytes, 0, lane_bytes,
                rs.dev->stream));
            CUDA_CHECK(cudaMemsetAsync(
                static_cast<std::int32_t*>(rs.token_counts.data) +
                    static_cast<std::size_t>(lane) * kUnpaddedVocab,
                0, static_cast<std::size_t>(kUnpaddedVocab) * sizeof(std::int32_t), rs.dev->stream));
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));
        return run_prefill_chunk(lane);
    }

    runtime::PrefillStepResult advance_prefill_lane(std::uint32_t lane) {
        if (!lanes_[lane].active || !lanes_[lane].prefilling) {
            throw std::logic_error("inkling2 advance_prefill_lane: lane not prefilling");
        }
        return run_prefill_chunk(lane);
    }

    void resolve_prefill_lane(std::uint32_t lane, bool terminal) {
        auto& st = lanes_[lane];
        if (!st.active) { throw std::logic_error("inkling2 resolve_prefill_lane: lane inactive"); }
        if (terminal) {
            clear_lane(lane);
            return;
        }
        // If DSpark is enabled and request is greedy, draft the initial block anchored at first_token
        // (preferring an exact n-gram match from the prompt when profitable to skip the drafter).
        if (mtp_enabled_ && st.options.sampling.temperature <= 0.0f) {
            const int max_allowed =
                (max_context_ > st.seq_len + 1)
                    ? std::min<int>(static_cast<int>(draft_tokens_),
                                    static_cast<int>(max_context_ - st.seq_len - 1))
                    : 0;
            if (max_allowed >= 1) {
                std::array<TokenId, 7> tmp_drafts{};
                const auto ng =
                    st.ngram.lookup(max_allowed, st.adaptive.min_ngram_len(), tmp_drafts.data());
                const auto dec = st.adaptive.decide_next(ng, max_allowed,
                                                         /*allow_fallback_to_normal=*/false);
                if (dec.use_ngram && dec.draft_len >= 1) {
                    for (int k = 0; k < dec.draft_len; ++k) {
                        st.draft_tokens[static_cast<std::size_t>(k)] =
                            tmp_drafts[static_cast<std::size_t>(k)];
                    }
                    st.active_draft_len     = dec.draft_len;
                    st.draft_from_ngram     = true;
                    st.last_ngram_match_len = ng.match_len;
                    st.has_draft            = true;
                } else if (dec.draft_len >= 1) {
                    const std::uint32_t single_lane = lane;
                    run_dspark_draft_batch(std::span<const std::uint32_t>(&single_lane, 1),
                                           dec.draft_len);
                    st.active_draft_len     = dec.draft_len;
                    st.draft_from_ngram     = false;
                    st.last_ngram_match_len = 0;
                    st.has_draft            = true;
                }
            }
        }
    }

    // ---- Batched Decode (Normal + DSpark Speculative) ----
    runtime::BatchedGeneratedRound decode_batch(std::span<const std::uint32_t> lanes,
                                                std::span<const runtime::RoundBudget> budgets) {
        const auto t0 = Clock::now();
        const int B   = static_cast<int>(lanes.size());
        if (B <= 0 || B > static_cast<int>(max_concurrency_)) {
            throw std::invalid_argument("inkling2 decode_batch: invalid batch size");
        }

        // Determine if entire batch qualifies for speculative verification (DSpark or n-gram)
        bool all_greedy            = true;
        bool can_spec              = mtp_enabled_;
        int batch_d                = static_cast<int>(draft_tokens_);
        std::uint32_t max_seq_len  = 0;
        for (int b = 0; b < B; ++b) {
            const auto& st = lanes_[lanes[static_cast<std::size_t>(b)]];
            if (!st.active || st.prefilling) {
                throw std::logic_error("inkling2 decode_batch: lane not decode-ready");
            }
            max_seq_len = std::max(max_seq_len, st.seq_len);
            if (st.options.sampling.temperature > 0.0f) {
                all_greedy = false;
                can_spec   = false;
            }
            const int avail_ctx = (max_context_ > st.seq_len + 1)
                                      ? static_cast<int>(max_context_ - st.seq_len - 1)
                                      : 0;
            if (!st.has_draft || st.active_draft_len < 1 ||
                budgets[static_cast<std::size_t>(b)].generated_tokens_remaining < 2 ||
                avail_ctx < 1) {
                can_spec = false;
            } else {
                batch_d = std::min(batch_d, std::min(st.active_draft_len, avail_ctx));
            }
        }
        if (batch_d < 1) { can_spec = false; }
        const int ctx_bucket = (max_seq_len >= kLongAttnCtxThreshold) ? 1 : 0;

        pending_lanes_.assign(lanes.begin(), lanes.end());
        pending_was_spec_ = can_spec;
        pending_spec_d_   = can_spec ? batch_d : 0;
        pending_emitted_counts_.assign(static_cast<std::size_t>(B), 1);
        pending_acc_drafts_.assign(static_cast<std::size_t>(B), 0);

        if (can_spec) {
            const int D_cur = batch_d;
            const int V     = D_cur + 1; // verify_len in [2..8]
            pending_tokens_.assign(static_cast<std::size_t>(B * V), 0);

            auto& vslot = verify_graphs_[static_cast<std::size_t>(ctx_bucket)]
                                        [static_cast<std::size_t>(B - 1)]
                                        [static_cast<std::size_t>(D_cur - 1)];
            const bool cold_verify = use_cuda_graph_ && !vslot.captured;

            // Fast zero-sync pipelined path for B == 1, lane 0:
            //   - If draft_in_flight: resolve_draft_graphs_[D_cur-1][acc-1] already wrote
            //     token_ids[1..D_cur] into rs.dec_meta->token_ids[1..D_cur] on BOTH ranks.
            //   - If resolve_in_flight (n-gram hit): resolve_only_graphs_[acc-1] is running
            //     asynchronously on the same streams; enqueue full dec_meta H2D + verify behind it!
            const bool pipelined_b1 =
                (B == 1 && lanes[0] == 0 && lanes_[0].draft_in_flight && vslot.captured);
            const bool pipelined_resolve_only =
                (!pipelined_b1 && B == 1 && lanes[0] == 0 && lanes_[0].resolve_in_flight &&
                 !lanes_[0].draft_in_flight && vslot.captured);
            if (pipelined_resolve_only) {
                lanes_[0].resolve_in_flight = false;
            } else if (!pipelined_b1) {
                flush_in_flight_draft(lanes_[0]);
            }

            // Ensure KV pages materialized for [seq_len .. seq_len + V) on every rank
            auto& dm            = pinned_io_->dec_meta;
            auto* h_ids         = dm.token_ids;
            auto* h_pos         = dm.positions;
            auto* h_tok_lanes   = dm.tok_lanes;
            auto* h_batch_lanes = dm.batch_lanes;

            for (int b = 0; b < B; ++b) {
                const std::uint32_t l = lanes[static_cast<std::size_t>(b)];
                auto& st              = lanes_[l];
                h_batch_lanes[b]      = static_cast<std::int32_t>(l);
                h_ids[b * V + 0]      = st.last_token;
                if (!pipelined_b1) {
                    for (int d = 0; d < D_cur; ++d) {
                        h_ids[b * V + 1 + d] = st.draft_tokens[static_cast<std::size_t>(d)];
                    }
                }
                for (int v = 0; v < V; ++v) {
                    h_pos[b * V + v]       = static_cast<std::int32_t>(st.seq_len) + v;
                    h_tok_lanes[b * V + v] = static_cast<std::int32_t>(l);
                }
                for (int r = 0; r < tp_; ++r) {
                    auto& rs = ranks_[static_cast<std::size_t>(r)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    ensure_kv_tokens(st.kv_alloc[static_cast<std::size_t>(r)],
                                     st.seq_len + static_cast<std::uint32_t>(V), rs.dev->stream);
                }
            }

            const std::size_t bv_bytes = static_cast<std::size_t>(B * V) * sizeof(std::int32_t);
            const std::size_t h2d_bytes =
                pipelined_b1 ? (offsetof(DecodeMetaPacket, token_ids) + sizeof(std::int32_t))
                             : sizeof(DecodeMetaPacket);
            for (int r = 0; r < tp_; ++r) {
                auto& rs = ranks_[static_cast<std::size_t>(r)];
                CUDA_CHECK(cudaSetDevice(rs.dev->device));
                CUDA_CHECK(cudaMemcpyAsync(rs.dec_meta, &dm, h2d_bytes, cudaMemcpyHostToDevice,
                                           rs.dev->stream));
            }
            CUDA_CHECK(cudaSetDevice(ec_.primary().device));

            // Run target verify forward (captured CUDA Graph per (ctx_bucket, B, D_cur)!)
            run_verify_step_maybe_graph(B, D_cur, ctx_bucket);

            // Download B * V predicted target tokens from rank 0 into pinned buffer
            auto* target_preds = pinned_io_->dec_out;
            CUDA_CHECK(cudaMemcpyAsync(target_preds, ranks_[0].round_winner_ids.data, bv_bytes,
                                       cudaMemcpyDeviceToHost, ranks_[0].dev->stream));
            ranks_[0].dev->synchronize();
            if (!use_cuda_graph_ && tp_ == 2) { ranks_[1].dev->synchronize(); }

            if (pipelined_b1) {
                auto& st             = lanes_[0];
                const auto* h_drafts = pinned_io_->draft_out;
                for (int d = 0; d < D_cur; ++d) {
                    st.draft_tokens[static_cast<std::size_t>(d)] = h_drafts[d];
                }
                st.draft_in_flight = false;
            }

            // Verify drafts against target greedy predictions
            for (int b = 0; b < B; ++b) {
                const std::uint32_t l = lanes[static_cast<std::size_t>(b)];
                auto& st              = lanes_[l];
                const int max_emit =
                    std::min<int>(V, static_cast<int>(budgets[static_cast<std::size_t>(b)]
                                                          .generated_tokens_remaining));
                int acc = 0;
                for (int d = 0; d < D_cur && (acc + 1) < max_emit; ++d) {
                    const TokenId pred = target_preds[b * V + d];
                    if (pred == st.draft_tokens[static_cast<std::size_t>(d)]) {
                        pending_tokens_[static_cast<std::size_t>(b * V + acc)] = pred;
                        ++acc;
                        ++st.spec_stats.accepted_per_position[static_cast<std::size_t>(d)];
                    } else {
                        break;
                    }
                }
                // Bonus / correction token at index `acc`
                pending_tokens_[static_cast<std::size_t>(b * V + acc)] = target_preds[b * V + acc];
                const int emitted = acc + 1;
                pending_emitted_counts_[static_cast<std::size_t>(b)] = emitted;
                pending_acc_drafts_[static_cast<std::size_t>(b)]     = acc;
                ++st.spec_stats.rounds;
                st.spec_stats.drafted_tokens += static_cast<std::uint64_t>(D_cur);
                st.spec_stats.accepted_tokens += static_cast<std::uint64_t>(acc);
                if (st.draft_from_ngram) {
                    ++st.spec_stats.ngram_rounds;
                    st.spec_stats.ngram_drafted_tokens += static_cast<std::uint64_t>(D_cur);
                    st.spec_stats.ngram_accepted_tokens += static_cast<std::uint64_t>(acc);
                }
            }

            const double dt       = std::chrono::duration<double>(Clock::now() - t0).count();
            pending_decode_ms_    = static_cast<float>(dt * 1000.0);
            pending_decode_cold_  = cold_verify;
            for (const std::uint32_t l : lanes) { lanes_[l].timings.decode_seconds += dt; }

            return runtime::BatchedGeneratedRound{
                .tokens     = std::span<const TokenId>(pending_tokens_.data(), pending_tokens_.size()),
                .row_counts = std::span<const std::int32_t>(pending_emitted_counts_.data(),
                                                            pending_emitted_counts_.size()),
                .row_stride = static_cast<std::uint32_t>(V),
            };
        }

        // ---- Ordinary 1-token batched decode ----
        const bool can_pipeline_normal_b1 =
            (B == 1 && lanes[0] == 0 && lanes_[0].resolve_in_flight &&
             !lanes_[0].draft_in_flight && all_greedy && !logits_capture_enabled_ &&
             decode_graphs_[static_cast<std::size_t>(ctx_bucket)][0].captured);
        if (can_pipeline_normal_b1) {
            lanes_[0].resolve_in_flight = false;
        } else {
            flush_in_flight_draft(lanes_[0]);
        }
        const bool cold_decode =
            use_cuda_graph_ && all_greedy && !logits_capture_enabled_ &&
            !decode_graphs_[static_cast<std::size_t>(ctx_bucket)][static_cast<std::size_t>(B - 1)].captured;
        pending_tokens_.assign(static_cast<std::size_t>(B), 0);
        auto& dm            = pinned_io_->dec_meta;
        auto* h_ids         = dm.token_ids;
        auto* h_pos         = dm.positions;
        auto* h_tok_lanes   = dm.tok_lanes;
        auto* h_batch_lanes = dm.batch_lanes;

        for (int b = 0; b < B; ++b) {
            const std::uint32_t l = lanes[static_cast<std::size_t>(b)];
            auto& st              = lanes_[l];
            if (mtp_enabled_) { ++st.spec_stats.fallback_steps; }
            h_ids[b]         = st.last_token;
            h_pos[b]         = static_cast<std::int32_t>(st.seq_len);
            h_tok_lanes[b]   = static_cast<std::int32_t>(l);
            h_batch_lanes[b] = static_cast<std::int32_t>(l);
            for (int r = 0; r < tp_; ++r) {
                auto& rs = ranks_[static_cast<std::size_t>(r)];
                CUDA_CHECK(cudaSetDevice(rs.dev->device));
                ensure_kv_tokens(st.kv_alloc[static_cast<std::size_t>(r)], st.seq_len + 1,
                                 rs.dev->stream);
            }
        }

        const std::size_t b_bytes = static_cast<std::size_t>(B) * sizeof(std::int32_t);
        for (int r = 0; r < tp_; ++r) {
            auto& rs = ranks_[static_cast<std::size_t>(r)];
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            CUDA_CHECK(cudaMemcpyAsync(rs.dec_meta, &dm, sizeof(DecodeMetaPacket),
                                       cudaMemcpyHostToDevice, rs.dev->stream));
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));

        if (all_greedy && !logits_capture_enabled_) {
            run_decode_greedy_maybe_graph(B, ctx_bucket);
            CUDA_CHECK(cudaMemcpyAsync(pinned_io_->dec_out, ranks_[0].round_winner_ids.data, b_bytes,
                                       cudaMemcpyDeviceToHost, ranks_[0].dev->stream));
            ranks_[0].dev->synchronize();
            if (!use_cuda_graph_ && tp_ == 2) { ranks_[1].dev->synchronize(); }
            for (int b = 0; b < B; ++b) {
                pending_tokens_[static_cast<std::size_t>(b)] = pinned_io_->dec_out[b];
            }
        } else {
            // Graph-captured forward + direct BF16 unembed + gather, then rank-0 stochastic sample!
            run_decode_logits_maybe_graph(B, ctx_bucket);
            sample_from_gathered_logits(lanes, ops::kSamplePurposeDecode, pending_tokens_);
            if (!use_cuda_graph_ && tp_ == 2) { ranks_[1].dev->synchronize(); }
        }

        const double dt      = std::chrono::duration<double>(Clock::now() - t0).count();
        pending_decode_ms_   = static_cast<float>(dt * 1000.0);
        pending_decode_cold_ = cold_decode;
        for (const std::uint32_t l : lanes) { lanes_[l].timings.decode_seconds += dt; }

        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(pending_tokens_.data(), pending_tokens_.size()),
            .row_counts = {},
            .row_stride = 1,
        };
    }

    void resolve_pending_batch(std::span<const std::uint32_t> lanes,
                               std::span<const std::uint32_t> accepted_tokens,
                               std::span<const std::uint8_t> terminal,
                               std::span<const std::uint8_t> cancelled) {
        const auto t0 = Clock::now();
        const int B   = static_cast<int>(lanes.size());
        const int V   = pending_was_spec_ ? (pending_spec_d_ + 1) : 1;

        if (pending_was_spec_) {
            // Fast path for B == 1 continuing on lane 0 with CUDA Graphs:
            //   - Hybrid n-gram hit OR adaptive fallback to Normal (D=0): run 4-kernel
            //     resolve_only_graphs_[acc-1] (~35 us, ZERO DSpark drafter, async!).
            //   - DSpark draft (adaptive D_next in [1..draft_tokens_]): run fused
            //     resolve_draft_graphs_[D_next-1][acc-1] with zero-sync pipelining!
            if (B == 1 && use_cuda_graph_ && cancelled[0] == 0 && terminal[0] == 0 &&
                lanes[0] == 0) {
                const int acc = static_cast<int>(accepted_tokens[0]);
                if (acc >= 1 && acc <= kMtpMaxBlockSize) {
                    auto& st = lanes_[0];
                    const std::uint32_t old_seq = st.seq_len;
                    const std::uint32_t new_seq = old_seq + static_cast<std::uint32_t>(acc);
                    const TokenId new_last      = pending_tokens_[static_cast<std::size_t>(acc - 1)];

                    for (int i = 0; i < acc; ++i) {
                        st.ngram.push_token(pending_tokens_[static_cast<std::size_t>(i)]);
                    }
                    const float round_ms = st.prev_resolve_ms + pending_decode_ms_;
                    const bool valid_t   = !(st.prev_resolve_cold || pending_decode_cold_);
                    const int d_acc      = std::min(pending_acc_drafts_[0], acc - 1);
                    if (st.draft_from_ngram) {
                        st.adaptive.observe_ngram(st.last_ngram_match_len, pending_spec_d_, d_acc,
                                                  round_ms, valid_t);
                    } else {
                        st.adaptive.observe_dspark(pending_spec_d_, d_acc, round_ms, valid_t);
                    }

                    const int max_allowed =
                        (max_context_ > new_seq + 1)
                            ? std::min<int>(static_cast<int>(draft_tokens_),
                                            static_cast<int>(max_context_ - new_seq - 1))
                            : 0;
                    std::array<TokenId, 7> tmp_drafts{};
                    const auto ng =
                        st.ngram.lookup(max_allowed, st.adaptive.min_ngram_len(), tmp_drafts.data());
                    const auto dec = st.adaptive.decide_next(ng, max_allowed,
                                                             /*allow_fallback_to_normal=*/true);

                    auto& rm        = pinned_io_->res_draft_meta;
                    rm.commit_lane  = 0;
                    rm.commit_acc   = acc;
                    for (int i = 0; i < acc; ++i) {
                        rm.ctx_src_idx[i]   = i;
                        rm.ctx_pos[i]       = static_cast<std::int32_t>(old_seq) + i;
                        rm.ctx_tok_lanes[i] = 0;
                    }
                    rm.ctx_last_src  = acc - 1;
                    rm.ctx_last_dst  = 0;
                    rm.draft_anchor  = new_last;
                    rm.draft_lane    = 0;
                    rm.draft_ctx_len = static_cast<std::int32_t>(new_seq);
                    const int blk_next = (!dec.use_ngram && dec.draft_len >= 1) ? (dec.draft_len + 1) : 1;
                    for (int s_i = 0; s_i < blk_next; ++s_i) {
                        rm.draft_blk_pos[s_i] = static_cast<std::int32_t>(new_seq) + s_i;
                    }

                    for (int r = 0; r < tp_; ++r) {
                        auto& rs = ranks_[static_cast<std::size_t>(r)];
                        CUDA_CHECK(cudaSetDevice(rs.dev->device));
                        if (dspark_enabled_) {
                            ensure_kv_tokens(st.mtp_kv_alloc[static_cast<std::size_t>(r)], new_seq,
                                             rs.dev->stream);
                        }
                        CUDA_CHECK(cudaMemcpyAsync(rs.res_draft_meta, &rm,
                                                   sizeof(ResolveDraftMetaPacket),
                                                   cudaMemcpyHostToDevice, rs.dev->stream));
                    }
                    CUDA_CHECK(cudaSetDevice(ec_.primary().device));

                    st.seq_len           = new_seq;
                    st.last_token        = new_last;
                    st.has_draft         = false;
                    st.draft_in_flight   = false;
                    st.resolve_in_flight = false;

                    if (dec.use_ngram && dec.draft_len >= 1) {
                        for (int k = 0; k < dec.draft_len; ++k) {
                            st.draft_tokens[static_cast<std::size_t>(k)] =
                                tmp_drafts[static_cast<std::size_t>(k)];
                        }
                        st.active_draft_len     = dec.draft_len;
                        st.draft_from_ngram     = true;
                        st.last_ngram_match_len = ng.match_len;
                        st.has_draft            = true;

                        auto& rslot             = resolve_only_graphs_[static_cast<std::size_t>(acc - 1)];
                        const bool was_captured = rslot.captured;
                        run_graph_or_eager(rslot, [&] { run_resolve_only_b1_body(acc); },
                                           /*allow_split=*/true);
                        st.resolve_in_flight = true;
                        st.prev_resolve_cold = !was_captured;
                    } else if (dec.draft_len == 0) {
                        st.active_draft_len     = 0;
                        st.draft_from_ngram     = false;
                        st.last_ngram_match_len = 0;

                        auto& rslot             = resolve_only_graphs_[static_cast<std::size_t>(acc - 1)];
                        const bool was_captured = rslot.captured;
                        run_graph_or_eager(rslot, [&] { run_resolve_only_b1_body(acc); },
                                           /*allow_split=*/true);
                        st.resolve_in_flight = true;
                        st.prev_resolve_cold = !was_captured;
                    } else {
                        const int d_next        = dec.draft_len;
                        st.active_draft_len     = d_next;
                        st.draft_from_ngram     = false;
                        st.last_ngram_match_len = 0;

                        auto& slot = resolve_draft_graphs_[static_cast<std::size_t>(d_next - 1)]
                                                          [static_cast<std::size_t>(acc - 1)];
                        const bool was_captured = slot.captured;
                        run_graph_or_eager(slot, [&] { run_resolve_and_draft_b1_body(acc, d_next); },
                                           /*allow_split=*/true);

                        auto* h_drafts = pinned_io_->draft_out;
                        CUDA_CHECK(cudaMemcpyAsync(
                            h_drafts, ranks_[0].dec_meta->token_ids + 1,
                            static_cast<std::size_t>(d_next) * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, ranks_[0].dev->stream));
                        const int next_ctx_bucket = (new_seq >= kLongAttnCtxThreshold) ? 1 : 0;
                        auto& vslot = verify_graphs_[static_cast<std::size_t>(next_ctx_bucket)][0]
                                                    [static_cast<std::size_t>(d_next - 1)];
                        if (was_captured && vslot.captured) {
                            st.has_draft       = true;
                            st.draft_in_flight = true;
                        } else {
                            ranks_[0].dev->synchronize();
                            for (int step = 0; step < d_next; ++step) {
                                st.draft_tokens[static_cast<std::size_t>(step)] = h_drafts[step];
                            }
                            st.has_draft = true;
                        }
                        st.prev_resolve_cold = !was_captured;
                    }

                    const double dt    = std::chrono::duration<double>(Clock::now() - t0).count();
                    st.prev_resolve_ms = static_cast<float>(dt * 1000.0);
                    st.timings.decode_seconds += dt;
                    return;
                }
            }

            // 1. Commit SConv verify states for all B lanes in ONE launch per rank!
            auto* h_batch_lanes = pinned_io_->commit_lanes;
            auto* h_acc         = pinned_io_->commit_acc;
            for (int b = 0; b < B; ++b) {
                h_batch_lanes[b] = static_cast<std::int32_t>(lanes[static_cast<std::size_t>(b)]);
                h_acc[b] = (cancelled[static_cast<std::size_t>(b)] != 0 ||
                            terminal[static_cast<std::size_t>(b)] != 0)
                               ? 0
                               : static_cast<std::int32_t>(accepted_tokens[static_cast<std::size_t>(b)]);
            }
            const std::size_t b_bytes = static_cast<std::size_t>(B) * sizeof(std::int32_t);
            for (int r = 0; r < tp_; ++r) {
                auto& rs = ranks_[static_cast<std::size_t>(r)];
                CUDA_CHECK(cudaSetDevice(rs.dev->device));
                CUDA_CHECK(cudaMemcpyAsync(rs.round_batch_lanes.data, h_batch_lanes, b_bytes,
                                           cudaMemcpyHostToDevice, rs.dev->stream));
                CUDA_CHECK(cudaMemcpyAsync(rs.round_acc_counts.data, h_acc, b_bytes,
                                           cudaMemcpyHostToDevice, rs.dev->stream));
                ops::inkling2_sconv_commit_verify(
                    static_cast<float*>(rs.sconv_state.data),
                    static_cast<const float*>(rs.sconv_verify.data),
                    plan_.seq_regions.lane_sconv_floats, kMtpMaxBlockSize,
                    static_cast<const std::int32_t*>(rs.round_batch_lanes.data),
                    static_cast<const std::int32_t*>(rs.round_acc_counts.data), B, rs.dev->stream);
            }
            CUDA_CHECK(cudaSetDevice(ec_.primary().device));

            // 2. Append accepted target captures to MTP context KV cache + update f_rnn in ONE batched GPU pass!
            std::vector<std::uint32_t> continuing_lanes;
            std::vector<int> cont_cap_offsets;
            std::vector<int> cont_counts;
            std::vector<std::uint32_t> cont_start_pos;
            std::vector<std::uint32_t> dspark_lanes;
            continuing_lanes.reserve(static_cast<std::size_t>(B));
            dspark_lanes.reserve(static_cast<std::size_t>(B));
            for (int b = 0; b < B; ++b) {
                const std::uint32_t l = lanes[static_cast<std::size_t>(b)];
                if (cancelled[static_cast<std::size_t>(b)] != 0 ||
                    terminal[static_cast<std::size_t>(b)] != 0) {
                    clear_lane(l);
                    continue;
                }
                auto& st                = lanes_[l];
                const std::uint32_t acc = accepted_tokens[static_cast<std::size_t>(b)];
                for (std::uint32_t i = 0; i < acc; ++i) {
                    st.ngram.push_token(pending_tokens_[static_cast<std::size_t>(b * V + static_cast<int>(i))]);
                }
                const float round_ms = st.prev_resolve_ms + pending_decode_ms_;
                const bool valid_t   = !(st.prev_resolve_cold || pending_decode_cold_);
                const int d_acc = std::min(pending_acc_drafts_[static_cast<std::size_t>(b)],
                                           static_cast<int>(acc) - 1);
                if (st.draft_from_ngram) {
                    st.adaptive.observe_ngram(st.last_ngram_match_len, pending_spec_d_, d_acc,
                                              round_ms, valid_t, B);
                } else {
                    st.adaptive.observe_dspark(pending_spec_d_, d_acc, round_ms, valid_t, B);
                }
                continuing_lanes.push_back(l);
                cont_cap_offsets.push_back(b * V);
                cont_counts.push_back(static_cast<int>(acc));
                cont_start_pos.push_back(st.seq_len);
                st.seq_len += acc;
                st.last_token = pending_tokens_[static_cast<std::size_t>(b * V + static_cast<int>(acc) - 1)];
                st.has_draft  = false;
            }
            if (!continuing_lanes.empty()) {
                append_mtp_ctx_from_caps_batch(continuing_lanes, cont_cap_offsets, cont_counts,
                                               cont_start_pos);
            }

            // 3. Coordinate next-round speculative vs Normal decision across continuing lanes!
            const int B_cont = static_cast<int>(continuing_lanes.size());
            int d_batch      = 0;
            if (B_cont == 1) {
                const std::uint32_t l = continuing_lanes[0];
                auto& st              = lanes_[l];
                const int max_allowed =
                    (max_context_ > st.seq_len + 1)
                        ? std::min<int>(static_cast<int>(draft_tokens_),
                                        static_cast<int>(max_context_ - st.seq_len - 1))
                        : 0;
                std::array<TokenId, 7> tmp_drafts{};
                const auto ng =
                    st.ngram.lookup(max_allowed, st.adaptive.min_ngram_len(), tmp_drafts.data());
                const auto dec = st.adaptive.decide_next(ng, max_allowed,
                                                         /*allow_fallback_to_normal=*/true,
                                                         /*batch_size=*/1);
                if (dec.use_ngram && dec.draft_len >= 1) {
                    for (int k = 0; k < dec.draft_len; ++k) {
                        st.draft_tokens[static_cast<std::size_t>(k)] =
                            tmp_drafts[static_cast<std::size_t>(k)];
                    }
                    st.active_draft_len     = dec.draft_len;
                    st.draft_from_ngram     = true;
                    st.last_ngram_match_len = ng.match_len;
                    st.has_draft            = true;
                } else if (dec.draft_len >= 1) {
                    st.active_draft_len     = dec.draft_len;
                    st.draft_from_ngram     = false;
                    st.last_ngram_match_len = 0;
                    dspark_lanes.push_back(l);
                    d_batch = dec.draft_len;
                } else {
                    st.active_draft_len     = 0;
                    st.draft_from_ngram     = false;
                    st.last_ngram_match_len = 0;
                }
            } else if (B_cont >= 2) {
                ++batch_spec_coord_.dwell_rounds;
                batch_spec_coord_.normal_streak = 0;
                std::array<AdaptiveDraftController*, AdaptiveDraftController::kMaxBatch> ctrls{};
                std::array<NgramDraftIndex::Match, AdaptiveDraftController::kMaxBatch> ngs{};
                std::array<std::array<TokenId, 7>, AdaptiveDraftController::kMaxBatch> ng_toks{};
                std::array<int, AdaptiveDraftController::kMaxBatch> max_al{};
                for (int i = 0; i < B_cont; ++i) {
                    auto& st = lanes_[continuing_lanes[static_cast<std::size_t>(i)]];
                    max_al[static_cast<std::size_t>(i)] =
                        (max_context_ > st.seq_len + 1)
                            ? std::min<int>(static_cast<int>(draft_tokens_),
                                            static_cast<int>(max_context_ - st.seq_len - 1))
                            : 0;
                    ctrls[static_cast<std::size_t>(i)] = &st.adaptive;
                    ngs[static_cast<std::size_t>(i)]   = st.ngram.lookup(
                        max_al[static_cast<std::size_t>(i)], st.adaptive.min_ngram_len(),
                        ng_toks[static_cast<std::size_t>(i)].data());
                }
                const auto bdec = AdaptiveDraftController::decide_batch(
                    B_cont, ctrls.data(), ngs.data(), max_al.data(), batch_spec_coord_);
                d_batch = bdec.draft_len;
                for (int i = 0; i < B_cont; ++i) {
                    const std::uint32_t l = continuing_lanes[static_cast<std::size_t>(i)];
                    auto& st              = lanes_[l];
                    if (bdec.draft_len >= 1 && bdec.lane_use_ngram[static_cast<std::size_t>(i)]) {
                        for (int k = 0; k < bdec.draft_len; ++k) {
                            st.draft_tokens[static_cast<std::size_t>(k)] =
                                ng_toks[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
                        }
                        st.active_draft_len     = bdec.draft_len;
                        st.draft_from_ngram     = true;
                        st.last_ngram_match_len = ngs[static_cast<std::size_t>(i)].match_len;
                        st.has_draft            = true;
                    } else if (bdec.draft_len >= 1) {
                        st.active_draft_len     = bdec.draft_len;
                        st.draft_from_ngram     = false;
                        st.last_ngram_match_len = 0;
                        dspark_lanes.push_back(l);
                    } else {
                        st.active_draft_len     = 0;
                        st.draft_from_ngram     = false;
                        st.last_ngram_match_len = 0;
                    }
                }
            }

            if (!dspark_lanes.empty() && d_batch >= 1) {
                run_dspark_draft_batch(dspark_lanes, d_batch);
                for (const std::uint32_t l : dspark_lanes) {
                    lanes_[l].active_draft_len = d_batch;
                    lanes_[l].has_draft        = true;
                }
            }
            if (dspark_lanes.empty()) {
                ranks_[0].dev->synchronize();
                if (tp_ == 2) { ranks_[1].dev->synchronize(); }
            }
        } else {
            // Fast B == 1 lane-0 Normal resolve when MTP is enabled (adaptive D=0 or probe):
            // keeps MTP KV warm via 3-kernel captured graph (~30 us, async!), checks n-gram
            // every token, and periodically probes DSpark to re-engage on structured segments.
            if (mtp_enabled_ && B == 1 && use_cuda_graph_ && cancelled[0] == 0 &&
                terminal[0] == 0 && lanes[0] == 0 &&
                lanes_[0].options.sampling.temperature <= 0.0f) {
                auto& st                    = lanes_[0];
                const std::uint32_t old_seq = st.seq_len;
                const std::uint32_t new_seq = old_seq + 1;
                const TokenId new_last      = pending_tokens_[0];

                st.ngram.push_token(new_last);
                st.adaptive.observe_normal(st.prev_resolve_ms + pending_decode_ms_,
                                           !(st.prev_resolve_cold || pending_decode_cold_));

                const int max_allowed =
                    (max_context_ > new_seq + 1)
                        ? std::min<int>(static_cast<int>(draft_tokens_),
                                        static_cast<int>(max_context_ - new_seq - 1))
                        : 0;
                std::array<TokenId, 7> tmp_drafts{};
                const auto ng =
                    st.ngram.lookup(max_allowed, st.adaptive.min_ngram_len(), tmp_drafts.data());
                const auto dec = st.adaptive.decide_next(ng, max_allowed,
                                                         /*allow_fallback_to_normal=*/true);

                auto& rm            = pinned_io_->res_draft_meta;
                rm.ctx_src_idx[0]   = 0;
                rm.ctx_pos[0]       = static_cast<std::int32_t>(old_seq);
                rm.ctx_tok_lanes[0] = 0;
                rm.ctx_last_src     = 0;
                rm.ctx_last_dst     = 0;
                rm.draft_anchor     = new_last;
                rm.draft_lane       = 0;
                rm.draft_ctx_len    = static_cast<std::int32_t>(new_seq);
                const int blk_next  = (!dec.use_ngram && dec.draft_len >= 1) ? (dec.draft_len + 1) : 1;
                for (int s_i = 0; s_i < blk_next; ++s_i) {
                    rm.draft_blk_pos[s_i] = static_cast<std::int32_t>(new_seq) + s_i;
                }

                for (int r = 0; r < tp_; ++r) {
                    auto& rs = ranks_[static_cast<std::size_t>(r)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    if (dspark_enabled_) {
                        ensure_kv_tokens(st.mtp_kv_alloc[static_cast<std::size_t>(r)], new_seq,
                                         rs.dev->stream);
                    }
                    CUDA_CHECK(cudaMemcpyAsync(rs.res_draft_meta, &rm,
                                               sizeof(ResolveDraftMetaPacket),
                                               cudaMemcpyHostToDevice, rs.dev->stream));
                }
                CUDA_CHECK(cudaSetDevice(ec_.primary().device));

                st.seq_len           = new_seq;
                st.last_token        = new_last;
                st.has_draft         = false;
                st.draft_in_flight   = false;
                st.resolve_in_flight = false;

                if (dec.use_ngram && dec.draft_len >= 1) {
                    for (int k = 0; k < dec.draft_len; ++k) {
                        st.draft_tokens[static_cast<std::size_t>(k)] =
                            tmp_drafts[static_cast<std::size_t>(k)];
                    }
                    st.active_draft_len     = dec.draft_len;
                    st.draft_from_ngram     = true;
                    st.last_ngram_match_len = ng.match_len;
                    st.has_draft            = true;

                    const bool was_captured = mtp_ctx_normal_b1_graph_.captured;
                    run_graph_or_eager(mtp_ctx_normal_b1_graph_,
                                       [&] { run_mtp_ctx_b1_body(1); }, /*allow_split=*/true);
                    st.resolve_in_flight = true;
                    st.prev_resolve_cold = !was_captured;
                } else if (dec.draft_len == 0) {
                    st.active_draft_len     = 0;
                    st.draft_from_ngram     = false;
                    st.last_ngram_match_len = 0;

                    const bool was_captured = mtp_ctx_normal_b1_graph_.captured;
                    run_graph_or_eager(mtp_ctx_normal_b1_graph_,
                                       [&] { run_mtp_ctx_b1_body(1); }, /*allow_split=*/true);
                    st.resolve_in_flight = true;
                    st.prev_resolve_cold = !was_captured;
                } else {
                    // Periodic DSpark probe: update MTP KV + draft in ONE split graph!
                    const int d_next        = dec.draft_len;
                    st.active_draft_len     = d_next;
                    st.draft_from_ngram     = false;
                    st.last_ngram_match_len = 0;

                    auto& pslot             = normal_probe_draft_graphs_[static_cast<std::size_t>(d_next - 1)];
                    const bool was_captured = pslot.captured;
                    run_graph_or_eager(pslot, [&] { run_normal_probe_draft_b1_body(d_next); },
                                       /*allow_split=*/true);
                    auto* h_drafts = pinned_io_->draft_out;
                    CUDA_CHECK(cudaMemcpyAsync(
                        h_drafts, ranks_[0].dec_meta->token_ids + 1,
                        static_cast<std::size_t>(d_next) * sizeof(std::int32_t),
                        cudaMemcpyDeviceToHost, ranks_[0].dev->stream));
                    const int next_ctx_bucket = (new_seq >= kLongAttnCtxThreshold) ? 1 : 0;
                    auto& vslot = verify_graphs_[static_cast<std::size_t>(next_ctx_bucket)][0]
                                                [static_cast<std::size_t>(d_next - 1)];
                    if (was_captured && vslot.captured) {
                        st.has_draft       = true;
                        st.draft_in_flight = true;
                    } else {
                        ranks_[0].dev->synchronize();
                        for (int step = 0; step < d_next; ++step) {
                            st.draft_tokens[static_cast<std::size_t>(step)] = h_drafts[step];
                        }
                        st.has_draft = true;
                    }
                    st.prev_resolve_cold = !was_captured;
                }

                const double dt    = std::chrono::duration<double>(Clock::now() - t0).count();
                st.prev_resolve_ms = static_cast<float>(dt * 1000.0);
                st.timings.decode_seconds += dt;
                return;
            }

            std::vector<std::uint32_t> mtp_lanes;
            std::vector<int> mtp_offsets;
            std::vector<int> mtp_counts;
            std::vector<std::uint32_t> mtp_starts;
            std::vector<std::uint32_t> probe_lanes;
            int probe_d          = 0;
            bool all_greedy_cont = true;
            for (int b = 0; b < B; ++b) {
                const std::uint32_t l = lanes[static_cast<std::size_t>(b)];
                if (cancelled[static_cast<std::size_t>(b)] != 0 ||
                    terminal[static_cast<std::size_t>(b)] != 0) {
                    clear_lane(l);
                    continue;
                }
                auto& st = lanes_[l];
                if (mtp_enabled_) {
                    mtp_lanes.push_back(l);
                    mtp_offsets.push_back(b);
                    mtp_counts.push_back(1);
                    mtp_starts.push_back(st.seq_len);
                }
                st.seq_len += 1;
                st.last_token = pending_tokens_[static_cast<std::size_t>(b)];
                st.has_draft  = false;
                if (st.options.sampling.temperature > 0.0f) {
                    all_greedy_cont = false;
                } else if (mtp_enabled_) {
                    st.ngram.push_token(st.last_token);
                    st.adaptive.observe_normal(st.prev_resolve_ms + pending_decode_ms_,
                                               !(st.prev_resolve_cold || pending_decode_cold_), B);
                }
            }
            if (mtp_enabled_ && !mtp_lanes.empty()) {
                append_mtp_ctx_from_caps_batch(mtp_lanes, mtp_offsets, mtp_counts, mtp_starts);
            }
            if (mtp_enabled_ && all_greedy_cont && !mtp_lanes.empty()) {
                const int B_cont = static_cast<int>(mtp_lanes.size());
                if (B_cont == 1) {
                    const std::uint32_t l = mtp_lanes[0];
                    auto& st              = lanes_[l];
                    const int max_allowed =
                        (max_context_ > st.seq_len + 1)
                            ? std::min<int>(static_cast<int>(draft_tokens_),
                                            static_cast<int>(max_context_ - st.seq_len - 1))
                            : 0;
                    std::array<TokenId, 7> tmp_drafts{};
                    const auto ng = st.ngram.lookup(max_allowed, st.adaptive.min_ngram_len(),
                                                    tmp_drafts.data());
                    const auto dec = st.adaptive.decide_next(ng, max_allowed,
                                                             /*allow_fallback_to_normal=*/true,
                                                             /*batch_size=*/1);
                    if (dec.use_ngram && dec.draft_len >= 1) {
                        for (int k = 0; k < dec.draft_len; ++k) {
                            st.draft_tokens[static_cast<std::size_t>(k)] =
                                tmp_drafts[static_cast<std::size_t>(k)];
                        }
                        st.active_draft_len     = dec.draft_len;
                        st.draft_from_ngram     = true;
                        st.last_ngram_match_len = ng.match_len;
                        st.has_draft            = true;
                    } else if (dec.draft_len >= 1) {
                        probe_lanes.push_back(l);
                        probe_d = dec.draft_len;
                    } else {
                        st.active_draft_len = 0;
                    }
                } else {
                    ++batch_spec_coord_.normal_streak;
                    ++batch_spec_coord_.dwell_rounds;
                    std::array<AdaptiveDraftController*, AdaptiveDraftController::kMaxBatch> ctrls{};
                    std::array<NgramDraftIndex::Match, AdaptiveDraftController::kMaxBatch> ngs{};
                    std::array<std::array<TokenId, 7>, AdaptiveDraftController::kMaxBatch> ng_toks{};
                    std::array<int, AdaptiveDraftController::kMaxBatch> max_al{};
                    for (int i = 0; i < B_cont; ++i) {
                        auto& st = lanes_[mtp_lanes[static_cast<std::size_t>(i)]];
                        max_al[static_cast<std::size_t>(i)] =
                            (max_context_ > st.seq_len + 1)
                                ? std::min<int>(static_cast<int>(draft_tokens_),
                                                static_cast<int>(max_context_ - st.seq_len - 1))
                                : 0;
                        ctrls[static_cast<std::size_t>(i)] = &st.adaptive;
                        ngs[static_cast<std::size_t>(i)]   = st.ngram.lookup(
                            max_al[static_cast<std::size_t>(i)], st.adaptive.min_ngram_len(),
                            ng_toks[static_cast<std::size_t>(i)].data());
                    }
                    const auto bdec = AdaptiveDraftController::decide_batch(
                        B_cont, ctrls.data(), ngs.data(), max_al.data(), batch_spec_coord_);
                    probe_d = bdec.draft_len;
                    for (int i = 0; i < B_cont; ++i) {
                        const std::uint32_t l = mtp_lanes[static_cast<std::size_t>(i)];
                        auto& st              = lanes_[l];
                        if (bdec.draft_len >= 1 &&
                            bdec.lane_use_ngram[static_cast<std::size_t>(i)]) {
                            for (int k = 0; k < bdec.draft_len; ++k) {
                                st.draft_tokens[static_cast<std::size_t>(k)] =
                                    ng_toks[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
                            }
                            st.active_draft_len     = bdec.draft_len;
                            st.draft_from_ngram     = true;
                            st.last_ngram_match_len = ngs[static_cast<std::size_t>(i)].match_len;
                            st.has_draft            = true;
                        } else if (bdec.draft_len >= 1) {
                            probe_lanes.push_back(l);
                        } else {
                            st.active_draft_len = 0;
                        }
                    }
                }
            }
            if (!probe_lanes.empty() && probe_d >= 1) {
                run_dspark_draft_batch(probe_lanes, probe_d);
                for (const std::uint32_t l : probe_lanes) {
                    lanes_[l].active_draft_len     = probe_d;
                    lanes_[l].draft_from_ngram     = false;
                    lanes_[l].last_ngram_match_len = 0;
                    lanes_[l].has_draft            = true;
                }
            }
        }

        const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
        for (const std::uint32_t l : lanes) {
            if (lanes_[l].active) {
                lanes_[l].prev_resolve_ms   = static_cast<float>(dt * 1000.0);
                lanes_[l].prev_resolve_cold = false;
                lanes_[l].timings.decode_seconds += dt;
            }
        }
    }

    void abort_lane(std::uint32_t lane) noexcept { clear_lane(lane); }
    bool has_retained_lane(std::uint32_t) const noexcept { return false; }
    void evict_retained_lane(std::uint32_t) {}

    GenerationTimings generation_timings_lane(std::uint32_t lane) const noexcept {
        return lane < max_concurrency_ ? lanes_[lane].timings : GenerationTimings{};
    }

    const SpeculativeStats& speculative_stats_lane(std::uint32_t lane) const noexcept {
        return lanes_[lane].spec_stats;
    }

    MemorySummary memory_summary() const noexcept {
        MemorySummary out;
        out.device                   = ec_.primary().device;
        out.max_context              = max_context_;
        out.effective_max_context    = kMaxContextNative;
        out.kv_capacity              = plan_.spec.main_page_groups * static_cast<std::uint32_t>(kPagedKVPageSize);
        out.kv_cache                 = plan_.spec.kv_cache;
        out.sequence.capacity_bytes  = plan_.seq_regions.total_bytes;
        out.sequence.used_bytes      = plan_.seq_regions.total_bytes;
        out.sequence.peak_used_bytes = plan_.seq_regions.total_bytes;
        out.workspace.capacity_bytes = plan_.ws_regions.total_bytes;
        out.workspace.peak_used_bytes = plan_.ws_regions.total_bytes;
        out.kv_payload_bytes         = plan_.seq_regions.main_kv.payload_bytes();
        out.cuda_graph_allowance_bytes = use_cuda_graph_ ? kGraphAllowanceBytes : 0;
        out.cuda_graph_node_count    = last_graph_nodes_;
        return out;
    }

    void reset_memory_peaks() noexcept {}

    std::span<const std::uint16_t> last_round_logits_bf16() const noexcept {
        return captured_logits_bf16_;
    }

    void enable_logits_capture(bool enabled) {
        logits_capture_enabled_ = enabled;
        if (!enabled) { captured_logits_bf16_.clear(); }
    }

    void enable_peer_egress_check(bool) noexcept {}
    std::uint64_t peer_egress_check_rounds() const noexcept { return 0; }
    std::uint64_t peer_egress_check_mismatches() const noexcept { return 0; }

private:
    enum class ForwardMode { Prefill, Decode, Verify };

    struct LaneState {
        bool active             = false;
        bool prefilling         = false;
        bool has_draft          = false;
        bool draft_in_flight    = false;
        bool resolve_in_flight  = false;
        int active_draft_len    = 0;
        bool draft_from_ngram   = false;
        int last_ngram_match_len = 0;
        float prev_resolve_ms   = 0.0f;
        bool prev_resolve_cold  = false;
        std::vector<TokenId> prompt_tokens;
        runtime::ResolvedExecutionOptions options;
        std::uint32_t reserved_pages = 0;
        std::uint32_t prefill_cursor = 0;
        std::uint32_t seq_len        = 0;
        TokenId last_token           = 0;
        std::array<TokenId, 7> draft_tokens{};
        std::array<PagedKVAllocation, 2> kv_alloc{};
        std::array<PagedKVAllocation, 2> mtp_kv_alloc{};
        NgramDraftIndex ngram;
        AdaptiveDraftController adaptive;
        GenerationTimings timings;
        SpeculativeStats spec_stats;
    };

    void flush_in_flight_draft(LaneState& st) {
        if (!st.draft_in_flight && !st.resolve_in_flight) { return; }
        ranks_[0].dev->synchronize();
        if (tp_ == 2) { ranks_[1].dev->synchronize(); }
        if (st.draft_in_flight) {
            const auto* h_drafts = pinned_io_->draft_out;
            const int d_cnt      = std::clamp(st.active_draft_len, 0, static_cast<int>(draft_tokens_));
            for (int step = 0; step < d_cnt; ++step) {
                st.draft_tokens[static_cast<std::size_t>(step)] = h_drafts[step];
            }
        }
        st.draft_in_flight   = false;
        st.resolve_in_flight = false;
    }

    void clear_lane(std::uint32_t lane) noexcept {
        if (lane >= max_concurrency_) { return; }
        auto& st = lanes_[lane];
        if (st.draft_in_flight || st.resolve_in_flight) {
            try {
                flush_in_flight_draft(st);
            } catch (...) {
                st.draft_in_flight   = false;
                st.resolve_in_flight = false;
            }
        }
        for (int r = 0; r < tp_; ++r) {
            st.kv_alloc[static_cast<std::size_t>(r)].release();
            st.mtp_kv_alloc[static_cast<std::size_t>(r)].release();
        }
        st.active               = false;
        st.prefilling           = false;
        st.has_draft            = false;
        st.draft_in_flight      = false;
        st.resolve_in_flight    = false;
        st.active_draft_len     = 0;
        st.draft_from_ngram     = false;
        st.last_ngram_match_len = 0;
        st.prev_resolve_ms      = 0.0f;
        st.prev_resolve_cold    = false;
        st.prompt_tokens.clear();
        st.ngram.reset();
        st.prefill_cursor = 0;
        st.seq_len        = 0;
        bool any_active   = false;
        for (const auto& l : lanes_) {
            if (l.active) {
                any_active = true;
                break;
            }
        }
        if (!any_active) { batch_spec_coord_.reset(); }
    }

    ops::Inkling2KvTarget make_kv_target(const RankState& rs, int il) const noexcept {
        ops::Inkling2KvTarget kv{};
        const int gidx = global_layer_index(il);
        if (gidx >= 0) {
            kv.is_local = false;
            if (plan_.spec.kv_cache == KvCacheStorage::Int8Group64) {
                kv.is_int8        = true;
                kv.paged_k        = rs.main_kv->plane(static_cast<std::size_t>(gidx * 4 + 0)).data;
                kv.paged_k_scales = rs.main_kv->plane(static_cast<std::size_t>(gidx * 4 + 1)).data;
                kv.paged_v        = rs.main_kv->plane(static_cast<std::size_t>(gidx * 4 + 2)).data;
                kv.paged_v_scales = rs.main_kv->plane(static_cast<std::size_t>(gidx * 4 + 3)).data;
            } else {
                kv.is_int8 = false;
                kv.paged_k = rs.main_kv->plane(static_cast<std::size_t>(gidx * 2 + 0)).data;
                kv.paged_v = rs.main_kv->plane(static_cast<std::size_t>(gidx * 2 + 1)).data;
            }
            kv.block_tables      = static_cast<const std::int32_t*>(rs.main_kv->block_tables().data);
            kv.max_logical_pages = static_cast<std::int32_t>(rs.main_kv->logical_page_capacity());
        } else {
            const int lidx = local_layer_index(il);
            kv.is_local    = true;
            kv.ring_k      = rs.swa_k[static_cast<std::size_t>(lidx)].data;
            kv.ring_v      = rs.swa_v[static_cast<std::size_t>(lidx)].data;
            kv.ring_cap    = plan_.seq_regions.swa_ring_cap;
        }
        return kv;
    }

    ops::Inkling2KvTarget make_mtp_kv_target(const RankState& rs, int mtp_layer) const noexcept {
        ops::Inkling2KvTarget kv{};
        if (mtp_layer == 1) {
            kv.is_local          = false;
            kv.paged_k           = rs.mtp_global_kv->plane(0).data;
            kv.paged_v           = rs.mtp_global_kv->plane(1).data;
            kv.block_tables      = static_cast<const std::int32_t*>(rs.mtp_global_kv->block_tables().data);
            kv.max_logical_pages = static_cast<std::int32_t>(rs.mtp_global_kv->logical_page_capacity());
        } else {
            const int lidx = (mtp_layer == 0) ? 0 : 1;
            kv.is_local    = true;
            kv.ring_k      = rs.mtp_swa_k[static_cast<std::size_t>(lidx)].data;
            kv.ring_v      = rs.mtp_swa_v[static_cast<std::size_t>(lidx)].data;
            kv.ring_cap    = plan_.seq_regions.swa_ring_cap;
        }
        return kv;
    }

    ops::Inkling2KvTarget make_dflash_kv_target(const RankState& rs,
                                                int dflash_layer) const noexcept {
        ops::Inkling2KvTarget kv{};
        kv.is_local = true;
        kv.ring_k   = rs.dflash_swa_k[static_cast<std::size_t>(dflash_layer)].data;
        kv.ring_v   = rs.dflash_swa_v[static_cast<std::size_t>(dflash_layer)].data;
        kv.ring_cap = plan_.seq_regions.dflash_swa_ring_cap;
        return kv;
    }

    void allreduce_bf16(std::array<Tensor, 2>& bufs, std::array<Tensor, 2>& staging) {
        if (tp_ == 1) { return; }
        ops::allreduce_sum(std::span<const Tensor>(bufs.data(), 2),
                           std::span<const Tensor>(staging.data(), 2), ec_, *peer_events_);
    }

    // ---- Complete 48-logical-layer forward pass (Prefill / Decode / Verify) ----
    // Capturable cleanly into a single cross-device CUDA Graph when mode is Decode or Verify!
    void run_forward_body(ForwardMode mode, int batch_size, int q_per_lane, int prefill_lane,
                          int prefill_start_pos, bool capture_mtp, bool prefer_qhead = false) {
        const int T = (mode == ForwardMode::Prefill) ? q_per_lane : (batch_size * q_per_lane);
        const std::size_t lane_sconv_stride = plan_.seq_regions.lane_sconv_floats;

        auto slice_t = [&](const Tensor& base, std::int32_t ne0) {
            return Tensor(base.data, base.dtype, {ne0, T});
        };

        std::array<Tensor, 2> cur_pair{}, ar_pair{}, attn_pair{}, moe_pair{};
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cur_pair[r]    = slice_t(rs.cur, kHiddenSize);
            ar_pair[r]     = slice_t(rs.ar_staging, kHiddenSize);
            attn_pair[r]   = slice_t(rs.attn_out, kHiddenSize);
            moe_pair[r]    = slice_t(rs.moe_out, kHiddenSize);
        }

        // 1. Embedding gather + TP2 AllReduce + embed_norm
        for (int r = 0; r < tp_; ++r) {
            auto& rs = ranks_[static_cast<std::size_t>(r)];
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            void* tok_ids_ptr = (mode == ForwardMode::Prefill)
                                    ? rs.round_token_ids.data
                                    : static_cast<void*>(rs.dec_meta->token_ids);
            Tensor tids(tok_ids_ptr, DType::I32, {T});
            ops::inkling2_embed_gather_shard(tids, rs.model->embed, rs.model->vocab_off,
                                             rs.model->vocab_rows, cur_pair[r], rs.dev->stream);
        }
        allreduce_bf16(cur_pair, ar_pair);
        for (int r = 0; r < tp_; ++r) {
            auto& rs = ranks_[static_cast<std::size_t>(r)];
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            ops::inkling2_rmsnorm(cur_pair[r], &rs.model->embed_norm, cur_pair[r], kRmsNormEps,
                                  rs.dev->stream);
        }

        // Track block residual stack (same logical count across both ranks)
        int num_blocks = 0;

        auto run_logical_layer = [&](int il, int ip, bool has_messages, int core_idx) {
            // Optional MTP capture BEFORE logical layers 5, 23, 41
            if (capture_mtp && (il == 5 || il == 23 || il == 41)) {
                const int slot = (il == 5) ? 0 : (il == 23 ? 1 : 2);
                for (int r = 0; r < tp_; ++r) {
                    auto& rs = ranks_[static_cast<std::size_t>(r)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    Tensor caps(rs.mtp_target_caps.data, DType::BF16, {kHiddenSize, 4, T});
                    ops::inkling2_mtp_capture_slot(cur_pair[r], caps, slot, rs.dev->stream);
                }
            }

            const bool is_local = is_local_phys_layer(ip);
            const std::size_t kv_dim_loc =
                static_cast<std::size_t>(ranks_[0].model->num_kv_heads) * kHeadDim;
            const std::size_t layer_sconv_off =
                static_cast<std::size_t>(il) * 3ULL * (2 * kv_dim_loc + 2 * kHiddenSize);
            const std::size_t k_off    = layer_sconv_off;
            const std::size_t v_off    = k_off + 3 * kv_dim_loc;
            const std::size_t attn_off = v_off + 3 * kv_dim_loc;
            const std::size_t mlp_off  = attn_off + 3 * kHiddenSize;

            const bool is_block_boundary = (ip % kAttnResBlockSize == 0);
            const bool can_fuse_tp2_ar_sconv_decode =
                (mode == ForwardMode::Decode && tp_ == 2 && peer_events_.has_value() &&
                 peer_events_->packet_storage(0) != nullptr &&
                 attn_pair[0].bytes() <= peer_events_->packet_capacity_bytes() &&
                 (attn_pair[0].bytes() % 16 == 0));
            const int verify_packs_per_cta = (q_per_lane >= 2) ? (64 / q_per_lane) : 1;
            const std::size_t verify_epoch_bytes_need =
                static_cast<std::size_t>((batch_size * (kHiddenSize / 8) + verify_packs_per_cta - 1) /
                                         verify_packs_per_cta) *
                64ULL * 16ULL;
            const bool can_fuse_tp2_ar_sconv_verify =
                (mode == ForwardMode::Verify && q_per_lane >= 2 && q_per_lane <= 8 && tp_ == 2 &&
                 peer_events_.has_value() && peer_events_->packet_storage(0) != nullptr &&
                 verify_epoch_bytes_need <= peer_events_->packet_capacity_bytes());
            const bool can_fuse_tp2_ar_sconv =
                can_fuse_tp2_ar_sconv_decode || can_fuse_tp2_ar_sconv_verify;
            const bool fuse_t1_oproj_ar =
                (can_fuse_tp2_ar_sconv_decode && T == 1 && can_fuse_t1_oproj_ar_sconv_);
            const bool fuse_small_t_oproj_ar =
                (tp_ == 2 && can_fuse_small_t_oproj_ar_sconv_ && T >= 2 && T <= 4 &&
                 ((can_fuse_tp2_ar_sconv_decode && batch_size == T) ||
                  (can_fuse_tp2_ar_sconv_verify && batch_size == 1)));
            const bool fuse_t1_moe_ar =
                (can_fuse_tp2_ar_sconv_decode && T == 1 && can_fuse_t1_moe_ar_sconv_);
            const bool fuse_small_t_moe_ar =
                (tp_ == 2 && can_fuse_small_t_moe_ar_sconv_ && T >= 2 && T <= 4 &&
                 ((can_fuse_tp2_ar_sconv_decode && batch_size == T) ||
                  (can_fuse_tp2_ar_sconv_verify && batch_size == 1)));
            const bool fuse_moe_ar = fuse_t1_moe_ar || fuse_small_t_moe_ar;
            const bool fuse_qkv_kv_and_attn =
                (mode != ForwardMode::Prefill && T >= 1 && T <= 8 &&
                 (T == 1 || (ranks_[0].model->num_kv_heads & 1) == 0));

            // --- Part A: Pre-Attention (AttnRes, Cross-Pass Control, Input Norm, Projections, SConv, Attention, O-proj) ---
            for (int r = 0; r < tp_; ++r) {
                auto& rs     = ranks_[static_cast<std::size_t>(r)];
                const auto& lw = rs.model->layers[static_cast<std::size_t>(ip)];
                cudaStream_t s = rs.dev->stream;
                CUDA_CHECK(cudaSetDevice(rs.dev->device));

                Tensor q_in_t   = slice_t(rs.q_in, kHiddenSize);
                Tensor k_in_t   = slice_t(rs.k_in, kHiddenSize);
                Tensor v_in_t   = slice_t(rs.v_in, kHiddenSize);

                // Block AttnRes before attention + optional cross-pass messages & loop control + input RMSNorm
                const void* srcs[5]{};
                for (int bi = 0; bi < num_blocks; ++bi) {
                    srcs[bi] = rs.blocks[static_cast<std::size_t>(bi)].data;
                }
                srcs[num_blocks] = rs.cur.data;
                const int n_srcs = num_blocks + 1;

                const Tensor* k_src_proj = &q_in_t;
                const Tensor* v_src_proj = &q_in_t;

                if (ip == 0) {
                    ops::inkling2_rmsnorm(cur_pair[r], &lw.attn_norm, q_in_t, kRmsNormEps, s);
                } else if (!has_messages) {
                    if (is_local) {
                        const void* nw[1] = {lw.attn_norm.data};
                        void* outs[1]     = {q_in_t.data};
                        ops::inkling2_attn_res_mix(srcs, n_srcs, lw.attn_res_attn_query, nw, outs,
                                                   1, kHiddenSize, T, kRmsNormEps, s);
                    } else {
                        const void* nw[3] = {lw.q_input_norm.data, lw.k_input_norm.data,
                                             lw.v_input_norm.data};
                        void* outs[3]     = {q_in_t.data, k_in_t.data, v_in_t.data};
                        ops::inkling2_attn_res_mix(srcs, n_srcs, lw.attn_res_attn_query, nw, outs,
                                                   3, kHiddenSize, T, kRmsNormEps, s);
                        k_src_proj = &k_in_t;
                        v_src_proj = &v_in_t;
                    }
                } else {
                    // Pass 1 or 2: Mega-fused Cross-Pass Messages + Pre-Attn AttnRes + Q/K/V Loop Controllers!
                    // 1 launch at T==1 (72x256 3-bar); full 192/216-CTA parallel QKV path at T>=2.
                    const void* bank_srcs[2] = {rs.bank0.data, rs.bank_out.data};
                    void* msg_outs[4]        = {rs.msgs[0].data, rs.msgs[1].data, rs.msgs[2].data,
                                                rs.msgs[3].data};
                    Tensor cp_q(static_cast<std::byte*>(rs.cross_pass_4q.data) +
                                    static_cast<std::size_t>(core_idx) * 4 * kHiddenSize * sizeof(float),
                                DType::FP32, {kHiddenSize, 4});
                    Tensor ctrl_z_3t(rs.ctrl_z.data, DType::BF16, {2 * kHiddenSize, 3 * T});
                    Tensor ctrl_h_3t(rs.ctrl_h.data, DType::BF16, {kGateRank, 3 * T});
                    Tensor ctrl_gf_3t(rs.ctrl_gf.data, DType::BF16, {2 * kHiddenSize, 3 * T});
                    if (is_local) {
                        void* tmp_cur[1] = {rs.mlp_in.data};
                        ops::inkling2_attn_res_pair_loop_ctrl_qkv_fused(
                            bank_srcs, cp_q, msg_outs, srcs, n_srcs, lw.attn_res_attn_query,
                            tmp_cur, 1, lw.ctrl_attn.down, lw.ctrl_k.down, lw.ctrl_v.down,
                            lw.ctrl_attn.gain_forget, lw.ctrl_k.gain_forget, lw.ctrl_v.gain_forget,
                            lw.attn_norm, lw.attn_norm, lw.attn_norm, ctrl_z_3t, ctrl_h_3t,
                            ctrl_gf_3t, q_in_t, k_in_t, v_in_t, kRmsNormEps, s, rs.ctrl_done);
                    } else {
                        void* tmp_cur[3] = {rs.mlp_in.data, rs.attn_out.data, rs.moe_out.data};
                        ops::inkling2_attn_res_pair_loop_ctrl_qkv_fused(
                            bank_srcs, cp_q, msg_outs, srcs, n_srcs, lw.attn_res_attn_query,
                            tmp_cur, 3, lw.ctrl_attn.down, lw.ctrl_k.down, lw.ctrl_v.down,
                            lw.ctrl_attn.gain_forget, lw.ctrl_k.gain_forget, lw.ctrl_v.gain_forget,
                            lw.q_input_norm, lw.k_input_norm, lw.v_input_norm, ctrl_z_3t, ctrl_h_3t,
                            ctrl_gf_3t, q_in_t, k_in_t, v_in_t, kRmsNormEps, s, rs.ctrl_done);
                    }
                    k_src_proj = &k_in_t;
                    v_src_proj = &v_in_t;
                }

                // Projections: Q/gate/R/sink + K + V (+ k_sconv_proj + v_sconv_proj on global Decode/Verify -> ONE 5-way launch!)
                const std::int32_t qgrs_n = 6552 / tp_;
                const std::int32_t kv_n   = rs.model->num_kv_heads * kHeadDim;
                const std::int32_t q_n    = rs.model->num_q_heads * kHeadDim;
                Tensor qgrs_t             = slice_t(rs.q_gate_r_sink, qgrs_n);
                Tensor k_t                = slice_t(rs.k_buf, kv_n);
                Tensor v_t                = slice_t(rs.v_buf, kv_n);
                Tensor k_dyn_t            = slice_t(rs.k_dyn, 4 * rs.model->num_kv_heads);
                Tensor v_dyn_t            = slice_t(rs.v_dyn, 4 * rs.model->num_kv_heads);
                const bool fuse_5way_qkv  = (mode != ForwardMode::Prefill && !is_local);

                float* sconv_base  = static_cast<float*>(rs.sconv_state.data);
                float* verify_base = mtp_enabled_ ? static_cast<float*>(rs.sconv_verify.data) : nullptr;
                const auto* batch_lanes =
                    (mode == ForwardMode::Prefill)
                        ? static_cast<const std::int32_t*>(rs.round_batch_lanes.data)
                        : rs.dec_meta->batch_lanes;
                const auto* tok_lanes =
                    (mode == ForwardMode::Prefill)
                        ? static_cast<const std::int32_t*>(rs.round_tok_lanes.data)
                        : rs.dec_meta->tok_lanes;
                const auto* positions =
                    (mode == ForwardMode::Prefill)
                        ? static_cast<const std::int32_t*>(rs.round_positions.data)
                        : rs.dec_meta->positions;
                const ops::Inkling2KvTarget kv = make_kv_target(rs, il);

                ops::Inkling2AttnSconvArgs fused_sconv{};
                const ops::Inkling2AttnSconvArgs* fused_sconv_ptr = nullptr;
                if (mode != ForwardMode::Prefill) {
                    fused_sconv.is_dynamic     = !is_local;
                    fused_sconv.k_weight       = lw.k_sconv.data;
                    fused_sconv.v_weight       = lw.v_sconv.data;
                    fused_sconv.k_state_pool   = sconv_base + k_off;
                    fused_sconv.v_state_pool   = sconv_base + v_off;
                    fused_sconv.lane_stride    = lane_sconv_stride;
                    fused_sconv.q_per_lane     = q_per_lane;
                    fused_sconv.max_verify_len = kMtpMaxBlockSize;
                    if (mode == ForwardMode::Verify) {
                        fused_sconv.k_verify_pool = verify_base + k_off;
                        fused_sconv.v_verify_pool = verify_base + v_off;
                    }
                    if (!is_local) {
                        fused_sconv.k_dyn = k_dyn_t.data;
                        fused_sconv.v_dyn = v_dyn_t.data;
                    }
                    fused_sconv_ptr = &fused_sconv;
                }

                ops::Inkling2QkvKvWriteArgs kv_write{};
                const ops::Inkling2QkvKvWriteArgs* kv_write_ptr = nullptr;
                if (fuse_qkv_kv_and_attn) {
                    kv_write.kv                = kv;
                    kv_write.sconv             = fused_sconv;
                    kv_write.positions         = positions;
                    kv_write.tok_lanes         = tok_lanes;
                    kv_write.kv_done           = rs.kv_done;
                    kv_write.num_kv_heads      = rs.model->num_kv_heads;
                    kv_write.qk_clip_threshold = kQkClipThreshold;
                    kv_write.eps               = kRmsNormEps;
                    kv_write_ptr               = &kv_write;
                }

                if (fuse_5way_qkv) {
                    ops::inkling2_bf16_linear_5way(
                        q_in_t, lw.q_gate_r_sink, qgrs_t, *k_src_proj, lw.k_proj, k_t,
                        *v_src_proj, lw.v_proj, v_t, *k_src_proj, lw.k_sconv_proj, k_dyn_t,
                        *v_src_proj, lw.v_sconv_proj, v_dyn_t, s, kv_write_ptr);
                } else {
                    ops::inkling2_bf16_linear_triple(q_in_t, lw.q_gate_r_sink, qgrs_t,
                                                     *k_src_proj, lw.k_proj, k_t,
                                                     *v_src_proj, lw.v_proj, v_t, s, kv_write_ptr);
                }

                // Out-of-place K/V sconv staging into currently-free attn_out / moe_out enables
                // full 2D-parallel FIR prefill across all 80 SMs (zero extra memory)!
                Tensor k_pro_t = k_t;
                Tensor v_pro_t = v_t;
                if (mode == ForwardMode::Prefill) {
                    k_pro_t        = slice_t(rs.attn_out, kv_n);
                    v_pro_t        = slice_t(rs.moe_out, kv_n);
                    float* lane_st = sconv_base + static_cast<std::size_t>(prefill_lane) * lane_sconv_stride;
                    if (is_local) {
                        ops::inkling2_sconv_static_prefill(k_t, lw.k_sconv, lane_st + k_off, k_pro_t,
                                                           nullptr, s);
                        ops::inkling2_sconv_static_prefill(v_t, lw.v_sconv, lane_st + v_off, v_pro_t,
                                                           nullptr, s);
                    } else {
                        ops::inkling2_bf16_linear_pair(*k_src_proj, lw.k_sconv_proj, k_dyn_t,
                                                       *v_src_proj, lw.v_sconv_proj, v_dyn_t, s);
                        ops::inkling2_sconv_dynamic_prefill(k_t, k_dyn_t, lw.k_sconv,
                                                            rs.model->num_kv_heads, lane_st + k_off,
                                                            k_pro_t, s);
                        ops::inkling2_sconv_dynamic_prefill(v_t, v_dyn_t, lw.v_sconv,
                                                            rs.model->num_kv_heads, lane_st + v_off,
                                                            v_pro_t, s);
                    }
                }

                // Attention prologue + Attention kernel + fused sigmoid(gate):
                // When fuse_qkv_kv_and_attn is active (Decode/Verify T<=8), K/V SConv+KV write already
                // ran overlapped inside QKV and Q/R-clip+rel_bias run inline inside 8-warp attention
                // (ZERO attn_prologue launches across all 48 layers!).
                Tensor q_clip_t(rs.q_clip.data, DType::BF16, {kHeadDim, rs.model->num_q_heads, T});
                Tensor rb_t(rs.rel_bias_f32.data, DType::FP32,
                            {kRelExtent, rs.model->num_q_heads, T});
                if (!fuse_qkv_kv_and_attn) {
                    ops::inkling2_attn_prologue(qgrs_t, k_pro_t, v_pro_t, lw.q_clip_scale,
                                                lw.rel_clip_scale, lw.rel_logits_proj, positions,
                                                tok_lanes, T, rs.model->num_q_heads,
                                                rs.model->num_kv_heads, kv, is_local,
                                                kQkClipThreshold, kRelClipThreshold,
                                                kLogScalingFloor, kLogScalingAlpha, kRmsNormEps,
                                                q_clip_t, rb_t, s, fused_sconv_ptr);
                }

                Tensor aval_t = slice_t(rs.attn_val, q_n);
                if (mode == ForwardMode::Prefill) {
                    ops::inkling2_attn_prefill(q_clip_t, qgrs_t, rb_t, kv, prefill_lane,
                                               prefill_start_pos, T, rs.model->num_q_heads,
                                               rs.model->num_kv_heads, kSwaWindow, aval_t, s);
                } else {
                    ops::Inkling2AttnFusedPrologueArgs fused_pro{};
                    const ops::Inkling2AttnFusedPrologueArgs* fused_pro_ptr = nullptr;
                    if (fuse_qkv_kv_and_attn) {
                        fused_pro.q_clip_scale       = lw.q_clip_scale.data;
                        fused_pro.rel_clip_scale     = lw.rel_clip_scale.data;
                        fused_pro.rel_logits_proj    = lw.rel_logits_proj.data;
                        fused_pro.qk_clip_threshold  = kQkClipThreshold;
                        fused_pro.rel_clip_threshold = kRelClipThreshold;
                        fused_pro.log_floor          = kLogScalingFloor;
                        fused_pro.log_alpha          = kLogScalingAlpha;
                        fused_pro.eps                = kRmsNormEps;
                        fused_pro_ptr                = &fused_pro;
                    }
                    ops::inkling2_attn_decode_verify(
                        q_clip_t, qgrs_t, rb_t, kv, batch_lanes, positions, batch_size, q_per_lane,
                        rs.model->num_q_heads, rs.model->num_kv_heads, kSwaWindow,
                        static_cast<float*>(rs.split_scratch.data), (T <= 8 ? 32 : 16), aval_t, s,
                        rs.attn_split_done, fused_pro_ptr, prefer_qhead);
                }

                // O projection (row-parallel); fused directly with TP2 AR+SConv at T in [1..4] when qualified
                if (!fuse_t1_oproj_ar && !fuse_small_t_oproj_ar) {
                    ops::inkling2_bf16_linear(aval_t, lw.o_proj, attn_pair[r], s);
                }
            }

            // TP2 AllReduce + attn_sconv + block copy / residual (FUSED for BOTH Decode AND Verify!)
            if (fuse_t1_oproj_ar) {
                for (int r = 0; r < 2; ++r) {
                    auto& rs       = ranks_[static_cast<std::size_t>(r)];
                    const auto& lw = rs.model->layers[static_cast<std::size_t>(ip)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    const std::int32_t q_n = rs.model->num_q_heads * kHeadDim;
                    Tensor aval_t          = slice_t(rs.attn_val, q_n);
                    Tensor ffn_t           = slice_t(rs.ffn_inp, kHiddenSize);
                    ops::Inkling2Tp2ArSconvArgs ar{};
                    ar.pkt_local    = rs.fused_tp2_pkt.data;
                    ar.pkt_peer     = ranks_[static_cast<std::size_t>(1 - r)].fused_tp2_pkt.data;
                    ar.sconv_weight = lw.attn_sconv.data;
                    ar.state_pool   = static_cast<float*>(rs.sconv_state.data) + attn_off;
                    ar.lane_ids     = rs.dec_meta->batch_lanes;
                    ar.lane_stride  = lane_sconv_stride;
                    if (is_block_boundary) {
                        ar.block_copy_src = cur_pair[r].data;
                        ar.block_copy_dst = rs.blocks[static_cast<std::size_t>(num_blocks)].data;
                    } else {
                        ar.residual_add = cur_pair[r].data;
                    }
                    ops::inkling2_bf16_linear_tp2_ar_sconv_t1(aval_t, lw.o_proj, ar, ffn_t,
                                                              rs.dev->stream);
                }
            } else if (fuse_small_t_oproj_ar) {
                for (int r = 0; r < 2; ++r) {
                    auto& rs       = ranks_[static_cast<std::size_t>(r)];
                    const auto& lw = rs.model->layers[static_cast<std::size_t>(ip)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    const std::int32_t q_n = rs.model->num_q_heads * kHeadDim;
                    Tensor aval_t          = slice_t(rs.attn_val, q_n);
                    Tensor ffn_t           = slice_t(rs.ffn_inp, kHiddenSize);
                    ops::Inkling2Tp2ArSconvArgs ar{};
                    ar.pkt_local      = rs.fused_tp2_pkt.data;
                    ar.pkt_peer       = ranks_[static_cast<std::size_t>(1 - r)].fused_tp2_pkt.data;
                    ar.sconv_weight   = lw.attn_sconv.data;
                    ar.state_pool     = static_cast<float*>(rs.sconv_state.data) + attn_off;
                    ar.verify_pool    = (mode == ForwardMode::Verify)
                                            ? (static_cast<float*>(rs.sconv_verify.data) + attn_off)
                                            : nullptr;
                    ar.lane_ids       = rs.dec_meta->batch_lanes;
                    ar.lane_stride    = lane_sconv_stride;
                    ar.max_verify_len = kMtpMaxBlockSize;
                    if (is_block_boundary) {
                        ar.block_copy_src = cur_pair[r].data;
                        ar.block_copy_dst = rs.blocks[static_cast<std::size_t>(num_blocks)].data;
                    } else {
                        ar.residual_add = cur_pair[r].data;
                    }
                    ops::inkling2_bf16_linear_tp2_ar_sconv_small_t(aval_t, lw.o_proj, ar,
                                                                   batch_size, ffn_t,
                                                                   rs.dev->stream);
                }
            } else if (can_fuse_tp2_ar_sconv_decode) {
                for (int r = 0; r < 2; ++r) {
                    auto& rs       = ranks_[static_cast<std::size_t>(r)];
                    const auto& lw = rs.model->layers[static_cast<std::size_t>(ip)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    Tensor ffn_t   = slice_t(rs.ffn_inp, kHiddenSize);
                    Tensor blk_dst = slice_t(rs.blocks[static_cast<std::size_t>(num_blocks)], kHiddenSize);
                    const Tensor* res_add = is_block_boundary ? nullptr : &cur_pair[r];
                    const Tensor* blk_src = is_block_boundary ? &cur_pair[r] : nullptr;
                    Tensor* blk_dst_ptr   = is_block_boundary ? &blk_dst : nullptr;
                    ops::inkling2_tp2_packet_allreduce_sconv_decode(
                        attn_pair[r], peer_events_->packet_storage(r),
                        peer_events_->packet_storage(1 - r), peer_events_->packet_capacity_bytes(),
                        lw.attn_sconv, static_cast<float*>(rs.sconv_state.data) + attn_off,
                        rs.dec_meta->batch_lanes, batch_size,
                        lane_sconv_stride, ffn_t, res_add, blk_src, blk_dst_ptr, rs.dev->stream);
                }
            } else if (can_fuse_tp2_ar_sconv_verify) {
                for (int r = 0; r < 2; ++r) {
                    auto& rs       = ranks_[static_cast<std::size_t>(r)];
                    const auto& lw = rs.model->layers[static_cast<std::size_t>(ip)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    Tensor ffn_t   = slice_t(rs.ffn_inp, kHiddenSize);
                    Tensor blk_dst = slice_t(rs.blocks[static_cast<std::size_t>(num_blocks)], kHiddenSize);
                    const Tensor* res_add = is_block_boundary ? nullptr : &cur_pair[r];
                    const Tensor* blk_src = is_block_boundary ? &cur_pair[r] : nullptr;
                    Tensor* blk_dst_ptr   = is_block_boundary ? &blk_dst : nullptr;
                    ops::inkling2_tp2_packet_allreduce_sconv_verify(
                        attn_pair[r], peer_events_->packet_storage(r),
                        peer_events_->packet_storage(1 - r), peer_events_->packet_capacity_bytes(),
                        lw.attn_sconv, static_cast<const float*>(rs.sconv_state.data) + attn_off,
                        static_cast<float*>(rs.sconv_verify.data) + attn_off,
                        rs.dec_meta->batch_lanes, batch_size,
                        q_per_lane, lane_sconv_stride, kMtpMaxBlockSize, ffn_t, res_add, blk_src,
                        blk_dst_ptr, rs.dev->stream);
                }
            } else {
                allreduce_bf16(attn_pair, ar_pair);
            }

            // --- Part B: (unfused attn_sconv if needed) + Pre-MoE AttnRes/Control + Router + MoE ---
            const bool fuse_moe_prep = (T >= 1 && T <= 8);
            const bool fuse_moe_cast = (T >= 2 && can_fuse_tp2_ar_sconv);
            for (int r = 0; r < tp_; ++r) {
                auto& rs     = ranks_[static_cast<std::size_t>(r)];
                const auto& lw = rs.model->layers[static_cast<std::size_t>(ip)];
                cudaStream_t s = rs.dev->stream;
                CUDA_CHECK(cudaSetDevice(rs.dev->device));

                Tensor ffn_t  = slice_t(rs.ffn_inp, kHiddenSize);
                Tensor mlp_t  = slice_t(rs.mlp_in, kHiddenSize);
                float* sconv_base  = static_cast<float*>(rs.sconv_state.data);
                float* verify_base = mtp_enabled_ ? static_cast<float*>(rs.sconv_verify.data) : nullptr;
                const auto* batch_lanes =
                    (mode == ForwardMode::Prefill)
                        ? static_cast<const std::int32_t*>(rs.round_batch_lanes.data)
                        : rs.dec_meta->batch_lanes;

                if (!can_fuse_tp2_ar_sconv) {
                    if (is_block_boundary) {
                        // Save cur (= inpSA) into blocks[num_blocks]; ffn_inp = attn_sconv(attn_out)
                        CUDA_CHECK(cudaMemcpyAsync(rs.blocks[static_cast<std::size_t>(num_blocks)].data,
                                                   rs.cur.data,
                                                   static_cast<std::size_t>(T) * kHiddenSize * 2,
                                                   cudaMemcpyDeviceToDevice, s));
                    }
                    const Tensor* res_add = is_block_boundary ? nullptr : &cur_pair[r];
                    if (mode == ForwardMode::Prefill) {
                        float* lane_st = sconv_base + static_cast<std::size_t>(prefill_lane) * lane_sconv_stride;
                        ops::inkling2_sconv_static_prefill(attn_pair[r], lw.attn_sconv,
                                                           lane_st + attn_off, ffn_t, res_add, s);
                    } else if (mode == ForwardMode::Decode) {
                        ops::inkling2_sconv_static_decode(attn_pair[r], lw.attn_sconv,
                                                          sconv_base + attn_off, batch_lanes,
                                                          batch_size, ffn_t, res_add, s,
                                                          lane_sconv_stride);
                    } else {
                        ops::inkling2_sconv_static_verify(attn_pair[r], lw.attn_sconv,
                                                          sconv_base + attn_off, verify_base + attn_off,
                                                          batch_lanes, batch_size, q_per_lane, ffn_t,
                                                          res_add, s, lane_sconv_stride,
                                                          kMtpMaxBlockSize);
                    }
                }

                const int cur_blocks = num_blocks + (is_block_boundary ? 1 : 0);
                const void* m_srcs[5]{};
                for (int bi = 0; bi < cur_blocks; ++bi) {
                    m_srcs[bi] = rs.blocks[static_cast<std::size_t>(bi)].data;
                }
                m_srcs[cur_blocks] = rs.ffn_inp.data;

                const std::int32_t prep_mode = fuse_moe_prep ? (lw.is_nvfp4 ? 1 : 2) : 0;
                if (!has_messages) {
                    // Fused Pre-MoE AttnRes + mlp_norm + Router + x_staged (1 launch at T==1;
                    // T-CTA AttnRes+prep + 128-CTA 0-spin Bitonic router at T in [2..8])
                    ops::inkling2_attn_res_moe_router_fused(
                        m_srcs, cur_blocks + 1, lw.attn_res_mlp_query, lw.mlp_norm,
                        lw.router_weight, lw.router_bias, kRouteScale, kRmsNormEps, mlp_t,
                        rs.moe_sc, s, prep_mode);
                } else {
                    // Mega-fused Pre-MoE AttnRes + Prep + Loop Control + mlp_norm + Router + x_staged (1 launch at T==1!)
                    Tensor q_tmp     = slice_t(rs.q_in, kHiddenSize);
                    Tensor msg3      = slice_t(rs.msgs[3], kHiddenSize);
                    Tensor ctrl_z_t  = slice_t(rs.ctrl_z, 2 * kHiddenSize);
                    Tensor ctrl_h_t  = slice_t(rs.ctrl_h, kGateRank);
                    Tensor ctrl_gf_t = slice_t(rs.ctrl_gf, 2 * kHiddenSize);
                    ops::inkling2_attn_res_loop_ctrl_moe_router_fused(
                        m_srcs, cur_blocks + 1, lw.attn_res_mlp_query, msg3, lw.ctrl_mlp.down,
                        lw.ctrl_mlp.gain_forget, lw.mlp_norm, lw.router_weight, lw.router_bias,
                        kRouteScale, kRmsNormEps, q_tmp, ctrl_z_t, ctrl_h_t, ctrl_gf_t,
                        rs.ctrl_done, mlp_t, rs.moe_sc, s, prep_mode);
                }

                // Sparse MoE (NVFP4 layers 0..19, MXFP8 layers 20..23)
                // At T in [1..4] on qualified TP2 SM70, fuses w2 directly with TP2 AR + mlp_sconv + residual!
                ops::Inkling2Tp2ArSconvArgs moe_ar{};
                const ops::Inkling2Tp2ArSconvArgs* moe_ar_ptr = nullptr;
                Tensor& moe_dst                               = fuse_moe_ar ? cur_pair[r] : moe_pair[r];
                if (fuse_moe_ar) {
                    moe_ar.pkt_local      = rs.fused_tp2_pkt.data;
                    moe_ar.pkt_peer       = ranks_[static_cast<std::size_t>(1 - r)].fused_tp2_pkt.data;
                    moe_ar.sconv_weight   = lw.mlp_sconv.data;
                    moe_ar.state_pool     = sconv_base + mlp_off;
                    moe_ar.verify_pool    = (mode == ForwardMode::Verify) ? (verify_base + mlp_off) : nullptr;
                    moe_ar.lane_ids       = batch_lanes;
                    moe_ar.lane_stride    = lane_sconv_stride;
                    moe_ar.max_verify_len = kMtpMaxBlockSize;
                    moe_ar.residual_add   = ffn_t.data;
                    moe_ar_ptr            = &moe_ar;
                }
                if (lw.is_nvfp4) {
                    ops::inkling2_moe_nvfp4_forward(mlp_t, lw.w13_codes, lw.w13_scales, lw.w13_amax,
                                                    lw.w13_denom, lw.w2_codes, lw.w2_scales,
                                                    lw.w2_amax, lw.w2_denom, rs.model->moe_slabs,
                                                    kMlpGateSoftcap, kMlpUpSoftcap, rs.moe_sc,
                                                    moe_dst, s, fuse_moe_prep, fuse_moe_cast,
                                                    moe_ar_ptr);
                } else {
                    ops::inkling2_moe_mxfp8_forward(mlp_t, lw.w13_codes, lw.w13_scales, lw.w2_codes,
                                                    lw.w2_scales, rs.model->moe_slabs,
                                                    kMlpGateSoftcap, kMlpUpSoftcap, rs.moe_sc,
                                                    moe_dst, s, fuse_moe_prep, fuse_moe_cast,
                                                    moe_ar_ptr);
                }
            }
            if (is_block_boundary) { ++num_blocks; }

            // TP2 AllReduce + mlp_sconv + fused residual add with ffn_inp -> cur (FUSED for Decode & Verify!)
            if (fuse_moe_ar) {
                // Already fused directly into MoE w2 epilogue above!
            } else if (can_fuse_tp2_ar_sconv_decode) {
                for (int r = 0; r < 2; ++r) {
                    auto& rs       = ranks_[static_cast<std::size_t>(r)];
                    const auto& lw = rs.model->layers[static_cast<std::size_t>(ip)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    Tensor ffn_t = slice_t(rs.ffn_inp, kHiddenSize);
                    Tensor partial_src =
                        fuse_moe_cast ? Tensor(rs.moe_sc.accum_f32, DType::FP32, {kHiddenSize, T})
                                      : moe_pair[r];
                    ops::inkling2_tp2_packet_allreduce_sconv_decode(
                        partial_src, peer_events_->packet_storage(r),
                        peer_events_->packet_storage(1 - r), peer_events_->packet_capacity_bytes(),
                        lw.mlp_sconv, static_cast<float*>(rs.sconv_state.data) + mlp_off,
                        rs.dec_meta->batch_lanes, batch_size,
                        lane_sconv_stride, cur_pair[r], &ffn_t, nullptr, nullptr, rs.dev->stream);
                }
            } else if (can_fuse_tp2_ar_sconv_verify) {
                for (int r = 0; r < 2; ++r) {
                    auto& rs       = ranks_[static_cast<std::size_t>(r)];
                    const auto& lw = rs.model->layers[static_cast<std::size_t>(ip)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    Tensor ffn_t = slice_t(rs.ffn_inp, kHiddenSize);
                    Tensor partial_src =
                        fuse_moe_cast ? Tensor(rs.moe_sc.accum_f32, DType::FP32, {kHiddenSize, T})
                                      : moe_pair[r];
                    ops::inkling2_tp2_packet_allreduce_sconv_verify(
                        partial_src, peer_events_->packet_storage(r),
                        peer_events_->packet_storage(1 - r), peer_events_->packet_capacity_bytes(),
                        lw.mlp_sconv, static_cast<const float*>(rs.sconv_state.data) + mlp_off,
                        static_cast<float*>(rs.sconv_verify.data) + mlp_off,
                        rs.dec_meta->batch_lanes, batch_size,
                        q_per_lane, lane_sconv_stride, kMtpMaxBlockSize, cur_pair[r], &ffn_t,
                        nullptr, nullptr, rs.dev->stream);
                }
            } else {
                allreduce_bf16(moe_pair, ar_pair);

                // --- Part C: mlp_sconv + fused residual add with ffn_inp -> cur ---
                for (int r = 0; r < tp_; ++r) {
                    auto& rs     = ranks_[static_cast<std::size_t>(r)];
                    const auto& lw = rs.model->layers[static_cast<std::size_t>(ip)];
                    cudaStream_t s = rs.dev->stream;
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));

                    Tensor ffn_t = slice_t(rs.ffn_inp, kHiddenSize);
                    float* sconv_base  = static_cast<float*>(rs.sconv_state.data);
                    float* verify_base = mtp_enabled_ ? static_cast<float*>(rs.sconv_verify.data) : nullptr;
                    const auto* batch_lanes =
                        (mode == ForwardMode::Prefill)
                            ? static_cast<const std::int32_t*>(rs.round_batch_lanes.data)
                            : rs.dec_meta->batch_lanes;

                    if (mode == ForwardMode::Prefill) {
                        float* lane_st = sconv_base + static_cast<std::size_t>(prefill_lane) * lane_sconv_stride;
                        ops::inkling2_sconv_static_prefill(moe_pair[r], lw.mlp_sconv, lane_st + mlp_off,
                                                           cur_pair[r], &ffn_t, s);
                    } else if (mode == ForwardMode::Decode) {
                        ops::inkling2_sconv_static_decode(moe_pair[r], lw.mlp_sconv,
                                                          sconv_base + mlp_off, batch_lanes, batch_size,
                                                          cur_pair[r], &ffn_t, s, lane_sconv_stride);
                    } else {
                        ops::inkling2_sconv_static_verify(moe_pair[r], lw.mlp_sconv,
                                                          sconv_base + mlp_off, verify_base + mlp_off,
                                                          batch_lanes, batch_size, q_per_lane,
                                                          cur_pair[r], &ffn_t, s, lane_sconv_stride,
                                                          kMtpMaxBlockSize);
                    }
                }
            }
        };

        // ---- Execute 48 logical layers ----
        int il = 0;
        // 1. Prelude: ip = 0..5
        for (int ip = 0; ip < kCoreStart; ++ip) { run_logical_layer(il++, ip, false, 0); }

        // Save prelude state (cur -> prelude; blocks[0] stays invariant across passes!)
        for (int r = 0; r < tp_; ++r) {
            auto& rs = ranks_[static_cast<std::size_t>(r)];
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            CUDA_CHECK(cudaMemcpyAsync(rs.prelude.data, rs.cur.data,
                                       static_cast<std::size_t>(T) * kHiddenSize * 2,
                                       cudaMemcpyDeviceToDevice, rs.dev->stream));
        }

        // 2. Looped Core: 3 passes over ip = 6..17
        for (int pass = 0; pass < kNumPasses; ++pass) {
            if (pass > 0) {
                // bank0 = blocks[2], bank_out = cur, cur = prelude in ONE vectorized launch (replaces 3 D2D copies)!
                for (int r = 0; r < tp_; ++r) {
                    auto& rs = ranks_[static_cast<std::size_t>(r)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    Tensor blk2_t     = slice_t(rs.blocks[2], kHiddenSize);
                    Tensor prelude_t  = slice_t(rs.prelude, kHiddenSize);
                    Tensor bank0_t    = slice_t(rs.bank0, kHiddenSize);
                    Tensor bank_out_t = slice_t(rs.bank_out, kHiddenSize);
                    ops::inkling2_swap_pass_banks(blk2_t, prelude_t, cur_pair[r], bank0_t,
                                                  bank_out_t, rs.dev->stream);
                }
                num_blocks = 1;
            }
            for (int ip = kCoreStart; ip < kCoreEnd; ++ip) {
                run_logical_layer(il++, ip, pass > 0, ip - kCoreStart);
            }
        }

        // 3. Epilogue: ip = 18..23
        for (int ip = kCoreEnd; ip < kNumPhysLayers; ++ip) { run_logical_layer(il++, ip, false, 0); }

        // 4. Final Output AttnRes + Final RMSNorm (fused!) + optional MTP capture slot 3 (layer 48)
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));

            const void* srcs[5] = {rs.blocks[0].data, rs.blocks[1].data, rs.blocks[2].data,
                                   rs.blocks[3].data, rs.cur.data};
            const void* nw[1]   = {rs.model->final_norm.data};
            void* outs[1]       = {rs.final_h.data};
            ops::inkling2_attn_res_mix(srcs, 5, rs.model->attn_res_out_query, nw, outs, 1,
                                       kHiddenSize, T, kRmsNormEps, s);

            if (capture_mtp) {
                Tensor fh(rs.final_h.data, DType::BF16, {kHiddenSize, T});
                Tensor caps(rs.mtp_target_caps.data, DType::BF16, {kHiddenSize, 4, T});
                ops::inkling2_mtp_capture_slot(fh, caps, 3, s);
            }
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));
    }

    // ---- Output Head + Greedy Argmax (replicated to round_winner_ids on rank 0/1) ----
    void run_unembed_greedy(int num_rows, int src_row_offset) {
        std::array<Tensor, 2> vals{}, ids{}, outs{};
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            Tensor h_in(static_cast<std::byte*>(rs.final_h.data) +
                            static_cast<std::size_t>(src_row_offset) * kHiddenSize * 2,
                        DType::BF16, {kHiddenSize, num_rows});
            vals[r] = Tensor(rs.round_local_max_val.data, DType::FP32, {1, num_rows});
            ids[r]  = Tensor(rs.round_local_max_id.data, DType::I32, {1, num_rows});
            outs[r] = Tensor(rs.round_winner_ids.data, DType::I32, {num_rows});

            // Fused unembed + exact monotonic softcap argmax (zero FP32 logits written for ALL T!)
            const Tensor* oh_scales =
                (rs.model->output_head_scales.data != nullptr) ? &rs.model->output_head_scales
                                                               : nullptr;
            ops::inkling2_unembed_project(h_in, rs.model->output_head, kFinalLogitSoftcap,
                                          rs.model->valid_rows, nullptr, &vals[r], &ids[r], s,
                                          oh_scales);
            if (tp_ == 1) {
                CUDA_CHECK(cudaMemcpyAsync(outs[0].data, ids[0].data,
                                           static_cast<std::size_t>(num_rows) * sizeof(std::int32_t),
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
        if (tp_ == 2) {
            if (can_packet_argmax_ &&
                static_cast<std::size_t>(num_rows) <= ops::kInkling2ArgmaxPktMaxCols) {
                for (int r = 0; r < 2; ++r) {
                    auto& rs = ranks_[static_cast<std::size_t>(r)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    ops::inkling2_tp2_packet_allreduce_argmax(
                        vals[r], ids[r], rs.argmax_tp2_pkt.data,
                        ranks_[static_cast<std::size_t>(1 - r)].argmax_tp2_pkt.data, r,
                        rs.model->vocab_rows, outs[r], rs.dev->stream);
                }
            } else {
                Tensor gv(ranks_[0].round_gather_vals.data, DType::FP32, {2, num_rows});
                Tensor gi(ranks_[0].round_gather_ids.data, DType::I32, {2, num_rows});
                ops::allreduce_argmax(std::span<const Tensor>(vals.data(), 2),
                                      std::span<const Tensor>(ids.data(), 2),
                                      std::span<const Tensor>(outs.data(), 2), gv, gi,
                                      ranks_[0].model->vocab_rows, ec_, *peer_events_);
            }
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));
    }

    // ---- Output Head + Direct Fused BF16 Logits + Gather to Rank 0 (CUDA-Graph-capturable!) ----
    void run_unembed_bf16_gather(int num_rows, int src_row_offset) {
        std::array<Tensor, 2> bf16_shards{};
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            Tensor h_in(static_cast<std::byte*>(rs.final_h.data) +
                            static_cast<std::size_t>(src_row_offset) * kHiddenSize * 2,
                        DType::BF16, {kHiddenSize, num_rows});
            bf16_shards[r] = Tensor(rs.logits_shard_bf16.data, DType::BF16,
                                    {rs.model->vocab_rows, num_rows});
            // Direct BF16 fused softcap + valid-cols mask (zero FP32 HBM round-trip, zero cast!)
            const Tensor* oh_scales =
                (rs.model->output_head_scales.data != nullptr) ? &rs.model->output_head_scales
                                                               : nullptr;
            ops::inkling2_unembed_project(h_in, rs.model->output_head, kFinalLogitSoftcap,
                                          rs.model->valid_rows, &bf16_shards[r], nullptr, nullptr, s,
                                          oh_scales);
        }

        Tensor full_logits(ranks_[0].logits_full_bf16.data, DType::BF16, {kPaddedVocabSize, num_rows});
        if (tp_ == 2) {
            ops::gather_columns_rank0(full_logits, std::span<const Tensor>(bf16_shards.data(), 2),
                                      ec_, *peer_events_);
        } else {
            CUDA_CHECK(cudaSetDevice(ranks_[0].dev->device));
            CUDA_CHECK(cudaMemcpyAsync(full_logits.data, bf16_shards[0].data, full_logits.bytes(),
                                       cudaMemcpyDeviceToDevice, ranks_[0].dev->stream));
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));
    }

    // ---- Stochastic Sampling / Logit Capture from Rank-0 Gathered BF16 Logits ----
    void sample_from_gathered_logits(std::span<const std::uint32_t> lanes, std::int32_t purpose,
                                     std::vector<TokenId>& out_tokens) {
        const int B = static_cast<int>(lanes.size());
        Tensor full_logits(ranks_[0].logits_full_bf16.data, DType::BF16, {kPaddedVocabSize, B});
        CUDA_CHECK(cudaSetDevice(ranks_[0].dev->device));
        cudaStream_t s0 = ranks_[0].dev->stream;

        if (logits_capture_enabled_ && B == 1) {
            captured_logits_bf16_.resize(kUnpaddedVocab);
            CUDA_CHECK(cudaMemcpyAsync(captured_logits_bf16_.data(), full_logits.data,
                                       kUnpaddedVocab * sizeof(std::uint16_t),
                                       cudaMemcpyDeviceToHost, s0));
        }

        std::vector<ops::SamplingConfig> cfgs(static_cast<std::size_t>(B));
        std::vector<std::int32_t> sample_pos(static_cast<std::size_t>(B));
        for (int b = 0; b < B; ++b) {
            const auto& st = lanes_[lanes[static_cast<std::size_t>(b)]];
            const auto& sp = st.options.sampling;
            cfgs[static_cast<std::size_t>(b)] = ops::SamplingConfig{
                .temperature       = sp.temperature,
                .top_k             = sp.top_k,
                .top_p             = sp.top_p,
                .min_p             = sp.min_p,
                .presence_penalty  = sp.presence_penalty,
                .frequency_penalty = sp.frequency_penalty,
                .seed              = sp.seed,
                .token_counts      = static_cast<std::int32_t*>(ranks_[0].token_counts.data) +
                                static_cast<std::size_t>(lanes[static_cast<std::size_t>(b)]) *
                                    kUnpaddedVocab,
            };
            sample_pos[static_cast<std::size_t>(b)] = static_cast<std::int32_t>(st.seq_len);
        }

        CUDA_CHECK(cudaMemcpyAsync(ranks_[0].round_sampling_cfg.data, cfgs.data(),
                                   cfgs.size() * sizeof(ops::SamplingConfig),
                                   cudaMemcpyHostToDevice, s0));
        CUDA_CHECK(cudaMemcpyAsync(ranks_[0].round_sample_pos.data, sample_pos.data(),
                                   sample_pos.size() * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, s0));

        Tensor sampled_t(ranks_[0].round_sampled_ids.data, DType::I32, {B});
        Tensor spos_t(ranks_[0].round_sample_pos.data, DType::I32, {B});
        ranks_[0].sample_ws->reset();
        ops::sample(full_logits, sampled_t, kUnpaddedVocab,
                    static_cast<const ops::SamplingConfig*>(ranks_[0].round_sampling_cfg.data),
                    spos_t, purpose, *ranks_[0].sample_ws, s0);

        out_tokens.resize(static_cast<std::size_t>(B));
        CUDA_CHECK(cudaMemcpyAsync(out_tokens.data(), sampled_t.data,
                                   static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, s0));
        ranks_[0].dev->synchronize();
    }

    // ---- Append `count` target captures starting at `cap_offset` in mtp_target_caps into lane's DFlash2 KV ----
    void append_dflash_ctx_from_caps(std::uint32_t lane, int cap_offset, int count,
                                     std::uint32_t start_pos) {
        if (!dflash_enabled_ || count <= 0) { return; }
        std::vector<std::int32_t> h_pos(static_cast<std::size_t>(count));
        std::vector<std::int32_t> h_lanes(static_cast<std::size_t>(count),
                                          static_cast<std::int32_t>(lane));
        for (int i = 0; i < count; ++i) {
            h_pos[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(start_pos) + i;
        }
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_positions.data, h_pos.data(),
                                       h_pos.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                       s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_tok_lanes.data, h_lanes.data(),
                                       h_lanes.size() * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, s));

            Tensor flat_caps(static_cast<std::byte*>(rs.mtp_target_caps.data) +
                                 static_cast<std::size_t>(cap_offset) * 4 * kHiddenSize * 2,
                             DType::BF16, {4 * kHiddenSize, count});
            Tensor ctx_h(rs.dflash_ctx_h.data, DType::BF16, {kHiddenSize, count});
            ops::inkling2_bf16_linear(flat_caps, rs.model->dflash.fc, ctx_h, s);
            ops::inkling2_rmsnorm(ctx_h, &rs.model->dflash.hidden_norm, ctx_h, kRmsNormEps, s);

            const std::int32_t kv2_dim    = 2 * rs.model->num_kv_heads * kDFlashHeadDim;
            const std::size_t kv_ctx_bytes =
                static_cast<std::size_t>(count) * static_cast<std::size_t>(kv2_dim) * 2;
            auto* kv_base = static_cast<std::byte*>(rs.dflash_kv_ctx.data);
            std::array<Tensor, kDFlashNumLayers> kv_ctx{};
            const Tensor* kv_ptrs[kDFlashNumLayers]{};
            const Tensor* kn_ptrs[kDFlashNumLayers]{};
            ops::Inkling2KvTarget kvt[kDFlashNumLayers]{};
            for (int li = 0; li < kDFlashNumLayers; ++li) {
                kv_ctx[static_cast<std::size_t>(li)] = Tensor(
                    kv_base + static_cast<std::size_t>(li) * kv_ctx_bytes, DType::BF16,
                    {kv2_dim, count});
                kv_ptrs[li] = &kv_ctx[static_cast<std::size_t>(li)];
                kn_ptrs[li] = &rs.model->dflash.layers[static_cast<std::size_t>(li)].k_norm;
                kvt[li]     = make_dflash_kv_target(rs, li);
            }
            const auto& dl = rs.model->dflash.layers;
            ops::inkling2_bf16_linear_5way(
                ctx_h, dl[0].kv_proj, kv_ctx[0], ctx_h, dl[1].kv_proj, kv_ctx[1], ctx_h,
                dl[2].kv_proj, kv_ctx[2], ctx_h, dl[3].kv_proj, kv_ctx[3], ctx_h, dl[4].kv_proj,
                kv_ctx[4], s);
            ops::inkling2_dflash_ctx_kv_write_5(
                kv_ptrs, kn_ptrs, kvt, static_cast<const std::int32_t*>(rs.round_positions.data),
                static_cast<const std::int32_t*>(rs.round_tok_lanes.data), count,
                rs.model->num_kv_heads, kDFlashRopeTheta, kRmsNormEps, s);
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));
    }

    // ---- Append `count` target captures starting at `cap_offset` in mtp_target_caps into lane's MTP KV ----
    void append_mtp_ctx_from_caps(std::uint32_t lane, int cap_offset, int count,
                                  std::uint32_t start_pos) {
        if (!mtp_enabled_ || count <= 0) { return; }
        if (dflash_enabled_) {
            append_dflash_ctx_from_caps(lane, cap_offset, count, start_pos);
            return;
        }
        std::vector<std::int32_t> h_pos(static_cast<std::size_t>(count));
        std::vector<std::int32_t> h_lanes(static_cast<std::size_t>(count),
                                          static_cast<std::int32_t>(lane));
        for (int i = 0; i < count; ++i) {
            h_pos[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(start_pos) + i;
        }
        auto& st = lanes_[lane];
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            ensure_kv_tokens(st.mtp_kv_alloc[static_cast<std::size_t>(r)],
                             start_pos + static_cast<std::uint32_t>(count), s);
            CUDA_CHECK(cudaMemcpyAsync(rs.round_positions.data, h_pos.data(),
                                       h_pos.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                       s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_tok_lanes.data, h_lanes.data(),
                                       h_lanes.size() * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, s));

            Tensor caps_slice(static_cast<std::byte*>(rs.mtp_target_caps.data) +
                                  static_cast<std::size_t>(cap_offset) * 4 * kHiddenSize * 2,
                              DType::BF16, {kHiddenSize, 4, count});
            Tensor ctx_h(rs.mtp_ctx_h.data, DType::BF16, {kHiddenSize, count});
            Tensor kv_ctx(rs.mtp_kv_ctx.data, DType::BF16,
                          {2 * rs.model->num_kv_heads * kHeadDim, count});

            for (int li = 0; li < kMtpNumLayers; ++li) {
                const auto& ml = rs.model->mtp.layers[static_cast<std::size_t>(li)];
                ops::inkling2_mtp_mix_rmsnorm(caps_slice, rs.model->mtp.fuse_weight, li,
                                              ml.dflare_norm, kRmsNormEps, ctx_h, s);
                ops::inkling2_bf16_linear(ctx_h, ml.kv_ctx, kv_ctx, s);
                ops::inkling2_mtp_ctx_kv_write(
                    kv_ctx, ml.k_norm_ctx, static_cast<const std::int32_t*>(rs.round_positions.data),
                    static_cast<const std::int32_t*>(rs.round_tok_lanes.data), count,
                    rs.model->num_kv_heads, kMtpRopeTheta, kRmsNormEps, make_mtp_kv_target(rs, li),
                    s);
            }

            // Update lane's f_rnn from the last accepted token's capture!
            Tensor last_cap(static_cast<std::byte*>(rs.mtp_target_caps.data) +
                                static_cast<std::size_t>(cap_offset + count - 1) * 4 * kHiddenSize * 2,
                            DType::BF16, {kHiddenSize, 4, 1});
            Tensor frnn_dst(static_cast<std::byte*>(rs.mtp_f_rnn.data) +
                                static_cast<std::size_t>(lane) * kHiddenSize * 2,
                            DType::BF16, {kHiddenSize, 1});
            ops::inkling2_mtp_mix_rmsnorm(last_cap, rs.model->mtp.fuse_weight, 3,
                                          rs.model->mtp.markov_dflare_norm, kRmsNormEps, frnn_dst,
                                          s);
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));
    }

    // ---- Batched append of accepted target captures for multiple continuing lanes (DFlash2) ----
    void append_dflash_ctx_from_caps_batch(const std::vector<std::uint32_t>& lanes,
                                           const std::vector<int>& cap_offsets,
                                           const std::vector<int>& counts,
                                           const std::vector<std::uint32_t>& start_positions) {
        if (!dflash_enabled_ || lanes.empty()) { return; }
        const int num_lanes = static_cast<int>(lanes.size());
        int total_count     = 0;
        for (int i = 0; i < num_lanes; ++i) { total_count += counts[static_cast<std::size_t>(i)]; }
        if (total_count <= 0) { return; }

        const bool use_pinned = (total_count <= PinnedRoundIO::kMaxT);
        std::vector<std::int32_t> v_src_idx, v_pos, v_tok_lanes;
        std::int32_t* h_src_idx   = nullptr;
        std::int32_t* h_pos       = nullptr;
        std::int32_t* h_tok_lanes = nullptr;
        if (use_pinned) {
            h_src_idx   = pinned_io_->ctx_src_idx;
            h_pos       = pinned_io_->ctx_pos;
            h_tok_lanes = pinned_io_->ctx_tok_lanes;
        } else {
            v_src_idx.resize(static_cast<std::size_t>(total_count));
            v_pos.resize(static_cast<std::size_t>(total_count));
            v_tok_lanes.resize(static_cast<std::size_t>(total_count));
            h_src_idx   = v_src_idx.data();
            h_pos       = v_pos.data();
            h_tok_lanes = v_tok_lanes.data();
        }

        int n_tok = 0;
        for (int b = 0; b < num_lanes; ++b) {
            const std::uint32_t l  = lanes[static_cast<std::size_t>(b)];
            const int cap_off      = cap_offsets[static_cast<std::size_t>(b)];
            const int cnt          = counts[static_cast<std::size_t>(b)];
            const std::uint32_t sp = start_positions[static_cast<std::size_t>(b)];
            for (int i = 0; i < cnt; ++i) {
                h_src_idx[n_tok]   = cap_off + i;
                h_pos[n_tok]       = static_cast<std::int32_t>(sp) + i;
                h_tok_lanes[n_tok] = static_cast<std::int32_t>(l);
                ++n_tok;
            }
        }

        const std::size_t tok_bytes = static_cast<std::size_t>(n_tok) * sizeof(std::int32_t);
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_mtp_src_idx.data, h_src_idx, tok_bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_positions.data, h_pos, tok_bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_tok_lanes.data, h_tok_lanes, tok_bytes,
                                       cudaMemcpyHostToDevice, s));

            Tensor flat_caps(rs.dflash_flat_caps.data, DType::BF16, {4 * kHiddenSize, n_tok});
            Tensor ctx_h(rs.dflash_ctx_h.data, DType::BF16, {kHiddenSize, n_tok});
            ops::inkling2_dflash_gather_caps(
                rs.mtp_target_caps, static_cast<const std::int32_t*>(rs.round_mtp_src_idx.data),
                n_tok, flat_caps, s);
            ops::inkling2_bf16_linear(flat_caps, rs.model->dflash.fc, ctx_h, s);
            ops::inkling2_rmsnorm(ctx_h, &rs.model->dflash.hidden_norm, ctx_h, kRmsNormEps, s);

            const std::int32_t kv2_dim    = 2 * rs.model->num_kv_heads * kDFlashHeadDim;
            const std::size_t kv_ctx_bytes =
                static_cast<std::size_t>(n_tok) * static_cast<std::size_t>(kv2_dim) * 2;
            auto* kv_base = static_cast<std::byte*>(rs.dflash_kv_ctx.data);
            std::array<Tensor, kDFlashNumLayers> kv_ctx{};
            const Tensor* kv_ptrs[kDFlashNumLayers]{};
            const Tensor* kn_ptrs[kDFlashNumLayers]{};
            ops::Inkling2KvTarget kvt[kDFlashNumLayers]{};
            for (int li = 0; li < kDFlashNumLayers; ++li) {
                kv_ctx[static_cast<std::size_t>(li)] = Tensor(
                    kv_base + static_cast<std::size_t>(li) * kv_ctx_bytes, DType::BF16,
                    {kv2_dim, n_tok});
                kv_ptrs[li] = &kv_ctx[static_cast<std::size_t>(li)];
                kn_ptrs[li] = &rs.model->dflash.layers[static_cast<std::size_t>(li)].k_norm;
                kvt[li]     = make_dflash_kv_target(rs, li);
            }
            const auto& dl = rs.model->dflash.layers;
            ops::inkling2_bf16_linear_5way(
                ctx_h, dl[0].kv_proj, kv_ctx[0], ctx_h, dl[1].kv_proj, kv_ctx[1], ctx_h,
                dl[2].kv_proj, kv_ctx[2], ctx_h, dl[3].kv_proj, kv_ctx[3], ctx_h, dl[4].kv_proj,
                kv_ctx[4], s);
            ops::inkling2_dflash_ctx_kv_write_5(
                kv_ptrs, kn_ptrs, kvt, static_cast<const std::int32_t*>(rs.round_positions.data),
                static_cast<const std::int32_t*>(rs.round_tok_lanes.data), n_tok,
                rs.model->num_kv_heads, kDFlashRopeTheta, kRmsNormEps, s);
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));
    }

    // ---- Batched append of accepted target captures for multiple continuing lanes in ONE GPU pass ----
    void append_mtp_ctx_from_caps_batch(const std::vector<std::uint32_t>& lanes,
                                        const std::vector<int>& cap_offsets,
                                        const std::vector<int>& counts,
                                        const std::vector<std::uint32_t>& start_positions) {
        if (!mtp_enabled_ || lanes.empty()) { return; }
        if (dflash_enabled_) {
            append_dflash_ctx_from_caps_batch(lanes, cap_offsets, counts, start_positions);
            return;
        }
        const int num_lanes = static_cast<int>(lanes.size());
        int total_count     = 0;
        for (int i = 0; i < num_lanes; ++i) { total_count += counts[static_cast<std::size_t>(i)]; }
        if (total_count <= 0) { return; }

        const bool use_pinned =
            (total_count <= PinnedRoundIO::kMaxT && num_lanes <= PinnedRoundIO::kMaxB);
        std::vector<std::int32_t> v_src_idx, v_pos, v_tok_lanes, v_last_src, v_last_dst;
        std::int32_t* h_src_idx   = nullptr;
        std::int32_t* h_pos       = nullptr;
        std::int32_t* h_tok_lanes = nullptr;
        std::int32_t* h_last_src  = nullptr;
        std::int32_t* h_last_dst  = nullptr;
        if (use_pinned) {
            h_src_idx   = pinned_io_->ctx_src_idx;
            h_pos       = pinned_io_->ctx_pos;
            h_tok_lanes = pinned_io_->ctx_tok_lanes;
            h_last_src  = pinned_io_->ctx_last_src;
            h_last_dst  = pinned_io_->ctx_last_dst;
        } else {
            v_src_idx.resize(static_cast<std::size_t>(total_count));
            v_pos.resize(static_cast<std::size_t>(total_count));
            v_tok_lanes.resize(static_cast<std::size_t>(total_count));
            v_last_src.resize(static_cast<std::size_t>(num_lanes));
            v_last_dst.resize(static_cast<std::size_t>(num_lanes));
            h_src_idx   = v_src_idx.data();
            h_pos       = v_pos.data();
            h_tok_lanes = v_tok_lanes.data();
            h_last_src  = v_last_src.data();
            h_last_dst  = v_last_dst.data();
        }

        int n_tok        = 0;
        int active_lanes = 0;
        for (int b = 0; b < num_lanes; ++b) {
            const std::uint32_t l  = lanes[static_cast<std::size_t>(b)];
            const int cap_off      = cap_offsets[static_cast<std::size_t>(b)];
            const int cnt          = counts[static_cast<std::size_t>(b)];
            const std::uint32_t sp = start_positions[static_cast<std::size_t>(b)];
            if (cnt <= 0) { continue; }
            for (int i = 0; i < cnt; ++i) {
                h_src_idx[n_tok]   = cap_off + i;
                h_pos[n_tok]       = static_cast<std::int32_t>(sp) + i;
                h_tok_lanes[n_tok] = static_cast<std::int32_t>(l);
                ++n_tok;
            }
            h_last_src[active_lanes] = cap_off + cnt - 1;
            h_last_dst[active_lanes] = static_cast<std::int32_t>(l);
            ++active_lanes;
        }

        const std::size_t tok_bytes = static_cast<std::size_t>(n_tok) * sizeof(std::int32_t);
        const std::size_t act_bytes = static_cast<std::size_t>(active_lanes) * sizeof(std::int32_t);
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));

            for (int b = 0; b < num_lanes; ++b) {
                const std::uint32_t l  = lanes[static_cast<std::size_t>(b)];
                const int cnt          = counts[static_cast<std::size_t>(b)];
                const std::uint32_t sp = start_positions[static_cast<std::size_t>(b)];
                if (cnt > 0) {
                    ensure_kv_tokens(lanes_[l].mtp_kv_alloc[static_cast<std::size_t>(r)],
                                     sp + static_cast<std::uint32_t>(cnt), s);
                }
            }

            CUDA_CHECK(cudaMemcpyAsync(rs.round_mtp_src_idx.data, h_src_idx, tok_bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_positions.data, h_pos, tok_bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_tok_lanes.data, h_tok_lanes, tok_bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_mtp_last_src.data, h_last_src, act_bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_mtp_last_dst.data, h_last_dst, act_bytes,
                                       cudaMemcpyHostToDevice, s));

            const std::size_t ctx_h_bytes =
                static_cast<std::size_t>(total_count) * kHiddenSize * 2;
            const std::int32_t kv2_dim    = 2 * rs.model->num_kv_heads * kHeadDim;
            const std::size_t kv_ctx_bytes =
                static_cast<std::size_t>(total_count) * static_cast<std::size_t>(kv2_dim) * 2;
            auto* ctx_h_base  = static_cast<std::byte*>(rs.mtp_ctx_h.data);
            auto* kv_ctx_base = static_cast<std::byte*>(rs.mtp_kv_ctx.data);

            Tensor ctx_h0(ctx_h_base + 0 * ctx_h_bytes, DType::BF16, {kHiddenSize, total_count});
            Tensor ctx_h1(ctx_h_base + 1 * ctx_h_bytes, DType::BF16, {kHiddenSize, total_count});
            Tensor ctx_h2(ctx_h_base + 2 * ctx_h_bytes, DType::BF16, {kHiddenSize, total_count});
            Tensor kv_ctx0(kv_ctx_base + 0 * kv_ctx_bytes, DType::BF16, {kv2_dim, total_count});
            Tensor kv_ctx1(kv_ctx_base + 1 * kv_ctx_bytes, DType::BF16, {kv2_dim, total_count});
            Tensor kv_ctx2(kv_ctx_base + 2 * kv_ctx_bytes, DType::BF16, {kv2_dim, total_count});

            const auto& ml0 = rs.model->mtp.layers[0];
            const auto& ml1 = rs.model->mtp.layers[1];
            const auto& ml2 = rs.model->mtp.layers[2];

            // 10 launches -> 3 launches: fused 3-layer+f_rnn mix -> triple kv_ctx linear -> fused 3-layer KV write!
            ops::inkling2_mtp_mix_rmsnorm_batch3_and_frnn(
                rs.mtp_target_caps, static_cast<const std::int32_t*>(rs.round_mtp_src_idx.data),
                total_count, static_cast<const std::int32_t*>(rs.round_mtp_last_src.data),
                static_cast<const std::int32_t*>(rs.round_mtp_last_dst.data), active_lanes,
                rs.model->mtp.fuse_weight, ml0.dflare_norm, ml1.dflare_norm, ml2.dflare_norm,
                rs.model->mtp.markov_dflare_norm, kRmsNormEps, ctx_h0, ctx_h1, ctx_h2, rs.mtp_f_rnn,
                s);
            ops::inkling2_bf16_linear_triple(ctx_h0, ml0.kv_ctx, kv_ctx0,
                                             ctx_h1, ml1.kv_ctx, kv_ctx1,
                                             ctx_h2, ml2.kv_ctx, kv_ctx2, s);
            ops::inkling2_mtp_ctx_kv_write_3(
                kv_ctx0, ml0.k_norm_ctx, make_mtp_kv_target(rs, 0),
                kv_ctx1, ml1.k_norm_ctx, make_mtp_kv_target(rs, 1),
                kv_ctx2, ml2.k_norm_ctx, make_mtp_kv_target(rs, 2),
                static_cast<const std::int32_t*>(rs.round_positions.data),
                static_cast<const std::int32_t*>(rs.round_tok_lanes.data), total_count,
                rs.model->num_kv_heads, kMtpRopeTheta, kRmsNormEps, s);
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));
    }

    // ---- DSpark Draft Block (3-layer non-causal MTP + D folded Markov steps) ----
    // Fully CUDA-Graph-capturable per (batch size B, active draft length D)!
    // When `use_resolve_meta` is true (B == 1, lane 0 fused resolve+draft), reads metadata from
    // `rs.res_draft_meta` and uses `rs.mtp_f_rnn` directly (zero extra H2D/D2D copies!).
    void run_dspark_draft_body(int B, int D, bool use_resolve_meta = false) {
        const int blk   = D + 1; // block_size = 1 anchor + D drafts (e.g. 2..8)
        const int blk_T = B * blk;
        const int drf_T = B * D;

        std::array<Tensor, 2> anchor_pair{}, ar_pair{}, attn_pair{}, mlp_pair{};
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            anchor_pair[r] = Tensor(rs.mtp_anchor_emb.data, DType::BF16, {kHiddenSize, B});
            ar_pair[r]     = Tensor(rs.ar_staging.data, DType::BF16, {kHiddenSize, blk_T});
            attn_pair[r]   = Tensor(rs.mtp_attn_out.data, DType::BF16, {kHiddenSize, blk_T});
            mlp_pair[r]    = Tensor(rs.mtp_mlp_out.data, DType::BF16, {kHiddenSize, blk_T});
        }
        std::array<Tensor, 2> ar_b_pair{};
        for (int r = 0; r < tp_; ++r) {
            ar_b_pair[r] = Tensor(ranks_[static_cast<std::size_t>(r)].ar_staging.data, DType::BF16,
                                  {kHiddenSize, B});
        }

        const bool can_fuse_mtp_tp2_ar_res =
            (tp_ == 2 && peer_events_.has_value() && peer_events_->packet_storage(0) != nullptr &&
             attn_pair[0].bytes() <= peer_events_->packet_capacity_bytes() &&
             (attn_pair[0].bytes() % 16 == 0));
        // Unfused 32tpr GEMM + TP2 packet AR+residual is ~2.1us/call faster than 256t fused MTP linear
        // (6 calls/round -> -13..18 us/rnd) while keeping the public op & unit test intact.
        constexpr bool fuse_mtp_linear_tp2_ar_res = false;

        // 1. Anchor embedding + AllReduce + embed_norm -> build block [anchor, mask, ..., mask]
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            void* anchor_ptr = use_resolve_meta
                                   ? static_cast<void*>(&rs.res_draft_meta->draft_anchor)
                                   : rs.round_anchor_ids.data;
            Tensor aids(anchor_ptr, DType::I32, {B});
            ops::inkling2_embed_gather_shard(aids, rs.model->embed, rs.model->vocab_off,
                                             rs.model->vocab_rows, anchor_pair[r], s);
        }
        allreduce_bf16(anchor_pair, ar_b_pair);
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            ops::inkling2_rmsnorm(anchor_pair[r], &rs.model->embed_norm, anchor_pair[r],
                                  kRmsNormEps, s);
            Tensor mtp_h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
            ops::inkling2_mtp_build_block_embed(anchor_pair[r], rs.model->mtp.mask_embed, B, blk,
                                                mtp_h_t, s);
        }

        // 2. Three DSpark MTP transformer layers
        for (int li = 0; li < kMtpNumLayers; ++li) {
            for (int r = 0; r < tp_; ++r) {
                auto& rs       = ranks_[static_cast<std::size_t>(r)];
                const auto& ml = rs.model->mtp.layers[static_cast<std::size_t>(li)];
                cudaStream_t s = rs.dev->stream;
                CUDA_CHECK(cudaSetDevice(rs.dev->device));

                Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor norm_t(rs.mtp_norm.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor qkv_t(rs.mtp_qkv.data, DType::BF16, {5120 / tp_, blk_T});
                Tensor q_t(rs.mtp_q.data, DType::BF16, {kHeadDim, rs.model->num_q_heads, blk_T});
                Tensor kb_t(rs.mtp_kb.data, DType::BF16, {kHeadDim, rs.model->num_kv_heads, blk_T});
                Tensor vb_t(rs.mtp_vb.data, DType::BF16, {kHeadDim, rs.model->num_kv_heads, blk_T});
                Tensor aval_t(rs.mtp_attn_val.data, DType::BF16,
                              {rs.model->num_q_heads * kHeadDim, blk_T});

                const auto* blk_pos_ptr =
                    use_resolve_meta ? rs.res_draft_meta->draft_blk_pos
                                     : static_cast<const std::int32_t*>(rs.round_positions.data);
                const auto* batch_lane_ptr =
                    use_resolve_meta ? &rs.res_draft_meta->draft_lane
                                     : static_cast<const std::int32_t*>(rs.round_batch_lanes.data);
                const auto* ctx_len_ptr =
                    use_resolve_meta ? &rs.res_draft_meta->draft_ctx_len
                                     : static_cast<const std::int32_t*>(rs.round_ctx_lens.data);

                ops::inkling2_rmsnorm(h_t, &ml.input_norm, norm_t, kRmsNormEps, s);
                ops::inkling2_bf16_linear(norm_t, ml.qkv, qkv_t, s);
                ops::inkling2_mtp_block_qkv_rope(
                    qkv_t, ml.q_norm, ml.k_norm, blk_pos_ptr, blk_T, rs.model->num_q_heads,
                    rs.model->num_kv_heads, kMtpRopeTheta, kRmsNormEps, q_t, kb_t, vb_t, s);
                ops::inkling2_mtp_block_attention(
                    q_t, kb_t, vb_t, make_mtp_kv_target(rs, li), batch_lane_ptr, ctx_len_ptr, B,
                    blk, rs.model->num_q_heads, rs.model->num_kv_heads, kSwaWindow, aval_t, s,
                    static_cast<float*>(rs.split_scratch.data), 16, rs.attn_split_done);
                if (!fuse_mtp_linear_tp2_ar_res) {
                    ops::inkling2_bf16_linear(aval_t, ml.o_proj, attn_pair[r], s);
                }
            }
            if (fuse_mtp_linear_tp2_ar_res) {
                for (int r = 0; r < 2; ++r) {
                    auto& rs       = ranks_[static_cast<std::size_t>(r)];
                    const auto& ml = rs.model->mtp.layers[static_cast<std::size_t>(li)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    Tensor aval_t(rs.mtp_attn_val.data, DType::BF16,
                                  {rs.model->num_q_heads * kHeadDim, blk_T});
                    Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
                    ops::inkling2_bf16_linear_tp2_ar_residual_small_t(
                        aval_t, ml.o_proj, rs.fused_tp2_pkt.data,
                        ranks_[static_cast<std::size_t>(1 - r)].fused_tp2_pkt.data, h_t,
                        rs.dev->stream);
                }
            } else if (can_fuse_mtp_tp2_ar_res) {
                for (int r = 0; r < 2; ++r) {
                    auto& rs = ranks_[static_cast<std::size_t>(r)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
                    ops::inkling2_tp2_packet_allreduce_residual(
                        attn_pair[r], peer_events_->packet_storage(r),
                        peer_events_->packet_storage(1 - r), peer_events_->packet_capacity_bytes(),
                        h_t, rs.dev->stream);
                }
            } else {
                allreduce_bf16(attn_pair, ar_pair);
            }

            for (int r = 0; r < tp_; ++r) {
                auto& rs       = ranks_[static_cast<std::size_t>(r)];
                const auto& ml = rs.model->mtp.layers[static_cast<std::size_t>(li)];
                cudaStream_t s = rs.dev->stream;
                CUDA_CHECK(cudaSetDevice(rs.dev->device));

                Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor norm_t(rs.mtp_norm.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor gu_t(rs.mtp_gate_up.data, DType::BF16, {(2 * kMtpInterSize) / tp_, blk_T});
                Tensor act_t(rs.mtp_mlp_act.data, DType::BF16, {kMtpInterSize / tp_, blk_T});

                if (!fuse_mtp_linear_tp2_ar_res && !can_fuse_mtp_tp2_ar_res) {
                    ops::residual_add(attn_pair[r], h_t, s);
                }
                ops::inkling2_rmsnorm(h_t, &ml.post_attention_norm, norm_t, kRmsNormEps, s);
                ops::inkling2_bf16_linear(norm_t, ml.gate_up, gu_t, s);
                ops::inkling2_silu_mul_packed(gu_t, act_t, s);
                if (!fuse_mtp_linear_tp2_ar_res) {
                    ops::inkling2_bf16_linear(act_t, ml.down_proj, mlp_pair[r], s);
                }
            }
            if (fuse_mtp_linear_tp2_ar_res) {
                for (int r = 0; r < 2; ++r) {
                    auto& rs       = ranks_[static_cast<std::size_t>(r)];
                    const auto& ml = rs.model->mtp.layers[static_cast<std::size_t>(li)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    Tensor act_t(rs.mtp_mlp_act.data, DType::BF16, {kMtpInterSize / tp_, blk_T});
                    Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
                    ops::inkling2_bf16_linear_tp2_ar_residual_small_t(
                        act_t, ml.down_proj, rs.fused_tp2_pkt.data,
                        ranks_[static_cast<std::size_t>(1 - r)].fused_tp2_pkt.data, h_t,
                        rs.dev->stream);
                }
            } else if (can_fuse_mtp_tp2_ar_res) {
                for (int r = 0; r < 2; ++r) {
                    auto& rs = ranks_[static_cast<std::size_t>(r)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
                    ops::inkling2_tp2_packet_allreduce_residual(
                        mlp_pair[r], peer_events_->packet_storage(r),
                        peer_events_->packet_storage(1 - r), peer_events_->packet_capacity_bytes(),
                        h_t, rs.dev->stream);
                }
            } else {
                allreduce_bf16(mlp_pair, ar_pair);
                for (int r = 0; r < tp_; ++r) {
                    auto& rs = ranks_[static_cast<std::size_t>(r)];
                    CUDA_CHECK(cudaSetDevice(rs.dev->device));
                    Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
                    ops::residual_add(mlp_pair[r], h_t, rs.dev->stream);
                }
            }
        }

        // 3. Fused Final MTP norm + extract draft_h + zero RNN state slot 0, then batched base_logits
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));

            Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
            Tensor draft_h(rs.mtp_draft_h.data, DType::BF16, {kHiddenSize, drf_T});
            Tensor base_log(rs.mtp_base_logits.data, DType::BF16, {rs.model->vocab_rows, drf_T});
            Tensor st_slot0(rs.mtp_rnn_state.data, DType::BF16, {kMtpMarkovRank, B});

            ops::inkling2_mtp_final_norm_extract_zero(h_t, rs.model->mtp.final_norm, kRmsNormEps, B,
                                                      blk, draft_h, st_slot0, s);
            const Tensor* oh_scales =
                (rs.model->output_head_scales.data != nullptr) ? &rs.model->output_head_scales
                                                               : nullptr;
            ops::inkling2_bf16_linear(draft_h, rs.model->output_head, base_log, s, nullptr, nullptr,
                                      oh_scales);
        }

        // 4. Autoregressive Folded Markov RNN (D steps: 0 .. D-1) using fused ping-pong step!
        // `cur` [H, B] holds compact batch f_rnn staged before graph launch.
        const std::size_t rnn_slot_bytes = static_cast<std::size_t>(B) * kMtpMarkovRank * 2;
        for (int step = 0; step < D; ++step) {
            std::array<Tensor, 2> vals{}, ids{}, outs{};
            for (int r = 0; r < tp_; ++r) {
                auto& rs       = ranks_[static_cast<std::size_t>(r)];
                cudaStream_t s = rs.dev->stream;
                CUDA_CHECK(cudaSetDevice(rs.dev->device));

                auto* st_base = static_cast<std::byte*>(rs.mtp_rnn_state.data);
                Tensor st_in(st_base + static_cast<std::size_t>(step & 1) * rnn_slot_bytes,
                             DType::BF16, {kMtpMarkovRank, B});
                Tensor st_out(st_base + static_cast<std::size_t>((step + 1) & 1) * rnn_slot_bytes,
                              DType::BF16, {kMtpMarkovRank, B});
                void* step0_anchor = use_resolve_meta
                                         ? static_cast<void*>(&rs.res_draft_meta->draft_anchor)
                                         : rs.round_anchor_ids.data;
                std::int32_t* draft_out_base =
                    use_resolve_meta ? (rs.dec_meta->token_ids + 1)
                                     : static_cast<std::int32_t*>(rs.round_draft_out.data);
                Tensor prev_t((step == 0) ? step0_anchor
                                          : static_cast<void*>(draft_out_base +
                                                               static_cast<std::size_t>(step - 1) * B),
                              DType::I32, {B});
                Tensor h_blk(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor frnn_b(use_resolve_meta ? rs.mtp_f_rnn.data : rs.cur.data, DType::BF16,
                              {kHiddenSize, B});
                Tensor lat_t(rs.mtp_rnn_latent.data, DType::BF16, {kMtpMarkovRank, B});

                ops::inkling2_mtp_markov_rnn_step(
                    st_in, prev_t, rs.model->mtp.markov_w1, h_blk, step + 1, blk, frnn_b,
                    rs.model->mtp.markov_rnn_proj_weight, rs.model->mtp.markov_rnn_proj_bias,
                    st_out, lat_t, s);

                // Strided Markov logits argmax directly on mtp_base_logits [vocab_rows, B * D] -> ZERO D2D copies!
                Tensor base_all(rs.mtp_base_logits.data, DType::BF16,
                                {rs.model->vocab_rows, drf_T});

                vals[r] = Tensor(rs.round_local_max_val.data, DType::FP32, {1, B});
                ids[r]  = Tensor(rs.round_local_max_id.data, DType::I32, {1, B});
                outs[r] = Tensor(draft_out_base + static_cast<std::size_t>(step) * B, DType::I32,
                                 {B});

                ops::inkling2_markov_logits_argmax_strided(base_all, lat_t, rs.mtp_fold_w,
                                                           rs.mtp_fold_b, rs.model->valid_rows,
                                                           D, step, vals[r], ids[r], s);
                if (tp_ == 1) {
                    CUDA_CHECK(cudaMemcpyAsync(outs[0].data, ids[0].data,
                                               static_cast<std::size_t>(B) * sizeof(std::int32_t),
                                               cudaMemcpyDeviceToDevice, s));
                }
            }
            if (tp_ == 2) {
                if (can_packet_argmax_ &&
                    static_cast<std::size_t>(B) <= ops::kInkling2ArgmaxPktMaxCols) {
                    for (int r = 0; r < 2; ++r) {
                        auto& rs = ranks_[static_cast<std::size_t>(r)];
                        CUDA_CHECK(cudaSetDevice(rs.dev->device));
                        ops::inkling2_tp2_packet_allreduce_argmax(
                            vals[r], ids[r], rs.argmax_tp2_pkt.data,
                            ranks_[static_cast<std::size_t>(1 - r)].argmax_tp2_pkt.data, r,
                            rs.model->vocab_rows, outs[r], rs.dev->stream);
                    }
                } else {
                    Tensor gv(ranks_[0].round_gather_vals.data, DType::FP32, {2, B});
                    Tensor gi(ranks_[0].round_gather_ids.data, DType::I32, {2, B});
                    ops::allreduce_argmax(std::span<const Tensor>(vals.data(), 2),
                                          std::span<const Tensor>(ids.data(), 2),
                                          std::span<const Tensor>(outs.data(), 2), gv, gi,
                                          ranks_[0].model->vocab_rows, ec_, *peer_events_);
                }
            }
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));
    }

    // ---- Inkling-2-Mini-DFlash2 Draft Block (5-layer SWA-2048 + 2-tap Dynamic Conv + Candidate Selector) ----
    // Fully Split-Graph-capturable (zero cross-GPU cudaEvents under TP2 P2P!) per (B, D).
    void run_dflash2_draft_body(int B, int D, bool use_resolve_meta = false) {
        const int blk      = D + 1;
        const int blk_T    = B * blk;
        const int drf_T    = B * D;
        const int df_num_q = kDFlashNumQHeads / tp_;
        const int df_q_dim = df_num_q * kDFlashHeadDim;

        std::array<Tensor, 2> anchor_pair{}, ar_b_pair{}, ar_pair{}, attn_pair{}, mlp_pair{};
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            anchor_pair[r] = Tensor(rs.mtp_anchor_emb.data, DType::BF16, {kHiddenSize, B});
            ar_b_pair[r]   = Tensor(rs.ar_staging.data, DType::BF16, {kHiddenSize, B});
            ar_pair[r]     = Tensor(rs.ar_staging.data, DType::BF16, {kHiddenSize, blk_T});
            attn_pair[r]   = Tensor(rs.mtp_attn_out.data, DType::BF16, {kHiddenSize, blk_T});
            mlp_pair[r]    = Tensor(rs.mtp_mlp_out.data, DType::BF16, {kHiddenSize, blk_T});
        }

        // 1. Target anchor embedding + AllReduce + embed_norm -> build block [anchor, mask(200056), ...]
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            void* anchor_ptr = use_resolve_meta
                                   ? static_cast<void*>(&rs.res_draft_meta->draft_anchor)
                                   : rs.round_anchor_ids.data;
            Tensor aids(anchor_ptr, DType::I32, {B});
            ops::inkling2_embed_gather_shard(aids, rs.model->embed, rs.model->vocab_off,
                                             rs.model->vocab_rows, anchor_pair[r], s);
        }
        allreduce_bf16(anchor_pair, ar_b_pair);
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            ops::inkling2_rmsnorm(anchor_pair[r], &rs.model->embed_norm, anchor_pair[r],
                                  kRmsNormEps, s);
            Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
            ops::inkling2_mtp_build_block_embed(anchor_pair[r], rs.dflash_mask_embed, B, blk, h_t,
                                                s);
        }

        // 2. Five DFlash2 transformer layers (all SWA-2048 with 2-tap dynamic grouped conv)
        for (int li = 0; li < kDFlashNumLayers; ++li) {
            for (int r = 0; r < tp_; ++r) {
                auto& rs       = ranks_[static_cast<std::size_t>(r)];
                const auto& dl = rs.model->dflash.layers[static_cast<std::size_t>(li)];
                cudaStream_t s = rs.dev->stream;
                CUDA_CHECK(cudaSetDevice(rs.dev->device));

                const std::int32_t kv2_dim = 2 * rs.model->num_kv_heads * kDFlashHeadDim;
                Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor norm_t(rs.mtp_norm.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor cdyn_t(rs.dflash_conv_dyn.data, DType::BF16, {kDFlashConvProjRows, blk_T});
                Tensor cin_t(rs.dflash_conv_in.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor q_raw_t(rs.dflash_q_raw.data, DType::BF16, {df_q_dim, blk_T});
                Tensor kv_raw_t(rs.dflash_kv_raw.data, DType::BF16, {kv2_dim, blk_T});
                Tensor q_t(rs.dflash_q.data, DType::BF16, {kDFlashHeadDim, df_num_q, blk_T});
                Tensor kb_t(rs.mtp_kb.data, DType::BF16,
                            {kDFlashHeadDim, rs.model->num_kv_heads, blk_T});
                Tensor vb_t(rs.mtp_vb.data, DType::BF16,
                            {kDFlashHeadDim, rs.model->num_kv_heads, blk_T});
                Tensor aval_t(rs.dflash_attn_val.data, DType::BF16, {df_q_dim, blk_T});

                const auto* blk_pos_ptr =
                    use_resolve_meta ? rs.res_draft_meta->draft_blk_pos
                                     : static_cast<const std::int32_t*>(rs.round_positions.data);
                const auto* batch_lane_ptr =
                    use_resolve_meta ? &rs.res_draft_meta->draft_lane
                                     : static_cast<const std::int32_t*>(rs.round_batch_lanes.data);
                const auto* ctx_len_ptr =
                    use_resolve_meta ? &rs.res_draft_meta->draft_ctx_len
                                     : static_cast<const std::int32_t*>(rs.round_ctx_lens.data);

                ops::inkling2_rmsnorm(h_t, &dl.input_norm, norm_t, kRmsNormEps, s);
                ops::inkling2_bf16_linear(norm_t, dl.attn_conv_proj, cdyn_t, s);
                ops::inkling2_dflash2_conv(norm_t, cdyn_t, dl.attn_conv_base, /*side=*/0, B, blk,
                                           cin_t, s);
                ops::inkling2_bf16_linear(cin_t, dl.q_proj, q_raw_t, s);
                ops::inkling2_bf16_linear(cin_t, dl.kv_proj, kv_raw_t, s);
                ops::inkling2_dflash_block_qkv_rope(q_raw_t, kv_raw_t, dl.q_norm, dl.k_norm,
                                                    blk_pos_ptr, blk_T, df_num_q,
                                                    rs.model->num_kv_heads, kDFlashRopeTheta,
                                                    kRmsNormEps, q_t, kb_t, vb_t, s);
                ops::inkling2_mtp_block_attention(
                    q_t, kb_t, vb_t, make_dflash_kv_target(rs, li), batch_lane_ptr, ctx_len_ptr, B,
                    blk, df_num_q, rs.model->num_kv_heads, kDFlashSwaWindow, aval_t, s,
                    static_cast<float*>(rs.split_scratch.data), 16, rs.attn_split_done,
                    /*per_query_swa=*/true);
                ops::inkling2_bf16_linear(aval_t, dl.o_proj, attn_pair[r], s);
            }
            // Max bytes <= 64 * 2304 * 2 = 288 KiB <= 640 KiB -> zero-event TP2 packet AllReduce!
            allreduce_bf16(attn_pair, ar_pair);

            for (int r = 0; r < tp_; ++r) {
                auto& rs       = ranks_[static_cast<std::size_t>(r)];
                const auto& dl = rs.model->dflash.layers[static_cast<std::size_t>(li)];
                cudaStream_t s = rs.dev->stream;
                CUDA_CHECK(cudaSetDevice(rs.dev->device));

                Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor norm_t(rs.mtp_norm.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor cdyn_t(rs.dflash_conv_dyn.data, DType::BF16, {kDFlashConvProjRows, blk_T});
                Tensor cin_t(rs.dflash_conv_in.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor gu_t(rs.dflash_gate_up.data, DType::BF16,
                            {(2 * kDFlashInterSize) / tp_, blk_T});
                Tensor act_t(rs.dflash_mlp_act.data, DType::BF16, {kDFlashInterSize / tp_, blk_T});

                // Side-1 attention conv + residual add fused directly into h_t!
                ops::inkling2_dflash2_conv(attn_pair[r], cdyn_t, dl.attn_conv_base, /*side=*/1, B,
                                           blk, h_t, s, &h_t);
                ops::inkling2_rmsnorm(h_t, &dl.post_attention_norm, norm_t, kRmsNormEps, s);
                ops::inkling2_bf16_linear(norm_t, dl.mlp_conv_proj, cdyn_t, s);
                ops::inkling2_dflash2_conv(norm_t, cdyn_t, dl.mlp_conv_base, /*side=*/0, B, blk,
                                           cin_t, s);
                ops::inkling2_bf16_linear(cin_t, dl.gate_up, gu_t, s);
                ops::inkling2_silu_mul_packed(gu_t, act_t, s);
                ops::inkling2_bf16_linear(act_t, dl.down_proj, mlp_pair[r], s);
            }
            allreduce_bf16(mlp_pair, ar_pair);

            for (int r = 0; r < tp_; ++r) {
                auto& rs       = ranks_[static_cast<std::size_t>(r)];
                const auto& dl = rs.model->dflash.layers[static_cast<std::size_t>(li)];
                cudaStream_t s = rs.dev->stream;
                CUDA_CHECK(cudaSetDevice(rs.dev->device));
                Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
                Tensor cdyn_t(rs.dflash_conv_dyn.data, DType::BF16, {kDFlashConvProjRows, blk_T});
                // Side-1 MLP conv + residual add fused directly into h_t!
                ops::inkling2_dflash2_conv(mlp_pair[r], cdyn_t, dl.mlp_conv_base, /*side=*/1, B,
                                           blk, h_t, s, &h_t);
            }
        }

        // 3. Final norm + extract slots 1..D + selector gate + raw unary logits + local Top-16
        std::array<Tensor, 2> sel_gate_pair{}, topk_local{}, topk_global{};
        std::array<const std::int32_t*, 2> anchor_ptrs{};
        std::array<std::int32_t*, 2> draft_out_ptrs{};
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));

            const std::int32_t topk_parts = (rs.model->valid_rows + 2047) / 2048;
            Tensor h_t(rs.mtp_h.data, DType::BF16, {kHiddenSize, blk_T});
            Tensor draft_h(rs.mtp_draft_h.data, DType::BF16, {kHiddenSize, drf_T});
            Tensor unary_log(rs.mtp_base_logits.data, DType::BF16, {rs.model->vocab_rows, drf_T});
            Tensor topk_part(rs.dflash_topk_partial.data, DType::I64,
                             {kDFlashSelectorTopK, topk_parts, drf_T});
            sel_gate_pair[r] =
                Tensor(rs.dflash_sel_gate.data, DType::BF16, {kDFlashSelectorRank, drf_T});
            topk_local[r] =
                Tensor(rs.dflash_topk_local.data, DType::I64, {kDFlashSelectorTopK, drf_T});
            topk_global[r] =
                Tensor(rs.dflash_topk_global.data, DType::I64, {kDFlashSelectorTopK, drf_T});
            anchor_ptrs[r] =
                use_resolve_meta ? &rs.res_draft_meta->draft_anchor
                                 : static_cast<const std::int32_t*>(rs.round_anchor_ids.data);
            draft_out_ptrs[r] =
                use_resolve_meta ? (rs.dec_meta->token_ids + 1)
                                 : static_cast<std::int32_t*>(rs.round_draft_out.data);

            ops::inkling2_dflash_final_norm_extract(h_t, rs.model->dflash.final_norm, kRmsNormEps,
                                                    B, blk, draft_h, s);
            ops::inkling2_bf16_linear(draft_h, rs.model->dflash.selector_hidden_proj,
                                      sel_gate_pair[r], s);
            // Raw UN-softcapped unary logits (softcap applied AFTER bilinear correction!)
            const Tensor* oh_scales =
                (rs.model->output_head_scales.data != nullptr) ? &rs.model->output_head_scales
                                                               : nullptr;
            ops::inkling2_bf16_linear(draft_h, rs.model->output_head, unary_log, s, nullptr, nullptr,
                                      oh_scales);
            ops::inkling2_dflash2_local_topk16(unary_log, rs.model->valid_rows, rs.model->vocab_off,
                                               topk_part, topk_local[r], s);
        }

        // 4. Global Top-16 merge + greedy bilinear candidate selector walk
        if (tp_ == 1) {
            auto& rs       = ranks_[0];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            ops::inkling2_dflash2_selector_walk(
                topk_local[0], sel_gate_pair[0], rs.model->dflash.selector_pred_codebook,
                rs.model->dflash.selector_succ_codebook, anchor_ptrs[0], B, D,
                kDFlashFinalLogitSoftcap, draft_out_ptrs[0], s);
        } else if (can_packet_argmax_ &&
                   static_cast<std::size_t>(drf_T) <= ops::kInkling2DFlashTopkPktMaxCols) {
            for (int r = 0; r < 2; ++r) {
                auto& rs       = ranks_[static_cast<std::size_t>(r)];
                cudaStream_t s = rs.dev->stream;
                CUDA_CHECK(cudaSetDevice(rs.dev->device));
                ops::inkling2_tp2_packet_exchange_merge_topk16(
                    topk_local[r], rs.dflash_topk_pkt.data,
                    ranks_[static_cast<std::size_t>(1 - r)].dflash_topk_pkt.data, topk_global[r],
                    s);
                ops::inkling2_dflash2_selector_walk(
                    topk_global[r], sel_gate_pair[r], rs.model->dflash.selector_pred_codebook,
                    rs.model->dflash.selector_succ_codebook, anchor_ptrs[r], B, D,
                    kDFlashFinalLogitSoftcap, draft_out_ptrs[r], s);
            }
        } else {
            // Non-P2P TP2 fallback: gather [16, drf_T] I64 (as [32, drf_T] I32) to rank 0,
            // merge + walk on rank 0, and broadcast to rank 1 when pipelined into dec_meta.
            std::array<Tensor, 2> local_i32 = {
                Tensor(topk_local[0].data, DType::I32, {2 * kDFlashSelectorTopK, drf_T}),
                Tensor(topk_local[1].data, DType::I32, {2 * kDFlashSelectorTopK, drf_T}),
            };
            Tensor gather_i32(ranks_[0].dflash_topk_gather.data, DType::I32,
                              {4 * kDFlashSelectorTopK, drf_T});
            ops::gather_columns_rank0(gather_i32, std::span<const Tensor>(local_i32.data(), 2), ec_,
                                      *peer_events_);

            auto& rs0       = ranks_[0];
            cudaStream_t s0 = rs0.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs0.dev->device));
            Tensor gather_i64(rs0.dflash_topk_gather.data, DType::I64,
                              {2 * kDFlashSelectorTopK, drf_T});
            ops::inkling2_dflash2_merge_topk16_keys(gather_i64, topk_global[0], s0);
            ops::inkling2_dflash2_selector_walk(
                topk_global[0], sel_gate_pair[0], rs0.model->dflash.selector_pred_codebook,
                rs0.model->dflash.selector_succ_codebook, anchor_ptrs[0], B, D,
                kDFlashFinalLogitSoftcap, draft_out_ptrs[0], s0);
            if (use_resolve_meta) {
                Tensor src_d(draft_out_ptrs[0], DType::I32, {drf_T});
                Tensor dst_d(draft_out_ptrs[1], DType::I32, {drf_T});
                ops::broadcast_rank0(src_d, std::span<const Tensor>(&dst_d, 1), ec_, *peer_events_);
            }
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));
    }

    // ---- B == 1 lane-0 DFlash2 Context KV Update (4 kernels, Graph-capturable!) ----
    void run_dflash_ctx_b1_body(int acc) {
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            auto* m = rs.res_draft_meta;

            // For B==1 resolve, ctx_src_idx is contiguous [0..acc-1] from cap slot 0.
            Tensor flat_caps(rs.mtp_target_caps.data, DType::BF16, {4 * kHiddenSize, acc});
            Tensor ctx_h(rs.dflash_ctx_h.data, DType::BF16, {kHiddenSize, acc});
            ops::inkling2_bf16_linear(flat_caps, rs.model->dflash.fc, ctx_h, s);
            ops::inkling2_rmsnorm(ctx_h, &rs.model->dflash.hidden_norm, ctx_h, kRmsNormEps, s);

            const std::int32_t kv2_dim    = 2 * rs.model->num_kv_heads * kDFlashHeadDim;
            const std::size_t kv_ctx_bytes =
                static_cast<std::size_t>(acc) * static_cast<std::size_t>(kv2_dim) * 2;
            auto* kv_base = static_cast<std::byte*>(rs.dflash_kv_ctx.data);
            std::array<Tensor, kDFlashNumLayers> kv_ctx{};
            const Tensor* kv_ptrs[kDFlashNumLayers]{};
            const Tensor* kn_ptrs[kDFlashNumLayers]{};
            ops::Inkling2KvTarget kvt[kDFlashNumLayers]{};
            for (int li = 0; li < kDFlashNumLayers; ++li) {
                kv_ctx[static_cast<std::size_t>(li)] = Tensor(
                    kv_base + static_cast<std::size_t>(li) * kv_ctx_bytes, DType::BF16,
                    {kv2_dim, acc});
                kv_ptrs[li] = &kv_ctx[static_cast<std::size_t>(li)];
                kn_ptrs[li] = &rs.model->dflash.layers[static_cast<std::size_t>(li)].k_norm;
                kvt[li]     = make_dflash_kv_target(rs, li);
            }
            const auto& dl = rs.model->dflash.layers;
            ops::inkling2_bf16_linear_5way(
                ctx_h, dl[0].kv_proj, kv_ctx[0], ctx_h, dl[1].kv_proj, kv_ctx[1], ctx_h,
                dl[2].kv_proj, kv_ctx[2], ctx_h, dl[3].kv_proj, kv_ctx[3], ctx_h, dl[4].kv_proj,
                kv_ctx[4], s);
            ops::inkling2_dflash_ctx_kv_write_5(kv_ptrs, kn_ptrs, kvt, m->ctx_pos, m->ctx_tok_lanes,
                                                acc, rs.model->num_kv_heads, kDFlashRopeTheta,
                                                kRmsNormEps, s);
        }
    }

    // ---- B == 1 lane-0 MTP/DFlash2 Context KV Update (Graph-capturable!) ----
    void run_mtp_ctx_b1_body(int acc) {
        if (dflash_enabled_) {
            run_dflash_ctx_b1_body(acc);
            return;
        }
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            auto* m = rs.res_draft_meta;

            const std::size_t ctx_h_bytes = static_cast<std::size_t>(acc) * kHiddenSize * 2;
            const std::int32_t kv2_dim    = 2 * rs.model->num_kv_heads * kHeadDim;
            const std::size_t kv_ctx_bytes =
                static_cast<std::size_t>(acc) * static_cast<std::size_t>(kv2_dim) * 2;
            auto* ctx_h_base  = static_cast<std::byte*>(rs.mtp_ctx_h.data);
            auto* kv_ctx_base = static_cast<std::byte*>(rs.mtp_kv_ctx.data);

            Tensor ctx_h0(ctx_h_base + 0 * ctx_h_bytes, DType::BF16, {kHiddenSize, acc});
            Tensor ctx_h1(ctx_h_base + 1 * ctx_h_bytes, DType::BF16, {kHiddenSize, acc});
            Tensor ctx_h2(ctx_h_base + 2 * ctx_h_bytes, DType::BF16, {kHiddenSize, acc});
            Tensor kv_ctx0(kv_ctx_base + 0 * kv_ctx_bytes, DType::BF16, {kv2_dim, acc});
            Tensor kv_ctx1(kv_ctx_base + 1 * kv_ctx_bytes, DType::BF16, {kv2_dim, acc});
            Tensor kv_ctx2(kv_ctx_base + 2 * kv_ctx_bytes, DType::BF16, {kv2_dim, acc});

            const auto& ml0 = rs.model->mtp.layers[0];
            const auto& ml1 = rs.model->mtp.layers[1];
            const auto& ml2 = rs.model->mtp.layers[2];

            ops::inkling2_mtp_mix_rmsnorm_batch3_and_frnn(
                rs.mtp_target_caps, m->ctx_src_idx, acc, &m->ctx_last_src, &m->ctx_last_dst, 1,
                rs.model->mtp.fuse_weight, ml0.dflare_norm, ml1.dflare_norm, ml2.dflare_norm,
                rs.model->mtp.markov_dflare_norm, kRmsNormEps, ctx_h0, ctx_h1, ctx_h2,
                rs.mtp_f_rnn, s);
            ops::inkling2_bf16_linear_triple(ctx_h0, ml0.kv_ctx, kv_ctx0,
                                             ctx_h1, ml1.kv_ctx, kv_ctx1,
                                             ctx_h2, ml2.kv_ctx, kv_ctx2, s);
            ops::inkling2_mtp_ctx_kv_write_3(
                kv_ctx0, ml0.k_norm_ctx, make_mtp_kv_target(rs, 0),
                kv_ctx1, ml1.k_norm_ctx, make_mtp_kv_target(rs, 1),
                kv_ctx2, ml2.k_norm_ctx, make_mtp_kv_target(rs, 2),
                m->ctx_pos, m->ctx_tok_lanes, acc, rs.model->num_kv_heads, kMtpRopeTheta,
                kRmsNormEps, s);
        }
    }

    // ---- B == 1 lane-0 Resolve-Only Body (SConv commit + MTP KV update, skips DSpark drafter!) ----
    void run_resolve_only_b1_body(int acc) {
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            auto* m = rs.res_draft_meta;

            ops::inkling2_sconv_commit_verify(
                static_cast<float*>(rs.sconv_state.data),
                static_cast<const float*>(rs.sconv_verify.data),
                plan_.seq_regions.lane_sconv_floats, kMtpMaxBlockSize, &m->commit_lane,
                &m->commit_acc, 1, s);
        }
        run_mtp_ctx_b1_body(acc);
    }

    // ---- Fused B == 1 lane-0 Resolve + Draft Body (Graph-captured per (D, acc)) ----
    void run_resolve_and_draft_b1_body(int acc, int D) {
        run_resolve_only_b1_body(acc);
        if (dflash_enabled_) {
            run_dflash2_draft_body(1, D, /*use_resolve_meta=*/true);
        } else {
            run_dspark_draft_body(1, D, /*use_resolve_meta=*/true);
        }
    }

    // ---- Fused B == 1 lane-0 Normal Context KV Update + Periodic Probe Draft ----
    void run_normal_probe_draft_b1_body(int D) {
        run_mtp_ctx_b1_body(1);
        if (dflash_enabled_) {
            run_dflash2_draft_body(1, D, /*use_resolve_meta=*/true);
        } else {
            run_dspark_draft_body(1, D, /*use_resolve_meta=*/true);
        }
    }

    void run_dspark_draft_batch(std::span<const std::uint32_t> lanes, int D) {
        const int B   = static_cast<int>(lanes.size());
        const int blk = D + 1;

        auto* h_anchors  = pinned_io_->draft_anchors;
        auto* h_lanes    = pinned_io_->draft_lanes;
        auto* h_ctx_lens = pinned_io_->draft_ctx_lens;
        auto* h_blk_pos  = pinned_io_->draft_blk_pos;

        for (int b = 0; b < B; ++b) {
            const std::uint32_t l = lanes[static_cast<std::size_t>(b)];
            const auto& st        = lanes_[l];
            h_anchors[b]          = st.last_token;
            h_lanes[b]            = static_cast<std::int32_t>(l);
            h_ctx_lens[b]         = static_cast<std::int32_t>(st.seq_len);
            for (int s = 0; s < blk; ++s) {
                h_blk_pos[b * blk + s] = static_cast<std::int32_t>(st.seq_len) + s;
            }
        }

        const std::size_t b_bytes   = static_cast<std::size_t>(B) * sizeof(std::int32_t);
        const std::size_t blk_bytes = static_cast<std::size_t>(B * blk) * sizeof(std::int32_t);
        // Stage inputs (+ compact f_rnn[b] -> cur[b] for DSpark) on every rank
        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_anchor_ids.data, h_anchors, b_bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_batch_lanes.data, h_lanes, b_bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_ctx_lens.data, h_ctx_lens, b_bytes,
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_positions.data, h_blk_pos, blk_bytes,
                                       cudaMemcpyHostToDevice, s));
            if (dspark_enabled_) {
                for (int b = 0; b < B; ++b) {
                    const std::uint32_t l = lanes[static_cast<std::size_t>(b)];
                    CUDA_CHECK(cudaMemcpyAsync(
                        static_cast<std::byte*>(rs.cur.data) +
                            static_cast<std::size_t>(b) * kHiddenSize * 2,
                        static_cast<const std::byte*>(rs.mtp_f_rnn.data) +
                            static_cast<std::size_t>(l) * kHiddenSize * 2,
                        kHiddenSize * 2, cudaMemcpyDeviceToDevice, s));
                }
            }
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));

        run_graph_or_eager(
            draft_graphs_[static_cast<std::size_t>(B - 1)][static_cast<std::size_t>(D - 1)],
            [&] {
                if (dflash_enabled_) {
                    run_dflash2_draft_body(B, D, /*use_resolve_meta=*/false);
                } else {
                    run_dspark_draft_body(B, D, /*use_resolve_meta=*/false);
                }
            },
            /*allow_split=*/true);

        // Copy D * B drafted token IDs back to pinned host buffer
        auto* h_drafts = pinned_io_->draft_out;
        CUDA_CHECK(cudaMemcpyAsync(h_drafts, ranks_[0].round_draft_out.data,
                                   static_cast<std::size_t>(D * B) * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, ranks_[0].dev->stream));
        ranks_[0].dev->synchronize();
        if (!use_cuda_graph_ && tp_ == 2) { ranks_[1].dev->synchronize(); }

        for (int b = 0; b < B; ++b) {
            auto& st = lanes_[lanes[static_cast<std::size_t>(b)]];
            for (int step = 0; step < D; ++step) {
                // DFlash2 selector writes batch-major [D, B]; DSpark Markov loop writes step-major [B, D].
                st.draft_tokens[static_cast<std::size_t>(step)] =
                    dflash_enabled_ ? h_drafts[b * D + step] : h_drafts[step * B + b];
            }
        }
    }

    // ---- CUDA Graph Capture / Replay Helper ----
    // When `allow_split && can_split_tp2_graph_`, captures GPU0 and GPU1 into TWO completely
    // independent single-device CUDA Graphs (zero cross-GPU cudaEvents; all collectives use
    // two-epoch P2P packet mailboxes), eliminating multi-GPU cudaGraphLaunch serialization skew!
    void run_graph_or_eager(GraphSlot& slot, const std::function<void()>& body,
                            bool allow_split = false) {
        if (!use_cuda_graph_) {
            body();
            return;
        }
        const bool use_split = allow_split && can_split_tp2_graph_;
        if (!slot.captured) {
            for (int r = 0; r < tp_; ++r) { ranks_[static_cast<std::size_t>(r)].dev->synchronize(); }
            if (use_split) {
                bool capturing[2] = {false, false};
                try {
                    for (int r = 0; r < 2; ++r) {
                        auto& sg  = slot.split[static_cast<std::size_t>(r)];
                        sg.reset();
                        sg.device = ranks_[static_cast<std::size_t>(r)].dev->device;
                        CUDA_CHECK(cudaSetDevice(sg.device));
                        CUDA_CHECK(cudaStreamBeginCapture(ranks_[static_cast<std::size_t>(r)].dev->stream,
                                                          cudaStreamCaptureModeThreadLocal));
                        capturing[r] = true;
                    }
                    body();
                    for (int r = 0; r < 2; ++r) {
                        auto& sg = slot.split[static_cast<std::size_t>(r)];
                        CUDA_CHECK(cudaSetDevice(sg.device));
                        CUDA_CHECK(cudaStreamEndCapture(ranks_[static_cast<std::size_t>(r)].dev->stream,
                                                        &sg.graph));
                        capturing[r] = false;
                    }
                } catch (...) {
                    for (int r = 0; r < 2; ++r) {
                        if (capturing[r]) {
                            (void)cudaSetDevice(ranks_[static_cast<std::size_t>(r)].dev->device);
                            cudaGraph_t tmp = nullptr;
                            (void)cudaStreamEndCapture(ranks_[static_cast<std::size_t>(r)].dev->stream,
                                                       &tmp);
                            if (tmp != nullptr) { (void)cudaGraphDestroy(tmp); }
                        }
                        slot.split[static_cast<std::size_t>(r)].reset();
                    }
                    (void)cudaSetDevice(ec_.primary().device);
                    throw;
                }
                std::size_t total_nodes = 0;
                for (int r = 0; r < 2; ++r) {
                    auto& sg = slot.split[static_cast<std::size_t>(r)];
                    CUDA_CHECK(cudaSetDevice(sg.device));
                    std::size_t n = 0;
                    CUDA_CHECK(cudaGraphGetNodes(sg.graph, nullptr, &n));
                    total_nodes += n;
                    CUDA_CHECK(cudaGraphInstantiate(&sg.exec, sg.graph, 0));
                    CUDA_CHECK(cudaGraphUpload(sg.exec, ranks_[static_cast<std::size_t>(r)].dev->stream));
                }
                for (int r = 0; r < 2; ++r) { ranks_[static_cast<std::size_t>(r)].dev->synchronize(); }
                last_graph_nodes_ = total_nodes;
                slot.is_split     = true;
                slot.captured     = true;
            } else {
                CUDA_CHECK(cudaSetDevice(ranks_[0].dev->device));
                if (tp_ == 2) {
                    DecodeGraphPeerCapture peer{.bridge = &*peer_bridge_,
                                                .stream = ranks_[1].dev->stream};
                    slot.def.capture(ranks_[0].dev->stream, body,
                                     std::span<const DecodeGraphPeerCapture>(&peer, 1));
                } else {
                    slot.def.capture(ranks_[0].dev->stream, body);
                }
                slot.exec.instantiate(slot.def);
                slot.exec.upload(ranks_[0].dev->stream);
                last_graph_nodes_ = slot.def.node_count();
                slot.is_split     = false;
                slot.captured     = true;
            }
        }
        if (slot.is_split) {
            // Launch GPU1 then GPU0 (leaves primary GPU0 selected for immediate D2H/sync).
            CUDA_CHECK(cudaSetDevice(ranks_[1].dev->device));
            CUDA_CHECK(cudaGraphLaunch(slot.split[1].exec, ranks_[1].dev->stream));
            CUDA_CHECK(cudaSetDevice(ranks_[0].dev->device));
            CUDA_CHECK(cudaGraphLaunch(slot.split[0].exec, ranks_[0].dev->stream));
            return;
        }
        CUDA_CHECK(cudaSetDevice(ranks_[0].dev->device));
        if (tp_ == 2) {
            peer_bridge_->gate_launch(ranks_[1].dev->stream, ranks_[0].dev->stream);
        }
        slot.exec.launch(ranks_[0].dev->stream);
    }

    void run_decode_greedy_maybe_graph(int B, int ctx_bucket) {
        const bool prefer_qhead = (ctx_bucket == 0);
        run_graph_or_eager(
            decode_graphs_[static_cast<std::size_t>(ctx_bucket)][static_cast<std::size_t>(B - 1)],
            [&] {
                run_forward_body(ForwardMode::Decode, B, 1, 0, 0, mtp_enabled_, prefer_qhead);
                run_unembed_greedy(B, 0);
            },
            /*allow_split=*/true);
    }

    void run_decode_logits_maybe_graph(int B, int ctx_bucket) {
        const bool prefer_qhead = (ctx_bucket == 0);
        run_graph_or_eager(
            decode_logits_graphs_[static_cast<std::size_t>(ctx_bucket)]
                                 [static_cast<std::size_t>(B - 1)],
            [&] {
                run_forward_body(ForwardMode::Decode, B, 1, 0, 0, mtp_enabled_, prefer_qhead);
                run_unembed_bf16_gather(B, 0);
            },
            /*allow_split=*/false);
    }

    void run_verify_step_maybe_graph(int B, int D, int ctx_bucket) {
        const int V             = D + 1;
        const bool prefer_qhead = (ctx_bucket == 0);
        run_graph_or_eager(
            verify_graphs_[static_cast<std::size_t>(ctx_bucket)][static_cast<std::size_t>(B - 1)]
                          [static_cast<std::size_t>(D - 1)],
            [&] {
                run_forward_body(ForwardMode::Verify, B, V, 0, 0, true, prefer_qhead);
                run_unembed_greedy(B * V, 0);
            },
            /*allow_split=*/true);
    }

    // ---- Chunked Prefill Step ----
    runtime::PrefillStepResult run_prefill_chunk(std::uint32_t lane) {
        const auto t0 = Clock::now();
        auto& st      = lanes_[lane];
        const std::uint32_t total = static_cast<std::uint32_t>(st.prompt_tokens.size());
        const std::uint32_t start = st.prefill_cursor;
        const std::uint32_t count = std::min(prefill_chunk_, total - start);
        const bool complete       = (start + count == total);

        std::vector<std::int32_t> h_ids(count);
        std::vector<std::int32_t> h_pos(count);
        std::vector<std::int32_t> h_lanes(count, static_cast<std::int32_t>(lane));
        for (std::uint32_t i = 0; i < count; ++i) {
            h_ids[i] = st.prompt_tokens[start + i];
            h_pos[i] = static_cast<std::int32_t>(start + i);
        }

        for (int r = 0; r < tp_; ++r) {
            auto& rs       = ranks_[static_cast<std::size_t>(r)];
            cudaStream_t s = rs.dev->stream;
            CUDA_CHECK(cudaSetDevice(rs.dev->device));
            ensure_kv_tokens(st.kv_alloc[static_cast<std::size_t>(r)], start + count, s);
            CUDA_CHECK(cudaMemcpyAsync(rs.round_token_ids.data, h_ids.data(),
                                       count * sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_positions.data, h_pos.data(),
                                       count * sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(rs.round_tok_lanes.data, h_lanes.data(),
                                       count * sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
        }
        CUDA_CHECK(cudaSetDevice(ec_.primary().device));

        run_forward_body(ForwardMode::Prefill, 1, static_cast<int>(count),
                         static_cast<int>(lane), static_cast<int>(start), mtp_enabled_);

        if (mtp_enabled_) {
            append_mtp_ctx_from_caps(lane, 0, static_cast<int>(count), start);
        }

        st.prefill_cursor = start + count;
        st.seq_len        = start + count;

        runtime::PrefillStepResult res;
        res.processed_prompt_tokens = count;
        res.complete                = complete;
        res.summary = runtime::BeginSummary{
            .prompt_tokens        = total,
            .reused_prompt_tokens = 0,
            .prefix_reuse_path    = PrefixReusePath::FullReset,
        };

        if (complete) {
            st.prefilling = false;
            if (st.options.sampling.temperature <= 0.0f && !logits_capture_enabled_) {
                run_unembed_greedy(1, static_cast<int>(count) - 1);
                CUDA_CHECK(cudaMemcpyAsync(&st.last_token, ranks_[0].round_winner_ids.data,
                                           sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                           ranks_[0].dev->stream));
                for (int r = 0; r < tp_; ++r) { ranks_[static_cast<std::size_t>(r)].dev->synchronize(); }
            } else {
                std::vector<TokenId> tok_vec;
                const std::uint32_t l_arr[1] = {lane};
                run_unembed_bf16_gather(1, static_cast<int>(count) - 1);
                sample_from_gathered_logits(std::span<const std::uint32_t>(l_arr, 1),
                                            ops::kSamplePurposePrefill, tok_vec);
                if (tp_ == 2) { ranks_[1].dev->synchronize(); }
                st.last_token = tok_vec[0];
            }
            if (mtp_enabled_) { st.ngram.push_token(st.last_token); }
            res.round.tokens = std::span<const TokenId>(&st.last_token, 1);
        } else {
            // Synchronize so the next chunk/decode sees finished state
            for (int r = 0; r < tp_; ++r) { ranks_[static_cast<std::size_t>(r)].dev->synchronize(); }
        }

        st.timings.prefill_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
        return res;
    }

    const LoadedModelData& model_;
    SequencePlanImpl plan_;
    ExecutionContext& ec_;
    int tp_                       = 1;
    std::uint32_t max_concurrency_ = 1;
    std::uint32_t max_context_    = 2048;
    std::uint32_t prefill_chunk_  = 1024;
    SpecMode spec_mode_           = SpecMode::None;
    bool mtp_enabled_             = false;
    bool dspark_enabled_          = false;
    bool dflash_enabled_          = false;
    std::uint32_t draft_tokens_   = 0;
    bool use_cuda_graph_              = true;
    struct PinnedRoundIO {
        static constexpr int kMaxB = static_cast<int>(kMaximumConcurrency);
        static constexpr int kMaxT = kMaxB * kMtpMaxBlockSize;
        // Phase 1: decode_step (Verify or Decode)
        std::int32_t dec_ids[kMaxT];
        std::int32_t dec_pos[kMaxT];
        std::int32_t dec_tok_lanes[kMaxT];
        std::int32_t dec_batch_lanes[kMaxB];
        std::int32_t dec_out[kMaxT];
        // Phase 2: resolve_pending_batch (sconv_commit + append_mtp_ctx)
        std::int32_t commit_lanes[kMaxB];
        std::int32_t commit_acc[kMaxB];
        std::int32_t ctx_src_idx[kMaxT];
        std::int32_t ctx_pos[kMaxT];
        std::int32_t ctx_tok_lanes[kMaxT];
        std::int32_t ctx_last_src[kMaxB];
        std::int32_t ctx_last_dst[kMaxB];
        // Phase 3: run_dspark_draft_batch
        std::int32_t draft_anchors[kMaxB];
        std::int32_t draft_lanes[kMaxB];
        std::int32_t draft_ctx_lens[kMaxB];
        std::int32_t draft_blk_pos[kMaxT];
        std::int32_t draft_out[kMaxT];
        // Coalesced single-H2D metadata packets (1 copy/rank instead of 4..11)
        DecodeMetaPacket dec_meta;
        ResolveDraftMetaPacket res_draft_meta;
    };

    bool can_fuse_t1_oproj_ar_sconv_      = false;
    bool can_fuse_small_t_oproj_ar_sconv_ = false;
    bool can_fuse_t1_moe_ar_sconv_        = false;
    bool can_fuse_small_t_moe_ar_sconv_   = false;
    bool can_packet_argmax_               = false;
    bool can_split_tp2_graph_             = false;
    PinnedRoundIO* pinned_io_             = nullptr;

    std::optional<ops::PeerEvents> peer_events_;
    std::optional<DecodeGraphPeerBridge> peer_bridge_;
    std::array<RankState, 2> ranks_{};
    std::array<LaneState, kMaximumConcurrency> lanes_{};

    static constexpr std::size_t kMaxDraftSlots          = AdaptiveDraftController::kMaxDrafts;
    static constexpr std::uint32_t kLongAttnCtxThreshold = 1536;
    static constexpr std::size_t kAttnCtxBuckets         = 2;

    std::array<std::array<GraphSlot, kMaximumConcurrency>, kAttnCtxBuckets> decode_graphs_{};
    std::array<std::array<GraphSlot, kMaximumConcurrency>, kAttnCtxBuckets> decode_logits_graphs_{};
    std::array<std::array<std::array<GraphSlot, kMaxDraftSlots>, kMaximumConcurrency>,
               kAttnCtxBuckets>
        verify_graphs_{};
    std::array<std::array<GraphSlot, kMaxDraftSlots>, kMaximumConcurrency> draft_graphs_{};
    std::array<GraphSlot, kMtpMaxBlockSize> resolve_only_graphs_{};
    std::array<std::array<GraphSlot, kMtpMaxBlockSize>, kMaxDraftSlots> resolve_draft_graphs_{};
    GraphSlot mtp_ctx_normal_b1_graph_{};
    std::array<GraphSlot, kMaxDraftSlots> normal_probe_draft_graphs_{};
    std::size_t last_graph_nodes_ = 0;

    std::vector<std::uint32_t> pending_lanes_;
    std::vector<TokenId> pending_tokens_;
    std::vector<std::int32_t> pending_emitted_counts_;
    std::vector<int> pending_acc_drafts_;
    bool pending_was_spec_    = false;
    int pending_spec_d_       = 0;
    float pending_decode_ms_  = 0.0f;
    bool pending_decode_cold_ = false;
    AdaptiveDraftController::BatchCoordState batch_spec_coord_{};

    bool logits_capture_enabled_ = false;
    std::vector<std::uint16_t> captured_logits_bf16_;
};

} // namespace detail

// ---------------------------------------------------------------------------
// Public wrapper forwarding
// ---------------------------------------------------------------------------

SequencePlan::SequencePlan(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}
SequencePlan::SequencePlan(SequencePlan&&) noexcept            = default;
SequencePlan& SequencePlan::operator=(SequencePlan&&) noexcept = default;
SequencePlan::~SequencePlan()                                  = default;

std::uint32_t SequencePlan::capacity() const noexcept { return impl_->spec.max_context; }
std::uint32_t SequencePlan::kv_capacity() const noexcept {
    return impl_->spec.main_page_groups * static_cast<std::uint32_t>(kPagedKVPageSize);
}
std::uint32_t SequencePlan::max_concurrency() const noexcept { return impl_->spec.max_concurrency; }
std::size_t SequencePlan::device_reservation_bytes() const noexcept {
    return impl_->reservation_bytes;
}
std::size_t SequencePlan::workspace_capacity_bytes() const noexcept {
    return impl_->ws_regions.total_bytes;
}
std::size_t SequencePlan::request_transient_capacity_bytes() const noexcept { return 0; }

SequencePlanner::SequencePlanner(std::unique_ptr<detail::SequencePlannerImpl> impl) noexcept
    : impl_(std::move(impl)) {}
SequencePlanner::SequencePlanner(SequencePlanner&&) noexcept            = default;
SequencePlanner& SequencePlanner::operator=(SequencePlanner&&) noexcept = default;
SequencePlanner::~SequencePlanner()                                     = default;

const runtime::SequenceCapacityCurve& SequencePlanner::capacity_curve() const noexcept {
    return impl_->curve;
}

SequencePlan SequencePlanner::finalize(std::uint32_t main_page_groups) && {
    auto out              = std::make_unique<detail::SequencePlanImpl>();
    out->spec             = impl_->base_spec;
    out->spec.main_page_groups = main_page_groups;
    out->seq_regions      = build_sequence_regions(out->spec);
    out->ws_regions       = build_workspace_regions(out->spec);
    out->sample_ws_bytes  = sampling_ws_bytes(out->spec.max_concurrency);
    out->reservation_bytes = impl_->curve.reservation_bytes(main_page_groups);
    return SequencePlan(std::move(out));
}

RequestBasePlan::RequestBasePlan(std::unique_ptr<detail::RequestBasePlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}
RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;
const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept {
    return impl_->summary;
}

RequestPlan::RequestPlan(std::unique_ptr<detail::RequestPlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}
RequestPlan::RequestPlan(RequestPlan&&) noexcept            = default;
RequestPlan& RequestPlan::operator=(RequestPlan&&) noexcept = default;
RequestPlan::~RequestPlan()                                 = default;
const runtime::RequestPlanSummary& RequestPlan::summary() const noexcept { return impl_->summary; }

Program::Program(std::unique_ptr<detail::ProgramImpl> impl) noexcept : impl_(std::move(impl)) {}
Program::~Program() noexcept = default;

double Program::prepare_media(PreparedPrompt&, const PreparationControl&) const { return 0.0; }
RequestBasePlan Program::plan_request_base(const PreparedPrompt& prompt,
                                           const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request_base(prompt, options);
}
RequestPlan Program::plan_request_for_lane(std::uint32_t lane, const PreparedPrompt& prompt,
                                           const RequestBasePlan& base) {
    return impl_->plan_request_for_lane(lane, prompt, base);
}
bool Program::can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const noexcept {
    return impl_->can_admit_lane(lane, plan);
}
bool Program::can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                     const RequestPlan& plan) const noexcept {
    return impl_->can_admit_lane_after_retained_eviction(lane, plan);
}
runtime::AdmissionResources Program::admission_capacity() const noexcept {
    return impl_->admission_capacity();
}
runtime::PrefillStepResult Program::start_prefill_lane(std::uint32_t lane, PreparedPrompt&& prompt,
                                                       RequestPlan&& plan,
                                                       runtime::TransientRegion transient) {
    return impl_->start_prefill_lane(lane, std::move(prompt), std::move(plan), transient);
}
runtime::PrefillStepResult Program::advance_prefill_lane(std::uint32_t lane) {
    return impl_->advance_prefill_lane(lane);
}
runtime::BatchedGeneratedRound Program::decode_batch(std::span<const std::uint32_t> lanes,
                                                     std::span<const runtime::RoundBudget> budgets) {
    return impl_->decode_batch(lanes, budgets);
}
void Program::resolve_prefill_lane(std::uint32_t lane, bool terminal) {
    impl_->resolve_prefill_lane(lane, terminal);
}
void Program::resolve_pending_batch(std::span<const std::uint32_t> lanes,
                                    std::span<const std::uint32_t> accepted_tokens,
                                    std::span<const std::uint8_t> terminal,
                                    std::span<const std::uint8_t> cancelled) {
    impl_->resolve_pending_batch(lanes, accepted_tokens, terminal, cancelled);
}
void Program::abort_lane(std::uint32_t lane) noexcept { impl_->abort_lane(lane); }
bool Program::has_retained_lane(std::uint32_t lane) const noexcept {
    return impl_->has_retained_lane(lane);
}
void Program::evict_retained_lane(std::uint32_t lane) { impl_->evict_retained_lane(lane); }
GenerationTimings Program::generation_timings_lane(std::uint32_t lane) const noexcept {
    return impl_->generation_timings_lane(lane);
}
const SpeculativeStats& Program::speculative_stats_lane(std::uint32_t lane) const noexcept {
    return impl_->speculative_stats_lane(lane);
}
MemorySummary Program::memory_summary() const noexcept { return impl_->memory_summary(); }
void Program::reset_memory_peaks() noexcept { impl_->reset_memory_peaks(); }
std::span<const std::uint16_t> Program::last_round_logits_bf16() const noexcept {
    return impl_->last_round_logits_bf16();
}
void Program::enable_logits_capture(bool enabled) { impl_->enable_logits_capture(enabled); }
void Program::enable_peer_egress_check(bool enabled) noexcept {
    impl_->enable_peer_egress_check(enabled);
}
std::uint64_t Program::peer_egress_check_rounds() const noexcept {
    return impl_->peer_egress_check_rounds();
}
std::uint64_t Program::peer_egress_check_mismatches() const noexcept {
    return impl_->peer_egress_check_mismatches();
}

SequencePlanner make_sequence_planner(DeviceContext& /*device*/, const EngineOptions& options,
                                      SpecMode spec_mode) {
    if (options.max_context > static_cast<std::uint32_t>(kMaxContextNative)) {
        throw std::invalid_argument("inkling2-mini max_context exceeds 262144");
    }
    const bool mtp = (spec_mode != SpecMode::None);
    SequenceLayoutSpec spec;
    spec.tp              = options.tp;
    spec.max_context     = options.max_context;
    spec.max_concurrency = options.max_concurrency;
    spec.prefill_chunk   = options.prefill_chunk;
    spec.kv_cache        = options.kv_cache;
    spec.spec_mode       = spec_mode;
    spec.mtp_enabled     = mtp;
    spec.draft_tokens    = mtp ? options.speculative.draft_tokens : 0;
    spec.use_cuda_graph  = options.use_cuda_graph;
    spec.spec_backend    = options.speculative.backend;

    const std::uint32_t min_pages = pages_for_tokens(options.max_context);
    const std::uint32_t max_pages =
        std::max<std::uint32_t>(min_pages, min_pages * options.max_concurrency);

    spec.main_page_groups     = min_pages;
    const auto seq_min        = build_sequence_regions(spec);
    const auto ws             = build_workspace_regions(spec);
    const std::size_t sws     = sampling_ws_bytes(spec.max_concurrency);
    const std::size_t graph_b = spec.use_cuda_graph ? kGraphAllowanceBytes : 0;
    const std::size_t min_res = seq_min.total_bytes + ws.total_bytes + sws + graph_b;

    spec.main_page_groups     = min_pages + 1;
    const auto seq_plus1      = build_sequence_regions(spec);
    const std::size_t stride  = seq_plus1.total_bytes - seq_min.total_bytes;

    auto impl       = std::make_unique<detail::SequencePlannerImpl>();
    impl->base_spec = spec;
    impl->curve     = runtime::SequenceCapacityCurve{
        .main_page_tokens                     = static_cast<std::uint32_t>(kPagedKVPageSize),
        .minimum_main_page_groups             = min_pages,
        .maximum_main_page_groups             = max_pages,
        .minimum_device_reservation_bytes     = min_res,
        .bytes_per_additional_main_page_group = stride,
    };
    return SequencePlanner(std::move(impl));
}

SequencePlanner make_sequence_planner(DeviceContext& device, const EngineOptions& options) {
    SpecMode mode = SpecMode::None;
    if (options.speculative.backend == SpeculativeBackend::Mtp) {
        mode = SpecMode::DSpark;
    } else if (options.speculative.backend == SpeculativeBackend::DFlash) {
        mode = SpecMode::DFlash2;
    }
    return make_sequence_planner(device, options, mode);
}

std::unique_ptr<Program> create_program(const detail::LoadedModelData& model, SequencePlan&& plan,
                                        ExecutionContext& execution) {
    if (plan.impl_ == nullptr) { throw std::invalid_argument("inkling2 SequencePlan is empty"); }
    auto impl = std::make_unique<detail::ProgramImpl>(model, std::move(*plan.impl_), execution);
    plan.impl_.reset();
    return std::unique_ptr<Program>(new Program(std::move(impl)));
}

} // namespace ninfer::targets::inkling2_mini
