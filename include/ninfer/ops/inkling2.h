#pragma once

#include "core/tensor.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace ninfer::ops {

struct Inkling2QkvKvWriteArgs;
struct Inkling2AttnFusedPrologueArgs;

// ---------------------------------------------------------------------------
// 1. Generalized Volta BF16 Linear & Output Head
// ---------------------------------------------------------------------------

// Eagerly touch all Inkling-2-Mini CUDA op translation units on `device` during engine startup
// so CUDA 12 lazy module loading never stalls the first prefill or decode step.
void inkling2_warmup_modules(int device);

// Load-time in-place per-row scaled quantization of a 2D weight matrix [K, N] (BF16) to
// DType::I8 or DType::FP8_E4M3FN with zero extra resident VRAM! Packs codes [K, N] in the first
// half of w.data, stores FP32 row scales [N] at the 256-byte-aligned offset immediately after the
// codes inside the same allocation, updates w.dtype, and populates scales_out.
void inkling2_quantize_rowwise_inplace(Tensor& w, Tensor& scales_out, DType target_dtype,
                                       cudaStream_t stream);

// Startup helper for quantized LM head + DSpark fold_w:
// out_bf16[N_b, N_w] = dequant(w_q[K, N_w], w_scales[N_w]) @ b_bf16[K, N_b]^T.
void inkling2_quant8_dequant_matmul_bf16(const Tensor& w_q, const Tensor& w_scales,
                                         const Tensor& b_bf16, Tensor& out_bf16,
                                         cudaStream_t stream);

// y[T, N] = x[T, K] @ w[N, K]^T (optional bias[N], optional residual add: y = x@w^T + residual).
// x: BF16 (or FP16 for large-T GEMM) [K, T], w: BF16, FP16, or row-scaled I8/FP8_E4M3FN [K, N]
// (with w_row_scales FP32 [N]), out: BF16 or FP32 [N, T].
void inkling2_bf16_linear(const Tensor& x, const Tensor& w, Tensor& out, cudaStream_t stream,
                          const Tensor* bias = nullptr, const Tensor* residual = nullptr,
                          const Tensor* w_row_scales = nullptr);

// Paired projection: runs (x0 @ w0^T -> out0) and (x1 @ w1^T -> out1) with shared launch when small.
void inkling2_bf16_linear_pair(const Tensor& x0, const Tensor& w0, Tensor& out0,
                               const Tensor& x1, const Tensor& w1, Tensor& out1,
                               cudaStream_t stream);

// Triple projection (e.g. q_gate_r_sink + k_proj + v_proj in ONE launch -> zero tail wave & 96 fewer launches!).
// Optional kv_write (T in [1..8]): schedules K/V first and runs Last-CTA static K/V SConv + K-clip +
// V-RMSNorm + direct KV write completely overlapped with q_gate_r_sink!
void inkling2_bf16_linear_triple(const Tensor& x0, const Tensor& w0, Tensor& out0,
                                 const Tensor& x1, const Tensor& w1, Tensor& out1,
                                 const Tensor& x2, const Tensor& w2, Tensor& out2,
                                 cudaStream_t stream,
                                 const Inkling2QkvKvWriteArgs* kv_write = nullptr);

// 5-way projection (global layers: q_gate_r_sink + k_proj + v_proj + k_sconv_proj + v_sconv_proj in ONE launch!).
// Optional kv_write (T in [1..8]): schedules K/V/dyn first and runs Last-CTA dynamic K/V SConv + K-clip +
// V-RMSNorm + direct KV write completely overlapped with q_gate_r_sink!
void inkling2_bf16_linear_5way(const Tensor& x0, const Tensor& w0, Tensor& out0,
                               const Tensor& x1, const Tensor& w1, Tensor& out1,
                               const Tensor& x2, const Tensor& w2, Tensor& out2,
                               const Tensor& x3, const Tensor& w3, Tensor& out3,
                               const Tensor& x4, const Tensor& w4, Tensor& out4,
                               cudaStream_t stream,
                               const Inkling2QkvKvWriteArgs* kv_write = nullptr);

// Output head + optional softcap + optional vocab-limit masking + optional local argmax.
// w: BF16 [K, N_shard], x: BF16 [K, T].
// If logits_out != nullptr: writes FP32 or BF16 [N_shard, T] (softcapped, masked beyond valid_shard_cols).
//   When logits_out->dtype == DType::BF16 (with max_vals == nullptr && max_ids == nullptr), fuses
//   softcap + masking + BF16 rounding directly into the GEMV/small-T epilogue (zero FP32 HBM round-trip).
// If max_vals != nullptr && max_ids != nullptr: writes per-row local argmax over valid_shard_cols.
void inkling2_unembed_project(const Tensor& x, const Tensor& w, float softcap,
                              std::int32_t valid_shard_cols, Tensor* logits_out,
                              Tensor* max_vals, Tensor* max_ids, cudaStream_t stream,
                              const Tensor* w_row_scales = nullptr);

// Pre-warm per-device internal argmax reduction scratch before CUDA Graph capture.
void inkling2_ensure_argmax_scratch(int device, std::size_t min_blocks = 32768);

// Fused DSpark Markov logits step: logits_i = base_logits_i + latent @ fold_w^T + fold_b,
// then local argmax over [0, valid_shard_cols).
// base_logits: BF16/FP32 [N_shard, B], latent: BF16/FP32 [256, B],
// fold_w: BF16 [256, N_shard], fold_b: FP32 [N_shard].
void inkling2_markov_logits_argmax(const Tensor& base_logits, const Tensor& latent,
                                   const Tensor& fold_w, const Tensor& fold_b,
                                   std::int32_t valid_shard_cols, Tensor& max_vals,
                                   Tensor& max_ids, cudaStream_t stream);

// Strided variant reading base_logits row (b * base_row_stride + base_row_offset) directly (zero D2D copies!).
void inkling2_markov_logits_argmax_strided(const Tensor& base_logits, const Tensor& latent,
                                           const Tensor& fold_w, const Tensor& fold_b,
                                           std::int32_t valid_shard_cols,
                                           std::int32_t base_row_stride,
                                           std::int32_t base_row_offset, Tensor& max_vals,
                                           Tensor& max_ids, cudaStream_t stream);

// ---------------------------------------------------------------------------
// 2. Norms, Attention Residuals, Cross-Pass Loop Controllers
// ---------------------------------------------------------------------------

// Plain RMSNorm (NO +1 weight offset): out = (x / sqrt(mean(x^2) + eps)) * weight (weight optional).
void inkling2_rmsnorm(const Tensor& x, const Tensor* weight, Tensor& out, float eps,
                      cudaStream_t stream);

// Embedding gather + plain RMSNorm (vocab-sharded TP aware: out-of-shard tokens write 0 for AllReduce).
void inkling2_embed_gather_shard(const Tensor& token_ids, const Tensor& table,
                                 std::int32_t vocab_offset, std::int32_t vocab_count,
                                 Tensor& out, cudaStream_t stream);

// Block Attention Residuals over S in [1, 5] sources [H, T] (BF16) and Q in [1, 4] queries [H, Q] (FP32).
// Computes v_s = rms_norm_no_gamma(sources[s], eps), scores = q @ v^T / sqrt(H), out[q] = softmax(scores) @ v.
// If post_norm_w[q] != nullptr, fuses plain RMSNorm(out[q], post_norm_w[q], eps) directly into BF16!
void inkling2_attn_res_mix(const void* const* source_ptrs, std::int32_t num_sources,
                           const Tensor& queries_f32, const void* const* post_norm_w_ptrs,
                           void* const* out_ptrs, std::int32_t num_queries, std::int32_t hidden,
                           std::int32_t tokens, float eps, cudaStream_t stream);

// Paired AttnRes launch (runs cross-pass messages S=2,Q=4 AND pre-attn block AttnRes S=1..4,Q=1/3 in ONE launch!).
void inkling2_attn_res_mix_pair(const void* const* src0, std::int32_t num_src0,
                                const Tensor& q0_f32, void* const* out0, std::int32_t num_q0,
                                const void* const* src1, std::int32_t num_src1,
                                const Tensor& q1_f32, const void* const* norm1, void* const* out1,
                                std::int32_t num_q1, std::int32_t hidden, std::int32_t tokens,
                                float eps, cudaStream_t stream);

// Fused Block AttnRes (S in [1..5], Q=1) + Loop Control Prep (cur & msg -> z [4608, T]) in 1 launch!
void inkling2_attn_res_mix_and_prep(const void* const* source_ptrs, std::int32_t num_sources,
                                    const Tensor& query_f32, const Tensor& msg,
                                    Tensor& out_mixed, Tensor& out_z, float eps,
                                    cudaStream_t stream);

// Fused Paired Cross-Pass AttnRes (S=2,Q=4 + S1=1..4,Q1=1/3) + QKV Loop Control Prep in 1 launch!
void inkling2_attn_res_mix_pair_and_prep_qkv(
    const void* const* bank_srcs, const Tensor& cp_q_f32, void* const* msg_outs,
    const void* const* cur_srcs, std::int32_t num_cur_srcs, const Tensor& cur_q_f32,
    void* const* cur_outs, std::int32_t num_cur_q, Tensor& out_z_3t, float eps,
    cudaStream_t stream);

// Cross-Pass Loop Controller:
//   z = concat(rms_no_gamma(cur), rms_no_gamma(msg)) [4608, T]
//   h = z @ down^T [64, T]
//   [g_raw, f_raw] = h @ gain_forget^T [4608, T]
//   out = (1 - tanh(f_raw)) * cur + tanh(g_raw) * msg
// If post_norm_w != nullptr, fuses plain RMSNorm(out, post_norm_w, eps) directly!
// skip_prep: true when inkling2_attn_res_mix_and_prep already populated scratch_z.
// done_counter: optional pre-zeroed I32[1] enabling single-launch fused down+up_blend+post_norm (T=1..6).
void inkling2_loop_control(const Tensor& cur, const Tensor& msg, const Tensor& down_w,
                           const Tensor& gain_forget_w, const Tensor* post_norm_w,
                           Tensor& scratch_z, Tensor& scratch_h, Tensor& scratch_gf,
                           Tensor& out, float eps, cudaStream_t stream,
                           bool skip_prep = false, std::int32_t* done_counter = nullptr);

// Batched 3-controller launch (Q, K, V controllers simultaneously, full 192/216-CTA 80-SM saturation for T=2..8).
// done_counters: optional pre-zeroed I32[3] (reserved for future/caller compatibility; T==1 uses Group B).
void inkling2_loop_control_qkv(const Tensor& cur0, const Tensor& cur1, const Tensor& cur2,
                               const Tensor& msg0, const Tensor& msg1, const Tensor& msg2,
                               const Tensor& down0, const Tensor& down1, const Tensor& down2,
                               const Tensor& gf0, const Tensor& gf1, const Tensor& gf2,
                               const Tensor* norm0, const Tensor* norm1, const Tensor* norm2,
                               Tensor& scratch_z, Tensor& scratch_h, Tensor& scratch_gf,
                               Tensor& out0, Tensor& out1, Tensor& out2,
                               float eps, cudaStream_t stream,
                               bool skip_prep = false, std::int32_t* done_counters = nullptr);

// Mega-fused Pre-Attn Core: Paired Cross-Pass AttnRes (S=2,Q=4) + Pre-Attn AttnRes (S1=1..4,Q1=1/3)
// + Q/K/V Loop Controllers + Post-RMSNorm in ONE launch for T in [1..4] (with fused fallback for T>=5)!
// Writes msgs[3] (needed by Pre-MoE) and final normalized out0, out1, out2 (q_in, k_in, v_in).
// tmp_msg_outs[4] (with tmp_msg_outs[3] == msg3_out) and tmp_cur_outs[num_cur_q] are used by the
// fallback path (must not alias out0..out2).
void inkling2_attn_res_pair_loop_ctrl_qkv_fused(
    const void* const* bank_srcs, const Tensor& cp_q_f32, void* const* tmp_msg_outs,
    const void* const* cur_srcs, std::int32_t num_cur_srcs, const Tensor& cur_q_f32,
    void* const* tmp_cur_outs, std::int32_t num_cur_q,
    const Tensor& down0, const Tensor& down1, const Tensor& down2,
    const Tensor& gf0, const Tensor& gf1, const Tensor& gf2,
    const Tensor& norm0, const Tensor& norm1, const Tensor& norm2,
    Tensor& scratch_z_3t, Tensor& scratch_h_3t, Tensor& scratch_gf_3t,
    Tensor& out0, Tensor& out1, Tensor& out2,
    float eps, cudaStream_t stream, std::int32_t* done_counters);

// Fused pass-transition copy: bank0 = src_bank0, bank_out = cur, cur = prelude (1 launch vs 3 D2D!).
void inkling2_swap_pass_banks(const Tensor& src_bank0, const Tensor& prelude,
                              Tensor& cur, Tensor& bank0, Tensor& bank_out,
                              cudaStream_t stream);

// ---------------------------------------------------------------------------
// 3. Causal Short Convolutions (W = 4, Static & Dynamic, FP32 State)
// ---------------------------------------------------------------------------

// State layout per lane: [3, C] FP32 (slot 0 = t-3, slot 1 = t-2, slot 2 = t-1).
// Full state buffer for all lanes: [3, C, max_lanes] -> lane stride = 3 * C floats.
// Verify scratch state per lane: [3, C, max_verify_tokens] -> saves intermediate post-token states
// so `inkling2_sconv_commit_verify` can atomically commit after verification without clobbering.

// Static causal sconv (W=4, weight [4, C] BF16 where weight[c*4 + 3] is lag 0, scale 1/sqrt(5)).
// Optional residual_add: out = sconv(x) + residual_add (for fused attn_sconv / mlp_sconv residual).
void inkling2_sconv_static_prefill(const Tensor& x, const Tensor& weight, float* state_lane,
                                   Tensor& out, const Tensor* residual_add, cudaStream_t stream);

void inkling2_sconv_static_decode(const Tensor& x, const Tensor& weight, float* state_pool,
                                  const std::int32_t* lane_ids, std::int32_t batch_size,
                                  Tensor& out, const Tensor* residual_add, cudaStream_t stream,
                                  std::size_t state_lane_stride = 0);

// Verify: `batch_size` lanes, `verify_len` tokens per lane (x is [C, batch_size * verify_len]).
// Does NOT modify state_pool; writes candidate post-token states into verify_states_pool.
// When state_lane_stride == 0, defaults to 3 * C; when max_verify_len == 0, defaults to verify_len.
// In unified flat layout, state_pool = state_base + conv_off, verify_states_pool = verify_base + conv_off,
// state_lane_stride = lane_state_floats, max_verify_len = pool's max_verify_len.
void inkling2_sconv_static_verify(const Tensor& x, const Tensor& weight, const float* state_pool,
                                  float* verify_states_pool, const std::int32_t* lane_ids,
                                  std::int32_t batch_size, std::int32_t verify_len,
                                  Tensor& out, const Tensor* residual_add, cudaStream_t stream,
                                  std::size_t state_lane_stride = 0,
                                  std::int32_t max_verify_len   = 0);

// Dynamic causal sconv (W=4, static_w [4, C] BF16 where static_w[c*4 + lag] is backward distance lag,
// dyn_w [4, H_kv, T] BF16, scale 1/sqrt(9)).
void inkling2_sconv_dynamic_prefill(const Tensor& x, const Tensor& dyn_w, const Tensor& static_w,
                                    std::int32_t num_kv_heads, float* state_lane, Tensor& out,
                                    cudaStream_t stream);

void inkling2_sconv_dynamic_decode(const Tensor& x, const Tensor& dyn_w, const Tensor& static_w,
                                   std::int32_t num_kv_heads, float* state_pool,
                                   const std::int32_t* lane_ids, std::int32_t batch_size,
                                   Tensor& out, cudaStream_t stream,
                                   std::size_t state_lane_stride = 0);

void inkling2_sconv_dynamic_verify(const Tensor& x, const Tensor& dyn_w, const Tensor& static_w,
                                   std::int32_t num_kv_heads, const float* state_pool,
                                   float* verify_states_pool, const std::int32_t* lane_ids,
                                   std::int32_t batch_size, std::int32_t verify_len,
                                   Tensor& out, cudaStream_t stream,
                                   std::size_t state_lane_stride = 0,
                                   std::int32_t max_verify_len   = 0);

// Commit accepted verify sconv states across all 48 logical layers (4 convs/layer) in one launch!
// state_base: contiguous pool of all 48 logical layers' sconv states per lane.
// verify_base: contiguous pool of [verify_len] snapshots per lane.
// accepted_counts[b] in [1, verify_len] (0 means no commit / cancelled).
void inkling2_sconv_commit_verify(float* state_base, const float* verify_base,
                                  std::size_t lane_state_floats, std::int32_t max_verify_len,
                                  const std::int32_t* lane_ids, const std::int32_t* accepted_counts,
                                  std::int32_t batch_size, cudaStream_t stream);

// Fused K+V static/dynamic SConv pair (1 launch instead of 2 -> 48 fewer launches/step!).
void inkling2_sconv_kv_static_decode(const Tensor& k, const Tensor& wk, float* state_k,
                                     const Tensor& v, const Tensor& wv, float* state_v,
                                     const std::int32_t* lane_ids, std::int32_t batch_size,
                                     Tensor& out_k, Tensor& out_v, cudaStream_t stream,
                                     std::size_t state_lane_stride);

void inkling2_sconv_kv_static_verify(const Tensor& k, const Tensor& wk, const float* state_k,
                                     float* verify_k, const Tensor& v, const Tensor& wv,
                                     const float* state_v, float* verify_v,
                                     const std::int32_t* lane_ids, std::int32_t batch_size,
                                     std::int32_t verify_len, Tensor& out_k, Tensor& out_v,
                                     cudaStream_t stream, std::size_t state_lane_stride,
                                     std::int32_t max_verify_len);

void inkling2_sconv_kv_dynamic_decode(const Tensor& k, const Tensor& dyn_k, const Tensor& wk,
                                      float* state_k, const Tensor& v, const Tensor& dyn_v,
                                      const Tensor& wv, float* state_v, std::int32_t num_kv_heads,
                                      const std::int32_t* lane_ids, std::int32_t batch_size,
                                      Tensor& out_k, Tensor& out_v, cudaStream_t stream,
                                      std::size_t state_lane_stride);

void inkling2_sconv_kv_dynamic_verify(const Tensor& k, const Tensor& dyn_k, const Tensor& wk,
                                      const float* state_k, float* verify_k, const Tensor& v,
                                      const Tensor& dyn_v, const Tensor& wv, const float* state_v,
                                      float* verify_v, std::int32_t num_kv_heads,
                                      const std::int32_t* lane_ids, std::int32_t batch_size,
                                      std::int32_t verify_len, Tensor& out_k, Tensor& out_v,
                                      cudaStream_t stream, std::size_t state_lane_stride,
                                      std::int32_t max_verify_len);

// Fused TP2 direct-P2P packet AllReduce + static SConv (+ optional residual_add & optional block_copy).
// Participates in the exact same PeerEvents two-epoch packet protocol (blockDim=64, 8 BF16/thread).
// `partial_in` may be BF16 or FP32 (when FP32, rounds to BF16 in registers before packet push,
// eliminating separate cast_f32_to_bf16 launches for grouped MoE!).
void inkling2_tp2_packet_allreduce_sconv_decode(
    const Tensor& partial_in, void* local_storage, void* peer_storage, std::size_t epoch_bytes,
    const Tensor& sconv_weight, float* state_pool, const std::int32_t* lane_ids,
    std::int32_t batch_size, std::size_t state_lane_stride, Tensor& out,
    const Tensor* residual_add, const Tensor* block_copy_src, Tensor* block_copy_dst,
    cudaStream_t stream);

// Verify variant for DSpark speculative rounds (V in [2..8]): fuses TP2 packet AllReduce,
// optional FP32->BF16 cast, optional block_copy, static SConv, residual add, and verify state save!
void inkling2_tp2_packet_allreduce_sconv_verify(
    const Tensor& partial_in, void* local_storage, void* peer_storage, std::size_t epoch_bytes,
    const Tensor& sconv_weight, const float* state_pool, float* verify_states_pool,
    const std::int32_t* lane_ids, std::int32_t batch_size, std::int32_t verify_len,
    std::size_t state_lane_stride, std::int32_t max_verify_len, Tensor& out,
    const Tensor* residual_add, const Tensor* block_copy_src, Tensor* block_copy_dst,
    cudaStream_t stream);

// Fused TP2 direct-P2P packet AllReduce + in-place residual_add (for DSpark MTP layers!).
// Uses exact same 64-thread two-epoch packet protocol: residual_inout += bf16(rank0 + rank1).
void inkling2_tp2_packet_allreduce_residual(
    const Tensor& partial_in, void* local_storage, void* peer_storage, std::size_t epoch_bytes,
    Tensor& residual_inout, cudaStream_t stream);

// Dedicated zero-barrier per-pack (288-CTA) TP2 direct-P2P Packet AllReduce + static SConv
// arguments for T in [1..4] decode / verify projection epilogues (o_proj and T==1 MoE w2).
// Buffer layout per rank: [2 * 4 * 288] Bf16x8Pack (initialized to 0xFF) + [288] unsigned epochs (=0)
// = 38,016 bytes total. Must only be used when the corresponding `inkling2_can_fuse_tp2_ar_sconv_*`
// occupancy query confirms >= 288 co-resident CTAs on BOTH ranks (guarantees deadlock freedom).
struct Inkling2Tp2ArSconvArgs {
    void* pkt_local              = nullptr;
    void* pkt_peer               = nullptr;
    const void* sconv_weight     = nullptr; // BF16 [4, 2304]
    float* state_pool            = nullptr; // FP32 state_base + layer_sconv_off
    float* verify_pool           = nullptr; // non-null => verify mode (writes snapshots, keeps state_pool)
    const std::int32_t* lane_ids = nullptr; // I32 [batch_size]
    std::size_t lane_stride      = 0;       // lane_sconv_floats
    std::int32_t max_verify_len  = 0;       // max verify snapshots per lane (verify mode)
    const void* residual_add     = nullptr; // optional BF16 [2304, T]
    const void* block_copy_src   = nullptr; // optional BF16 [2304, T]
    void* block_copy_dst         = nullptr; // optional BF16 [2304, T]
};

constexpr std::size_t kInkling2FusedTp2PktMaxT         = 4ULL;
constexpr std::size_t kInkling2FusedTp2PktPayloadBytes =
    2ULL * kInkling2FusedTp2PktMaxT * 288ULL * 16ULL;                            // 36,864 B
constexpr std::size_t kInkling2FusedTp2PktEpochBytes = (288ULL + 32ULL) * 4ULL; // 1,280 B (288 epochs + 32 row_done)
constexpr std::size_t kInkling2FusedTp2PktTotalBytes =
    kInkling2FusedTp2PktPayloadBytes + kInkling2FusedTp2PktEpochBytes;          // 38,144 B

constexpr std::size_t kInkling2ArgmaxPktMaxCols      = 64ULL;
constexpr std::size_t kInkling2ArgmaxPktPayloadBytes = 2ULL * kInkling2ArgmaxPktMaxCols * 16ULL; // 2,048 B
constexpr std::size_t kInkling2ArgmaxPktEpochBytes   = 256ULL;
constexpr std::size_t kInkling2ArgmaxPktTotalBytes =
    kInkling2ArgmaxPktPayloadBytes + kInkling2ArgmaxPktEpochBytes; // 2,304 B

// Zero-event two-epoch TP2 direct-P2P packet argmax (columns <= 64, 1 CTA of 64 threads).
// Eliminates cross-GPU cudaEvent dependencies inside Decode/Verify/Draft graphs so each GPU
// can capture and launch an independent single-device CUDA Graph with ~5 us skew.
void inkling2_tp2_packet_allreduce_argmax(const Tensor& local_vals, const Tensor& local_ids,
                                          void* argmax_pkt_local, void* argmax_pkt_peer,
                                          int rank, std::int32_t shard_rows,
                                          Tensor& output_ids, cudaStream_t stream);

// Query whether `device` can hold all 288 CTAs co-resident (deadlock-free) for fused AR+SConv.
bool inkling2_can_fuse_tp2_ar_sconv_t1_oproj(int device);
bool inkling2_can_fuse_tp2_ar_sconv_small_t_oproj(int device);
bool inkling2_can_fuse_tp2_ar_sconv_t1_moe(int device);
bool inkling2_can_fuse_tp2_ar_sconv_small_t_moe(int device);

// Fused T == 1 BF16 row-parallel linear (N=2304, K%8==0) + TP2 Packet AllReduce + static SConv
// (+ optional residual_add / block_copy) in ONE zero-barrier 288-CTA launch!
void inkling2_bf16_linear_tp2_ar_sconv_t1(const Tensor& x, const Tensor& w,
                                          const Inkling2Tp2ArSconvArgs& ar, Tensor& out,
                                          cudaStream_t stream);

// Fused T in [2..4] BF16 row-parallel linear (N=2304, K%8==0) + TP2 Packet AllReduce + static SConv
// (Decode for B in [2..4] with verify_pool==nullptr, OR Verify for B==1, V in [2..4] with verify_pool!=nullptr)!
void inkling2_bf16_linear_tp2_ar_sconv_small_t(const Tensor& x, const Tensor& w,
                                               const Inkling2Tp2ArSconvArgs& ar,
                                               std::int32_t batch_size, Tensor& out,
                                               cudaStream_t stream);

// Fused T in [2..4] BF16 row-parallel linear (N=2304, K%8==0) + TP2 Packet AllReduce + in-place
// residual_add (for DSpark MTP o_proj & down_proj using the dedicated 288-CTA packet mailbox!).
void inkling2_bf16_linear_tp2_ar_residual_small_t(const Tensor& x, const Tensor& w,
                                                  void* pkt_local, void* pkt_peer,
                                                  Tensor& residual_inout, cudaStream_t stream);

// ---------------------------------------------------------------------------
// 4. Inkling-2 Attention (L2Clip + Tau + RelBias + KV Append + SWA/Full Sink GQA)
// ---------------------------------------------------------------------------

struct Inkling2KvTarget {
    bool is_local = true;
    bool is_int8  = false; // Optional symmetric group-64 INT8 for global paged KV layers
    // For local (cyclic ring): k_buf/v_buf are BF16 [head_dim, num_kv_heads, ring_cap, max_lanes]
    void* ring_k = nullptr;
    void* ring_v = nullptr;
    std::int32_t ring_cap = 0;
    // For global (paged BF16 or I8): k_pages/v_pages are [head_dim, page_size(64), num_kv_heads, num_pages]
    void* paged_k = nullptr;
    void* paged_v = nullptr;
    // For global INT8 group-64 (is_int8 == true): FP16 [2, page_size(64), num_kv_heads, num_pages]
    void* paged_k_scales = nullptr;
    void* paged_v_scales = nullptr;
    const std::int32_t* block_tables = nullptr; // [max_logical_pages, max_lanes]
    std::int32_t max_logical_pages = 0;
};

// Optional fused K/V SConv parameters for inkling2_attn_prologue (eliminates 48 kv_sconv launches!).
struct Inkling2AttnSconvArgs {
    bool is_dynamic             = false;
    const void* k_weight        = nullptr; // BF16 [4, num_kv_heads * 128]
    const void* v_weight        = nullptr; // BF16 [4, num_kv_heads * 128]
    const void* k_dyn           = nullptr; // BF16 [4, num_kv_heads, T] (dynamic only)
    const void* v_dyn           = nullptr; // BF16 [4, num_kv_heads, T] (dynamic only)
    float* k_state_pool         = nullptr;
    float* v_state_pool         = nullptr;
    float* k_verify_pool        = nullptr; // non-null => verify mode (writes verify snapshots, keeps state_pool)
    float* v_verify_pool        = nullptr;
    std::size_t lane_stride     = 0;
    std::int32_t q_per_lane     = 1;
    std::int32_t max_verify_len = 0;
};

// Optional Last-CTA K/V SConv + K-clip + V-RMSNorm + Direct KV Write fused inside bf16_linear_{triple,5way}!
struct Inkling2QkvKvWriteArgs {
    Inkling2KvTarget kv{};
    Inkling2AttnSconvArgs sconv{};
    const std::int32_t* positions = nullptr; // I32 [T]
    const std::int32_t* tok_lanes = nullptr; // I32 [T]
    std::int32_t* kv_done         = nullptr; // I32 [num_kv_heads] pre-zeroed
    std::int32_t num_kv_heads     = 0;
    float qk_clip_threshold       = 0.0f;
    float eps                     = 1e-6f;
};

// Optional inline Q-clip + R-clip + SMEM R@rel_proj fused inside inkling2_attn_decode_verify!
// Eliminates all 48 attn_prologue_fused launches on Decode/Verify when combined with Inkling2QkvKvWriteArgs!
struct Inkling2AttnFusedPrologueArgs {
    const void* q_clip_scale    = nullptr; // BF16 [128, num_q_heads]
    const void* rel_clip_scale  = nullptr; // BF16 [16, num_q_heads]
    const void* rel_logits_proj = nullptr; // BF16 [1024, 16]
    float qk_clip_threshold     = 0.0f;
    float rel_clip_threshold    = 0.0f;
    float log_floor             = 0.0f;
    float log_alpha             = 0.0f;
    float eps                   = 1e-6f;
};

// Fused prologue:
//   - Extracts Q, R from packed q_gate_r_sink [q_dim + q_dim + r_dim + n_q, T]
//   - Applies q_l2_clip (+ tau if !is_local) -> q_out [head_dim, n_q, T]
//   - Optionally applies static/dynamic K/V SConv directly in registers (sconv != nullptr)!
//   - Applies k_l2_clip -> writes directly to KV cache at (lane_ids[t], positions[t])
//   - Applies v_unweighted_rmsnorm -> writes directly to KV cache at (lane_ids[t], positions[t])
//   - Applies rel_l2_clip (+ tau if !is_local) -> computes rel_bias [1024, n_q, T] (FP32) = R @ proj
void inkling2_attn_prologue(const Tensor& q_gate_r_sink, const Tensor& k_in, const Tensor& v_in,
                            const Tensor& q_clip_scale, const Tensor& rel_clip_scale,
                            const Tensor& rel_logits_proj, const std::int32_t* positions,
                            const std::int32_t* lane_ids, std::int32_t tokens,
                            std::int32_t num_q_heads, std::int32_t num_kv_heads,
                            const Inkling2KvTarget& kv, bool is_local, float qk_clip_threshold,
                            float rel_clip_threshold, float log_floor, float log_alpha, float eps,
                            Tensor& q_out, Tensor& rel_bias_out, cudaStream_t stream,
                            const Inkling2AttnSconvArgs* sconv = nullptr);

// Decode / Verify attention (batched across `batch_size` lanes, `q_per_lane` in [1..8]).
// Reads Q [128, n_q, T], rel_bias [1024, n_q, T] (FP32), gate & sinks from packed q_gate_r_sink,
// attends to cyclic SWA-1024 or paged global BF16 KV, applies sink absorption + sigmoid(gate),
// writes BF16 out [n_q * 128, T].
// split_scratch: FP32 scratch buffer of size >= batch_size * q_per_lane * n_q * max_splits * (128 + 4).
// split_done: optional pre-zeroed I32[batch_size * q_per_lane * num_q_heads] enabling single-launch
// adaptive Last-CTA Q-head Split-KV (eliminates all 48 reduce launches and skips scratch at short context!).
void inkling2_attn_decode_verify(const Tensor& q, const Tensor& q_gate_r_sink,
                                 const Tensor& rel_bias_f32, const Inkling2KvTarget& kv,
                                 const std::int32_t* lane_ids, const std::int32_t* q_positions,
                                 std::int32_t batch_size, std::int32_t q_per_lane,
                                 std::int32_t num_q_heads, std::int32_t num_kv_heads,
                                 std::int32_t swa_window, float* split_scratch,
                                 std::int32_t max_splits, Tensor& out, cudaStream_t stream,
                                 std::int32_t* split_done                       = nullptr,
                                 const Inkling2AttnFusedPrologueArgs* fused_pro = nullptr,
                                 bool prefer_qhead                              = false);

// Prefill attention (single lane, `tokens` contiguous queries starting at `start_pos`).
// Same exact relative-bias, sink absorption, SWA-1024 / global causal semantics + sigmoid(gate).
void inkling2_attn_prefill(const Tensor& q, const Tensor& q_gate_r_sink,
                           const Tensor& rel_bias_f32, const Inkling2KvTarget& kv,
                           std::int32_t lane, std::int32_t start_pos, std::int32_t tokens,
                           std::int32_t num_q_heads, std::int32_t num_kv_heads,
                           std::int32_t swa_window, Tensor& out, cudaStream_t stream);

// ---------------------------------------------------------------------------
// 5. Sparse MoE (Router + NVFP4 / MXFP8 Experts with Softcapped SwiGLU)
// ---------------------------------------------------------------------------

struct Inkling2MoeScratch {
    float* router_logits;       // [128, max_T]
    std::int32_t* topk_ids;     // [8, max_T]
    float* topk_weights;        // [8, max_T]
    std::int32_t* expert_counts;  // [128]
    std::int32_t* expert_offsets; // [129]
    std::int32_t* sorted_pairs;   // [max_T * 8] (encodes (tok << 3) | slot)
    std::int32_t* active_experts; // [128]
    std::int32_t* num_active;     // [1]
    void* intermediate_bf16;      // BF16 [inter_local, max_T * 8]
    float* accum_f32;             // FP32 [2304, max_T]
    std::int32_t* router_done;    // I32 [1] pre-zeroed counter for Last-CTA fused router (optional)
};

// Pre-warm per-device MoE FP16 staging scratch before CUDA Graph capture.
void inkling2_ensure_moe_scratch(int device, std::size_t max_tokens = 1024);

// Router: sigmoid(logits) + bias top-8 + scaled renorm (route_scale = 8.0), plus GPU grouping for T > 1.
void inkling2_moe_route(const Tensor& router_logits_f32, const Tensor& router_bias_f32,
                        float route_scale, Inkling2MoeScratch& scratch, std::int32_t tokens,
                        cudaStream_t stream);

// Fused Router GEMV + sigmoid + bias top-8 (+ grouping for T <= 8) in ONE launch via Last-CTA sync!
// prep_mode: 0 = router only; 1 = also prestage x for NVFP4 + zero accum_f32 (T=2..8);
//            2 = also prestage x for MXFP8 + zero accum_f32 (T=2..8).
void inkling2_moe_router_fused(const Tensor& x, const Tensor& router_weight,
                               const Tensor& router_bias_f32, float route_scale,
                               Inkling2MoeScratch& scratch, cudaStream_t stream,
                               std::int32_t prep_mode = 0);

// Fused Pre-MoE Non-Core: Block AttnRes (S in [1..5], Q=1) + post-RMSNorm (mlp_norm)
// + Router GEMV + sigmoid+bias Bitonic Top-8 + optional x_staged in ONE launch at T == 1
// (T in [2..8] uses zero-redundancy T-CTA AttnRes+mlp_norm+prep + 128-CTA 0-spin Bitonic router).
void inkling2_attn_res_moe_router_fused(const void* const* source_ptrs, std::int32_t num_sources,
                                        const Tensor& query_f32, const Tensor& mlp_norm_w,
                                        const Tensor& router_weight, const Tensor& router_bias_f32,
                                        float route_scale, float eps, Tensor& mlp_out,
                                        Inkling2MoeScratch& scratch, cudaStream_t stream,
                                        std::int32_t prep_mode = 0);

// Mega-fused Pre-MoE Core: Block AttnRes (S in [1..5], Q=1) + Loop Control Prep + Down + UpBlend
// + Post-RMSNorm (mlp_norm) + Router GEMV + Bitonic Top-8 + optional x_staged in ONE launch at T == 1
// (T >= 2 uses 4-barrier attn_res_mix_and_prep + single-launch 64x288 loop_control + 128-CTA Bitonic router).
void inkling2_attn_res_loop_ctrl_moe_router_fused(
    const void* const* source_ptrs, std::int32_t num_sources, const Tensor& query_f32,
    const Tensor& msg, const Tensor& down_w, const Tensor& gain_forget_w,
    const Tensor& mlp_norm_w, const Tensor& router_weight, const Tensor& router_bias_f32,
    float route_scale, float eps, Tensor& scratch_cur, Tensor& scratch_z, Tensor& scratch_h,
    Tensor& scratch_gf, std::int32_t* ctrl_done, Tensor& mlp_out, Inkling2MoeScratch& scratch,
    cudaStream_t stream, std::int32_t prep_mode = 0);

// NVFP4 MoE (layers 0..19): num_slabs = 1 (TP2, inter_local=576) or 2 (TP1, inter_local=1152).
// w13_codes: U8 [num_slabs, 128, 1152, 1152], w13_scales: FP8_E4M3 [num_slabs, 128, 1152, 144]
// w2_codes:  U8 [num_slabs, 128, 2304, 288],  w2_scales:  FP8_E4M3 [num_slabs, 128, 2304, 36]
// skip_prep: true when inkling2_moe_router_fused already ran prep_mode=1.
// skip_cast_out: true when caller consumes scratch.accum_f32 directly (e.g. fused TP2 AR+SConv).
// fused_ar: optional T==1 TP2 direct-P2P AR + static SConv epilogue fused directly into w2!
void inkling2_moe_nvfp4_forward(const Tensor& x, const void* w13_codes, const void* w13_scales,
                                const float* w13_amax, const float* w13_denom,
                                const void* w2_codes, const void* w2_scales,
                                const float* w2_amax, const float* w2_denom,
                                std::int32_t num_slabs, float gate_cap, float up_cap,
                                Inkling2MoeScratch& scratch, Tensor& out, cudaStream_t stream,
                                bool skip_prep = false, bool skip_cast_out = false,
                                const Inkling2Tp2ArSconvArgs* fused_ar = nullptr);

// MXFP8 MoE (layers 20..23): num_slabs = 1 (TP2) or 2 (TP1).
// w13_codes: FP8_E4M3 [num_slabs, 128, 1152, 2304], w13_scales: U8 [num_slabs, 128, 1152, 72]
// w2_codes:  FP8_E4M3 [num_slabs, 128, 2304, 576],  w2_scales:  U8 [num_slabs, 128, 2304, 18]
void inkling2_moe_mxfp8_forward(const Tensor& x, const void* w13_codes, const void* w13_scales,
                                const void* w2_codes, const void* w2_scales,
                                std::int32_t num_slabs, float gate_cap, float up_cap,
                                Inkling2MoeScratch& scratch, Tensor& out, cudaStream_t stream,
                                bool skip_prep = false, bool skip_cast_out = false,
                                const Inkling2Tp2ArSconvArgs* fused_ar = nullptr);

// ---------------------------------------------------------------------------
// 6. DSpark MTP Drafter Ops
// ---------------------------------------------------------------------------

// mix_rmsnorm: mixes 4 target hidden states [H, 4, T] with softmax(fuse_weight)[row], then RMSNorm.
void inkling2_mtp_mix_rmsnorm(const Tensor& target_hiddens, const Tensor& fuse_weight,
                              std::int32_t row, const Tensor& norm_weight, float eps,
                              Tensor& out, cudaStream_t stream);

// Indexed variant: reads target_hiddens[:, :, src_indices[t]] -> writes out[:, dst_indices[t]] (or [t] if null).
void inkling2_mtp_mix_rmsnorm_indexed(const Tensor& target_hiddens, const std::int32_t* src_indices,
                                      const std::int32_t* dst_indices, std::int32_t count,
                                      const Tensor& fuse_weight, std::int32_t row,
                                      const Tensor& norm_weight, float eps, Tensor& out,
                                      cudaStream_t stream);

// Batched 3-layer ctx mix_rmsnorm + f_rnn mix_rmsnorm in ONE launch (eliminates 3 launches!).
void inkling2_mtp_mix_rmsnorm_batch3_and_frnn(
    const Tensor& target_hiddens, const std::int32_t* ctx_src_indices, std::int32_t ctx_count,
    const std::int32_t* frnn_src_indices, const std::int32_t* frnn_dst_indices,
    std::int32_t frnn_count, const Tensor& fuse_weight,
    const Tensor& norm0, const Tensor& norm1, const Tensor& norm2, const Tensor& frnn_norm,
    float eps, Tensor& out0, Tensor& out1, Tensor& out2, Tensor& out_frnn, cudaStream_t stream);

// Context KV norm + NeoX RoPE + write into MTP KV cache (cyclic SWA-1024 for layers 0,2; paged for layer 1).
void inkling2_mtp_ctx_kv_write(const Tensor& kv_ctx, const Tensor& k_norm_ctx_w,
                               const std::int32_t* positions, const std::int32_t* lane_ids,
                               std::int32_t tokens, std::int32_t num_kv_heads, float rope_theta,
                               float eps, const Inkling2KvTarget& kv, cudaStream_t stream);

// Batched 3-layer context KV write in ONE launch!
void inkling2_mtp_ctx_kv_write_3(const Tensor& kv_ctx0, const Tensor& k_norm0, const Inkling2KvTarget& kv0,
                                 const Tensor& kv_ctx1, const Tensor& k_norm1, const Inkling2KvTarget& kv1,
                                 const Tensor& kv_ctx2, const Tensor& k_norm2, const Inkling2KvTarget& kv2,
                                 const std::int32_t* positions, const std::int32_t* lane_ids,
                                 std::int32_t tokens, std::int32_t num_kv_heads, float rope_theta,
                                 float eps, cudaStream_t stream);

// Block Q/K norm + NeoX RoPE (in-place / split from packed qkv [q+k+v, T]).
void inkling2_mtp_block_qkv_rope(const Tensor& qkv, const Tensor& q_norm_w, const Tensor& k_norm_w,
                                 const std::int32_t* positions, std::int32_t tokens,
                                 std::int32_t num_q_heads, std::int32_t num_kv_heads,
                                 float rope_theta, float eps, Tensor& q_out, Tensor& k_out,
                                 Tensor& v_out, cudaStream_t stream);

// Non-causal block attention over [ctx_kv_window, block_kv] for `batch_size` lanes, `block_size<=8`.
// `ctx_lens[b]` is number of context KV tokens before the block's anchor position.
// Optional `split_scratch` ([132, max_splits, num_q_heads, batch_size * block_size] FP32) and
// pre-zeroed `split_done` ([num_q_heads * batch_size * block_size] I32) enable single-launch
// Q-head Adaptive Last-CTA Split-KV saturating all 80 SMs across both short and 4K+ context!
void inkling2_mtp_block_attention(const Tensor& q, const Tensor& k_block, const Tensor& v_block,
                                  const Inkling2KvTarget& kv, const std::int32_t* lane_ids,
                                  const std::int32_t* ctx_lens, std::int32_t batch_size,
                                  std::int32_t block_size, std::int32_t num_q_heads,
                                  std::int32_t num_kv_heads, std::int32_t swa_window,
                                  Tensor& out, cudaStream_t stream,
                                  float* split_scratch = nullptr, std::int32_t max_splits = 1,
                                  std::int32_t* split_done = nullptr,
                                  bool per_query_swa       = false);

// Standard SiLU(gate) * up on packed gate_up [2*inter, T] (split halves: gate = [0..inter), up = [inter..2*inter)).
void inkling2_silu_mul_packed(const Tensor& gate_up, Tensor& out, cudaStream_t stream);

// Markov RNN input gather & gate update:
//   z = [state, markov_w1[prev_tok], hidden_i, f_rnn] -> proj = z @ rnn_w^T + rnn_b
//   gate = sigmoid(g_raw), state' = gate * state + (1 - gate) * tanh(c_raw), latent = tanh(o_raw).
void inkling2_mtp_markov_rnn_prep(const Tensor& state, const Tensor& prev_tokens,
                                  const Tensor& markov_w1, const Tensor& hidden_block,
                                  std::int32_t block_pos, std::int32_t block_size,
                                  const Tensor& f_rnn, Tensor& z_out, cudaStream_t stream);

void inkling2_mtp_markov_rnn_gates(const Tensor& proj, Tensor& state, Tensor& latent_out,
                                   cudaStream_t stream);

// Fused Markov RNN step (prep + [5120->768] BF16 linear + gates) in ONE launch (ZERO z/proj HBM!).
// Uses disjoint state_in / state_out ping-pong buffers for 100% race-free parallel execution.
void inkling2_mtp_markov_rnn_step(const Tensor& state_in, const Tensor& prev_tokens,
                                  const Tensor& markov_w1, const Tensor& hidden_block,
                                  std::int32_t block_pos, std::int32_t block_size,
                                  const Tensor& f_rnn, const Tensor& proj_w, const Tensor& proj_b,
                                  Tensor& state_out, Tensor& latent_out, cudaStream_t stream);

// Assemble draft block embeddings: slot 0 = anchor_embed[b], slots 1..block_size-1 = mask_embed.
void inkling2_mtp_build_block_embed(const Tensor& anchor_embed, const Tensor& mask_embed,
                                    std::int32_t batch_size, std::int32_t block_size,
                                    Tensor& out, cudaStream_t stream);

// Copy h [H, T] into target_caps [H, 4, T] at slot in {0, 1, 2, 3}.
void inkling2_mtp_capture_slot(const Tensor& h, Tensor& target_caps, std::int32_t slot,
                               cudaStream_t stream);

// One-time startup transpose of BF16 [C, R] -> BF16 [R, C] (for precomputing folded Markov head).
void inkling2_bf16_transpose_2d(const Tensor& src, Tensor& dst, cudaStream_t stream);

// Pack slice of BF16 [H, B * block_size] at positions 1..block_size-1 into [H, B * (block_size - 1)].
void inkling2_mtp_extract_draft_hiddens(const Tensor& hidden_block, std::int32_t batch_size,
                                        std::int32_t block_size, Tensor& out, cudaStream_t stream);

// Fused MTP final RMSNorm (in-place on hidden_block) + extract draft hiddens + zero RNN state (1 launch!).
void inkling2_mtp_final_norm_extract_zero(Tensor& hidden_block, const Tensor& final_norm_w,
                                          float eps, std::int32_t batch_size,
                                          std::int32_t block_size, Tensor& draft_out,
                                          Tensor& rnn_state_to_zero, cudaStream_t stream);

// ---------------------------------------------------------------------------
// 7. Inkling-2-Mini-DFlash2 Drafter Ops
// ---------------------------------------------------------------------------

constexpr std::size_t kInkling2DFlashTopkPktMaxCols = 64ULL;
constexpr std::size_t kInkling2DFlashTopkPktPayloadBytes =
    2ULL * kInkling2DFlashTopkPktMaxCols * 16ULL * sizeof(std::uint64_t); // 16,384 B
constexpr std::size_t kInkling2DFlashTopkPktEpochBytes =
    kInkling2DFlashTopkPktMaxCols * sizeof(std::uint32_t); // 256 B
constexpr std::size_t kInkling2DFlashTopkPktTotalBytes =
    kInkling2DFlashTopkPktPayloadBytes + kInkling2DFlashTopkPktEpochBytes; // 16,640 B

// Gather `count` rows of [4 * H] BF16 from target_caps [H, 4, max_T] at `src_indices[0..count-1]`
// into contiguous flat_out [4 * H, count].
void inkling2_dflash_gather_caps(const Tensor& target_caps, const std::int32_t* src_indices,
                                 std::int32_t count, Tensor& flat_out, cudaStream_t stream);

// Batched 5-layer DFlash2 context KV write: K-RMSNorm + NeoX RoPE (theta=10000) + cyclic SWA-2048 write.
void inkling2_dflash_ctx_kv_write_5(const Tensor* const kv_ctx[5], const Tensor* const k_norm[5],
                                    const Inkling2KvTarget kv[5], const std::int32_t* positions,
                                    const std::int32_t* lane_ids, std::int32_t tokens,
                                    std::int32_t num_kv_heads, float rope_theta, float eps,
                                    cudaStream_t stream);

// 2-tap dynamic grouped convolution for DFlash2 (group_size=16, kernel_size=2, side in {0, 1}).
// x: BF16 [H, batch_size * block_size], dyn: BF16 [4*(H/16), batch_size * block_size],
// base_kernel: BF16 [H, 2, 2], out: BF16 [H, batch_size * block_size] (must not alias x).
// Optional residual_add (may alias out): computes out = bf16(float(bf16(conv)) + float(residual_add)).
void inkling2_dflash2_conv(const Tensor& x, const Tensor& dyn, const Tensor& base_kernel,
                           std::int32_t side, std::int32_t batch_size, std::int32_t block_size,
                           Tensor& out, cudaStream_t stream, const Tensor* residual_add = nullptr);

// Split-source block Q/K RMSNorm + NeoX RoPE + V copy for DFlash2 (q_raw [q_dim, T], kv_raw [2*kv_dim, T]).
void inkling2_dflash_block_qkv_rope(const Tensor& q_raw, const Tensor& kv_raw,
                                    const Tensor& q_norm_w, const Tensor& k_norm_w,
                                    const std::int32_t* positions, std::int32_t tokens,
                                    std::int32_t num_q_heads, std::int32_t num_kv_heads,
                                    float rope_theta, float eps, Tensor& q_out, Tensor& k_out,
                                    Tensor& v_out, cudaStream_t stream);

// Fused DFlash2 final RMSNorm on block slots 1..block_size-1 directly into draft_out [H, B*(block_size-1)].
void inkling2_dflash_final_norm_extract(const Tensor& hidden_block, const Tensor& final_norm_w,
                                        float eps, std::int32_t batch_size,
                                        std::int32_t block_size, Tensor& draft_out,
                                        cudaStream_t stream);

// Local Top-16 (unary_val, ~global_id) U64 key extraction over [0, valid_rows) of each column of
// unary_logits BF16 [row_stride, cols]. partial_keys: U64 [16, ceil(valid_rows/2048), cols],
// local_keys: U64 [16, cols] sorted descending.
void inkling2_dflash2_local_topk16(const Tensor& unary_logits, std::int32_t valid_rows,
                                   std::int32_t global_id_offset, Tensor& partial_keys,
                                   Tensor& local_keys, cudaStream_t stream);

// Zero-event two-epoch direct-P2P TP2 exchange + 16+16 -> 16 descending merge (Split-Graph safe!).
void inkling2_tp2_packet_exchange_merge_topk16(const Tensor& local_keys, void* pkt_local,
                                               void* pkt_peer, Tensor& global_keys,
                                               cudaStream_t stream);

// Non-P2P TP2 fallback: merges gathered U64 [32, cols] (two sorted 16-key halves) -> U64 [16, cols].
void inkling2_dflash2_merge_topk16_keys(const Tensor& gathered_keys_32, Tensor& global_keys_16,
                                        cudaStream_t stream);

// Greedy bilinear candidate selector walk with post-correction softcap (`selector_softcap_mode="after_correction"`).
// global_keys: U64 [16, batch_size * draft_tokens], gate: BF16 [rank, batch_size * draft_tokens],
// pred_codebook / succ_codebook: BF16 [rank, vocab], anchors: I32 [batch_size],
// out_ids: I32 [batch_size * draft_tokens].
void inkling2_dflash2_selector_walk(const Tensor& global_keys, const Tensor& gate,
                                    const Tensor& pred_codebook, const Tensor& succ_codebook,
                                    const std::int32_t* anchors, std::int32_t batch_size,
                                    std::int32_t draft_tokens, float softcap,
                                    std::int32_t* out_ids, cudaStream_t stream);

} // namespace ninfer::ops
