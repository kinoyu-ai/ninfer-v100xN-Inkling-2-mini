#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::inkling2_mini::detail {

// ---------------------------------------------------------------------------
// O(1) Per-Lane N-Gram Suffix Matcher (Prompt + Generated History Lookup)
// ---------------------------------------------------------------------------
// Maintains an exact committed token history and a cache-resident chained hash
// table keyed on 3-grams. Queries find the longest exact suffix match (up to
// kMaxMatchLen, breaking ties by most recent occurrence) in < 1 us on CPU.
class NgramDraftIndex {
public:
    static constexpr std::uint32_t kBuckets     = 16384;
    static constexpr std::uint32_t kBucketMask  = kBuckets - 1;
    static constexpr int kMinIndexedLen         = 3;
    static constexpr int kMaxMatchLen           = 16;
    static constexpr int kMaxChainWalk          = 32;

    struct Match {
        bool hit         = false;
        int draft_len    = 0;
        int match_len    = 0;
        int match_pos    = -1;
    };

    NgramDraftIndex() = default;

    void reset() noexcept {
        tokens_.clear();
        prev_pos_.clear();
        ++generation_;
        if (generation_ == 0) {
            bucket_gen_.fill(0);
            generation_ = 1;
        }
    }

    void reserve(std::size_t n) {
        tokens_.reserve(n);
        prev_pos_.reserve(n);
    }

    void push_token(std::int32_t tok) {
        const std::int32_t pos = static_cast<std::int32_t>(tokens_.size());
        tokens_.push_back(tok);
        prev_pos_.push_back(-1);
        if (pos >= 2) {
            const std::uint32_t b = hash3(tokens_[static_cast<std::size_t>(pos - 2)],
                                          tokens_[static_cast<std::size_t>(pos - 1)], tok);
            if (bucket_gen_[b] == generation_) {
                prev_pos_[static_cast<std::size_t>(pos)] = bucket_head_[b];
            } else {
                bucket_gen_[b] = generation_;
            }
            bucket_head_[b] = pos;
        }
    }

    void push_tokens(std::span<const std::int32_t> toks) {
        if (toks.empty()) { return; }
        reserve(tokens_.size() + toks.size());
        for (const std::int32_t t : toks) { push_token(t); }
    }

    [[nodiscard]] std::size_t size() const noexcept { return tokens_.size(); }

    // Finds the longest suffix match (>= min_ngram, >= 3) strictly before the
    // current end of history, and copies up to max_draft continuation tokens.
    [[nodiscard]] Match lookup(int max_draft, int min_ngram, std::int32_t* out_drafts) const noexcept {
        Match best{};
        if (max_draft <= 0 || out_drafts == nullptr) { return best; }
        const int min_m = std::max(kMinIndexedLen, min_ngram);
        const int n     = static_cast<int>(tokens_.size());
        if (n < min_m + 1) { return best; }

        const int last           = n - 1;
        const std::int32_t t0    = tokens_[static_cast<std::size_t>(last)];
        const std::int32_t t1    = tokens_[static_cast<std::size_t>(last - 1)];
        const std::int32_t t2    = tokens_[static_cast<std::size_t>(last - 2)];
        const std::uint32_t b    = hash3(t2, t1, t0);
        if (bucket_gen_[b] != generation_) { return best; }

        int best_avail = 0;
        int p          = bucket_head_[b];
        int steps      = 0;
        while (p >= 2 && steps < kMaxChainWalk) {
            const int next_p = prev_pos_[static_cast<std::size_t>(p)];
            if (p < last) {
                ++steps;
                if (tokens_[static_cast<std::size_t>(p)] == t0 &&
                    tokens_[static_cast<std::size_t>(p - 1)] == t1 &&
                    tokens_[static_cast<std::size_t>(p - 2)] == t2) {
                    int mlen = 3;
                    const int max_ext = std::min(kMaxMatchLen, p + 1);
                    while (mlen < max_ext &&
                           tokens_[static_cast<std::size_t>(p - mlen)] ==
                               tokens_[static_cast<std::size_t>(last - mlen)]) {
                        ++mlen;
                    }
                    if (mlen >= min_m) {
                        const int avail = std::min(max_draft, last - p);
                        // Prefer strictly longer suffix match; on tie prefer first (most recent)
                        // unless an equally long match unlocks more continuation tokens when
                        // the current best only had a 1-token tail.
                        if (!best.hit || mlen > best.match_len ||
                            (mlen == best.match_len && best_avail < 2 && avail > best_avail)) {
                            best.hit       = true;
                            best.match_len = mlen;
                            best.match_pos = p;
                            best_avail     = avail;
                            if (mlen >= kMaxMatchLen && avail >= max_draft) { break; }
                        }
                    }
                }
            }
            p = next_p;
        }

        if (!best.hit) { return best; }
        best.draft_len = best_avail;
        for (int k = 0; k < best.draft_len; ++k) {
            out_drafts[k] = tokens_[static_cast<std::size_t>(best.match_pos + 1 + k)];
        }
        return best;
    }

private:
    static std::uint32_t hash3(std::int32_t a, std::int32_t b, std::int32_t c) noexcept {
        std::uint64_t h = static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) *
                          0x9E3779B97F4A7C15ULL;
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(b)) * 0xBF58476D1CE4E5B9ULL;
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(c)) * 0x94D049BB133111EBULL;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        return static_cast<std::uint32_t>(h) & kBucketMask;
    }

    std::vector<std::int32_t> tokens_;
    std::vector<std::int32_t> prev_pos_;
    std::array<std::int32_t, kBuckets> bucket_head_{};
    std::array<std::uint32_t, kBuckets> bucket_gen_{};
    std::uint32_t generation_ = 1;
};

// ---------------------------------------------------------------------------
// Adaptive Throughput-Maximizing Draft Controller (Hybrid N-Gram + DSpark)
// ---------------------------------------------------------------------------
// Tracks per-slot conditional acceptance probabilities for DSpark, separate
// hit-rate EWMAs for 3-gram and >=4-gram matches, and live wall-clock round
// latencies T(d). Every round chooses between:
//   - N-gram hit (skips the ~1.45 ms DSpark drafter when expected tok/s wins),
//   - DSpark with optimal draft length d in [1..max_draft_], or
//   - Normal decode (d = 0) when DSpark acceptance is too low to beat Normal,
//     with lightweight periodic probing to re-engage on structured segments.
class AdaptiveDraftController {
public:
    static constexpr int kMaxDrafts          = 7;
    static constexpr int kMaxBatch           = 8;
    static constexpr int kWarmupDsparkRounds = 6;
    static constexpr int kMinDwellRounds     = 4;
    static constexpr int kProbeInterval      = 12;

    struct Decision {
        bool use_ngram = false;
        int draft_len  = 0; // 0 => Normal 1-token decode
    };

    struct BatchCoordState {
        int current_d     = -1; // < 0 => uninitialized
        int dwell_rounds  = 0;
        int normal_streak = 0;
        bool in_probe     = false;

        void reset() noexcept {
            current_d     = -1;
            dwell_rounds  = 0;
            normal_streak = 0;
            in_probe      = false;
        }
    };

    struct BatchDecision {
        int draft_len = 0; // 0 => Normal 1-token decode for entire batch
        bool is_probe = false;
        std::array<bool, kMaxBatch> lane_use_ngram{};
    };

    void reset(int max_draft, bool is_dflash2 = false) noexcept {
        max_draft_  = std::clamp(max_draft, 0, kMaxDrafts);
        is_dflash2_ = is_dflash2;
        if (is_dflash2_) {
            // DFlash2 B=1 priors (flat ~1.45 ms drafter across D=1..7, high multi-token acceptance);
            // live EWMA recalibrates online per batch size on the actual hardware.
            dspark_ms_[1] = {6.30f, 9.75f, 11.40f, 12.90f, 14.55f, 16.20f, 17.85f, 19.50f};
            ngram_ms_[1]  = {6.30f, 8.50f, 10.10f, 11.55f, 13.20f, 14.90f, 16.60f, 18.30f};
            cond_acc_     = {0.82f, 0.78f, 0.74f, 0.70f, 0.66f, 0.62f, 0.58f};
        } else {
            // Hardware-informed B=1 priors (150 W V100x2 PCIe P2P); live EWMA recalibrates online.
            dspark_ms_[1] = {6.30f, 9.80f, 11.50f, 13.00f, 14.80f, 16.60f, 18.40f, 20.20f};
            ngram_ms_[1]  = {6.30f, 8.50f, 10.10f, 11.55f, 13.20f, 14.90f, 16.60f, 18.30f};
            // Optimistic initial per-slot conditional acceptance priors for DSpark.
            cond_acc_ = {0.68f, 0.60f, 0.52f, 0.42f, 0.36f, 0.30f, 0.25f};
        }
        // Batch-size-scaled priors for B = 2..8 on 150 W V100x2 (linear + MoE + drafter scaling)
        dspark_ms_[0] = dspark_ms_[1];
        ngram_ms_[0]  = ngram_ms_[1];
        for (int b = 2; b <= kMaxBatch; ++b) {
            const float norm_b = 6.30f + 0.65f * static_cast<float>(b - 1);
            dspark_ms_[static_cast<std::size_t>(b)][0] = norm_b;
            ngram_ms_[static_cast<std::size_t>(b)][0]  = norm_b;
            for (int d = 1; d <= kMaxDrafts; ++d) {
                const float tot_t = static_cast<float>(b * (d + 1));
                const float ver_b = 6.30f + 0.68f * (tot_t - 1.0f);
                const float drf_b =
                    is_dflash2_
                        ? (1.40f + 0.25f * static_cast<float>(b - 1))
                        : (1.20f + 0.22f * static_cast<float>(d) + 0.28f * static_cast<float>(b - 1));
                dspark_ms_[static_cast<std::size_t>(b)][static_cast<std::size_t>(d)] = ver_b + drf_b;
                ngram_ms_[static_cast<std::size_t>(b)][static_cast<std::size_t>(d)]  = ver_b + 0.20f;
            }
        }
        // Conservative prior for 3-grams so weak punctuation 3-grams don't displace strong drafter;
        // >=4-grams are nearly always verbatim copies (code edits, JSON, citations).
        ngram3_acc_ewma_      = 0.56f;
        ngram4_acc_ewma_      = 0.88f;
        ngram3_obs_           = 0;
        dspark_rounds_        = 0;
        dwell_rounds_         = 0;
        normal_streak_        = 0;
        in_probe_             = false;
        current_dspark_d_     = initial_draft_len();
    }

    [[nodiscard]] int max_draft() const noexcept { return max_draft_; }
    [[nodiscard]] bool is_dflash2() const noexcept { return is_dflash2_; }
    [[nodiscard]] int dspark_rounds() const noexcept { return dspark_rounds_; }

    // DFlash2 targets its native block_size=8 window (up to 7 drafts);
    // DSpark starts at min(max_draft_, 3) where its Markov drafter peaks on V100x2.
    [[nodiscard]] int initial_draft_len() const noexcept {
        return is_dflash2_ ? max_draft_ : std::min(max_draft_, 3);
    }

    [[nodiscard]] int current_dspark_len() const noexcept { return current_dspark_d_; }

    // Minimum n-gram length to consider during hash lookup.
    [[nodiscard]] int min_ngram_len() const noexcept {
        return (ngram3_obs_ >= 2 && ngram3_acc_ewma_ < 0.45f) ? 4 : 3;
    }

    [[nodiscard]] float est_dspark_ms(int d, int batch_size = 1) const noexcept {
        const int b = std::clamp(batch_size, 1, kMaxBatch);
        const int k = std::clamp(d, 0, kMaxDrafts);
        return dspark_ms_[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)];
    }

    [[nodiscard]] float est_ngram_ms(int d, int batch_size = 1) const noexcept {
        const int b = std::clamp(batch_size, 1, kMaxBatch);
        const int k = std::clamp(d, 0, kMaxDrafts);
        return ngram_ms_[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)];
    }

    void observe_normal(float round_ms, bool valid_timing, int batch_size = 1) noexcept {
        ++normal_streak_;
        in_probe_   = false;
        const int b = std::clamp(batch_size, 1, kMaxBatch);
        if (valid_timing && round_ms > 1.0f && round_ms < 400.0f) {
            auto& ms = dspark_ms_[static_cast<std::size_t>(b)][0];
            ms       = 0.85f * ms + 0.15f * round_ms;
            ngram_ms_[static_cast<std::size_t>(b)][0] = ms;
        }
    }

    void observe_dspark(int d_used, int acc_drafts, float round_ms, bool valid_timing,
                        int batch_size = 1) noexcept {
        if (d_used < 1 || d_used > max_draft_) { return; }
        acc_drafts = std::clamp(acc_drafts, 0, d_used);
        ++dspark_rounds_;
        ++dwell_rounds_;
        normal_streak_ = 0;

        const int b = std::clamp(batch_size, 1, kMaxBatch);
        if (valid_timing && round_ms > 1.0f && round_ms < 500.0f) {
            auto& prev = dspark_ms_[static_cast<std::size_t>(b)][static_cast<std::size_t>(d_used)];
            prev       = 0.85f * prev + 0.15f * round_ms;
        }

        // Smooth EWMA avoids premature fallback on 1-2 unlucky rounds in code comments,
        // while probes use a faster alpha so structured sections re-engage DSpark immediately.
        const bool was_probe = in_probe_;
        in_probe_            = false;
        const float alpha    = was_probe ? 0.45f : ((dspark_rounds_ <= 6) ? 0.22f : 0.14f);
        for (int k = 0; k < acc_drafts; ++k) {
            cond_acc_[static_cast<std::size_t>(k)] =
                (1.0f - alpha) * cond_acc_[static_cast<std::size_t>(k)] + alpha * 1.0f;
        }
        if (acc_drafts < d_used) {
            cond_acc_[static_cast<std::size_t>(acc_drafts)] =
                (1.0f - alpha) * cond_acc_[static_cast<std::size_t>(acc_drafts)];
        } else {
            if (was_probe) {
                // Full accept on a probe: immediately wake DSpark back up!
                current_dspark_d_ = d_used;
                dwell_rounds_     = 0;
            }
            if (d_used < max_draft_) {
                const float target =
                    std::min(0.88f, cond_acc_[static_cast<std::size_t>(d_used - 1)] * 0.90f);
                if (cond_acc_[static_cast<std::size_t>(d_used)] < target) {
                    cond_acc_[static_cast<std::size_t>(d_used)] =
                        0.85f * cond_acc_[static_cast<std::size_t>(d_used)] + 0.15f * target;
                }
            }
        }
    }

    void observe_ngram(int match_len, int d_used, int acc_drafts, float round_ms,
                       bool valid_timing, int batch_size = 1) noexcept {
        if (d_used < 1 || d_used > max_draft_) { return; }
        acc_drafts     = std::clamp(acc_drafts, 0, d_used);
        normal_streak_ = 0;
        in_probe_      = false;
        const int b    = std::clamp(batch_size, 1, kMaxBatch);
        if (valid_timing && round_ms > 1.0f && round_ms < 500.0f) {
            auto& prev = ngram_ms_[static_cast<std::size_t>(b)][static_cast<std::size_t>(d_used)];
            prev       = 0.85f * prev + 0.15f * round_ms;
        }
        // Conditional continuation probability P(accept next | accepted so far):
        // observed trials = acc_drafts successes + (1 failure if acc_drafts < d_used).
        const int trials   = std::min(d_used, acc_drafts + 1);
        const float p_cond = static_cast<float>(acc_drafts) / static_cast<float>(trials);
        if (match_len <= 3) {
            ++ngram3_obs_;
            ngram3_acc_ewma_ = 0.70f * ngram3_acc_ewma_ + 0.30f * p_cond;
        } else {
            ngram4_acc_ewma_ = 0.75f * ngram4_acc_ewma_ + 0.25f * p_cond;
        }
    }

    void mark_probe() noexcept { in_probe_ = true; }

    [[nodiscard]] float expected_emit(int d) const noexcept {
        if (d <= 0) { return 1.0f; }
        const int lim = std::min(d, max_draft_);
        float emit    = 1.0f;
        float surv    = 1.0f;
        for (int k = 0; k < lim; ++k) {
            surv *= cond_acc_[static_cast<std::size_t>(k)];
            emit += surv;
        }
        return emit;
    }

    [[nodiscard]] float expected_ngram_emit(int match_len, int d) const noexcept {
        if (d <= 0) { return 1.0f; }
        const int lim = std::min(d, max_draft_);
        const float p = (match_len <= 3) ? ngram3_acc_ewma_ : ngram4_acc_ewma_;
        float emit    = 1.0f;
        float surv    = 1.0f;
        for (int k = 0; k < lim; ++k) {
            surv *= p;
            emit += surv;
        }
        return emit;
    }

    [[nodiscard]] float expected_dspark_tps(int d, int batch_size = 1) const noexcept {
        if (d < 0 || d > max_draft_) { return 0.0f; }
        return (expected_emit(d) * 1000.0f) / std::max(1.0f, est_dspark_ms(d, batch_size));
    }

    [[nodiscard]] float expected_ngram_tps(int match_len, int d,
                                           int batch_size = 1) const noexcept {
        if (d < 1 || d > max_draft_) { return 0.0f; }
        return (expected_ngram_emit(match_len, d) * 1000.0f) /
               std::max(1.0f, est_ngram_ms(d, batch_size));
    }

    // Canonical draft lengths keep captured verify/resolve CUDA Graph count tiny
    // while covering Normal (0), sweet-spot DSpark (2, 3), and long n-gram bursts (5, 7).
    [[nodiscard]] static bool is_canonical_len(int d, int cap) noexcept {
        if (d == 0 || d == cap) { return true; }
        if (cap == 1) { return d == 1; }
        return (d == 2 || d == 3 || d == 5 || d == 7);
    }

    // Decide next round's draft source & draft length given an n-gram lookup result
    // and the maximum draft length permitted by context headroom.
    [[nodiscard]] Decision decide_next(const NgramDraftIndex::Match& ng,
                                       int max_allowed_draft,
                                       bool allow_fallback_to_normal = true,
                                       int batch_size = 1) noexcept {
        const int cap = std::min(max_draft_, max_allowed_draft);
        if (cap <= 0) { return Decision{.use_ngram = false, .draft_len = 0}; }

        // 1. Choose best DSpark candidate among canonical lengths (including d=0 Normal when allowed).
        int best_dspark = current_dspark_d_;
        if (best_dspark > cap) { best_dspark = cap; }
        if (best_dspark == 0 && !allow_fallback_to_normal) { best_dspark = std::min(cap, 2); }

        if (dspark_rounds_ >= kWarmupDsparkRounds) {
            int cand_d     = allow_fallback_to_normal ? 0 : std::min(cap, 2);
            float cand_tps = expected_dspark_tps(cand_d, batch_size);
            const int d_lo = allow_fallback_to_normal ? 0 : 1;
            for (int d = d_lo; d <= cap; ++d) {
                if (!is_canonical_len(d, cap)) { continue; }
                const float tps = expected_dspark_tps(d, batch_size);
                if (tps > cand_tps) {
                    cand_tps = tps;
                    cand_d   = d;
                }
            }
            const float cur_tps = expected_dspark_tps(best_dspark, batch_size);
            // Dropping from DSpark -> Normal requires a clear >10% deficit so temporary
            // 1-2 round dips in code comments/docstrings don't stall on Normal mode.
            const float margin =
                (cand_d == 0 && best_dspark > 0) ? 1.10f : 1.04f;
            if (cand_d != best_dspark && dwell_rounds_ >= kMinDwellRounds &&
                cand_tps > cur_tps * margin) {
                best_dspark   = cand_d;
                dwell_rounds_ = 0;
            }
        }
        current_dspark_d_ = best_dspark;

        // If we are in Normal (d=0), periodically probe the drafter to detect transitions
        // from prose into structured code/JSON/lists.
        int effective_dspark = best_dspark;
        if (effective_dspark == 0 && normal_streak_ >= kProbeInterval) {
            effective_dspark = std::min(cap, is_dflash2_ ? 3 : 2);
            normal_streak_   = 0;
            in_probe_        = true;
        }

        // 2. Compare against n-gram hit (zero drafter cost!), picking optimal canonical length.
        if (ng.hit) {
            const int ng_cap = (ng.match_len <= 3) ? std::min(cap, 3) : cap;
            const int hi_d   = std::min(ng.draft_len, ng_cap);
            const int lo_d   = (ng.match_len <= 3) ? std::min(cap, 2) : 1;
            if (hi_d >= lo_d) {
                int best_ng_d     = 0;
                float best_ng_tps = 0.0f;
                for (int d = lo_d; d <= hi_d; ++d) {
                    if (!is_canonical_len(d, cap) && d != hi_d) { continue; }
                    if (hi_d >= 2 && d == 1 && cap >= 2) { continue; }
                    const float tps = expected_ngram_tps(ng.match_len, d, batch_size);
                    if (tps > best_ng_tps) {
                        best_ng_tps = tps;
                        best_ng_d   = d;
                    }
                }
                const float best_alt = std::max(expected_dspark_tps(0, batch_size),
                                                expected_dspark_tps(effective_dspark, batch_size));
                if (best_ng_d >= lo_d && best_ng_tps >= best_alt) {
                    in_probe_ = false;
                    return Decision{.use_ngram = true, .draft_len = best_ng_d};
                }
            }
        }

        return Decision{.use_ngram = false, .draft_len = effective_dspark};
    }

    // Batch-coordinated decision for C = 2..8 greedy batches:
    // Maximizes aggregate tokens/sec across all B continuing lanes simultaneously,
    // allowing clean fallback to Normal (D = 0, zero drafter waste!) when speculative
    // batch verify loses to Normal decode, with periodic probing to re-engage on code/JSON.
    [[nodiscard]] static BatchDecision decide_batch(
        int batch_size, AdaptiveDraftController* const* ctrls,
        const NgramDraftIndex::Match* ngs, const int* max_allowed,
        BatchCoordState& coord) noexcept {
        BatchDecision out{};
        if (batch_size <= 0 || batch_size > kMaxBatch) { return out; }

        int cap        = kMaxDrafts;
        int min_rounds = 1000000;
        int sum_rounds = 0;
        for (int i = 0; i < batch_size; ++i) {
            cap        = std::min(cap, std::min(ctrls[i]->max_draft(), max_allowed[i]));
            min_rounds = std::min(min_rounds, ctrls[i]->dspark_rounds());
            sum_rounds += ctrls[i]->dspark_rounds();
        }
        if (cap <= 0) {
            coord.current_d = 0;
            coord.in_probe  = false;
            return out;
        }

        const bool is_df2 = ctrls[0]->is_dflash2();
        const int init_d  = std::min(cap, ctrls[0]->initial_draft_len());
        if (coord.current_d < 0) { coord.current_d = init_d; }
        int cur_d = std::min(coord.current_d, cap);

        const bool was_probe = coord.in_probe;
        coord.in_probe       = false;
        const bool warmed =
            (sum_rounds >= batch_size * kWarmupDsparkRounds) ||
            (min_rounds >= 2 && sum_rounds >= batch_size * 4);

        struct EvalRes {
            float tps   = 0.0f;
            int n_draft = 0;
            std::array<bool, kMaxBatch> use_ng{};
        };

        auto eval_d = [&](int d) -> EvalRes {
            EvalRes r{};
            if (d == 0) {
                float ms0 = 0.0f;
                for (int i = 0; i < batch_size; ++i) { ms0 += ctrls[i]->est_dspark_ms(0, batch_size); }
                ms0 /= static_cast<float>(batch_size);
                r.tps = (static_cast<float>(batch_size) * 1000.0f) / std::max(1.0f, ms0);
                return r;
            }
            float sum_emit  = 0.0f;
            float sum_ms_ds = 0.0f;
            float sum_ms_ng = 0.0f;
            for (int i = 0; i < batch_size; ++i) {
                const float e_ds = ctrls[i]->expected_emit(d);
                const bool ok_ng = ngs[i].hit && ngs[i].draft_len >= d &&
                                   (ngs[i].match_len > 3 || d <= 3);
                const float e_ng = ok_ng ? ctrls[i]->expected_ngram_emit(ngs[i].match_len, d) : 0.0f;
                if (ok_ng && e_ng >= e_ds * 0.98f) {
                    r.use_ng[static_cast<std::size_t>(i)] = true;
                    sum_emit += e_ng;
                } else {
                    ++r.n_draft;
                    sum_emit += e_ds;
                }
                sum_ms_ds += ctrls[i]->est_dspark_ms(d, batch_size);
                sum_ms_ng += ctrls[i]->est_ngram_ms(d, batch_size);
            }
            const float ms = ((r.n_draft == 0) ? sum_ms_ng : sum_ms_ds) / static_cast<float>(batch_size);
            r.tps = (sum_emit * 1000.0f) / std::max(1.0f, ms);
            return r;
        };

        if (!warmed) {
            if (cur_d == 0) { cur_d = init_d; }
            coord.current_d    = cur_d;
            const auto ev      = eval_d(cur_d);
            out.draft_len      = cur_d;
            out.lane_use_ngram = ev.use_ng;
            return out;
        }

        int cand_d       = 0;
        EvalRes cand_ev  = eval_d(0);
        for (int d = 1; d <= cap; ++d) {
            if (!is_canonical_len(d, cap)) { continue; }
            const auto ev = eval_d(d);
            if (ev.tps > cand_ev.tps) {
                cand_ev = ev;
                cand_d  = d;
            }
        }

        const EvalRes cur_ev = eval_d(cur_d);
        const float margin   = (cand_d == 0 && cur_d > 0) ? 1.08f : 1.04f;
        const bool allow_sw  = was_probe ? (cand_d > 0) : (coord.dwell_rounds >= kMinDwellRounds);
        if (cand_d != cur_d && allow_sw && cand_ev.tps > cur_ev.tps * margin) {
            cur_d              = cand_d;
            coord.dwell_rounds = 0;
        }
        coord.current_d = cur_d;

        if (cur_d == 0) {
            // Check if a free all-n-gram batch burst beats Normal right now
            if (cand_d >= 1 && cand_ev.n_draft == 0 && cand_ev.tps >= cur_ev.tps) {
                out.draft_len      = cand_d;
                out.lane_use_ngram = cand_ev.use_ng;
                return out;
            }
            if (coord.normal_streak >= kProbeInterval) {
                const int probe_d   = std::min(cap, is_df2 ? 3 : 2);
                coord.normal_streak = 0;
                coord.in_probe      = true;
                const auto pev      = eval_d(probe_d);
                out.draft_len       = probe_d;
                out.is_probe        = true;
                out.lane_use_ngram  = pev.use_ng;
                for (int i = 0; i < batch_size; ++i) {
                    if (!pev.use_ng[static_cast<std::size_t>(i)]) { ctrls[i]->mark_probe(); }
                }
                return out;
            }
            out.draft_len = 0;
            return out;
        }

        const auto chosen_ev = eval_d(cur_d);
        out.draft_len        = cur_d;
        out.lane_use_ngram   = chosen_ev.use_ng;
        return out;
    }

private:
    int max_draft_         = 0;
    bool is_dflash2_       = false;
    int current_dspark_d_  = 0;
    int dspark_rounds_     = 0;
    int dwell_rounds_      = 0;
    int normal_streak_     = 0;
    int ngram3_obs_        = 0;
    bool in_probe_         = false;
    float ngram3_acc_ewma_ = 0.56f;
    float ngram4_acc_ewma_ = 0.88f;
    std::array<std::array<float, kMaxDrafts + 1>, kMaxBatch + 1> dspark_ms_{};
    std::array<std::array<float, kMaxDrafts + 1>, kMaxBatch + 1> ngram_ms_{};
    std::array<float, kMaxDrafts> cond_acc_{};
};

} // namespace ninfer::targets::inkling2_mini::detail
