// ninfer::ops - argmax wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/argmax.h"

#include "ops/launcher/argmax.h" // detail::argmax_launch

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t, const char* label) {
    bool has_zero = false;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument(std::string("argmax: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { has_zero = true; }
    }
    if (has_zero) { return 0; }

    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("argmax: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

bool validate(const Tensor& logits, const Tensor& out, std::int32_t valid_rows) {
    if (logits.dtype != DType::BF16 && logits.dtype != DType::FP32) {
        throw std::invalid_argument("argmax: logits must be BF16 or FP32");
    }
    if (out.dtype != DType::I32) { throw std::invalid_argument("argmax: out must be I32"); }

    const std::int64_t logits_n = numel_allow_zero(logits, "logits");
    (void)numel_allow_zero(out, "out");

    if (logits.ne[2] != 1 || logits.ne[3] != 1) {
        throw std::invalid_argument("argmax: logits must be rank-2 [vocab,T]");
    }
    if (out.ne[1] != 1 || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("argmax: out must be rank-1 [T]");
    }
    if (logits.ne[0] <= 0) {
        throw std::invalid_argument("argmax: physical rows must be positive");
    }
    if (valid_rows <= 0 || valid_rows > logits.ne[0]) {
        throw std::invalid_argument("argmax: valid_rows must be in [1, logits.ne[0]]");
    }
    if (out.ne[0] != logits.ne[1]) {
        throw std::invalid_argument("argmax: out shape must be [logits.ne[1]]");
    }
    if (logits_n == 0) { return false; }

    if (!logits.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("argmax: logits/out must be contiguous");
    }
    if (logits.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("argmax: logits/out data must be non-null");
    }

    return true;
}

} // namespace

void argmax(const Tensor& logits, Tensor& out, std::int32_t valid_rows, cudaStream_t stream) {
    if (validate(logits, out, valid_rows)) {
        detail::argmax_launch(logits, out, valid_rows, stream);
    }
}

void argmax_top2(const Tensor& logits, Tensor& first, Tensor& second,
                 std::int32_t valid_rows, cudaStream_t stream) {
    if (valid_rows < 2) { throw std::invalid_argument("argmax_top2 needs at least two tokens"); }
    if (logits.dtype != DType::BF16) { throw std::invalid_argument("argmax_top2: logits must be BF16"); }
    const bool populated = validate(logits, first, valid_rows);
    (void)validate(logits, second, valid_rows);
    if (!populated) { return; }
    if (first.data == second.data) {
        throw std::invalid_argument("argmax_top2 outputs must not overlap");
    }
    detail::argmax_launch(logits, first, valid_rows, stream);
    detail::argmax_second_launch(logits, first, second, valid_rows, stream);
}

std::size_t argmax_tp2_packet_bytes() { return detail::argmax_tp2_packet_bytes_impl(); }

void argmax_tp2_packet_init(void* channel, cudaStream_t stream) {
    if (channel == nullptr || reinterpret_cast<std::uintptr_t>(channel) % 16 != 0) {
        throw std::invalid_argument("argmax_tp2_packet_init: channel must be 16-byte aligned");
    }
    detail::argmax_tp2_packet_init_launch(channel, stream);
}

void argmax_tp2_packet(const Tensor& local_logits, Tensor& local_ids_scratch, Tensor& global_out,
                       std::int32_t valid_local_rows, std::int32_t row_offset, int rank,
                       const Tp2ArgmaxChannel& channel, cudaStream_t stream,
                       bool flag_non_finite) {
    if (local_logits.dtype != DType::BF16 && local_logits.dtype != DType::FP32) {
        throw std::invalid_argument("argmax_tp2_packet: local_logits must be BF16 or FP32");
    }
    if (local_ids_scratch.dtype != DType::I32 || global_out.dtype != DType::I32) {
        throw std::invalid_argument("argmax_tp2_packet: scratch and output must be I32");
    }
    if (local_logits.ne[1] <= 0 || local_logits.ne[1] > 16 || local_logits.ne[2] != 1 ||
        local_logits.ne[3] != 1) {
        throw std::invalid_argument("argmax_tp2_packet: local_logits must be [rows, 1..16]");
    }
    if (valid_local_rows < 0 || valid_local_rows > local_logits.ne[0]) {
        throw std::invalid_argument("argmax_tp2_packet: valid_local_rows out of range");
    }
    if (local_ids_scratch.ne[0] < local_logits.ne[1] || global_out.ne[0] < local_logits.ne[1]) {
        throw std::invalid_argument("argmax_tp2_packet: output tensors too small");
    }
    if (channel.pkt_local == nullptr || channel.pkt_peer == nullptr || (rank != 0 && rank != 1)) {
        throw std::invalid_argument("argmax_tp2_packet: invalid rank or channel");
    }
    detail::argmax_tp2_packet_launch(local_logits, local_ids_scratch, global_out, valid_local_rows,
                                     row_offset, rank, channel.pkt_local, channel.pkt_peer, stream,
                                     flag_non_finite);
}

} // namespace ninfer::ops
