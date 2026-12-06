// ninfer::ops - sigmoid_mul wrapper: implements the public api, validates parameters,
// and dispatches to the launcher. Host-compiled; never includes the kernel header.
// See docs/op-development.md §2.
#include "ninfer/ops/sigmoid_mul.h"

#include "ops/launcher/sigmoid_gate_mul.h" // detail::sigmoid_gate_mul_launch

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t) {
    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument("sigmoid_mul: gate/x dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { return 0; }
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("sigmoid_mul: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

} // namespace

void sigmoid_mul(const Tensor& gate, Tensor& x, cudaStream_t stream) {
    if (gate.dtype != DType::BF16 || x.dtype != DType::BF16) {
        throw std::invalid_argument("sigmoid_mul: gate/x must be BF16");
    }
    for (int d = 0; d < 4; ++d) {
        if (gate.ne[d] != x.ne[d]) {
            throw std::invalid_argument("sigmoid_mul: gate/x shapes must match");
        }
    }
    if (numel_allow_zero(x) == 0) { return; }
    if (!gate.is_contiguous() || !x.is_contiguous()) {
        throw std::invalid_argument("sigmoid_mul: gate/x must be contiguous");
    }
    if (gate.data == nullptr || x.data == nullptr) {
        throw std::invalid_argument("sigmoid_mul: gate/x data must be non-null");
    }

    detail::sigmoid_gate_mul_launch(gate, x, stream); // single variant -> direct dispatch
}

void sigmoid_mul_quantize(const Tensor& gate, Tensor& x, void* vector_input, std::int32_t k,
                          cudaStream_t stream, bool transposed) {
    if (gate.dtype != DType::BF16 || x.dtype != DType::BF16) {
        throw std::invalid_argument("sigmoid_mul_quantize: gate/x must be BF16");
    }
    for (int d = 0; d < 4; ++d) {
        if (gate.ne[d] != x.ne[d]) {
            throw std::invalid_argument("sigmoid_mul_quantize: gate/x shapes must match");
        }
    }
    const std::int64_t n = numel_allow_zero(x);
    if (n == 0) { return; }
    if (!gate.is_contiguous() || !x.is_contiguous() || gate.data == nullptr || x.data == nullptr ||
        vector_input == nullptr) {
        throw std::invalid_argument("sigmoid_mul_quantize: contiguous non-null gate/x/vector_input required");
    }
    if (k <= 0 || k % (transposed ? 128 : 64) != 0 || n % k != 0 ||
        n > std::numeric_limits<std::int32_t>::max() ||
        (reinterpret_cast<std::uintptr_t>(vector_input) & 15) != 0 ||
        ((reinterpret_cast<std::uintptr_t>(gate.data) | reinterpret_cast<std::uintptr_t>(x.data)) &
         3) != 0) {
        throw std::invalid_argument("sigmoid_mul_quantize: unsupported geometry or alignment");
    }
    detail::sigmoid_gate_mul_quantize_launch(gate, x, vector_input, k, transposed, stream);
}

} // namespace ninfer::ops
