#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Elementwise sigmoid gate:
 *
 *   ideal[i] = x[i] * (1 / (1 + exp(-gate[i]))).
 *
 * `gate` and `x` are non-overlapping, same-shaped contiguous BF16 tensors. The oracle evaluates
 * `ideal` in FP64 from the represented inputs. The updated BF16 x is promoted and compared directly
 * with that result; output storage rounding belongs to the Op's numerical criterion, not the
 * oracle. Private kernel arithmetic is implementation-defined. The Op uses no workspace or other
 * persistent state.
 */
void sigmoid_mul(const Tensor& gate, Tensor& x, cudaStream_t stream);

/**
 * sigmoid_mul whose updated BF16 `x` also lands in `vector_input` as the GGUF vector products'
 * q8_1 activation of `x` read as [k, x.numel() / k] columns (byte for byte identical to
 * gguf::quantize_vector_activation on the stored `x`). Requires k a multiple of 64 (128 when
 * transposed), x.numel() a multiple of k, 4-byte aligned gate/x, and 16-byte aligned vector_input.
 */
void sigmoid_mul_quantize(const Tensor& gate, Tensor& x, void* vector_input, std::int32_t k,
                          cudaStream_t stream, bool transposed = false);

} // namespace ninfer::ops
