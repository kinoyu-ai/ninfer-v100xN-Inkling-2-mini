#pragma once

// ninfer::ops::detail - private launch prototype for argmax.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows, cudaStream_t stream);
void argmax_second_launch(const Tensor& logits, const Tensor& first, Tensor& second,
                          std::int32_t valid_rows, cudaStream_t stream);

[[nodiscard]] std::size_t argmax_tp2_packet_bytes_impl();
void argmax_tp2_packet_init_launch(void* channel, cudaStream_t stream);
void argmax_tp2_packet_launch(const Tensor& local_logits, Tensor& local_ids_scratch,
                              Tensor& global_out, std::int32_t valid_local_rows,
                              std::int32_t row_offset, int rank, void* pkt_local, void* pkt_peer,
                              cudaStream_t stream, bool flag_non_finite);

} // namespace ninfer::ops::detail
