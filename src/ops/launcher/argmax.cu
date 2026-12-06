// Implements: include/ninfer/ops/argmax.h
// Match: validated contiguous BF16 or FP32 logits and I32 output.
// Algorithm assumptions: one tile uses a direct reduction; larger domains use
// zero-initialized atomic winners across route-selected row tiles.
#include "ops/launcher/argmax.h"

#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/kernel/argmax.cuh"
#include "core/device_launch.h" // CUDA_CHECK
#include "core/pdl.cuh"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr std::int32_t kFullPhysicalRows      = 248320;
constexpr std::int32_t kFullValidRows         = 248077;
constexpr std::int32_t kShortlistRows         = 131072;
constexpr std::int32_t kSmallAggregateColumns = 8;
constexpr int kFullAggregateBlock             = 128;
constexpr int kShortlistAggregateBlock        = 256;

int tiled_block_for(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t t_count) {
    if (t_count <= kSmallAggregateColumns) { return kArgmaxBlock; }
    if (physical_rows == kFullPhysicalRows && valid_rows == kFullValidRows) {
        return kFullAggregateBlock;
    }
    if (physical_rows == kShortlistRows && valid_rows == kShortlistRows) {
        return kShortlistAggregateBlock;
    }
    return kArgmaxBlock;
}

template <typename Logit>
void argmax_tiled_atomic_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                                int block, cudaStream_t stream);

template <typename Logit>
void argmax_typed_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                         cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    if (t_count == 0) { return; }

    constexpr int kTileElems = kArgmaxBlock * kArgmaxItemsPerThread;
    const int tiled_blocks   = div_up(valid_rows, kTileElems);
    if (tiled_blocks < 2) {
        argmax_kernel<Logit><<<static_cast<unsigned int>(t_count), kArgmaxBlock, 0, stream>>>(
            static_cast<const Logit*>(logits.data), static_cast<std::int32_t*>(out.data),
            valid_rows, physical_rows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    argmax_tiled_atomic_launch<Logit>(logits, out, valid_rows,
                                      tiled_block_for(physical_rows, valid_rows, t_count), stream);
}

} // namespace

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                   cudaStream_t stream) {
    if (logits.dtype == DType::FP32) {
        argmax_typed_launch<float>(logits, out, valid_rows, stream);
        return;
    }
    argmax_typed_launch<__nv_bfloat16>(logits, out, valid_rows, stream);
}

void argmax_second_launch(const Tensor& logits, const Tensor& first, Tensor& second,
                          std::int32_t valid_rows, cudaStream_t stream) {
    for_each_token_slice(logits.ne[1], 1, [&](int offset, int count) {
        const auto input = logits.slice(1, offset, count);
        const auto winner = first.slice(0, offset, count);
        auto runner = second.slice(0, offset, count);
        argmax_second_init<<<div_up(count, 256), 256, 0, stream>>>(
            static_cast<const std::int32_t*>(winner.data),
            static_cast<std::int32_t*>(runner.data), count);
        CUDA_CHECK(cudaGetLastError());
        const dim3 grid(div_up(valid_rows, kArgmaxBlock), count);
        argmax_second_kernel<<<grid, kArgmaxBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(input.data),
            static_cast<const std::int32_t*>(winner.data),
            static_cast<std::int32_t*>(runner.data), valid_rows, logits.ne[0]);
        CUDA_CHECK(cudaGetLastError());
    });
}

namespace {

constexpr int kTp2ArgmaxMaxCols = 16;

__device__ __forceinline__ unsigned long long argmax_tp2_clock() {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__device__ __forceinline__ void argmax_pkt_store_u4(uint4* dst, uint4 v) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint4 argmax_pkt_load_u4(const uint4* src) {
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(src)
                 : "memory");
    return v;
}

template <typename Logit>
__global__ void __launch_bounds__(32)
    argmax_tp2_packet_reduce_kernel(const Logit* __restrict__ local_logits,
                                    const std::int32_t* __restrict__ local_ids,
                                    std::int32_t* __restrict__ global_out,
                                    std::int32_t physical_rows, std::int32_t valid_local_rows,
                                    std::int32_t row_offset, int rank, int columns,
                                    void* __restrict__ pkt_local_raw,
                                    void* __restrict__ pkt_peer_raw, bool flag_non_finite) {
    const int t = static_cast<int>(threadIdx.x);
    auto* pkt_local = static_cast<uint4*>(pkt_local_raw);
    auto* pkt_peer  = static_cast<uint4*>(pkt_peer_raw);
    auto* epoch_ptr = reinterpret_cast<unsigned*>(pkt_local + 2 * kTp2ArgmaxMaxCols);
    const unsigned ep = epoch_ptr[0] & 1U;

    if (t < columns) {
        float lval        = -CUDART_INF_F;
        std::int32_t lgid = INT32_MAX;
        if (valid_local_rows > 0) {
            const std::int32_t lid = local_ids[t];
            lval = argmax_logit(local_logits, static_cast<std::int64_t>(t) * physical_rows + lid);
            lgid = row_offset + lid;
        }
        const uint4 pkt = make_uint4(__float_as_uint(lval), static_cast<unsigned>(lgid),
                                     0x5A5A5A5Au, 0x5A5A5A5Au);
        const uint4 emp = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        const int off   = static_cast<int>(ep) * kTp2ArgmaxMaxCols + t;
        argmax_pkt_store_u4(pkt_peer + off, pkt);

        const unsigned long long begun = argmax_tp2_clock();
        uint4 recv;
        std::uint32_t spins = 0;
        while (true) {
            recv = argmax_pkt_load_u4(pkt_local + off);
            if (recv.y != 0xFFFFFFFFu && recv.z == 0x5A5A5A5Au && recv.w == 0x5A5A5A5Au) {
                break;
            }
            if ((++spins & 0xFFFFu) == 0 && (argmax_tp2_clock() - begun) > 10'000'000'000ULL) {
                __trap();
            }
        }
        argmax_pkt_store_u4(pkt_local + off, emp);

        const float pval        = __uint_as_float(recv.x);
        const std::int32_t pgid = static_cast<std::int32_t>(recv.y);
        const float a           = (rank == 0) ? lval : pval;
        const std::int32_t ia   = (rank == 0) ? lgid : pgid;
        const float b           = (rank == 0) ? pval : lval;
        const std::int32_t ib   = (rank == 0) ? pgid : lgid;
        const bool b_wins         = argmax_better(b, ib, a, ia);
        const float win_val       = b_wins ? b : a;
        const std::int32_t win_id = b_wins ? ib : ia;
        global_out[t]             = (!flag_non_finite || isfinite(win_val)) ? win_id : -1;
    }
    __syncthreads();
    if (t == 0) {
        __threadfence();
        epoch_ptr[0] = ep ^ 1U;
    }
}

template <typename Logit>
void argmax_tiled_atomic_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows,
                                int block, cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t t_count       = logits.ne[1];
    const int tiled_blocks           = div_up(valid_rows, block * kArgmaxItemsPerThread);
    for_each_token_slice(t_count, 1, [&](int token_offset, int token_count) {
        const Tensor logits_slice = logits.slice(1, token_offset, token_count);
        Tensor out_slice          = out.slice(0, token_offset, token_count);
        CUDA_CHECK(cudaMemsetAsync(out_slice.data, 0,
                                   static_cast<std::size_t>(token_count) * sizeof(std::int32_t),
                                   stream));
        const dim3 grid(static_cast<unsigned int>(tiled_blocks),
                        static_cast<unsigned int>(token_count));
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(grid), dim3(block), 0, stream}, argmax_tiled_atomic_kernel<Logit>,
            static_cast<const Logit*>(logits_slice.data),
            static_cast<std::int32_t*>(out_slice.data), valid_rows, physical_rows));
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace

std::size_t argmax_tp2_packet_bytes_impl() {
    const std::size_t pkt_bytes   = 2ULL * static_cast<std::size_t>(kTp2ArgmaxMaxCols) * sizeof(uint4);
    const std::size_t epoch_bytes = sizeof(unsigned);
    return (pkt_bytes + epoch_bytes + 255ULL) & ~255ULL;
}

void argmax_tp2_packet_init_launch(void* channel, cudaStream_t stream) {
    const std::size_t pkt_bytes = 2ULL * static_cast<std::size_t>(kTp2ArgmaxMaxCols) * sizeof(uint4);
    CUDA_CHECK(cudaMemsetAsync(channel, 0xFF, pkt_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(static_cast<std::uint8_t*>(channel) + pkt_bytes, 0, sizeof(unsigned),
                               stream));
}

void argmax_tp2_packet_launch(const Tensor& local_logits, Tensor& local_ids_scratch,
                              Tensor& global_out, std::int32_t valid_local_rows,
                              std::int32_t row_offset, int rank, void* pkt_local, void* pkt_peer,
                              cudaStream_t stream, bool flag_non_finite) {
    const std::int32_t columns       = local_logits.ne[1];
    const std::int32_t physical_rows = local_logits.ne[0];
    if (columns == 0) { return; }
    if (valid_local_rows > 0) {
        argmax_launch(local_logits, local_ids_scratch, valid_local_rows, stream);
    }
    if (local_logits.dtype == DType::FP32) {
        argmax_tp2_packet_reduce_kernel<float><<<1, 32, 0, stream>>>(
            static_cast<const float*>(local_logits.data),
            static_cast<const std::int32_t*>(local_ids_scratch.data),
            static_cast<std::int32_t*>(global_out.data), physical_rows, valid_local_rows,
            row_offset, rank, columns, pkt_local, pkt_peer, flag_non_finite);
    } else {
        argmax_tp2_packet_reduce_kernel<__nv_bfloat16><<<1, 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(local_logits.data),
            static_cast<const std::int32_t*>(local_ids_scratch.data),
            static_cast<std::int32_t*>(global_out.data), physical_rows, valid_local_rows,
            row_offset, rank, columns, pkt_local, pkt_peer, flag_non_finite);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
