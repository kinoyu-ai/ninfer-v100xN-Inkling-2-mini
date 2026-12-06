// hyper_connection_read/write against an FP64 oracle of the Qwen4 family's gated residual, at the implemented shapes (4 streams with hidden 2560 and lowrank 320, 2048 and
// 256, or 5120 and 640) and decode, verify and prefill widths,
// with and without the inject rows (the final mixer has none), with BF16 and with Q8_0 matrices
// (the oracle reads the values the blocks represent) and with Q8_0 matrices beside a BF16 inject,
// eagerly and under graph replay; and
// hyper_connection_expand, which must widen the embedding into every stream exactly, and its MTP
// form, which adds each stream's own term.
#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "ninfer/ops/hyper_connection.h"
#include "ops/op_tester.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kStreams = 4;
constexpr float kEps   = 1e-6f;
// The geometry under test (main runs each implemented one).
int kHidden  = 2560;
int kLowrank = 320;
int kWidth   = kStreams * kHidden;

void use_geometry(int hidden, int lowrank) {
    kHidden  = hidden;
    kLowrank = lowrank;
    kWidth   = kStreams * hidden;
}

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// ggml's Q8_0 of row-major `values` (rows of whole 32-value blocks): a binary16 d = amax / 127 and
// codes round(x / d) per block. `values` becomes what the blocks represent, d * q.
std::vector<std::uint8_t> encode_q8_0(std::vector<float>& values) {
    std::vector<std::uint8_t> out(values.size() / 32 * 34);
    for (std::size_t b = 0; b < values.size() / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::abs(values[32 * b + i])); }
        const float d        = amax / 127.0f;
        const float inverse  = d != 0.0f ? 1.0f / d : 0.0f;
        const __half stored  = __float2half(d);
        const float decoded  = __half2float(stored);
        std::memcpy(&out[34 * b], &stored, 2);
        for (int i = 0; i < 32; ++i) {
            const auto q    = static_cast<std::int8_t>(std::lround(values[32 * b + i] * inverse));
            out[34 * b + 2 + i] = static_cast<std::uint8_t>(q);
            values[32 * b + i]  = decoded * float(q);
        }
    }
    return out;
}

struct Oracle {
    std::vector<double> mixed;  // [tokens][hidden]
    std::vector<double> inject; // [tokens][streams]
};

Oracle oracle(const std::vector<float>& stack, const std::vector<float>& norm,
              const std::vector<float>& down, const std::vector<float>& up,
              const std::vector<float>* inject, int tokens, bool unit_offset = true) {
    Oracle out{std::vector<double>(static_cast<std::size_t>(tokens) * kHidden),
               std::vector<double>(static_cast<std::size_t>(tokens) * kStreams)};
    std::vector<double> xn(kWidth), low(kLowrank);
    for (int t = 0; t < tokens; ++t) {
        const float* xs = stack.data() + static_cast<std::size_t>(t) * kWidth;
        for (int c = 0; c < kStreams; ++c) {
            double sum = 0.0;
            for (int d = 0; d < kHidden; ++d) sum += double(xs[c * kHidden + d]) * xs[c * kHidden + d];
            const double scale = 1.0 / std::sqrt(sum / kHidden + double(kEps));
            for (int d = 0; d < kHidden; ++d) {
                xn[c * kHidden + d] = xs[c * kHidden + d] * scale *
                                      ((unit_offset ? 1.0 : 0.0) + norm[c * kHidden + d]);
            }
        }
        for (int r = 0; r < kLowrank; ++r) {
            double v = 0.0;
            for (int k = 0; k < kWidth; ++k) v += double(down[static_cast<std::size_t>(r) * kWidth + k]) * xn[k];
            v /= kStreams;
            low[r] = v * sigmoid(v);
        }
        for (int d = 0; d < kHidden; ++d) {
            double mixed = 0.0;
            for (int c = 0; c < kStreams; ++c) {
                double g = 0.0;
                const std::size_t row = static_cast<std::size_t>(c * kHidden + d) * kLowrank;
                for (int k = 0; k < kLowrank; ++k) g += double(up[row + k]) * low[k];
                mixed += sigmoid(g) * xn[c * kHidden + d];
            }
            out.mixed[static_cast<std::size_t>(t) * kHidden + d] = mixed / kStreams;
        }
        if (inject != nullptr) {
            for (int c = 0; c < kStreams; ++c) {
                double v = 0.0;
                for (int k = 0; k < kWidth; ++k) v += double((*inject)[static_cast<std::size_t>(c) * kWidth + k]) * xn[k];
                out.inject[static_cast<std::size_t>(t) * kStreams + c] = 2.0 * sigmoid(v / kStreams);
            }
        }
    }
    return out;
}

// bf16_inject: Q8_0 down and up beside a BF16 inject (a Basalt pack's prompt injection).
int run_case(int tokens, bool with_inject, bool graph, std::uint32_t seed, bool fused = false,
             bool fp32_y = false, bool q8 = false, bool fp32_norm = false,
             bool bf16_inject = false) {
    const std::string label = "hyper_connection H=" + std::to_string(kHidden) +
                              " T=" + std::to_string(tokens) +
                              (with_inject ? "" : " mixer") + (graph ? " graph" : "") +
                              (fused ? (fp32_y ? " write_read FP32" : " write_read BF16") : "") +
                              (q8 ? " Q8_0" : "") + (fp32_norm ? " FP32 gamma" : "") +
                              (bf16_inject ? " BF16 inject" : "");
    std::vector<float> stack(static_cast<std::size_t>(kWidth) * tokens), norm(kWidth),
        down(static_cast<std::size_t>(kLowrank) * kWidth), up(static_cast<std::size_t>(kWidth) * kLowrank),
        inject(static_cast<std::size_t>(kStreams) * kWidth), y(static_cast<std::size_t>(kHidden) * tokens);
    fill_uniform(stack, seed, -2.0f, 2.0f);
    // One stream of every token far larger than the others: the norm is per stream.
    for (int t = 0; t < tokens; ++t) {
        for (int d = 0; d < kHidden; ++d) stack[static_cast<std::size_t>(t) * kWidth + d] *= 64.0f;
    }
    fill_uniform(norm, seed + 1, -0.5f, 0.5f);
    fill_uniform(down, seed + 2, -0.03f, 0.03f);
    fill_uniform(up, seed + 3, -0.1f, 0.1f);
    fill_uniform(inject, seed + 4, -0.03f, 0.03f);
    fill_uniform(y, seed + 5, -4.0f, 4.0f);
    if (fp32_norm) {
        for (auto& value : norm) value += 1.0f;
    } else {
        round_to_bf16(norm);
    }
    std::vector<std::uint8_t> down_q8, up_q8, inject_q8;
    if (q8) {
        down_q8 = encode_q8_0(down);
        up_q8   = encode_q8_0(up);
        if (bf16_inject) {
            round_to_bf16(inject);
        } else {
            inject_q8 = encode_q8_0(inject);
        }
    } else {
        for (auto* v : {&down, &up, &inject}) round_to_bf16(*v);
    }
    if (!fp32_y) { round_to_bf16(y); }
    std::vector<float> input_stack = stack;
    std::vector<float> previous(static_cast<std::size_t>(kStreams) * tokens);
    fill_uniform(previous, seed + 7, -0.5f, 2.0f);
    previous[0] = 0.0f;

    const auto matrix_bytes = [&](const std::vector<float>& values, bool matrix_q8) {
        return matrix_q8 ? values.size() / 32 * 34 : values.size() * 2;
    };
    const bool inject_q8_format = q8 && !bf16_inject;
    GuardedDeviceBuffer d_stack(stack.size() * 4), d_norm(norm.size() * (fp32_norm ? 4 : 2)),
        d_down(matrix_bytes(down, q8)), d_up(matrix_bytes(up, q8)),
        d_inject(matrix_bytes(inject, inject_q8_format)),
        d_mixed(static_cast<std::size_t>(kHidden) * tokens * 2),
        d_weights(static_cast<std::size_t>(kStreams) * tokens * 4),
        d_y(y.size() * (fp32_y ? 4 : 2));
    d_stack.copy_from_host(stack.data(), d_stack.bytes());
    const auto copy_bf16 = [](GuardedDeviceBuffer& buffer, const std::vector<float>& values) {
        const auto bits = encode_bf16(values);
        buffer.copy_from_host(bits.data(), buffer.bytes());
    };
    if (fp32_norm)
        d_norm.copy_from_host(norm.data(), d_norm.bytes());
    else
        copy_bf16(d_norm, norm);
    if (q8) {
        d_down.copy_from_host(down_q8.data(), d_down.bytes());
        d_up.copy_from_host(up_q8.data(), d_up.bytes());
        if (inject_q8_format) {
            d_inject.copy_from_host(inject_q8.data(), d_inject.bytes());
        } else {
            copy_bf16(d_inject, inject);
        }
    } else {
        copy_bf16(d_down, down);
        copy_bf16(d_up, up);
        copy_bf16(d_inject, inject);
    }
    if (fp32_y) { d_y.copy_from_host(y.data(), d_y.bytes()); }
    else { copy_bf16(d_y, y); }
    if (fused) { d_weights.copy_from_host(previous.data(), d_weights.bytes()); }

    Tensor t_stack(d_stack.data(), DType::FP32, {kHidden, kStreams, tokens});
    Tensor t_norm(d_norm.data(), fp32_norm ? DType::FP32 : DType::BF16, {kWidth});
    Tensor t_mixed(d_mixed.data(), DType::BF16, {kHidden, tokens});
    Tensor t_weights(d_weights.data(), DType::FP32, {kStreams, tokens});
    Tensor t_y(d_y.data(), fp32_y ? DType::FP32 : DType::BF16, {kHidden, tokens});
    const auto format = q8 ? ops::HyperConnectionMatrix::Format::Q8_0
                           : ops::HyperConnectionMatrix::Format::BF16;
    const ops::HyperConnectionWeights weights{&t_norm,
                                              {d_down.data(), format},
                                              {d_up.data(), format},
                                              {with_inject ? d_inject.data() : nullptr,
                                               inject_q8_format
                                                   ? ops::HyperConnectionMatrix::Format::Q8_0
                                                   : ops::HyperConnectionMatrix::Format::BF16},
                                              !fp32_norm};
    WorkspaceArena workspace(
        ops::hyper_connection_read_workspace_bytes(kStreams, kHidden, kLowrank, tokens));

    const auto run = [&](cudaStream_t stream) {
        if (fused) {
            // Reuse the previous inject plane as the next read's output, as the Engine does.
            ops::hyper_connection_write_read(t_stack, t_y, t_weights, weights, kEps, workspace,
                                             t_mixed, with_inject ? &t_weights : nullptr, stream);
        } else {
            ops::hyper_connection_read(t_stack, weights, kEps, workspace, t_mixed,
                                       with_inject ? &t_weights : nullptr, stream);
        }
    };
    if (graph) {
        cudaStream_t stream;
        cudaGraph_t captured;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        run(stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        CUDA_CHECK(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
        for (int replay = 0; replay < 2; ++replay) {
            if (fused) {
                // Change graph inputs between replays; a captured old value must not survive.
                if (replay == 1) {
                    for (auto& value : input_stack) { value *= -0.5f; }
                    for (auto& value : previous) { value += 0.125f; }
                }
                CUDA_CHECK(cudaMemcpyAsync(d_stack.data(), input_stack.data(), d_stack.bytes(),
                                            cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_weights.data(), previous.data(), d_weights.bytes(),
                                            cudaMemcpyHostToDevice, stream));
            }
            CUDA_CHECK(cudaMemsetAsync(d_mixed.data(), 0xff, d_mixed.bytes(), stream));
            CUDA_CHECK(cudaGraphLaunch(executable, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(captured));
        CUDA_CHECK(cudaStreamDestroy(stream));
    } else {
        run(nullptr);
    }
    cuda_synchronize();

    int failures = 0;
    if (fused) {
        // The write's FP32 store is observable. Evaluate it independently in FP64, round once,
        // then evaluate the whole read in FP64 from those represented stack values.
        std::vector<double> written(stack.size());
        for (std::size_t i = 0; i < stack.size(); ++i) {
            const std::size_t column = i / kHidden, t = column / kStreams;
            written[i] = double(input_stack[i]) + double(y[t * kHidden + i % kHidden]) * previous[column];
            stack[i] = static_cast<float>(written[i]);
        }
        const auto got = from_device<float>(d_stack.data(), stack.size());
        failures += verify_pointwise(label + " written stack",
                                     std::vector<double>(got.begin(), got.end()), written,
                                     {1.0e-6, 1.2e-7});
        if (!with_inject) {
            failures += verify_exact((label + " preserved previous inject").c_str(),
                                      from_device<float>(d_weights.data(), previous.size()), previous);
        }
    }
    const Oracle expected =
        oracle(stack, norm, down, up, with_inject ? &inject : nullptr, tokens, !fp32_norm);
    failures += verify_reduction(label + " mixed",
                                    from_device_bf16(d_mixed.data(), expected.mixed.size()),
                                    expected.mixed, {4.0e-3, 1.0e-6, 2.0 * 3.90625e-3});
    if (with_inject) {
        const auto got = from_device<float>(d_weights.data(), expected.inject.size());
        failures += verify_pointwise(label + " inject",
                                     std::vector<double>(got.begin(), got.end()), expected.inject,
                                     {2.0e-6, 2.0e-5});
        // The write: stack += y (x) inject, against the oracle's inject weights.
        ops::hyper_connection_write(t_stack, t_y, t_weights, nullptr);
        cuda_synchronize();
        std::vector<double> written(stack.size());
        for (int t = 0; t < tokens; ++t) {
            for (int c = 0; c < kStreams; ++c) {
                for (int d = 0; d < kHidden; ++d) {
                    const std::size_t i = (static_cast<std::size_t>(t) * kStreams + c) * kHidden + d;
                    written[i] = double(stack[i]) + double(y[static_cast<std::size_t>(t) * kHidden + d]) *
                                                        expected.inject[static_cast<std::size_t>(t) * kStreams + c];
                }
            }
        }
        const auto got_stack = from_device<float>(d_stack.data(), stack.size());
        failures += verify_pointwise(label + " write",
                                     std::vector<double>(got_stack.begin(), got_stack.end()),
                                     written, {1.0e-4, 2.0e-5});
        // And an FP32 block output (the MoE's) on top of it.
        std::vector<float> y32(y.size());
        fill_uniform(y32, seed + 6, -4.0f, 4.0f);
        GuardedDeviceBuffer d_y32(y32.size() * 4);
        d_y32.copy_from_host(y32.data(), d_y32.bytes());
        Tensor t_y32(d_y32.data(), DType::FP32, {kHidden, tokens});
        ops::hyper_connection_write(t_stack, t_y32, t_weights, nullptr);
        cuda_synchronize();
        for (std::size_t i = 0; i < written.size(); ++i) {
            const std::size_t column = i / kHidden, t = column / kStreams;
            written[i] = double(got_stack[i]) +
                         double(y32[t * kHidden + i % kHidden]) * expected.inject[column];
        }
        const auto got_fp32 = from_device<float>(d_stack.data(), stack.size());
        failures += verify_pointwise(label + " FP32 write",
                                     std::vector<double>(got_fp32.begin(), got_fp32.end()),
                                     written, {1.0e-4, 2.0e-5});
        failures += d_y32.verify_guards(label.c_str());
    }
    for (auto* buffer : {&d_stack, &d_norm, &d_down, &d_up, &d_inject, &d_mixed, &d_weights, &d_y}) {
        failures += buffer->verify_guards(label.c_str());
    }
    if (fused && tokens == 1) {
        for (int invalid = 0; invalid < 2; ++invalid) {
            Tensor bad_y = t_y, bad_inject = t_weights;
            if (invalid == 0) { bad_y.ne[1] = tokens + 1; }
            else { bad_inject.ne[2] = 2; }
            bool refused = false;
            try {
                ops::hyper_connection_write_read(t_stack, bad_y, bad_inject, weights, kEps,
                                                 workspace, t_mixed, &t_weights, nullptr);
            } catch (const std::invalid_argument&) { refused = true; }
            failures += refused ? 0 : 1;
        }
    }
    return failures;
}

std::vector<float> bf16_values(std::size_t count, std::uint32_t seed, float scale) {
    std::vector<float> out(count);
    std::uint32_t state = seed;
    for (auto& v : out) {
        state = state * 1664525u + 1013904223u;
        v = bf16_to_f32(f32_to_bf16(static_cast<float>(static_cast<std::int32_t>(state)) * scale));
    }
    return out;
}

// Without `streams` every stream must be the embedding exactly; with them (the MTP layer's start)
// each stream is its own term plus the shared one, against the FP64 sum.
int run_expand(int tokens, bool with_streams, std::uint32_t seed) {
    const auto x       = bf16_values(static_cast<std::size_t>(kHidden) * tokens, seed, 1e-9f);
    const auto streams = bf16_values(static_cast<std::size_t>(kWidth) * tokens, seed + 1, 3e-9f);
    const auto bits    = encode_bf16(x);
    const auto stream_bits = encode_bf16(streams);
    GuardedDeviceBuffer d_x(bits.size() * 2), d_streams(stream_bits.size() * 2),
        d_stack(x.size() * kStreams * 4);
    d_x.copy_from_host(bits.data(), bits.size() * 2);
    d_streams.copy_from_host(stream_bits.data(), stream_bits.size() * 2);
    Tensor t_x(d_x.data(), DType::BF16, {kHidden, tokens});
    Tensor t_streams(d_streams.data(), DType::BF16, {kHidden, kStreams, tokens});
    Tensor t_stack(d_stack.data(), DType::FP32, {kHidden, kStreams, tokens});
    if (with_streams) {
        ops::hyper_connection_expand(t_x, t_streams, t_stack, nullptr);
    } else {
        ops::hyper_connection_expand(t_x, t_stack, nullptr);
    }
    cuda_synchronize();
    const auto got = from_device<float>(d_stack.data(), x.size() * kStreams);
    std::vector<double> want(got.size());
    for (int t = 0; t < tokens; ++t)
        for (int c = 0; c < kStreams; ++c)
            for (int d = 0; d < kHidden; ++d) {
                const std::size_t i = (static_cast<std::size_t>(t) * kStreams + c) * kHidden + d;
                want[i]             = double(x[static_cast<std::size_t>(t) * kHidden + d]) +
                                      (with_streams ? double(streams[i]) : 0.0);
            }
    const std::string label = std::string(with_streams ? "expand+streams" : "expand") +
                              " H=" + std::to_string(kHidden) + " T=" + std::to_string(tokens);
    int failures = 0;
    if (with_streams) {
        // One FP32 rounding of an exact sum of two widened BF16 values.
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double error = std::abs(double(got[i]) - want[i]);
            if (error > std::abs(want[i]) * 6.0e-8 + 1e-30) {
                std::cerr << label << ": element " << i << " got " << got[i] << " want " << want[i]
                          << "\n";
                ++failures;
                break;
            }
        }
    } else {
        failures += verify_exact(label.c_str(), got, std::vector<float>(want.begin(), want.end()));
    }
    failures += d_x.verify_guards("expand input");
    failures += d_streams.verify_guards("expand streams");
    failures += d_stack.verify_guards("expand stack");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    use_geometry(2560, 320);
    // Every narrow width has its own kernels (1..8), then the wide path.
    for (const int tokens : {1, 2, 3, 6, 7, 8, 9, 16, 37}) {
        failures += run_case(tokens, true, false, 4100u + tokens);
    }
    failures += run_case(1, false, false, 4200u);
    failures += run_case(5, false, false, 4201u);
    failures += run_case(4, true, true, 4300u);
    // Fused write/read: both block-output dtypes, every narrow specialization, the GEMM seam,
    // a prefill interior, the final mixer, and graph replays with changed stack/inject inputs.
    for (const int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 37}) {
        failures += run_case(tokens, true, false, 4500u + tokens, true, tokens % 2 == 0);
    }
    failures += run_case(1, true, false, 4550u, true, true);
    failures += run_case(8, true, false, 4551u, true, false);
    failures += run_case(9, true, true, 4552u, true, true);
    failures += run_case(5, false, false, 4553u, true, false);
    failures += run_case(4, true, true, 4554u, true, false);
    // Q8_0 matrices: the narrow kernels, the wide path's BF16 operands and FP32 inject rows,
    // the final mixer, the fused write/read and a graph replay.
    for (const int tokens : {1, 3, 8, 9, 37, 300}) {
        failures += run_case(tokens, true, false, 4600u + tokens, false, false, true);
    }
    failures += run_case(1, false, false, 4650u, false, false, true);
    failures += run_case(40, false, false, 4655u, false, false, true);
    failures += run_case(2, true, false, 4651u, true, false, true);
    failures += run_case(9, true, false, 4652u, true, true, true);
    failures += run_case(4, true, true, 4653u, true, false, true);
    failures += run_case(1, true, false, 4660u, false, false, true, true);
    failures += run_case(9, true, true, 4661u, true, true, true, true);
    // Q8_0 down and up beside a BF16 inject: the narrow widths, the GEMM seam, a prefill
    // interior and the fused write/read.
    for (const int tokens : {1, 4, 8, 9, 300}) {
        failures += run_case(tokens, true, false, 4670u + tokens, false, false, true, false, true);
    }
    failures += run_case(3, true, false, 4690u, true, true, true, false, true);
    failures += run_case(5, true, true, 4691u, true, false, true, true, true);
    failures += run_expand(1, false, 4400u);
    failures += run_expand(7, false, 4401u);
    failures += run_expand(1, true, 4402u);
    failures += run_expand(9, true, 4403u);
    // Hidden 5120 with lowrank 640 (dense Qwen4): every narrow width, the GEMM seam, a prefill
    // interior, the fused write/read with both block-output dtypes, the final mixer, Q8_0 matrices
    // beside BF16 and Q8_0 injects, graph replays and the expansions.
    use_geometry(5120, 640);
    for (const int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 37}) {
        failures += run_case(tokens, true, false, 5100u + tokens);
        failures += run_case(tokens, true, false, 5200u + tokens, true, tokens % 2 == 1);
    }
    failures += run_case(1, false, false, 5300u);
    failures += run_case(4, true, true, 5301u);
    failures += run_case(9, true, true, 5302u, true, true);
    failures += run_case(3, false, false, 5303u, true, false);
    for (const int tokens : {1, 3, 8, 9, 37, 96}) {
        failures += run_case(tokens, true, false, 5400u + tokens, false, false, true);
        failures += run_case(tokens, true, false, 5500u + tokens, false, false, true, false, true);
    }
    failures += run_case(1, false, false, 5600u, false, false, true);
    failures += run_case(2, true, false, 5601u, true, false, true);
    failures += run_case(9, true, true, 5602u, true, true, true, true);
    failures += run_case(5, true, true, 5603u, true, false, true, true, true);
    failures += run_expand(1, false, 5700u);
    failures += run_expand(9, true, 5701u);
    // Hidden 2048 with lowrank 256 (Qwen4-35B-A3B): the narrow widths, the GEMM seam, a prefill
    // interior, the fused write/read, Q8_0 matrices beside BF16 and Q8_0 injects, graph replays
    // and the expansions.
    use_geometry(2048, 256);
    for (const int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 37}) {
        failures += run_case(tokens, true, false, 6100u + tokens);
        failures += run_case(tokens, true, false, 6200u + tokens, true, tokens % 2 == 1);
    }
    failures += run_case(1, false, false, 6300u);
    failures += run_case(4, true, true, 6301u);
    failures += run_case(9, true, true, 6302u, true, true);
    for (const int tokens : {1, 3, 8, 9, 37, 300}) {
        failures += run_case(tokens, true, false, 6400u + tokens, false, false, true);
        failures += run_case(tokens, true, false, 6500u + tokens, false, false, true, false, true);
    }
    failures += run_case(2, true, false, 6601u, true, false, true);
    failures += run_case(9, true, true, 6602u, true, true, true, true);
    failures += run_case(5, true, true, 6603u, true, false, true, true, true);
    failures += run_expand(1, false, 6700u);
    failures += run_expand(9, true, 6701u);
    // Refusals: an unsupported geometry and an inject output without inject rows.
    bool refused = false;
    try {
        (void)ops::hyper_connection_read_workspace_bytes(4, 5120, 320, 1);
    } catch (const std::invalid_argument&) { refused = true; }
    failures += refused ? 0 : 1;

    // Direct-P2P 16-byte float4 sentinel TP2 packet AllReduce fused with hc_write_read / hc_write:
    // verifies exact bit parity against hc_write_read(a + b) across 2 GPUs when P2P is available,
    // or single-GPU loopback (a + a) otherwise, across multiple epochs and both rounding modes.
    {
        use_geometry(2048, 256);
        int dev_count = 0, p01 = 0, p10 = 0;
        CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        bool two_gpu = false;
        if (dev_count >= 2) {
            CUDA_CHECK(cudaDeviceCanAccessPeer(&p01, 0, 1));
            CUDA_CHECK(cudaDeviceCanAccessPeer(&p10, 1, 0));
            two_gpu = (p01 != 0 && p10 != 0);
        }
        if (two_gpu) {
            CUDA_CHECK(cudaSetDevice(0));
            const cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
            if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) { CUDA_CHECK(e0); }
            CUDA_CHECK(cudaSetDevice(1));
            const cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
            if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) { CUDA_CHECK(e1); }
            CUDA_CHECK(cudaSetDevice(0));
        }
        const std::size_t pkt_bytes = ops::hyper_connection_tp2_packet_bytes(kHidden);
        void *pkt0 = nullptr, *pkt1 = nullptr;
        cudaStream_t s0 = nullptr, s1 = nullptr;
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMalloc(&pkt0, pkt_bytes));
        CUDA_CHECK(cudaStreamCreate(&s0));
        ops::hyper_connection_tp2_packet_init(pkt0, kHidden, s0);
        if (two_gpu) {
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMalloc(&pkt1, pkt_bytes));
            CUDA_CHECK(cudaStreamCreate(&s1));
            ops::hyper_connection_tp2_packet_init(pkt1, kHidden, s1);
            CUDA_CHECK(cudaStreamSynchronize(s1));
            CUDA_CHECK(cudaSetDevice(0));
        } else {
            pkt1 = pkt0;
            s1   = s0;
        }
        CUDA_CHECK(cudaStreamSynchronize(s0));

        for (const int tokens : {1, 3, 4}) {
            for (const bool round_bf16 : {false, true}) {
                for (int epoch = 0; epoch < 3; ++epoch) {
                    const std::uint32_t seed = 7000u + tokens * 10u + (round_bf16 ? 5u : 0u) + epoch;
                    const auto make_rand     = [](std::size_t n, float lo, float hi, std::uint32_t s) {
                        std::vector<float> v(n);
                        fill_uniform(v, s, lo, hi);
                        return v;
                    };
                    auto stack_h = make_rand(std::size_t(tokens) * kWidth, -1.0f, 1.0f, seed);
                    auto p0_h    = make_rand(std::size_t(tokens) * kHidden, -0.5f, 0.5f, seed + 1);
                    auto p1_h = two_gpu ? make_rand(std::size_t(tokens) * kHidden, -0.5f, 0.5f, seed + 2)
                                        : p0_h;
                    auto prev_inj_h = make_rand(std::size_t(tokens) * kStreams, 0.1f, 1.5f, seed + 3);
                    auto norm_f     = make_rand(kWidth, -0.3f, 0.3f, seed + 4);
                    auto norm_bf16  = encode_bf16(norm_f);
                    auto down_f     = make_rand(std::size_t(kLowrank) * kWidth, -0.1f, 0.1f, seed + 5);
                    auto up_f       = make_rand(std::size_t(kWidth) * kLowrank, -0.1f, 0.1f, seed + 6);
                    auto inj_f      = make_rand(std::size_t(kStreams) * kWidth, -0.1f, 0.1f, seed + 7);
                    auto down_q8    = encode_q8_0(down_f);
                    auto up_q8      = encode_q8_0(up_f);
                    auto inj_q8     = encode_q8_0(inj_f);

                    // Reference sum on GPU 0 via hyper_connection_write_read.
                    std::vector<float> sum_f(p0_h.size());
                    std::vector<std::uint16_t> sum_bf16(p0_h.size());
                    for (std::size_t i = 0; i < p0_h.size(); ++i) {
                        sum_f[i]    = p0_h[i] + p1_h[i];
                        sum_bf16[i] = f32_to_bf16(sum_f[i]);
                    }
                    CUDA_CHECK(cudaSetDevice(0));
                    const std::size_t ws_bytes =
                        ops::hyper_connection_read_workspace_bytes(kStreams, kHidden, kLowrank, tokens);
                    DeviceArena ws_ref(ws_bytes), ws0(ws_bytes);
                    DeviceBuffer d_stack_ref(stack_h.size() * 4), d_norm0(norm_bf16.size() * 2),
                        d_down0(down_q8.size()), d_up0(up_q8.size()), d_inj0(inj_q8.size()),
                        d_prev0(prev_inj_h.size() * 4), d_y_ref(round_bf16 ? sum_bf16.size() * 2 : sum_f.size() * 4),
                        d_mixed_ref(std::size_t(tokens) * kHidden * 2),
                        d_inj_out_ref(std::size_t(tokens) * kStreams * 4);
                    d_stack_ref.copy_from_host(stack_h.data(), d_stack_ref.bytes);
                    d_norm0.copy_from_host(norm_bf16.data(), d_norm0.bytes);
                    d_down0.copy_from_host(down_q8.data(), d_down0.bytes);
                    d_up0.copy_from_host(up_q8.data(), d_up0.bytes);
                    d_inj0.copy_from_host(inj_q8.data(), d_inj0.bytes);
                    d_prev0.copy_from_host(prev_inj_h.data(), d_prev0.bytes);
                    if (round_bf16) {
                        d_y_ref.copy_from_host(sum_bf16.data(), d_y_ref.bytes);
                    } else {
                        d_y_ref.copy_from_host(sum_f.data(), d_y_ref.bytes);
                    }
                    Tensor t_norm0(d_norm0.p, DType::BF16, {kWidth});
                    ops::HyperConnectionWeights w0{
                        &t_norm0,
                        {d_down0.p, ops::HyperConnectionMatrix::Format::Q8_0},
                        {d_up0.p, ops::HyperConnectionMatrix::Format::Q8_0},
                        {d_inj0.p, ops::HyperConnectionMatrix::Format::Q8_0},
                        true};
                    Tensor t_stack_ref(d_stack_ref.p, DType::FP32, {kHidden, kStreams, tokens});
                    Tensor t_prev0(d_prev0.p, DType::FP32, {kStreams, tokens});
                    Tensor t_y_ref(d_y_ref.p, round_bf16 ? DType::BF16 : DType::FP32, {kHidden, tokens});
                    Tensor t_mixed_ref(d_mixed_ref.p, DType::BF16, {kHidden, tokens});
                    Tensor t_inj_ref(d_inj_out_ref.p, DType::FP32, {kStreams, tokens});
                    ops::hyper_connection_write_read(t_stack_ref, t_y_ref, t_prev0, w0, kEps, ws_ref,
                                                     t_mixed_ref, &t_inj_ref, s0);

                    // TP2 packet AR + write_read on rank 0 (and rank 1 if 2 GPUs).
                    DeviceBuffer d_stack0(stack_h.size() * 4), d_p0(p0_h.size() * 4),
                        d_mixed0(std::size_t(tokens) * kHidden * 2),
                        d_inj_out0(std::size_t(tokens) * kStreams * 4);
                    d_stack0.copy_from_host(stack_h.data(), d_stack0.bytes);
                    d_p0.copy_from_host(p0_h.data(), d_p0.bytes);
                    Tensor t_stack0(d_stack0.p, DType::FP32, {kHidden, kStreams, tokens});
                    Tensor t_p0(d_p0.p, DType::FP32, {kHidden, tokens});
                    Tensor t_mixed0(d_mixed0.p, DType::BF16, {kHidden, tokens});
                    Tensor t_inj0(d_inj_out0.p, DType::FP32, {kStreams, tokens});

                    std::unique_ptr<DeviceArena> ws1;
                    std::unique_ptr<DeviceBuffer> d_stack1, d_norm1, d_down1, d_up1, d_inj1, d_prev1,
                        d_p1, d_mixed1, d_inj_out1;
                    if (two_gpu) {
                        CUDA_CHECK(cudaSetDevice(1));
                        ws1        = std::make_unique<DeviceArena>(ws_bytes);
                        d_stack1   = std::make_unique<DeviceBuffer>(stack_h.size() * 4);
                        d_norm1    = std::make_unique<DeviceBuffer>(norm_bf16.size() * 2);
                        d_down1    = std::make_unique<DeviceBuffer>(down_q8.size());
                        d_up1      = std::make_unique<DeviceBuffer>(up_q8.size());
                        d_inj1     = std::make_unique<DeviceBuffer>(inj_q8.size());
                        d_prev1    = std::make_unique<DeviceBuffer>(prev_inj_h.size() * 4);
                        d_p1       = std::make_unique<DeviceBuffer>(p1_h.size() * 4);
                        d_mixed1   = std::make_unique<DeviceBuffer>(std::size_t(tokens) * kHidden * 2);
                        d_inj_out1 = std::make_unique<DeviceBuffer>(std::size_t(tokens) * kStreams * 4);
                        d_stack1->copy_from_host(stack_h.data(), d_stack1->bytes);
                        d_norm1->copy_from_host(norm_bf16.data(), d_norm1->bytes);
                        d_down1->copy_from_host(down_q8.data(), d_down1->bytes);
                        d_up1->copy_from_host(up_q8.data(), d_up1->bytes);
                        d_inj1->copy_from_host(inj_q8.data(), d_inj1->bytes);
                        d_prev1->copy_from_host(prev_inj_h.data(), d_prev1->bytes);
                        d_p1->copy_from_host(p1_h.data(), d_p1->bytes);
                        Tensor t_norm1(d_norm1->p, DType::BF16, {kWidth});
                        ops::HyperConnectionWeights w1{
                            &t_norm1,
                            {d_down1->p, ops::HyperConnectionMatrix::Format::Q8_0},
                            {d_up1->p, ops::HyperConnectionMatrix::Format::Q8_0},
                            {d_inj1->p, ops::HyperConnectionMatrix::Format::Q8_0},
                            true};
                        Tensor t_stack1(d_stack1->p, DType::FP32, {kHidden, kStreams, tokens});
                        Tensor t_prev1(d_prev1->p, DType::FP32, {kStreams, tokens});
                        Tensor t_p1(d_p1->p, DType::FP32, {kHidden, tokens});
                        Tensor t_mixed1(d_mixed1->p, DType::BF16, {kHidden, tokens});
                        Tensor t_inj1(d_inj_out1->p, DType::FP32, {kStreams, tokens});
                        ops::hyper_connection_tp2_packet_ar_write_read(
                            t_p1, round_bf16, {pkt1, pkt0}, t_stack1, t_prev1, w1, kEps, *ws1,
                            t_mixed1, &t_inj1, s1);
                        CUDA_CHECK(cudaSetDevice(0));
                    }
                    ops::hyper_connection_tp2_packet_ar_write_read(
                        t_p0, round_bf16, {pkt0, pkt1}, t_stack0, t_prev0, w0, kEps, ws0, t_mixed0,
                        &t_inj0, s0);
                    CUDA_CHECK(cudaStreamSynchronize(s0));
                    if (two_gpu) {
                        CUDA_CHECK(cudaSetDevice(1));
                        CUDA_CHECK(cudaStreamSynchronize(s1));
                        CUDA_CHECK(cudaSetDevice(0));
                    }
                    const std::string tag = "tp2_pkt T=" + std::to_string(tokens) +
                                            (round_bf16 ? " bf16" : " fp32") + " ep=" +
                                            std::to_string(epoch);
                    failures += verify_exact((tag + " stack0").c_str(),
                                             from_device<std::uint32_t>(d_stack0.p, stack_h.size()),
                                             from_device<std::uint32_t>(d_stack_ref.p, stack_h.size()));
                    failures += verify_exact(
                        (tag + " mixed0").c_str(),
                        from_device<std::uint16_t>(d_mixed0.p, std::size_t(tokens) * kHidden),
                        from_device<std::uint16_t>(d_mixed_ref.p, std::size_t(tokens) * kHidden));
                    failures += verify_exact(
                        (tag + " inj0").c_str(),
                        from_device<std::uint32_t>(d_inj_out0.p, std::size_t(tokens) * kStreams),
                        from_device<std::uint32_t>(d_inj_out_ref.p, std::size_t(tokens) * kStreams));
                    if (two_gpu) {
                        CUDA_CHECK(cudaSetDevice(1));
                        const auto s1_bits = from_device<std::uint32_t>(d_stack1->p, stack_h.size());
                        const auto m1_bits =
                            from_device<std::uint16_t>(d_mixed1->p, std::size_t(tokens) * kHidden);
                        CUDA_CHECK(cudaSetDevice(0));
                        failures += verify_exact((tag + " stack1").c_str(), s1_bits,
                                                 from_device<std::uint32_t>(d_stack_ref.p, stack_h.size()));
                        failures += verify_exact(
                            (tag + " mixed1").c_str(), m1_bits,
                            from_device<std::uint16_t>(d_mixed_ref.p, std::size_t(tokens) * kHidden));
                    }
                }
            }
        }
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamDestroy(s0));
        CUDA_CHECK(cudaFree(pkt0));
        if (two_gpu) {
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaStreamDestroy(s1));
            CUDA_CHECK(cudaFree(pkt1));
            CUDA_CHECK(cudaSetDevice(0));
        }
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " hyper_connection\n";
    return failures == 0 ? 0 : 1;
}
