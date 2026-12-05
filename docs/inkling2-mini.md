# Inkling-2-Mini on Tesla V100 (`sm_70`)

This fork of [`tuxKOH/ninfer-v100xN`](https://github.com/tuxKOH/ninfer-v100xN) was developed and
optimized with **Codex** and **Antigravity (Agy)**. It adds native, lossless support and Volta
(`sm_70`) optimizations for
[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(`inkling2-mini/nvfp4-mxfp8`), including both its **DSpark** multi-token speculative drafter
(`mtp.safetensors`) and the
[`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
**DFlash2** block-diffusion drafter (`dflash/*`).

## Architecture and precision (zero requantization)

`tools/convert/inkling2_mini/convert.py` preserves every weight tensor bit-for-bit from the
published Hugging Face checkpoint into a single `.ninfer` v2 artifact (`~18.21 GiB`, 748 objects):

| Component | Stored format | Notes |
|---|---|---|
| MoE experts (physical layers 0–19) | **NVFP4** (original) | FP4 E2M1 codes, E4M3 block-16 scales, FP32 `amax`/`denom` |
| MoE experts (physical layers 20–23) | **MXFP8** (original) | FP8 E4M3 codes, UE8M0 block-32 scales |
| Attention, Embed, LM Head, ShortConv, Loop Control | **BF16** (original) | AttnRes queries and router biases stay **FP32** |
| DSpark drafter (`mtp.safetensors`) | **BF16** (original) | 3-layer block drafter + folded Markov RNN (`--spec mtp`) |
| DFlash2 drafter (`incoai/Inkling-2-Mini-DFlash2`) | **BF16** (original) | 5-layer SWA-2048 block drafter + 2-tap dynamic grouped conv + bilinear Top-16 selector (`--spec dflash`, zero global KV) |
| KV Cache (SWA-1024 ring + Paged Global) | **BF16** (default) / opt-in **Global INT8-G64** | Default is lossless BF16; `--kv-dtype int8` quantizes the 12 paged global layers to symmetric INT8 group-64 with FP16 scales (SWA-1024 rings stay BF16), halving global KV VRAM & bandwidth |
| LM Head (`output_head`) | **BF16** (default) / opt-in **INT8 / FP8** | Default is lossless BF16; `--lm-head-dtype int8\|fp8` performs in-place startup per-row quantization with FP32 row scales (`0` extra resident VRAM), halving LM Head bandwidth |

The runtime executes all 48 logical layers (prelude 0–5, 3 looped passes over core 6–17 with
cross-pass control gates, epilogue 18–23), Block AttnRes, static/dynamic causal ShortConv (`W=4`),
hybrid SWA-1024 + global attention with learned relative bias, `C=1..8` concurrent batching,
TP2 direct PCIe P2P collectives, CUDA Graphs (2-bucket context-length dispatch), and speculative
decoding: **DSpark** (`--spec mtp` for drafts `1..5`, or `--spec dflash` fallback on containers
without `dflash/*`) and **DFlash2** (`--spec dflash` for drafts `1..7` when `dflash/*` is packed).

## Build and artifact conversion

Build with CUDA 12.8 targeting `sm_70`:

```bash
cmake -S . -B build-sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70
ninja -C build-sm70 ninfer ninfer-serve ninfer_inkling2_ops_test
```

Convert a local copy of `thinkingmachines/Inkling-2-Mini` (optionally packing `mtp.safetensors`
and/or `incoai/Inkling-2-Mini-DFlash2` into the same `.ninfer` container):

```bash
# Base + DSpark (default)
python3 tools/convert/inkling2_mini/convert.py \
  --model-dir /path/to/Inkling-2-Mini \
  --output /path/to/inkling2_mini_nvfp4_mxfp8.ninfer

# Base + DFlash2 (with --no-mtp to omit DSpark, or keep both in one container)
python3 tools/convert/inkling2_mini/convert.py \
  --model-dir /path/to/Inkling-2-Mini \
  --dflash2-dir /path/to/Inkling-2-Mini-DFlash2 \
  --no-mtp \
  --output /path/to/inkling2_mini_dflash2.ninfer
```

Pass `--no-mtp` to omit DSpark (`mtp.safetensors`). When both `mtp/*` and `dflash/*` are packed
into one container, only the drafter selected by `--spec mtp` vs `--spec dflash` is uploaded to VRAM
(and `--spec none` uploads neither).

## Running CLI and HTTP server (2× V100-16GB, TP2)

```bash
# OpenAI/Anthropic compatible server — high-throughput normal mode (C=1..8)
./build-sm70/apps/ninfer-serve /path/to/inkling2_mini_nvfp4_mxfp8.ninfer \
  --tp 2 --devices 0,1 --max-concurrency 8 --max-context 8192 --port 8080

# Low-latency / code & long-context mode with DSpark speculative decoding (draft=2 or 3)
./build-sm70/apps/ninfer-serve /path/to/inkling2_mini_nvfp4_mxfp8.ninfer \
  --tp 2 --devices 0,1 --spec mtp --draft-tokens 3 \
  --max-concurrency 4 --max-context 8192 --port 8080

# Low-latency / code & reasoning mode with Inkling-2-Mini-DFlash2 (block_size=8, up to 7 drafts)
./build-sm70/apps/ninfer-serve /path/to/inkling2_mini_dflash2.ninfer \
  --tp 2 --devices 0,1 --spec dflash --draft-tokens 7 \
  --max-concurrency 4 --max-context 8192 --port 8080

# Opt-in long-context / high-speed mode: Global INT8-G64 KV (2× KV capacity) + INT8 LM Head
./build-sm70/apps/ninfer-serve /path/to/inkling2_mini_dflash2.ninfer \
  --tp 2 --devices 0,1 --spec dflash --draft-tokens 7 \
  --kv-dtype int8 --lm-head-dtype int8 \
  --max-concurrency 4 --max-context 32768 --port 8080

# CLI single-prompt run (greedy, no thinking)
./build-sm70/apps/ninfer /path/to/inkling2_mini_nvfp4_mxfp8.ninfer \
  --tp 2 --devices 0,1 --spec mtp --draft-tokens 3 \
  --no-thinking --greedy --max-new 256 --prompt "Explain CUDA warp scheduling."
```

Use `--spec dflash --draft-tokens 7` to activate **DFlash2** when the container includes `dflash/*`
(containers without `dflash/*` retain legacy DSpark-7 fallback under `--spec dflash`).
Both `--kv-dtype int8` (default `bf16`) and `--lm-head-dtype int8|fp8` (default `native`) are
opt-in and supported on both `ninfer` and `ninfer-serve`.

## Measured performance (2× Tesla V100-SXM2-16GB @ 150 W)

**Environment**: 2× Tesla V100-SXM2-16GB (`sm_70`, PCIe P2P enabled via `iommu=pt`, no NVLink,
GPU power capped at **150 W**), CUDA 12.8, CUDA Graphs enabled.

### Apples-to-apples essay benchmark vs `llama.cpp`

Workload: 4 essay prompts (`C=1, 4`, `bench_ninfer.py`), `max_tokens=256`, `temperature=0.0`, thinking ON, 16-token warmup, 2 repeats (mean), end-to-end wall throughput (`tok/s`). `C=8` uses 8 distinct essay prompts with the same settings. "was" values are the prior Wave 8 baseline (`orig` is the initial unoptimized bring-up).

| Engine / Mode | Weights / KV | C=1 e2e (tok/s) | C=4 agg (tok/s) | C=8 agg (tok/s) |
|---|---|---:|---:|---:|
| **NInfer Normal** | Native NVFP4 + MXFP8 + BF16 (lossless) | **155.28** *(was 142.8 / orig 104.8, +8.7%)* | **313.48** *(was 271.9 / orig 238.0, +15.3%)* | **391.84** *(was 358.4, +9.3%)* |
| **NInfer Normal (`--lm-head-dtype int8`)** | Opt-in per-row INT8 LM Head | **161.12** *(+12.8% vs Wave 8)* | **316.68** | **390.39** |
| **NInfer Normal (`temp=0.7, top_p=0.95`, *Wave 8*)** | Native NVFP4 + MXFP8 + BF16 (lossless) | **139.5** *(was 134.6)* | **270.6** *(was 267.3)* | — |
| **NInfer DSpark-2** (`--spec mtp --draft-tokens 2`) | Native NVFP4 + MXFP8 + BF16 (lossless) | **150.66** *(was 129.0 / orig 106.9, +16.8%)* | **294.65** *(was 209.6 / orig 175.4, +40.6%)* | **357.82** *(peak 362.63; was 238.3, **+50.2%**)* |
| **NInfer DSpark-3** (`--spec mtp --draft-tokens 3`) | Native NVFP4 + MXFP8 + BF16 (lossless) | **152.28** *(was 145.1 / orig 102.0, +4.9%)* | **281.64** *(was 209.6 / orig 166.2, +34.4%)* | **350.23** |
| **NInfer DFlash2-7** (`--spec dflash --draft-tokens 7`) | Native + DFlash2 (`dflash/*`, lossless) | **153.43** *(vs legacy DSpark-7 87.4)* | **264.34** *(vs 115.6)* | **327.88** |
| `llama.cpp` Normal | `UD-Q4_K_XL` (requantized GGUF) | 30.7 | 78.3 | — |
| `llama.cpp` Normal | `UD-Q8_K_XL` (requantized GGUF) | 29.3 | 55.9 | — |
| `llama.cpp` + DSpark-3 | `UD-Q4_K_XL` / `UD-Q8_K_XL` | 29.3 / 19.8 | 47.7 / 28.5 | — |
| `llama.cpp` + DSpark-7 | `UD-Q4_K_XL` / `UD-Q8_K_XL` | 24.2 / 16.3 | 39.3 / 23.8 | — |

- Compared with `llama.cpp UD-Q4_K_XL` Normal: **5.06×** faster at C=1 Normal (`155.28` vs `30.7`; **5.25×** with `--lm-head-dtype int8` at `161.12`) and **4.00×** faster at C=4 (`313.48` vs `78.3`), while keeping lossless native weights instead of requantized 4-bit GGUF.
- Compared with `llama.cpp UD-Q8_K_XL` Normal: **5.30×** faster at C=1 and **5.61×** faster at C=4.
- Active 150 W telemetry across the benchmark suite (`nvidia-smi dmon -s pc`, samples `> 90 W`): GPU0 median/max `143 / 200 W`, SM clock `1,297 / 1,530 MHz`, max `62 °C`; GPU1 median/max `144 / 196 W`, SM clock `1,237 / 1,530 MHz`, max `69 °C`.
- **Audit P0–P3 Volta `sm_70` optimization wave (RDC OFF, Hybrid Attention, Batch Adaptive, Opt-In INT8 KV / INT8-FP8 LM Head)**:
  - **Build & Lazy-Module Hygiene (`src/CMakeLists.txt`, `bf16_linear.cu`, `program.cpp`)**: split `ninfer_inkling2_ops` into its own `CUDA_SEPARABLE_COMPILATION OFF` (`RDC OFF`) static library (`-lineinfo`, `sm_70`) for full single-TU dead-code elimination and register freedom, paired with eager `ops::inkling2_warmup_modules(device)` across all 7 Inkling-2 CUDA TUs plus a startup 1-token `allreduce_bf16` collective warmup (eliminating CUDA 12 `CUDA_MODULE_LOADING=LAZY` `+1.08 s` first-prefill stalls). Switched streaming weight and global KV loads to `ld.global.cs.v4.u32` (L2 cache-streaming) and fixed a CUDA 12.8 `nvcc` LICM miscompilation on nullable `bias` pointers in QPN kernels.
  - **3-Way Hybrid Attention + 2-Bucket Context CUDA Graphs (`attention.cu`, `program.cpp`)**: uses `kLongAttnCtxThreshold = 1536` (`kAttnCtxBuckets = 2` on `decode_graphs_`, `decode_logits_graphs_`, `verify_graphs_`) to dispatch each regime to its silicon-optimal kernel:
    - SWA layers (`kv.is_local`) and short Global BF16 (`max_seq_len < 1536`): retains `attn_qhead_adaptive_kernel` (12 Q-head CTAs/tok saturating all 80 SMs, beating GQA-3/TC by 1.3×–2.4× at `K <= 1024`).
    - Long Global context (`max_seq_len >= 1536`) and all Global INT8 KV: dispatches `attn_kvhead_gqa3_kernel` (`qpl=1..2`, 16-thread subwarps, 2-phase `dist >= 1024` zero-bias loop, 4-token score batching, SMEM block table preload — 1.6× faster at 16K) and `attn_verify_gqa3_volta_tc_kernel` (`qpl=3..8`, Volta `hmma.884` packing `3 × qpl <= 24` query rows per KV tile — 2.6×–4.0× faster at 4K–16K). At 19.4K tokens, Normal decode reaches **`134.72 tok/s`** (`+17.3%` vs prior 15.4K `114.81`) and DSpark-3 jumps to **`220.68 tok/s`** (`1.99×` prior 15.4K `110.69`, or **`230.85 tok/s` / `2.09×`** with `--kv-dtype int8`).
  - **Batch-Aware Speculative Controller (`spec_controller.h`, `program.cpp`)**: added `AdaptiveDraftController::decide_batch` for `C=2..8` serving (automatic step-down to `D=0` on low-acceptance prose with periodic probing), boosting C=4/C=8 Essay throughput by **`+34.4%` to `+50.2%`** (`DSpark-2` C=8 `238.3 → 357.82 tok/s`, peak `362.63`; `DSpark-3` C=4 `209.6 → 281.64 tok/s`).
  - **Volta `sm_70` Silicon Findings & Hardware Gates**:
    - Direct V100 micro-benchmarks across `T=1, 4, 8, 64, 2048` proved native BF16 dense linear kernels beat FP16 weight conversion on Volta `sm_70` (BF16→FP32 is a 1-cycle `PRMT` while FP16 dot paths pay half-rate `F2F` conversions); dead `WeightT=half` instantiations were removed.
    - **Gate A (NVFP4 `w2`)**: Grouped + `red.global.add.f32` beat a Zero-Atomic `w2` candidate on live DSpark-2 (`160.23` vs `156.29 tok/s`); Zero-Atomic `w2` was deleted.
    - **Gate B (MoE QPN threshold)**: `kMoeQpnMinTokens = 33` beat `17` on C=8 Essay DSpark-2 (`343.95` mean / `348.38` peak vs `342.71 tok/s`); locked at `33`.
  - **Opt-In P3 Memory/Bandwidth Profiles (`--kv-dtype int8`, `--lm-head-dtype int8|fp8`)**:
    - `--kv-dtype int8` quantizes the 12 paged global KV layers to symmetric INT8 group-64 with FP16 scales (SWA-1024 rings stay BF16), halving global KV VRAM & bandwidth while lifting 19.4K decode (`135.67` Normal / `230.85` DSpark-3 / `215.25` DFlash2-7) and prefill (`3,718.2 tok/s`).
    - `--lm-head-dtype int8|fp8` quantizes `output_head` in place at startup (FP32 row scales, 0 extra VRAM) using shared-weight full-rate FP32-FMA kernels (`PRMT` + `2^23` magic-bias `FADD` for INT8; amortized E4M3 decode for FP8; zero SMEM/barriers), lifting C=1 decode by **`+3.5%–3.8%`** (`159.82 → 165.88 tok/s` Code, `155.28 → 161.12` Essay, `189.68 → 192.17` DFlash2-7 Code).
- **Hybrid n-gram + adaptive draft-length DSpark (`src/targets/inkling2_mini/impl/runtime/spec_controller.h`, `program.cpp`)**:
  - **O(1) per-lane n-gram suffix matcher (`NgramDraftIndex`)**: indexes the committed prompt and generated token history in a cache-resident 16K-bucket 3-gram chained hash table (`< 1 µs/query`), selecting the longest suffix match (up to 16 tokens, recency tie-break). On a profitable match, the runtime skips the ~1.45 ms DSpark drafter completely and launches an async 4-kernel `resolve_only_graphs_` (SConv commit + MTP KV update only, keeping MTP KV 100% warm for subsequent DSpark misses) pipelined directly into target verification.
  - **Live throughput-maximizing draft controller (`AdaptiveDraftController`)**: tracks per-slot conditional acceptance probabilities, separate 3-gram vs `>=4`-gram continuation EWMAs, and live wall-clock round latencies `T(d)` across canonical draft lengths (`{0, 2, 3, 5, 7}`). On low-acceptance prose/essays it steps down to Normal decode (`D=0` + 3-kernel async `mtp_ctx_normal_b1_graph_`) with periodic DSpark probing (`+16.1 tok/s` C=1 e2e essay `129.0 → 145.1`, `+18.6 tok/s` C=4 `191.0 → 209.6`); on code edits with verbatim matches, `DSpark-7` bursts up to **`292.2 tok/s`** peak (`241.5 tok/s` mean, `5.54 tok/rnd`, `92.4%` n-gram acceptance) while code refactor `DSpark-7` rises **`132.6 → 176.5 tok/s` (`+33.1%`)**.
- **Wave 8 end-to-end 200 tok/s decode & DSpark pipeline optimization (`1d07a25a` → `1a019c53`)**:
  - **Zero `attn_prologue` launches (`T=1..8` Decode/Verify)**: fuses K/V SConv + KV cache writes directly into 3-way and 5-way QKV projections (`bf16_multi_gemv_kv_1rpw_pf2`, 32tpr `bf16_multi_small_t_kv_32tpr_pf2` for `T=2..4`, 16tpr for `T=5..8`) and embeds Q/R-clip + relative-bias computation inside `attn_qhead_adaptive_kernel` (`FusedPrologue=true`), eliminating all 48 `attn_prologue` launches per step.
  - **Small-T (`T=2..4`) fused TP2 P2P AllReduce + ShortConv & MoE**: extends zero-barrier per-pack TP2 AR+SConv / residual epilogues into `T=2..4` `o_proj` (direct-L1 `bf16_oproj_tp2_ar_sconv_small_t`), MTP linear residual (`bf16_linear_tp2_ar_residual_small_t`), NVFP4 `w2` (`18×32 128t 2tpr` `moe_nvfp4_grouped_w2_tp2_ar_sconv`), and MXFP8 `w2`; adds `T=1` L1-persistent NVFP4 `w13` (`moe_nvfp4_t1_w13_l1_persist_kernel`), 1-chunk SMEM (50% carveout) + `SkipSmemM1` grouped `w13`, 1-pass 4-barrier `attn_res_mix_and_prep_h2304`, `64×288` `loop_control_fused_single_t`, and zero-redundancy `attn_res_mlp_norm_prep_small_t` paired with a 128-CTA 0-spin 2-warp/tok Bitonic Top-8 router (`15.48 → 12.28 µs/call`).
  - **Split 2-GPU CUDA Graphs & zero-sync async DSpark pipelining**: independent per-rank `SingleDeviceGraph` capture with direct-P2P `tp2_packet_allreduce_argmax_kernel`, coalesced `DecodeMetaPacket`/`ResolveDraftMetaPacket`, B=1 fused `resolve_draft_graphs_`, and zero-sync async pipelined `resolve_draft → verify` (Markov writes directly into the next round's `dec_meta->token_ids`, cutting `STEP_BOUNDARY_GAP_US` from `451.9 → 8–57 µs`).
  - **150 W power-cap hardware gates**: verified on physical V100-SXM2-16GB×2 @ 150 W that Volta `nanosleep.u32` has `~1.1 µs` minimum tick granularity (`+110 µs/tok` regression in P2P spin loops) and 64-CTA grid-barrier router fusion underperforms the 128-CTA 0-spin router due to 150 W clock throttling; both were rejected.
  - **Results (150 W, Code refactor 98→256 tok, 3-rep mean / peak)**: Normal C=1 rises **`150.1 → 159.0 tok/s`** (peak `159.5`, **`6.29 ms/tok`**); DSpark-2 C=1 rises **`174.8 → 195.3 tok/s`** (peak **`201.5 tok/s`**, **`11.50 ms/rnd`**); DSpark-3 C=1 per-round latency drops **`14.46 / 15.19 → 13.01 ms/rnd`** (best `12.97 ms/rnd`, peak **`198.8 tok/s`** @ `2.58 tok/rnd`).
- **Wave 7 zero-barrier TP2 projection + Packet AllReduce + ShortConv fusion (`e476faac` → `1d07a25a`)**:
  - An A/B/C hardware gate on 44 L2-cold NVFP4 layers established that fusing `w13 → w2` via `cudaLaunchCooperativeKernel` + `cooperative_groups::this_grid().sync()` (`62` regs, `0 B` stack/spills, `maxCoopGrid=640`, bit-exact) loses **`+37.2 µs`** (`-2.45%`) vs two-launch CUDA Graph baseline (`1,518.8 µs`), and single-launch 44-layer persistence loses **`+201.1 µs`** (`-13.24%`), because 288-CTA software grid barriers on `sm_70` (`~3.0 µs` each) cost more than hardware CUDA Graph launch boundaries (`~1.5 µs`) without removing global `inter_buf` traffic. That cooperative path was rejected by the gate.
  - Instead, fusing **zero-barrier row-local epilogues** directly into all 96 `T=1` row-parallel projections (`48× o_proj` + `44× NVFP4 w2` + `4× MXFP8 w2`, 288 CTAs = 1 CTA per `Bf16x8Pack`, dedicated 10.4 KiB per-pack two-epoch mailboxes, occupancy-gated on `maxRes >= 288` per rank) eliminates **96 kernel launches/step** (`489 → 393`, `-19.6%`) and 96 HBM round-trips while overlapping PCIe P2P flight with weight streaming and SConv/state prefetching (`0` extra registers, `0 B` stack/spills). Server Normal C=1 e2e rises **`135.8 → 142.8 tok/s` (`+5.2%`)**, CLI Code Normal C=1 reaches **`150.1 tok/s` (`6.66 ms/tok`, `+7.4%`)**, 4.2K context reaches **`130.7 tok/s`**, and 15.4K context reaches **`114.8 tok/s`**.
- **Wave 6 latency-kernel fusion (`f2ac23ba` → `e476faac`)**: collapsing Pre-Attn Core QKV (Group B: 4→1 launch), Pre-MoE Non-Core AttnRes+Router (Group C: 2→1 launch), and Pre-MoE Core AttnRes+LoopCtrl+Router (Group D: 5→1 launch) plus Split-Q AttnRes and 4-warp Bitonic Top-8 routing cuts C=1 launches from **`681 → 489` / step (`-28.2%`)** and eager CUPTI step wall time from **`8,054.7 → 7,256.2 µs` (`-9.9%`)** (target AttnRes + LoopCtrl + Router kernel time `1,887.8 → 1,224.8 µs/step`, `-35.1%`; inter-kernel gaps `703.9 → 465.0 µs/step`, `-33.9%`). End-to-end Normal C=1 improved **`+11.3%`** (`122.0 → 135.8 tok/s` greedy, `121.1 → 134.6 tok/s` at `temp=0.7`).

### Structured / code generation & 4.9K–19.4K long-context showcase (C=1, greedy, `--no-thinking`)

| Workload | Normal (BF16) | Normal (Opt-In LM Head) | DSpark-2 / DSpark-3 | DFlash2-7 (`dflash/*`) |
|---|---:|---:|---:|---:|
| Python dataclass refactor (256 tok, 3-rep mean) | **159.82 tok/s** (peak `160.27`, *was 159.0 / orig 106.1*) | **165.88** INT8 (`+3.8%`, peak `166.09`) / **165.67** FP8 (`+3.7%`) | **175.97** D2 (peak `177.58`, `2.01 tok/rnd`) / **175.09** D3 (peak `177.70`, `2.26 tok/rnd`) | **189.68 tok/s** (peak **198.37**, `2.73 tok/rnd`) / **192.17** INT8 LM (`peak 193.05`) |
| Existing Python file edit (`in=712`, 256 tok, 2-rep mean) | **153.99 tok/s** (peak `154.23`, *was 151.5*) | **159.40** INT8 (`+3.5%`, peak `159.49`) | **184.31** D3 (peak `184.98`, `2.52 tok/rnd`) | **185.66 tok/s** (peak `187.19`, `2.84 tok/rnd`) / **185.09** INT8 LM (peak **191.33**) |
| ~4.9K-tok long-context (`in=4,935`, `chunk=2048`, 128 new, BF16 KV) | **144.17 tok/s** (pf `3,785.2 tok/s`, *Wave 7 @ 4.2K: 130.73 dec / 3,665 pf*) | — | **250.35** D3 (`3.60 tok/rnd`, pf `3,766.1`) | **227.65 tok/s** (`4.44 tok/rnd`, pf `3,742.7`) |
| ~4.9K-tok long-context (`in=4,935`, `chunk=2048`, 128 new, **INT8 KV**) | **144.70 tok/s** (pf `3,788.7 tok/s`) | — | **243.31** D3 (`3.38 tok/rnd`, pf `3,767.4`) | **223.23 tok/s** (`4.42 tok/rnd`, pf `3,750.5`) |
| ~19.4K-tok long-context (`in=19,392`, `chunk=2048`, 128 new, BF16 KV) | **134.72 tok/s** (pf `3,696.7 tok/s`, *Wave 7 @ 15.4K: 114.81 dec / 3,437 pf @ 16K*) | — | **220.68** D3 (`3.42 tok/rnd`, pf `3,666.9`, ***1.99×*** *Wave 7 @ 15.4K*) | **209.17 tok/s** (`4.29 tok/rnd`, pf `3,640.1`) |
| ~19.4K-tok long-context (`in=19,392`, `chunk=2048`, 128 new, **INT8 KV**) | **135.67 tok/s** (pf `3,718.2 tok/s`) | — | **230.85** D3 (`3.53 tok/rnd`, pf `3,690.6`, ***2.09×*** *Wave 7 @ 15.4K*) | **215.25 tok/s** (`4.36 tok/rnd`, pf `3,663.9`) |

- Single-run speculative `tok/s` varies with run-to-run draft acceptance from multi-token `atomicAdd` MoE accumulation (e.g., `DFlash2-7` Code Refactor spanned `181–198.4 tok/s` across repeats; `Normal` decode stays within ±0.3%).
- At **19,392 tokens** (26% longer than the prior 15,409-token Wave 7 measurement), hybrid `GQA-3` / `Volta-TC` decode+verify attention lifts Normal decode **`+17.3%`** (`114.81 → 134.72 tok/s`), DSpark-3 **`1.99×`** (`110.69 → 220.68 tok/s` BF16 KV, **`2.09×` / `230.85 tok/s`** INT8 KV), and cold prefill **`+7.5%`–`+8.2%`** (`3,437.5 @ 16K → 3,696.7` BF16 / `3,718.2 tok/s` INT8 KV @ 19.4K).

### Cold prefill throughput & TTFT (512–65,536 tokens, C=1, *Wave 8 server sweep*)

Measured via `ninfer-serve --tp 2 --devices 0,1 --max-concurrency 1 --max-context 70000 --no-thinking --greedy --request-log-jsonl`
after one warmup request (`max_tokens=1`, verified `prefix_cache_hit_tokens = 0` on every run; for post-audit `RDC OFF` + `.cs` + INT8 KV prefill improvements at 4.9K / 19.4K — up to **`3,788.7`** and **`3,718.2 tok/s`** — see the table above).
Values report mean engine `prefill tok/s` (`computed_prefill_tokens / timings_seconds.prefill`) and mean
server `TTFT` across 3 repeats (`510–16,383` tokens) or 2 repeats (`32,764–65,535` tokens). "was"
baselines are the prior pre-Tensor-Core prefill measurements (`1,033.7 / 1,014.5 / 940.8 / 882.8 / 810.5 / 709.1 / 576.6 / 417.8 tok/s`):

| Prompt tokens | Normal (`chunk=1024`) | Normal (`chunk=2048`) | DSpark-3 (`chunk=1024`) | DSpark-7 (`chunk=2048`) |
|---:|---:|---:|---:|---:|
| 510 | **2,862.05 tok/s** (0.178 s / TTFT 0.184 s, *2.77×*) | — | 2,767.18 tok/s (0.184 s / TTFT 0.189 s) | — |
| 1,022 | **3,427.56 tok/s** (0.298 s / TTFT 0.307 s, *3.38×*) | — | 3,308.53 tok/s (0.309 s / TTFT 0.318 s) | — |
| 2,048 | 3,385.44 tok/s (0.605 s / TTFT 0.620 s, *3.60×*) | **3,719.14 tok/s** (0.551 s / TTFT 0.564 s, *4.01×*) | 3,267.27 tok/s (0.627 s / TTFT 0.645 s) | 3,661.25 tok/s (0.559 s / TTFT 0.573 s) |
| 4,095 | 3,359.19 tok/s (1.219 s / TTFT 1.244 s, *3.81×*) | **3,665.38 tok/s** (1.117 s / TTFT 1.153 s, *4.18×*) | 3,231.66 tok/s (1.267 s / TTFT 1.298 s) | 3,582.30 tok/s (1.143 s / TTFT 1.179 s) |
| 8,190 | 3,304.73 tok/s (2.478 s / TTFT 2.518 s, *4.08×*) | **3,576.36 tok/s** (2.290 s / TTFT 2.354 s, *4.42×*) | 3,180.19 tok/s (2.575 s / TTFT 2.615 s) | 3,501.24 tok/s (2.339 s / TTFT 2.395 s) |
| 16,383 | 3,195.86 tok/s (5.126 s / TTFT 5.227 s, *4.54×*) | **3,437.48 tok/s** (4.766 s / TTFT 4.858 s, *4.85×*) | 3,076.74 tok/s (5.325 s / TTFT 5.409 s) | 3,371.52 tok/s (4.859 s / TTFT 4.941 s) |
| 32,764 | 3,000.84 tok/s (10.918 s / TTFT 11.085 s, *5.30×*) | **3,216.02 tok/s** (10.188 s / TTFT 10.330 s, *5.58×*) | 2,897.73 tok/s (11.307 s / TTFT 11.441 s) | 3,156.55 tok/s (10.380 s / TTFT 10.519 s) |
| 65,535 | 2,668.27 tok/s (24.561 s / TTFT 24.860 s, *6.56×*) | **2,849.75 tok/s** (22.997 s / TTFT 23.277 s, *6.82×*) | 2,588.68 tok/s (25.316 s / TTFT 25.618 s) | 2,797.09 tok/s (23.430 s / TTFT 23.707 s) |

- **2.77×–6.82× prefill speedup at 150 W**: 64K cold TTFT drops from **`157.10 s → 23.28 s`** (`417.8 → 2,849.8 tok/s`), peak throughput reaches **`3,719.1 tok/s`** at 2K, and throughput stays above **`3,200 tok/s`** all the way through 32K tokens, saturating the 150 W V100 TDP ceiling on Volta Tensor Cores.
- **`--prefill-chunk 2048` wins across all ≥2K lengths**: with Tensor Core FlashAttention and `TileM=64` Zero-SplitK MoE amortizing weight loads across larger chunks, `chunk=2048` beats `chunk=1024` by **+6.8% to +9.9%** from 2K through 64K (previously `chunk=1024` led up to 8K).
- **Minimal DSpark prefill overhead**: enabling DSpark (`--spec mtp` and `--spec dflash` execute the identical prefill KV-population path) adds only **3.0%–3.8%** at `chunk=1024` and **1.6%–2.3%** at `chunk=2048` across 512–65,535 tokens.
- Run-to-run variance across repetitions was under ±1% at every length; the gentle roll-off from 3,719 to 2,850 tok/s reflects the 12 global BF16 attention layers scaling with context length while the other 36 logical layers stay bounded to SWA-1024.

## Key Volta `sm_70` optimizations

- **Volta `sm_70` Tensor Core Prefill pipeline (`src/ops/common/volta_mma.cuh`, `attention.cu`, `sparse_moe.cu`, `bf16_linear.cu`, `sconv.cu`, `program.cpp`)**:
  - **Volta Tensor Core FlashAttention (`attn_prefill_volta_tc_kernel<3, 1>`)**: replaces scalar SIMT prefill attention with `mma.sync.aligned.m8n8k4` FP32-accumulated `Q@K^T` (`volta_mma_qk`) and `P@V` (`volta_mma_pv_f32`) HMMA tiles, sharing K/V tiles across all 3 GQA query heads in 96 KB SMEM (3× less KV HBM2 bandwidth), using base-2 online softmax (`exp2f`, 1 rescale per 32 keys), an unmasked zero-`rel_bias` fast path for `dist >= 1024`, and streamed per-`kb` PV (`0 B` stack/spills, `238` regs; **9.87×** CUPTI attention speedup at 22.3K tokens).
  - **Zero-SplitK `TileM=64` `grid.z`-balanced Prefill MoE (`moe_{nvfp4,mxfp8}_grouped_{w13,w2}_qpn_kernel`)**: replaces `TileM=8` SplitK prefill MoE with `BN=128`, `TileM=64` (dynamic `kTiles ∈ {8,4,1}`), bank-conflict-free SMEM-A, `grid.z` hot-expert load balancing (`m_slices = clamp((tokens+127)/128, 1, 16)`), and direct register SwiGLU / `atomicAdd` epilogues (zero SplitK SMEM reduction; **3.95×–8.31×** MoE CUPTI speedup, `0 B` stack/spills); folds `×256` into MXFP8 group scales to eliminate FP16 subnormal underflow during prefill; replaces 1-CTA serial assignment with 512-thread shared-memory histogram + prefix-sum + parallel scatter (`moe_group_assignments_large_kernel`, **28×** CUPTI speedup).
  - **Double-buffered Tensor Core BF16 GEMM & 2D-parallel ShortConv**: software-pipelined `128×128×32` (8-warp, 96 KB SMEM, `128` regs) and `64×64×32` (4-warp, `104` regs) `bf16_volta_tiled_gemm_db_kernel` with bank-conflict-free SMEM (`1.67×` GEMM speedup), plus bit-exact out-of-place `sconv_{static,dynamic}_prefill_2d_kernel` (`128ch × 32tok` CTAs, staging K/V SConv outputs into free scratch buffers; **12.9×–25×+** SConv speedup, `0 B` stack/spills).
  - **Chunk-safe SWA & MTP ring-buffer sizing**: sizes `swa_ring_cap = max(kSwaRingCap, kSwaWindow + prefill_chunk)` for both main SWA and MTP SWA ring buffers (with power-of-2 bitmask indexing when applicable), preventing chunk 2+ prefill writes from overwriting active SWA window slots or racing in parallel `mtp_ctx_kv_write`.

- **Fused BF16 projections & direct BF16 unembed (`src/ops/inkling2/bf16_linear.cu`, `program.cpp`)**:
  coalesced 2-deep prefetched SIMT kernels (`1rpw_pf2`, 32tpr `small_t_32tpr_pf2` for `T=2..4`,
  `16tpr_pf2`, `t9_16_16tpr_pf2`), 3-way (`Q/gate/R/sink + K + V`) and global-layer 5-way
  (`+ k_sconv_proj + v_sconv_proj`) projection fusion with inline K/V SConv + KV-cache writes
  (`bf16_multi_gemv_kv_1rpw_pf2`, `bf16_multi_small_t_kv_{32,16}tpr_pf2`), fused monotonic softcap
  unembed argmax (`unembed_small_t_argmax_pf2`, reaching `884 GB/s` at `T=1`), direct BF16 fused
  softcap+mask unembed epilogue (`unembed_bf16_{1rpw,small_t_16tpr}_pf2`, eliminating FP32 logit
  HBM round-trips, 1-CTA softcap scan, and `cast_fp32_to_bf16`) captured inside cross-device
  `decode_logits_graphs_` for non-greedy sampling, multi-CTA `softcap_mask_f32_kernel`, and
  4-row/warp strided Markov logits argmax.
- **Zero-spill coalesced sparse MoE (`src/ops/inkling2/sparse_moe.cu`)**: single-wave 64-CTA×288t
  Last-CTA fused routers at `T=1` (`moe_router_t1_bitonic_288t_kernel`) and 128-CTA 0-spin
  1-pass 2-warp/tok Bitonic Top-8 router (`moe_router_fused_kernel` + zero-redundancy
  `attn_res_mlp_norm_prep_small_t_kernel` for `T=2..8`), zero-barrier Pre-MoE Non-Core mega-fusion
  (`attn_res_moe_router_t1_kernel` at `T=1`), 2-barrier 64-CTA Pre-MoE Core mega-fusion
  (`attn_res_loop_ctrl_moe_router_t1_kernel` at `T=1`), L1-persistent `T=1` NVFP4 `w13`
  (`moe_nvfp4_t1_w13_l1_persist_kernel`), 1-chunk SMEM (50% carveout) + `SkipSmemM1` grouped `w13`
  (`moe_{nvfp4,mxfp8}_grouped_w13_coalesced_kernel`), and `18×32 128t 2tpr` grouped `w2` (`0 B`
  stack/spills verified via `ptxas -v` on every hot kernel).
- **Fused TP2 packet-push AllReduce + ShortConv & split 2-GPU graphs (`src/ops/inkling2/sconv.cu`, `tp2_packet_epilogue.cuh`, `bf16_linear.cu`, `sparse_moe.cu`, `program.cpp`)**:
  at `T=1..4` on qualified `sm_70` TP2 (`maxRes >= 288` CTAs per rank), embeds a zero-barrier
  per-pack two-epoch packet AllReduce + static SConv + residual/block-copy epilogue directly inside
  `o_proj` (`T=1` and direct-L1 `T=2..4`), MTP linear residual (`T=2..4`), NVFP4 `w2`, and MXFP8
  `w2`; pairs independent per-rank `SingleDeviceGraph` capture with direct-P2P
  `tp2_packet_allreduce_argmax_kernel`, coalesced `DecodeMetaPacket`/`ResolveDraftMetaPacket`, and
  zero-sync async pipelined `resolve_draft → verify`. For `T=5..8` Decode and `V=5..8` Verify
  retains fused packet AllReduce + optional FP32→BF16 cast + SConv + residual/block update.
- **Hybrid Attention, loop-control, and DSpark fusion (`attention.cu`, `attn_res_control.cu`, `dspark.cu`)**:
  3-way hybrid decode/verify dispatch with 2-bucket context-length CUDA Graphs (`kLongAttnCtxThreshold = 1536`):
  single-launch adaptive Last-CTA Q-head Split-KV (`attn_qhead_adaptive_kernel`) with inline
  Q/R-clip + relative-bias prologue (`FusedPrologue=true`, eliminating all 48 `attn_prologue`
  launches at `T<=8`) for SWA layers and short Global BF16 (`< 1536`), switching to
  `attn_kvhead_gqa3_kernel` (`qpl=1..2`, 16-thread subwarps, 2-phase `dist >= 1024` zero-bias
  loop, 4-token score batching, SMEM block table preload) and `attn_verify_gqa3_volta_tc_kernel`
  (`qpl=3..8`, Volta `hmma.884` packing `3 × qpl <= 24` query rows per KV tile) at `>= 1536` and
  for all opt-in Global INT8-G64 KV (`--kv-dtype int8`). Also includes 1-pass Split-Q AttnRes
  (`inkling2_attn_res_mix_h2304_splitq3_kernel`), 1-pass 4-barrier `attn_res_mix_and_prep_h2304`,
  3-barrier 72-CTA Pre-Attn Core QKV mega-fusion (`attn_res_pair_loop_ctrl_qkv_72cta_kernel` at
  `T=1`), single-launch `64×288` fused single loop control (`loop_control_fused_single_t_kernel`
  for `T=1..6`), `swap_pass_banks`, batched 3-layer MTP context mix/KV-write, fused MTP
  final-norm/extract/zero, and zero-HBM-intermediate ping-pong `mtp_markov_rnn_step` with
  L2 cache-streaming `.cs` loads.
- **Opt-in P3 Global INT8-G64 KV & Per-Row INT8/FP8 LM Head (`attention.cu`, `bf16_linear.cu`, `bindings.cpp`, `program.cpp`)**:
  `--kv-dtype int8` stores the 12 paged global KV layers as symmetric INT8 group-64 with FP16 group
  scales (SWA-1024 rings remain BF16), integrated into `attn_prologue_fused_kernel`,
  `qkv_last_cta_finish_kv_head`, `attn_prefill_volta_tc_kernel`, `attn_kvhead_gqa3_kernel`, and
  `attn_verify_gqa3_volta_tc_kernel`. `--lm-head-dtype int8|fp8` performs in-place wave-disjoint
  startup quantization of `output_head` with FP32 row scales (`0` extra resident VRAM), running
  shared-weight full-rate FP32-FMA decode/verify kernels (`PRMT` + `2^23` magic-bias `FADD` for
  INT8; amortized E4M3 decode for FP8; zero SMEM/barriers), QPN MMA for `T=9..32`, and
  `inkling2_quant8_dequant_matmul_bf16` for DSpark Markov folding.
- **Native Inkling-2-Mini-DFlash2 pipeline (`src/ops/inkling2/dflash2.cu`, `dspark.cu`, `program.cpp`)**:
  reuses the exact 4 target captures (`layers [5, 23, 41, 48]`) via a 4-launch context KV update
  (`fc` → `hidden_norm` → `bf16_linear_5way` → fused 5-layer `dflash_ctx_kv_write_5` into cyclic
  SWA-2048 ring buffers with zero paged global KV), precomputes `embed_norm(embed(200056))` once at
  startup, runs vectorized BF16x8 2-tap dynamic grouped convolutions (`dflash2_conv`, fusing
  side-1 residual adds), split-source `dflash_block_qkv_rope` (`theta=10000`), exact per-query
  SWA-2048 block attention (`per_query_swa=true`), fused `dflash_final_norm_extract`, raw
  un-softcapped unary logits with `valid_rows`-guarded CUB Top-16 (`dflash2_local_topk16`),
  zero-event direct-P2P two-epoch packet exchange + 5-shuffle warp bitonic merge
  (`tp2_packet_exchange_merge_topk16`, keeping 100% Split `SingleDeviceGraph` capture + B=1
  zero-sync async pipelining, with UVA `gather_columns_rank0` + `broadcast_rank0` fallback on
  non-P2P), and greedy bilinear candidate walk (`dflash2_selector_walk`,
  `selector_softcap_mode="after_correction"` with `softcap=30.0`).

## Verification and limitations

- **Operator tests**: `./build-sm70/tests/ninfer_inkling2_ops_test` — **100% PASS** (`=== ALL INKLING-2-MINI OP TESTS PASSED ===`) on Linux CUDA 12.8 `sm_70` against independent FP64 oracles, including:
  - Hybrid `QHead` vs `GQA-3`/`Volta-TC` (`1,536` tokens: `qpl=1` bit-exact `max_abs=0.00000`; `qpl=4,8` `max_abs=0.00024`).
  - Global `INT8-G64` KV prefill & decode/verify (`1,536` tokens, fused & unfused `qpl=1,4,8`: `max_abs=0.00024`).
  - Per-row `INT8` & `FP8 E4M3` LM Head (`T=1,4,8,16` linear, BF16 unembed, `dequant_matmul_bf16`, exact argmax: `max_abs <= 0.00795` vs FP64).
  - `NgramDraftIndex`, `AdaptiveDraftController` (both B=1 and batch `decide_batch`), `inkling2_warmup_modules`, `test_dflash2_ops`, Volta Tensor Core Prefill (`test_prefill_volta_kernels`), TP1/TP2 shard-equivalence, 2-GPU Peer-Capture & split-graph CUDA Graph bit-exact checks for fused TP2 AR+SConv epilogues and `tp2_packet_allreduce_argmax`, long-context adaptive Split-KV (`1,100–4,100` tokens), Bitonic Top-8 tie-breaks, and 16-iteration CUDA Graph replay checks (`0 B` stack/spills on hot Volta kernels).
- **Exact token parity vs PyTorch (`tools/reference/inkling2_mini/reference.py`)**: **11/11 modes 32/32 exact greedy token match** on 2× V100-16GB: `Normal_Graph`, `Normal_Eager`, `DSpark_2`, `DSpark_3`, `DFlash2_7_Graph`, `DFlash2_7_Eager`, `Normal_INT8_KV`, `DFlash2_INT8_KV`, `Normal_LM_INT8`, `Normal_LM_FP8`, and `DFlash2_LM_INT8` (plus prior Wave 8 verification of `DSpark-5`, `DSpark-7`, Graph-captured Direct BF16 sampling at `--temperature 0.01`, and 48-token Graph/eager stochastic match at `--temperature 0.7 --top-p 0.95 --seed 42`).
- **DFlash2 PyTorch reference & hardware verification**: `tools/reference/inkling2_mini/reference.py --dflash2-dir ... --test-dflash2` **PASS** (`6.00/7` mean accepted: `step 0: 7/7`, `step 4: 5/7`); end-to-end 2× V100-16GB parity (Graph, Eager, INT8 KV, INT8 LM Head) and Code/File-Edit/Long-Context/Essay (`C=1, 4, 8`) benchmarks are all verified on real hardware.
- **Tokenizer parity vs HF `AutoTokenizer`**: exact prompt token count match (0 delta) across
  English contractions, Japanese, Python code, numbers/URLs, and special-character inputs.
- **Long-context needle retrieval & concurrency**: **4/4 exact needle retrieval PASS** (`CINDER-3842`, verified under `--raw-output`) at both `4,917` tokens (`3,764.8` BF16 / `3,773.6 tok/s` INT8 KV prefill) and `19,374` tokens (`3,692.0` BF16 / `3,713.4 tok/s` INT8 KV prefill) across both BF16 KV and INT8 KV (in addition to prior 4,184-token and 6,068-token dual-needle checks), plus `C=8` concurrent stability across Normal, DSpark-2/3, and DFlash2-7.
- **V100-32GB×2 and V100-32GB×1 compatibility**:
  - **Dynamic VRAM & KV planning**: No 16 GB VRAM cap is hardcoded. On 2× V100-32GB (~22 GiB/GPU
    free after weights), full native **262,144-token** context (`~4.0 GiB/GPU` Normal BF16 KV or
    `~2.0 GiB/GPU` with `--kv-dtype int8`) and concurrent `C=8` long-context serving fit with
    ample headroom.
  - **Interconnect portability**: Startup (`ops::enable_peer_access`) automatically qualifies
    direct **NVLink P2P**, direct **PCIe P2P**, or **non-P2P** fallback (verified CUDA UVA D2D
    staging / WSL2 mapped-host packets). Fused TP2 packet-push AllReduce + ShortConv activates
    whenever direct P2P packet mailboxes are allocated and cleanly falls back to standard
    `allreduce_sum` + `sconv_static_decode` otherwise.
  - **TP1 (`--tp 1`)**: Resident weights require `~17.66 GiB`, which exceeds a 16 GB V100 (TP2
    required on 16 GB) but fits on a single 32 GB V100. TP1 sharding, bindings, and operator paths
    are implemented and verified by unit tests (`ninfer_inkling2_ops_test`), though whole-model
    benchmarks so far were measured on 2× V100-SXM2-16GB (`--tp 2`).
- **Limitations**:
  - **Run-to-run floating-point nondeterminism**: grouped MoE `w2` accumulates via `atomicAdd`
    for every multi-token pass (prefill chunks, speculative verification, and `C >= 2` decode).
    Even a single C=1 request can therefore diverge late on near-tied logits between two identical
    runs (observed at generated token 45–59 of a 64–128-token greedy run). The first 32 tokens of
    the PyTorch oracle prompt are stable across all 11 verified modes.
  - **Opt-in quantized profiles (`--kv-dtype int8`, `--lm-head-dtype int8|fp8`) & downstream benchmarks**:
    both opt-in P3 profiles are default-off and verified for FP64 operator bounds, 32/32 PyTorch
    greedy token match, and 4.9K/19.4K needle retrieval; no separate full GPQA/MMLU evaluation was
    run.
