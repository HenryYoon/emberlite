# emberlite

A minimal, zero-dependency **C++20 / CUDA (`sm_86`)** local LLM inference engine designed for learning and saturating consumer Ampere GPU hardware (NVIDIA GeForce RTX 3060 12 GB).

> Goal: Reach **80%+ of theoretical VRAM bandwidth (360 GB/s)** with fused quantized kernels, CUDA Graph replay, elastic KV caching, and speculative decoding—targeting **Qwen3 / Qwen2.5-Coder 14B (`Q4_K`)** at 64K–128K context inside 12 GB VRAM.

---

## Verified Benchmarks — RTX 3060 12 GB (`sm_86`, CUDA 12.9, WSL2)

Measured with `emberlite_bench` (`28 SMs`, `2.2 MiB L2`, theoretical peak **`360.0 GB/s`**):

### Numerical Verification (vs. Exact CPU Reference, `512 × 2048`)
- `FP16 Naive (1 thread/row)`: `max_abs_err=0.00138`, `cosine_sim=1.0000000` — **PASS**
- `Q4_0 Fused Warp (FP32 FMA)`: `max_abs_err=0.00000`, `cosine_sim=1.0000000` — **PASS**
- `Q4_0 Fused Ampere __dp4a`: `max_abs_err=0.04392`, `cosine_sim=0.9999860` — **PASS**

### Qwen3-14B Matrix Shapes (`M × K`)

| Shape | Kernel | Time (us) | BW (GB/s) | % Peak | Cos Sim |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Attn QKV/O (5120×5120)` | FP16 Naive (1 thread/row) | 803.4 | 65.3 | 18.1% | 1.000000 |
| `Attn QKV/O (5120×5120)` | Q4_0 Fused Warp (FP32 FMA) | 524.1 | 28.2 | 7.8% | 1.000000 |
| `Attn QKV/O (5120×5120)` | Q4_0 Fused Ampere `__dp4a` | 51.0 | 289.6 | 80.4% | 0.999994 |
| `Attn QKV/O (5120×5120)` | **Q4_0 `__dp4a` + CUDA Graph** | **47.7** | **309.9** | **86.1%** | 0.999994 |
| `FFN Gate/Up (13824×5120)` | FP16 Naive (1 thread/row) | 1523.2 | 93.0 | 25.8% | 1.000000 |
| `FFN Gate/Up (13824×5120)` | Q4_0 Fused Warp (FP32 FMA) | 1381.1 | 28.9 | 8.0% | 1.000000 |
| `FFN Gate/Up (13824×5120)` | Q4_0 Fused Ampere `__dp4a` | 125.5 | 317.7 | 88.2% | 0.999994 |
| `FFN Gate/Up (13824×5120)` | **Q4_0 `__dp4a` + CUDA Graph** | **122.3** | **326.1** | **90.6%** | 0.999994 |
| `FFN Down (5120×13824)` | FP16 Naive (1 thread/row) | 1953.3 | 72.5 | 20.1% | 1.000000 |
| `FFN Down (5120×13824)` | Q4_0 Fused Warp (FP32 FMA) | 1385.8 | 28.8 | 8.0% | 1.000000 |
| `FFN Down (5120×13824)` | Q4_0 Fused Ampere `__dp4a` | 129.8 | 307.0 | 85.3% | 0.999991 |
| `FFN Down (5120×13824)` | **Q4_0 `__dp4a` + CUDA Graph** | **126.5** | **315.0** | **87.5%** | 0.999991 |

### Key Implementation Highlights
- **Unaligned 18-byte `block_q4_0` safety:** `sizeof(block_q4_0) == 18` is only 2-byte aligned. Odd blocks are loaded via `uint16_t` pairs packed into `uint32_t` registers (`load_u32_unaligned2`) to prevent `CUDA misaligned address` faults on `sm_86`.
- **O(1) zero-point correction:** Activation vector `x` is quantized to 4-byte-aligned `block_q8_1` (`ds.x = d`, `ds.y = d * sum(q)`), letting the `Q4_0` `-8` offset apply algebraically once per 32-element block instead of per byte.
- **CUDA Graph capture:** Capturing 10 kernel launches into a `cudaGraphExec_t` cuts launch overhead and lifts effective bandwidth from `88.2%` → **`90.6%`** on `13824×5120`.
- **Zero-dependency GGUF v2/v3 parser (4 MiB buffered I/O):** Verified against a real **26.21 GiB** `NemoChonk-Nano-95B` GGUF v3 file (63 KV, 1,048 tensors, `26.191 GiB` tensor payload) in **`243.7 ms`** over WSL2 9P (**643× faster** than unbuffered `ifstream` reads).

### Phase 1 Core Transformer Ops (`emberlite_test_ops`, `sm_86`)

| Op (Qwen3-14B Shape) | Time (us) | Max Abs Err | Cosine Sim | Status |
| :--- | ---: | ---: | ---: | :---: |
| `RMSNorm (dim=5120)` | 12.1 | `0.000000` | `1.0000000` | PASS |
| `RoPE NeoX (40Q/8KV, d=128, pos=4096, FP64 phase)` | 18.3 | `0.000000` | `1.0000000` | PASS |
| `SwiGLU Fused (n=13824)` | 11.0 | `0.000000` | `1.0000000` | PASS |
| `GQA Decode FP16 KV (seq=1024, online softmax)` | 272.3 | `0.000000` | `1.0000000` | PASS |
| `MoE Router Softmax + Top-K (64E / top-8)` | 12.6 | `0.000000` | `ids=EXACT` | PASS |
| `Q4_K × Q8_1 __dp4a GEMV (4096×4096)` | 46.6 (`203.1 GB/s`) | — | `0.999993` | PASS |
| `Q5_K × Q8_1 __dp4a GEMV (4096×4096)` | 53.6 (`215.7 GB/s`) | — | `0.999999` | PASS |
| `Q5_0 × Q8_1 __dp4a GEMV (2816×704, 2B-aligned)` | 23.1 | — | `0.999986` | PASS |
| `IQ4_NL × Q8_1 __dp4a GEMV (2816×704, __ldg LUT)` | 24.8 | — | `0.999986` | PASS |
| `IQ2_XS × Q8_1 __dp4a GEMV (1408×2816, sub32 + __ldg)` | 22.0 | — | `0.999985` | PASS |
| `IQ3_XXS × Q8_1 __dp4a GEMV (1408×2816, sub32 + __ldg)` | 23.1 | — | `0.999985` | PASS |

*(Baseline single-block-per-head GQA hits `15.8 GB/s` at `seq=8192` — establishing the exact baseline to beat with split-K FlashDecoding in Phase 3.)*

### Phase 1b–4 End-to-End Dense & MoE LLM Inference (`emberlite_run`, `sm_86`)

| Model | Arch / Quant | Active / Total | Memory Layout | Prefill | Decode |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `Qwen2.5-Coder-1.5B` *(Eager)* | `qwen2` Dense (`Q4_0`+`Q6_K`) | 1.5B / 1.5B | `1011 MiB` VRAM + `56.0 MiB` FP16 KV | `62.46 tok/s` | `61.60 tok/s` |
| **`Qwen2.5-Coder-1.5B` (Graph + Q8 KV)** | `qwen2` Dense (`CUDA Graph` + `Q8 KV`) | 1.5B / 1.5B | `1011 MiB` VRAM + **`28.4 MiB` Q8 KV** | **`103.85 tok/s`** | **`197.01 tok/s` (3.20×)** |
| `OLMoE-1B-7B` *(Eager)* | `olmoe` MoE 64E/top-8 (`Q4_0`+`Q4_1`+`Q6_K`) | 1.3B / 6.9B | `3760 MiB` VRAM + `256.0 MiB` FP16 KV | `54.35 tok/s` | `110.85 tok/s` |
| **`OLMoE-1B-7B` (Graph + Q8 KV)** | `olmoe` MoE 64E/top-8 (`CUDA Graph` + `Q8 KV`) | **1.3B / 6.9B** | `3760 MiB` VRAM + **`130.0 MiB` Q8 KV** | **`87.19 tok/s`** | **`275.06 tok/s` (2.48×)** |
| `Qwen3-30B-A3B` *(No LRU)* | `qwen3moe` MoE 128E/top-8 (`Q4_K`+`Q5_K`+`Q6_K`) | 3.0B / 30B | `9514 MiB` VRAM + `7128 MiB` Pinned RAM (22/48L) | `9.02 tok/s` | `9.39 tok/s` |
| **`Qwen3-30B-A3B` (+ GPU LRU Cache)** | `qwen3moe` MoE 128E/top-8 (`3860 MiB` LRU = `1525` slots, **`84.7%` hit**) | **3.0B / 30B** | `5626 + 3860 MiB` VRAM + `11016 MiB` Pinned RAM (34/48L) | **`16.84 tok/s`** | **`24.29 tok/s` (2.59×)** |
| `Gemma-4-26B-A4B-It` *(UD-Q4_K_S + LRU + Q8 KV)* | `gemma4` MoE 128E/top-8 (`Q4_K`+`Q5_0`+`Q8_0`, **`85.8%` hit**) | 4.0B / 26B | `5968 + 2928 MiB` VRAM + `9741 MiB` Pinned RAM (22/30L) + `443 MiB` Q8 KV (4K) | `15.23 tok/s` | `25.95 tok/s` |
| **`Gemma-4-26B-A4B-It` (UD-Q2_K_XL, 100% VRAM + Graph)** | `gemma4` MoE 128E/top-8 (`IQ2_XS`+`IQ3_XXS`+`IQ4_NL`+`Q5_K`+`Q6_K`, **SWA Ring + CUDA Graph**) | **4.0B / 26B** | **`10043 MiB` VRAM + `0 MiB` RAM (0/30L offloaded!) + `261 MiB` Q8 KV (16K)** | **`25.98 tok/s`** | **`60.38 tok/s` (2.33×)** |

- **Zero-sync GPU MoE execution:** Router softmax + top-K runs on-GPU (`32.6 us`), followed by 2D-grid indirect-indexed expert GEMV (`grid = (row_blocks, top_k)`) over 3D-packed `*_exps` GGUF tensors — **zero CPU-GPU syncs per layer**, ready for CUDA Graph capture.
- **Broad MoE compatibility:** Supports 3D packed `ffn_{gate,up,down}_exps`, optional shared experts (`*_shexp` + sigmoid gate), optional QK-Norm (auto-detecting full-dim `OLMoE` vs per-head `Qwen3`/`Qwen3-MoE`), and both `NeoX` and `Norm` RoPE layouts.

### Pinned-RAM MoE Expert Offload (`OLMoE-1B-7B`, RTX 3060 12 GB + PCIe 3.0 x16)

Automatic `--vram-budget-mb` spilling keeps Attention, Router, Shared Experts, KV cache, and as many MoE layers as fit in VRAM, while spilling remaining 3D `*_exps` tensors into page-locked Pinned Host RAM (`cudaHostAlloc`) and DMA-streaming **only the `top_k` selected experts** into a tiny VRAM staging buffer:

| Mode | VRAM Weights | Pinned RAM | Offloaded Layers | Decode (`64 tok`) | Output Parity |
| :--- | ---: | ---: | :---: | ---: | :---: |
| Full VRAM (`--vram-budget-mb 0`) | `3,760.4 MiB` | `0.0 MiB` | `0 / 16` | **`127.68 tok/s`** | Reference |
| 50% Hybrid (`--vram-budget-mb 2400`) | `2,032.4 MiB` | `1,728.0 MiB` | `8 / 16` | **`21.16 tok/s`** | **100% Exact** |
| 100% Expert Offload (`--vram-budget-mb 700`) | **`288.4 MiB`** | `3,472.0 MiB` | `16 / 16` | **`11.85 tok/s`** | **100% Exact** |

---

## Build & Run (WSL2 `Ubuntu-22.04`)

Build artifacts are persisted in `~/.cache/emberlite-build` (WSL2 ext4) instead of `/mnt/d` (HDD) for fast incremental builds:

```bash
bash /mnt/d/coding/emberlite/scripts/build_wsl.sh

# Run numerical checks + RTX 3060 GEMV bandwidth benchmark
~/.cache/emberlite-build/emberlite_bench

# Run Phase 1 Transformer ops parity & microbenchmark
~/.cache/emberlite-build/emberlite_test_ops

# Inspect any GGUF v2/v3 model header
~/.cache/emberlite-build/emberlite_inspect /path/to/model.gguf

# Run end-to-end text generation or OpenAI-compatible server (port 19125)
python scripts/run_chat.py --prompt "Write a concise Python quicksort function."
python scripts/run_chat.py --serve --host 127.0.0.1 --port 19125
```

---

## Roadmap

- [x] **Phase 0 (Foundation):** `sm_86` CUDA 12.9 toolchain, GGUF v2/v3 header parser, fused `Q4_0 × Q8_1 __dp4a` GEMV hitting **90.6% peak VRAM bandwidth**
- [x] **Phase 1a (Buffered GGUF + Core Ops):** 4 MiB buffered GGUF parser (`643×` speedup) + verified `RMSNorm`, FP64-phase `RoPE NeoX`, `SwiGLU`, and online-softmax `GQA Decode` (`max_err=0.000000`)
- [x] **Phase 1b (End-to-End Dense Inference):** `TransformerModel` GGUF loader (`Q4_0`/`Q4_1`/`Q8_0`/`Q6_K`/`F16`/`F32` dispatch, optional QKV biases, tied/untied LM head) + `emberlite_run` + OpenAI HTTP bridge — **`81.66 tok/s`** eager decode on `Qwen2.5-Coder-1.5B Q4_0`
- [x] **Phase 1c (Zero-Sync MoE + Pinned-RAM Expert Offload):** GPU top-K router, 2D-grid indirect-indexed 3D-packed `*_exps` `__dp4a` GEMV, QK-Norm, optional shared experts, and automatic `--vram-budget-mb` Pinned-RAM expert DMA staging — **`127.68 tok/s`** (full VRAM) / **`21.16 tok/s`** (50% offload) / **`11.85 tok/s`** (100% expert offload, only `288 MiB` weight VRAM, 100% bit-exact) on `OLMoE-1B-7B`
- [x] **Phase 2a (`Q4_K` / `Q5_K` `__dp4a` + Global GPU LRU Expert Cache):** Fused `Q4_K` (`203.1 GB/s`) & `Q5_K` (`215.7 GB/s`) Dense/MoE kernels + O(1) Global GPU VRAM LRU Expert Cache (`84.7%` cold-start hit rate) — lifts **`Qwen3-30B-A3B` (`Q4_K_S`, 16.25 GiB)** on RTX 3060 12 GB from `9.39` → **`24.29 tok/s` (2.59× speedup, 100% bit-exact)**
- [ ] **Phase 2b:** Sub-block parallel `Q4_K`/`Q6_K` `__dp4a` tuning (targeting 85%+ peak BW) + wide INT8 prefill GEMM
- [x] **Phase 3 (Full-Layer Decode CUDA Graph Capture):** Device-pointer step kernels (`d_step_params`) capturing the entire Transformer + LM head + argmax into a single `cudaGraphExec_t` — lifts `Qwen2.5-1.5B` to **`187.24 tok/s`** (3.04×) and `OLMoE-1B-7B` (6.9B MoE) to **`260.66 tok/s`** (2.35×), 100% bit-exact
- [x] **Phase 4 (INT8 KV Cache Quantization `--kv-q8`):** Per-head symmetric INT8 KV cache cutting KV VRAM by **~49.2%** (2× longer context) while composing with CUDA Graph — **`197.01 tok/s`** (`Qwen2.5-1.5B`, `28.4 MiB` KV) and **`275.06 tok/s`** (`OLMoE-6.9B`, `130.0 MiB` KV)
- [x] **Phase 5 (Lossless Speculative Decoding):** Batched single-weight-read multi-token verification (`forward_verify_batch` + CUDA Graph capture) supporting both Draft-Model (`--draft-model`) and Zero-VRAM N-gram (`--spec-ngram`) speculation — verified **100% bit-exact** against greedy decode with **`91.4%` (201/220) acceptance rate** on `Qwen2.5-Coder 0.5B → 1.5B` (`K=4`)
- [x] **Phase 6 (Gemma 4 Frontier MoE Architecture):** Full native support for **`Gemma-4-26B-A4B-It`** (`Q5_0` `__dp4a`, dual `head_dim 256/512`, `K=V` shared global attention + weightless V-RMSNorm, `Sliding Window 1024`, `GeGLU`, `Proportional RoPE`, 4-norm parallel Dense+MoE, fused `ffn_gate_up_exps` + GPU LRU Cache) — **`25.95 tok/s`** (`85.8%` cold-start LRU hit rate) inside RTX 3060 12 GB!
- [x] **Phase 7 (`IQ2_XS` / `IQ3_XXS` / `IQ4_NL` Mixed 2–3 Bit + SWA Ring Buffer + Gemma 4 CUDA Graph):** Sub-block parallel `__dp4a` IQ kernels with `__ldg` L1-cached LUTs (`4.22×` faster than `__constant__`), fixed-size SWA Ring Buffer (`100.8 MiB` constant across all 25 SWA layers even at 32K–64K context), `Q5_K` embedding lookup, and full-layer Gemma 4 CUDA Graph capture — runs **`Gemma-4-26B-A4B-It-UD-Q2_K_XL` (`9.82 GiB`) 100% inside RTX 3060 12 GB VRAM (0% PCIe offload)** at **`60.38 tok/s`** (`2.33×` over `UD-Q4_K_S`) with **16K–32K context**!
