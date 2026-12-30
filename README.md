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

*(Baseline single-block-per-head GQA hits `15.8 GB/s` at `seq=8192` — establishing the exact baseline to beat with split-K FlashDecoding in Phase 3.)*

### Phase 1b End-to-End LLM Inference (`emberlite_run`, `sm_86`)

Verified on real `Qwen2.5-Coder-1.5B-Instruct` (`qwen2.5-coder-1.5b-instruct-q4_0.gguf`, 28L, `H=1536`, `F=8960`, `12Q/2KV`, `d=128`, `V=151936`, `Q4_0` weights + `Q6_K` LM head + `F32` norms/QKV biases):

| Metric | Value (RTX 3060 12 GB, Eager Launch) |
| :--- | ---: |
| Model Load (GGUF → VRAM) | `6.7 s` (`1011.2 MiB` weights + `56.0 MiB` FP16 KV @ 2048 ctx) |
| Prefill (`35 tok`) | **`46.75 tok/s`** (`748.7 ms`) |
| Autoregressive Decode (`128 tok`) | **`81.66 tok/s`** (`1555.2 ms`, uncaptured eager kernels) |
| Output Quality | Coherent Python `quicksort` with docstring on first run |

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
- [x] **Phase 1b (End-to-End Inference):** `TransformerModel` GGUF loader (`Q4_0`/`Q8_0`/`Q6_K`/`F16`/`F32` dispatch, optional QKV biases, tied/untied LM head) + `emberlite_run` + OpenAI HTTP bridge — **`81.66 tok/s`** eager decode on `Qwen2.5-Coder-1.5B Q4_0`
- [ ] **Phase 2:** Fused `Q4_K` / `Q6_K` `__dp4a` GEMV + wide INT8 prefill GEMM
- [ ] **Phase 3:** Full-layer decode **CUDA Graph** capture + FlashDecoding
- [ ] **Phase 4:** Elastic KV cache (`cuMemMap` 2 MiB granules) + Q4 KV quantization + Pinned RAM embeddings
- [ ] **Phase 5:** Speculative decoding (multi-token lossless graph verification) + native C++ HTTP server
