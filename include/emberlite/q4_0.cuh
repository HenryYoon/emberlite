#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace emberlite {

constexpr int QK4_0 = 32;
constexpr int QK8_0 = 32;
constexpr int QK8_1 = 32;
constexpr int QK_K = 256;

// Exact GGUF block_q4_0 layout: 18 bytes for 32 weights (2-byte aligned).
struct block_q4_0 {
    half d;
    uint8_t qs[QK4_0 / 2];
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be exactly 18 bytes");

// Exact GGUF block_q4_1 layout: 20 bytes for 32 weights (4-byte aligned).
// dm.x = d (scale), dm.y = m (min). w[i] = d * u4[i] + m.
struct block_q4_1 {
    half2 dm;
    uint8_t qs[QK4_0 / 2];
};
static_assert(sizeof(block_q4_1) == 20, "block_q4_1 must be exactly 20 bytes");

// Exact GGUF block_q5_0 layout: 22 bytes for 32 weights (2-byte aligned).
// w[i] = d * ((u4[i] | (qh_bit[i] << 4)) - 16).
struct block_q5_0 {
    half d;
    uint8_t qh[4];
    uint8_t qs[QK4_0 / 2];
};
static_assert(sizeof(block_q5_0) == 22, "block_q5_0 must be exactly 22 bytes");

// Exact GGUF block_q8_0 layout: 34 bytes for 32 weights (2-byte aligned).
struct block_q8_0 {
    half d;
    int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be exactly 34 bytes");

// Exact GGUF block_q4_K layout: 144 bytes for 256 weights (4-byte aligned).
// dm.x = d (super-block scale), dm.y = dmin (super-block min).
struct block_q4_K {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be exactly 144 bytes");

// Exact GGUF block_q5_K layout: 176 bytes for 256 weights (16-byte aligned).
// dm.x = d (super-block scale), dm.y = dmin (super-block min).
struct block_q5_K {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K must be exactly 176 bytes");

// Exact GGUF block_q6_K layout: 210 bytes for 256 weights (2-byte aligned).
struct block_q6_K {
    uint8_t ql[QK_K / 2];      // quants, lower 4 bits
    uint8_t qh[QK_K / 4];      // quants, upper 2 bits
    int8_t scales[QK_K / 16];  // scales, quantized with 8 bits
    half d;                    // super-block scale
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be exactly 210 bytes");

// Exact GGUF block_iq4_nl layout: 18 bytes for 32 weights (2-byte aligned, non-linear 4-bit).
struct block_iq4_nl {
    half d;
    uint8_t qs[QK4_0 / 2];
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl must be exactly 18 bytes");

// Exact GGUF block_iq2_xs layout: 74 bytes for 256 weights (2-byte aligned, 2.31 bpw).
struct block_iq2_xs {
    half d;
    uint16_t qs[QK_K / 8];      // 32 x uint16 (9-bit grid idx + 7-bit sign idx)
    uint8_t scales[QK_K / 32];  // 8 x uint8 (two 4-bit scales per 32-weight group)
};
static_assert(sizeof(block_iq2_xs) == 74, "block_iq2_xs must be exactly 74 bytes");

// Exact GGUF block_iq3_xxs layout: 98 bytes for 256 weights (2-byte aligned, 3.06 bpw).
struct block_iq3_xxs {
    half d;
    uint8_t qs[3 * QK_K / 8];   // 64 grid indices + 32 bytes (8 x uint32 scales+signs)
};
static_assert(sizeof(block_iq3_xxs) == 98, "block_iq3_xxs must be exactly 98 bytes");

// Exact Q8_1 activation block layout: 36 bytes for 32 activations (4-byte aligned).
// ds.x = scale (d), ds.y = d * sum(qs) for O(1) Q4_0 zero-point (-8) correction.
struct block_q8_1 {
    half2 ds;
    int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be exactly 36 bytes");

// Host reference helpers
void quantize_row_q4_0_ref(const float* src, block_q4_0* dst, int k);
void dequant_row_q4_0_to_fp16_ref(const block_q4_0* src, half* dst, int k);
void gemv_q4_0_cpu_ref(const block_q4_0* W, const float* x, float* y, int M, int K);

// GPU GEMV launchers (y[M] = W[M, K] * x[K])
void launch_gemv_fp16_naive(const half* W, const float* x, float* y,
                            int M, int K, cudaStream_t stream = nullptr);

void launch_gemv_fp16_warp_f32(const half* W, const float* x, float* y,
                               int M, int K, cudaStream_t stream = nullptr);

void launch_gemv_f32_warp(const float* W, const float* x, float* y,
                          int M, int K, cudaStream_t stream = nullptr);

void launch_gemv_q4_0_warp_f32(const block_q4_0* W, const float* x, float* y,
                               int M, int K, cudaStream_t stream = nullptr);

void launch_quantize_x_q8_1(const float* x, block_q8_1* x_q8,
                            int K, cudaStream_t stream = nullptr);

void launch_gemv_q4_0_q8_1_dp4a(const block_q4_0* W, const block_q8_1* x_q8,
                                float* y, int M, int K,
                                cudaStream_t stream = nullptr);

void launch_gemv_q8_0_q8_1_dp4a(const block_q8_0* W, const block_q8_1* x_q8,
                                float* y, int M, int K,
                                cudaStream_t stream = nullptr);

void launch_gemv_q4_k_q8_1_dp4a(const block_q4_K* W, const block_q8_1* x_q8,
                                float* y, int M, int K,
                                cudaStream_t stream = nullptr);

void launch_gemv_q5_k_q8_1_dp4a(const block_q5_K* W, const block_q8_1* x_q8,
                                float* y, int M, int K,
                                cudaStream_t stream = nullptr);

void launch_gemv_q5_0_q8_1_dp4a(const block_q5_0* W, const block_q8_1* x_q8,
                                float* y, int M, int K,
                                cudaStream_t stream = nullptr);

void launch_gemv_iq4_nl_q8_1_dp4a(const block_iq4_nl* W, const block_q8_1* x_q8,
                                  float* y, int M, int K,
                                  cudaStream_t stream = nullptr);

void launch_gemv_iq2_xs_q8_1_dp4a(const block_iq2_xs* W, const block_q8_1* x_q8,
                                  float* y, int M, int K,
                                  cudaStream_t stream = nullptr);

void launch_gemv_iq3_xxs_q8_1_dp4a(const block_iq3_xxs* W, const block_q8_1* x_q8,
                                   float* y, int M, int K,
                                   cudaStream_t stream = nullptr);

void gemv_q4_k_cpu_ref(const block_q4_K* W, const float* x, float* y, int M, int K);
void gemv_q5_k_cpu_ref(const block_q5_K* W, const float* x, float* y, int M, int K);
void gemv_q5_0_cpu_ref(const block_q5_0* W, const float* x, float* y, int M, int K);
void gemv_iq4_nl_cpu_ref(const block_iq4_nl* W, const float* x, float* y, int M, int K);
void gemv_iq2_xs_cpu_ref(const block_iq2_xs* W, const float* x, float* y, int M, int K);
void gemv_iq3_xxs_cpu_ref(const block_iq3_xxs* W, const float* x, float* y, int M, int K);

void launch_gemv_q6_k_warp_f32(const block_q6_K* W, const float* x, float* y,
                               int M, int K, cudaStream_t stream = nullptr);

// Dispatches GEMV by GGUF tensor type (Q4_0, Q8_0, Q6_K, F16, F32).
// Returns false if type is unsupported.
bool launch_gemv_dispatch(const void* W, uint32_t ggml_type,
                          const float* x, block_q8_1* x_q8_scratch,
                          float* y, int M, int K,
                          cudaStream_t stream = nullptr);

// Zero-sync 3D packed MoE Expert GEMV: runs all `top_k` selected experts in a
// single 2D grid launch using GPU-side indirect indexing (`d_expert_ids[slot]`).
//   x_stride == 0 : shared input x[K] for all experts (ffn_gate_exps, ffn_up_exps)
//   x_stride == K : per-expert input x[slot * K] (ffn_down_exps)
//   output y      : [top_k, M]
bool launch_moe_gemv_dispatch(const void* W_exps, uint32_t ggml_type,
                              size_t expert_stride_bytes,
                              const int* d_expert_ids, int top_k,
                              const float* x, int x_stride,
                              block_q8_1* x_q8_scratch,
                              float* y, int M, int K,
                              cudaStream_t stream = nullptr);

// Phase 5: Batched multi-token GEMM (B <= 8) reading each weight block ONCE from VRAM
// for lossless speculative decoding verification & fast batched prefill.
//   X: [B, K], Y: [B, M]
bool launch_gemm_batch_dispatch(const void* W, uint32_t ggml_type,
                                const float* X, block_q8_1* X_q8_scratch,
                                float* Y, int B, int M, int K,
                                cudaStream_t stream = nullptr);

}  // namespace emberlite
