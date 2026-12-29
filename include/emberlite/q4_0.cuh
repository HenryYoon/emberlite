#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace emberlite {

constexpr int QK4_0 = 32;
constexpr int QK8_1 = 32;

// Exact GGUF block_q4_0 layout: 18 bytes for 32 weights.
// NOTE: sizeof(block_q4_0) == 18 (2-byte aligned, NOT 4-byte aligned!).
// Never cast qs to uint32_t* directly in CUDA kernels on sm_86; load uint16_t pairs.
struct block_q4_0 {
    half d;
    uint8_t qs[QK4_0 / 2];
};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be exactly 18 bytes");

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

// GPU GEMV launchers (y[M] = W[M, K] * x[K], K must be a multiple of 32)
void launch_gemv_fp16_naive(const half* W, const float* x, float* y,
                            int M, int K, cudaStream_t stream = nullptr);

void launch_gemv_q4_0_warp_f32(const block_q4_0* W, const float* x, float* y,
                               int M, int K, cudaStream_t stream = nullptr);

void launch_quantize_x_q8_1(const float* x, block_q8_1* x_q8,
                            int K, cudaStream_t stream = nullptr);

void launch_gemv_q4_0_q8_1_dp4a(const block_q4_0* W, const block_q8_1* x_q8,
                                float* y, int M, int K,
                                cudaStream_t stream = nullptr);

}  // namespace emberlite
