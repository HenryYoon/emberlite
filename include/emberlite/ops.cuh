#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace emberlite {

// =============================================================================
// Core Transformer Building Blocks (sm_86, Qwen3 / Qwen2.5 / Llama layout)
// =============================================================================

// y[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]
void launch_rmsnorm_f32(const float* x, const float* weight, float* y,
                        int dim, float eps = 1e-6f,
                        cudaStream_t stream = nullptr);

// NeoX half-split RoPE in-place on Q[n_heads, head_dim] and K[n_kv_heads, head_dim]
void launch_rope_neox_f32(float* q, float* k,
                          int n_heads, int n_kv_heads, int head_dim,
                          int pos, float freq_base = 1000000.0f,
                          cudaStream_t stream = nullptr);

// out[i] = silu(gate[i]) * up[i]
void launch_swiglu_f32(const float* gate, const float* up, float* out,
                       int n, cudaStream_t stream = nullptr);

// Single-token Grouped-Query Attention decode with online safe softmax:
//   q:       [n_heads, head_dim] (FP32)
//   k_cache: [seq_len, n_kv_heads, head_dim] (FP16)
//   v_cache: [seq_len, n_kv_heads, head_dim] (FP16)
//   out:     [n_heads, head_dim] (FP32)
void launch_gqa_decode_f16kv(const float* q,
                             const half* k_cache,
                             const half* v_cache,
                             float* out,
                             int n_heads, int n_kv_heads,
                             int head_dim, int seq_len,
                             cudaStream_t stream = nullptr);

// CPU reference implementations for numerical parity tests
void rmsnorm_cpu_ref(const float* x, const float* weight, float* y,
                     int dim, float eps = 1e-6f);
void rope_neox_cpu_ref(float* q, float* k,
                       int n_heads, int n_kv_heads, int head_dim,
                       int pos, float freq_base = 1000000.0f);
void swiglu_cpu_ref(const float* gate, const float* up, float* out, int n);
void gqa_decode_cpu_ref(const float* q, const half* k_cache, const half* v_cache,
                        float* out, int n_heads, int n_kv_heads,
                        int head_dim, int seq_len);

}  // namespace emberlite
