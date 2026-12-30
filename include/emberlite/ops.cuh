#pragma once

#include <cstdint>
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

// Standard Llama/OLMoE/Mixtral interleaved RoPE in-place on Q and K
void launch_rope_norm_f32(float* q, float* k,
                          int n_heads, int n_kv_heads, int head_dim,
                          int pos, float freq_base = 10000.0f,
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

// In-place elementwise add: dst[i] += src[i] (residual & QKV bias)
void launch_add_f32(float* dst, const float* src, int n,
                    cudaStream_t stream = nullptr);

// Copy FP32 K, V of current token into FP16 KV cache at position `pos`
void launch_kv_cache_write_f16(const float* k, const float* v,
                               half* k_cache, half* v_cache,
                               int n_kv_heads, int head_dim, int pos,
                               cudaStream_t stream = nullptr);

// Dequantize single token embedding row (supports F32, F16, Q4_0, Q8_0, Q6_K)
bool launch_embed_lookup(const void* embd_dev, uint32_t ggml_type,
                         int token_id, int hidden_dim, float* out,
                         cudaStream_t stream = nullptr);

// Fast GPU argmax over logits[vocab_size] -> *out_id (device int)
void launch_argmax_f32(const float* logits, int vocab_size, int* out_id,
                       cudaStream_t stream = nullptr);

// Per-head in-place RMSNorm for QK-Norm (Qwen3 / Qwen3-MoE):
//   x: [n_heads, head_dim], weight: [head_dim]
void launch_rmsnorm_heads_f32(float* x, const float* weight,
                              int n_heads, int head_dim, float eps = 1e-6f,
                              cudaStream_t stream = nullptr);

// MoE router: softmax over logits[n_experts] + top_k selection (+ optional renorm)
void launch_moe_router_topk_f32(const float* logits, int n_experts, int top_k,
                                bool norm_weights,
                                int* out_ids, float* out_weights,
                                cudaStream_t stream = nullptr);

// MoE weighted reduction + residual add:
//   dst[i] += sum_{k=0}^{top_k-1} weights[k] * expert_outs[k * hidden_dim + i]
void launch_moe_weighted_accum_f32(float* dst,
                                   const float* expert_outs,
                                   const float* weights,
                                   int top_k, int hidden_dim,
                                   cudaStream_t stream = nullptr);

// Optional shared-expert sigmoid gate (Qwen2-MoE):
//   dst[i] += sigmoid(dot(xb, gate_w)) * shexp_out[i]
void launch_sigmoid_gate_add_f32(float* dst, const float* shexp_out,
                                 const float* xb, const float* gate_w,
                                 int hidden_dim, cudaStream_t stream = nullptr);

// Device-pointer step variants for CUDA Graph capture (no host-side scalar baking):
//   d_step[0] = token_id, d_step[1] = pos (seq_len = pos + 1)
bool launch_embed_lookup_dev(const void* embd_dev, uint32_t ggml_type,
                             const int* d_token_id, int hidden_dim, float* out,
                             cudaStream_t stream = nullptr);
void launch_rope_neox_f32_dev(float* q, float* k,
                              int n_heads, int n_kv_heads, int head_dim,
                              const int* d_pos, float freq_base = 1000000.0f,
                              cudaStream_t stream = nullptr);
void launch_rope_norm_f32_dev(float* q, float* k,
                              int n_heads, int n_kv_heads, int head_dim,
                              const int* d_pos, float freq_base = 10000.0f,
                              cudaStream_t stream = nullptr);
void launch_kv_cache_write_f16_dev(const float* k, const float* v,
                                   half* k_cache, half* v_cache,
                                   int n_kv_heads, int head_dim, const int* d_pos,
                                   cudaStream_t stream = nullptr, int kv_cap = 0);
void launch_gqa_decode_f16kv_dev(const float* q,
                                 const half* k_cache,
                                 const half* v_cache,
                                 float* out,
                                 int n_heads, int n_kv_heads,
                                 int head_dim, const int* d_pos,
                                 cudaStream_t stream = nullptr);

// Phase 4: Per-head symmetric INT8 KV cache quantization (~50% KV VRAM, 2x context)
void launch_kv_cache_write_q8(const float* k, const float* v,
                              int8_t* k_cache, half* k_scale,
                              int8_t* v_cache, half* v_scale,
                              int n_kv_heads, int head_dim, int pos,
                              cudaStream_t stream = nullptr);
void launch_kv_cache_write_q8_dev(const float* k, const float* v,
                                  int8_t* k_cache, half* k_scale,
                                  int8_t* v_cache, half* v_scale,
                                  int n_kv_heads, int head_dim, const int* d_pos,
                                  cudaStream_t stream = nullptr, int kv_cap = 0);
void launch_gqa_decode_q8kv(const float* q,
                            const int8_t* k_cache, const half* k_scale,
                            const int8_t* v_cache, const half* v_scale,
                            float* out,
                            int n_heads, int n_kv_heads,
                            int head_dim, int seq_len,
                            cudaStream_t stream = nullptr);
void launch_gqa_decode_q8kv_dev(const float* q,
                                const int8_t* k_cache, const half* k_scale,
                                const int8_t* v_cache, const half* v_scale,
                                float* out,
                                int n_heads, int n_kv_heads,
                                int head_dim, const int* d_pos,
                                cudaStream_t stream = nullptr);

// Phase 5: Batched multi-token Transformer ops (B <= 8) for speculative verification
void launch_rmsnorm_f32_batch(const float* x, const float* weight, float* y,
                              int B, int dim, float eps = 1e-6f,
                              cudaStream_t stream = nullptr);
void launch_add_bias_batch_f32(float* dst, const float* bias, int B, int dim,
                               cudaStream_t stream = nullptr);
void launch_argmax_f32_batch(const float* logits, int B, int vocab_size, int* out_ids,
                             cudaStream_t stream = nullptr);

// Gemma 4 specialized ops:
//   - In-place scalar scale (host float or 1-element device float*)
//   - Weightless per-head RMSNorm (Vcur) & scaled RMSNorm (Gemma 4 router input)
//   - GeGLU (gelu_tanh(gate) * up) + packed [top_k, 2*M] GeGLU for fused gate_up_exps
//   - NeoX RoPE with explicit per-frequency divisors (proportional RoPE)
//   - GQA Decode supporting head_dim in {64, 128, 256, 512}, sliding window start_t, custom attn_scale
//   - Router top-k with per-expert output scale (ffn_down_exps.scale)
void launch_scale_f32(float* x, float scale, int n, cudaStream_t stream = nullptr);
void launch_scale_dev_f32(float* x, const float* d_scale, int n, cudaStream_t stream = nullptr);
void launch_rmsnorm_noweight_heads_f32(float* x, int n_heads, int head_dim, float eps = 1e-6f,
                                       cudaStream_t stream = nullptr);
void launch_rmsnorm_scaled_f32(const float* x, const float* weight, float scale, float* y,
                               int dim, float eps = 1e-6f, cudaStream_t stream = nullptr);
void launch_geglu_f32(const float* gate, const float* up, float* out, int n,
                      cudaStream_t stream = nullptr);
void launch_geglu_packed_f32(const float* gate_up, float* out, int top_k, int moe_ffn_dim,
                             cudaStream_t stream = nullptr);
void launch_rope_neox_freqs_f32(float* q, float* k,
                                int n_heads, int n_kv_heads, int head_dim,
                                int pos, float freq_base, const float* d_rope_freqs,
                                cudaStream_t stream = nullptr);
void launch_rope_neox_freqs_f32_dev(float* q, float* k,
                                    int n_heads, int n_kv_heads, int head_dim,
                                    const int* d_pos, float freq_base, const float* d_rope_freqs,
                                    cudaStream_t stream = nullptr);
void launch_gqa_decode_f16kv_ex(const float* q, const half* k_cache, const half* v_cache,
                                float* out, int n_heads, int n_kv_heads, int head_dim,
                                int start_t, int seq_len, float attn_scale,
                                int kv_cap = 0, cudaStream_t stream = nullptr);
void launch_gqa_decode_f16kv_ex_dev(const float* q, const half* k_cache, const half* v_cache,
                                    float* out, int n_heads, int n_kv_heads, int head_dim,
                                    const int* d_pos, int sliding_window, float attn_scale,
                                    int kv_cap = 0, cudaStream_t stream = nullptr);
void launch_gqa_decode_q8kv_ex(const float* q,
                               const int8_t* k_cache, const half* k_scale,
                               const int8_t* v_cache, const half* v_scale,
                               float* out, int n_heads, int n_kv_heads, int head_dim,
                               int start_t, int seq_len, float attn_scale,
                               int kv_cap = 0, cudaStream_t stream = nullptr);
void launch_gqa_decode_q8kv_ex_dev(const float* q,
                                   const int8_t* k_cache, const half* k_scale,
                                   const int8_t* v_cache, const half* v_scale,
                                   float* out, int n_heads, int n_kv_heads, int head_dim,
                                   const int* d_pos, int sliding_window, float attn_scale,
                                   int kv_cap = 0, cudaStream_t stream = nullptr);
void launch_moe_router_topk_scaled_f32(const float* logits, int n_experts, int top_k,
                                       bool norm_weights, const float* expert_scales,
                                       int* out_ids, float* out_weights,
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
void moe_router_topk_cpu_ref(const float* logits, int n_experts, int top_k,
                             bool norm_weights, int* out_ids, float* out_weights);

}  // namespace emberlite
