#include "emberlite/ops.cuh"
#include "emberlite/q4_0.cuh"

#include <cmath>
#include <cfloat>
#include <vector>

namespace emberlite {

// =============================================================================
// Device helpers
// =============================================================================

__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    const int n_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < n_warps) ? smem[lane] : 0.0f;
    if (wid == 0) val = warp_sum(val);
    return val;
}

// =============================================================================
// 1. RMSNorm (vectorized float4 when dim % 4 == 0)
// =============================================================================

__global__ void rmsnorm_f32_kernel(const float* __restrict__ x,
                                   const float* __restrict__ w,
                                   float* __restrict__ y,
                                   int dim, float eps) {
    float ss = 0.0f;
    const int n4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    for (int i = (n4 << 2) + threadIdx.x; i < dim; i += blockDim.x) {
        const float v = x[i];
        ss = fmaf(v, v, ss);
    }

    const float total_ss = block_reduce_sum(ss);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        inv_rms = rsqrtf(total_ss / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float scale = inv_rms;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = reinterpret_cast<float4*>(y);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 vx = x4[i];
        const float4 vw = w4[i];
        y4[i] = make_float4(vx.x * scale * vw.x,
                            vx.y * scale * vw.y,
                            vx.z * scale * vw.z,
                            vx.w * scale * vw.w);
    }
    for (int i = (n4 << 2) + threadIdx.x; i < dim; i += blockDim.x) {
        y[i] = x[i] * scale * w[i];
    }
}

void launch_rmsnorm_f32(const float* x, const float* weight, float* y,
                        int dim, float eps, cudaStream_t stream) {
    constexpr int kThreads = 256;
    rmsnorm_f32_kernel<<<1, kThreads, 0, stream>>>(x, weight, y, dim, eps);
}

// =============================================================================
// 2. NeoX Half-Split RoPE (Qwen3 / Qwen2.5 / Llama)
// =============================================================================

__global__ void rope_neox_f32_kernel(float* __restrict__ q,
                                     float* __restrict__ k,
                                     int n_heads, int n_kv_heads,
                                     int head_dim, int pos, float freq_base) {
    const int head = blockIdx.x;
    const int half_dim = head_dim >> 1;
    const int i = threadIdx.x;
    if (i >= half_dim) return;

    // Compute RoPE phase in FP64 so long contexts (pos >= 4K..128K) avoid
    // --use_fast_math FP32 powf/sincosf phase drift.
    const double inv_freq = pow(static_cast<double>(freq_base),
                                -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
    const double angle = static_cast<double>(pos) * inv_freq;
    double sd, cd;
    sincos(angle, &sd, &cd);
    const float s = static_cast<float>(sd);
    const float c = static_cast<float>(cd);

    if (head < n_heads) {
        float* qh = q + static_cast<size_t>(head) * head_dim;
        const float q0 = qh[i];
        const float q1 = qh[i + half_dim];
        qh[i] = q0 * c - q1 * s;
        qh[i + half_dim] = q0 * s + q1 * c;
    } else {
        const int kv_h = head - n_heads;
        if (kv_h < n_kv_heads) {
            float* kh = k + static_cast<size_t>(kv_h) * head_dim;
            const float k0 = kh[i];
            const float k1 = kh[i + half_dim];
            kh[i] = k0 * c - k1 * s;
            kh[i + half_dim] = k0 * s + k1 * c;
        }
    }
}

void launch_rope_neox_f32(float* q, float* k,
                          int n_heads, int n_kv_heads, int head_dim,
                          int pos, float freq_base, cudaStream_t stream) {
    const int total_heads = n_heads + n_kv_heads;
    const int half_dim = head_dim >> 1;
    const int threads = ((half_dim + 31) / 32) * 32;
    rope_neox_f32_kernel<<<total_heads, threads, 0, stream>>>(
        q, k, n_heads, n_kv_heads, head_dim, pos, freq_base);
}

// =============================================================================
// 3. Fused SwiGLU (vectorized float4)
// =============================================================================

__device__ __forceinline__ float silu_f32(float z) {
    return z / (1.0f + __expf(-z));
}

__global__ void swiglu_f32_kernel(const float* __restrict__ gate,
                                  const float* __restrict__ up,
                                  float* __restrict__ out,
                                  int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n >> 2;
    if (idx < n4) {
        const float4 g = reinterpret_cast<const float4*>(gate)[idx];
        const float4 u = reinterpret_cast<const float4*>(up)[idx];
        reinterpret_cast<float4*>(out)[idx] = make_float4(
            silu_f32(g.x) * u.x,
            silu_f32(g.y) * u.y,
            silu_f32(g.z) * u.z,
            silu_f32(g.w) * u.w);
    }
    const int tail_start = n4 << 2;
    if (tail_start + idx < n) {
        const int i = tail_start + idx;
        out[i] = silu_f32(gate[i]) * up[i];
    }
}

void launch_swiglu_f32(const float* gate, const float* up, float* out,
                       int n, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int n4 = (n + 3) >> 2;
    const int blocks = (n4 + kThreads - 1) / kThreads;
    swiglu_f32_kernel<<<blocks, kThreads, 0, stream>>>(gate, up, out, n);
}

// =============================================================================
// 4. Single-Token GQA Decode Attention with Online Safe Softmax (FP16 KV)
//    1 block = 1 query head (4 warps = 128 threads, handles head_dim=128 cleanly)
// =============================================================================

template <int kHeadDim, int kWarps>
__global__ void gqa_decode_f16kv_kernel(const float* __restrict__ q,
                                        const half* __restrict__ k_cache,
                                        const half* __restrict__ v_cache,
                                        float* __restrict__ out,
                                        int n_heads, int n_kv_heads,
                                        int seq_len, float scale) {
    const int q_head = blockIdx.x;
    if (q_head >= n_heads) return;
    const int kv_group = n_heads / n_kv_heads;
    const int kv_head = q_head / kv_group;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;

    // Load Q[q_head, :] into registers (4 floats per lane for head_dim=128)
    constexpr int kElemsPerLane = kHeadDim / 32;
    float q_reg[kElemsPerLane];
    const float* qh = q + static_cast<size_t>(q_head) * kHeadDim;
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) {
        q_reg[e] = qh[lane + e * 32];
    }

    // Each warp strides across sequence positions and maintains its own online softmax state
    float m_local = -FLT_MAX;
    float l_local = 0.0f;
    float o_local[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) o_local[e] = 0.0f;

    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * kHeadDim;
    const size_t kv_off = static_cast<size_t>(kv_head) * kHeadDim;

    for (int t = wid; t < seq_len; t += kWarps) {
        const half* kh = k_cache + static_cast<size_t>(t) * kv_stride + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            dot = fmaf(q_reg[e], __half2float(kh[lane + e * 32]), dot);
        }
        dot = warp_sum(dot);
        // Broadcast score from lane 0 to all lanes in this warp
        const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

        const float m_new = fmaxf(m_local, score);
        const float alpha = __expf(m_local - m_new);
        const float p = __expf(score - m_new);
        l_local = l_local * alpha + p;

        const half* vh = v_cache + static_cast<size_t>(t) * kv_stride + kv_off;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            o_local[e] = fmaf(p, __half2float(vh[lane + e * 32]), o_local[e] * alpha);
        }
        m_local = m_new;
    }

    // Merge kWarps partial online-softmax states across shared memory
    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];
    __shared__ float sm_o[kWarps][kHeadDim];

    if (lane == 0) {
        sm_m[wid] = m_local;
        sm_l[wid] = l_local;
    }
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) {
        sm_o[wid][lane + e * 32] = o_local[e];
    }
    __syncthreads();

    // Final combine across warps (1 thread per output dim element)
    const int d = threadIdx.x;
    if (d < kHeadDim) {
        float m_global = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            m_global = fmaxf(m_global, sm_m[w]);
        }
        float l_global = 0.0f;
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                const float factor = __expf(sm_m[w] - m_global);
                l_global += sm_l[w] * factor;
                acc += sm_o[w][d] * factor;
            }
        }
        out[static_cast<size_t>(q_head) * kHeadDim + d] =
            (l_global > 0.0f) ? (acc / l_global) : 0.0f;
    }
}

void launch_gqa_decode_f16kv(const float* q,
                             const half* k_cache,
                             const half* v_cache,
                             float* out,
                             int n_heads, int n_kv_heads,
                             int head_dim, int seq_len,
                             cudaStream_t stream) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    constexpr int kWarps = 4;
    if (head_dim == 128) {
        gqa_decode_f16kv_kernel<128, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, seq_len, scale);
    } else if (head_dim == 64) {
        gqa_decode_f16kv_kernel<64, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, seq_len, scale);
    }
}

// =============================================================================
// 5. Residual / Bias Add, KV Cache Write, Embedding Lookup, Argmax
// =============================================================================

__global__ void add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

void launch_add_f32(float* dst, const float* src, int n, cudaStream_t stream) {
    constexpr int kThreads = 256;
    add_f32_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(dst, src, n);
}

__global__ void kv_cache_write_f16_kernel(const float* __restrict__ k,
                                          const float* __restrict__ v,
                                          half* __restrict__ k_cache,
                                          half* __restrict__ v_cache,
                                          int kv_dim, int pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        const size_t off = static_cast<size_t>(pos) * kv_dim + i;
        k_cache[off] = __float2half(k[i]);
        v_cache[off] = __float2half(v[i]);
    }
}

void launch_kv_cache_write_f16(const float* k, const float* v,
                               half* k_cache, half* v_cache,
                               int n_kv_heads, int head_dim, int pos,
                               cudaStream_t stream) {
    const int kv_dim = n_kv_heads * head_dim;
    constexpr int kThreads = 256;
    kv_cache_write_f16_kernel<<<(kv_dim + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        k, v, k_cache, v_cache, kv_dim, pos);
}

__global__ void embed_f32_kernel(const float* __restrict__ w, int token_id, int dim, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) out[i] = w[static_cast<size_t>(token_id) * dim + i];
}

__global__ void embed_f16_kernel(const half* __restrict__ w, int token_id, int dim, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) out[i] = __half2float(w[static_cast<size_t>(token_id) * dim + i]);
}

__global__ void embed_q4_0_kernel(const block_q4_0* __restrict__ w, int token_id, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int j = threadIdx.x;  // 0..15
    if (b >= nb || j >= 16) return;
    const block_q4_0* blk = w + static_cast<size_t>(token_id) * nb + b;
    const float d = __half2float(blk->d);
    const uint8_t q = blk->qs[j];
    out[b * 32 + j] = static_cast<float>(static_cast<int>(q & 0x0F) - 8) * d;
    out[b * 32 + j + 16] = static_cast<float>(static_cast<int>(q >> 4) - 8) * d;
}

__global__ void embed_q8_0_kernel(const block_q8_0* __restrict__ w, int token_id, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int j = threadIdx.x;  // 0..31
    if (b >= nb || j >= 32) return;
    const block_q8_0* blk = w + static_cast<size_t>(token_id) * nb + b;
    const float d = __half2float(blk->d);
    out[b * 32 + j] = static_cast<float>(blk->qs[j]) * d;
}

__global__ void embed_q6_k_kernel(const block_q6_K* __restrict__ w, int token_id, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int l = threadIdx.x;  // 0..31
    if (b >= nb || l >= 32) return;
    const block_q6_K* blk = w + static_cast<size_t>(token_id) * nb + b;
    const float d = __half2float(blk->d);
    float* ob = out + b * QK_K;
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = blk->ql + n * 64;
        const uint8_t* qh = blk->qh + n * 32;
        const int8_t* sc = blk->scales + n * 8;
        float* on = ob + n * 128;
        const int is = l >> 4;
        const int8_t q1 = static_cast<int8_t>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        on[l + 0] = d * sc[is + 0] * q1;
        on[l + 32] = d * sc[is + 2] * q2;
        on[l + 64] = d * sc[is + 4] * q3;
        on[l + 96] = d * sc[is + 6] * q4;
    }
}

bool launch_embed_lookup(const void* embd_dev, uint32_t ggml_type,
                         int token_id, int hidden_dim, float* out,
                         cudaStream_t stream) {
    constexpr int kThreads = 256;
    switch (ggml_type) {
        case 0:
            embed_f32_kernel<<<(hidden_dim + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                static_cast<const float*>(embd_dev), token_id, hidden_dim, out);
            return true;
        case 1:
            embed_f16_kernel<<<(hidden_dim + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                static_cast<const half*>(embd_dev), token_id, hidden_dim, out);
            return true;
        case 2:
            embed_q4_0_kernel<<<hidden_dim / QK4_0, 16, 0, stream>>>(
                static_cast<const block_q4_0*>(embd_dev), token_id, hidden_dim / QK4_0, out);
            return true;
        case 8:
            embed_q8_0_kernel<<<hidden_dim / QK8_0, 32, 0, stream>>>(
                static_cast<const block_q8_0*>(embd_dev), token_id, hidden_dim / QK8_0, out);
            return true;
        case 14:
            embed_q6_k_kernel<<<hidden_dim / QK_K, 32, 0, stream>>>(
                static_cast<const block_q6_K*>(embd_dev), token_id, hidden_dim / QK_K, out);
            return true;
        default:
            return false;
    }
}

__global__ void argmax_f32_kernel(const float* __restrict__ logits, int n, int* __restrict__ out_id) {
    __shared__ float sm_val[256];
    __shared__ int sm_idx[256];
    const int tid = threadIdx.x;
    float best_v = -FLT_MAX;
    int best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    sm_val[tid] = best_v;
    sm_idx[tid] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s && sm_val[tid + s] > sm_val[tid]) {
            sm_val[tid] = sm_val[tid + s];
            sm_idx[tid] = sm_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) *out_id = sm_idx[0];
}

void launch_argmax_f32(const float* logits, int vocab_size, int* out_id, cudaStream_t stream) {
    argmax_f32_kernel<<<1, 256, 0, stream>>>(logits, vocab_size, out_id);
}

// =============================================================================
// CPU Reference Implementations
// =============================================================================

void rmsnorm_cpu_ref(const float* x, const float* weight, float* y,
                     int dim, float eps) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(dim) + eps);
    for (int i = 0; i < dim; ++i) {
        y[i] = static_cast<float>(static_cast<double>(x[i]) * inv * static_cast<double>(weight[i]));
    }
}

void rope_neox_cpu_ref(float* q, float* k,
                       int n_heads, int n_kv_heads, int head_dim,
                       int pos, float freq_base) {
    const int half_dim = head_dim / 2;
    auto apply = [&](float* buf, int nh) {
        for (int h = 0; h < nh; ++h) {
            float* ptr = buf + static_cast<size_t>(h) * head_dim;
            for (int i = 0; i < half_dim; ++i) {
                const double inv_freq = std::pow(static_cast<double>(freq_base),
                                                 -2.0 * i / static_cast<double>(head_dim));
                const double angle = static_cast<double>(pos) * inv_freq;
                const double c = std::cos(angle);
                const double s = std::sin(angle);
                const double x0 = ptr[i];
                const double x1 = ptr[i + half_dim];
                ptr[i] = static_cast<float>(x0 * c - x1 * s);
                ptr[i + half_dim] = static_cast<float>(x0 * s + x1 * c);
            }
        }
    };
    apply(q, n_heads);
    apply(k, n_kv_heads);
}

void swiglu_cpu_ref(const float* gate, const float* up, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        const double g = gate[i];
        const double silu = g / (1.0 + std::exp(-g));
        out[i] = static_cast<float>(silu * static_cast<double>(up[i]));
    }
}

void gqa_decode_cpu_ref(const float* q, const half* k_cache, const half* v_cache,
                        float* out, int n_heads, int n_kv_heads,
                        int head_dim, int seq_len) {
    const int kv_group = n_heads / n_kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    std::vector<double> scores(seq_len);

    for (int h = 0; h < n_heads; ++h) {
        const int kv_h = h / kv_group;
        const float* qh = q + static_cast<size_t>(h) * head_dim;
        double max_s = -1e30;
        for (int t = 0; t < seq_len; ++t) {
            const half* kh = k_cache + (static_cast<size_t>(t) * n_kv_heads + kv_h) * head_dim;
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
                dot += static_cast<double>(qh[d]) * static_cast<double>(__half2float(kh[d]));
            }
            scores[t] = dot * scale;
            if (scores[t] > max_s) max_s = scores[t];
        }
        double sum_exp = 0.0;
        for (int t = 0; t < seq_len; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            sum_exp += scores[t];
        }
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int t = 0; t < seq_len; ++t) {
                const half* vh = v_cache + (static_cast<size_t>(t) * n_kv_heads + kv_h) * head_dim;
                acc += (scores[t] / sum_exp) * static_cast<double>(__half2float(vh[d]));
            }
            out[static_cast<size_t>(h) * head_dim + d] = static_cast<float>(acc);
        }
    }
}

}  // namespace emberlite
