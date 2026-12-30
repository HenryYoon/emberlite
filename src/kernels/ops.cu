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

__global__ void rope_norm_f32_kernel(float* __restrict__ q,
                                     float* __restrict__ k,
                                     int n_heads, int n_kv_heads,
                                     int head_dim, int pos, float freq_base) {
    const int head = blockIdx.x;
    const int half_dim = head_dim >> 1;
    const int i = threadIdx.x;
    if (i >= half_dim) return;

    const double inv_freq = pow(static_cast<double>(freq_base),
                                -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
    const double angle = static_cast<double>(pos) * inv_freq;
    double sd, cd;
    sincos(angle, &sd, &cd);
    const float s = static_cast<float>(sd);
    const float c = static_cast<float>(cd);

    if (head < n_heads) {
        float* qh = q + static_cast<size_t>(head) * head_dim;
        const float q0 = qh[2 * i];
        const float q1 = qh[2 * i + 1];
        qh[2 * i] = q0 * c - q1 * s;
        qh[2 * i + 1] = q0 * s + q1 * c;
    } else {
        const int kv_h = head - n_heads;
        if (kv_h < n_kv_heads) {
            float* kh = k + static_cast<size_t>(kv_h) * head_dim;
            const float k0 = kh[2 * i];
            const float k1 = kh[2 * i + 1];
            kh[2 * i] = k0 * c - k1 * s;
            kh[2 * i + 1] = k0 * s + k1 * c;
        }
    }
}

void launch_rope_norm_f32(float* q, float* k,
                          int n_heads, int n_kv_heads, int head_dim,
                          int pos, float freq_base, cudaStream_t stream) {
    const int total_heads = n_heads + n_kv_heads;
    const int half_dim = head_dim >> 1;
    const int threads = ((half_dim + 31) / 32) * 32;
    rope_norm_f32_kernel<<<total_heads, threads, 0, stream>>>(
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

__global__ void embed_q4_1_kernel(const block_q4_1* __restrict__ w, int token_id, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int j = threadIdx.x;  // 0..15
    if (b >= nb || j >= 16) return;
    const block_q4_1* blk = w + static_cast<size_t>(token_id) * nb + b;
    const float2 dm = __half22float2(blk->dm);
    const uint8_t q = blk->qs[j];
    out[b * 32 + j] = fmaf(static_cast<float>(q & 0x0F), dm.x, dm.y);
    out[b * 32 + j + 16] = fmaf(static_cast<float>(q >> 4), dm.x, dm.y);
}

__global__ void embed_q8_0_kernel(const block_q8_0* __restrict__ w, int token_id, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int j = threadIdx.x;  // 0..31
    if (b >= nb || j >= 32) return;
    const block_q8_0* blk = w + static_cast<size_t>(token_id) * nb + b;
    const float d = __half2float(blk->d);
    out[b * 32 + j] = static_cast<float>(blk->qs[j]) * d;
}

__global__ void embed_q4_k_kernel(const block_q4_K* __restrict__ w, int token_id, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int l = threadIdx.x;  // 0..31
    if (b >= nb || l >= 32) return;
    const block_q4_K* blk = w + static_cast<size_t>(token_id) * nb + b;
    const float2 dm = __half22float2(blk->dm);
    const float d = dm.x;
    const float dmin = dm.y;
    float* ob = out + b * QK_K;
    for (int c = 0; c < 4; ++c) {
        uint8_t sc0, m0, sc1, m1;
        const int j0 = 2 * c;
        const int j1 = 2 * c + 1;
        if (j0 < 4) {
            sc0 = blk->scales[j0] & 63;
            m0 = blk->scales[j0 + 4] & 63;
            sc1 = blk->scales[j1] & 63;
            m1 = blk->scales[j1 + 4] & 63;
        } else {
            sc0 = (blk->scales[j0 + 4] & 0xF) | ((blk->scales[j0 - 4] >> 6) << 4);
            m0 = (blk->scales[j0 + 4] >> 4) | ((blk->scales[j0] >> 6) << 4);
            sc1 = (blk->scales[j1 + 4] & 0xF) | ((blk->scales[j1 - 4] >> 6) << 4);
            m1 = (blk->scales[j1 + 4] >> 4) | ((blk->scales[j1] >> 6) << 4);
        }
        const uint8_t q = blk->qs[c * 32 + l];
        ob[c * 64 + l] = d * sc0 * static_cast<float>(q & 0x0F) - dmin * m0;
        ob[c * 64 + l + 32] = d * sc1 * static_cast<float>(q >> 4) - dmin * m1;
    }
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

__global__ void embed_q5_k_kernel(const block_q5_K* __restrict__ w, int token_id, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int l = threadIdx.x;
    if (b >= nb || l >= 32) return;
    const block_q5_K* blk = w + static_cast<size_t>(token_id) * nb + b;
    const float2 dm = __half22float2(blk->dm);
    const float d = dm.x, dmin = dm.y;
    const uint8_t h = blk->qh[l];
    float* ob = out + b * QK_K;
    for (int c = 0; c < 4; ++c) {
        uint8_t sc0, m0, sc1, m1;
        const int j0 = 2 * c, j1 = 2 * c + 1;
        if (j0 < 4) {
            sc0 = blk->scales[j0] & 63; m0 = blk->scales[j0 + 4] & 63;
            sc1 = blk->scales[j1] & 63; m1 = blk->scales[j1 + 4] & 63;
        } else {
            sc0 = (blk->scales[j0 + 4] & 0xF) | ((blk->scales[j0 - 4] >> 6) << 4);
            m0 = (blk->scales[j0 + 4] >> 4) | ((blk->scales[j0] >> 6) << 4);
            sc1 = (blk->scales[j1 + 4] & 0xF) | ((blk->scales[j1 - 4] >> 6) << 4);
            m1 = (blk->scales[j1 + 4] >> 4) | ((blk->scales[j1] >> 6) << 4);
        }
        const uint8_t q = blk->qs[c * 32 + l];
        const int q0 = (q & 0x0F) | (((h >> (2 * c)) & 1) << 4);
        const int q1 = (q >> 4) | (((h >> (2 * c + 1)) & 1) << 4);
        ob[c * 64 + l] = d * sc0 * static_cast<float>(q0) - dmin * m0;
        ob[c * 64 + l + 32] = d * sc1 * static_cast<float>(q1) - dmin * m1;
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
        case 3:
            embed_q4_1_kernel<<<hidden_dim / QK4_0, 16, 0, stream>>>(
                static_cast<const block_q4_1*>(embd_dev), token_id, hidden_dim / QK4_0, out);
            return true;
        case 8:
            embed_q8_0_kernel<<<hidden_dim / QK8_0, 32, 0, stream>>>(
                static_cast<const block_q8_0*>(embd_dev), token_id, hidden_dim / QK8_0, out);
            return true;
        case 12:
            embed_q4_k_kernel<<<hidden_dim / QK_K, 32, 0, stream>>>(
                static_cast<const block_q4_K*>(embd_dev), token_id, hidden_dim / QK_K, out);
            return true;
        case 13:
            embed_q5_k_kernel<<<hidden_dim / QK_K, 32, 0, stream>>>(
                static_cast<const block_q5_K*>(embd_dev), token_id, hidden_dim / QK_K, out);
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
// 6. MoE & QK-Norm Kernels
// =============================================================================

__global__ void rmsnorm_heads_f32_kernel(float* __restrict__ x,
                                         const float* __restrict__ weight,
                                         int head_dim, float eps) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    float* xh = x + static_cast<size_t>(h) * head_dim;

    float sum_sq = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        const float v = xh[d];
        sum_sq = fmaf(v, v, sum_sq);
    }

    __shared__ float sm[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    sum_sq = warp_sum(sum_sq);
    if (lane == 0) sm[wid] = sum_sq;
    __syncthreads();

    const int n_warps = blockDim.x >> 5;
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < n_warps) ? sm[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) sm[0] = rsqrtf(total / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float inv_rms = sm[0];
    for (int d = tid; d < head_dim; d += blockDim.x) {
        xh[d] = xh[d] * inv_rms * weight[d];
    }
}

void launch_rmsnorm_heads_f32(float* x, const float* weight,
                              int n_heads, int head_dim, float eps,
                              cudaStream_t stream) {
    const int threads = (head_dim <= 64) ? 64 : 128;
    rmsnorm_heads_f32_kernel<<<n_heads, threads, 0, stream>>>(x, weight, head_dim, eps);
}

__global__ void moe_router_topk_f32_kernel(const float* __restrict__ logits,
                                           int n_experts, int top_k,
                                           bool norm_weights,
                                           int* __restrict__ out_ids,
                                           float* __restrict__ out_weights) {
    // Supports up to 256 experts in shared memory using a single warp (32 threads).
    __shared__ float probs[256];
    const int lane = threadIdx.x;

    float local_max = -FLT_MAX;
    for (int e = lane; e < n_experts; e += 32) {
        local_max = fmaxf(local_max, logits[e]);
    }
    // Warp-wide max
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
    }

    float local_sum = 0.0f;
    for (int e = lane; e < n_experts; e += 32) {
        const float p = expf(logits[e] - local_max);
        probs[e] = p;
        local_sum += p;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
    }

    const float inv_sum = 1.0f / local_sum;
    for (int e = lane; e < n_experts; e += 32) {
        probs[e] *= inv_sum;
    }
    __syncwarp();

    if (lane == 0) {
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_p = -1.0f;
            for (int e = 0; e < n_experts; ++e) {
                if (probs[e] > best_p) {
                    best_p = probs[e];
                    best_e = e;
                }
            }
            out_ids[k] = best_e;
            out_weights[k] = best_p;
            w_sum += best_p;
            probs[best_e] = -1.0f;
        }
        if (norm_weights && w_sum > 0.0f) {
            const float inv_w = 1.0f / w_sum;
            for (int k = 0; k < top_k; ++k) {
                out_weights[k] *= inv_w;
            }
        }
    }
}

void launch_moe_router_topk_f32(const float* logits, int n_experts, int top_k,
                                bool norm_weights,
                                int* out_ids, float* out_weights,
                                cudaStream_t stream) {
    moe_router_topk_f32_kernel<<<1, 32, 0, stream>>>(
        logits, n_experts, top_k, norm_weights, out_ids, out_weights);
}

__global__ void moe_weighted_accum_f32_kernel(float* __restrict__ dst,
                                              const float* __restrict__ expert_outs,
                                              const float* __restrict__ weights,
                                              int top_k, int hidden_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden_dim) return;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        acc = fmaf(weights[k], expert_outs[static_cast<size_t>(k) * hidden_dim + i], acc);
    }
    dst[i] += acc;
}

void launch_moe_weighted_accum_f32(float* dst,
                                   const float* expert_outs,
                                   const float* weights,
                                   int top_k, int hidden_dim,
                                   cudaStream_t stream) {
    constexpr int kThreads = 256;
    moe_weighted_accum_f32_kernel<<<(hidden_dim + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        dst, expert_outs, weights, top_k, hidden_dim);
}

__global__ void sigmoid_gate_add_f32_kernel(float* __restrict__ dst,
                                            const float* __restrict__ shexp_out,
                                            const float* __restrict__ xb,
                                            const float* __restrict__ gate_w,
                                            int hidden_dim) {
    __shared__ float sm[8];
    const int tid = threadIdx.x;
    float dot = 0.0f;
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        dot = fmaf(xb[i], gate_w[i], dot);
    }
    const int lane = tid & 31;
    const int wid = tid >> 5;
    dot = warp_sum(dot);
    if (lane == 0) sm[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float total = (lane < 8) ? sm[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) sm[0] = 1.0f / (1.0f + expf(-total));
    }
    __syncthreads();
    const float g = sm[0];
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        dst[i] = fmaf(g, shexp_out[i], dst[i]);
    }
}

void launch_sigmoid_gate_add_f32(float* dst, const float* shexp_out,
                                 const float* xb, const float* gate_w,
                                 int hidden_dim, cudaStream_t stream) {
    sigmoid_gate_add_f32_kernel<<<1, 256, 0, stream>>>(dst, shexp_out, xb, gate_w, hidden_dim);
}

// =============================================================================
// 7. Device-Pointer Step Kernels for CUDA Graph Capture (Phase 3)
// =============================================================================

__global__ void rope_neox_f32_dev_kernel(float* __restrict__ q,
                                         float* __restrict__ k,
                                         int n_heads, int n_kv_heads,
                                         int head_dim, const int* __restrict__ d_pos,
                                         float freq_base) {
    const int pos = *d_pos;
    const int head = blockIdx.x;
    const int half_dim = head_dim >> 1;
    const int i = threadIdx.x;
    if (i >= half_dim) return;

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

void launch_rope_neox_f32_dev(float* q, float* k,
                              int n_heads, int n_kv_heads, int head_dim,
                              const int* d_pos, float freq_base, cudaStream_t stream) {
    const int total_heads = n_heads + n_kv_heads;
    const int half_dim = head_dim >> 1;
    const int threads = ((half_dim + 31) / 32) * 32;
    rope_neox_f32_dev_kernel<<<total_heads, threads, 0, stream>>>(
        q, k, n_heads, n_kv_heads, head_dim, d_pos, freq_base);
}

__global__ void rope_norm_f32_dev_kernel(float* __restrict__ q,
                                         float* __restrict__ k,
                                         int n_heads, int n_kv_heads,
                                         int head_dim, const int* __restrict__ d_pos,
                                         float freq_base) {
    const int pos = *d_pos;
    const int head = blockIdx.x;
    const int half_dim = head_dim >> 1;
    const int i = threadIdx.x;
    if (i >= half_dim) return;

    const double inv_freq = pow(static_cast<double>(freq_base),
                                -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
    const double angle = static_cast<double>(pos) * inv_freq;
    double sd, cd;
    sincos(angle, &sd, &cd);
    const float s = static_cast<float>(sd);
    const float c = static_cast<float>(cd);

    if (head < n_heads) {
        float* qh = q + static_cast<size_t>(head) * head_dim;
        const float q0 = qh[2 * i];
        const float q1 = qh[2 * i + 1];
        qh[2 * i] = q0 * c - q1 * s;
        qh[2 * i + 1] = q0 * s + q1 * c;
    } else {
        const int kv_h = head - n_heads;
        if (kv_h < n_kv_heads) {
            float* kh = k + static_cast<size_t>(kv_h) * head_dim;
            const float k0 = kh[2 * i];
            const float k1 = kh[2 * i + 1];
            kh[2 * i] = k0 * c - k1 * s;
            kh[2 * i + 1] = k0 * s + k1 * c;
        }
    }
}

void launch_rope_norm_f32_dev(float* q, float* k,
                              int n_heads, int n_kv_heads, int head_dim,
                              const int* d_pos, float freq_base, cudaStream_t stream) {
    const int total_heads = n_heads + n_kv_heads;
    const int half_dim = head_dim >> 1;
    const int threads = ((half_dim + 31) / 32) * 32;
    rope_norm_f32_dev_kernel<<<total_heads, threads, 0, stream>>>(
        q, k, n_heads, n_kv_heads, head_dim, d_pos, freq_base);
}

__global__ void kv_cache_write_f16_dev_kernel(const float* __restrict__ k,
                                              const float* __restrict__ v,
                                              half* __restrict__ k_cache,
                                              half* __restrict__ v_cache,
                                              int kv_dim, const int* __restrict__ d_pos,
                                              int kv_cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        const int raw_pos = *d_pos;
        const int pos = (kv_cap > 0) ? (raw_pos % kv_cap) : raw_pos;
        const size_t off = static_cast<size_t>(pos) * kv_dim + i;
        k_cache[off] = __float2half(k[i]);
        v_cache[off] = __float2half(v[i]);
    }
}

void launch_kv_cache_write_f16_dev(const float* k, const float* v,
                                   half* k_cache, half* v_cache,
                                   int n_kv_heads, int head_dim, const int* d_pos,
                                   cudaStream_t stream, int kv_cap) {
    const int kv_dim = n_kv_heads * head_dim;
    constexpr int kThreads = 256;
    kv_cache_write_f16_dev_kernel<<<(kv_dim + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        k, v, k_cache, v_cache, kv_dim, d_pos, kv_cap);
}

template <int kHeadDim, int kWarps>
__global__ void gqa_decode_f16kv_dev_kernel(const float* __restrict__ q,
                                            const half* __restrict__ k_cache,
                                            const half* __restrict__ v_cache,
                                            float* __restrict__ out,
                                            int n_heads, int n_kv_heads,
                                            const int* __restrict__ d_pos,
                                            float scale) {
    const int seq_len = (*d_pos) + 1;
    const int q_head = blockIdx.x;
    const int kv_group = n_heads / n_kv_heads;
    const int kv_head = q_head / kv_group;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    constexpr int kElemsPerLane = kHeadDim / 32;

    const float* qh = q + static_cast<size_t>(q_head) * kHeadDim;
    float q_reg[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) {
        q_reg[e] = qh[lane + e * 32];
    }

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

void launch_gqa_decode_f16kv_dev(const float* q,
                                 const half* k_cache,
                                 const half* v_cache,
                                 float* out,
                                 int n_heads, int n_kv_heads,
                                 int head_dim, const int* d_pos,
                                 cudaStream_t stream) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    constexpr int kWarps = 4;
    if (head_dim == 128) {
        gqa_decode_f16kv_dev_kernel<128, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, d_pos, scale);
    } else if (head_dim == 64) {
        gqa_decode_f16kv_dev_kernel<64, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, d_pos, scale);
    }
}

__global__ void embed_f32_dev_kernel(const float* __restrict__ w, const int* __restrict__ d_tok, int dim, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) out[i] = w[static_cast<size_t>(*d_tok) * dim + i];
}
__global__ void embed_f16_dev_kernel(const half* __restrict__ w, const int* __restrict__ d_tok, int dim, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) out[i] = __half2float(w[static_cast<size_t>(*d_tok) * dim + i]);
}
__global__ void embed_q4_0_dev_kernel(const block_q4_0* __restrict__ w, const int* __restrict__ d_tok, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int j = threadIdx.x;
    if (b >= nb || j >= 16) return;
    const block_q4_0* blk = w + static_cast<size_t>(*d_tok) * nb + b;
    const float d = __half2float(blk->d);
    const uint8_t q = blk->qs[j];
    out[b * 32 + j] = static_cast<float>(static_cast<int>(q & 0x0F) - 8) * d;
    out[b * 32 + j + 16] = static_cast<float>(static_cast<int>(q >> 4) - 8) * d;
}
__global__ void embed_q4_1_dev_kernel(const block_q4_1* __restrict__ w, const int* __restrict__ d_tok, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int j = threadIdx.x;
    if (b >= nb || j >= 16) return;
    const block_q4_1* blk = w + static_cast<size_t>(*d_tok) * nb + b;
    const float2 dm = __half22float2(blk->dm);
    const uint8_t q = blk->qs[j];
    out[b * 32 + j] = fmaf(static_cast<float>(q & 0x0F), dm.x, dm.y);
    out[b * 32 + j + 16] = fmaf(static_cast<float>(q >> 4), dm.x, dm.y);
}
__global__ void embed_q8_0_dev_kernel(const block_q8_0* __restrict__ w, const int* __restrict__ d_tok, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int j = threadIdx.x;
    if (b >= nb || j >= 32) return;
    const block_q8_0* blk = w + static_cast<size_t>(*d_tok) * nb + b;
    const float d = __half2float(blk->d);
    out[b * 32 + j] = static_cast<float>(blk->qs[j]) * d;
}
__global__ void embed_q4_k_dev_kernel(const block_q4_K* __restrict__ w, const int* __restrict__ d_tok, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int l = threadIdx.x;
    if (b >= nb || l >= 32) return;
    const block_q4_K* blk = w + static_cast<size_t>(*d_tok) * nb + b;
    const float2 dm = __half22float2(blk->dm);
    const float d = dm.x, dmin = dm.y;
    float* ob = out + b * QK_K;
    for (int c = 0; c < 4; ++c) {
        uint8_t sc0, m0, sc1, m1;
        const int j0 = 2 * c, j1 = 2 * c + 1;
        if (j0 < 4) {
            sc0 = blk->scales[j0] & 63; m0 = blk->scales[j0 + 4] & 63;
            sc1 = blk->scales[j1] & 63; m1 = blk->scales[j1 + 4] & 63;
        } else {
            sc0 = (blk->scales[j0 + 4] & 0xF) | ((blk->scales[j0 - 4] >> 6) << 4);
            m0 = (blk->scales[j0 + 4] >> 4) | ((blk->scales[j0] >> 6) << 4);
            sc1 = (blk->scales[j1 + 4] & 0xF) | ((blk->scales[j1 - 4] >> 6) << 4);
            m1 = (blk->scales[j1 + 4] >> 4) | ((blk->scales[j1] >> 6) << 4);
        }
        const uint8_t q = blk->qs[c * 32 + l];
        ob[c * 64 + l] = d * sc0 * static_cast<float>(q & 0x0F) - dmin * m0;
        ob[c * 64 + l + 32] = d * sc1 * static_cast<float>(q >> 4) - dmin * m1;
    }
}
__global__ void embed_q6_k_dev_kernel(const block_q6_K* __restrict__ w, const int* __restrict__ d_tok, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int l = threadIdx.x;
    if (b >= nb || l >= 32) return;
    const block_q6_K* blk = w + static_cast<size_t>(*d_tok) * nb + b;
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

__global__ void embed_q5_k_dev_kernel(const block_q5_K* __restrict__ w, const int* __restrict__ d_tok, int nb, float* __restrict__ out) {
    const int b = blockIdx.x;
    const int l = threadIdx.x;
    if (b >= nb || l >= 32) return;
    const block_q5_K* blk = w + static_cast<size_t>(*d_tok) * nb + b;
    const float2 dm = __half22float2(blk->dm);
    const float d = dm.x, dmin = dm.y;
    const uint8_t h = blk->qh[l];
    float* ob = out + b * QK_K;
    for (int c = 0; c < 4; ++c) {
        uint8_t sc0, m0, sc1, m1;
        const int j0 = 2 * c, j1 = 2 * c + 1;
        if (j0 < 4) {
            sc0 = blk->scales[j0] & 63; m0 = blk->scales[j0 + 4] & 63;
            sc1 = blk->scales[j1] & 63; m1 = blk->scales[j1 + 4] & 63;
        } else {
            sc0 = (blk->scales[j0 + 4] & 0xF) | ((blk->scales[j0 - 4] >> 6) << 4);
            m0 = (blk->scales[j0 + 4] >> 4) | ((blk->scales[j0] >> 6) << 4);
            sc1 = (blk->scales[j1 + 4] & 0xF) | ((blk->scales[j1 - 4] >> 6) << 4);
            m1 = (blk->scales[j1 + 4] >> 4) | ((blk->scales[j1] >> 6) << 4);
        }
        const uint8_t q = blk->qs[c * 32 + l];
        const int q0 = (q & 0x0F) | (((h >> (2 * c)) & 1) << 4);
        const int q1 = (q >> 4) | (((h >> (2 * c + 1)) & 1) << 4);
        ob[c * 64 + l] = d * sc0 * static_cast<float>(q0) - dmin * m0;
        ob[c * 64 + l + 32] = d * sc1 * static_cast<float>(q1) - dmin * m1;
    }
}

bool launch_embed_lookup_dev(const void* embd_dev, uint32_t ggml_type,
                             const int* d_token_id, int hidden_dim, float* out,
                             cudaStream_t stream) {
    constexpr int kThreads = 256;
    switch (ggml_type) {
        case 0:
            embed_f32_dev_kernel<<<(hidden_dim + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                static_cast<const float*>(embd_dev), d_token_id, hidden_dim, out);
            return true;
        case 1:
            embed_f16_dev_kernel<<<(hidden_dim + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
                static_cast<const half*>(embd_dev), d_token_id, hidden_dim, out);
            return true;
        case 2:
            embed_q4_0_dev_kernel<<<hidden_dim / QK4_0, 16, 0, stream>>>(
                static_cast<const block_q4_0*>(embd_dev), d_token_id, hidden_dim / QK4_0, out);
            return true;
        case 3:
            embed_q4_1_dev_kernel<<<hidden_dim / QK4_0, 16, 0, stream>>>(
                static_cast<const block_q4_1*>(embd_dev), d_token_id, hidden_dim / QK4_0, out);
            return true;
        case 8:
            embed_q8_0_dev_kernel<<<hidden_dim / QK8_0, 32, 0, stream>>>(
                static_cast<const block_q8_0*>(embd_dev), d_token_id, hidden_dim / QK8_0, out);
            return true;
        case 12:
            embed_q4_k_dev_kernel<<<hidden_dim / QK_K, 32, 0, stream>>>(
                static_cast<const block_q4_K*>(embd_dev), d_token_id, hidden_dim / QK_K, out);
            return true;
        case 13:
            embed_q5_k_dev_kernel<<<hidden_dim / QK_K, 32, 0, stream>>>(
                static_cast<const block_q5_K*>(embd_dev), d_token_id, hidden_dim / QK_K, out);
            return true;
        case 14:
            embed_q6_k_dev_kernel<<<hidden_dim / QK_K, 32, 0, stream>>>(
                static_cast<const block_q6_K*>(embd_dev), d_token_id, hidden_dim / QK_K, out);
            return true;
        default:
            return false;
    }
}

// =============================================================================
// 8. Phase 4: Per-Head Symmetric INT8 KV Cache Quantization (~50% KV VRAM)
// =============================================================================

__device__ __forceinline__ float warp_max_f(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

template <bool kUseDevPos>
__global__ void kv_cache_write_q8_kernel(const float* __restrict__ k,
                                         const float* __restrict__ v,
                                         int8_t* __restrict__ k_cache,
                                         half* __restrict__ k_scale,
                                         int8_t* __restrict__ v_cache,
                                         half* __restrict__ v_scale,
                                         int n_kv_heads, int head_dim,
                                         int pos_scalar, const int* __restrict__ d_pos,
                                         int kv_cap) {
    const int raw_pos = kUseDevPos ? (*d_pos) : pos_scalar;
    const int pos = (kv_cap > 0) ? (raw_pos % kv_cap) : raw_pos;
    const int h = blockIdx.x;  // 0 .. n_kv_heads - 1
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    const float* kh = k + static_cast<size_t>(h) * head_dim;
    const float* vh = v + static_cast<size_t>(h) * head_dim;

    float k_max = 0.0f, v_max = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        k_max = fmaxf(k_max, fabsf(kh[d]));
        v_max = fmaxf(v_max, fabsf(vh[d]));
    }

    __shared__ float sm_k[8], sm_v[8];
    k_max = warp_max_f(k_max);
    v_max = warp_max_f(v_max);
    if (lane == 0) {
        sm_k[wid] = k_max;
        sm_v[wid] = v_max;
    }
    __syncthreads();

    if (wid == 0) {
        float km = (lane < n_warps) ? sm_k[lane] : 0.0f;
        float vm = (lane < n_warps) ? sm_v[lane] : 0.0f;
        km = warp_max_f(km);
        vm = warp_max_f(vm);
        if (lane == 0) {
            sm_k[0] = km;
            sm_v[0] = vm;
            const size_t sc_off = static_cast<size_t>(pos) * n_kv_heads + h;
            k_scale[sc_off] = __float2half(km / 127.0f);
            v_scale[sc_off] = __float2half(vm / 127.0f);
        }
    }
    __syncthreads();

    const float k_inv = (sm_k[0] > 0.0f) ? (127.0f / sm_k[0]) : 0.0f;
    const float v_inv = (sm_v[0] > 0.0f) ? (127.0f / sm_v[0]) : 0.0f;
    const size_t base_off = (static_cast<size_t>(pos) * n_kv_heads + h) * head_dim;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        int qk = __float2int_rn(kh[d] * k_inv);
        int qv = __float2int_rn(vh[d] * v_inv);
        if (qk > 127) qk = 127; else if (qk < -127) qk = -127;
        if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
        k_cache[base_off + d] = static_cast<int8_t>(qk);
        v_cache[base_off + d] = static_cast<int8_t>(qv);
    }
}

void launch_kv_cache_write_q8(const float* k, const float* v,
                              int8_t* k_cache, half* k_scale,
                              int8_t* v_cache, half* v_scale,
                              int n_kv_heads, int head_dim, int pos,
                              cudaStream_t stream) {
    const int threads = (head_dim <= 64) ? 64 : 128;
    kv_cache_write_q8_kernel<false><<<n_kv_heads, threads, 0, stream>>>(
        k, v, k_cache, k_scale, v_cache, v_scale, n_kv_heads, head_dim, pos, nullptr, 0);
}

void launch_kv_cache_write_q8_dev(const float* k, const float* v,
                                  int8_t* k_cache, half* k_scale,
                                  int8_t* v_cache, half* v_scale,
                                  int n_kv_heads, int head_dim, const int* d_pos,
                                  cudaStream_t stream, int kv_cap) {
    const int threads = (head_dim <= 64) ? 64 : 128;
    kv_cache_write_q8_kernel<true><<<n_kv_heads, threads, 0, stream>>>(
        k, v, k_cache, k_scale, v_cache, v_scale, n_kv_heads, head_dim, 0, d_pos, kv_cap);
}

template <int kHeadDim, int kWarps, bool kUseDevPos>
__global__ void gqa_decode_q8kv_kernel(const float* __restrict__ q,
                                       const int8_t* __restrict__ k_cache,
                                       const half* __restrict__ k_scale,
                                       const int8_t* __restrict__ v_cache,
                                       const half* __restrict__ v_scale,
                                       float* __restrict__ out,
                                       int n_heads, int n_kv_heads,
                                       int seq_len_scalar, const int* __restrict__ d_pos,
                                       float scale) {
    const int seq_len = kUseDevPos ? ((*d_pos) + 1) : seq_len_scalar;
    const int q_head = blockIdx.x;
    const int kv_group = n_heads / n_kv_heads;
    const int kv_head = q_head / kv_group;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    constexpr int kElemsPerLane = kHeadDim / 32;

    const float* qh = q + static_cast<size_t>(q_head) * kHeadDim;
    float q_reg[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) {
        q_reg[e] = qh[lane + e * 32];
    }

    float m_local = -FLT_MAX;
    float l_local = 0.0f;
    float o_local[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) o_local[e] = 0.0f;

    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * kHeadDim;
    const size_t kv_off = static_cast<size_t>(kv_head) * kHeadDim;

    for (int t = wid; t < seq_len; t += kWarps) {
        const size_t sc_idx = static_cast<size_t>(t) * n_kv_heads + kv_head;
        const float ks = __half2float(k_scale[sc_idx]);
        const int8_t* kh = k_cache + static_cast<size_t>(t) * kv_stride + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            dot = fmaf(q_reg[e], static_cast<float>(kh[lane + e * 32]), dot);
        }
        dot = warp_sum(dot);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * ks * scale;

        const float m_new = fmaxf(m_local, score);
        const float alpha = __expf(m_local - m_new);
        const float p = __expf(score - m_new);
        l_local = l_local * alpha + p;

        const float vs = __half2float(v_scale[sc_idx]);
        const float pv = p * vs;
        const int8_t* vh = v_cache + static_cast<size_t>(t) * kv_stride + kv_off;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            o_local[e] = fmaf(pv, static_cast<float>(vh[lane + e * 32]), o_local[e] * alpha);
        }
        m_local = m_new;
    }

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

void launch_gqa_decode_q8kv(const float* q,
                            const int8_t* k_cache, const half* k_scale,
                            const int8_t* v_cache, const half* v_scale,
                            float* out,
                            int n_heads, int n_kv_heads,
                            int head_dim, int seq_len,
                            cudaStream_t stream) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    constexpr int kWarps = 4;
    if (head_dim == 128) {
        gqa_decode_q8kv_kernel<128, kWarps, false><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, seq_len, nullptr, scale);
    } else if (head_dim == 64) {
        gqa_decode_q8kv_kernel<64, kWarps, false><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, seq_len, nullptr, scale);
    }
}

void launch_gqa_decode_q8kv_dev(const float* q,
                                const int8_t* k_cache, const half* k_scale,
                                const int8_t* v_cache, const half* v_scale,
                                float* out,
                                int n_heads, int n_kv_heads,
                                int head_dim, const int* d_pos,
                                cudaStream_t stream) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    constexpr int kWarps = 4;
    if (head_dim == 128) {
        gqa_decode_q8kv_kernel<128, kWarps, true><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, 0, d_pos, scale);
    } else if (head_dim == 64) {
        gqa_decode_q8kv_kernel<64, kWarps, true><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, 0, d_pos, scale);
    }
}

// =============================================================================
// 9. Phase 5: Batched Multi-Token Ops (B <= 8) for Speculative Verification
// =============================================================================

__global__ void rmsnorm_f32_batch_kernel(const float* __restrict__ x,
                                         const float* __restrict__ w,
                                         float* __restrict__ y,
                                         int dim, float eps) {
    const int s = blockIdx.x;
    const float* xs = x + static_cast<size_t>(s) * dim;
    float* ys = y + static_cast<size_t>(s) * dim;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xs[i];
        ss = fmaf(v, v, ss);
    }
    const float total_ss = block_reduce_sum(ss);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) inv_rms = rsqrtf(total_ss / static_cast<float>(dim) + eps);
    __syncthreads();
    const float scale = inv_rms;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        ys[i] = xs[i] * scale * w[i];
    }
}

void launch_rmsnorm_f32_batch(const float* x, const float* weight, float* y,
                              int B, int dim, float eps, cudaStream_t stream) {
    rmsnorm_f32_batch_kernel<<<B, 256, 0, stream>>>(x, weight, y, dim, eps);
}

__global__ void add_bias_batch_f32_kernel(float* __restrict__ dst,
                                          const float* __restrict__ bias,
                                          int B, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * dim;
    if (i < total) dst[i] += bias[i % dim];
}

void launch_add_bias_batch_f32(float* dst, const float* bias, int B, int dim, cudaStream_t stream) {
    const int total = B * dim;
    constexpr int kThreads = 256;
    add_bias_batch_f32_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        dst, bias, B, dim);
}

__global__ void argmax_f32_batch_kernel(const float* __restrict__ logits, int vocab_size,
                                        int* __restrict__ out_ids) {
    __shared__ float sm_val[256];
    __shared__ int sm_idx[256];
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(s) * vocab_size;
    float best_v = -FLT_MAX;
    int best_i = 0;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    sm_val[tid] = best_v;
    sm_idx[tid] = best_i;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st && sm_val[tid + st] > sm_val[tid]) {
            sm_val[tid] = sm_val[tid + st];
            sm_idx[tid] = sm_idx[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[s] = sm_idx[0];
}

void launch_argmax_f32_batch(const float* logits, int B, int vocab_size, int* out_ids,
                             cudaStream_t stream) {
    argmax_f32_batch_kernel<<<B, 256, 0, stream>>>(logits, vocab_size, out_ids);
}

// =============================================================================
// 10. Gemma 4 Specialized Kernels (GeGLU, SWA, head_dim 256/512, ProRoPE)
// =============================================================================

__global__ void scale_f32_kernel(float* __restrict__ x, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

void launch_scale_f32(float* x, float scale, int n, cudaStream_t stream) {
    constexpr int kThreads = 256;
    scale_f32_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(x, scale, n);
}

__global__ void scale_dev_f32_kernel(float* __restrict__ x, const float* __restrict__ d_scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= (*d_scale);
}

void launch_scale_dev_f32(float* x, const float* d_scale, int n, cudaStream_t stream) {
    constexpr int kThreads = 256;
    scale_dev_f32_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(x, d_scale, n);
}

__global__ void rmsnorm_noweight_heads_f32_kernel(float* __restrict__ x, int head_dim, float eps) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    float* xh = x + static_cast<size_t>(h) * head_dim;

    float sum_sq = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        const float v = xh[d];
        sum_sq = fmaf(v, v, sum_sq);
    }
    const float total = block_reduce_sum(sum_sq);
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float s = inv_rms;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        xh[d] *= s;
    }
}

void launch_rmsnorm_noweight_heads_f32(float* x, int n_heads, int head_dim, float eps,
                                       cudaStream_t stream) {
    const int threads = (head_dim <= 128) ? 128 : 256;
    rmsnorm_noweight_heads_f32_kernel<<<n_heads, threads, 0, stream>>>(x, head_dim, eps);
}

__global__ void rmsnorm_scaled_f32_kernel(const float* __restrict__ x,
                                          const float* __restrict__ w,
                                          float extra_scale,
                                          float* __restrict__ y,
                                          int dim, float eps) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = x[i];
        ss = fmaf(v, v, ss);
    }
    const float total_ss = block_reduce_sum(ss);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        inv_rms = rsqrtf(total_ss / static_cast<float>(dim) + eps) * extra_scale;
    }
    __syncthreads();
    const float s = inv_rms;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        y[i] = x[i] * s * w[i];
    }
}

void launch_rmsnorm_scaled_f32(const float* x, const float* weight, float scale, float* y,
                               int dim, float eps, cudaStream_t stream) {
    rmsnorm_scaled_f32_kernel<<<1, 256, 0, stream>>>(x, weight, scale, y, dim, eps);
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void geglu_f32_kernel(const float* __restrict__ gate,
                                 const float* __restrict__ up,
                                 float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = gelu_tanh_f32(gate[i]) * up[i];
}

void launch_geglu_f32(const float* gate, const float* up, float* out, int n, cudaStream_t stream) {
    constexpr int kThreads = 256;
    geglu_f32_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(gate, up, out, n);
}

__global__ void geglu_packed_f32_kernel(const float* __restrict__ gate_up,
                                        float* __restrict__ out,
                                        int top_k, int moe_ffn_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = top_k * moe_ffn_dim;
    if (idx >= total) return;
    const int slot = idx / moe_ffn_dim;
    const int j = idx % moe_ffn_dim;
    const float* base = gate_up + static_cast<size_t>(slot) * (2 * moe_ffn_dim);
    out[idx] = gelu_tanh_f32(base[j]) * base[moe_ffn_dim + j];
}

void launch_geglu_packed_f32(const float* gate_up, float* out, int top_k, int moe_ffn_dim,
                             cudaStream_t stream) {
    const int total = top_k * moe_ffn_dim;
    constexpr int kThreads = 256;
    geglu_packed_f32_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        gate_up, out, top_k, moe_ffn_dim);
}

__global__ void rope_neox_freqs_f32_kernel(float* __restrict__ q,
                                           float* __restrict__ k,
                                           int n_heads, int n_kv_heads,
                                           int head_dim, int pos, float freq_base,
                                           const float* __restrict__ d_rope_freqs) {
    const int head = blockIdx.x;
    const int half_dim = head_dim >> 1;
    const int i = threadIdx.x;
    if (i >= half_dim) return;

    double inv_freq = pow(static_cast<double>(freq_base),
                          -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
    if (d_rope_freqs != nullptr) {
        const double factor = static_cast<double>(d_rope_freqs[i]);
        inv_freq = (factor > 0.0) ? (inv_freq / factor) : 0.0;
    }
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

void launch_rope_neox_freqs_f32(float* q, float* k,
                                int n_heads, int n_kv_heads, int head_dim,
                                int pos, float freq_base, const float* d_rope_freqs,
                                cudaStream_t stream) {
    const int total_heads = n_heads + n_kv_heads;
    const int half_dim = head_dim >> 1;
    const int threads = ((half_dim + 31) / 32) * 32;
    rope_neox_freqs_f32_kernel<<<total_heads, threads, 0, stream>>>(
        q, k, n_heads, n_kv_heads, head_dim, pos, freq_base, d_rope_freqs);
}

__global__ void rope_neox_freqs_f32_dev_kernel(float* __restrict__ q,
                                               float* __restrict__ k,
                                               int n_heads, int n_kv_heads,
                                               int head_dim, const int* __restrict__ d_pos,
                                               float freq_base,
                                               const float* __restrict__ d_rope_freqs) {
    const int pos = *d_pos;
    const int head = blockIdx.x;
    const int half_dim = head_dim >> 1;
    const int i = threadIdx.x;
    if (i >= half_dim) return;

    double inv_freq = pow(static_cast<double>(freq_base),
                          -2.0 * static_cast<double>(i) / static_cast<double>(head_dim));
    if (d_rope_freqs != nullptr) {
        const double factor = static_cast<double>(d_rope_freqs[i]);
        inv_freq = (factor > 0.0) ? (inv_freq / factor) : 0.0;
    }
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

void launch_rope_neox_freqs_f32_dev(float* q, float* k,
                                    int n_heads, int n_kv_heads, int head_dim,
                                    const int* d_pos, float freq_base, const float* d_rope_freqs,
                                    cudaStream_t stream) {
    const int total_heads = n_heads + n_kv_heads;
    const int half_dim = head_dim >> 1;
    const int threads = ((half_dim + 31) / 32) * 32;
    rope_neox_freqs_f32_dev_kernel<<<total_heads, threads, 0, stream>>>(
        q, k, n_heads, n_kv_heads, head_dim, d_pos, freq_base, d_rope_freqs);
}

template <int kHeadDim, int kWarps>
__global__ void gqa_decode_f16kv_ex_kernel(const float* __restrict__ q,
                                           const half* __restrict__ k_cache,
                                           const half* __restrict__ v_cache,
                                           float* __restrict__ out,
                                           int n_heads, int n_kv_heads,
                                           int start_t, int seq_len, float scale,
                                           int kv_cap) {
    const int q_head = blockIdx.x;
    const int kv_group = n_heads / n_kv_heads;
    const int kv_head = q_head / kv_group;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    constexpr int kElemsPerLane = kHeadDim / 32;

    const float* qh = q + static_cast<size_t>(q_head) * kHeadDim;
    float q_reg[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) q_reg[e] = qh[lane + e * 32];

    float m_local = -FLT_MAX;
    float l_local = 0.0f;
    float o_local[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) o_local[e] = 0.0f;

    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * kHeadDim;
    const size_t kv_off = static_cast<size_t>(kv_head) * kHeadDim;

    for (int t = start_t + wid; t < seq_len; t += kWarps) {
        const int slot = (kv_cap > 0) ? (t % kv_cap) : t;
        const half* kh = k_cache + static_cast<size_t>(slot) * kv_stride + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            dot = fmaf(q_reg[e], __half2float(kh[lane + e * 32]), dot);
        }
        dot = warp_sum(dot);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

        const float m_new = fmaxf(m_local, score);
        const float alpha = __expf(m_local - m_new);
        const float p = __expf(score - m_new);
        l_local = l_local * alpha + p;

        const half* vh = v_cache + static_cast<size_t>(slot) * kv_stride + kv_off;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            o_local[e] = fmaf(p, __half2float(vh[lane + e * 32]), o_local[e] * alpha);
        }
        m_local = m_new;
    }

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

    for (int d = threadIdx.x; d < kHeadDim; d += blockDim.x) {
        float m_global = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) m_global = fmaxf(m_global, sm_m[w]);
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

void launch_gqa_decode_f16kv_ex(const float* q, const half* k_cache, const half* v_cache,
                                float* out, int n_heads, int n_kv_heads, int head_dim,
                                int start_t, int seq_len, float attn_scale,
                                int kv_cap, cudaStream_t stream) {
    const float scale = (attn_scale > 0.0f) ? attn_scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    constexpr int kWarps = 4;
    if (head_dim == 64) {
        gqa_decode_f16kv_ex_kernel<64, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, start_t, seq_len, scale, kv_cap);
    } else if (head_dim == 128) {
        gqa_decode_f16kv_ex_kernel<128, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, start_t, seq_len, scale, kv_cap);
    } else if (head_dim == 256) {
        gqa_decode_f16kv_ex_kernel<256, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, start_t, seq_len, scale, kv_cap);
    } else if (head_dim == 512) {
        gqa_decode_f16kv_ex_kernel<512, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, start_t, seq_len, scale, kv_cap);
    }
}

template <int kHeadDim, int kWarps>
__global__ void gqa_decode_f16kv_ex_dev_kernel(const float* __restrict__ q,
                                               const half* __restrict__ k_cache,
                                               const half* __restrict__ v_cache,
                                               float* __restrict__ out,
                                               int n_heads, int n_kv_heads,
                                               const int* __restrict__ d_pos,
                                               int sliding_window, float scale,
                                               int kv_cap) {
    const int seq_len = (*d_pos) + 1;
    const int start_t = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
    const int q_head = blockIdx.x;
    const int kv_group = n_heads / n_kv_heads;
    const int kv_head = q_head / kv_group;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    constexpr int kElemsPerLane = kHeadDim / 32;

    const float* qh = q + static_cast<size_t>(q_head) * kHeadDim;
    float q_reg[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) q_reg[e] = qh[lane + e * 32];

    float m_local = -FLT_MAX;
    float l_local = 0.0f;
    float o_local[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) o_local[e] = 0.0f;

    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * kHeadDim;
    const size_t kv_off = static_cast<size_t>(kv_head) * kHeadDim;

    for (int t = start_t + wid; t < seq_len; t += kWarps) {
        const int slot = (kv_cap > 0) ? (t % kv_cap) : t;
        const half* kh = k_cache + static_cast<size_t>(slot) * kv_stride + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            dot = fmaf(q_reg[e], __half2float(kh[lane + e * 32]), dot);
        }
        dot = warp_sum(dot);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

        const float m_new = fmaxf(m_local, score);
        const float alpha = __expf(m_local - m_new);
        const float p = __expf(score - m_new);
        l_local = l_local * alpha + p;

        const half* vh = v_cache + static_cast<size_t>(slot) * kv_stride + kv_off;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            o_local[e] = fmaf(p, __half2float(vh[lane + e * 32]), o_local[e] * alpha);
        }
        m_local = m_new;
    }

    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];
    __shared__ float sm_o[kWarps][kHeadDim];

    if (lane == 0) {
        sm_m[wid] = m_local;
        sm_l[wid] = l_local;
    }
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) sm_o[wid][lane + e * 32] = o_local[e];
    __syncthreads();

    for (int d = threadIdx.x; d < kHeadDim; d += blockDim.x) {
        float m_global = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) m_global = fmaxf(m_global, sm_m[w]);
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

void launch_gqa_decode_f16kv_ex_dev(const float* q, const half* k_cache, const half* v_cache,
                                    float* out, int n_heads, int n_kv_heads, int head_dim,
                                    const int* d_pos, int sliding_window, float attn_scale,
                                    int kv_cap, cudaStream_t stream) {
    const float scale = (attn_scale > 0.0f) ? attn_scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    constexpr int kWarps = 4;
    if (head_dim == 64) {
        gqa_decode_f16kv_ex_dev_kernel<64, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, d_pos, sliding_window, scale, kv_cap);
    } else if (head_dim == 128) {
        gqa_decode_f16kv_ex_dev_kernel<128, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, d_pos, sliding_window, scale, kv_cap);
    } else if (head_dim == 256) {
        gqa_decode_f16kv_ex_dev_kernel<256, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, d_pos, sliding_window, scale, kv_cap);
    } else if (head_dim == 512) {
        gqa_decode_f16kv_ex_dev_kernel<512, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, v_cache, out, n_heads, n_kv_heads, d_pos, sliding_window, scale, kv_cap);
    }
}

template <int kHeadDim, int kWarps>
__global__ void gqa_decode_q8kv_ex_kernel(const float* __restrict__ q,
                                          const int8_t* __restrict__ k_cache,
                                          const half* __restrict__ k_scale,
                                          const int8_t* __restrict__ v_cache,
                                          const half* __restrict__ v_scale,
                                          float* __restrict__ out,
                                          int n_heads, int n_kv_heads,
                                          int start_t, int seq_len, float scale,
                                          int kv_cap) {
    const int q_head = blockIdx.x;
    const int kv_group = n_heads / n_kv_heads;
    const int kv_head = q_head / kv_group;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    constexpr int kElemsPerLane = kHeadDim / 32;

    const float* qh = q + static_cast<size_t>(q_head) * kHeadDim;
    float q_reg[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) q_reg[e] = qh[lane + e * 32];

    float m_local = -FLT_MAX;
    float l_local = 0.0f;
    float o_local[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) o_local[e] = 0.0f;

    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * kHeadDim;
    const size_t kv_off = static_cast<size_t>(kv_head) * kHeadDim;

    for (int t = start_t + wid; t < seq_len; t += kWarps) {
        const int slot = (kv_cap > 0) ? (t % kv_cap) : t;
        const size_t sc_idx = static_cast<size_t>(slot) * n_kv_heads + kv_head;
        const float ks = __half2float(k_scale[sc_idx]);
        const int8_t* kh = k_cache + static_cast<size_t>(slot) * kv_stride + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            dot = fmaf(q_reg[e], static_cast<float>(kh[lane + e * 32]), dot);
        }
        dot = warp_sum(dot);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * ks * scale;

        const float m_new = fmaxf(m_local, score);
        const float alpha = __expf(m_local - m_new);
        const float p = __expf(score - m_new);
        l_local = l_local * alpha + p;

        const float pv = p * __half2float(v_scale[sc_idx]);
        const int8_t* vh = v_cache + static_cast<size_t>(slot) * kv_stride + kv_off;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            o_local[e] = fmaf(pv, static_cast<float>(vh[lane + e * 32]), o_local[e] * alpha);
        }
        m_local = m_new;
    }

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

    for (int d = threadIdx.x; d < kHeadDim; d += blockDim.x) {
        float m_global = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) m_global = fmaxf(m_global, sm_m[w]);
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

void launch_gqa_decode_q8kv_ex(const float* q,
                               const int8_t* k_cache, const half* k_scale,
                               const int8_t* v_cache, const half* v_scale,
                               float* out, int n_heads, int n_kv_heads, int head_dim,
                               int start_t, int seq_len, float attn_scale,
                               int kv_cap, cudaStream_t stream) {
    const float scale = (attn_scale > 0.0f) ? attn_scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    constexpr int kWarps = 4;
    if (head_dim == 64) {
        gqa_decode_q8kv_ex_kernel<64, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, start_t, seq_len, scale, kv_cap);
    } else if (head_dim == 128) {
        gqa_decode_q8kv_ex_kernel<128, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, start_t, seq_len, scale, kv_cap);
    } else if (head_dim == 256) {
        gqa_decode_q8kv_ex_kernel<256, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, start_t, seq_len, scale, kv_cap);
    } else if (head_dim == 512) {
        gqa_decode_q8kv_ex_kernel<512, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, start_t, seq_len, scale, kv_cap);
    }
}

template <int kHeadDim, int kWarps>
__global__ void gqa_decode_q8kv_ex_dev_kernel(const float* __restrict__ q,
                                              const int8_t* __restrict__ k_cache,
                                              const half* __restrict__ k_scale,
                                              const int8_t* __restrict__ v_cache,
                                              const half* __restrict__ v_scale,
                                              float* __restrict__ out,
                                              int n_heads, int n_kv_heads,
                                              const int* __restrict__ d_pos,
                                              int sliding_window, float scale,
                                              int kv_cap) {
    const int seq_len = (*d_pos) + 1;
    const int start_t = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;
    const int q_head = blockIdx.x;
    const int kv_group = n_heads / n_kv_heads;
    const int kv_head = q_head / kv_group;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    constexpr int kElemsPerLane = kHeadDim / 32;

    const float* qh = q + static_cast<size_t>(q_head) * kHeadDim;
    float q_reg[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) q_reg[e] = qh[lane + e * 32];

    float m_local = -FLT_MAX;
    float l_local = 0.0f;
    float o_local[kElemsPerLane];
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) o_local[e] = 0.0f;

    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * kHeadDim;
    const size_t kv_off = static_cast<size_t>(kv_head) * kHeadDim;

    for (int t = start_t + wid; t < seq_len; t += kWarps) {
        const int slot = (kv_cap > 0) ? (t % kv_cap) : t;
        const size_t sc_idx = static_cast<size_t>(slot) * n_kv_heads + kv_head;
        const float ks = __half2float(k_scale[sc_idx]);
        const int8_t* kh = k_cache + static_cast<size_t>(slot) * kv_stride + kv_off;
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            dot = fmaf(q_reg[e], static_cast<float>(kh[lane + e * 32]), dot);
        }
        dot = warp_sum(dot);
        const float score = __shfl_sync(0xffffffffu, dot, 0) * ks * scale;

        const float m_new = fmaxf(m_local, score);
        const float alpha = __expf(m_local - m_new);
        const float p = __expf(score - m_new);
        l_local = l_local * alpha + p;

        const float pv = p * __half2float(v_scale[sc_idx]);
        const int8_t* vh = v_cache + static_cast<size_t>(slot) * kv_stride + kv_off;
#pragma unroll
        for (int e = 0; e < kElemsPerLane; ++e) {
            o_local[e] = fmaf(pv, static_cast<float>(vh[lane + e * 32]), o_local[e] * alpha);
        }
        m_local = m_new;
    }

    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];
    __shared__ float sm_o[kWarps][kHeadDim];

    if (lane == 0) {
        sm_m[wid] = m_local;
        sm_l[wid] = l_local;
    }
#pragma unroll
    for (int e = 0; e < kElemsPerLane; ++e) sm_o[wid][lane + e * 32] = o_local[e];
    __syncthreads();

    for (int d = threadIdx.x; d < kHeadDim; d += blockDim.x) {
        float m_global = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) m_global = fmaxf(m_global, sm_m[w]);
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

void launch_gqa_decode_q8kv_ex_dev(const float* q,
                                   const int8_t* k_cache, const half* k_scale,
                                   const int8_t* v_cache, const half* v_scale,
                                   float* out, int n_heads, int n_kv_heads, int head_dim,
                                   const int* d_pos, int sliding_window, float attn_scale,
                                   int kv_cap, cudaStream_t stream) {
    const float scale = (attn_scale > 0.0f) ? attn_scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    constexpr int kWarps = 4;
    if (head_dim == 64) {
        gqa_decode_q8kv_ex_dev_kernel<64, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, d_pos, sliding_window, scale, kv_cap);
    } else if (head_dim == 128) {
        gqa_decode_q8kv_ex_dev_kernel<128, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, d_pos, sliding_window, scale, kv_cap);
    } else if (head_dim == 256) {
        gqa_decode_q8kv_ex_dev_kernel<256, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, d_pos, sliding_window, scale, kv_cap);
    } else if (head_dim == 512) {
        gqa_decode_q8kv_ex_dev_kernel<512, kWarps><<<n_heads, kWarps * 32, 0, stream>>>(
            q, k_cache, k_scale, v_cache, v_scale, out, n_heads, n_kv_heads, d_pos, sliding_window, scale, kv_cap);
    }
}

__global__ void moe_router_topk_scaled_f32_kernel(const float* __restrict__ logits,
                                                  int n_experts, int top_k,
                                                  bool norm_weights,
                                                  const float* __restrict__ expert_scales,
                                                  int* __restrict__ out_ids,
                                                  float* __restrict__ out_weights) {
    __shared__ float probs[256];
    const int lane = threadIdx.x;

    float local_max = -FLT_MAX;
    for (int e = lane; e < n_experts; e += 32) local_max = fmaxf(local_max, logits[e]);
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
    }

    float local_sum = 0.0f;
    for (int e = lane; e < n_experts; e += 32) {
        const float p = expf(logits[e] - local_max);
        probs[e] = p;
        local_sum += p;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
    }
    const float inv_sum = 1.0f / local_sum;
    for (int e = lane; e < n_experts; e += 32) probs[e] *= inv_sum;
    __syncwarp();

    if (lane == 0) {
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_p = -1.0f;
            for (int e = 0; e < n_experts; ++e) {
                if (probs[e] > best_p) {
                    best_p = probs[e];
                    best_e = e;
                }
            }
            out_ids[k] = best_e;
            out_weights[k] = best_p;
            w_sum += best_p;
            probs[best_e] = -1.0f;
        }
        if (norm_weights && w_sum > 0.0f) {
            const float inv_w = 1.0f / w_sum;
            for (int k = 0; k < top_k; ++k) out_weights[k] *= inv_w;
        }
        if (expert_scales != nullptr) {
            for (int k = 0; k < top_k; ++k) {
                out_weights[k] *= expert_scales[out_ids[k]];
            }
        }
    }
}

void launch_moe_router_topk_scaled_f32(const float* logits, int n_experts, int top_k,
                                       bool norm_weights, const float* expert_scales,
                                       int* out_ids, float* out_weights,
                                       cudaStream_t stream) {
    moe_router_topk_scaled_f32_kernel<<<1, 32, 0, stream>>>(
        logits, n_experts, top_k, norm_weights, expert_scales, out_ids, out_weights);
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

void moe_router_topk_cpu_ref(const float* logits, int n_experts, int top_k,
                             bool norm_weights, int* out_ids, float* out_weights) {
    double max_l = -1e30;
    for (int e = 0; e < n_experts; ++e) {
        if (logits[e] > max_l) max_l = logits[e];
    }
    std::vector<double> probs(n_experts);
    double sum = 0.0;
    for (int e = 0; e < n_experts; ++e) {
        probs[e] = std::exp(static_cast<double>(logits[e]) - max_l);
        sum += probs[e];
    }
    for (int e = 0; e < n_experts; ++e) probs[e] /= sum;

    double w_sum = 0.0;
    for (int k = 0; k < top_k; ++k) {
        int best_e = 0;
        double best_p = -1.0;
        for (int e = 0; e < n_experts; ++e) {
            if (probs[e] > best_p) {
                best_p = probs[e];
                best_e = e;
            }
        }
        out_ids[k] = best_e;
        out_weights[k] = static_cast<float>(best_p);
        w_sum += best_p;
        probs[best_e] = -1.0;
    }
    if (norm_weights && w_sum > 0.0) {
        for (int k = 0; k < top_k; ++k) {
            out_weights[k] = static_cast<float>(out_weights[k] / w_sum);
        }
    }
}

}  // namespace emberlite
