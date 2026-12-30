#include "emberlite/q4_0.cuh"
#include "emberlite/cuda_check.cuh"
#include "emberlite/iq_tables.cuh"

#include <cmath>
#include <cstring>

namespace emberlite {

// =============================================================================
// Host reference helpers
// =============================================================================

void quantize_row_q4_0_ref(const float* src, block_q4_0* dst, int k) {
    const int nb = k / QK4_0;
    for (int i = 0; i < nb; ++i) {
        const float* blk = src + i * QK4_0;
        float max_v = 0.0f;
        float max_abs = 0.0f;
        for (int j = 0; j < QK4_0; ++j) {
            float v = blk[j];
            float av = std::fabs(v);
            if (av > max_abs) {
                max_abs = av;
                max_v = v;
            }
        }
        const float d = max_v / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

        dst[i].d = __float2half(d);
        for (int j = 0; j < QK4_0 / 2; ++j) {
            int xi0 = static_cast<int>(std::floor(blk[j] * id + 8.5f));
            int xi1 = static_cast<int>(std::floor(blk[j + QK4_0 / 2] * id + 8.5f));
            if (xi0 < 0) xi0 = 0;
            if (xi0 > 15) xi0 = 15;
            if (xi1 < 0) xi1 = 0;
            if (xi1 > 15) xi1 = 15;
            dst[i].qs[j] = static_cast<uint8_t>(xi0 | (xi1 << 4));
        }
    }
}

void dequant_row_q4_0_to_fp16_ref(const block_q4_0* src, half* dst, int k) {
    const int nb = k / QK4_0;
    for (int i = 0; i < nb; ++i) {
        const float d = __half2float(src[i].d);
        for (int j = 0; j < QK4_0 / 2; ++j) {
            const uint8_t q = src[i].qs[j];
            const float v0 = (static_cast<int>(q & 0x0F) - 8) * d;
            const float v1 = (static_cast<int>(q >> 4) - 8) * d;
            dst[i * QK4_0 + j] = __float2half(v0);
            dst[i * QK4_0 + j + QK4_0 / 2] = __float2half(v1);
        }
    }
}

void gemv_q4_0_cpu_ref(const block_q4_0* W, const float* x, float* y, int M, int K) {
    const int nb = K / QK4_0;
    for (int row = 0; row < M; ++row) {
        const block_q4_0* row_ptr = W + static_cast<size_t>(row) * nb;
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const float d = __half2float(row_ptr[b].d);
            const float* xb = x + b * QK4_0;
            float sum = 0.0f;
            for (int j = 0; j < QK4_0 / 2; ++j) {
                const uint8_t q = row_ptr[b].qs[j];
                sum += static_cast<float>(static_cast<int>(q & 0x0F) - 8) * xb[j];
                sum += static_cast<float>(static_cast<int>(q >> 4) - 8) * xb[j + QK4_0 / 2];
            }
            acc += static_cast<double>(d) * static_cast<double>(sum);
        }
        y[row] = static_cast<float>(acc);
    }
}

// =============================================================================
// Device helpers
// =============================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

// Safely loads 4 bytes from a 2-byte-aligned address inside block_q4_0::qs.
// Odd block indices sit at byte offset 18*b+2, which is NOT 4-byte aligned.
__device__ __forceinline__ uint32_t load_u32_unaligned2(const uint8_t* ptr) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
    return static_cast<uint32_t>(p16[0]) | (static_cast<uint32_t>(p16[1]) << 16);
}

// =============================================================================
// Kernel 1: Naive FP16 GEMV (1 thread per output row -> uncoalesced baseline)
// =============================================================================

__global__ void gemv_fp16_naive_kernel(const half* __restrict__ W,
                                       const float* __restrict__ x,
                                       float* __restrict__ y,
                                       int M, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const half* row_ptr = W + static_cast<size_t>(row) * K;
    float sum = 0.0f;
    for (int col = 0; col < K; ++col) {
        sum += __half2float(row_ptr[col]) * x[col];
    }
    y[row] = sum;
}

void launch_gemv_fp16_naive(const half* W, const float* x, float* y,
                            int M, int K, cudaStream_t stream) {
    constexpr int kThreads = 256;
    const int blocks = (M + kThreads - 1) / kThreads;
    gemv_fp16_naive_kernel<<<blocks, kThreads, 0, stream>>>(W, x, y, M, K);
}

// =============================================================================
// Kernel 2: Fused Q4_0 Warp-per-row GEMV (FP32 FMA + warp shuffle reduction)
// =============================================================================

template <int kWarpsPerBlock>
__global__ void gemv_q4_0_warp_f32_kernel(const block_q4_0* __restrict__ W,
                                          const float* __restrict__ x,
                                          float* __restrict__ y,
                                          int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= M) return;

    const block_q4_0* row_ptr = W + static_cast<size_t>(row) * nb;
    float acc = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q4_0 blk = row_ptr[b];
        const float d = __half2float(blk.d);
        const float* xb = x + b * QK4_0;
        float sum = 0.0f;

#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = blk.qs[j];
            const float v0 = static_cast<float>(static_cast<int>(q & 0x0F) - 8);
            const float v1 = static_cast<float>(static_cast<int>(q >> 4) - 8);
            sum = fmaf(v0, xb[j], sum);
            sum = fmaf(v1, xb[j + 16], sum);
        }
        acc = fmaf(d, sum, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

void launch_gemv_q4_0_warp_f32(const block_q4_0* W, const float* x, float* y,
                               int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    const int nb = K / QK4_0;
    const int blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    gemv_q4_0_warp_f32_kernel<kWarpsPerBlock>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x, y, M, nb);
}

// =============================================================================
// Kernel 3a: Quantize activation vector x (FP32) -> Q8_1 (36B/32 elements)
// =============================================================================

__global__ void quantize_x_q8_1_kernel(const float* __restrict__ x,
                                       block_q8_1* __restrict__ x_q8,
                                       int nb) {
    const int blk_idx = blockIdx.x;
    if (blk_idx >= nb) return;
    const int lane = threadIdx.x;

    const float v = x[blk_idx * QK8_1 + lane];
    float max_abs = warp_reduce_max(fabsf(v));
    // Broadcast block max from lane 0 to all lanes in the warp
    max_abs = __shfl_sync(0xffffffffu, max_abs, 0);
    const float d = max_abs / 127.0f;
    const float id = (max_abs > 0.0f) ? (127.0f / max_abs) : 0.0f;

    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    const int sum_q = static_cast<int>(warp_reduce_sum(static_cast<float>(q)));

    x_q8[blk_idx].qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        // ds.x = scale, ds.y = scale * sum(q) (used for O(1) -8 zero-point fixup)
        x_q8[blk_idx].ds = __floats2half2_rn(d, d * static_cast<float>(sum_q));
    }
}

void launch_quantize_x_q8_1(const float* x, block_q8_1* x_q8,
                            int K, cudaStream_t stream) {
    const int nb = K / QK8_1;
    quantize_x_q8_1_kernel<<<nb, 32, 0, stream>>>(x, x_q8, nb);
}

// =============================================================================
// Kernel 3b: Fused Q4_0 x Q8_1 Ampere __dp4a GEMV (2 rows/warp, uint16-safe)
// =============================================================================

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void gemv_q4_0_q8_1_dp4a_kernel(const block_q4_0* __restrict__ W,
                                           const block_q8_1* __restrict__ x_q8,
                                           float* __restrict__ y,
                                           int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        acc[r] = 0.0f;
    }

    for (int b = lane; b < nb; b += 32) {
        // block_q8_1 is 36 bytes -> 4-byte aligned, safe for int32 loads.
        const block_q8_1 xb = x_q8[b];
        const float2 ds_x = __half22float2(xb.ds);
        const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
        const int32_t xq0 = xq[0];
        const int32_t xq1 = xq[1];
        const int32_t xq2 = xq[2];
        const int32_t xq3 = xq[3];
        const int32_t xq4 = xq[4];
        const int32_t xq5 = xq[5];
        const int32_t xq6 = xq[6];
        const int32_t xq7 = xq[7];

#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                const block_q4_0* wb = W + static_cast<size_t>(row) * nb + b;
                const float d_w = __half2float(wb->d);

                // Safe 2-byte aligned loads packed into 32-bit registers
                const uint32_t q0 = load_u32_unaligned2(wb->qs + 0);
                const uint32_t q1 = load_u32_unaligned2(wb->qs + 4);
                const uint32_t q2 = load_u32_unaligned2(wb->qs + 8);
                const uint32_t q3 = load_u32_unaligned2(wb->qs + 12);

                // Low nibbles -> weights [0..15] (unsigned 0..15)
                int dot = 0;
                dot = __dp4a(static_cast<int>(q0 & 0x0F0F0F0Fu), xq0, dot);
                dot = __dp4a(static_cast<int>(q1 & 0x0F0F0F0Fu), xq1, dot);
                dot = __dp4a(static_cast<int>(q2 & 0x0F0F0F0Fu), xq2, dot);
                dot = __dp4a(static_cast<int>(q3 & 0x0F0F0F0Fu), xq3, dot);

                // High nibbles -> weights [16..31] (unsigned 0..15)
                dot = __dp4a(static_cast<int>((q0 >> 4) & 0x0F0F0F0Fu), xq4, dot);
                dot = __dp4a(static_cast<int>((q1 >> 4) & 0x0F0F0F0Fu), xq5, dot);
                dot = __dp4a(static_cast<int>((q2 >> 4) & 0x0F0F0F0Fu), xq6, dot);
                dot = __dp4a(static_cast<int>((q3 >> 4) & 0x0F0F0F0Fu), xq7, dot);

                // Algebraic -8 zero-point correction in O(1):
                // sum((u4 - 8) * q8) * d_w * d_x = d_w * (d_x * dot - 8 * (d_x * sum(q8)))
                acc[r] = fmaf(d_w, fmaf(ds_x.x, static_cast<float>(dot), -8.0f * ds_x.y), acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) {
            y[row0 + r] = val;
        }
    }
}

void launch_gemv_q4_0_q8_1_dp4a(const block_q4_0* W, const block_q8_1* x_q8,
                                float* y, int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerWarp = 2;
    const int nb = K / QK4_0;
    const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
    const int blocks = (M + rows_per_block - 1) / rows_per_block;
    gemv_q4_0_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x_q8, y, M, nb);
}

// =============================================================================
// Kernel 3b: Fused Q4_1 x Q8_1 Ampere __dp4a GEMV (4-byte aligned, 20B/block)
// =============================================================================

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void gemv_q4_1_q8_1_dp4a_kernel(const block_q4_1* __restrict__ W,
                                           const block_q8_1* __restrict__ x_q8,
                                           float* __restrict__ y,
                                           int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1 xb = x_q8[b];
        const float2 ds_x = __half22float2(xb.ds);
        const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
        const int xq0 = xq[0], xq1 = xq[1], xq2 = xq[2], xq3 = xq[3];
        const int xq4 = xq[4], xq5 = xq[5], xq6 = xq[6], xq7 = xq[7];

#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                const block_q4_1* wb = W + static_cast<size_t>(row) * nb + b;
                const float2 dm_w = __half22float2(wb->dm);
                const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(wb->qs);
                const uint32_t q0 = qs32[0], q1 = qs32[1], q2 = qs32[2], q3 = qs32[3];

                int dot = 0;
                dot = __dp4a(static_cast<int>(q0 & 0x0F0F0F0Fu), xq0, dot);
                dot = __dp4a(static_cast<int>(q1 & 0x0F0F0F0Fu), xq1, dot);
                dot = __dp4a(static_cast<int>(q2 & 0x0F0F0F0Fu), xq2, dot);
                dot = __dp4a(static_cast<int>(q3 & 0x0F0F0F0Fu), xq3, dot);
                dot = __dp4a(static_cast<int>((q0 >> 4) & 0x0F0F0F0Fu), xq4, dot);
                dot = __dp4a(static_cast<int>((q1 >> 4) & 0x0F0F0F0Fu), xq5, dot);
                dot = __dp4a(static_cast<int>((q2 >> 4) & 0x0F0F0F0Fu), xq6, dot);
                dot = __dp4a(static_cast<int>((q3 >> 4) & 0x0F0F0F0Fu), xq7, dot);

                acc[r] = fmaf(dm_w.x * ds_x.x, static_cast<float>(dot),
                              fmaf(dm_w.y, ds_x.y, acc[r]));
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

void launch_gemv_q4_1_q8_1_dp4a(const block_q4_1* W, const block_q8_1* x_q8,
                                float* y, int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerWarp = 2;
    const int nb = K / QK4_0;
    const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
    const int blocks = (M + rows_per_block - 1) / rows_per_block;
    gemv_q4_1_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x_q8, y, M, nb);
}

// =============================================================================
// Kernel 3c: Fused Q5_0 x Q8_1 Ampere __dp4a GEMV (22B/32 weights, 2B aligned)
// =============================================================================

void gemv_q5_0_cpu_ref(const block_q5_0* W, const float* x, float* y, int M, int K) {
    const int nb = K / QK4_0;
    for (int row = 0; row < M; ++row) {
        double sum = 0.0;
        const block_q5_0* rptr = W + static_cast<size_t>(row) * nb;
        for (int b = 0; b < nb; ++b) {
            const block_q5_0& blk = rptr[b];
            const double d = static_cast<double>(__half2float(blk.d));
            uint32_t qh = static_cast<uint32_t>(blk.qh[0]) |
                          (static_cast<uint32_t>(blk.qh[1]) << 8) |
                          (static_cast<uint32_t>(blk.qh[2]) << 16) |
                          (static_cast<uint32_t>(blk.qh[3]) << 24);
            const float* xb = x + b * QK4_0;
            for (int j = 0; j < 16; ++j) {
                const int xh_0 = ((qh >> j) & 1u) << 4;
                const int xh_1 = ((qh >> (j + 16)) & 1u) << 4;
                const int q0 = ((blk.qs[j] & 0x0F) | xh_0) - 16;
                const int q1 = ((blk.qs[j] >> 4) | xh_1) - 16;
                sum += d * (q0 * static_cast<double>(xb[j]) + q1 * static_cast<double>(xb[j + 16]));
            }
        }
        y[row] = static_cast<float>(sum);
    }
}

__device__ __forceinline__ uint32_t unpack_4bits_to_bit4(uint32_t mask4) {
    // Converts 4 bits (b0,b1,b2,b3) into 4 bytes where each byte is (bi ? 16 : 0).
    return ((mask4 & 1u) << 4) |
           ((mask4 & 2u) << 11) |
           ((mask4 & 4u) << 18) |
           ((mask4 & 8u) << 25);
}

__device__ __forceinline__ float dot_q5_0_block_q8_1(const block_q5_0* __restrict__ wb,
                                                     const block_q8_1& xb) {
    const float d_w = __half2float(wb->d);
    const float2 ds_x = __half22float2(xb.ds);
    const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);

    const uint32_t qh = load_u32_unaligned2(wb->qh);
    const uint32_t q0 = load_u32_unaligned2(wb->qs + 0);
    const uint32_t q1 = load_u32_unaligned2(wb->qs + 4);
    const uint32_t q2 = load_u32_unaligned2(wb->qs + 8);
    const uint32_t q3 = load_u32_unaligned2(wb->qs + 12);

    int dot = 0;
    dot = __dp4a(static_cast<int>((q0 & 0x0F0F0F0Fu) | unpack_4bits_to_bit4(qh >> 0)), xq[0], dot);
    dot = __dp4a(static_cast<int>((q1 & 0x0F0F0F0Fu) | unpack_4bits_to_bit4(qh >> 4)), xq[1], dot);
    dot = __dp4a(static_cast<int>((q2 & 0x0F0F0F0Fu) | unpack_4bits_to_bit4(qh >> 8)), xq[2], dot);
    dot = __dp4a(static_cast<int>((q3 & 0x0F0F0F0Fu) | unpack_4bits_to_bit4(qh >> 12)), xq[3], dot);

    dot = __dp4a(static_cast<int>(((q0 >> 4) & 0x0F0F0F0Fu) | unpack_4bits_to_bit4(qh >> 16)), xq[4], dot);
    dot = __dp4a(static_cast<int>(((q1 >> 4) & 0x0F0F0F0Fu) | unpack_4bits_to_bit4(qh >> 20)), xq[5], dot);
    dot = __dp4a(static_cast<int>(((q2 >> 4) & 0x0F0F0F0Fu) | unpack_4bits_to_bit4(qh >> 24)), xq[6], dot);
    dot = __dp4a(static_cast<int>(((q3 >> 4) & 0x0F0F0F0Fu) | unpack_4bits_to_bit4(qh >> 28)), xq[7], dot);

    return d_w * fmaf(ds_x.x, static_cast<float>(dot), -16.0f * ds_x.y);
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void gemv_q5_0_q8_1_dp4a_kernel(const block_q5_0* __restrict__ W,
                                           const block_q8_1* __restrict__ x_q8,
                                           float* __restrict__ y,
                                           int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1 xb = x_q8[b];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_q5_0_block_q8_1(W + static_cast<size_t>(row) * nb + b, xb);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

void launch_gemv_q5_0_q8_1_dp4a(const block_q5_0* W, const block_q8_1* x_q8,
                                float* y, int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerWarp = 2;
    const int nb = K / QK4_0;
    const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
    const int blocks = (M + rows_per_block - 1) / rows_per_block;
    gemv_q5_0_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x_q8, y, M, nb);
}

// =============================================================================
// Kernel 4: Coalesced FP16 / FP32 Warp-per-row GEMV
// =============================================================================

template <int kWarpsPerBlock>
__global__ void gemv_fp16_warp_f32_kernel(const half* __restrict__ W,
                                          const float* __restrict__ x,
                                          float* __restrict__ y,
                                          int M, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= M) return;

    const half* row_ptr = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int col = lane; col < K; col += 32) {
        acc = fmaf(__half2float(row_ptr[col]), x[col], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

void launch_gemv_fp16_warp_f32(const half* W, const float* x, float* y,
                               int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    const int blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    gemv_fp16_warp_f32_kernel<kWarpsPerBlock>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x, y, M, K);
}

template <int kWarpsPerBlock>
__global__ void gemv_f32_warp_kernel(const float* __restrict__ W,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     int M, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= M) return;

    const float* row_ptr = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int col = lane; col < K; col += 32) {
        acc = fmaf(row_ptr[col], x[col], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

void launch_gemv_f32_warp(const float* W, const float* x, float* y,
                          int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    const int blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    gemv_f32_warp_kernel<kWarpsPerBlock>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x, y, M, K);
}

// =============================================================================
// Kernel 5: Fused Q8_0 x Q8_1 Ampere __dp4a GEMV (2-byte aligned safe)
// =============================================================================

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void gemv_q8_0_q8_1_dp4a_kernel(const block_q8_0* __restrict__ W,
                                           const block_q8_1* __restrict__ x_q8,
                                           float* __restrict__ y,
                                           int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1 xb = x_q8[b];
        const float d_x = __half2float(xb.ds.x);
        const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);

#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                const block_q8_0* wb = W + static_cast<size_t>(row) * nb + b;
                const float d_w = __half2float(wb->d);
                const uint8_t* wqs = reinterpret_cast<const uint8_t*>(wb->qs);
                int dot = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int w4 = static_cast<int>(load_u32_unaligned2(wqs + i * 4));
                    dot = __dp4a(w4, xq[i], dot);
                }
                acc[r] = fmaf(d_w * d_x, static_cast<float>(dot), acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

void launch_gemv_q8_0_q8_1_dp4a(const block_q8_0* W, const block_q8_1* x_q8,
                                float* y, int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerWarp = 2;
    const int nb = K / QK8_0;
    const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
    const int blocks = (M + rows_per_block - 1) / rows_per_block;
    gemv_q8_0_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x_q8, y, M, nb);
}

// =============================================================================
// Kernel 5b: Fused Q4_K x Q8_1 Ampere __dp4a GEMV (144B/256 weights, 4B aligned)
// =============================================================================

__device__ __host__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q,
                                                          uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void gemv_q4_k_cpu_ref(const block_q4_K* W, const float* x, float* y, int M, int K) {
    const int nb = K / QK_K;
    for (int row = 0; row < M; ++row) {
        double sum = 0.0;
        const block_q4_K* rptr = W + static_cast<size_t>(row) * nb;
        for (int b = 0; b < nb; ++b) {
            const block_q4_K& blk = rptr[b];
            const double d = static_cast<double>(__half2float(blk.dm.x));
            const double dmin = static_cast<double>(__half2float(blk.dm.y));
            const float* xb = x + b * QK_K;
            for (int c = 0; c < 4; ++c) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(2 * c, blk.scales, sc0, m0);
                get_scale_min_k4(2 * c + 1, blk.scales, sc1, m1);
                const double d0 = d * sc0, min0 = dmin * m0;
                const double d1 = d * sc1, min1 = dmin * m1;
                const uint8_t* q = blk.qs + c * 32;
                const float* xc = xb + c * 64;
                for (int l = 0; l < 32; ++l) {
                    const double w0 = d0 * static_cast<double>(q[l] & 0x0F) - min0;
                    const double w1 = d1 * static_cast<double>(q[l] >> 4) - min1;
                    sum += w0 * static_cast<double>(xc[l]) + w1 * static_cast<double>(xc[l + 32]);
                }
            }
        }
        y[row] = static_cast<float>(sum);
    }
}

__device__ __forceinline__ float dot_q4_k_block_q8_1(const block_q4_K* __restrict__ blk,
                                                     const block_q8_1* __restrict__ x_q8_8) {
    const float2 dm = __half22float2(blk->dm);
    const float d = dm.x;
    const float dmin = dm.y;
    float sum = 0.0f;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * c, blk->scales, sc0, m0);
        get_scale_min_k4(2 * c + 1, blk->scales, sc1, m1);

        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk->qs + c * 32);
        const block_q8_1& x0 = x_q8_8[2 * c];
        const block_q8_1& x1 = x_q8_8[2 * c + 1];
        const float2 ds0 = __half22float2(x0.ds);
        const float2 ds1 = __half22float2(x1.ds);
        const int32_t* xq0 = reinterpret_cast<const int32_t*>(x0.qs);
        const int32_t* xq1 = reinterpret_cast<const int32_t*>(x1.qs);

        int dot0 = 0;
        int dot1 = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t qv = q32[i];
            dot0 = __dp4a(static_cast<int>(qv & 0x0F0F0F0Fu), xq0[i], dot0);
            dot1 = __dp4a(static_cast<int>((qv >> 4) & 0x0F0F0F0Fu), xq1[i], dot1);
        }

        sum = fmaf(d * static_cast<float>(sc0) * ds0.x, static_cast<float>(dot0),
                   fmaf(-dmin * static_cast<float>(m0), ds0.y, sum));
        sum = fmaf(d * static_cast<float>(sc1) * ds1.x, static_cast<float>(dot1),
                   fmaf(-dmin * static_cast<float>(m1), ds1.y, sum));
    }
    return sum;
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void gemv_q4_k_q8_1_dp4a_kernel(const block_q4_K* __restrict__ W,
                                           const block_q8_1* __restrict__ x_q8,
                                           float* __restrict__ y,
                                           int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1* xb = x_q8 + b * 8;
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_q4_k_block_q8_1(W + static_cast<size_t>(row) * nb + b, xb);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

void launch_gemv_q4_k_q8_1_dp4a(const block_q4_K* W, const block_q8_1* x_q8,
                                float* y, int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerWarp = 2;
    const int nb = K / QK_K;
    const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
    const int blocks = (M + rows_per_block - 1) / rows_per_block;
    gemv_q4_k_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x_q8, y, M, nb);
}

// =============================================================================
// Kernel 5c: Fused Q5_K x Q8_1 Ampere __dp4a GEMV (176B/256 weights, 16B aligned)
// =============================================================================

void gemv_q5_k_cpu_ref(const block_q5_K* W, const float* x, float* y, int M, int K) {
    const int nb = K / QK_K;
    for (int row = 0; row < M; ++row) {
        double sum = 0.0;
        const block_q5_K* rptr = W + static_cast<size_t>(row) * nb;
        for (int b = 0; b < nb; ++b) {
            const block_q5_K& blk = rptr[b];
            const double d = static_cast<double>(__half2float(blk.dm.x));
            const double dmin = static_cast<double>(__half2float(blk.dm.y));
            const float* xb = x + b * QK_K;
            for (int c = 0; c < 4; ++c) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(2 * c, blk.scales, sc0, m0);
                get_scale_min_k4(2 * c + 1, blk.scales, sc1, m1);
                const double d0 = d * sc0, min0 = dmin * m0;
                const double d1 = d * sc1, min1 = dmin * m1;
                const uint8_t* q = blk.qs + c * 32;
                const float* xc = xb + c * 64;
                const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
                const uint8_t u2 = static_cast<uint8_t>(1u << (2 * c + 1));
                for (int l = 0; l < 32; ++l) {
                    const int q0 = (q[l] & 0x0F) + ((blk.qh[l] & u1) ? 16 : 0);
                    const int q1 = (q[l] >> 4) + ((blk.qh[l] & u2) ? 16 : 0);
                    sum += (d0 * q0 - min0) * static_cast<double>(xc[l]) +
                           (d1 * q1 - min1) * static_cast<double>(xc[l + 32]);
                }
            }
        }
        y[row] = static_cast<float>(sum);
    }
}

__device__ __forceinline__ float dot_q5_k_block_q8_1(const block_q5_K* __restrict__ blk,
                                                     const block_q8_1* __restrict__ x_q8_8) {
    const float2 dm = __half22float2(blk->dm);
    const float d = dm.x;
    const float dmin = dm.y;
    const uint32_t* qh32 = reinterpret_cast<const uint32_t*>(blk->qh);
    float sum = 0.0f;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * c, blk->scales, sc0, m0);
        get_scale_min_k4(2 * c + 1, blk->scales, sc1, m1);

        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk->qs + c * 32);
        const block_q8_1& x0 = x_q8_8[2 * c];
        const block_q8_1& x1 = x_q8_8[2 * c + 1];
        const float2 ds0 = __half22float2(x0.ds);
        const float2 ds1 = __half22float2(x1.ds);
        const int32_t* xq0 = reinterpret_cast<const int32_t*>(x0.qs);
        const int32_t* xq1 = reinterpret_cast<const int32_t*>(x1.qs);

        int dot0 = 0;
        int dot1 = 0;
        const int sh0 = 2 * c;
        const int sh1 = 2 * c + 1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t qv = q32[i];
            const uint32_t h4 = qh32[i];
            const uint32_t hi0 = ((h4 >> sh0) & 0x01010101u) << 4;
            const uint32_t hi1 = ((h4 >> sh1) & 0x01010101u) << 4;
            dot0 = __dp4a(static_cast<int>((qv & 0x0F0F0F0Fu) | hi0), xq0[i], dot0);
            dot1 = __dp4a(static_cast<int>(((qv >> 4) & 0x0F0F0F0Fu) | hi1), xq1[i], dot1);
        }

        sum = fmaf(d * static_cast<float>(sc0) * ds0.x, static_cast<float>(dot0),
                   fmaf(-dmin * static_cast<float>(m0), ds0.y, sum));
        sum = fmaf(d * static_cast<float>(sc1) * ds1.x, static_cast<float>(dot1),
                   fmaf(-dmin * static_cast<float>(m1), ds1.y, sum));
    }
    return sum;
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void gemv_q5_k_q8_1_dp4a_kernel(const block_q5_K* __restrict__ W,
                                           const block_q8_1* __restrict__ x_q8,
                                           float* __restrict__ y,
                                           int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1* xb = x_q8 + b * 8;
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_q5_k_block_q8_1(W + static_cast<size_t>(row) * nb + b, xb);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

void launch_gemv_q5_k_q8_1_dp4a(const block_q5_K* W, const block_q8_1* x_q8,
                                float* y, int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerWarp = 2;
    const int nb = K / QK_K;
    const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
    const int blocks = (M + rows_per_block - 1) / rows_per_block;
    gemv_q5_k_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x_q8, y, M, nb);
}

// =============================================================================
// Kernel 6: Fused Q6_K Warp-per-row GEMV (exact GGML Q6_K layout)
// =============================================================================

template <int kWarpsPerBlock>
__global__ void gemv_q6_k_warp_f32_kernel(const block_q6_K* __restrict__ W,
                                          const float* __restrict__ x,
                                          float* __restrict__ y,
                                          int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= M) return;

    const block_q6_K* row_ptr = W + static_cast<size_t>(row) * nb;
    float acc = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_q6_K* blk = row_ptr + b;
        const float d = __half2float(blk->d);
        const float* xb = x + b * QK_K;

        // 2 halves of 128 elements; each of 32 lanes handles 4 elements per half (8 total)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = blk->ql + n * 64;
            const uint8_t* qh = blk->qh + n * 32;
            const int8_t* sc = blk->scales + n * 8;
            const float* xn = xb + n * 128;

            const int l = lane;  // 0..31
            const int is = l >> 4;  // 0 or 1
            const int8_t q1 = static_cast<int8_t>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;

            float s = 0.0f;
            s = fmaf(static_cast<float>(sc[is + 0]) * static_cast<float>(q1), xn[l + 0], s);
            s = fmaf(static_cast<float>(sc[is + 2]) * static_cast<float>(q2), xn[l + 32], s);
            s = fmaf(static_cast<float>(sc[is + 4]) * static_cast<float>(q3), xn[l + 64], s);
            s = fmaf(static_cast<float>(sc[is + 6]) * static_cast<float>(q4), xn[l + 96], s);
            acc = fmaf(d, s, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

void launch_gemv_q6_k_warp_f32(const block_q6_K* W, const float* x, float* y,
                               int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    const int nb = K / QK_K;
    const int blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
    gemv_q6_k_warp_f32_kernel<kWarpsPerBlock>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x, y, M, nb);
}

// =============================================================================
// Kernel 6b: IQ4_NL, IQ2_XS, IQ3_XXS x Q8_1 __dp4a GEMV (2-byte aligned)
// =============================================================================

void gemv_iq4_nl_cpu_ref(const block_iq4_nl* W, const float* x, float* y, int M, int K) {
    const int nb = K / QK4_0;
    for (int row = 0; row < M; ++row) {
        const block_iq4_nl* row_ptr = W + static_cast<size_t>(row) * nb;
        double sum = 0.0;
        for (int b = 0; b < nb; ++b) {
            const double d = static_cast<double>(__half2float(row_ptr[b].d));
            const float* xb = x + b * QK4_0;
            for (int j = 0; j < QK4_0 / 2; ++j) {
                const uint8_t q = row_ptr[b].qs[j];
                sum += d * static_cast<double>(h_kvalues_iq4nl[q & 0x0F]) * static_cast<double>(xb[j]);
                sum += d * static_cast<double>(h_kvalues_iq4nl[q >> 4]) * static_cast<double>(xb[j + 16]);
            }
        }
        y[row] = static_cast<float>(sum);
    }
}

void gemv_iq2_xs_cpu_ref(const block_iq2_xs* W, const float* x, float* y, int M, int K) {
    const int nb = K / QK_K;
    for (int row = 0; row < M; ++row) {
        const block_iq2_xs* row_ptr = W + static_cast<size_t>(row) * nb;
        double sum = 0.0;
        for (int b = 0; b < nb; ++b) {
            const block_iq2_xs& blk = row_ptr[b];
            const double d = static_cast<double>(__half2float(blk.d));
            const float* xb = x + b * QK_K;
            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                const double db0 = d * (0.5 + static_cast<double>(blk.scales[ib32] & 0x0F)) * 0.25;
                const double db1 = d * (0.5 + static_cast<double>(blk.scales[ib32] >> 4)) * 0.25;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t q16 = blk.qs[4 * ib32 + l];
                    const uint64_t g64 = h_iq2xs_grid[q16 & 511];
                    const uint8_t signs = h_ksigns_iq2xs[q16 >> 9];
                    const double dl = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; ++j) {
                        const double g = static_cast<double>((g64 >> (8 * j)) & 0xFFu);
                        const double w = dl * g * ((signs & (1u << j)) ? -1.0 : 1.0);
                        sum += w * static_cast<double>(xb[ib32 * 32 + l * 8 + j]);
                    }
                }
            }
        }
        y[row] = static_cast<float>(sum);
    }
}

void gemv_iq3_xxs_cpu_ref(const block_iq3_xxs* W, const float* x, float* y, int M, int K) {
    const int nb = K / QK_K;
    for (int row = 0; row < M; ++row) {
        const block_iq3_xxs* row_ptr = W + static_cast<size_t>(row) * nb;
        double sum = 0.0;
        for (int b = 0; b < nb; ++b) {
            const block_iq3_xxs& blk = row_ptr[b];
            const double d = static_cast<double>(__half2float(blk.d));
            const uint8_t* scales_and_signs = blk.qs + QK_K / 4;
            const float* xb = x + b * QK_K;
            for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
                uint32_t aux32 = 0;
                std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
                const double db = d * (0.5 + static_cast<double>(aux32 >> 28)) * 0.5;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = h_ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                    const uint32_t g1 = h_iq3xxs_grid[blk.qs[8 * ib32 + 2 * l]];
                    const uint32_t g2 = h_iq3xxs_grid[blk.qs[8 * ib32 + 2 * l + 1]];
                    for (int j = 0; j < 4; ++j) {
                        const double v1 = static_cast<double>((g1 >> (8 * j)) & 0xFFu);
                        const double v2 = static_cast<double>((g2 >> (8 * j)) & 0xFFu);
                        sum += db * v1 * ((signs & (1u << j)) ? -1.0 : 1.0) *
                               static_cast<double>(xb[ib32 * 32 + l * 8 + j]);
                        sum += db * v2 * ((signs & (1u << (j + 4))) ? -1.0 : 1.0) *
                               static_cast<double>(xb[ib32 * 32 + l * 8 + j + 4]);
                    }
                }
            }
        }
        y[row] = static_cast<float>(sum);
    }
}

__device__ __forceinline__ int pack_s8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    const uint32_t r = static_cast<uint32_t>(static_cast<uint8_t>(a))
                     | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8)
                     | (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16)
                     | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
    return static_cast<int>(r);
}

__device__ __forceinline__ int apply_4signs_s8x4(uint32_t g32, uint8_t signs4) {
    int8_t b0 = static_cast<int8_t>(g32 & 0xFFu);
    int8_t b1 = static_cast<int8_t>((g32 >> 8) & 0xFFu);
    int8_t b2 = static_cast<int8_t>((g32 >> 16) & 0xFFu);
    int8_t b3 = static_cast<int8_t>((g32 >> 24) & 0xFFu);
    if (signs4 & 1u) b0 = -b0;
    if (signs4 & 2u) b1 = -b1;
    if (signs4 & 4u) b2 = -b2;
    if (signs4 & 8u) b3 = -b3;
    return pack_s8x4(b0, b1, b2, b3);
}

__device__ __forceinline__ float dot_iq4_nl_block_q8_1(const block_iq4_nl* __restrict__ wb,
                                                       const block_q8_1& xb) {
    const float d_w = __half2float(wb->d);
    const float d_x = __half2float(xb.ds.x);
    const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
    int dot = 0;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q4 = load_u32_unaligned2(wb->qs + i * 4);
        const int wl = pack_s8x4(
            __ldg(&d_kvalues_iq4nl[q4 & 0x0Fu]),
            __ldg(&d_kvalues_iq4nl[(q4 >> 8) & 0x0Fu]),
            __ldg(&d_kvalues_iq4nl[(q4 >> 16) & 0x0Fu]),
            __ldg(&d_kvalues_iq4nl[(q4 >> 24) & 0x0Fu]));
        const int wh = pack_s8x4(
            __ldg(&d_kvalues_iq4nl[(q4 >> 4) & 0x0Fu]),
            __ldg(&d_kvalues_iq4nl[(q4 >> 12) & 0x0Fu]),
            __ldg(&d_kvalues_iq4nl[(q4 >> 20) & 0x0Fu]),
            __ldg(&d_kvalues_iq4nl[(q4 >> 28) & 0x0Fu]));
        dot = __dp4a(wl, xq[i], dot);
        dot = __dp4a(wh, xq[i + 4], dot);
    }
    return d_w * d_x * static_cast<float>(dot);
}

__device__ __forceinline__ float dot_iq2_xs_sub32_q8_1(const block_iq2_xs* __restrict__ blk,
                                                       int ib32,
                                                       const block_q8_1& xb) {
    const float d = __half2float(blk->d);
    const uint8_t sc = blk->scales[ib32];
    const float db0 = d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f;
    const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    const float d_x = __half2float(xb.ds.x);
    const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);

    int dot0 = 0;
    int dot1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint16_t q16 = blk->qs[4 * ib32 + l];
        const uint64_t g64 = __ldg(&d_iq2xs_grid[q16 & 511u]);
        const uint8_t signs = __ldg(&d_ksigns_iq2xs[q16 >> 9]);
        const int w0 = apply_4signs_s8x4(static_cast<uint32_t>(g64), signs & 0x0Fu);
        const int w1 = apply_4signs_s8x4(static_cast<uint32_t>(g64 >> 32), signs >> 4);
        if (l < 2) {
            dot0 = __dp4a(w0, xq[2 * l], dot0);
            dot0 = __dp4a(w1, xq[2 * l + 1], dot0);
        } else {
            dot1 = __dp4a(w0, xq[2 * l], dot1);
            dot1 = __dp4a(w1, xq[2 * l + 1], dot1);
        }
    }
    return fmaf(db0 * d_x, static_cast<float>(dot0), db1 * d_x * static_cast<float>(dot1));
}

__device__ __forceinline__ float dot_iq3_xxs_sub32_q8_1(const block_iq3_xxs* __restrict__ blk,
                                                        int ib32,
                                                        const block_q8_1& xb) {
    const float d = __half2float(blk->d);
    const uint8_t* scales_and_signs = blk->qs + QK_K / 4;
    const uint32_t aux32 = load_u32_unaligned2(scales_and_signs + 4 * ib32);
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    const float d_x = __half2float(xb.ds.x);
    const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);

    int dot = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = __ldg(&d_ksigns_iq2xs[(aux32 >> (7 * l)) & 127u]);
        const uint32_t g1 = __ldg(&d_iq3xxs_grid[blk->qs[8 * ib32 + 2 * l]]);
        const uint32_t g2 = __ldg(&d_iq3xxs_grid[blk->qs[8 * ib32 + 2 * l + 1]]);
        const int w1 = apply_4signs_s8x4(g1, signs & 0x0Fu);
        const int w2 = apply_4signs_s8x4(g2, signs >> 4);
        dot = __dp4a(w1, xq[2 * l], dot);
        dot = __dp4a(w2, xq[2 * l + 1], dot);
    }
    return db * d_x * static_cast<float>(dot);
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void gemv_iq4_nl_q8_1_dp4a_kernel(const block_iq4_nl* __restrict__ W,
                                             const block_q8_1* __restrict__ x_q8,
                                             float* __restrict__ y,
                                             int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1 xb = x_q8[b];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_iq4_nl_block_q8_1(W + static_cast<size_t>(row) * nb + b, xb);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void gemv_iq2_xs_q8_1_dp4a_kernel(const block_iq2_xs* __restrict__ W,
                                             const block_q8_1* __restrict__ x_q8,
                                             float* __restrict__ y,
                                             int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    const int total_sub = nb * 8;
    for (int s = lane; s < total_sub; s += 32) {
        const int b = s >> 3;
        const int ib32 = s & 7;
        const block_q8_1 xb = x_q8[s];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_iq2_xs_sub32_q8_1(W + static_cast<size_t>(row) * nb + b, ib32, xb);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void gemv_iq3_xxs_q8_1_dp4a_kernel(const block_iq3_xxs* __restrict__ W,
                                              const block_q8_1* __restrict__ x_q8,
                                              float* __restrict__ y,
                                              int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    const int total_sub = nb * 8;
    for (int s = lane; s < total_sub; s += 32) {
        const int b = s >> 3;
        const int ib32 = s & 7;
        const block_q8_1 xb = x_q8[s];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_iq3_xxs_sub32_q8_1(W + static_cast<size_t>(row) * nb + b, ib32, xb);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

void launch_gemv_iq4_nl_q8_1_dp4a(const block_iq4_nl* W, const block_q8_1* x_q8,
                                  float* y, int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerWarp = 2;
    const int nb = K / QK4_0;
    const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
    const int blocks = (M + rows_per_block - 1) / rows_per_block;
    gemv_iq4_nl_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x_q8, y, M, nb);
}

void launch_gemv_iq2_xs_q8_1_dp4a(const block_iq2_xs* W, const block_q8_1* x_q8,
                                  float* y, int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerWarp = 2;
    const int nb = K / QK_K;
    const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
    const int blocks = (M + rows_per_block - 1) / rows_per_block;
    gemv_iq2_xs_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x_q8, y, M, nb);
}

void launch_gemv_iq3_xxs_q8_1_dp4a(const block_iq3_xxs* W, const block_q8_1* x_q8,
                                   float* y, int M, int K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerWarp = 2;
    const int nb = K / QK_K;
    const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
    const int blocks = (M + rows_per_block - 1) / rows_per_block;
    gemv_iq3_xxs_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
        <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(W, x_q8, y, M, nb);
}

bool launch_gemv_dispatch(const void* W, uint32_t ggml_type,
                          const float* x, block_q8_1* x_q8_scratch,
                          float* y, int M, int K, cudaStream_t stream) {
    switch (ggml_type) {
        case 0:  // F32
            launch_gemv_f32_warp(static_cast<const float*>(W), x, y, M, K, stream);
            return true;
        case 1:  // F16
            launch_gemv_fp16_warp_f32(static_cast<const half*>(W), x, y, M, K, stream);
            return true;
        case 2:  // Q4_0
            launch_quantize_x_q8_1(x, x_q8_scratch, K, stream);
            launch_gemv_q4_0_q8_1_dp4a(static_cast<const block_q4_0*>(W), x_q8_scratch, y, M, K, stream);
            return true;
        case 3:  // Q4_1
            launch_quantize_x_q8_1(x, x_q8_scratch, K, stream);
            launch_gemv_q4_1_q8_1_dp4a(static_cast<const block_q4_1*>(W), x_q8_scratch, y, M, K, stream);
            return true;
        case 6:  // Q5_0
            launch_quantize_x_q8_1(x, x_q8_scratch, K, stream);
            launch_gemv_q5_0_q8_1_dp4a(static_cast<const block_q5_0*>(W), x_q8_scratch, y, M, K, stream);
            return true;
        case 8:  // Q8_0
            launch_quantize_x_q8_1(x, x_q8_scratch, K, stream);
            launch_gemv_q8_0_q8_1_dp4a(static_cast<const block_q8_0*>(W), x_q8_scratch, y, M, K, stream);
            return true;
        case 12:  // Q4_K
            launch_quantize_x_q8_1(x, x_q8_scratch, K, stream);
            launch_gemv_q4_k_q8_1_dp4a(static_cast<const block_q4_K*>(W), x_q8_scratch, y, M, K, stream);
            return true;
        case 13:  // Q5_K
            launch_quantize_x_q8_1(x, x_q8_scratch, K, stream);
            launch_gemv_q5_k_q8_1_dp4a(static_cast<const block_q5_K*>(W), x_q8_scratch, y, M, K, stream);
            return true;
        case 14:  // Q6_K
            launch_gemv_q6_k_warp_f32(static_cast<const block_q6_K*>(W), x, y, M, K, stream);
            return true;
        case 17:  // IQ2_XS
            launch_quantize_x_q8_1(x, x_q8_scratch, K, stream);
            launch_gemv_iq2_xs_q8_1_dp4a(static_cast<const block_iq2_xs*>(W), x_q8_scratch, y, M, K, stream);
            return true;
        case 18:  // IQ3_XXS
            launch_quantize_x_q8_1(x, x_q8_scratch, K, stream);
            launch_gemv_iq3_xxs_q8_1_dp4a(static_cast<const block_iq3_xxs*>(W), x_q8_scratch, y, M, K, stream);
            return true;
        case 20:  // IQ4_NL
            launch_quantize_x_q8_1(x, x_q8_scratch, K, stream);
            launch_gemv_iq4_nl_q8_1_dp4a(static_cast<const block_iq4_nl*>(W), x_q8_scratch, y, M, K, stream);
            return true;
        default:
            return false;
    }
}

// =============================================================================
// Kernel 7: Zero-sync 2D-Grid MoE Expert GEMV (GPU indirect expert indexing)
// =============================================================================

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void moe_gemv_q4_0_q8_1_dp4a_kernel(const uint8_t* __restrict__ W_base,
                                               size_t expert_stride_bytes,
                                               const int* __restrict__ expert_ids,
                                               const block_q8_1* __restrict__ x_q8_base,
                                               int x_q8_stride,
                                               float* __restrict__ y_base,
                                               int M, int nb) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const block_q4_0* W = reinterpret_cast<const block_q4_0*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const block_q8_1* x_q8 = x_q8_base + static_cast<size_t>(slot) * x_q8_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1 xb = x_q8[b];
        const float2 ds_x = __half22float2(xb.ds);
        const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
        const int xq0 = xq[0], xq1 = xq[1], xq2 = xq[2], xq3 = xq[3];
        const int xq4 = xq[4], xq5 = xq[5], xq6 = xq[6], xq7 = xq[7];

#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                const block_q4_0* wb = W + static_cast<size_t>(row) * nb + b;
                const float d_w = __half2float(wb->d);
                const uint32_t q0 = load_u32_unaligned2(wb->qs + 0);
                const uint32_t q1 = load_u32_unaligned2(wb->qs + 4);
                const uint32_t q2 = load_u32_unaligned2(wb->qs + 8);
                const uint32_t q3 = load_u32_unaligned2(wb->qs + 12);

                int dot = 0;
                dot = __dp4a(static_cast<int>(q0 & 0x0F0F0F0Fu), xq0, dot);
                dot = __dp4a(static_cast<int>(q1 & 0x0F0F0F0Fu), xq1, dot);
                dot = __dp4a(static_cast<int>(q2 & 0x0F0F0F0Fu), xq2, dot);
                dot = __dp4a(static_cast<int>(q3 & 0x0F0F0F0Fu), xq3, dot);
                dot = __dp4a(static_cast<int>((q0 >> 4) & 0x0F0F0F0Fu), xq4, dot);
                dot = __dp4a(static_cast<int>((q1 >> 4) & 0x0F0F0F0Fu), xq5, dot);
                dot = __dp4a(static_cast<int>((q2 >> 4) & 0x0F0F0F0Fu), xq6, dot);
                dot = __dp4a(static_cast<int>((q3 >> 4) & 0x0F0F0F0Fu), xq7, dot);

                acc[r] = fmaf(d_w, fmaf(ds_x.x, static_cast<float>(dot), -8.0f * ds_x.y), acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void moe_gemv_q8_0_q8_1_dp4a_kernel(const uint8_t* __restrict__ W_base,
                                               size_t expert_stride_bytes,
                                               const int* __restrict__ expert_ids,
                                               const block_q8_1* __restrict__ x_q8_base,
                                               int x_q8_stride,
                                               float* __restrict__ y_base,
                                               int M, int nb) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const block_q8_0* W = reinterpret_cast<const block_q8_0*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const block_q8_1* x_q8 = x_q8_base + static_cast<size_t>(slot) * x_q8_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1 xb = x_q8[b];
        const float d_x = __half2float(xb.ds.x);
        const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);

#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                const block_q8_0* wb = W + static_cast<size_t>(row) * nb + b;
                const float d_w = __half2float(wb->d);
                const uint8_t* wqs = reinterpret_cast<const uint8_t*>(wb->qs);
                int dot = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int w4 = static_cast<int>(load_u32_unaligned2(wqs + i * 4));
                    dot = __dp4a(w4, xq[i], dot);
                }
                acc[r] = fmaf(d_w * d_x, static_cast<float>(dot), acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

template <int kWarpsPerBlock>
__global__ void moe_gemv_q6_k_warp_f32_kernel(const uint8_t* __restrict__ W_base,
                                              size_t expert_stride_bytes,
                                              const int* __restrict__ expert_ids,
                                              const float* __restrict__ x_base,
                                              int x_stride,
                                              float* __restrict__ y_base,
                                              int M, int nb) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const block_q6_K* W = reinterpret_cast<const block_q6_K*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const float* x = x_base + static_cast<size_t>(slot) * x_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= M) return;

    const block_q6_K* row_ptr = W + static_cast<size_t>(row) * nb;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q6_K* blk = row_ptr + b;
        const float d = __half2float(blk->d);
        const float* xb = x + b * QK_K;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = blk->ql + n * 64;
            const uint8_t* qh = blk->qh + n * 32;
            const int8_t* sc = blk->scales + n * 8;
            const float* xn = xb + n * 128;
            const int l = lane;
            const int is = l >> 4;
            const int8_t q1 = static_cast<int8_t>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            float s = 0.0f;
            s = fmaf(static_cast<float>(sc[is + 0]) * static_cast<float>(q1), xn[l + 0], s);
            s = fmaf(static_cast<float>(sc[is + 2]) * static_cast<float>(q2), xn[l + 32], s);
            s = fmaf(static_cast<float>(sc[is + 4]) * static_cast<float>(q3), xn[l + 64], s);
            s = fmaf(static_cast<float>(sc[is + 6]) * static_cast<float>(q4), xn[l + 96], s);
            acc = fmaf(d, s, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

template <int kWarpsPerBlock>
__global__ void moe_gemv_fp16_warp_f32_kernel(const uint8_t* __restrict__ W_base,
                                              size_t expert_stride_bytes,
                                              const int* __restrict__ expert_ids,
                                              const float* __restrict__ x_base,
                                              int x_stride,
                                              float* __restrict__ y_base,
                                              int M, int K) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const half* W = reinterpret_cast<const half*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const float* x = x_base + static_cast<size_t>(slot) * x_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= M) return;

    const half* row_ptr = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int col = lane; col < K; col += 32) {
        acc = fmaf(__half2float(row_ptr[col]), x[col], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

template <int kWarpsPerBlock>
__global__ void moe_gemv_f32_warp_kernel(const uint8_t* __restrict__ W_base,
                                         size_t expert_stride_bytes,
                                         const int* __restrict__ expert_ids,
                                         const float* __restrict__ x_base,
                                         int x_stride,
                                         float* __restrict__ y_base,
                                         int M, int K) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const float* W = reinterpret_cast<const float*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const float* x = x_base + static_cast<size_t>(slot) * x_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= M) return;

    const float* row_ptr = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int col = lane; col < K; col += 32) {
        acc = fmaf(row_ptr[col], x[col], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void moe_gemv_q4_1_q8_1_dp4a_kernel(const uint8_t* __restrict__ W_base,
                                               size_t expert_stride_bytes,
                                               const int* __restrict__ expert_ids,
                                               const block_q8_1* __restrict__ x_q8_base,
                                               int x_q8_stride,
                                               float* __restrict__ y_base,
                                               int M, int nb) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const block_q4_1* W = reinterpret_cast<const block_q4_1*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const block_q8_1* x_q8 = x_q8_base + static_cast<size_t>(slot) * x_q8_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1 xb = x_q8[b];
        const float2 ds_x = __half22float2(xb.ds);
        const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
        const int xq0 = xq[0], xq1 = xq[1], xq2 = xq[2], xq3 = xq[3];
        const int xq4 = xq[4], xq5 = xq[5], xq6 = xq[6], xq7 = xq[7];

#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                const block_q4_1* wb = W + static_cast<size_t>(row) * nb + b;
                const float2 dm_w = __half22float2(wb->dm);
                const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(wb->qs);
                const uint32_t q0 = qs32[0], q1 = qs32[1], q2 = qs32[2], q3 = qs32[3];

                int dot = 0;
                dot = __dp4a(static_cast<int>(q0 & 0x0F0F0F0Fu), xq0, dot);
                dot = __dp4a(static_cast<int>(q1 & 0x0F0F0F0Fu), xq1, dot);
                dot = __dp4a(static_cast<int>(q2 & 0x0F0F0F0Fu), xq2, dot);
                dot = __dp4a(static_cast<int>(q3 & 0x0F0F0F0Fu), xq3, dot);
                dot = __dp4a(static_cast<int>((q0 >> 4) & 0x0F0F0F0Fu), xq4, dot);
                dot = __dp4a(static_cast<int>((q1 >> 4) & 0x0F0F0F0Fu), xq5, dot);
                dot = __dp4a(static_cast<int>((q2 >> 4) & 0x0F0F0F0Fu), xq6, dot);
                dot = __dp4a(static_cast<int>((q3 >> 4) & 0x0F0F0F0Fu), xq7, dot);

                acc[r] = fmaf(dm_w.x * ds_x.x, static_cast<float>(dot),
                              fmaf(dm_w.y, ds_x.y, acc[r]));
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void moe_gemv_q4_k_q8_1_dp4a_kernel(const uint8_t* __restrict__ W_base,
                                               size_t expert_stride_bytes,
                                               const int* __restrict__ expert_ids,
                                               const block_q8_1* __restrict__ x_q8_base,
                                               int x_q8_stride,
                                               float* __restrict__ y_base,
                                               int M, int nb) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const block_q4_K* W = reinterpret_cast<const block_q4_K*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const block_q8_1* x_q8 = x_q8_base + static_cast<size_t>(slot) * x_q8_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1* xb = x_q8 + b * 8;
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_q4_k_block_q8_1(W + static_cast<size_t>(row) * nb + b, xb);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void moe_gemv_q5_k_q8_1_dp4a_kernel(const uint8_t* __restrict__ W_base,
                                               size_t expert_stride_bytes,
                                               const int* __restrict__ expert_ids,
                                               const block_q8_1* __restrict__ x_q8_base,
                                               int x_q8_stride,
                                               float* __restrict__ y_base,
                                               int M, int nb) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const block_q5_K* W = reinterpret_cast<const block_q5_K*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const block_q8_1* x_q8 = x_q8_base + static_cast<size_t>(slot) * x_q8_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1* xb = x_q8 + b * 8;
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_q5_k_block_q8_1(W + static_cast<size_t>(row) * nb + b, xb);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void moe_gemv_q5_0_q8_1_dp4a_kernel(const uint8_t* __restrict__ W_base,
                                               size_t expert_stride_bytes,
                                               const int* __restrict__ expert_ids,
                                               const block_q8_1* __restrict__ x_q8_base,
                                               int x_q8_stride,
                                               float* __restrict__ y_base,
                                               int M, int nb) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const block_q5_0* W = reinterpret_cast<const block_q5_0*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const block_q8_1* x_q8 = x_q8_base + static_cast<size_t>(slot) * x_q8_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1 xb = x_q8[b];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_q5_0_block_q8_1(W + static_cast<size_t>(row) * nb + b, xb);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void moe_gemv_iq4_nl_q8_1_dp4a_kernel(const uint8_t* __restrict__ W_base,
                                                 size_t expert_stride_bytes,
                                                 const int* __restrict__ expert_ids,
                                                 const block_q8_1* __restrict__ x_q8_base,
                                                 int x_q8_stride,
                                                 float* __restrict__ y_base,
                                                 int M, int nb) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const block_iq4_nl* W = reinterpret_cast<const block_iq4_nl*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const block_q8_1* x_q8 = x_q8_base + static_cast<size_t>(slot) * x_q8_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const block_q8_1 xb = x_q8[b];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_iq4_nl_block_q8_1(W + static_cast<size_t>(row) * nb + b, xb);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void moe_gemv_iq2_xs_q8_1_dp4a_kernel(const uint8_t* __restrict__ W_base,
                                                 size_t expert_stride_bytes,
                                                 const int* __restrict__ expert_ids,
                                                 const block_q8_1* __restrict__ x_q8_base,
                                                 int x_q8_stride,
                                                 float* __restrict__ y_base,
                                                 int M, int nb) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const block_iq2_xs* W = reinterpret_cast<const block_iq2_xs*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const block_q8_1* x_q8 = x_q8_base + static_cast<size_t>(slot) * x_q8_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    const int total_sub = nb * 8;
    for (int s = lane; s < total_sub; s += 32) {
        const int b = s >> 3;
        const int ib32 = s & 7;
        const block_q8_1 xb = x_q8[s];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_iq2_xs_sub32_q8_1(W + static_cast<size_t>(row) * nb + b, ib32, xb);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

template <int kWarpsPerBlock, int kRowsPerWarp>
__global__ void moe_gemv_iq3_xxs_q8_1_dp4a_kernel(const uint8_t* __restrict__ W_base,
                                                  size_t expert_stride_bytes,
                                                  const int* __restrict__ expert_ids,
                                                  const block_q8_1* __restrict__ x_q8_base,
                                                  int x_q8_stride,
                                                  float* __restrict__ y_base,
                                                  int M, int nb) {
    const int slot = blockIdx.y;
    const int expert_id = expert_ids[slot];
    const block_iq3_xxs* W = reinterpret_cast<const block_iq3_xxs*>(
        W_base + static_cast<size_t>(expert_id) * expert_stride_bytes);
    const block_q8_1* x_q8 = x_q8_base + static_cast<size_t>(slot) * x_q8_stride;
    float* y = y_base + static_cast<size_t>(slot) * M;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + warp_id) * kRowsPerWarp;
    if (row0 >= M) return;

    float acc[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;

    const int total_sub = nb * 8;
    for (int s = lane; s < total_sub; s += 32) {
        const int b = s >> 3;
        const int ib32 = s & 7;
        const block_q8_1 xb = x_q8[s];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int row = row0 + r;
            if (row < M) {
                acc[r] += dot_iq3_xxs_sub32_q8_1(W + static_cast<size_t>(row) * nb + b, ib32, xb);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const float val = warp_reduce_sum(acc[r]);
        if (lane == 0 && (row0 + r) < M) y[row0 + r] = val;
    }
}

bool launch_moe_gemv_dispatch(const void* W_exps, uint32_t ggml_type,
                              size_t expert_stride_bytes,
                              const int* d_expert_ids, int top_k,
                              const float* x, int x_stride,
                              block_q8_1* x_q8_scratch,
                              float* y, int M, int K,
                              cudaStream_t stream) {
    const uint8_t* W_base = static_cast<const uint8_t*>(W_exps);
    constexpr int kWarpsPerBlock = 8;
    constexpr int kRowsPerWarp = 2;

    switch (ggml_type) {
        case 0: {  // F32
            const int blocks_x = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
            dim3 grid(blocks_x, top_k);
            moe_gemv_f32_warp_kernel<kWarpsPerBlock><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                W_base, expert_stride_bytes, d_expert_ids, x, x_stride, y, M, K);
            return true;
        }
        case 1: {  // F16
            const int blocks_x = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
            dim3 grid(blocks_x, top_k);
            moe_gemv_fp16_warp_f32_kernel<kWarpsPerBlock><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                W_base, expert_stride_bytes, d_expert_ids, x, x_stride, y, M, K);
            return true;
        }
        case 2: {  // Q4_0
            const int quant_len = (x_stride == 0) ? K : (top_k * K);
            const int x_q8_stride = (x_stride == 0) ? 0 : (K / QK8_1);
            launch_quantize_x_q8_1(x, x_q8_scratch, quant_len, stream);
            const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
            const int blocks_x = (M + rows_per_block - 1) / rows_per_block;
            dim3 grid(blocks_x, top_k);
            moe_gemv_q4_0_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    W_base, expert_stride_bytes, d_expert_ids, x_q8_scratch, x_q8_stride,
                    y, M, K / QK4_0);
            return true;
        }
        case 3: {  // Q4_1
            const int quant_len = (x_stride == 0) ? K : (top_k * K);
            const int x_q8_stride = (x_stride == 0) ? 0 : (K / QK8_1);
            launch_quantize_x_q8_1(x, x_q8_scratch, quant_len, stream);
            const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
            const int blocks_x = (M + rows_per_block - 1) / rows_per_block;
            dim3 grid(blocks_x, top_k);
            moe_gemv_q4_1_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    W_base, expert_stride_bytes, d_expert_ids, x_q8_scratch, x_q8_stride,
                    y, M, K / QK4_0);
            return true;
        }
        case 6: {  // Q5_0
            const int quant_len = (x_stride == 0) ? K : (top_k * K);
            const int x_q8_stride = (x_stride == 0) ? 0 : (K / QK8_1);
            launch_quantize_x_q8_1(x, x_q8_scratch, quant_len, stream);
            const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
            const int blocks_x = (M + rows_per_block - 1) / rows_per_block;
            dim3 grid(blocks_x, top_k);
            moe_gemv_q5_0_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    W_base, expert_stride_bytes, d_expert_ids, x_q8_scratch, x_q8_stride,
                    y, M, K / QK4_0);
            return true;
        }
        case 8: {  // Q8_0
            const int quant_len = (x_stride == 0) ? K : (top_k * K);
            const int x_q8_stride = (x_stride == 0) ? 0 : (K / QK8_1);
            launch_quantize_x_q8_1(x, x_q8_scratch, quant_len, stream);
            const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
            const int blocks_x = (M + rows_per_block - 1) / rows_per_block;
            dim3 grid(blocks_x, top_k);
            moe_gemv_q8_0_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    W_base, expert_stride_bytes, d_expert_ids, x_q8_scratch, x_q8_stride,
                    y, M, K / QK8_0);
            return true;
        }
        case 12: {  // Q4_K
            const int quant_len = (x_stride == 0) ? K : (top_k * K);
            const int x_q8_stride = (x_stride == 0) ? 0 : (K / QK8_1);
            launch_quantize_x_q8_1(x, x_q8_scratch, quant_len, stream);
            const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
            const int blocks_x = (M + rows_per_block - 1) / rows_per_block;
            dim3 grid(blocks_x, top_k);
            moe_gemv_q4_k_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    W_base, expert_stride_bytes, d_expert_ids, x_q8_scratch, x_q8_stride,
                    y, M, K / QK_K);
            return true;
        }
        case 13: {  // Q5_K
            const int quant_len = (x_stride == 0) ? K : (top_k * K);
            const int x_q8_stride = (x_stride == 0) ? 0 : (K / QK8_1);
            launch_quantize_x_q8_1(x, x_q8_scratch, quant_len, stream);
            const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
            const int blocks_x = (M + rows_per_block - 1) / rows_per_block;
            dim3 grid(blocks_x, top_k);
            moe_gemv_q5_k_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    W_base, expert_stride_bytes, d_expert_ids, x_q8_scratch, x_q8_stride,
                    y, M, K / QK_K);
            return true;
        }
        case 14: {  // Q6_K
            const int blocks_x = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
            dim3 grid(blocks_x, top_k);
            moe_gemv_q6_k_warp_f32_kernel<kWarpsPerBlock><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                W_base, expert_stride_bytes, d_expert_ids, x, x_stride, y, M, K / QK_K);
            return true;
        }
        case 17: {  // IQ2_XS
            const int quant_len = (x_stride == 0) ? K : (top_k * K);
            const int x_q8_stride = (x_stride == 0) ? 0 : (K / QK8_1);
            launch_quantize_x_q8_1(x, x_q8_scratch, quant_len, stream);
            const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
            const int blocks_x = (M + rows_per_block - 1) / rows_per_block;
            dim3 grid(blocks_x, top_k);
            moe_gemv_iq2_xs_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    W_base, expert_stride_bytes, d_expert_ids, x_q8_scratch, x_q8_stride,
                    y, M, K / QK_K);
            return true;
        }
        case 18: {  // IQ3_XXS
            const int quant_len = (x_stride == 0) ? K : (top_k * K);
            const int x_q8_stride = (x_stride == 0) ? 0 : (K / QK8_1);
            launch_quantize_x_q8_1(x, x_q8_scratch, quant_len, stream);
            const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
            const int blocks_x = (M + rows_per_block - 1) / rows_per_block;
            dim3 grid(blocks_x, top_k);
            moe_gemv_iq3_xxs_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    W_base, expert_stride_bytes, d_expert_ids, x_q8_scratch, x_q8_stride,
                    y, M, K / QK_K);
            return true;
        }
        case 20: {  // IQ4_NL
            const int quant_len = (x_stride == 0) ? K : (top_k * K);
            const int x_q8_stride = (x_stride == 0) ? 0 : (K / QK8_1);
            launch_quantize_x_q8_1(x, x_q8_scratch, quant_len, stream);
            const int rows_per_block = kWarpsPerBlock * kRowsPerWarp;
            const int blocks_x = (M + rows_per_block - 1) / rows_per_block;
            dim3 grid(blocks_x, top_k);
            moe_gemv_iq4_nl_q8_1_dp4a_kernel<kWarpsPerBlock, kRowsPerWarp>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    W_base, expert_stride_bytes, d_expert_ids, x_q8_scratch, x_q8_stride,
                    y, M, K / QK4_0);
            return true;
        }
        default:
            return false;
    }
}

// =============================================================================
// Kernel 8: Phase 5 Batched Multi-Token GEMM (B <= 8, Single Weight Read)
// =============================================================================

template <int kWarpsPerBlock, int kMaxB>
__global__ void gemm_q4_0_q8_1_batch_kernel(const block_q4_0* __restrict__ W,
                                            const block_q8_1* __restrict__ X_q8,
                                            float* __restrict__ Y,
                                            int B, int M, int nb) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= M) return;

    float acc[kMaxB];
#pragma unroll
    for (int s = 0; s < kMaxB; ++s) acc[s] = 0.0f;

    const block_q4_0* w_row = W + static_cast<size_t>(row) * nb;
    for (int b = lane; b < nb; b += 32) {
        const block_q4_0* wb = w_row + b;
        const float d_w = __half2float(wb->d);
        const uint32_t q0 = load_u32_unaligned2(wb->qs + 0);
        const uint32_t q1 = load_u32_unaligned2(wb->qs + 4);
        const uint32_t q2 = load_u32_unaligned2(wb->qs + 8);
        const uint32_t q3 = load_u32_unaligned2(wb->qs + 12);
        const int ql0 = static_cast<int>(q0 & 0x0F0F0F0Fu);
        const int ql1 = static_cast<int>(q1 & 0x0F0F0F0Fu);
        const int ql2 = static_cast<int>(q2 & 0x0F0F0F0Fu);
        const int ql3 = static_cast<int>(q3 & 0x0F0F0F0Fu);
        const int qh0 = static_cast<int>((q0 >> 4) & 0x0F0F0F0Fu);
        const int qh1 = static_cast<int>((q1 >> 4) & 0x0F0F0F0Fu);
        const int qh2 = static_cast<int>((q2 >> 4) & 0x0F0F0F0Fu);
        const int qh3 = static_cast<int>((q3 >> 4) & 0x0F0F0F0Fu);

        for (int s = 0; s < B; ++s) {
            const block_q8_1 xb = X_q8[static_cast<size_t>(s) * nb + b];
            const float2 ds_x = __half22float2(xb.ds);
            const int32_t* xq = reinterpret_cast<const int32_t*>(xb.qs);
            int dot = 0;
            dot = __dp4a(ql0, xq[0], dot);
            dot = __dp4a(ql1, xq[1], dot);
            dot = __dp4a(ql2, xq[2], dot);
            dot = __dp4a(ql3, xq[3], dot);
            dot = __dp4a(qh0, xq[4], dot);
            dot = __dp4a(qh1, xq[5], dot);
            dot = __dp4a(qh2, xq[6], dot);
            dot = __dp4a(qh3, xq[7], dot);
            acc[s] = fmaf(d_w, fmaf(ds_x.x, static_cast<float>(dot), -8.0f * ds_x.y), acc[s]);
        }
    }

    for (int s = 0; s < B; ++s) {
        const float val = warp_reduce_sum(acc[s]);
        if (lane == 0) Y[static_cast<size_t>(s) * M + row] = val;
    }
}

template <int kWarpsPerBlock, int kMaxB>
__global__ void gemm_q6_k_batch_kernel(const block_q6_K* __restrict__ W,
                                       const float* __restrict__ X,
                                       float* __restrict__ Y,
                                       int B, int M, int nb, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarpsPerBlock + warp_id;
    if (row >= M) return;

    float acc[kMaxB];
#pragma unroll
    for (int s = 0; s < kMaxB; ++s) acc[s] = 0.0f;

    const block_q6_K* row_ptr = W + static_cast<size_t>(row) * nb;
    for (int b = 0; b < nb; ++b) {
        const block_q6_K* blk = row_ptr + b;
        const float d = __half2float(blk->d);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = blk->ql + n * 64;
            const uint8_t* qh = blk->qh + n * 32;
            const int8_t* sc = blk->scales + n * 8;
            const int l = lane;
            const int is = l >> 4;
            const float w1 = d * static_cast<float>(sc[is + 0]) *
                             static_cast<float>(static_cast<int8_t>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32);
            const float w2 = d * static_cast<float>(sc[is + 2]) *
                             static_cast<float>(static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32);
            const float w3 = d * static_cast<float>(sc[is + 4]) *
                             static_cast<float>(static_cast<int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            const float w4 = d * static_cast<float>(sc[is + 6]) *
                             static_cast<float>(static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);

            const int x_off = b * QK_K + n * 128 + l;
            for (int s = 0; s < B; ++s) {
                const float* xn = X + static_cast<size_t>(s) * K + x_off;
                float v = acc[s];
                v = fmaf(w1, xn[0], v);
                v = fmaf(w2, xn[32], v);
                v = fmaf(w3, xn[64], v);
                v = fmaf(w4, xn[96], v);
                acc[s] = v;
            }
        }
    }

    for (int s = 0; s < B; ++s) {
        const float val = warp_reduce_sum(acc[s]);
        if (lane == 0) Y[static_cast<size_t>(s) * M + row] = val;
    }
}

bool launch_gemm_batch_dispatch(const void* W, uint32_t ggml_type,
                                const float* X, block_q8_1* X_q8_scratch,
                                float* Y, int B, int M, int K,
                                cudaStream_t stream) {
    if (B <= 1) {
        return launch_gemv_dispatch(W, ggml_type, X, X_q8_scratch, Y, M, K, stream);
    }
    constexpr int kWarpsPerBlock = 8;
    constexpr int kMaxB = 8;
    if (B <= kMaxB && ggml_type == 2) {  // Q4_0 single-weight-read batched GEMM
        launch_quantize_x_q8_1(X, X_q8_scratch, B * K, stream);
        const int blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
        gemm_q4_0_q8_1_batch_kernel<kWarpsPerBlock, kMaxB>
            <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                static_cast<const block_q4_0*>(W), X_q8_scratch, Y, B, M, K / QK4_0);
        return true;
    }
    if (B <= kMaxB && ggml_type == 14) {  // Q6_K single-weight-read batched GEMM
        const int blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
        gemm_q6_k_batch_kernel<kWarpsPerBlock, kMaxB>
            <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                static_cast<const block_q6_K*>(W), X, Y, B, M, K / QK_K, K);
        return true;
    }
    // Fallback for other quant types: sequential GEMV per token in batch
    for (int s = 0; s < B; ++s) {
        if (!launch_gemv_dispatch(W, ggml_type,
                                  X + static_cast<size_t>(s) * K, X_q8_scratch,
                                  Y + static_cast<size_t>(s) * M, M, K, stream)) {
            return false;
        }
    }
    return true;
}

}  // namespace emberlite
