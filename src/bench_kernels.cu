#include "emberlite/cuda_check.cuh"
#include "emberlite/q4_0.cuh"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace emberlite;

namespace {

struct Shape {
    const char* label;
    int M;
    int K;
};

struct ErrMetrics {
    float max_abs_err = 0.0f;
    double cosine_sim = 0.0;
};

ErrMetrics compare_vectors(const std::vector<float>& ref,
                           const std::vector<float>& got) {
    ErrMetrics m;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float diff = std::fabs(ref[i] - got[i]);
        if (diff > m.max_abs_err) m.max_abs_err = diff;
        dot += static_cast<double>(ref[i]) * static_cast<double>(got[i]);
        na += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        nb += static_cast<double>(got[i]) * static_cast<double>(got[i]);
    }
    m.cosine_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    return m;
}

template <typename Fn>
float time_kernel_us(Fn&& fn, cudaStream_t stream, int warmup = 20, int iters = 200) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return (ms * 1000.0f) / static_cast<float>(iters);
}

void print_row(const char* shape_label, const char* kernel_name,
               float us, double bytes, double peak_bw_gbps, double cosine_sim) {
    const double gbps = (bytes / (us * 1.0e-6)) / 1.0e9;
    const double pct = 100.0 * gbps / peak_bw_gbps;
    std::printf("| %-22s | %-32s | %9.1f | %8.1f | %6.1f%% | %.6f |\n",
                shape_label, kernel_name, us, gbps, pct, cosine_sim);
}

}  // namespace

int main() {
    const GpuInfo gpu = query_gpu_info(0);
    std::printf("=== emberlite sm_%d%d GEMV Benchmark ===\n", gpu.major, gpu.minor);
    std::printf("GPU: %s | SMs: %d | L2: %.1f MiB | VRAM: %.2f GiB | Theoretical Peak BW: %.1f GB/s\n\n",
                gpu.name.c_str(),
                gpu.sm_count,
                gpu.l2_cache_bytes / (1024.0 * 1024.0),
                gpu.total_vram_bytes / (1024.0 * 1024.0 * 1024.0),
                gpu.peak_bw_gbps);

    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Step 1: Verify numerical correctness against exact CPU reference
    {
        constexpr int vM = 512;
        constexpr int vK = 2048;
        const int vnb = vK / QK4_0;

        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0f, 0.25f);

        std::vector<float> h_w_f32(static_cast<size_t>(vM) * vK);
        std::vector<float> h_x(vK);
        for (float& v : h_w_f32) v = dist(rng);
        for (float& v : h_x) v = dist(rng);

        std::vector<block_q4_0> h_w_q4(static_cast<size_t>(vM) * vnb);
        std::vector<half> h_w_fp16(static_cast<size_t>(vM) * vK);
        for (int r = 0; r < vM; ++r) {
            quantize_row_q4_0_ref(h_w_f32.data() + static_cast<size_t>(r) * vK,
                                  h_w_q4.data() + static_cast<size_t>(r) * vnb, vK);
            dequant_row_q4_0_to_fp16_ref(h_w_q4.data() + static_cast<size_t>(r) * vnb,
                                         h_w_fp16.data() + static_cast<size_t>(r) * vK, vK);
        }

        std::vector<float> y_ref(vM), y_got(vM);
        gemv_q4_0_cpu_ref(h_w_q4.data(), h_x.data(), y_ref.data(), vM, vK);

        block_q4_0* d_w_q4 = nullptr;
        half* d_w_fp16 = nullptr;
        float* d_x = nullptr;
        block_q8_1* d_xq8 = nullptr;
        float* d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w_q4, h_w_q4.size() * sizeof(block_q4_0)));
        CUDA_CHECK(cudaMalloc(&d_w_fp16, h_w_fp16.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xq8, vnb * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_y, vM * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_w_q4, h_w_q4.data(), h_w_q4.size() * sizeof(block_q4_0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w_fp16, h_w_fp16.data(), h_w_fp16.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto check_one = [&](const char* name, auto&& launch) -> bool {
            launch();
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(y_got.data(), d_y, vM * sizeof(float), cudaMemcpyDeviceToHost));
            ErrMetrics m = compare_vectors(y_ref, y_got);
            std::printf("[VERIFY] %-30s max_abs_err=%.5f  cosine_sim=%.7f  %s\n",
                        name, m.max_abs_err, m.cosine_sim,
                        (m.cosine_sim > 0.9999) ? "PASS" : "FAIL");
            return m.cosine_sim > 0.9999;
        };

        bool ok = true;
        ok &= check_one("FP16 Naive (1 thread/row)", [&]() {
            launch_gemv_fp16_naive(d_w_fp16, d_x, d_y, vM, vK, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        });
        ok &= check_one("Q4_0 Fused Warp (FP32 FMA)", [&]() {
            launch_gemv_q4_0_warp_f32(d_w_q4, d_x, d_y, vM, vK, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        });
        ok &= check_one("Q4_0 Fused Ampere __dp4a", [&]() {
            launch_quantize_x_q8_1(d_x, d_xq8, vK, stream);
            launch_gemv_q4_0_q8_1_dp4a(d_w_q4, d_xq8, d_y, vM, vK, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        });

        CUDA_CHECK(cudaFree(d_w_q4));
        CUDA_CHECK(cudaFree(d_w_fp16));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_xq8));
        CUDA_CHECK(cudaFree(d_y));

        if (!ok) {
            std::fprintf(stderr, "Verification failed!\n");
            return 1;
        }
        std::printf("\n");
    }

    // Step 2: Benchmark Qwen3-14B realistic matrix shapes
    const Shape shapes[] = {
        {"Attn QKV/O (5120x5120)", 5120, 5120},
        {"FFN Gate/Up (13824x5120)", 13824, 5120},
        {"FFN Down (5120x13824)", 5120, 13824},
    };

    std::printf("| Shape                  | Kernel                           | Time (us) | BW (GB/s) | %% Peak | Cos Sim  |\n");
    std::printf("| :---                   | :---                             | ---:      | ---:      | ---:   | ---:     |\n");

    std::mt19937 rng(123);
    std::uniform_int_distribution<uint32_t> byte_dist(0, 255);

    for (const Shape& s : shapes) {
        const int M = s.M;
        const int K = s.K;
        const int nb = K / QK4_0;
        const size_t q4_count = static_cast<size_t>(M) * nb;
        const size_t q4_bytes = q4_count * sizeof(block_q4_0);
        const size_t fp16_bytes = static_cast<size_t>(M) * K * sizeof(half);
        const size_t x_bytes = static_cast<size_t>(K) * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(M) * sizeof(float);
        const size_t xq8_bytes = static_cast<size_t>(nb) * sizeof(block_q8_1);

        // Build valid random Q4_0 weights on host (bounded scales so no NaN/Inf)
        std::vector<block_q4_0> h_w_q4(q4_count);
        for (size_t i = 0; i < q4_count; ++i) {
            h_w_q4[i].d = __float2half(0.05f);
            for (int j = 0; j < 16; ++j) {
                h_w_q4[i].qs[j] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
        std::vector<float> h_x(K, 0.1f);
        for (int i = 0; i < K; ++i) {
            h_x[i] = (static_cast<float>(byte_dist(rng)) - 127.5f) / 256.0f;
        }

        // Compute cosine sim reference on first 128 rows for fast sanity check
        std::vector<float> y_ref(128), y_got(128);
        gemv_q4_0_cpu_ref(h_w_q4.data(), h_x.data(), y_ref.data(), 128, K);

        block_q4_0* d_w_q4 = nullptr;
        half* d_w_fp16 = nullptr;
        float* d_x = nullptr;
        block_q8_1* d_xq8 = nullptr;
        float* d_y = nullptr;

        CUDA_CHECK(cudaMalloc(&d_w_q4, q4_bytes));
        CUDA_CHECK(cudaMalloc(&d_w_fp16, fp16_bytes));
        CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
        CUDA_CHECK(cudaMalloc(&d_xq8, xq8_bytes));
        CUDA_CHECK(cudaMalloc(&d_y, y_bytes));

        CUDA_CHECK(cudaMemcpy(d_w_q4, h_w_q4.data(), q4_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_w_fp16, 0x2E, fp16_bytes));  // finite FP16 (~0.014)
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice));
        launch_quantize_x_q8_1(d_x, d_xq8, K, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const double total_fp16_bytes = static_cast<double>(fp16_bytes + x_bytes + y_bytes);
        const double total_q4_bytes = static_cast<double>(q4_bytes + x_bytes + y_bytes);
        const double total_q4_q8_bytes = static_cast<double>(q4_bytes + xq8_bytes + y_bytes);

        // 1) FP16 Naive
        const float us_fp16 = time_kernel_us([&]() {
            launch_gemv_fp16_naive(d_w_fp16, d_x, d_y, M, K, stream);
        }, stream);
        print_row(s.label, "FP16 Naive (1 thread/row)", us_fp16, total_fp16_bytes, gpu.peak_bw_gbps, 1.0);

        // 2) Q4_0 Fused Warp (FP32 FMA)
        const float us_warp = time_kernel_us([&]() {
            launch_gemv_q4_0_warp_f32(d_w_q4, d_x, d_y, M, K, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(y_got.data(), d_y, 128 * sizeof(float), cudaMemcpyDeviceToHost));
        const double cos_warp = compare_vectors(y_ref, y_got).cosine_sim;
        print_row(s.label, "Q4_0 Fused Warp (FP32 FMA)", us_warp, total_q4_bytes, gpu.peak_bw_gbps, cos_warp);

        // 3) Q4_0 Fused Ampere __dp4a (quantize + GEMV)
        const float us_dp4a = time_kernel_us([&]() {
            launch_quantize_x_q8_1(d_x, d_xq8, K, stream);
            launch_gemv_q4_0_q8_1_dp4a(d_w_q4, d_xq8, d_y, M, K, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(y_got.data(), d_y, 128 * sizeof(float), cudaMemcpyDeviceToHost));
        const double cos_dp4a = compare_vectors(y_ref, y_got).cosine_sim;
        print_row(s.label, "Q4_0 Fused Ampere __dp4a", us_dp4a, total_q4_q8_bytes, gpu.peak_bw_gbps, cos_dp4a);

        // 4) Q4_0 Fused Ampere __dp4a + CUDA Graph (10 captured launches / graph)
        constexpr int kGraphSteps = 10;
        cudaGraph_t graph{};
        cudaGraphExec_t graph_exec{};
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int g = 0; g < kGraphSteps; ++g) {
            launch_quantize_x_q8_1(d_x, d_xq8, K, stream);
            launch_gemv_q4_0_q8_1_dp4a(d_w_q4, d_xq8, d_y, M, K, stream);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        const float us_graph_batch = time_kernel_us([&]() {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        }, stream, 10, 50);
        const float us_graph = us_graph_batch / static_cast<float>(kGraphSteps);
        print_row(s.label, "Q4_0 __dp4a + CUDA Graph", us_graph, total_q4_q8_bytes, gpu.peak_bw_gbps, cos_dp4a);

        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        CUDA_CHECK(cudaFree(d_w_q4));
        CUDA_CHECK(cudaFree(d_w_fp16));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_xq8));
        CUDA_CHECK(cudaFree(d_y));
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
