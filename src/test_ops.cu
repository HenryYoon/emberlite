#include "emberlite/cuda_check.cuh"
#include "emberlite/ops.cuh"
#include "emberlite/q4_0.cuh"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace emberlite;

namespace {

struct Metrics {
    float max_abs_err = 0.0f;
    double cosine_sim = 0.0;
};

Metrics compare(const std::vector<float>& ref, const std::vector<float>& got) {
    Metrics m;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float diff = std::fabs(ref[i] - got[i]);
        if (diff > m.max_abs_err) m.max_abs_err = diff;
        dot += static_cast<double>(ref[i]) * static_cast<double>(got[i]);
        na += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        nb += static_cast<double>(got[i]) * static_cast<double>(got[i]);
    }
    m.cosine_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    return m;
}

template <typename Fn>
float bench_us(Fn&& fn, cudaStream_t stream, int warmup = 20, int iters = 200) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(b, stream));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return (ms * 1000.0f) / static_cast<float>(iters);
}

}  // namespace

int main() {
    const GpuInfo gpu = query_gpu_info(0);
    std::printf("=== emberlite Phase 1 Ops Parity & Benchmark (sm_%d%d, %s) ===\n\n",
                gpu.major, gpu.minor, gpu.name.c_str());

    cudaStream_t stream{};
    CUDA_CHECK(cudaStreamCreate(&stream));

    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    bool all_ok = true;

    // 1. RMSNorm (dim = 5120, Qwen3-14B hidden size)
    {
        constexpr int dim = 5120;
        std::vector<float> hx(dim), hw(dim), href(dim), hgot(dim);
        for (float& v : hx) v = dist(rng);
        for (float& v : hw) v = 1.0f + 0.1f * dist(rng);
        rmsnorm_cpu_ref(hx.data(), hw.data(), href.data(), dim, 1e-6f);

        float *dx, *dw, *dy;
        CUDA_CHECK(cudaMalloc(&dx, dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dw, dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dy, dim * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), dim * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), dim * sizeof(float), cudaMemcpyHostToDevice));

        const float us = bench_us([&]() {
            launch_rmsnorm_f32(dx, dw, dy, dim, 1e-6f, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(hgot.data(), dy, dim * sizeof(float), cudaMemcpyDeviceToHost));
        Metrics m = compare(href, hgot);
        const bool ok = (m.cosine_sim > 0.999999 && m.max_abs_err < 1e-4f);
        all_ok &= ok;
        std::printf("[OP] %-28s time=%6.1f us | max_err=%.6f | cos=%.7f | %s\n",
                    "RMSNorm (dim=5120)", us, m.max_abs_err, m.cosine_sim, ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dw));
        CUDA_CHECK(cudaFree(dy));
    }

    // 2. NeoX RoPE (40 Q heads, 8 KV heads, head_dim=128, pos=4096)
    {
        constexpr int n_heads = 40, n_kv = 8, hd = 128, pos = 4096;
        std::vector<float> hq(n_heads * hd), hk(n_kv * hd);
        for (float& v : hq) v = dist(rng);
        for (float& v : hk) v = dist(rng);
        std::vector<float> hq_ref = hq, hk_ref = hk;
        rope_neox_cpu_ref(hq_ref.data(), hk_ref.data(), n_heads, n_kv, hd, pos, 1000000.0f);

        float *dq, *dk;
        CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dk, hk.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice));

        launch_rope_neox_f32(dq, dk, n_heads, n_kv, hd, pos, 1000000.0f, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> hq_got(hq.size()), hk_got(hk.size());
        CUDA_CHECK(cudaMemcpy(hq_got.data(), dq, hq.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hk_got.data(), dk, hk.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const float us = bench_us([&]() {
            launch_rope_neox_f32(dq, dk, n_heads, n_kv, hd, pos, 1000000.0f, stream);
        }, stream);
        Metrics mq = compare(hq_ref, hq_got);
        Metrics mk = compare(hk_ref, hk_got);
        const float merr = std::fmax(mq.max_abs_err, mk.max_abs_err);
        const double mcos = std::fmin(mq.cosine_sim, mk.cosine_sim);
        const bool ok = (mcos > 0.999999 && merr < 1e-4f);
        all_ok &= ok;
        std::printf("[OP] %-28s time=%6.1f us | max_err=%.6f | cos=%.7f | %s\n",
                    "RoPE NeoX (40Q/8KV, d=128)", us, merr, mcos, ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(dq));
        CUDA_CHECK(cudaFree(dk));
    }

    // 3. Fused SwiGLU (ffn_dim = 13824, Qwen3-14B)
    {
        constexpr int n = 13824;
        std::vector<float> hg(n), hu(n), href(n), hgot(n);
        for (float& v : hg) v = dist(rng);
        for (float& v : hu) v = dist(rng);
        swiglu_cpu_ref(hg.data(), hu.data(), href.data(), n);

        float *dg, *du, *dout;
        CUDA_CHECK(cudaMalloc(&dg, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&du, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dg, hg.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(du, hu.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        const float us = bench_us([&]() {
            launch_swiglu_f32(dg, du, dout, n, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(hgot.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost));
        Metrics m = compare(href, hgot);
        const bool ok = (m.cosine_sim > 0.999999 && m.max_abs_err < 1e-4f);
        all_ok &= ok;
        std::printf("[OP] %-28s time=%6.1f us | max_err=%.6f | cos=%.7f | %s\n",
                    "SwiGLU Fused (n=13824)", us, m.max_abs_err, m.cosine_sim, ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(dg));
        CUDA_CHECK(cudaFree(du));
        CUDA_CHECK(cudaFree(dout));
    }

    // 4. GQA Decode Attention (40 Q heads, 8 KV heads, head_dim=128, FP16 KV)
    for (int seq_len : {1024, 8192}) {
        constexpr int n_heads = 40, n_kv = 8, hd = 128;
        std::vector<float> hq(n_heads * hd), hgot(n_heads * hd);
        for (float& v : hq) v = dist(rng);
        const size_t kv_elems = static_cast<size_t>(seq_len) * n_kv * hd;
        std::vector<half> hk(kv_elems), hv(kv_elems);
        for (size_t i = 0; i < kv_elems; ++i) {
            hk[i] = __float2half(dist(rng));
            hv[i] = __float2half(dist(rng));
        }

        float *dq, *dout;
        half *dk, *dv;
        CUDA_CHECK(cudaMalloc(&dq, hq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, hq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dk, kv_elems * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dv, kv_elems * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk, hk.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv, hv.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice));

        const float us = bench_us([&]() {
            launch_gqa_decode_f16kv(dq, dk, dv, dout, n_heads, n_kv, hd, seq_len, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(hgot.data(), dout, hgot.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const double kv_bytes = 2.0 * static_cast<double>(kv_elems) * sizeof(half);
        const double bw = (kv_bytes / (us * 1.0e-6)) / 1.0e9;

        if (seq_len == 1024) {
            std::vector<float> href(n_heads * hd);
            gqa_decode_cpu_ref(hq.data(), hk.data(), hv.data(), href.data(),
                               n_heads, n_kv, hd, seq_len);
            Metrics m = compare(href, hgot);
            const bool ok = (m.cosine_sim > 0.99999 && m.max_abs_err < 1e-3f);
            all_ok &= ok;
            std::printf("[OP] GQA Decode (seq=%4d)       time=%6.1f us | BW=%6.1f GB/s | max_err=%.6f | cos=%.7f | %s\n",
                        seq_len, us, bw, m.max_abs_err, m.cosine_sim, ok ? "PASS" : "FAIL");
        } else {
            std::printf("[OP] GQA Decode (seq=%4d)       time=%6.1f us | BW=%6.1f GB/s (%.1f%% peak)\n",
                        seq_len, us, bw, 100.0 * bw / gpu.peak_bw_gbps);
        }

        CUDA_CHECK(cudaFree(dq));
        CUDA_CHECK(cudaFree(dout));
        CUDA_CHECK(cudaFree(dk));
        CUDA_CHECK(cudaFree(dv));
    }

    // 5. MoE Router Softmax + Top-K (64 experts, top-8, OLMoE / Qwen3-MoE shape)
    {
        constexpr int n_exp = 64, top_k = 8;
        std::vector<float> hlogits(n_exp), href_w(top_k), hgot_w(top_k);
        std::vector<int> href_id(top_k), hgot_id(top_k);
        for (float& v : hlogits) v = dist(rng) * 3.0f;
        moe_router_topk_cpu_ref(hlogits.data(), n_exp, top_k, false, href_id.data(), href_w.data());

        float *dlog, *dw;
        int* did;
        CUDA_CHECK(cudaMalloc(&dlog, n_exp * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&did, top_k * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&dw, top_k * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dlog, hlogits.data(), n_exp * sizeof(float), cudaMemcpyHostToDevice));

        const float us = bench_us([&]() {
            launch_moe_router_topk_f32(dlog, n_exp, top_k, false, did, dw, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(hgot_id.data(), did, top_k * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hgot_w.data(), dw, top_k * sizeof(float), cudaMemcpyDeviceToHost));

        bool ids_match = (href_id == hgot_id);
        Metrics m = compare(href_w, hgot_w);
        const bool ok = ids_match && (m.max_abs_err < 1e-5f);
        all_ok &= ok;
        std::printf("[OP] %-28s time=%6.1f us | max_err=%.6f | ids=%s | %s\n",
                    "MoE Router (64E/top-8)", us, m.max_abs_err,
                    ids_match ? "EXACT" : "DIFF", ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(dlog));
        CUDA_CHECK(cudaFree(did));
        CUDA_CHECK(cudaFree(dw));
    }

    // 6. Q4_K x Q8_1 __dp4a GEMV (numerical parity + RTX 3060 bandwidth benchmark)
    {
        constexpr int M = 4096, K = 4096;
        const int nb = K / QK_K;
        std::vector<block_q4_K> hw(static_cast<size_t>(M) * nb);
        std::vector<float> hx(K), href(M), hgot(M);
        std::uniform_int_distribution<int> u8dist(0, 255);
        for (float& v : hx) v = dist(rng);
        for (auto& blk : hw) {
            blk.dm = __floats2half2_rn(0.02f + 0.01f * std::fabs(dist(rng)),
                                       0.01f + 0.01f * std::fabs(dist(rng)));
            for (int i = 0; i < 12; ++i) blk.scales[i] = static_cast<uint8_t>(u8dist(rng) & 0x3F);
            for (int i = 0; i < QK_K / 2; ++i) blk.qs[i] = static_cast<uint8_t>(u8dist(rng));
        }
        gemv_q4_k_cpu_ref(hw.data(), hx.data(), href.data(), M, K);

        block_q4_K* dw = nullptr;
        block_q8_1* dxq8 = nullptr;
        float *dx = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(block_q4_K)));
        CUDA_CHECK(cudaMalloc(&dx, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dxq8, (K / QK8_1) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dy, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(block_q4_K), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        const float us = bench_us([&]() {
            launch_quantize_x_q8_1(dx, dxq8, K, stream);
            launch_gemv_q4_k_q8_1_dp4a(dw, dxq8, dy, M, K, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(hgot.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));

        Metrics m = compare(href, hgot);
        const double bytes = static_cast<double>(hw.size() * sizeof(block_q4_K) + K * sizeof(float) + M * sizeof(float));
        const double bw = (bytes / (us * 1.0e-6)) / 1.0e9;
        const bool ok = (m.cosine_sim > 0.9999);
        all_ok &= ok;
        std::printf("[OP] %-28s time=%6.1f us | BW=%6.1f GB/s (%.1f%%) | cos=%.6f | %s\n",
                    "Q4_K __dp4a (4096x4096)", us, bw, 100.0 * bw / gpu.peak_bw_gbps,
                    m.cosine_sim, ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(dw));
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dxq8));
        CUDA_CHECK(cudaFree(dy));
    }

    // 7. Q5_K x Q8_1 __dp4a GEMV (numerical parity + RTX 3060 bandwidth benchmark)
    {
        constexpr int M = 4096, K = 4096;
        const int nb = K / QK_K;
        std::vector<block_q5_K> hw(static_cast<size_t>(M) * nb);
        std::vector<float> hx(K), href(M), hgot(M);
        std::uniform_int_distribution<int> u8dist(0, 255);
        for (float& v : hx) v = dist(rng);
        for (auto& blk : hw) {
            blk.dm = __floats2half2_rn(0.02f + 0.01f * std::fabs(dist(rng)),
                                       0.01f + 0.01f * std::fabs(dist(rng)));
            for (int i = 0; i < 12; ++i) blk.scales[i] = static_cast<uint8_t>(u8dist(rng) & 0x3F);
            for (int i = 0; i < QK_K / 8; ++i) blk.qh[i] = static_cast<uint8_t>(u8dist(rng));
            for (int i = 0; i < QK_K / 2; ++i) blk.qs[i] = static_cast<uint8_t>(u8dist(rng));
        }
        gemv_q5_k_cpu_ref(hw.data(), hx.data(), href.data(), M, K);

        block_q5_K* dw = nullptr;
        block_q8_1* dxq8 = nullptr;
        float *dx = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(block_q5_K)));
        CUDA_CHECK(cudaMalloc(&dx, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dxq8, (K / QK8_1) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dy, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(block_q5_K), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        const float us = bench_us([&]() {
            launch_quantize_x_q8_1(dx, dxq8, K, stream);
            launch_gemv_q5_k_q8_1_dp4a(dw, dxq8, dy, M, K, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(hgot.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));

        Metrics m = compare(href, hgot);
        const double bytes = static_cast<double>(hw.size() * sizeof(block_q5_K) + K * sizeof(float) + M * sizeof(float));
        const double bw = (bytes / (us * 1.0e-6)) / 1.0e9;
        const bool ok = (m.cosine_sim > 0.9999);
        all_ok &= ok;
        std::printf("[OP] %-28s time=%6.1f us | BW=%6.1f GB/s (%.1f%%) | cos=%.6f | %s\n",
                    "Q5_K __dp4a (4096x4096)", us, bw, 100.0 * bw / gpu.peak_bw_gbps,
                    m.cosine_sim, ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(dw));
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dxq8));
        CUDA_CHECK(cudaFree(dy));
    }

    // 8. Q5_0 x Q8_1 __dp4a GEMV (Gemma 4 ffn_down_exps, 2-byte aligned)
    {
        constexpr int M = 2816, K = 704;
        const int nb = K / QK4_0;
        std::vector<block_q5_0> hw(static_cast<size_t>(M) * nb);
        std::vector<float> hx(K), href(M), hgot(M);
        std::uniform_int_distribution<int> u8dist(0, 255);
        for (float& v : hx) v = dist(rng);
        for (auto& blk : hw) {
            blk.d = __float2half(0.05f + 0.02f * std::fabs(dist(rng)));
            for (int i = 0; i < 4; ++i) blk.qh[i] = static_cast<uint8_t>(u8dist(rng));
            for (int i = 0; i < QK4_0 / 2; ++i) blk.qs[i] = static_cast<uint8_t>(u8dist(rng));
        }
        gemv_q5_0_cpu_ref(hw.data(), hx.data(), href.data(), M, K);

        block_q5_0* dw = nullptr;
        block_q8_1* dxq8 = nullptr;
        float *dx = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(block_q5_0)));
        CUDA_CHECK(cudaMalloc(&dx, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dxq8, (K / QK8_1) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dy, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(block_q5_0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        const float us = bench_us([&]() {
            launch_quantize_x_q8_1(dx, dxq8, K, stream);
            launch_gemv_q5_0_q8_1_dp4a(dw, dxq8, dy, M, K, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(hgot.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));

        Metrics m = compare(href, hgot);
        const double bytes = static_cast<double>(hw.size() * sizeof(block_q5_0) + K * sizeof(float) + M * sizeof(float));
        const double bw = (bytes / (us * 1.0e-6)) / 1.0e9;
        const bool ok = (m.cosine_sim > 0.9999);
        all_ok &= ok;
        std::printf("[OP] %-28s time=%6.1f us | BW=%6.1f GB/s (%.1f%%) | cos=%.6f | %s\n",
                    "Q5_0 __dp4a (2816x704)", us, bw, 100.0 * bw / gpu.peak_bw_gbps,
                    m.cosine_sim, ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(dw));
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dxq8));
        CUDA_CHECK(cudaFree(dy));
    }

    // 9. IQ4_NL x Q8_1 __dp4a GEMV (Gemma 4 UD-Q2_K_XL ffn_down_exps, 2-byte aligned)
    {
        constexpr int M = 2816, K = 704;
        const int nb = K / QK4_0;
        std::vector<block_iq4_nl> hw(static_cast<size_t>(M) * nb);
        std::vector<float> hx(K), href(M), hgot(M);
        std::uniform_int_distribution<int> u8dist(0, 255);
        for (float& v : hx) v = dist(rng);
        for (auto& blk : hw) {
            blk.d = __float2half(0.01f + 0.005f * std::fabs(dist(rng)));
            for (int i = 0; i < QK4_0 / 2; ++i) blk.qs[i] = static_cast<uint8_t>(u8dist(rng));
        }
        gemv_iq4_nl_cpu_ref(hw.data(), hx.data(), href.data(), M, K);

        block_iq4_nl* dw = nullptr;
        block_q8_1* dxq8 = nullptr;
        float *dx = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(block_iq4_nl)));
        CUDA_CHECK(cudaMalloc(&dx, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dxq8, (K / QK8_1) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dy, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(block_iq4_nl), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        const float us = bench_us([&]() {
            launch_quantize_x_q8_1(dx, dxq8, K, stream);
            launch_gemv_iq4_nl_q8_1_dp4a(dw, dxq8, dy, M, K, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(hgot.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));

        Metrics m = compare(href, hgot);
        const double bytes = static_cast<double>(hw.size() * sizeof(block_iq4_nl) + K * sizeof(float) + M * sizeof(float));
        const double bw = (bytes / (us * 1.0e-6)) / 1.0e9;
        const bool ok = (m.cosine_sim > 0.9999);
        all_ok &= ok;
        std::printf("[OP] %-28s time=%6.1f us | BW=%6.1f GB/s (%.1f%%) | cos=%.6f | %s\n",
                    "IQ4_NL __dp4a (2816x704)", us, bw, 100.0 * bw / gpu.peak_bw_gbps,
                    m.cosine_sim, ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(dw));
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dxq8));
        CUDA_CHECK(cudaFree(dy));
    }

    // 10. IQ2_XS x Q8_1 __dp4a GEMV (Gemma 4 UD-Q2_K_XL ffn_gate_up_exps, 2-byte aligned)
    {
        constexpr int M = 1408, K = 2816;
        const int nb = K / QK_K;
        std::vector<block_iq2_xs> hw(static_cast<size_t>(M) * nb);
        std::vector<float> hx(K), href(M), hgot(M);
        std::uniform_int_distribution<int> u8dist(0, 255);
        std::uniform_int_distribution<int> u16dist(0, 65535);
        for (float& v : hx) v = dist(rng);
        for (auto& blk : hw) {
            blk.d = __float2half(0.02f + 0.01f * std::fabs(dist(rng)));
            for (int i = 0; i < QK_K / 8; ++i) blk.qs[i] = static_cast<uint16_t>(u16dist(rng));
            for (int i = 0; i < QK_K / 32; ++i) blk.scales[i] = static_cast<uint8_t>(u8dist(rng));
        }
        gemv_iq2_xs_cpu_ref(hw.data(), hx.data(), href.data(), M, K);

        block_iq2_xs* dw = nullptr;
        block_q8_1* dxq8 = nullptr;
        float *dx = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(block_iq2_xs)));
        CUDA_CHECK(cudaMalloc(&dx, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dxq8, (K / QK8_1) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dy, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(block_iq2_xs), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        const float us = bench_us([&]() {
            launch_quantize_x_q8_1(dx, dxq8, K, stream);
            launch_gemv_iq2_xs_q8_1_dp4a(dw, dxq8, dy, M, K, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(hgot.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));

        Metrics m = compare(href, hgot);
        const double bytes = static_cast<double>(hw.size() * sizeof(block_iq2_xs) + K * sizeof(float) + M * sizeof(float));
        const double bw = (bytes / (us * 1.0e-6)) / 1.0e9;
        const bool ok = (m.cosine_sim > 0.9999);
        all_ok &= ok;
        std::printf("[OP] %-28s time=%6.1f us | BW=%6.1f GB/s (%.1f%%) | cos=%.6f | %s\n",
                    "IQ2_XS __dp4a (1408x2816)", us, bw, 100.0 * bw / gpu.peak_bw_gbps,
                    m.cosine_sim, ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(dw));
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dxq8));
        CUDA_CHECK(cudaFree(dy));
    }

    // 11. IQ3_XXS x Q8_1 __dp4a GEMV (Gemma 4 UD-Q2_K_XL layer 0 ffn_gate_up_exps, 2-byte aligned)
    {
        constexpr int M = 1408, K = 2816;
        const int nb = K / QK_K;
        std::vector<block_iq3_xxs> hw(static_cast<size_t>(M) * nb);
        std::vector<float> hx(K), href(M), hgot(M);
        std::uniform_int_distribution<int> u8dist(0, 255);
        for (float& v : hx) v = dist(rng);
        for (auto& blk : hw) {
            blk.d = __float2half(0.02f + 0.01f * std::fabs(dist(rng)));
            for (int i = 0; i < 3 * QK_K / 8; ++i) blk.qs[i] = static_cast<uint8_t>(u8dist(rng));
        }
        gemv_iq3_xxs_cpu_ref(hw.data(), hx.data(), href.data(), M, K);

        block_iq3_xxs* dw = nullptr;
        block_q8_1* dxq8 = nullptr;
        float *dx = nullptr, *dy = nullptr;
        CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(block_iq3_xxs)));
        CUDA_CHECK(cudaMalloc(&dx, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dxq8, (K / QK8_1) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dy, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(block_iq3_xxs), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        const float us = bench_us([&]() {
            launch_quantize_x_q8_1(dx, dxq8, K, stream);
            launch_gemv_iq3_xxs_q8_1_dp4a(dw, dxq8, dy, M, K, stream);
        }, stream);
        CUDA_CHECK(cudaMemcpy(hgot.data(), dy, M * sizeof(float), cudaMemcpyDeviceToHost));

        Metrics m = compare(href, hgot);
        const double bytes = static_cast<double>(hw.size() * sizeof(block_iq3_xxs) + K * sizeof(float) + M * sizeof(float));
        const double bw = (bytes / (us * 1.0e-6)) / 1.0e9;
        const bool ok = (m.cosine_sim > 0.9999);
        all_ok &= ok;
        std::printf("[OP] %-28s time=%6.1f us | BW=%6.1f GB/s (%.1f%%) | cos=%.6f | %s\n",
                    "IQ3_XXS __dp4a (1408x2816)", us, bw, 100.0 * bw / gpu.peak_bw_gbps,
                    m.cosine_sim, ok ? "PASS" : "FAIL");
        CUDA_CHECK(cudaFree(dw));
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dxq8));
        CUDA_CHECK(cudaFree(dy));
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    return all_ok ? 0 : 1;
}
