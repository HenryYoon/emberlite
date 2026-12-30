#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

#include "emberlite/q4_0.cuh"

namespace emberlite {

struct ModelConfig {
    std::string arch;
    std::string name;
    int n_layers = 0;
    int hidden_dim = 0;
    int ffn_dim = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int vocab_size = 0;
    int max_seq_len = 2048;
    float rms_eps = 1e-6f;
    float rope_freq_base = 1000000.0f;
};

struct DeviceTensor {
    void* data = nullptr;
    uint32_t type = 0;
    uint64_t n_bytes = 0;
    int rows = 0;
    int cols = 0;
};

struct LayerWeights {
    DeviceTensor attn_norm;
    DeviceTensor wq;
    DeviceTensor wk;
    DeviceTensor wv;
    DeviceTensor wo;
    DeviceTensor bq;  // optional (Qwen2/2.5)
    DeviceTensor bk;  // optional
    DeviceTensor bv;  // optional
    DeviceTensor ffn_norm;
    DeviceTensor w_gate;
    DeviceTensor w_up;
    DeviceTensor w_down;
};

class TransformerModel {
public:
    TransformerModel() = default;
    ~TransformerModel();

    TransformerModel(const TransformerModel&) = delete;
    TransformerModel& operator=(const TransformerModel&) = delete;

    // Load all weights from GGUF directly into RTX 3060 VRAM and allocate KV cache + scratch.
    bool load(const std::string& gguf_path, int max_seq_len, std::string& err);
    void free_all();

    // Forward pass through all transformer blocks (updates KV cache at `pos`).
    // If compute_logits is false, skips final norm + lm_head (fast prefill for non-final tokens).
    void forward(int token_id, int pos, bool compute_logits);

    // Runs forward(token_id, pos, true) + GPU argmax and returns the predicted next token ID.
    int forward_argmax(int token_id, int pos);

    const ModelConfig& config() const { return cfg_; }
    double total_weight_mb() const { return static_cast<double>(total_weight_bytes_) / (1024.0 * 1024.0); }
    double total_kv_mb() const { return static_cast<double>(total_kv_bytes_) / (1024.0 * 1024.0); }

private:
    ModelConfig cfg_;
    bool loaded_ = false;
    bool tied_embeddings_ = false;
    uint64_t total_weight_bytes_ = 0;
    uint64_t total_kv_bytes_ = 0;

    DeviceTensor token_embd_;
    DeviceTensor output_norm_;
    DeviceTensor output_weight_;
    std::vector<LayerWeights> layers_;

    std::vector<half*> k_cache_;
    std::vector<half*> v_cache_;

    // Device scratch buffers
    float* d_x_ = nullptr;
    float* d_xb_ = nullptr;
    float* d_xb2_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_att_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_up_ = nullptr;
    float* d_ffn_act_ = nullptr;
    float* d_logits_ = nullptr;
    block_q8_1* d_x_q8_ = nullptr;
    int* d_argmax_ = nullptr;

    cudaStream_t stream_ = nullptr;
};

}  // namespace emberlite
