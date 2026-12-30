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
    bool rope_neox = true;

    // Mixture-of-Experts (MoE) configuration (0 = dense model)
    int n_experts = 0;
    int n_experts_used = 0;
    int moe_ffn_dim = 0;
    int shexp_ffn_dim = 0;
    bool moe_norm_topk = false;
};

struct DeviceTensor {
    void* data = nullptr;
    uint32_t type = 0;
    uint64_t n_bytes = 0;
    int rows = 0;
    int cols = 0;
    int slices = 1;
    size_t slice_bytes = 0;
    bool is_pinned_host = false;
};

struct LayerWeights {
    DeviceTensor attn_norm;
    DeviceTensor wq;
    DeviceTensor wk;
    DeviceTensor wv;
    DeviceTensor wo;
    DeviceTensor bq;      // optional (Qwen2/2.5)
    DeviceTensor bk;      // optional
    DeviceTensor bv;      // optional
    DeviceTensor q_norm;  // optional QK-Norm (OLMoE full-dim, Qwen3/Qwen3-MoE per-head)
    DeviceTensor k_norm;  // optional QK-Norm

    DeviceTensor ffn_norm;

    // Dense FFN weights (used when !is_moe)
    DeviceTensor w_gate;
    DeviceTensor w_up;
    DeviceTensor w_down;

    // MoE FFN weights (3D packed *_exps, used when is_moe)
    bool is_moe = false;
    bool experts_offloaded = false;  // true = *_exps live in Pinned Host RAM, DMA'd per top-k
    DeviceTensor moe_router;     // ffn_gate_inp.weight [hidden_dim, n_experts]
    DeviceTensor moe_gate_exps;  // ffn_gate_exps.weight [hidden_dim, moe_ffn_dim, n_experts]
    DeviceTensor moe_up_exps;    // ffn_up_exps.weight [hidden_dim, moe_ffn_dim, n_experts]
    DeviceTensor moe_down_exps;  // ffn_down_exps.weight [moe_ffn_dim, hidden_dim, n_experts]

    // Optional Shared Expert (Qwen2-MoE / DeepSeek-MoE)
    DeviceTensor shexp_gate_inp;
    DeviceTensor shexp_gate;
    DeviceTensor shexp_up;
    DeviceTensor shexp_down;
};

class TransformerModel {
public:
    TransformerModel() = default;
    ~TransformerModel();

    TransformerModel(const TransformerModel&) = delete;
    TransformerModel& operator=(const TransformerModel&) = delete;

    // Load weights from GGUF into VRAM, automatically spilling MoE expert tensors
    // into Pinned Host RAM (cudaHostAlloc) when exceeding `vram_budget_mb` (0 = auto).
    bool load(const std::string& gguf_path, int max_seq_len, std::string& err,
              int vram_budget_mb = 0);
    void free_all();

    // Forward pass through all transformer blocks (updates KV cache at `pos`).
    // If compute_logits is false, skips final norm + lm_head (fast prefill for non-final tokens).
    void forward(int token_id, int pos, bool compute_logits);

    // Runs forward(token_id, pos, true) + GPU argmax and returns the predicted next token ID.
    int forward_argmax(int token_id, int pos);

    const ModelConfig& config() const { return cfg_; }
    double total_weight_mb() const { return static_cast<double>(total_weight_bytes_) / (1024.0 * 1024.0); }
    double total_pinned_mb() const { return static_cast<double>(total_pinned_bytes_) / (1024.0 * 1024.0); }
    double total_kv_mb() const { return static_cast<double>(total_kv_bytes_) / (1024.0 * 1024.0); }
    int offloaded_moe_layers() const { return offloaded_moe_layers_; }

private:
    ModelConfig cfg_;
    bool loaded_ = false;
    bool tied_embeddings_ = false;
    uint64_t total_weight_bytes_ = 0;
    uint64_t total_pinned_bytes_ = 0;
    uint64_t total_kv_bytes_ = 0;
    int offloaded_moe_layers_ = 0;

    DeviceTensor token_embd_;
    DeviceTensor output_norm_;
    DeviceTensor output_weight_;
    std::vector<LayerWeights> layers_;

    std::vector<half*> k_cache_;
    std::vector<half*> v_cache_;

    // Device scratch buffers (dense + shared)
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

    // Device scratch buffers (MoE)
    float* d_router_logits_ = nullptr;
    int* d_expert_ids_ = nullptr;
    float* d_expert_weights_ = nullptr;
    float* d_moe_gate_ = nullptr;
    float* d_moe_up_ = nullptr;
    float* d_moe_act_ = nullptr;
    float* d_moe_down_ = nullptr;

    // On-demand VRAM staging buffers for Pinned-RAM offloaded MoE layers
    void* d_stage_gate_ = nullptr;
    void* d_stage_up_ = nullptr;
    void* d_stage_down_ = nullptr;
    int* d_slot_ids_ = nullptr;    // [0, 1, ..., top_k - 1] on GPU
    int* h_expert_ids_ = nullptr;  // pinned host readback buffer [top_k]

    cudaStream_t stream_ = nullptr;
};

}  // namespace emberlite
