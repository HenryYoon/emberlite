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

    // Gemma 4 specialized architecture parameters
    bool is_gemma4 = false;
    int sliding_window = 0;
    int head_dim_swa = 0;
    float rope_freq_base_swa = 10000.0f;
    float embed_scale = 1.0f;
    float attn_scale = 0.0f;  // 0 = default 1/sqrt(head_dim), 1.0 for Gemma 4
    bool use_geglu = false;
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
    bool has_fused_gate_up = false;  // Gemma 4 fused ffn_gate_up_exps.weight
    DeviceTensor moe_router;         // ffn_gate_inp.weight [hidden_dim, n_experts]
    DeviceTensor moe_router_scale;   // Gemma 4 ffn_gate_inp.scale [hidden_dim]
    DeviceTensor moe_gate_exps;      // ffn_gate_exps.weight (or ffn_gate_up_exps.weight when fused)
    DeviceTensor moe_up_exps;        // ffn_up_exps.weight (unused when fused)
    DeviceTensor moe_down_exps;      // ffn_down_exps.weight [moe_ffn_dim, hidden_dim, n_experts]
    DeviceTensor moe_down_scale;     // Gemma 4 ffn_down_exps.scale [n_experts]

    // Per-layer attention geometry & Gemma 4 extra norms/scales
    bool is_swa = false;
    int n_kv_heads = 0;
    int head_dim = 0;
    int kv_capacity = 0;  // ring buffer capacity: min(max_seq_len, sliding_window) for SWA layers
    float rope_freq_base = 10000.0f;
    DeviceTensor post_attn_norm;      // post_attention_norm.weight
    DeviceTensor post_ffw_norm;       // post_ffw_norm.weight
    DeviceTensor post_ffw_norm_1;     // post_ffw_norm_1.weight (parallel dense MLP)
    DeviceTensor pre_ffw_norm_2;      // pre_ffw_norm_2.weight (parallel MoE)
    DeviceTensor post_ffw_norm_2;     // post_ffw_norm_2.weight (parallel MoE)
    DeviceTensor layer_output_scale;  // layer_output_scale.weight [1]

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
    // When offloaded layers exist, reserves `lru_cache_mb` (default 2048 MiB) of VRAM
    // for a global GPU LRU Expert Cache to eliminate redundant PCIe DMA transfers.
    bool load(const std::string& gguf_path, int max_seq_len, std::string& err,
              int vram_budget_mb = 0, int lru_cache_mb = 2048, bool kv_q8 = false);
    void free_all();

    // Forward pass through all transformer blocks (updates KV cache at `pos`).
    // If compute_logits is false, skips final norm + lm_head (fast prefill for non-final tokens).
    void forward(int token_id, int pos, bool compute_logits);

    // Runs forward(token_id, pos, true) + GPU argmax and returns the predicted next token ID.
    int forward_argmax(int token_id, int pos);

    // Phase 5: Batched multi-token verification (B <= 8) for lossless speculative decoding.
    // Processes tokens[0..B-1] at positions start_pos..start_pos+B-1 in a single weight-read
    // pass (causal attention) and returns B argmax next-token predictions.
    std::vector<int> forward_verify_batch(const std::vector<int>& tokens, int start_pos);

    void set_use_cuda_graph(bool enabled) { use_cuda_graph_ = enabled; }
    bool cuda_graph_active() const { return decode_graph_exec_ != nullptr; }
    bool kv_is_q8() const { return kv_q8_; }

    const ModelConfig& config() const { return cfg_; }
    double total_weight_mb() const { return static_cast<double>(total_weight_bytes_) / (1024.0 * 1024.0); }
    double total_pinned_mb() const { return static_cast<double>(total_pinned_bytes_) / (1024.0 * 1024.0); }
    double total_kv_mb() const { return static_cast<double>(total_kv_bytes_) / (1024.0 * 1024.0); }
    double total_cache_mb() const { return static_cast<double>(total_cache_bytes_) / (1024.0 * 1024.0); }
    int offloaded_moe_layers() const { return offloaded_moe_layers_; }
    int cache_slots() const { return cache_slots_; }
    uint64_t cache_hits() const { return cache_hits_; }
    uint64_t cache_misses() const { return cache_misses_; }
    void reset_cache_stats() { cache_hits_ = 0; cache_misses_ = 0; }

private:
    struct CacheSlot {
        int layer = -1;
        int expert = -1;
        uint64_t last_used = 0;
    };

    ModelConfig cfg_;
    bool loaded_ = false;
    bool tied_embeddings_ = false;
    uint64_t total_weight_bytes_ = 0;
    uint64_t total_pinned_bytes_ = 0;
    uint64_t total_kv_bytes_ = 0;
    uint64_t total_cache_bytes_ = 0;
    int offloaded_moe_layers_ = 0;

    DeviceTensor token_embd_;
    DeviceTensor output_norm_;
    DeviceTensor output_weight_;
    DeviceTensor rope_freqs_;  // optional Gemma 4 global proportional RoPE freqs
    std::vector<LayerWeights> layers_;

    std::vector<half*> k_cache_;
    std::vector<half*> v_cache_;

    // Phase 4: Per-head symmetric INT8 KV cache (~50% VRAM vs FP16)
    bool kv_q8_ = false;
    std::vector<int8_t*> k_cache_q8_;
    std::vector<int8_t*> v_cache_q8_;
    std::vector<half*> k_scale_q8_;
    std::vector<half*> v_scale_q8_;

    // Device scratch buffers (dense + shared)
    float* d_x_ = nullptr;
    float* d_xb_ = nullptr;
    float* d_xb2_ = nullptr;
    float* d_xb3_ = nullptr;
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

    // Global GPU VRAM LRU Expert Cache for Pinned-RAM offloaded MoE layers
    void* d_stage_gate_ = nullptr;
    void* d_stage_up_ = nullptr;
    void* d_stage_down_ = nullptr;
    size_t cache_gate_stride_ = 0;
    size_t cache_up_stride_ = 0;
    size_t cache_down_stride_ = 0;
    int cache_slots_ = 0;
    std::vector<CacheSlot> cache_meta_;
    std::vector<int> expert_to_slot_;
    uint64_t cache_clock_ = 0;
    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;
    int* d_slot_ids_ = nullptr;    // active slot indices [top_k] on GPU
    int* h_expert_ids_ = nullptr;  // pinned host readback buffer [top_k]
    int* h_slot_ids_ = nullptr;    // pinned host slot-index upload buffer [top_k]

    // Phase 3: Full-layer Decode CUDA Graph capture state
    bool use_cuda_graph_ = true;
    int* d_step_params_ = nullptr;  // [0] = token_id, [1] = pos
    int* h_step_params_ = nullptr;  // pinned host [2]
    cudaGraph_t decode_graph_ = nullptr;
    cudaGraphExec_t decode_graph_exec_ = nullptr;

    // Phase 5: Batched verification scratch buffers (allocated lazily on first verify call, B <= 8)
    static constexpr int kMaxVerifyBatch = 8;
    float* d_bx_ = nullptr;
    float* d_bxb_ = nullptr;
    float* d_bxb2_ = nullptr;
    float* d_bq_ = nullptr;
    float* d_bk_ = nullptr;
    float* d_bv_ = nullptr;
    float* d_batt_ = nullptr;
    float* d_bgate_ = nullptr;
    float* d_bup_ = nullptr;
    float* d_bffn_ = nullptr;
    float* d_blogits_ = nullptr;
    block_q8_1* d_bx_q8_ = nullptr;
    int* d_bargmax_ = nullptr;
    int* d_verify_toks_ = nullptr;  // [kMaxVerifyBatch]
    int* d_verify_pos_ = nullptr;   // [kMaxVerifyBatch]
    int* h_verify_toks_ = nullptr;  // pinned [kMaxVerifyBatch]
    int* h_verify_pos_ = nullptr;   // pinned [kMaxVerifyBatch]
    cudaGraph_t verify_graph_ = nullptr;
    cudaGraphExec_t verify_graph_exec_ = nullptr;
    int verify_graph_B_ = 0;
    void ensure_verify_batch_buffers();
    void forward_verify_graph_body_dev(int B);

    void forward_graph_body_dev();

    cudaStream_t stream_ = nullptr;
};

}  // namespace emberlite
