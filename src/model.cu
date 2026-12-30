#include "emberlite/model.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "emberlite/cuda_check.cuh"
#include "emberlite/gguf.hpp"
#include "emberlite/ops.cuh"
#include "emberlite/q4_0.cuh"

namespace emberlite {

namespace {

bool get_meta_int(const std::unordered_map<std::string, std::string>& meta,
                  const std::string& key, int& out) {
    auto it = meta.find(key);
    if (it == meta.end()) return false;
    try {
        out = static_cast<int>(std::stoll(it->second));
        return true;
    } catch (...) {
        return false;
    }
}

bool get_meta_float(const std::unordered_map<std::string, std::string>& meta,
                    const std::string& key, float& out) {
    auto it = meta.find(key);
    if (it == meta.end()) return false;
    try {
        out = std::stof(it->second);
        return true;
    } catch (...) {
        return false;
    }
}

bool get_meta_bool(const std::unordered_map<std::string, std::string>& meta,
                   const std::string& key, bool& out) {
    auto it = meta.find(key);
    if (it == meta.end()) return false;
    if (it->second == "true" || it->second == "1") {
        out = true;
        return true;
    }
    if (it->second == "false" || it->second == "0") {
        out = false;
        return true;
    }
    return false;
}

bool load_tensor_to_gpu(FILE* fp,
                        uint64_t data_offset,
                        const GgufTensorInfo& info,
                        std::vector<uint8_t>& staging,
                        DeviceTensor& dst,
                        std::string& err) {
    const uint64_t n_elem = info.n_elements();
    const uint64_t n_bytes = ggml_type_bytes(info.type, n_elem);
    if (n_bytes == 0) {
        err = "Unsupported ggml_type (" + std::to_string(info.type) +
              ") for tensor " + info.name;
        return false;
    }

    if (staging.size() < n_bytes) {
        staging.resize(n_bytes);
    }

    const uint64_t file_pos = data_offset + info.offset;
    if (fseeko(fp, static_cast<off_t>(file_pos), SEEK_SET) != 0) {
        err = "fseeko failed for tensor " + info.name;
        return false;
    }
    if (fread(staging.data(), 1, n_bytes, fp) != n_bytes) {
        err = "fread failed for tensor " + info.name;
        return false;
    }

    void* d_ptr = nullptr;
    cudaError_t ce = cudaMalloc(&d_ptr, n_bytes);
    if (ce != cudaSuccess) {
        err = std::string("cudaMalloc failed for ") + info.name + ": " +
              cudaGetErrorString(ce);
        return false;
    }
    ce = cudaMemcpy(d_ptr, staging.data(), n_bytes, cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        cudaFree(d_ptr);
        err = std::string("cudaMemcpy failed for ") + info.name + ": " +
              cudaGetErrorString(ce);
        return false;
    }

    dst.data = d_ptr;
    dst.type = info.type;
    dst.n_bytes = n_bytes;
    dst.is_pinned_host = false;
    if (info.n_dims >= 3) {
        dst.cols = static_cast<int>(info.dims[0]);
        dst.rows = static_cast<int>(info.dims[1]);
        dst.slices = static_cast<int>(info.dims[2]);
        dst.slice_bytes = static_cast<size_t>(n_bytes / static_cast<uint64_t>(dst.slices));
    } else if (info.n_dims == 2) {
        dst.cols = static_cast<int>(info.dims[0]);
        dst.rows = static_cast<int>(info.dims[1]);
        dst.slices = 1;
        dst.slice_bytes = static_cast<size_t>(n_bytes);
    } else {
        dst.rows = static_cast<int>(info.dims[0]);
        dst.cols = 1;
        dst.slices = 1;
        dst.slice_bytes = static_cast<size_t>(n_bytes);
    }
    return true;
}

bool load_tensor_to_pinned_host(FILE* fp,
                                uint64_t data_offset,
                                const GgufTensorInfo& info,
                                DeviceTensor& dst,
                                std::string& err) {
    const uint64_t n_elem = info.n_elements();
    const uint64_t n_bytes = ggml_type_bytes(info.type, n_elem);
    if (n_bytes == 0) {
        err = "Unsupported ggml_type (" + std::to_string(info.type) +
              ") for tensor " + info.name;
        return false;
    }

    void* h_ptr = nullptr;
    cudaError_t ce = cudaHostAlloc(&h_ptr, n_bytes, cudaHostAllocDefault);
    if (ce != cudaSuccess) {
        err = std::string("cudaHostAlloc failed for ") + info.name + ": " +
              cudaGetErrorString(ce);
        return false;
    }

    const uint64_t file_pos = data_offset + info.offset;
    if (fseeko(fp, static_cast<off_t>(file_pos), SEEK_SET) != 0) {
        cudaFreeHost(h_ptr);
        err = "fseeko failed for tensor " + info.name;
        return false;
    }
    if (fread(h_ptr, 1, n_bytes, fp) != n_bytes) {
        cudaFreeHost(h_ptr);
        err = "fread failed for tensor " + info.name;
        return false;
    }

    dst.data = h_ptr;
    dst.type = info.type;
    dst.n_bytes = n_bytes;
    dst.is_pinned_host = true;
    if (info.n_dims >= 3) {
        dst.cols = static_cast<int>(info.dims[0]);
        dst.rows = static_cast<int>(info.dims[1]);
        dst.slices = static_cast<int>(info.dims[2]);
        dst.slice_bytes = static_cast<size_t>(n_bytes / static_cast<uint64_t>(dst.slices));
    } else if (info.n_dims == 2) {
        dst.cols = static_cast<int>(info.dims[0]);
        dst.rows = static_cast<int>(info.dims[1]);
        dst.slices = 1;
        dst.slice_bytes = static_cast<size_t>(n_bytes);
    } else {
        dst.rows = static_cast<int>(info.dims[0]);
        dst.cols = 1;
        dst.slices = 1;
        dst.slice_bytes = static_cast<size_t>(n_bytes);
    }
    return true;
}

void free_tensor(DeviceTensor& t) {
    if (t.data != nullptr) {
        if (t.is_pinned_host) {
            cudaFreeHost(t.data);
        } else {
            cudaFree(t.data);
        }
        t.data = nullptr;
    }
    t.n_bytes = 0;
    t.slice_bytes = 0;
    t.is_pinned_host = false;
}

}  // namespace

TransformerModel::~TransformerModel() {
    free_all();
}

void TransformerModel::free_all() {
    if (verify_graph_exec_ != nullptr) {
        cudaGraphExecDestroy(verify_graph_exec_);
        verify_graph_exec_ = nullptr;
    }
    if (verify_graph_ != nullptr) {
        cudaGraphDestroy(verify_graph_);
        verify_graph_ = nullptr;
    }
    verify_graph_B_ = 0;
    if (decode_graph_exec_ != nullptr) {
        cudaGraphExecDestroy(decode_graph_exec_);
        decode_graph_exec_ = nullptr;
    }
    if (decode_graph_ != nullptr) {
        cudaGraphDestroy(decode_graph_);
        decode_graph_ = nullptr;
    }
    if (stream_ != nullptr) {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }

    free_tensor(token_embd_);
    free_tensor(output_norm_);
    free_tensor(rope_freqs_);
    if (!tied_embeddings_) {
        free_tensor(output_weight_);
    } else {
        output_weight_.data = nullptr;
    }

    for (auto& L : layers_) {
        free_tensor(L.attn_norm);
        free_tensor(L.wq);
        free_tensor(L.wk);
        free_tensor(L.wv);
        free_tensor(L.wo);
        free_tensor(L.bq);
        free_tensor(L.bk);
        free_tensor(L.bv);
        free_tensor(L.q_norm);
        free_tensor(L.k_norm);
        free_tensor(L.ffn_norm);
        free_tensor(L.w_gate);
        free_tensor(L.w_up);
        free_tensor(L.w_down);
        free_tensor(L.moe_router);
        free_tensor(L.moe_router_scale);
        free_tensor(L.moe_gate_exps);
        free_tensor(L.moe_up_exps);
        free_tensor(L.moe_down_exps);
        free_tensor(L.moe_down_scale);
        free_tensor(L.post_attn_norm);
        free_tensor(L.post_ffw_norm);
        free_tensor(L.post_ffw_norm_1);
        free_tensor(L.pre_ffw_norm_2);
        free_tensor(L.post_ffw_norm_2);
        free_tensor(L.layer_output_scale);
        free_tensor(L.shexp_gate_inp);
        free_tensor(L.shexp_gate);
        free_tensor(L.shexp_up);
        free_tensor(L.shexp_down);
    }
    layers_.clear();

    for (half* p : k_cache_) {
        if (p) cudaFree(p);
    }
    for (half* p : v_cache_) {
        if (p) cudaFree(p);
    }
    k_cache_.clear();
    v_cache_.clear();

    for (int8_t* p : k_cache_q8_) { if (p) cudaFree(p); }
    for (int8_t* p : v_cache_q8_) { if (p) cudaFree(p); }
    for (half* p : k_scale_q8_) { if (p) cudaFree(p); }
    for (half* p : v_scale_q8_) { if (p) cudaFree(p); }
    k_cache_q8_.clear();
    v_cache_q8_.clear();
    k_scale_q8_.clear();
    v_scale_q8_.clear();
    kv_q8_ = false;

    auto safe_free = [](auto*& p) {
        if (p != nullptr) {
            cudaFree(p);
            p = nullptr;
        }
    };
    safe_free(d_x_);
    safe_free(d_xb_);
    safe_free(d_xb2_);
    safe_free(d_xb3_);
    safe_free(d_q_);
    safe_free(d_k_);
    safe_free(d_v_);
    safe_free(d_att_);
    safe_free(d_gate_);
    safe_free(d_up_);
    safe_free(d_ffn_act_);
    safe_free(d_logits_);
    safe_free(d_x_q8_);
    safe_free(d_argmax_);
    safe_free(d_router_logits_);
    safe_free(d_expert_ids_);
    safe_free(d_expert_weights_);
    safe_free(d_moe_gate_);
    safe_free(d_moe_up_);
    safe_free(d_moe_act_);
    safe_free(d_moe_down_);
    safe_free(d_stage_gate_);
    safe_free(d_stage_up_);
    safe_free(d_stage_down_);
    safe_free(d_slot_ids_);
    safe_free(d_step_params_);
    safe_free(d_bx_);
    safe_free(d_bxb_);
    safe_free(d_bxb2_);
    safe_free(d_bq_);
    safe_free(d_bk_);
    safe_free(d_bv_);
    safe_free(d_batt_);
    safe_free(d_bgate_);
    safe_free(d_bup_);
    safe_free(d_bffn_);
    safe_free(d_blogits_);
    safe_free(d_bx_q8_);
    safe_free(d_bargmax_);
    safe_free(d_verify_toks_);
    safe_free(d_verify_pos_);
    if (h_verify_toks_ != nullptr) { cudaFreeHost(h_verify_toks_); h_verify_toks_ = nullptr; }
    if (h_verify_pos_ != nullptr) { cudaFreeHost(h_verify_pos_); h_verify_pos_ = nullptr; }
    if (h_step_params_ != nullptr) {
        cudaFreeHost(h_step_params_);
        h_step_params_ = nullptr;
    }
    if (h_expert_ids_ != nullptr) {
        cudaFreeHost(h_expert_ids_);
        h_expert_ids_ = nullptr;
    }
    if (h_slot_ids_ != nullptr) {
        cudaFreeHost(h_slot_ids_);
        h_slot_ids_ = nullptr;
    }
    cache_meta_.clear();
    expert_to_slot_.clear();
    cache_slots_ = 0;
    cache_gate_stride_ = 0;
    cache_up_stride_ = 0;
    cache_down_stride_ = 0;
    cache_clock_ = 0;
    cache_hits_ = 0;
    cache_misses_ = 0;

    loaded_ = false;
    tied_embeddings_ = false;
    total_weight_bytes_ = 0;
    total_pinned_bytes_ = 0;
    total_kv_bytes_ = 0;
    total_cache_bytes_ = 0;
    offloaded_moe_layers_ = 0;
}

bool TransformerModel::load(const std::string& gguf_path, int max_seq_len, std::string& err,
                            int vram_budget_mb, int lru_cache_mb, bool kv_q8) {
    free_all();
    kv_q8_ = kv_q8;

    GgufFile gguf;
    if (!parse_gguf_header(gguf_path, gguf, err)) {
        return false;
    }

    auto arch_it = gguf.meta_summary.find("general.architecture");
    if (arch_it == gguf.meta_summary.end()) {
        err = "GGUF missing general.architecture";
        return false;
    }
    cfg_ = ModelConfig{};
    cfg_.arch = arch_it->second;
    auto name_it = gguf.meta_summary.find("general.name");
    cfg_.name = (name_it != gguf.meta_summary.end()) ? name_it->second : gguf_path;

    const std::string p = cfg_.arch + ".";
    if (!get_meta_int(gguf.meta_summary, p + "block_count", cfg_.n_layers) ||
        !get_meta_int(gguf.meta_summary, p + "embedding_length", cfg_.hidden_dim) ||
        !get_meta_int(gguf.meta_summary, p + "attention.head_count", cfg_.n_heads)) {
        err = "GGUF missing required architecture metadata for arch=" + cfg_.arch;
        return false;
    }

    get_meta_int(gguf.meta_summary, p + "feed_forward_length", cfg_.ffn_dim);
    get_meta_int(gguf.meta_summary, p + "expert_count", cfg_.n_experts);
    get_meta_int(gguf.meta_summary, p + "expert_used_count", cfg_.n_experts_used);
    if (!get_meta_int(gguf.meta_summary, p + "expert_feed_forward_length", cfg_.moe_ffn_dim)) {
        cfg_.moe_ffn_dim = cfg_.ffn_dim;
    }
    if (cfg_.ffn_dim == 0) {
        cfg_.ffn_dim = cfg_.moe_ffn_dim;
    }
    get_meta_int(gguf.meta_summary, p + "expert_shared_feed_forward_length", cfg_.shexp_ffn_dim);

    // Default top-k weight renormalization by architecture unless explicitly specified in GGUF
    if (!get_meta_bool(gguf.meta_summary, p + "expert_weights_norm", cfg_.moe_norm_topk)) {
        cfg_.moe_norm_topk = (cfg_.arch == "qwen3moe" || cfg_.arch == "mixtral" || cfg_.arch == "gemma4");
    }

    // Default RoPE layout by architecture: Qwen/OLMoE/NeoX/Gemma/Phi3 use half-split NeoX;
    // Llama/Mixtral/DeepSeek use standard interleaved pairs.
    cfg_.rope_neox = (cfg_.arch == "qwen2" || cfg_.arch == "qwen2moe" ||
                      cfg_.arch == "qwen3" || cfg_.arch == "qwen3moe" ||
                      cfg_.arch == "olmoe" || cfg_.arch == "olmo2" ||
                      cfg_.arch == "gptneox" || cfg_.arch == "gemma" ||
                      cfg_.arch == "gemma2" || cfg_.arch == "gemma4" || cfg_.arch == "phi3");

    cfg_.is_gemma4 = (cfg_.arch == "gemma4");
    if (cfg_.is_gemma4) {
        cfg_.embed_scale = std::sqrt(static_cast<float>(cfg_.hidden_dim));
        cfg_.attn_scale = 1.0f;  // Gemma 4 uses self.scaling = 1.0
        cfg_.use_geglu = true;
        get_meta_int(gguf.meta_summary, p + "attention.sliding_window", cfg_.sliding_window);
        get_meta_int(gguf.meta_summary, p + "attention.key_length_swa", cfg_.head_dim_swa);
        get_meta_float(gguf.meta_summary, p + "rope.freq_base_swa", cfg_.rope_freq_base_swa);
    }

    // Parse optional per-layer arrays (Gemma 4 head_count_kv and sliding_window_pattern)
    std::vector<int> kv_heads_arr;
    if (auto it = gguf.meta_summary.find(p + "attention.head_count_kv"); it != gguf.meta_summary.end()) {
        if (it->second.find(',') != std::string::npos) {
            size_t start = 0;
            while (start < it->second.size()) {
                size_t comma = it->second.find(',', start);
                std::string tok = (comma == std::string::npos) ? it->second.substr(start)
                                                               : it->second.substr(start, comma - start);
                kv_heads_arr.push_back(std::stoi(tok));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
            if (!kv_heads_arr.empty()) cfg_.n_kv_heads = kv_heads_arr[0];
        } else {
            cfg_.n_kv_heads = std::stoi(it->second);
        }
    } else {
        cfg_.n_kv_heads = cfg_.n_heads;
    }

    std::vector<bool> swa_arr(cfg_.n_layers, false);
    if (auto it = gguf.meta_summary.find(p + "attention.sliding_window_pattern"); it != gguf.meta_summary.end()) {
        size_t start = 0;
        int idx = 0;
        while (start < it->second.size() && idx < cfg_.n_layers) {
            size_t comma = it->second.find(',', start);
            std::string tok = (comma == std::string::npos) ? it->second.substr(start)
                                                           : it->second.substr(start, comma - start);
            swa_arr[idx++] = (tok == "true" || tok == "1");
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    if (!get_meta_int(gguf.meta_summary, p + "attention.key_length", cfg_.head_dim)) {
        cfg_.head_dim = cfg_.hidden_dim / cfg_.n_heads;
    }
    if (!get_meta_float(gguf.meta_summary, p + "attention.layer_norm_rms_epsilon", cfg_.rms_eps)) {
        cfg_.rms_eps = 1e-6f;
    }
    if (!get_meta_float(gguf.meta_summary, p + "rope.freq_base", cfg_.rope_freq_base)) {
        cfg_.rope_freq_base = 10000.0f;
    }

    int model_ctx = 4096;
    if (get_meta_int(gguf.meta_summary, p + "context_length", model_ctx)) {
        cfg_.max_seq_len = std::min(max_seq_len, model_ctx);
    } else {
        cfg_.max_seq_len = max_seq_len;
    }

    std::unordered_map<std::string, const GgufTensorInfo*> tmap;
    tmap.reserve(gguf.tensors.size());
    for (const auto& t : gguf.tensors) {
        tmap[t.name] = &t;
    }

    FILE* fp = fopen(gguf_path.c_str(), "rb");
    if (!fp) {
        err = "Failed to open GGUF file for reading: " + gguf_path;
        return false;
    }

    std::vector<uint8_t> staging;
    auto load_req = [&](const std::string& name, DeviceTensor& dst) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            err = "Missing required tensor: " + name;
            return false;
        }
        if (!load_tensor_to_gpu(fp, gguf.data_offset, *it->second, staging, dst, err)) {
            return false;
        }
        total_weight_bytes_ += dst.n_bytes;
        return true;
    };

    auto load_opt = [&](const std::string& name, DeviceTensor& dst) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            return true;
        }
        if (!load_tensor_to_gpu(fp, gguf.data_offset, *it->second, staging, dst, err)) {
            return false;
        }
        total_weight_bytes_ += dst.n_bytes;
        return true;
    };

    if (!load_req("token_embd.weight", token_embd_) ||
        !load_req("output_norm.weight", output_norm_) ||
        !load_opt("rope_freqs.weight", rope_freqs_)) {
        fclose(fp);
        free_all();
        return false;
    }

    cfg_.vocab_size = token_embd_.rows;

    if (tmap.count("output.weight")) {
        if (!load_req("output.weight", output_weight_)) {
            fclose(fp);
            free_all();
            return false;
        }
        tied_embeddings_ = false;
    } else {
        output_weight_ = token_embd_;
        tied_embeddings_ = true;
    }

    // Determine VRAM budget for weight + KV cache residency before spilling MoE experts to Pinned RAM.
    size_t vram_budget_bytes = 0;
    if (vram_budget_mb > 0) {
        vram_budget_bytes = static_cast<size_t>(vram_budget_mb) * 1024ULL * 1024ULL;
    } else {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            constexpr size_t kSafetyMargin = 1024ULL * 1024ULL * 1024ULL;  // 1 GiB headroom
            vram_budget_bytes = (free_b > kSafetyMargin) ? (free_b - kSafetyMargin) : (free_b * 8 / 10);
        } else {
            vram_budget_bytes = 10ULL * 1024ULL * 1024ULL * 1024ULL;
        }
    }

    // Compute per-layer KV cache sizes (supports Gemma 4 dual head_dim / n_kv_heads)
    std::vector<size_t> layer_kv_elems(cfg_.n_layers, 0);
    std::vector<size_t> layer_kv_scale_elems(cfg_.n_layers, 0);
    std::vector<size_t> layer_kv_bytes(cfg_.n_layers, 0);
    size_t planned_kv_bytes = 0;
    int max_q_dim = cfg_.n_heads * cfg_.head_dim;
    int max_kv_dim = cfg_.n_kv_heads * cfg_.head_dim;

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const bool is_swa = swa_arr[l];
        const int l_nkv = (l < static_cast<int>(kv_heads_arr.size())) ? kv_heads_arr[l] : cfg_.n_kv_heads;
        const int l_hd = (is_swa && cfg_.head_dim_swa > 0) ? cfg_.head_dim_swa : cfg_.head_dim;
        const int l_kv_cap = (is_swa && cfg_.sliding_window > 0)
            ? std::min(cfg_.max_seq_len, cfg_.sliding_window)
            : cfg_.max_seq_len;
        max_q_dim = std::max(max_q_dim, cfg_.n_heads * l_hd);
        max_kv_dim = std::max(max_kv_dim, l_nkv * l_hd);

        layer_kv_elems[l] = static_cast<size_t>(l_kv_cap) * l_nkv * l_hd;
        layer_kv_scale_elems[l] = static_cast<size_t>(l_kv_cap) * l_nkv;
        layer_kv_bytes[l] = kv_q8_
            ? (layer_kv_elems[l] * sizeof(int8_t) + layer_kv_scale_elems[l] * sizeof(half))
            : (layer_kv_elems[l] * sizeof(half));
        planned_kv_bytes += 2 * layer_kv_bytes[l];
    }
    constexpr size_t kScratchReserveBytes = 128ULL * 1024ULL * 1024ULL;

    auto load_pinned_req = [&](const std::string& name, DeviceTensor& dst) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            err = "Missing required tensor: " + name;
            return false;
        }
        if (!load_tensor_to_pinned_host(fp, gguf.data_offset, *it->second, dst, err)) {
            return false;
        }
        total_pinned_bytes_ += dst.n_bytes;
        return true;
    };

    auto tensor_bytes_of = [&](const std::string& name) -> uint64_t {
        auto it = tmap.find(name);
        if (it == tmap.end()) return 0;
        return ggml_type_bytes(it->second->type, it->second->n_elements());
    };

    // Check upfront whether the entire model fits in VRAM; if not, reserve `lru_cache_bytes`
    // out of `vram_budget_bytes` for the Global GPU LRU Expert Cache.
    uint64_t total_model_bytes = 0;
    for (const auto& t : gguf.tensors) {
        total_model_bytes += ggml_type_bytes(t.type, t.n_elements());
    }
    const bool will_offload =
        (cfg_.n_experts > 0) &&
        (total_model_bytes + planned_kv_bytes + kScratchReserveBytes > vram_budget_bytes);

    size_t lru_reserve_bytes = 0;
    if (will_offload && lru_cache_mb > 0) {
        const size_t req = static_cast<size_t>(lru_cache_mb) * 1024ULL * 1024ULL;
        // Cap LRU reserve to at most 60% of vram_budget_bytes so hot non-expert tensors + KV always fit
        const size_t max_res = (vram_budget_bytes * 6) / 10;
        lru_reserve_bytes = std::min(req, max_res);
    }

    size_t max_stage_gate_slice = 0;
    size_t max_stage_up_slice = 0;
    size_t max_stage_down_slice = 0;

    layers_.resize(cfg_.n_layers);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const std::string bp = "blk." + std::to_string(l) + ".";
        LayerWeights& L = layers_[l];
        L.is_swa = swa_arr[l];
        L.n_kv_heads = (l < static_cast<int>(kv_heads_arr.size())) ? kv_heads_arr[l] : cfg_.n_kv_heads;
        L.head_dim = (L.is_swa && cfg_.head_dim_swa > 0) ? cfg_.head_dim_swa : cfg_.head_dim;
        L.kv_capacity = (L.is_swa && cfg_.sliding_window > 0)
            ? std::min(cfg_.max_seq_len, cfg_.sliding_window)
            : cfg_.max_seq_len;
        L.rope_freq_base = (L.is_swa && cfg_.is_gemma4) ? cfg_.rope_freq_base_swa : cfg_.rope_freq_base;

        // Note: attn_v.weight is optional for Gemma 4 global layers (K=V sharing)
        if (!load_req(bp + "attn_norm.weight", L.attn_norm) ||
            !load_req(bp + "attn_q.weight", L.wq) ||
            !load_req(bp + "attn_k.weight", L.wk) ||
            !load_opt(bp + "attn_v.weight", L.wv) ||
            !load_req(bp + "attn_output.weight", L.wo) ||
            !load_opt(bp + "attn_q.bias", L.bq) ||
            !load_opt(bp + "attn_k.bias", L.bk) ||
            !load_opt(bp + "attn_v.bias", L.bv) ||
            !load_opt(bp + "attn_q_norm.weight", L.q_norm) ||
            !load_opt(bp + "attn_k_norm.weight", L.k_norm) ||
            !load_opt(bp + "post_attention_norm.weight", L.post_attn_norm) ||
            !load_req(bp + "ffn_norm.weight", L.ffn_norm) ||
            !load_opt(bp + "post_ffw_norm.weight", L.post_ffw_norm) ||
            !load_opt(bp + "post_ffw_norm_1.weight", L.post_ffw_norm_1) ||
            !load_opt(bp + "pre_ffw_norm_2.weight", L.pre_ffw_norm_2) ||
            !load_opt(bp + "post_ffw_norm_2.weight", L.post_ffw_norm_2) ||
            !load_opt(bp + "layer_output_scale.weight", L.layer_output_scale)) {
            fclose(fp);
            free_all();
            return false;
        }

        const bool has_fused_moe = tmap.count(bp + "ffn_gate_up_exps.weight") > 0;
        const bool has_split_moe = tmap.count(bp + "ffn_gate_exps.weight") > 0;

        if (has_fused_moe || has_split_moe) {
            L.is_moe = true;
            L.has_fused_gate_up = has_fused_moe;
            if (!load_req(bp + "ffn_gate_inp.weight", L.moe_router) ||
                !load_opt(bp + "ffn_gate_inp.scale", L.moe_router_scale) ||
                !load_opt(bp + "ffn_down_exps.scale", L.moe_down_scale) ||
                !load_opt(bp + "ffn_gate_inp_shexp.weight", L.shexp_gate_inp) ||
                !load_opt(bp + "ffn_gate_shexp.weight", L.shexp_gate) ||
                !load_opt(bp + "ffn_up_shexp.weight", L.shexp_up) ||
                !load_opt(bp + "ffn_down_shexp.weight", L.shexp_down) ||
                !load_opt(bp + "ffn_gate.weight", L.w_gate) ||
                !load_opt(bp + "ffn_up.weight", L.w_up) ||
                !load_opt(bp + "ffn_down.weight", L.w_down)) {
                fclose(fp);
                free_all();
                return false;
            }

            const std::string gate_name = has_fused_moe ? (bp + "ffn_gate_up_exps.weight")
                                                        : (bp + "ffn_gate_exps.weight");
            const uint64_t exps_bytes =
                tensor_bytes_of(gate_name) +
                (has_fused_moe ? 0 : tensor_bytes_of(bp + "ffn_up_exps.weight")) +
                tensor_bytes_of(bp + "ffn_down_exps.weight");
            const uint64_t projected_vram =
                total_weight_bytes_ + planned_kv_bytes + kScratchReserveBytes +
                lru_reserve_bytes + exps_bytes;

            if (projected_vram <= vram_budget_bytes) {
                L.experts_offloaded = false;
                if (!load_req(gate_name, L.moe_gate_exps) ||
                    (!has_fused_moe && !load_req(bp + "ffn_up_exps.weight", L.moe_up_exps)) ||
                    !load_req(bp + "ffn_down_exps.weight", L.moe_down_exps)) {
                    fclose(fp);
                    free_all();
                    return false;
                }
            } else {
                L.experts_offloaded = true;
                ++offloaded_moe_layers_;
                if (!load_pinned_req(gate_name, L.moe_gate_exps) ||
                    (!has_fused_moe && !load_pinned_req(bp + "ffn_up_exps.weight", L.moe_up_exps)) ||
                    !load_pinned_req(bp + "ffn_down_exps.weight", L.moe_down_exps)) {
                    fclose(fp);
                    free_all();
                    return false;
                }
                max_stage_gate_slice = std::max(max_stage_gate_slice, L.moe_gate_exps.slice_bytes);
                if (!has_fused_moe) {
                    max_stage_up_slice = std::max(max_stage_up_slice, L.moe_up_exps.slice_bytes);
                }
                max_stage_down_slice = std::max(max_stage_down_slice, L.moe_down_exps.slice_bytes);
            }

            if (cfg_.n_experts == 0) cfg_.n_experts = L.moe_gate_exps.slices;
            if (cfg_.moe_ffn_dim == 0) {
                cfg_.moe_ffn_dim = has_fused_moe ? (L.moe_gate_exps.rows / 2) : L.moe_gate_exps.rows;
            }
            if (L.shexp_gate.data && cfg_.shexp_ffn_dim == 0) {
                cfg_.shexp_ffn_dim = L.shexp_gate.rows;
            }
        } else {
            L.is_moe = false;
            if (!load_req(bp + "ffn_gate.weight", L.w_gate) ||
                !load_req(bp + "ffn_up.weight", L.w_up) ||
                !load_req(bp + "ffn_down.weight", L.w_down)) {
                fclose(fp);
                free_all();
                return false;
            }
        }
    }
    fclose(fp);

    // Allocate KV caches (FP16 or Phase 4 per-head INT8, sized per-layer for Gemma 4)
    if (kv_q8_) {
        k_cache_q8_.resize(cfg_.n_layers, nullptr);
        v_cache_q8_.resize(cfg_.n_layers, nullptr);
        k_scale_q8_.resize(cfg_.n_layers, nullptr);
        v_scale_q8_.resize(cfg_.n_layers, nullptr);
        for (int l = 0; l < cfg_.n_layers; ++l) {
            CUDA_CHECK(cudaMalloc(&k_cache_q8_[l], layer_kv_elems[l] * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&v_cache_q8_[l], layer_kv_elems[l] * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&k_scale_q8_[l], layer_kv_scale_elems[l] * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&v_scale_q8_[l], layer_kv_scale_elems[l] * sizeof(half)));
            total_kv_bytes_ += 2 * layer_kv_bytes[l];
        }
    } else {
        k_cache_.resize(cfg_.n_layers, nullptr);
        v_cache_.resize(cfg_.n_layers, nullptr);
        for (int l = 0; l < cfg_.n_layers; ++l) {
            CUDA_CHECK(cudaMalloc(&k_cache_[l], layer_kv_bytes[l]));
            CUDA_CHECK(cudaMalloc(&v_cache_[l], layer_kv_bytes[l]));
            total_kv_bytes_ += 2 * layer_kv_bytes[l];
        }
    }

    // Allocate device scratch buffers
    const int dense_ffn = std::max(cfg_.ffn_dim, cfg_.shexp_ffn_dim);
    const int moe_total_ffn = cfg_.n_experts_used * cfg_.moe_ffn_dim;
    const int max_k = std::max({cfg_.hidden_dim, dense_ffn, max_q_dim, moe_total_ffn});

    CUDA_CHECK(cudaMalloc(&d_x_, cfg_.hidden_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xb_, cfg_.hidden_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xb2_, cfg_.hidden_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xb3_, cfg_.hidden_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_, max_q_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k_, max_kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v_, max_kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_att_, max_q_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gate_, std::max(1, dense_ffn) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_up_, std::max(1, dense_ffn) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ffn_act_, std::max(1, dense_ffn) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits_, cfg_.vocab_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_q8_, (max_k / QK8_1) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&d_argmax_, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_step_params_, 2 * sizeof(int)));
    CUDA_CHECK(cudaHostAlloc(&h_step_params_, 2 * sizeof(int), cudaHostAllocDefault));

    if (cfg_.n_experts > 0) {
        CUDA_CHECK(cudaMalloc(&d_router_logits_, cfg_.n_experts * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_expert_ids_, cfg_.n_experts_used * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_expert_weights_, cfg_.n_experts_used * sizeof(float)));
        // 2x size on d_moe_gate_ to accommodate fused gate_up_exps [top_k, 2 * moe_ffn_dim]
        CUDA_CHECK(cudaMalloc(&d_moe_gate_, 2 * moe_total_ffn * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_moe_up_, moe_total_ffn * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_moe_act_, moe_total_ffn * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_moe_down_,
                              static_cast<size_t>(cfg_.n_experts_used) * cfg_.hidden_dim * sizeof(float)));

        if (offloaded_moe_layers_ > 0) {
            cache_gate_stride_ = max_stage_gate_slice;
            cache_up_stride_ = max_stage_up_slice;
            cache_down_stride_ = max_stage_down_slice;
            const size_t slot_bytes = cache_gate_stride_ + cache_up_stride_ + cache_down_stride_;

            const size_t used_so_far = total_weight_bytes_ + total_kv_bytes_ + kScratchReserveBytes;
            size_t avail_for_cache = (vram_budget_bytes > used_so_far) ? (vram_budget_bytes - used_so_far) : 0;
            int n_slots = (slot_bytes > 0) ? static_cast<int>(avail_for_cache / slot_bytes) : cfg_.n_experts_used;
            const int max_useful = offloaded_moe_layers_ * cfg_.n_experts;
            if (n_slots < cfg_.n_experts_used) n_slots = cfg_.n_experts_used;
            if (n_slots > max_useful) n_slots = max_useful;
            cache_slots_ = n_slots;

            CUDA_CHECK(cudaMalloc(&d_stage_gate_, cache_gate_stride_ * cache_slots_));
            if (cache_up_stride_ > 0) {
                CUDA_CHECK(cudaMalloc(&d_stage_up_, cache_up_stride_ * cache_slots_));
            }
            CUDA_CHECK(cudaMalloc(&d_stage_down_, cache_down_stride_ * cache_slots_));
            total_cache_bytes_ = slot_bytes * static_cast<size_t>(cache_slots_);

            cache_meta_.assign(cache_slots_, CacheSlot{});
            expert_to_slot_.assign(static_cast<size_t>(cfg_.n_layers) * cfg_.n_experts, -1);

            CUDA_CHECK(cudaMalloc(&d_slot_ids_, cfg_.n_experts_used * sizeof(int)));
            CUDA_CHECK(cudaHostAlloc(&h_expert_ids_, cfg_.n_experts_used * sizeof(int),
                                     cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_slot_ids_, cfg_.n_experts_used * sizeof(int),
                                     cudaHostAllocDefault));
        }
    }

    CUDA_CHECK(cudaStreamCreate(&stream_));
    loaded_ = true;
    return true;
}

void TransformerModel::forward(int token_id, int pos, bool compute_logits) {
    if (!loaded_ || pos < 0 || pos >= cfg_.max_seq_len) return;

    const int H = cfg_.hidden_dim;
    const int F = cfg_.ffn_dim;

    // 1. Token embedding lookup (+ Gemma 4 sqrt(H) scaling)
    if (!launch_embed_lookup(token_embd_.data, token_embd_.type, token_id, H, d_x_, stream_)) {
        fprintf(stderr, "Unsupported embedding type: %u\n", token_embd_.type);
        std::exit(1);
    }
    if (cfg_.embed_scale != 1.0f) {
        launch_scale_f32(d_x_, cfg_.embed_scale, H, stream_);
    }

    // 2. Transformer blocks
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const LayerWeights& L = layers_[l];
        const int l_hd = L.head_dim;
        const int l_nkv = L.n_kv_heads;
        const int q_dim = cfg_.n_heads * l_hd;
        const int kv_dim = l_nkv * l_hd;

        // Attention RMSNorm
        launch_rmsnorm_f32(d_x_, static_cast<const float*>(L.attn_norm.data),
                           d_xb_, H, cfg_.rms_eps, stream_);

        // Q, K, V projections (Gemma 4 global layers share K=V before K-norm/RoPE)
        launch_gemv_dispatch(L.wq.data, L.wq.type, d_xb_, d_x_q8_, d_q_, q_dim, H, stream_);
        launch_gemv_dispatch(L.wk.data, L.wk.type, d_xb_, d_x_q8_, d_k_, kv_dim, H, stream_);
        if (L.wv.data) {
            launch_gemv_dispatch(L.wv.data, L.wv.type, d_xb_, d_x_q8_, d_v_, kv_dim, H, stream_);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(d_v_, d_k_, kv_dim * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_));
        }

        // Optional QKV biases (Qwen2/2.5)
        if (L.bq.data) launch_add_f32(d_q_, static_cast<const float*>(L.bq.data), q_dim, stream_);
        if (L.bk.data) launch_add_f32(d_k_, static_cast<const float*>(L.bk.data), kv_dim, stream_);
        if (L.bv.data) launch_add_f32(d_v_, static_cast<const float*>(L.bv.data), kv_dim, stream_);

        // Optional QK-Norm (auto-detects per-head [head_dim] vs full-vector [q_dim/kv_dim])
        if (L.q_norm.data) {
            if (L.q_norm.rows == l_hd) {
                launch_rmsnorm_heads_f32(d_q_, static_cast<const float*>(L.q_norm.data),
                                         cfg_.n_heads, l_hd, cfg_.rms_eps, stream_);
            } else {
                launch_rmsnorm_f32(d_q_, static_cast<const float*>(L.q_norm.data),
                                   d_q_, q_dim, cfg_.rms_eps, stream_);
            }
        }
        if (L.k_norm.data) {
            if (L.k_norm.rows == l_hd) {
                launch_rmsnorm_heads_f32(d_k_, static_cast<const float*>(L.k_norm.data),
                                         l_nkv, l_hd, cfg_.rms_eps, stream_);
            } else {
                launch_rmsnorm_f32(d_k_, static_cast<const float*>(L.k_norm.data),
                                   d_k_, kv_dim, cfg_.rms_eps, stream_);
            }
        }
        // Gemma 4 applies weightless per-head RMSNorm to V
        if (cfg_.is_gemma4) {
            launch_rmsnorm_noweight_heads_f32(d_v_, l_nkv, l_hd, cfg_.rms_eps, stream_);
        }

        // RoPE in-place on Q and K
        if (cfg_.is_gemma4 && !L.is_swa && rope_freqs_.data != nullptr) {
            launch_rope_neox_freqs_f32(d_q_, d_k_, cfg_.n_heads, l_nkv, l_hd, pos,
                                       L.rope_freq_base,
                                       static_cast<const float*>(rope_freqs_.data), stream_);
        } else if (cfg_.rope_neox) {
            launch_rope_neox_f32(d_q_, d_k_, cfg_.n_heads, l_nkv,
                                 l_hd, pos, L.rope_freq_base, stream_);
        } else {
            launch_rope_norm_f32(d_q_, d_k_, cfg_.n_heads, l_nkv,
                                 l_hd, pos, L.rope_freq_base, stream_);
        }

        // Append K, V to KV cache + GQA decode (supports SWA ring buffer & head_dim 64..512)
        const int start_t = (L.is_swa && cfg_.sliding_window > 0)
            ? std::max(0, (pos + 1) - cfg_.sliding_window)
            : 0;
        const int kv_cap = (L.is_swa && L.kv_capacity > 0 && L.kv_capacity < cfg_.max_seq_len)
            ? L.kv_capacity
            : 0;
        const int kv_pos = (kv_cap > 0) ? (pos % kv_cap) : pos;
        if (kv_q8_) {
            launch_kv_cache_write_q8(d_k_, d_v_, k_cache_q8_[l], k_scale_q8_[l],
                                     v_cache_q8_[l], v_scale_q8_[l],
                                     l_nkv, l_hd, kv_pos, stream_);
            if (cfg_.is_gemma4 || l_hd > 128 || start_t > 0 || kv_cap > 0) {
                launch_gqa_decode_q8kv_ex(d_q_, k_cache_q8_[l], k_scale_q8_[l],
                                          v_cache_q8_[l], v_scale_q8_[l], d_att_,
                                          cfg_.n_heads, l_nkv, l_hd,
                                          start_t, pos + 1, cfg_.attn_scale, kv_cap, stream_);
            } else {
                launch_gqa_decode_q8kv(d_q_, k_cache_q8_[l], k_scale_q8_[l],
                                       v_cache_q8_[l], v_scale_q8_[l], d_att_,
                                       cfg_.n_heads, l_nkv, l_hd, pos + 1, stream_);
            }
        } else {
            launch_kv_cache_write_f16(d_k_, d_v_, k_cache_[l], v_cache_[l],
                                      l_nkv, l_hd, kv_pos, stream_);
            if (cfg_.is_gemma4 || l_hd > 128 || start_t > 0 || kv_cap > 0) {
                launch_gqa_decode_f16kv_ex(d_q_, k_cache_[l], v_cache_[l], d_att_,
                                           cfg_.n_heads, l_nkv, l_hd,
                                           start_t, pos + 1, cfg_.attn_scale, kv_cap, stream_);
            } else {
                launch_gqa_decode_f16kv(d_q_, k_cache_[l], v_cache_[l], d_att_,
                                        cfg_.n_heads, l_nkv, l_hd, pos + 1, stream_);
            }
        }

        // Output projection + optional post-attention norm + residual
        launch_gemv_dispatch(L.wo.data, L.wo.type, d_att_, d_x_q8_, d_xb2_, H, q_dim, stream_);
        if (L.post_attn_norm.data) {
            launch_rmsnorm_f32(d_xb2_, static_cast<const float*>(L.post_attn_norm.data),
                               d_xb2_, H, cfg_.rms_eps, stream_);
        }
        launch_add_f32(d_x_, d_xb2_, H, stream_);

        if (cfg_.is_gemma4 && L.is_moe) {
            // === Gemma 4 Parallel Dense Shared MLP + MoE FFN ===
            // Branch 1: Dense MLP -> d_xb3_
            launch_rmsnorm_f32(d_x_, static_cast<const float*>(L.ffn_norm.data),
                               d_xb_, H, cfg_.rms_eps, stream_);
            launch_gemv_dispatch(L.w_gate.data, L.w_gate.type, d_xb_, d_x_q8_, d_gate_, F, H, stream_);
            launch_gemv_dispatch(L.w_up.data, L.w_up.type, d_xb_, d_x_q8_, d_up_, F, H, stream_);
            launch_geglu_f32(d_gate_, d_up_, d_ffn_act_, F, stream_);
            launch_gemv_dispatch(L.w_down.data, L.w_down.type, d_ffn_act_, d_x_q8_, d_xb3_, H, F, stream_);
            if (L.post_ffw_norm_1.data) {
                launch_rmsnorm_f32(d_xb3_, static_cast<const float*>(L.post_ffw_norm_1.data),
                                   d_xb3_, H, cfg_.rms_eps, stream_);
            }

            // Branch 2: Custom Gemma 4 Router (on attn_out = d_x_) + MoE Experts -> d_xb2_
            const int E = cfg_.n_experts;
            const int K_used = cfg_.n_experts_used;
            const int M_ffn = cfg_.moe_ffn_dim;

            launch_rmsnorm_scaled_f32(d_x_, static_cast<const float*>(L.moe_router_scale.data),
                                      1.0f / std::sqrt(static_cast<float>(H)),
                                      d_xb_, H, cfg_.rms_eps, stream_);
            launch_gemv_dispatch(L.moe_router.data, L.moe_router.type,
                                 d_xb_, d_x_q8_, d_router_logits_, E, H, stream_);
            launch_moe_router_topk_scaled_f32(
                d_router_logits_, E, K_used, true,
                static_cast<const float*>(L.moe_down_scale.data),
                d_expert_ids_, d_expert_weights_, stream_);

            // Pre-MoE norm on attn_out
            launch_rmsnorm_f32(d_x_, static_cast<const float*>(L.pre_ffw_norm_2.data),
                               d_xb_, H, cfg_.rms_eps, stream_);

            if (!L.experts_offloaded) {
                launch_moe_gemv_dispatch(L.moe_gate_exps.data, L.moe_gate_exps.type,
                                         L.moe_gate_exps.slice_bytes, d_expert_ids_, K_used,
                                         d_xb_, 0, d_x_q8_, d_moe_gate_, 2 * M_ffn, H, stream_);
                launch_geglu_packed_f32(d_moe_gate_, d_moe_act_, K_used, M_ffn, stream_);
                launch_moe_gemv_dispatch(L.moe_down_exps.data, L.moe_down_exps.type,
                                         L.moe_down_exps.slice_bytes, d_expert_ids_, K_used,
                                         d_moe_act_, M_ffn, d_x_q8_, d_moe_down_, H, M_ffn, stream_);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(h_expert_ids_, d_expert_ids_,
                                           K_used * sizeof(int), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                const uint8_t* h_gate_base = static_cast<const uint8_t*>(L.moe_gate_exps.data);
                const uint8_t* h_down_base = static_cast<const uint8_t*>(L.moe_down_exps.data);
                uint8_t* d_sg = static_cast<uint8_t*>(d_stage_gate_);
                uint8_t* d_sd = static_cast<uint8_t*>(d_stage_down_);

                for (int k = 0; k < K_used; ++k) {
                    const int e = h_expert_ids_[k];
                    const int slot = expert_to_slot_[static_cast<size_t>(l) * E + e];
                    if (slot >= 0) {
                        cache_meta_[slot].last_used = ++cache_clock_;
                        h_slot_ids_[k] = slot;
                        ++cache_hits_;
                    } else {
                        h_slot_ids_[k] = -1;
                    }
                }
                for (int k = 0; k < K_used; ++k) {
                    if (h_slot_ids_[k] >= 0) continue;
                    ++cache_misses_;
                    const int e = h_expert_ids_[k];
                    int victim = 0;
                    uint64_t oldest = cache_meta_[0].last_used;
                    for (int s = 1; s < cache_slots_; ++s) {
                        if (cache_meta_[s].last_used < oldest) {
                            oldest = cache_meta_[s].last_used;
                            victim = s;
                            if (oldest == 0) break;
                        }
                    }
                    if (cache_meta_[victim].layer >= 0) {
                        expert_to_slot_[static_cast<size_t>(cache_meta_[victim].layer) * E +
                                        cache_meta_[victim].expert] = -1;
                    }
                    cache_meta_[victim].layer = l;
                    cache_meta_[victim].expert = e;
                    cache_meta_[victim].last_used = ++cache_clock_;
                    expert_to_slot_[static_cast<size_t>(l) * E + e] = victim;
                    h_slot_ids_[k] = victim;

                    CUDA_CHECK(cudaMemcpyAsync(d_sg + static_cast<size_t>(victim) * cache_gate_stride_,
                                               h_gate_base + static_cast<size_t>(e) * L.moe_gate_exps.slice_bytes,
                                               L.moe_gate_exps.slice_bytes,
                                               cudaMemcpyHostToDevice, stream_));
                    CUDA_CHECK(cudaMemcpyAsync(d_sd + static_cast<size_t>(victim) * cache_down_stride_,
                                               h_down_base + static_cast<size_t>(e) * L.moe_down_exps.slice_bytes,
                                               L.moe_down_exps.slice_bytes,
                                               cudaMemcpyHostToDevice, stream_));
                }
                CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, h_slot_ids_,
                                           K_used * sizeof(int), cudaMemcpyHostToDevice, stream_));
                launch_moe_gemv_dispatch(d_stage_gate_, L.moe_gate_exps.type,
                                         cache_gate_stride_, d_slot_ids_, K_used,
                                         d_xb_, 0, d_x_q8_, d_moe_gate_, 2 * M_ffn, H, stream_);
                launch_geglu_packed_f32(d_moe_gate_, d_moe_act_, K_used, M_ffn, stream_);
                launch_moe_gemv_dispatch(d_stage_down_, L.moe_down_exps.type,
                                         cache_down_stride_, d_slot_ids_, K_used,
                                         d_moe_act_, M_ffn, d_x_q8_, d_moe_down_, H, M_ffn, stream_);
            }

            CUDA_CHECK(cudaMemsetAsync(d_xb2_, 0, H * sizeof(float), stream_));
            launch_moe_weighted_accum_f32(d_xb2_, d_moe_down_, d_expert_weights_, K_used, H, stream_);
            if (L.post_ffw_norm_2.data) {
                launch_rmsnorm_f32(d_xb2_, static_cast<const float*>(L.post_ffw_norm_2.data),
                                   d_xb2_, H, cfg_.rms_eps, stream_);
            }

            // Combine parallel MLP + MoE -> post_ffw_norm -> residual -> layer_output_scale
            launch_add_f32(d_xb2_, d_xb3_, H, stream_);
            if (L.post_ffw_norm.data) {
                launch_rmsnorm_f32(d_xb2_, static_cast<const float*>(L.post_ffw_norm.data),
                                   d_xb2_, H, cfg_.rms_eps, stream_);
            }
            launch_add_f32(d_x_, d_xb2_, H, stream_);
            if (L.layer_output_scale.data) {
                launch_scale_dev_f32(d_x_, static_cast<const float*>(L.layer_output_scale.data), H, stream_);
            }
            continue;
        }

        // Standard FFN RMSNorm (Qwen2/3, OLMoE, Mixtral, Llama)
        launch_rmsnorm_f32(d_x_, static_cast<const float*>(L.ffn_norm.data),
                           d_xb_, H, cfg_.rms_eps, stream_);

        if (L.is_moe) {
            const int E = cfg_.n_experts;
            const int K_used = cfg_.n_experts_used;
            const int M_ffn = cfg_.moe_ffn_dim;

            // 1. Router logits [n_experts] + GPU top-k selection
            launch_gemv_dispatch(L.moe_router.data, L.moe_router.type,
                                 d_xb_, d_x_q8_, d_router_logits_, E, H, stream_);
            launch_moe_router_topk_f32(d_router_logits_, E, K_used, cfg_.moe_norm_topk,
                                       d_expert_ids_, d_expert_weights_, stream_);

            // 2. All top_k active experts in single 2D-grid launches
            if (!L.experts_offloaded) {
                launch_moe_gemv_dispatch(L.moe_gate_exps.data, L.moe_gate_exps.type,
                                         L.moe_gate_exps.slice_bytes, d_expert_ids_, K_used,
                                         d_xb_, 0, d_x_q8_, d_moe_gate_, M_ffn, H, stream_);
                launch_moe_gemv_dispatch(L.moe_up_exps.data, L.moe_up_exps.type,
                                         L.moe_up_exps.slice_bytes, d_expert_ids_, K_used,
                                         d_xb_, 0, d_x_q8_, d_moe_up_, M_ffn, H, stream_);
                launch_swiglu_f32(d_moe_gate_, d_moe_up_, d_moe_act_, K_used * M_ffn, stream_);
                launch_moe_gemv_dispatch(L.moe_down_exps.data, L.moe_down_exps.type,
                                         L.moe_down_exps.slice_bytes, d_expert_ids_, K_used,
                                         d_moe_act_, M_ffn, d_x_q8_, d_moe_down_, H, M_ffn, stream_);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(h_expert_ids_, d_expert_ids_,
                                           K_used * sizeof(int), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));

                const uint8_t* h_gate_base = static_cast<const uint8_t*>(L.moe_gate_exps.data);
                const uint8_t* h_up_base = static_cast<const uint8_t*>(L.moe_up_exps.data);
                const uint8_t* h_down_base = static_cast<const uint8_t*>(L.moe_down_exps.data);
                uint8_t* d_sg = static_cast<uint8_t*>(d_stage_gate_);
                uint8_t* d_su = static_cast<uint8_t*>(d_stage_up_);
                uint8_t* d_sd = static_cast<uint8_t*>(d_stage_down_);

                for (int k = 0; k < K_used; ++k) {
                    const int e = h_expert_ids_[k];
                    const int slot = expert_to_slot_[static_cast<size_t>(l) * E + e];
                    if (slot >= 0) {
                        cache_meta_[slot].last_used = ++cache_clock_;
                        h_slot_ids_[k] = slot;
                        ++cache_hits_;
                    } else {
                        h_slot_ids_[k] = -1;
                    }
                }
                for (int k = 0; k < K_used; ++k) {
                    if (h_slot_ids_[k] >= 0) continue;
                    ++cache_misses_;
                    const int e = h_expert_ids_[k];
                    int victim = 0;
                    uint64_t oldest = cache_meta_[0].last_used;
                    for (int s = 1; s < cache_slots_; ++s) {
                        if (cache_meta_[s].last_used < oldest) {
                            oldest = cache_meta_[s].last_used;
                            victim = s;
                            if (oldest == 0) break;
                        }
                    }
                    if (cache_meta_[victim].layer >= 0) {
                        expert_to_slot_[static_cast<size_t>(cache_meta_[victim].layer) * E +
                                        cache_meta_[victim].expert] = -1;
                    }
                    cache_meta_[victim].layer = l;
                    cache_meta_[victim].expert = e;
                    cache_meta_[victim].last_used = ++cache_clock_;
                    expert_to_slot_[static_cast<size_t>(l) * E + e] = victim;
                    h_slot_ids_[k] = victim;

                    CUDA_CHECK(cudaMemcpyAsync(d_sg + static_cast<size_t>(victim) * cache_gate_stride_,
                                               h_gate_base + static_cast<size_t>(e) * L.moe_gate_exps.slice_bytes,
                                               L.moe_gate_exps.slice_bytes,
                                               cudaMemcpyHostToDevice, stream_));
                    CUDA_CHECK(cudaMemcpyAsync(d_su + static_cast<size_t>(victim) * cache_up_stride_,
                                               h_up_base + static_cast<size_t>(e) * L.moe_up_exps.slice_bytes,
                                               L.moe_up_exps.slice_bytes,
                                               cudaMemcpyHostToDevice, stream_));
                    CUDA_CHECK(cudaMemcpyAsync(d_sd + static_cast<size_t>(victim) * cache_down_stride_,
                                               h_down_base + static_cast<size_t>(e) * L.moe_down_exps.slice_bytes,
                                               L.moe_down_exps.slice_bytes,
                                               cudaMemcpyHostToDevice, stream_));
                }
                CUDA_CHECK(cudaMemcpyAsync(d_slot_ids_, h_slot_ids_,
                                           K_used * sizeof(int), cudaMemcpyHostToDevice, stream_));
                launch_moe_gemv_dispatch(d_stage_gate_, L.moe_gate_exps.type,
                                         cache_gate_stride_, d_slot_ids_, K_used,
                                         d_xb_, 0, d_x_q8_, d_moe_gate_, M_ffn, H, stream_);
                launch_moe_gemv_dispatch(d_stage_up_, L.moe_up_exps.type,
                                         cache_up_stride_, d_slot_ids_, K_used,
                                         d_xb_, 0, d_x_q8_, d_moe_up_, M_ffn, H, stream_);
                launch_swiglu_f32(d_moe_gate_, d_moe_up_, d_moe_act_, K_used * M_ffn, stream_);
                launch_moe_gemv_dispatch(d_stage_down_, L.moe_down_exps.type,
                                         cache_down_stride_, d_slot_ids_, K_used,
                                         d_moe_act_, M_ffn, d_x_q8_, d_moe_down_, H, M_ffn, stream_);
            }

            // 3. Weighted reduction + residual add into d_x_
            launch_moe_weighted_accum_f32(d_x_, d_moe_down_, d_expert_weights_,
                                          K_used, H, stream_);

            // 4. Optional shared expert (Qwen2-MoE / DeepSeek-MoE)
            if (L.shexp_gate.data) {
                const int SF = cfg_.shexp_ffn_dim;
                launch_gemv_dispatch(L.shexp_gate.data, L.shexp_gate.type,
                                     d_xb_, d_x_q8_, d_gate_, SF, H, stream_);
                launch_gemv_dispatch(L.shexp_up.data, L.shexp_up.type,
                                     d_xb_, d_x_q8_, d_up_, SF, H, stream_);
                launch_swiglu_f32(d_gate_, d_up_, d_ffn_act_, SF, stream_);
                launch_gemv_dispatch(L.shexp_down.data, L.shexp_down.type,
                                     d_ffn_act_, d_x_q8_, d_xb2_, H, SF, stream_);
                if (L.shexp_gate_inp.data) {
                    launch_sigmoid_gate_add_f32(d_x_, d_xb2_, d_xb_,
                                                static_cast<const float*>(L.shexp_gate_inp.data),
                                                H, stream_);
                } else {
                    launch_add_f32(d_x_, d_xb2_, H, stream_);
                }
            }
        } else {
            // Dense SwiGLU FFN: w_down(silu(w_gate(xb)) * w_up(xb))
            launch_gemv_dispatch(L.w_gate.data, L.w_gate.type, d_xb_, d_x_q8_, d_gate_, F, H, stream_);
            launch_gemv_dispatch(L.w_up.data, L.w_up.type, d_xb_, d_x_q8_, d_up_, F, H, stream_);
            launch_swiglu_f32(d_gate_, d_up_, d_ffn_act_, F, stream_);
            launch_gemv_dispatch(L.w_down.data, L.w_down.type, d_ffn_act_, d_x_q8_, d_xb2_, H, F, stream_);
            launch_add_f32(d_x_, d_xb2_, H, stream_);
        }
    }

    if (!compute_logits) return;

    // 3. Final RMSNorm + LM head
    launch_rmsnorm_f32(d_x_, static_cast<const float*>(output_norm_.data),
                       d_xb_, H, cfg_.rms_eps, stream_);
    launch_gemv_dispatch(output_weight_.data, output_weight_.type,
                         d_xb_, d_x_q8_, d_logits_, cfg_.vocab_size, H, stream_);
}

void TransformerModel::forward_graph_body_dev() {
    const int H = cfg_.hidden_dim;
    const int F = cfg_.ffn_dim;
    const int* d_tok = d_step_params_;
    const int* d_pos = d_step_params_ + 1;

    launch_embed_lookup_dev(token_embd_.data, token_embd_.type, d_tok, H, d_x_, stream_);
    if (cfg_.embed_scale != 1.0f) {
        launch_scale_f32(d_x_, cfg_.embed_scale, H, stream_);
    }

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const LayerWeights& L = layers_[l];
        const int l_hd = L.head_dim;
        const int l_nkv = L.n_kv_heads;
        const int l_q_dim = cfg_.n_heads * l_hd;
        const int l_kv_dim = l_nkv * l_hd;

        launch_rmsnorm_f32(d_x_, static_cast<const float*>(L.attn_norm.data),
                           d_xb_, H, cfg_.rms_eps, stream_);
        launch_gemv_dispatch(L.wq.data, L.wq.type, d_xb_, d_x_q8_, d_q_, l_q_dim, H, stream_);
        launch_gemv_dispatch(L.wk.data, L.wk.type, d_xb_, d_x_q8_, d_k_, l_kv_dim, H, stream_);
        if (L.wv.data) {
            launch_gemv_dispatch(L.wv.data, L.wv.type, d_xb_, d_x_q8_, d_v_, l_kv_dim, H, stream_);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(d_v_, d_k_, l_kv_dim * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_));
        }

        if (L.bq.data) launch_add_f32(d_q_, static_cast<const float*>(L.bq.data), l_q_dim, stream_);
        if (L.bk.data) launch_add_f32(d_k_, static_cast<const float*>(L.bk.data), l_kv_dim, stream_);
        if (L.bv.data) launch_add_f32(d_v_, static_cast<const float*>(L.bv.data), l_kv_dim, stream_);

        if (L.q_norm.data) {
            if (L.q_norm.rows == l_hd) {
                launch_rmsnorm_heads_f32(d_q_, static_cast<const float*>(L.q_norm.data),
                                         cfg_.n_heads, l_hd, cfg_.rms_eps, stream_);
            } else {
                launch_rmsnorm_f32(d_q_, static_cast<const float*>(L.q_norm.data),
                                   d_q_, l_q_dim, cfg_.rms_eps, stream_);
            }
        }
        if (L.k_norm.data) {
            if (L.k_norm.rows == l_hd) {
                launch_rmsnorm_heads_f32(d_k_, static_cast<const float*>(L.k_norm.data),
                                         l_nkv, l_hd, cfg_.rms_eps, stream_);
            } else {
                launch_rmsnorm_f32(d_k_, static_cast<const float*>(L.k_norm.data),
                                   d_k_, l_kv_dim, cfg_.rms_eps, stream_);
            }
        }
        if (cfg_.is_gemma4) {
            launch_rmsnorm_noweight_heads_f32(d_v_, l_nkv, l_hd, cfg_.rms_eps, stream_);
        }

        if (cfg_.is_gemma4 && !L.is_swa && rope_freqs_.data != nullptr) {
            launch_rope_neox_freqs_f32_dev(d_q_, d_k_, cfg_.n_heads, l_nkv, l_hd, d_pos,
                                           L.rope_freq_base,
                                           static_cast<const float*>(rope_freqs_.data), stream_);
        } else if (cfg_.rope_neox) {
            launch_rope_neox_f32_dev(d_q_, d_k_, cfg_.n_heads, l_nkv,
                                     l_hd, d_pos, L.rope_freq_base, stream_);
        } else {
            launch_rope_norm_f32_dev(d_q_, d_k_, cfg_.n_heads, l_nkv,
                                     l_hd, d_pos, L.rope_freq_base, stream_);
        }

        const int l_sw = (L.is_swa && cfg_.sliding_window > 0) ? cfg_.sliding_window : 0;
        const int kv_cap = (L.is_swa && L.kv_capacity > 0 && L.kv_capacity < cfg_.max_seq_len)
            ? L.kv_capacity
            : 0;
        if (kv_q8_) {
            launch_kv_cache_write_q8_dev(d_k_, d_v_, k_cache_q8_[l], k_scale_q8_[l],
                                         v_cache_q8_[l], v_scale_q8_[l],
                                         l_nkv, l_hd, d_pos, stream_, kv_cap);
            if (cfg_.is_gemma4 || l_hd > 128 || l_sw > 0 || kv_cap > 0) {
                launch_gqa_decode_q8kv_ex_dev(d_q_, k_cache_q8_[l], k_scale_q8_[l],
                                              v_cache_q8_[l], v_scale_q8_[l], d_att_,
                                              cfg_.n_heads, l_nkv, l_hd,
                                              d_pos, l_sw, cfg_.attn_scale, kv_cap, stream_);
            } else {
                launch_gqa_decode_q8kv_dev(d_q_, k_cache_q8_[l], k_scale_q8_[l],
                                           v_cache_q8_[l], v_scale_q8_[l], d_att_,
                                           cfg_.n_heads, l_nkv, l_hd, d_pos, stream_);
            }
        } else {
            launch_kv_cache_write_f16_dev(d_k_, d_v_, k_cache_[l], v_cache_[l],
                                          l_nkv, l_hd, d_pos, stream_, kv_cap);
            if (cfg_.is_gemma4 || l_hd > 128 || l_sw > 0 || kv_cap > 0) {
                launch_gqa_decode_f16kv_ex_dev(d_q_, k_cache_[l], v_cache_[l], d_att_,
                                               cfg_.n_heads, l_nkv, l_hd,
                                               d_pos, l_sw, cfg_.attn_scale, kv_cap, stream_);
            } else {
                launch_gqa_decode_f16kv_dev(d_q_, k_cache_[l], v_cache_[l], d_att_,
                                            cfg_.n_heads, l_nkv, l_hd, d_pos, stream_);
            }
        }

        launch_gemv_dispatch(L.wo.data, L.wo.type, d_att_, d_x_q8_, d_xb2_, H, l_q_dim, stream_);
        if (L.post_attn_norm.data) {
            launch_rmsnorm_f32(d_xb2_, static_cast<const float*>(L.post_attn_norm.data),
                               d_xb2_, H, cfg_.rms_eps, stream_);
        }
        launch_add_f32(d_x_, d_xb2_, H, stream_);

        if (cfg_.is_gemma4 && L.is_moe) {
            launch_rmsnorm_f32(d_x_, static_cast<const float*>(L.ffn_norm.data),
                               d_xb_, H, cfg_.rms_eps, stream_);
            launch_gemv_dispatch(L.w_gate.data, L.w_gate.type, d_xb_, d_x_q8_, d_gate_, F, H, stream_);
            launch_gemv_dispatch(L.w_up.data, L.w_up.type, d_xb_, d_x_q8_, d_up_, F, H, stream_);
            launch_geglu_f32(d_gate_, d_up_, d_ffn_act_, F, stream_);
            launch_gemv_dispatch(L.w_down.data, L.w_down.type, d_ffn_act_, d_x_q8_, d_xb3_, H, F, stream_);
            if (L.post_ffw_norm_1.data) {
                launch_rmsnorm_f32(d_xb3_, static_cast<const float*>(L.post_ffw_norm_1.data),
                                   d_xb3_, H, cfg_.rms_eps, stream_);
            }

            const int E = cfg_.n_experts;
            const int K_used = cfg_.n_experts_used;
            const int M_ffn = cfg_.moe_ffn_dim;
            launch_rmsnorm_scaled_f32(d_x_, static_cast<const float*>(L.moe_router_scale.data),
                                      1.0f / std::sqrt(static_cast<float>(H)),
                                      d_xb_, H, cfg_.rms_eps, stream_);
            launch_gemv_dispatch(L.moe_router.data, L.moe_router.type,
                                 d_xb_, d_x_q8_, d_router_logits_, E, H, stream_);
            launch_moe_router_topk_scaled_f32(
                d_router_logits_, E, K_used, true,
                static_cast<const float*>(L.moe_down_scale.data),
                d_expert_ids_, d_expert_weights_, stream_);
            launch_rmsnorm_f32(d_x_, static_cast<const float*>(L.pre_ffw_norm_2.data),
                               d_xb_, H, cfg_.rms_eps, stream_);
            launch_moe_gemv_dispatch(L.moe_gate_exps.data, L.moe_gate_exps.type,
                                     L.moe_gate_exps.slice_bytes, d_expert_ids_, K_used,
                                     d_xb_, 0, d_x_q8_, d_moe_gate_, 2 * M_ffn, H, stream_);
            launch_geglu_packed_f32(d_moe_gate_, d_moe_act_, K_used, M_ffn, stream_);
            launch_moe_gemv_dispatch(L.moe_down_exps.data, L.moe_down_exps.type,
                                     L.moe_down_exps.slice_bytes, d_expert_ids_, K_used,
                                     d_moe_act_, M_ffn, d_x_q8_, d_moe_down_, H, M_ffn, stream_);
            CUDA_CHECK(cudaMemsetAsync(d_xb2_, 0, H * sizeof(float), stream_));
            launch_moe_weighted_accum_f32(d_xb2_, d_moe_down_, d_expert_weights_, K_used, H, stream_);
            if (L.post_ffw_norm_2.data) {
                launch_rmsnorm_f32(d_xb2_, static_cast<const float*>(L.post_ffw_norm_2.data),
                                   d_xb2_, H, cfg_.rms_eps, stream_);
            }
            launch_add_f32(d_xb2_, d_xb3_, H, stream_);
            if (L.post_ffw_norm.data) {
                launch_rmsnorm_f32(d_xb2_, static_cast<const float*>(L.post_ffw_norm.data),
                                   d_xb2_, H, cfg_.rms_eps, stream_);
            }
            launch_add_f32(d_x_, d_xb2_, H, stream_);
            if (L.layer_output_scale.data) {
                launch_scale_dev_f32(d_x_, static_cast<const float*>(L.layer_output_scale.data), H, stream_);
            }
            continue;
        }

        launch_rmsnorm_f32(d_x_, static_cast<const float*>(L.ffn_norm.data),
                           d_xb_, H, cfg_.rms_eps, stream_);

        if (L.is_moe) {
            const int E = cfg_.n_experts;
            const int K_used = cfg_.n_experts_used;
            const int M_ffn = cfg_.moe_ffn_dim;
            launch_gemv_dispatch(L.moe_router.data, L.moe_router.type,
                                 d_xb_, d_x_q8_, d_router_logits_, E, H, stream_);
            launch_moe_router_topk_f32(d_router_logits_, E, K_used, cfg_.moe_norm_topk,
                                       d_expert_ids_, d_expert_weights_, stream_);
            launch_moe_gemv_dispatch(L.moe_gate_exps.data, L.moe_gate_exps.type,
                                     L.moe_gate_exps.slice_bytes, d_expert_ids_, K_used,
                                     d_xb_, 0, d_x_q8_, d_moe_gate_, M_ffn, H, stream_);
            launch_moe_gemv_dispatch(L.moe_up_exps.data, L.moe_up_exps.type,
                                     L.moe_up_exps.slice_bytes, d_expert_ids_, K_used,
                                     d_xb_, 0, d_x_q8_, d_moe_up_, M_ffn, H, stream_);
            launch_swiglu_f32(d_moe_gate_, d_moe_up_, d_moe_act_, K_used * M_ffn, stream_);
            launch_moe_gemv_dispatch(L.moe_down_exps.data, L.moe_down_exps.type,
                                     L.moe_down_exps.slice_bytes, d_expert_ids_, K_used,
                                     d_moe_act_, M_ffn, d_x_q8_, d_moe_down_, H, M_ffn, stream_);
            launch_moe_weighted_accum_f32(d_x_, d_moe_down_, d_expert_weights_,
                                          K_used, H, stream_);
            if (L.shexp_gate.data) {
                const int SF = cfg_.shexp_ffn_dim;
                launch_gemv_dispatch(L.shexp_gate.data, L.shexp_gate.type,
                                     d_xb_, d_x_q8_, d_gate_, SF, H, stream_);
                launch_gemv_dispatch(L.shexp_up.data, L.shexp_up.type,
                                     d_xb_, d_x_q8_, d_up_, SF, H, stream_);
                launch_swiglu_f32(d_gate_, d_up_, d_ffn_act_, SF, stream_);
                launch_gemv_dispatch(L.shexp_down.data, L.shexp_down.type,
                                     d_ffn_act_, d_x_q8_, d_xb2_, H, SF, stream_);
                if (L.shexp_gate_inp.data) {
                    launch_sigmoid_gate_add_f32(d_x_, d_xb2_, d_xb_,
                                                static_cast<const float*>(L.shexp_gate_inp.data),
                                                H, stream_);
                } else {
                    launch_add_f32(d_x_, d_xb2_, H, stream_);
                }
            }
        } else {
            launch_gemv_dispatch(L.w_gate.data, L.w_gate.type, d_xb_, d_x_q8_, d_gate_, F, H, stream_);
            launch_gemv_dispatch(L.w_up.data, L.w_up.type, d_xb_, d_x_q8_, d_up_, F, H, stream_);
            launch_swiglu_f32(d_gate_, d_up_, d_ffn_act_, F, stream_);
            launch_gemv_dispatch(L.w_down.data, L.w_down.type, d_ffn_act_, d_x_q8_, d_xb2_, H, F, stream_);
            launch_add_f32(d_x_, d_xb2_, H, stream_);
        }
    }

    launch_rmsnorm_f32(d_x_, static_cast<const float*>(output_norm_.data),
                       d_xb_, H, cfg_.rms_eps, stream_);
    launch_gemv_dispatch(output_weight_.data, output_weight_.type,
                         d_xb_, d_x_q8_, d_logits_, cfg_.vocab_size, H, stream_);
    launch_argmax_f32(d_logits_, cfg_.vocab_size, d_argmax_, stream_);
}

int TransformerModel::forward_argmax(int token_id, int pos) {
    if (use_cuda_graph_ && offloaded_moe_layers_ == 0) {
        h_step_params_[0] = token_id;
        h_step_params_[1] = pos;
        CUDA_CHECK(cudaMemcpyAsync(d_step_params_, h_step_params_, 2 * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));

        if (decode_graph_exec_ == nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            forward_graph_body_dev();
            CUDA_CHECK(cudaStreamEndCapture(stream_, &decode_graph_));
            CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec_, decode_graph_, nullptr, nullptr, 0));
        }

        CUDA_CHECK(cudaGraphLaunch(decode_graph_exec_, stream_));
        int next_id = 0;
        CUDA_CHECK(cudaMemcpyAsync(&next_id, d_argmax_, sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return next_id;
    }

    forward(token_id, pos, true);
    launch_argmax_f32(d_logits_, cfg_.vocab_size, d_argmax_, stream_);
    int next_id = 0;
    CUDA_CHECK(cudaMemcpyAsync(&next_id, d_argmax_, sizeof(int),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return next_id;
}

void TransformerModel::ensure_verify_batch_buffers() {
    if (d_bx_ != nullptr) return;
    const int B = kMaxVerifyBatch;
    const int H = cfg_.hidden_dim;
    const int F = std::max(1, cfg_.ffn_dim);
    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
    const int max_k = std::max({H, F, q_dim});

    CUDA_CHECK(cudaMalloc(&d_bx_, static_cast<size_t>(B) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bxb_, static_cast<size_t>(B) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bxb2_, static_cast<size_t>(B) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bq_, static_cast<size_t>(B) * q_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bk_, static_cast<size_t>(B) * kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bv_, static_cast<size_t>(B) * kv_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_batt_, static_cast<size_t>(B) * q_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bgate_, static_cast<size_t>(B) * F * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bup_, static_cast<size_t>(B) * F * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bffn_, static_cast<size_t>(B) * F * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_blogits_, static_cast<size_t>(B) * cfg_.vocab_size * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bx_q8_, static_cast<size_t>(B) * (max_k / QK8_1) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&d_bargmax_, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_verify_toks_, B * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_verify_pos_, B * sizeof(int)));
    CUDA_CHECK(cudaHostAlloc(&h_verify_toks_, B * sizeof(int), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_verify_pos_, B * sizeof(int), cudaHostAllocDefault));
}

void TransformerModel::forward_verify_graph_body_dev(int B) {
    const int H = cfg_.hidden_dim;
    const int F = cfg_.ffn_dim;
    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;

    for (int s = 0; s < B; ++s) {
        launch_embed_lookup_dev(token_embd_.data, token_embd_.type, d_verify_toks_ + s, H,
                                d_bx_ + static_cast<size_t>(s) * H, stream_);
    }

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const LayerWeights& L = layers_[l];
        launch_rmsnorm_f32_batch(d_bx_, static_cast<const float*>(L.attn_norm.data),
                                 d_bxb_, B, H, cfg_.rms_eps, stream_);
        launch_gemm_batch_dispatch(L.wq.data, L.wq.type, d_bxb_, d_bx_q8_, d_bq_, B, q_dim, H, stream_);
        launch_gemm_batch_dispatch(L.wk.data, L.wk.type, d_bxb_, d_bx_q8_, d_bk_, B, kv_dim, H, stream_);
        launch_gemm_batch_dispatch(L.wv.data, L.wv.type, d_bxb_, d_bx_q8_, d_bv_, B, kv_dim, H, stream_);

        if (L.bq.data) launch_add_bias_batch_f32(d_bq_, static_cast<const float*>(L.bq.data), B, q_dim, stream_);
        if (L.bk.data) launch_add_bias_batch_f32(d_bk_, static_cast<const float*>(L.bk.data), B, kv_dim, stream_);
        if (L.bv.data) launch_add_bias_batch_f32(d_bv_, static_cast<const float*>(L.bv.data), B, kv_dim, stream_);

        for (int s = 0; s < B; ++s) {
            float* qs = d_bq_ + static_cast<size_t>(s) * q_dim;
            float* ks = d_bk_ + static_cast<size_t>(s) * kv_dim;
            float* vs = d_bv_ + static_cast<size_t>(s) * kv_dim;
            float* atts = d_batt_ + static_cast<size_t>(s) * q_dim;
            const int* d_p = d_verify_pos_ + s;

            if (L.q_norm.data) {
                if (L.q_norm.rows == cfg_.head_dim) {
                    launch_rmsnorm_heads_f32(qs, static_cast<const float*>(L.q_norm.data),
                                             cfg_.n_heads, cfg_.head_dim, cfg_.rms_eps, stream_);
                } else {
                    launch_rmsnorm_f32(qs, static_cast<const float*>(L.q_norm.data),
                                       qs, q_dim, cfg_.rms_eps, stream_);
                }
            }
            if (L.k_norm.data) {
                if (L.k_norm.rows == cfg_.head_dim) {
                    launch_rmsnorm_heads_f32(ks, static_cast<const float*>(L.k_norm.data),
                                             cfg_.n_kv_heads, cfg_.head_dim, cfg_.rms_eps, stream_);
                } else {
                    launch_rmsnorm_f32(ks, static_cast<const float*>(L.k_norm.data),
                                       ks, kv_dim, cfg_.rms_eps, stream_);
                }
            }

            if (cfg_.rope_neox) {
                launch_rope_neox_f32_dev(qs, ks, cfg_.n_heads, cfg_.n_kv_heads,
                                         cfg_.head_dim, d_p, cfg_.rope_freq_base, stream_);
            } else {
                launch_rope_norm_f32_dev(qs, ks, cfg_.n_heads, cfg_.n_kv_heads,
                                         cfg_.head_dim, d_p, cfg_.rope_freq_base, stream_);
            }

            if (kv_q8_) {
                launch_kv_cache_write_q8_dev(ks, vs, k_cache_q8_[l], k_scale_q8_[l],
                                             v_cache_q8_[l], v_scale_q8_[l],
                                             cfg_.n_kv_heads, cfg_.head_dim, d_p, stream_);
                launch_gqa_decode_q8kv_dev(qs, k_cache_q8_[l], k_scale_q8_[l],
                                           v_cache_q8_[l], v_scale_q8_[l], atts,
                                           cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim,
                                           d_p, stream_);
            } else {
                launch_kv_cache_write_f16_dev(ks, vs, k_cache_[l], v_cache_[l],
                                              cfg_.n_kv_heads, cfg_.head_dim, d_p, stream_);
                launch_gqa_decode_f16kv_dev(qs, k_cache_[l], v_cache_[l], atts,
                                            cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim,
                                            d_p, stream_);
            }
        }

        launch_gemm_batch_dispatch(L.wo.data, L.wo.type, d_batt_, d_bx_q8_, d_bxb2_, B, H, q_dim, stream_);
        launch_add_f32(d_bx_, d_bxb2_, B * H, stream_);

        launch_rmsnorm_f32_batch(d_bx_, static_cast<const float*>(L.ffn_norm.data),
                                 d_bxb_, B, H, cfg_.rms_eps, stream_);
        launch_gemm_batch_dispatch(L.w_gate.data, L.w_gate.type, d_bxb_, d_bx_q8_, d_bgate_, B, F, H, stream_);
        launch_gemm_batch_dispatch(L.w_up.data, L.w_up.type, d_bxb_, d_bx_q8_, d_bup_, B, F, H, stream_);
        launch_swiglu_f32(d_bgate_, d_bup_, d_bffn_, B * F, stream_);
        launch_gemm_batch_dispatch(L.w_down.data, L.w_down.type, d_bffn_, d_bx_q8_, d_bxb2_, B, H, F, stream_);
        launch_add_f32(d_bx_, d_bxb2_, B * H, stream_);
    }

    launch_rmsnorm_f32_batch(d_bx_, static_cast<const float*>(output_norm_.data),
                             d_bxb_, B, H, cfg_.rms_eps, stream_);
    launch_gemm_batch_dispatch(output_weight_.data, output_weight_.type,
                               d_bxb_, d_bx_q8_, d_blogits_, B, cfg_.vocab_size, H, stream_);
    launch_argmax_f32_batch(d_blogits_, B, cfg_.vocab_size, d_bargmax_, stream_);
}

std::vector<int> TransformerModel::forward_verify_batch(const std::vector<int>& tokens, int start_pos) {
    const int B = static_cast<int>(tokens.size());
    std::vector<int> preds(B, 0);
    if (!loaded_ || B <= 0 || B > kMaxVerifyBatch || start_pos + B > cfg_.max_seq_len) {
        return preds;
    }
    if (B == 1 || cfg_.n_experts > 0) {
        for (int s = 0; s < B; ++s) {
            preds[s] = forward_argmax(tokens[s], start_pos + s);
        }
        return preds;
    }

    ensure_verify_batch_buffers();

    if (use_cuda_graph_) {
        for (int s = 0; s < B; ++s) {
            h_verify_toks_[s] = tokens[s];
            h_verify_pos_[s] = start_pos + s;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_verify_toks_, h_verify_toks_, B * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_verify_pos_, h_verify_pos_, B * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_));

        if (verify_graph_exec_ == nullptr || verify_graph_B_ != B) {
            if (verify_graph_exec_ != nullptr) {
                cudaGraphExecDestroy(verify_graph_exec_);
                verify_graph_exec_ = nullptr;
            }
            if (verify_graph_ != nullptr) {
                cudaGraphDestroy(verify_graph_);
                verify_graph_ = nullptr;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            forward_verify_graph_body_dev(B);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &verify_graph_));
            CUDA_CHECK(cudaGraphInstantiate(&verify_graph_exec_, verify_graph_, nullptr, nullptr, 0));
            verify_graph_B_ = B;
        }

        CUDA_CHECK(cudaGraphLaunch(verify_graph_exec_, stream_));
        CUDA_CHECK(cudaMemcpyAsync(preds.data(), d_bargmax_, B * sizeof(int),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return preds;
    }

    const int H = cfg_.hidden_dim;
    const int F = cfg_.ffn_dim;
    const int q_dim = cfg_.n_heads * cfg_.head_dim;
    const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;

    // 1. Token embeddings for all B tokens
    for (int s = 0; s < B; ++s) {
        launch_embed_lookup(token_embd_.data, token_embd_.type, tokens[s], H,
                            d_bx_ + static_cast<size_t>(s) * H, stream_);
    }

    // 2. All Transformer layers (single weight read per projection across all B tokens!)
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const LayerWeights& L = layers_[l];

        launch_rmsnorm_f32_batch(d_bx_, static_cast<const float*>(L.attn_norm.data),
                                 d_bxb_, B, H, cfg_.rms_eps, stream_);

        launch_gemm_batch_dispatch(L.wq.data, L.wq.type, d_bxb_, d_bx_q8_, d_bq_, B, q_dim, H, stream_);
        launch_gemm_batch_dispatch(L.wk.data, L.wk.type, d_bxb_, d_bx_q8_, d_bk_, B, kv_dim, H, stream_);
        launch_gemm_batch_dispatch(L.wv.data, L.wv.type, d_bxb_, d_bx_q8_, d_bv_, B, kv_dim, H, stream_);

        if (L.bq.data) launch_add_bias_batch_f32(d_bq_, static_cast<const float*>(L.bq.data), B, q_dim, stream_);
        if (L.bk.data) launch_add_bias_batch_f32(d_bk_, static_cast<const float*>(L.bk.data), B, kv_dim, stream_);
        if (L.bv.data) launch_add_bias_batch_f32(d_bv_, static_cast<const float*>(L.bv.data), B, kv_dim, stream_);

        for (int s = 0; s < B; ++s) {
            float* qs = d_bq_ + static_cast<size_t>(s) * q_dim;
            float* ks = d_bk_ + static_cast<size_t>(s) * kv_dim;
            float* vs = d_bv_ + static_cast<size_t>(s) * kv_dim;
            float* atts = d_batt_ + static_cast<size_t>(s) * q_dim;
            const int p = start_pos + s;

            if (L.q_norm.data) {
                if (L.q_norm.rows == cfg_.head_dim) {
                    launch_rmsnorm_heads_f32(qs, static_cast<const float*>(L.q_norm.data),
                                             cfg_.n_heads, cfg_.head_dim, cfg_.rms_eps, stream_);
                } else {
                    launch_rmsnorm_f32(qs, static_cast<const float*>(L.q_norm.data),
                                       qs, q_dim, cfg_.rms_eps, stream_);
                }
            }
            if (L.k_norm.data) {
                if (L.k_norm.rows == cfg_.head_dim) {
                    launch_rmsnorm_heads_f32(ks, static_cast<const float*>(L.k_norm.data),
                                             cfg_.n_kv_heads, cfg_.head_dim, cfg_.rms_eps, stream_);
                } else {
                    launch_rmsnorm_f32(ks, static_cast<const float*>(L.k_norm.data),
                                       ks, kv_dim, cfg_.rms_eps, stream_);
                }
            }

            if (cfg_.rope_neox) {
                launch_rope_neox_f32(qs, ks, cfg_.n_heads, cfg_.n_kv_heads,
                                     cfg_.head_dim, p, cfg_.rope_freq_base, stream_);
            } else {
                launch_rope_norm_f32(qs, ks, cfg_.n_heads, cfg_.n_kv_heads,
                                     cfg_.head_dim, p, cfg_.rope_freq_base, stream_);
            }

            if (kv_q8_) {
                launch_kv_cache_write_q8(ks, vs, k_cache_q8_[l], k_scale_q8_[l],
                                         v_cache_q8_[l], v_scale_q8_[l],
                                         cfg_.n_kv_heads, cfg_.head_dim, p, stream_);
                launch_gqa_decode_q8kv(qs, k_cache_q8_[l], k_scale_q8_[l],
                                       v_cache_q8_[l], v_scale_q8_[l], atts,
                                       cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim,
                                       p + 1, stream_);
            } else {
                launch_kv_cache_write_f16(ks, vs, k_cache_[l], v_cache_[l],
                                          cfg_.n_kv_heads, cfg_.head_dim, p, stream_);
                launch_gqa_decode_f16kv(qs, k_cache_[l], v_cache_[l], atts,
                                        cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim,
                                        p + 1, stream_);
            }
        }

        launch_gemm_batch_dispatch(L.wo.data, L.wo.type, d_batt_, d_bx_q8_, d_bxb2_, B, H, q_dim, stream_);
        launch_add_f32(d_bx_, d_bxb2_, B * H, stream_);

        launch_rmsnorm_f32_batch(d_bx_, static_cast<const float*>(L.ffn_norm.data),
                                 d_bxb_, B, H, cfg_.rms_eps, stream_);
        launch_gemm_batch_dispatch(L.w_gate.data, L.w_gate.type, d_bxb_, d_bx_q8_, d_bgate_, B, F, H, stream_);
        launch_gemm_batch_dispatch(L.w_up.data, L.w_up.type, d_bxb_, d_bx_q8_, d_bup_, B, F, H, stream_);
        launch_swiglu_f32(d_bgate_, d_bup_, d_bffn_, B * F, stream_);
        launch_gemm_batch_dispatch(L.w_down.data, L.w_down.type, d_bffn_, d_bx_q8_, d_bxb2_, B, H, F, stream_);
        launch_add_f32(d_bx_, d_bxb2_, B * H, stream_);
    }

    // 3. Final RMSNorm + batched LM head + batched argmax
    launch_rmsnorm_f32_batch(d_bx_, static_cast<const float*>(output_norm_.data),
                             d_bxb_, B, H, cfg_.rms_eps, stream_);
    launch_gemm_batch_dispatch(output_weight_.data, output_weight_.type,
                               d_bxb_, d_bx_q8_, d_blogits_, B, cfg_.vocab_size, H, stream_);
    launch_argmax_f32_batch(d_blogits_, B, cfg_.vocab_size, d_bargmax_, stream_);

    CUDA_CHECK(cudaMemcpyAsync(preds.data(), d_bargmax_, B * sizeof(int),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return preds;
}

}  // namespace emberlite
