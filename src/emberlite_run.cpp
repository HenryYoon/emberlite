#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "emberlite/model.cuh"

namespace {

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --model <gguf> [--tokens id1,id2,...] [--gen 128] "
                 "[--max-ctx 2048] [--vram-budget-mb 0] [--lru-cache-mb 2048] "
                 "[--eos 151645,151643] [--serve-stdio]\n",
                 prog);
}

struct RunStats {
    std::vector<int> generated;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prefill_tokens = 0;
};

RunStats run_generation(emberlite::TransformerModel& model,
                        const std::vector<int>& prompt_tokens,
                        int max_gen,
                        const std::unordered_set<int>& eos_ids) {
    RunStats st;
    if (prompt_tokens.empty()) return st;

    const int max_ctx = model.config().max_seq_len;
    const int n_prompt = static_cast<int>(prompt_tokens.size());
    st.prefill_tokens = n_prompt;

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_prompt - 1 && i < max_ctx - 1; ++i) {
        model.forward(prompt_tokens[i], i, false);
    }
    int pos = n_prompt - 1;
    int next_tok = model.forward_argmax(prompt_tokens[pos], pos);
    auto t1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (eos_ids.count(next_tok)) {
        return st;
    }
    st.generated.push_back(next_tok);
    ++pos;

    auto t2 = std::chrono::steady_clock::now();
    for (int g = 1; g < max_gen && pos < max_ctx; ++g) {
        next_tok = model.forward_argmax(next_tok, pos);
        ++pos;
        if (eos_ids.count(next_tok)) {
            break;
        }
        st.generated.push_back(next_tok);
    }
    auto t3 = std::chrono::steady_clock::now();
    st.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    return st;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string tokens_csv;
    std::string eos_csv = "151645,151643";
    int max_gen = 128;
    int max_ctx = 2048;
    int vram_budget_mb = 0;
    int lru_cache_mb = 2048;
    bool use_cuda_graph = true;
    bool kv_q8 = false;
    bool serve_stdio = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--tokens" && i + 1 < argc) {
            tokens_csv = argv[++i];
        } else if (arg == "--gen" && i + 1 < argc) {
            max_gen = std::stoi(argv[++i]);
        } else if (arg == "--max-ctx" && i + 1 < argc) {
            max_ctx = std::stoi(argv[++i]);
        } else if (arg == "--vram-budget-mb" && i + 1 < argc) {
            vram_budget_mb = std::stoi(argv[++i]);
        } else if (arg == "--lru-cache-mb" && i + 1 < argc) {
            lru_cache_mb = std::stoi(argv[++i]);
        } else if (arg == "--no-cuda-graph") {
            use_cuda_graph = false;
        } else if (arg == "--kv-q8") {
            kv_q8 = true;
        } else if (arg == "--eos" && i + 1 < argc) {
            eos_csv = argv[++i];
        } else if (arg == "--serve-stdio") {
            serve_stdio = true;
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    emberlite::TransformerModel model;
    model.set_use_cuda_graph(use_cuda_graph);
    std::string err;
    auto t_load0 = std::chrono::steady_clock::now();
    if (!model.load(model_path, max_ctx, err, vram_budget_mb, lru_cache_mb, kv_q8)) {
        std::fprintf(stderr, "Load failed: %s\n", err.c_str());
        return 1;
    }
    auto t_load1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    const auto& c = model.config();
    const char* kv_tag = model.kv_is_q8() ? "Q8" : "FP16";
    if (c.n_experts > 0) {
        std::fprintf(stderr,
                     "[emberlite] Loaded %s (%s MoE %dE/top-%d norm=%d) in %.1f ms | "
                     "%dL H=%d MoE_F=%d Q=%d KV=%d D=%d V=%d | "
                     "VRAM=%.1f MiB LRU=%.1f MiB (%d slots) PinnedRAM=%.1f MiB (%d/%dL offloaded) KV_%s(ctx=%d)=%.1f MiB\n",
                     c.name.c_str(), c.arch.c_str(), c.n_experts, c.n_experts_used,
                     c.moe_norm_topk ? 1 : 0, load_ms,
                     c.n_layers, c.hidden_dim, c.moe_ffn_dim, c.n_heads, c.n_kv_heads, c.head_dim,
                     c.vocab_size, model.total_weight_mb(), model.total_cache_mb(), model.cache_slots(),
                     model.total_pinned_mb(), model.offloaded_moe_layers(), c.n_layers,
                     kv_tag, c.max_seq_len, model.total_kv_mb());
    } else {
        std::fprintf(stderr,
                     "[emberlite] Loaded %s (%s) in %.1f ms | %dL H=%d F=%d Q=%d KV=%d D=%d V=%d | "
                     "Weights=%.1f MiB KV_%s(ctx=%d)=%.1f MiB\n",
                     c.name.c_str(), c.arch.c_str(), load_ms,
                     c.n_layers, c.hidden_dim, c.ffn_dim, c.n_heads, c.n_kv_heads, c.head_dim,
                     c.vocab_size, model.total_weight_mb(), kv_tag, c.max_seq_len, model.total_kv_mb());
    }

    std::unordered_set<int> eos_ids;
    for (int id : parse_csv_ints(eos_csv)) eos_ids.insert(id);

    if (serve_stdio) {
        std::printf("READY\n");
        std::fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line == "QUIT") break;
            // Format: <max_gen>|<id1,id2,...>
            auto bar = line.find('|');
            if (bar == std::string::npos) continue;
            int req_gen = std::stoi(line.substr(0, bar));
            auto prompt = parse_csv_ints(line.substr(bar + 1));
            model.reset_cache_stats();
            auto st = run_generation(model, prompt, req_gen, eos_ids);

            std::printf("GEN:");
            for (size_t i = 0; i < st.generated.size(); ++i) {
                std::printf("%s%d", (i == 0 ? "" : ","), st.generated[i]);
            }
            double prefill_tps = (st.prefill_ms > 0.0) ? (st.prefill_tokens * 1000.0 / st.prefill_ms) : 0.0;
            int dec_n = static_cast<int>(st.generated.size()) - 1;
            double decode_tps = (dec_n > 0 && st.decode_ms > 0.0) ? (dec_n * 1000.0 / st.decode_ms) : 0.0;
            uint64_t tot = model.cache_hits() + model.cache_misses();
            double hit_pct = (tot > 0) ? (100.0 * model.cache_hits() / tot) : 0.0;
            std::printf("\nSTATS:prefill_tok=%d,prefill_ms=%.2f,prefill_tps=%.2f,gen_tok=%zu,decode_ms=%.2f,decode_tps=%.2f,lru_hit_pct=%.1f\n",
                        st.prefill_tokens, st.prefill_ms, prefill_tps,
                        st.generated.size(), st.decode_ms, decode_tps, hit_pct);
            std::fflush(stdout);
        }
        return 0;
    }

    auto prompt = parse_csv_ints(tokens_csv);
    if (prompt.empty()) {
        std::fprintf(stderr, "No --tokens provided.\n");
        return 1;
    }

    auto st = run_generation(model, prompt, max_gen, eos_ids);
    double prefill_tps = (st.prefill_ms > 0.0) ? (st.prefill_tokens * 1000.0 / st.prefill_ms) : 0.0;
    int dec_n = static_cast<int>(st.generated.size()) - 1;
    double decode_tps = (dec_n > 0 && st.decode_ms > 0.0) ? (dec_n * 1000.0 / st.decode_ms) : 0.0;

    std::printf("GEN:");
    for (size_t i = 0; i < st.generated.size(); ++i) {
        std::printf("%s%d", (i == 0 ? "" : ","), st.generated[i]);
    }
    std::printf("\n");
    std::fprintf(stderr,
                 "[emberlite] Prefill: %d tok in %.2f ms (%.2f tok/s) | "
                 "Decode: %zu tok in %.2f ms (%.2f tok/s)\n",
                 st.prefill_tokens, st.prefill_ms, prefill_tps,
                 st.generated.size(), st.decode_ms, decode_tps);
    return 0;
}
