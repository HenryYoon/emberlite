#include "emberlite/gguf.hpp"

#include <chrono>
#include <cstdio>
#include <map>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    emberlite::GgufFile g;
    std::string err;
    if (!emberlite::parse_gguf_header(argv[1], g, err)) {
        std::fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::printf("=== emberlite GGUF Inspector ===\n");
    std::printf("File:        %s\n", g.path.c_str());
    std::printf("Size:        %.2f GiB (%llu bytes)\n",
                g.file_size / (1024.0 * 1024.0 * 1024.0),
                static_cast<unsigned long long>(g.file_size));
    std::printf("GGUF ver:    v%u | alignment: %llu | data_offset: %llu\n",
                g.version,
                static_cast<unsigned long long>(g.alignment),
                static_cast<unsigned long long>(g.data_offset));
    std::printf("Metadata KV: %llu | Tensors: %llu | Parse time: %.2f ms\n\n",
                static_cast<unsigned long long>(g.n_kv),
                static_cast<unsigned long long>(g.n_tensors),
                ms);

    std::printf("--- Key Architecture Metadata ---\n");
    const char* interesting_suffixes[] = {
        "general.architecture",
        "general.name",
        ".block_count",
        ".context_length",
        ".embedding_length",
        ".feed_forward_length",
        ".attention.head_count",
        ".attention.head_count_kv",
        ".expert_count",
        ".expert_used_count",
        ".rope.freq_base",
    };
    for (const auto& [k, v] : g.meta_summary) {
        for (const char* suf : interesting_suffixes) {
            const std::string s(suf);
            if (k == s || (k.size() >= s.size() &&
                           k.compare(k.size() - s.size(), s.size(), s) == 0)) {
                std::printf("  %-40s = %s\n", k.c_str(), v.c_str());
                break;
            }
        }
    }

    std::map<uint32_t, std::pair<uint64_t, uint64_t>> by_type;
    uint64_t total_tensor_bytes = 0;
    for (const auto& t : g.tensors) {
        const uint64_t nb = emberlite::ggml_type_bytes(t.type, t.n_elements());
        auto& entry = by_type[t.type];
        entry.first += 1;
        entry.second += nb;
        total_tensor_bytes += nb;
    }

    std::printf("\n--- Tensor Breakdown by Type ---\n");
    std::printf("  %-12s %8s %12s\n", "Type", "Count", "Size (GiB)");
    for (const auto& [t, stats] : by_type) {
        std::printf("  %-12s %8llu %12.3f\n",
                    emberlite::ggml_type_name(t),
                    static_cast<unsigned long long>(stats.first),
                    stats.second / (1024.0 * 1024.0 * 1024.0));
    }
    std::printf("  %-12s %8llu %12.3f\n",
                "TOTAL",
                static_cast<unsigned long long>(g.n_tensors),
                total_tensor_bytes / (1024.0 * 1024.0 * 1024.0));
    return 0;
}
