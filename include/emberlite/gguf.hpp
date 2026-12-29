#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace emberlite {

constexpr uint32_t GGUF_MAGIC = 0x46554747u;  // "GGUF" little-endian

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
};

enum class GgufMetaType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

struct GgufTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;

    uint64_t n_elements() const {
        uint64_t total = 1;
        for (uint32_t i = 0; i < n_dims; ++i) {
            total *= dims[i];
        }
        return total;
    }
};

struct GgufFile {
    std::string path;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    uint64_t alignment = 32;
    uint64_t data_offset = 0;
    uint64_t file_size = 0;

    std::unordered_map<std::string, std::string> meta_summary;
    std::vector<GgufTensorInfo> tensors;
};

const char* ggml_type_name(uint32_t t);
uint64_t ggml_type_bytes(uint32_t t, uint64_t n_elements);

// Parses GGUF v2/v3 header, metadata key-values, and tensor descriptors without
// reading the tensor payload. Returns false and populates err on failure.
bool parse_gguf_header(const std::string& path, GgufFile& out, std::string& err);

}  // namespace emberlite
