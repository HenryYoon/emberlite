#include "emberlite/gguf.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

namespace emberlite {

const char* ggml_type_name(uint32_t t) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32: return "F32";
        case GgmlType::F16: return "F16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q4_1: return "Q4_1";
        case GgmlType::Q5_0: return "Q5_0";
        case GgmlType::Q5_1: return "Q5_1";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q8_1: return "Q8_1";
        case GgmlType::Q2_K: return "Q2_K";
        case GgmlType::Q3_K: return "Q3_K";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";
        case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::Q8_K: return "Q8_K";
        case GgmlType::IQ2_XXS: return "IQ2_XXS";
        case GgmlType::IQ2_XS: return "IQ2_XS";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ1_S: return "IQ1_S";
        case GgmlType::IQ4_NL: return "IQ4_NL";
        case GgmlType::IQ3_S: return "IQ3_S";
        case GgmlType::IQ2_S: return "IQ2_S";
        case GgmlType::IQ4_XS: return "IQ4_XS";
        case GgmlType::I8: return "I8";
        case GgmlType::I16: return "I16";
        case GgmlType::I32: return "I32";
        case GgmlType::I64: return "I64";
        case GgmlType::F64: return "F64";
        case GgmlType::IQ1_M: return "IQ1_M";
        case GgmlType::BF16: return "BF16";
        default: return "UNKNOWN";
    }
}

uint64_t ggml_type_bytes(uint32_t t, uint64_t n_elements) {
    uint64_t blk = 1;
    uint64_t bsz = 0;
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32: blk = 1; bsz = 4; break;
        case GgmlType::F16: blk = 1; bsz = 2; break;
        case GgmlType::BF16: blk = 1; bsz = 2; break;
        case GgmlType::Q4_0: blk = 32; bsz = 18; break;
        case GgmlType::Q4_1: blk = 32; bsz = 20; break;
        case GgmlType::Q5_0: blk = 32; bsz = 22; break;
        case GgmlType::Q5_1: blk = 32; bsz = 24; break;
        case GgmlType::Q8_0: blk = 32; bsz = 34; break;
        case GgmlType::Q8_1: blk = 32; bsz = 36; break;
        case GgmlType::Q2_K: blk = 256; bsz = 84; break;
        case GgmlType::Q3_K: blk = 256; bsz = 110; break;
        case GgmlType::Q4_K: blk = 256; bsz = 144; break;
        case GgmlType::Q5_K: blk = 256; bsz = 176; break;
        case GgmlType::Q6_K: blk = 256; bsz = 210; break;
        case GgmlType::Q8_K: blk = 256; bsz = 292; break;
        case GgmlType::IQ2_XXS: blk = 256; bsz = 66; break;
        case GgmlType::IQ2_XS: blk = 256; bsz = 74; break;
        case GgmlType::IQ3_XXS: blk = 256; bsz = 98; break;
        case GgmlType::IQ1_S: blk = 256; bsz = 50; break;
        case GgmlType::IQ4_NL: blk = 32; bsz = 18; break;
        case GgmlType::IQ3_S: blk = 256; bsz = 110; break;
        case GgmlType::IQ2_S: blk = 256; bsz = 82; break;
        case GgmlType::IQ4_XS: blk = 256; bsz = 136; break;
        case GgmlType::IQ1_M: blk = 256; bsz = 56; break;
        case GgmlType::I8: blk = 1; bsz = 1; break;
        case GgmlType::I16: blk = 1; bsz = 2; break;
        case GgmlType::I32: blk = 1; bsz = 4; break;
        case GgmlType::I64: blk = 1; bsz = 8; break;
        case GgmlType::F64: blk = 1; bsz = 8; break;
        default: return 0;
    }
    return ((n_elements + blk - 1) / blk) * bsz;
}

namespace {

// 4 MiB userspace buffered reader eliminates hundreds of thousands of tiny
// read()/seek() syscalls over WSL2 9P (/mnt/c) when skipping vocab string arrays.
class BufferedReader {
public:
    static constexpr size_t kBufSize = 4 * 1024 * 1024;

    explicit BufferedReader(std::ifstream& stream)
        : f_(stream), buf_(kBufSize) {}

    uint64_t tell() const { return file_pos_ + pos_; }

    bool read_bytes(void* dst, size_t n) {
        auto* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            size_t avail = len_ - pos_;
            if (avail == 0) {
                if (!refill()) return false;
                avail = len_;
            }
            const size_t take = std::min(n, avail);
            std::memcpy(out, buf_.data() + pos_, take);
            pos_ += take;
            out += take;
            n -= take;
        }
        return true;
    }

    bool skip_bytes(uint64_t n) {
        const size_t avail = len_ - pos_;
        if (n <= avail) {
            pos_ += static_cast<size_t>(n);
            return true;
        }
        const uint64_t rem = n - avail;
        file_pos_ += len_;
        pos_ = 0;
        len_ = 0;
        if (!f_.seekg(static_cast<std::streamoff>(rem), std::ios::cur)) {
            return false;
        }
        file_pos_ += rem;
        return true;
    }

    template <typename T>
    bool read_val(T& v) {
        return read_bytes(&v, sizeof(T));
    }

private:
    bool refill() {
        file_pos_ += len_;
        pos_ = 0;
        f_.read(reinterpret_cast<char*>(buf_.data()), static_cast<std::streamsize>(buf_.size()));
        len_ = static_cast<size_t>(f_.gcount());
        return len_ > 0;
    }

    std::ifstream& f_;
    std::vector<uint8_t> buf_;
    size_t pos_ = 0;
    size_t len_ = 0;
    uint64_t file_pos_ = 0;
};

bool read_string(BufferedReader& r, std::string& s, std::string& err) {
    uint64_t len = 0;
    if (!r.read_val(len)) {
        err = "unexpected EOF reading string length";
        return false;
    }
    if (len > (1ull << 28)) {
        err = "string length exceeds sanity limit (256 MiB)";
        return false;
    }
    s.resize(static_cast<size_t>(len));
    if (len > 0 && !r.read_bytes(s.data(), static_cast<size_t>(len))) {
        err = "unexpected EOF reading string payload";
        return false;
    }
    return true;
}

bool skip_string(BufferedReader& r, std::string& err) {
    uint64_t len = 0;
    if (!r.read_val(len)) {
        err = "unexpected EOF reading string length";
        return false;
    }
    if (!r.skip_bytes(len)) {
        err = "seek failed while skipping string";
        return false;
    }
    return true;
}

bool scalar_size(uint32_t type, size_t& out) {
    switch (static_cast<GgufMetaType>(type)) {
        case GgufMetaType::UINT8:
        case GgufMetaType::INT8:
        case GgufMetaType::BOOL:
            out = 1; return true;
        case GgufMetaType::UINT16:
        case GgufMetaType::INT16:
            out = 2; return true;
        case GgufMetaType::UINT32:
        case GgufMetaType::INT32:
        case GgufMetaType::FLOAT32:
            out = 4; return true;
        case GgufMetaType::UINT64:
        case GgufMetaType::INT64:
        case GgufMetaType::FLOAT64:
            out = 8; return true;
        default:
            return false;
    }
}

bool read_or_skip_value(BufferedReader& r, uint32_t type, bool record,
                        std::string& summary_out, uint64_t* uint_out,
                        std::string& err) {
    switch (static_cast<GgufMetaType>(type)) {
        case GgufMetaType::UINT8: {
            uint8_t v = 0;
            if (!r.read_val(v)) { err = "EOF reading UINT8"; return false; }
            if (record) summary_out = std::to_string(v);
            if (uint_out) *uint_out = v;
            return true;
        }
        case GgufMetaType::INT8: {
            int8_t v = 0;
            if (!r.read_val(v)) { err = "EOF reading INT8"; return false; }
            if (record) summary_out = std::to_string(v);
            return true;
        }
        case GgufMetaType::UINT16: {
            uint16_t v = 0;
            if (!r.read_val(v)) { err = "EOF reading UINT16"; return false; }
            if (record) summary_out = std::to_string(v);
            if (uint_out) *uint_out = v;
            return true;
        }
        case GgufMetaType::INT16: {
            int16_t v = 0;
            if (!r.read_val(v)) { err = "EOF reading INT16"; return false; }
            if (record) summary_out = std::to_string(v);
            return true;
        }
        case GgufMetaType::UINT32: {
            uint32_t v = 0;
            if (!r.read_val(v)) { err = "EOF reading UINT32"; return false; }
            if (record) summary_out = std::to_string(v);
            if (uint_out) *uint_out = v;
            return true;
        }
        case GgufMetaType::INT32: {
            int32_t v = 0;
            if (!r.read_val(v)) { err = "EOF reading INT32"; return false; }
            if (record) summary_out = std::to_string(v);
            if (uint_out && v > 0) *uint_out = static_cast<uint64_t>(v);
            return true;
        }
        case GgufMetaType::FLOAT32: {
            float v = 0.f;
            if (!r.read_val(v)) { err = "EOF reading FLOAT32"; return false; }
            if (record) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.6g", v);
                summary_out = buf;
            }
            return true;
        }
        case GgufMetaType::BOOL: {
            uint8_t v = 0;
            if (!r.read_val(v)) { err = "EOF reading BOOL"; return false; }
            if (record) summary_out = v ? "true" : "false";
            return true;
        }
        case GgufMetaType::STRING: {
            if (!record) return skip_string(r, err);
            std::string s;
            if (!read_string(r, s, err)) return false;
            summary_out = (s.size() > 160) ? (s.substr(0, 157) + "...") : s;
            return true;
        }
        case GgufMetaType::UINT64: {
            uint64_t v = 0;
            if (!r.read_val(v)) { err = "EOF reading UINT64"; return false; }
            if (record) summary_out = std::to_string(v);
            if (uint_out) *uint_out = v;
            return true;
        }
        case GgufMetaType::INT64: {
            int64_t v = 0;
            if (!r.read_val(v)) { err = "EOF reading INT64"; return false; }
            if (record) summary_out = std::to_string(v);
            return true;
        }
        case GgufMetaType::FLOAT64: {
            double v = 0.0;
            if (!r.read_val(v)) { err = "EOF reading FLOAT64"; return false; }
            if (record) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.8g", v);
                summary_out = buf;
            }
            return true;
        }
        case GgufMetaType::ARRAY: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!r.read_val(elem_type) || !r.read_val(count)) {
                err = "EOF reading ARRAY header";
                return false;
            }
            if (record) {
                summary_out = "[array count=" + std::to_string(count) +
                              ", elem_type=" + std::to_string(elem_type) + "]";
            }
            size_t ssz = 0;
            if (scalar_size(elem_type, ssz)) {
                if (record && count <= 128) {
                    std::string csv;
                    for (uint64_t i = 0; i < count; ++i) {
                        std::string item;
                        if (!read_or_skip_value(r, elem_type, true, item, nullptr, err)) {
                            return false;
                        }
                        if (i > 0) csv.push_back(',');
                        csv += item;
                    }
                    summary_out = csv;
                    return true;
                }
                if (!r.skip_bytes(count * ssz)) {
                    err = "seek failed while skipping scalar array";
                    return false;
                }
                return true;
            }
            std::string dummy;
            for (uint64_t i = 0; i < count; ++i) {
                if (!read_or_skip_value(r, elem_type, false, dummy, nullptr, err)) {
                    return false;
                }
            }
            return true;
        }
        default: {
            std::ostringstream oss;
            oss << "unknown GGUF metadata value type: " << type;
            err = oss.str();
            return false;
        }
    }
}

}  // namespace

bool parse_gguf_header(const std::string& path, GgufFile& out, std::string& err) {
    out = GgufFile{};
    out.path = path;

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open file: " + path;
        return false;
    }

    f.seekg(0, std::ios::end);
    out.file_size = static_cast<uint64_t>(f.tellg());
    f.seekg(0, std::ios::beg);

    BufferedReader r(f);

    uint32_t magic = 0;
    if (!r.read_val(magic) || magic != GGUF_MAGIC) {
        err = "invalid GGUF magic";
        return false;
    }
    if (!r.read_val(out.version)) {
        err = "EOF reading GGUF version";
        return false;
    }
    if (out.version != 2 && out.version != 3) {
        err = "unsupported GGUF version: " + std::to_string(out.version);
        return false;
    }
    if (!r.read_val(out.n_tensors) || !r.read_val(out.n_kv)) {
        err = "EOF reading GGUF counts";
        return false;
    }

    for (uint64_t i = 0; i < out.n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_string(r, key, err)) return false;
        if (!r.read_val(vtype)) {
            err = "EOF reading metadata value type for key: " + key;
            return false;
        }
        std::string summary;
        uint64_t align_val = 0;
        const bool is_align = (key == "general.alignment");
        if (!read_or_skip_value(r, vtype, true, summary,
                                is_align ? &align_val : nullptr, err)) {
            err = "failed reading key '" + key + "': " + err;
            return false;
        }
        if (is_align && align_val > 0) {
            out.alignment = align_val;
        }
        out.meta_summary.emplace(std::move(key), std::move(summary));
    }

    out.tensors.reserve(static_cast<size_t>(out.n_tensors));
    for (uint64_t i = 0; i < out.n_tensors; ++i) {
        GgufTensorInfo info;
        if (!read_string(r, info.name, err)) return false;
        if (!r.read_val(info.n_dims)) {
            err = "EOF reading tensor n_dims: " + info.name;
            return false;
        }
        if (info.n_dims > 4) {
            err = "tensor has > 4 dims: " + info.name;
            return false;
        }
        for (uint32_t d = 0; d < info.n_dims; ++d) {
            if (!r.read_val(info.dims[d])) {
                err = "EOF reading tensor dim: " + info.name;
                return false;
            }
        }
        if (!r.read_val(info.type) || !r.read_val(info.offset)) {
            err = "EOF reading tensor type/offset: " + info.name;
            return false;
        }
        out.tensors.push_back(std::move(info));
    }

    const uint64_t pos = r.tell();
    const uint64_t rem = pos % out.alignment;
    out.data_offset = (rem == 0) ? pos : (pos + (out.alignment - rem));
    return true;
}

}  // namespace emberlite
