#ifndef HF_SAFETENSORS_H
#define HF_SAFETENSORS_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace hf {

enum class StDtype : uint8_t {
    UNKNOWN = 0,
    F32     = 1,
    F16     = 2,
    BF16    = 3,
    F64     = 4,
    I8      = 5,
    U8      = 6,
    I16     = 7,
    U16     = 8,
    I32     = 9,
    U32     = 10,
    I64     = 11,
    U64     = 12,
    F8_E4M3 = 13,
    F8_E5M2 = 14,
    BOOL    = 15,
};

inline size_t st_dtype_size(StDtype dt) {
    switch (dt) {
        case StDtype::F32:
        case StDtype::I32:
        case StDtype::U32:     return 4u;
        case StDtype::F16:
        case StDtype::BF16:
        case StDtype::I16:
        case StDtype::U16:     return 2u;
        case StDtype::F64:
        case StDtype::I64:
        case StDtype::U64:     return 8u;
        case StDtype::I8:
        case StDtype::U8:
        case StDtype::F8_E4M3:
        case StDtype::F8_E5M2:
        case StDtype::BOOL:    return 1u;
        default:               return 0u;
    }
}

inline StDtype st_parse_dtype(const std::string &s) {
    if (s == "F32")     return StDtype::F32;
    if (s == "F16")     return StDtype::F16;
    if (s == "BF16")    return StDtype::BF16;
    if (s == "F64")     return StDtype::F64;
    if (s == "I8")      return StDtype::I8;
    if (s == "U8")      return StDtype::U8;
    if (s == "I16")     return StDtype::I16;
    if (s == "U16")     return StDtype::U16;
    if (s == "I32")     return StDtype::I32;
    if (s == "U32")     return StDtype::U32;
    if (s == "I64")     return StDtype::I64;
    if (s == "U64")     return StDtype::U64;
    if (s == "F8_E4M3") return StDtype::F8_E4M3;
    if (s == "F8_E5M2") return StDtype::F8_E5M2;
    if (s == "BOOL")    return StDtype::BOOL;
    return StDtype::UNKNOWN;
}

inline const char *st_dtype_name(StDtype dt) {
    switch (dt) {
        case StDtype::F32:     return "F32";
        case StDtype::F16:     return "F16";
        case StDtype::BF16:    return "BF16";
        case StDtype::F64:     return "F64";
        case StDtype::I8:      return "I8";
        case StDtype::U8:      return "U8";
        case StDtype::I16:     return "I16";
        case StDtype::U16:     return "U16";
        case StDtype::I32:     return "I32";
        case StDtype::U32:     return "U32";
        case StDtype::I64:     return "I64";
        case StDtype::U64:     return "U64";
        case StDtype::F8_E4M3: return "F8_E4M3";
        case StDtype::F8_E5M2: return "F8_E5M2";
        case StDtype::BOOL:    return "BOOL";
        default:               return "UNKNOWN";
    }
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out  = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {

            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
        uint32_t round_bit = 0x00001000u;
        if ((mant & round_bit) && ((mant & (round_bit - 1u)) || (mant & (round_bit << 1)))) {
            mant += round_bit;
        }
        return static_cast<uint16_t>(sign | (mant >> 13));
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t round_bit = 0x00001000u;
    if ((mant & round_bit) && ((mant & (round_bit - 1u)) || (mant & (round_bit << 1)))) {
        mant += round_bit;
        if (mant & 0x00800000u) {
            mant = 0u;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

inline float p3109_e4m3_to_f32(uint8_t b) {
    if (b == 0x80u) return 0.0f;
    uint32_t sign = (b & 0x80u) ? 1u : 0u;
    uint32_t exp  = (b >> 3) & 0x0Fu;
    uint32_t mant = b & 0x07u;
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

inline uint64_t fnv1a_64(const void *data, size_t nbytes, uint64_t seed = 14695981039346656037ULL) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    uint64_t h = seed;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint32_t crc32c_sw(const void *data, size_t nbytes, uint32_t init = 0u) {
    static uint32_t tbl[256];
    static bool tbl_init = false;
    if (!tbl_init) {
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            tbl[i] = c;
        }
        tbl_init = true;
    }
    const uint8_t *p = static_cast<const uint8_t *>(data);
    uint32_t crc = ~init;
    for (size_t i = 0; i < nbytes; ++i) {
        crc = tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

struct StTensorInfo {
    std::string          name;
    StDtype              dtype = StDtype::UNKNOWN;
    std::vector<int64_t> shape;
    uint64_t             begin_off = 0u;
    uint64_t             end_off   = 0u;
    const uint8_t       *data_ptr  = nullptr;

    uint64_t nbytes() const { return end_off - begin_off; }
    uint64_t numel() const {
        if (shape.empty()) return 1u;
        uint64_t p = 1u;
        for (int64_t d : shape) p *= static_cast<uint64_t>(d);
        return p;
    }
};

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile() { close(); }

    SafetensorsFile(const SafetensorsFile &) = delete;
    SafetensorsFile &operator=(const SafetensorsFile &) = delete;

    SafetensorsFile(SafetensorsFile &&o) noexcept { move_from(std::move(o)); }
    SafetensorsFile &operator=(SafetensorsFile &&o) noexcept {
        if (this != &o) {
            close();
            move_from(std::move(o));
        }
        return *this;
    }

    bool open(const std::string &path, std::string *err_out = nullptr) {
        close();
        path_ = path;
#if defined(_WIN32)
        h_file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_file_ == INVALID_HANDLE_VALUE) {
            if (err_out) *err_out = "CreateFileA failed: " + path;
            return false;
        }
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(h_file_, &fsz) || fsz.QuadPart < 8) {
            if (err_out) *err_out = "Invalid safetensors file size: " + path;
            close();
            return false;
        }
        file_size_ = static_cast<size_t>(fsz.QuadPart);
        h_map_ = CreateFileMappingA(h_file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map_) {
            if (err_out) *err_out = "CreateFileMappingA failed: " + path;
            close();
            return false;
        }
        base_ = static_cast<const uint8_t *>(MapViewOfFile(h_map_, FILE_MAP_READ, 0, 0, 0));
        if (!base_) {
            if (err_out) *err_out = "MapViewOfFile failed: " + path;
            close();
            return false;
        }
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            if (err_out) *err_out = "open() failed: " + path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
            if (err_out) *err_out = "fstat() invalid size: " + path;
            close();
            return false;
        }
        file_size_ = static_cast<size_t>(st.st_size);
        void *p = ::mmap(nullptr, file_size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) {
            if (err_out) *err_out = "mmap() failed: " + path;
            close();
            return false;
        }
        base_ = static_cast<const uint8_t *>(p);
#endif
        return parse_buffer(base_, file_size_, err_out);
    }

    bool open_memory_view(const uint8_t *buf, size_t len, std::string *err_out = nullptr) {
        close();
        if (!buf || len < 8u) {
            if (err_out) *err_out = "Memory buffer too small for safetensors";
            return false;
        }
        is_mem_view_ = true;
        base_ = buf;
        file_size_ = len;
        return parse_buffer(base_, file_size_, err_out);
    }

    void close() {
        if (!is_mem_view_) {
#if defined(_WIN32)
            if (base_) { UnmapViewOfFile(base_); base_ = nullptr; }
            if (h_map_) { CloseHandle(h_map_); h_map_ = nullptr; }
            if (h_file_ != INVALID_HANDLE_VALUE) { CloseHandle(h_file_); h_file_ = INVALID_HANDLE_VALUE; }
#else
            if (base_) { ::munmap(const_cast<uint8_t *>(base_), file_size_); base_ = nullptr; }
            if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        } else {
            base_ = nullptr;
        }
        is_mem_view_ = false;
        file_size_ = 0u;
        header_len_ = 0u;
        data_base_ = nullptr;
        tensors_.clear();
        metadata_.clear();
    }

    bool is_open() const { return base_ != nullptr && data_base_ != nullptr; }
    size_t file_size() const { return file_size_; }
    uint64_t header_len() const { return header_len_; }
    const std::string &path() const { return path_; }

    const StTensorInfo *find(const std::string &name) const {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    bool has(const std::string &name) const { return tensors_.find(name) != tensors_.end(); }
    const std::unordered_map<std::string, StTensorInfo> &tensors() const { return tensors_; }
    const std::unordered_map<std::string, std::string> &metadata() const { return metadata_; }

    std::string meta_or(const std::string &key, const std::string &def = "") const {
        auto it = metadata_.find(key);
        return (it == metadata_.end()) ? def : it->second;
    }

    bool read_tensor_f32(const std::string &name, std::vector<float> &out) const {
        const StTensorInfo *t = find(name);
        if (!t || !t->data_ptr) return false;
        const uint64_t n = t->numel();
        out.resize(static_cast<size_t>(n));
        if (t->dtype == StDtype::F32) {
            std::memcpy(out.data(), t->data_ptr, static_cast<size_t>(n) * 4u);
            return true;
        }
        if (t->dtype == StDtype::BF16) {
            const uint16_t *src = reinterpret_cast<const uint16_t *>(t->data_ptr);
            for (size_t i = 0; i < static_cast<size_t>(n); ++i) out[i] = bf16_to_f32(src[i]);
            return true;
        }
        if (t->dtype == StDtype::F16) {
            const uint16_t *src = reinterpret_cast<const uint16_t *>(t->data_ptr);
            for (size_t i = 0; i < static_cast<size_t>(n); ++i) out[i] = f16_to_f32(src[i]);
            return true;
        }
        if (t->dtype == StDtype::F8_E4M3) {
            for (size_t i = 0; i < static_cast<size_t>(n); ++i) out[i] = p3109_e4m3_to_f32(t->data_ptr[i]);
            return true;
        }
        return false;
    }

private:
    struct JsonCur {
        const char *s;
        size_t      len;
        size_t      pos;

        void skip_ws() {
            while (pos < len) {
                char c = s[pos];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
                else break;
            }
        }
        bool consume(char ch) {
            skip_ws();
            if (pos < len && s[pos] == ch) { ++pos; return true; }
            return false;
        }
        bool parse_string(std::string &out) {
            skip_ws();
            if (pos >= len || s[pos] != '"') return false;
            ++pos;
            out.clear();
            while (pos < len) {
                char c = s[pos++];
                if (c == '"') return true;
                if (c == '\\') {
                    if (pos >= len) return false;
                    char e = s[pos++];
                    switch (e) {
                        case '"':  out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/':  out.push_back('/'); break;
                        case 'b':  out.push_back('\b'); break;
                        case 'f':  out.push_back('\f'); break;
                        case 'n':  out.push_back('\n'); break;
                        case 'r':  out.push_back('\r'); break;
                        case 't':  out.push_back('\t'); break;
                        case 'u': {
                            if (pos + 4u > len) return false;
                            uint32_t cp = 0u;
                            for (int i = 0; i < 4; ++i) {
                                char h = s[pos++];
                                cp <<= 4;
                                if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                                else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                                else return false;
                            }
                            if (cp < 0x80u) {
                                out.push_back(static_cast<char>(cp));
                            } else if (cp < 0x800u) {
                                out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                            } else {
                                out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                                out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                            }
                            break;
                        }
                        default:
                            out.push_back(e);
                            break;
                    }
                } else {
                    out.push_back(c);
                }
            }
            return false;
        }
        bool parse_u64(uint64_t &val) {
            skip_ws();
            if (pos >= len || s[pos] < '0' || s[pos] > '9') return false;
            uint64_t v = 0u;
            while (pos < len && s[pos] >= '0' && s[pos] <= '9') {
                uint64_t d = static_cast<uint64_t>(s[pos++] - '0');
                if (v > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
                v = v * 10u + d;
            }
            val = v;
            return true;
        }
        bool skip_value() {
            skip_ws();
            if (pos >= len) return false;
            char c = s[pos];
            if (c == '"') { std::string tmp; return parse_string(tmp); }
            if (c == '{') {
                ++pos;
                if (consume('}')) return true;
                for (;;) {
                    std::string k;
                    if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                    if (consume('}')) return true;
                    if (!consume(',')) return false;
                }
            }
            if (c == '[') {
                ++pos;
                if (consume(']')) return true;
                for (;;) {
                    if (!skip_value()) return false;
                    if (consume(']')) return true;
                    if (!consume(',')) return false;
                }
            }
            while (pos < len) {
                char x = s[pos];
                if (x == ',' || x == '}' || x == ']' || x == ' ' || x == '\t' || x == '\r' || x == '\n') break;
                ++pos;
            }
            return true;
        }
    };

    bool parse_buffer(const uint8_t *buf, size_t total_len, std::string *err_out) {
        uint64_t hlen = 0u;
        std::memcpy(&hlen, buf, 8u);
        if (hlen == 0u || hlen > total_len - 8u || hlen > (256u * 1024u * 1024u)) {
            if (err_out) *err_out = "Invalid safetensors header length";
            return false;
        }
        header_len_ = hlen;
        data_base_  = buf + 8u + static_cast<size_t>(hlen);
        const uint64_t data_total = static_cast<uint64_t>(total_len) - 8u - hlen;

        JsonCur cur{ reinterpret_cast<const char *>(buf + 8u), static_cast<size_t>(hlen), 0u };
        if (!cur.consume('{')) {
            if (err_out) *err_out = "Safetensors header must begin with '{'";
            return false;
        }
        if (cur.consume('}')) return true;

        for (;;) {
            std::string key;
            if (!cur.parse_string(key) || !cur.consume(':')) {
                if (err_out) *err_out = "Malformed key in safetensors header";
                return false;
            }
            if (key == "__metadata__") {
                if (!cur.consume('{')) {
                    if (err_out) *err_out = "Malformed __metadata__ object";
                    return false;
                }
                if (!cur.consume('}')) {
                    for (;;) {
                        std::string mk, mv;
                        if (!cur.parse_string(mk) || !cur.consume(':')) {
                            if (err_out) *err_out = "Malformed __metadata__ entry";
                            return false;
                        }
                        cur.skip_ws();
                        if (cur.pos < cur.len && cur.s[cur.pos] == '"') {
                            if (!cur.parse_string(mv)) return false;
                            metadata_[mk] = mv;
                        } else {
                            if (!cur.skip_value()) return false;
                        }
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
            } else {
                StTensorInfo ti{};
                ti.name = key;
                if (!cur.consume('{')) {
                    if (err_out) *err_out = "Malformed tensor object for " + key;
                    return false;
                }
                if (!cur.consume('}')) {
                    for (;;) {
                        std::string fk;
                        if (!cur.parse_string(fk) || !cur.consume(':')) return false;
                        if (fk == "dtype") {
                            std::string dts;
                            if (!cur.parse_string(dts)) return false;
                            ti.dtype = st_parse_dtype(dts);
                        } else if (fk == "shape") {
                            if (!cur.consume('[')) return false;
                            if (!cur.consume(']')) {
                                for (;;) {
                                    uint64_t dim = 0u;
                                    if (!cur.parse_u64(dim)) return false;
                                    ti.shape.push_back(static_cast<int64_t>(dim));
                                    if (cur.consume(']')) break;
                                    if (!cur.consume(',')) return false;
                                }
                            }
                        } else if (fk == "data_offsets") {
                            if (!cur.consume('[')) return false;
                            if (!cur.parse_u64(ti.begin_off) || !cur.consume(',') ||
                                !cur.parse_u64(ti.end_off) || !cur.consume(']')) {
                                return false;
                            }
                        } else {
                            if (!cur.skip_value()) return false;
                        }
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
                if (ti.end_off < ti.begin_off || ti.end_off > data_total) {
                    if (err_out) *err_out = "Tensor data_offsets out of bounds: " + key;
                    return false;
                }
                ti.data_ptr = data_base_ + static_cast<size_t>(ti.begin_off);
                tensors_.emplace(std::move(key), std::move(ti));
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
                if (err_out) *err_out = "Expected ',' or '}' in safetensors header";
                return false;
            }
        }
        return true;
    }

    void move_from(SafetensorsFile &&o) noexcept {
        path_        = std::move(o.path_);
        is_mem_view_ = o.is_mem_view_;
        base_        = o.base_;
        data_base_   = o.data_base_;
        file_size_   = o.file_size_;
        header_len_  = o.header_len_;
        tensors_     = std::move(o.tensors_);
        metadata_    = std::move(o.metadata_);
#if defined(_WIN32)
        h_file_      = o.h_file_; o.h_file_ = INVALID_HANDLE_VALUE;
        h_map_       = o.h_map_;  o.h_map_  = nullptr;
#else
        fd_          = o.fd_;     o.fd_     = -1;
#endif
        o.base_ = nullptr;
        o.data_base_ = nullptr;
        o.file_size_ = 0u;
        o.header_len_ = 0u;
        o.is_mem_view_ = false;
    }

    std::string path_;
    bool        is_mem_view_ = false;
    const uint8_t *base_     = nullptr;
    const uint8_t *data_base_= nullptr;
    size_t      file_size_   = 0u;
    uint64_t    header_len_  = 0u;
#if defined(_WIN32)
    HANDLE      h_file_ = INVALID_HANDLE_VALUE;
    HANDLE      h_map_  = nullptr;
#else
    int         fd_     = -1;
#endif
    std::unordered_map<std::string, StTensorInfo> tensors_;
    std::unordered_map<std::string, std::string>  metadata_;
};

}

#endif
