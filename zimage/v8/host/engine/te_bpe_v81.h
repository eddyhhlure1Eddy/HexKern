#ifndef TE_BPE_V81_H
#define TE_BPE_V81_H

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hf {

class V81Tokenizer {
public:
    static constexpr int32_t kPadTokenId     = 151643;
    static constexpr int32_t kImStartTokenId = 151644;
    static constexpr int32_t kImEndTokenId   = 151645;

    struct PromptBatchDedup {
        std::vector<std::string>          unique_prompts;
        std::vector<std::vector<int32_t>> unique_token_ids;
        std::vector<uint32_t>             prompt_to_unique;
        uint32_t                          dedup_saved = 0u;
        double                            bpe_ms      = 0.0;
    };

    V81Tokenizer() { init_byte_encoder(); }

    bool load_dir(const std::string &dir, std::string *err_out = nullptr) {
        const std::string sep = (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) ? "" : "/";
        return load_files(dir + sep + "vocab.json", dir + sep + "merges.txt", err_out);
    }

    bool load_files(const std::string &vocab_json_path,
                    const std::string &merges_txt_path,
                    std::string *err_out = nullptr) {
        vocab_.clear();
        merges_.clear();
        sym_to_id_.clear();
        sym_vocab_id_.clear();
        pair_merges_.clear();
        clear_piece_cache();
        loaded_ = false;
        if (!load_vocab_json(vocab_json_path, err_out)) return false;
        if (!load_merges_txt(merges_txt_path, err_out)) return false;
        build_fast_id_tables();
        specials_["<|endoftext|>"] = kPadTokenId;
        specials_["<|im_start|>"]  = kImStartTokenId;
        specials_["<|im_end|>"]    = kImEndTokenId;
        loaded_ = true;
        return true;
    }

    bool   is_loaded() const   { return loaded_; }
    size_t vocab_size() const  { return vocab_.size(); }
    size_t merge_count() const { return merges_.size(); }

    void clear_piece_cache() const {
        std::lock_guard<std::mutex> lk(cache_mu_);
        piece_cache_.clear();
        piece_hits_.store(0u, std::memory_order_relaxed);
        piece_misses_.store(0u, std::memory_order_relaxed);
    }

    uint64_t piece_cache_hits() const   { return piece_hits_.load(std::memory_order_relaxed); }
    uint64_t piece_cache_misses() const { return piece_misses_.load(std::memory_order_relaxed); }

    static std::string apply_imggen_template(const std::string &prompt) {
        return std::string("<|im_start|>user\n") + prompt + "<|im_end|>\n<|im_start|>assistant\n";
    }

    std::vector<int32_t> encode_raw(const std::string &text) const {
        std::vector<int32_t> ids;
        if (!loaded_ || text.empty()) return ids;
        ids.reserve(text.size() / 3u + 16u);

        size_t pos = 0u;
        while (pos < text.size()) {
            size_t best_pos = std::string::npos;
            int32_t best_id = -1;
            size_t best_len = 0u;
            for (const auto &kv : specials_) {
                const size_t p = text.find(kv.first, pos);
                if (p != std::string::npos && (p < best_pos || (p == best_pos && kv.first.size() > best_len))) {
                    best_pos = p;
                    best_id  = kv.second;
                    best_len = kv.first.size();
                }
            }
            const size_t chunk_end = (best_pos == std::string::npos) ? text.size() : best_pos;
            if (chunk_end > pos) {
                encode_segment(text.data() + pos, chunk_end - pos, ids);
            }
            if (best_pos != std::string::npos) {
                ids.push_back(best_id);
                pos = best_pos + best_len;
            } else {
                break;
            }
        }
        return ids;
    }

    std::vector<int32_t> encode_raw_timed(const std::string &text, double *bpe_ms_out) const {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int32_t> ids = encode_raw(text);
        if (bpe_ms_out) {
            *bpe_ms_out = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
        return ids;
    }

    std::vector<int32_t> encode_imggen_prompt(const std::string &prompt) const {
        return encode_raw(apply_imggen_template(prompt));
    }

    std::vector<int32_t> encode_imggen_prompt_timed(const std::string &prompt, double *bpe_ms_out) const {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int32_t> ids = encode_raw(apply_imggen_template(prompt));
        if (bpe_ms_out) {
            *bpe_ms_out = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
        return ids;
    }

    PromptBatchDedup encode_imggen_prompts_dedup(const std::vector<std::string> &prompts) const {
        PromptBatchDedup out{};
        const auto t0 = std::chrono::steady_clock::now();
        out.prompt_to_unique.resize(prompts.size(), 0u);
        std::unordered_map<std::string, uint32_t> seen;
        seen.reserve(prompts.size() * 2u + 4u);
        for (size_t i = 0u; i < prompts.size(); ++i) {
            auto it = seen.find(prompts[i]);
            if (it != seen.end()) {
                out.prompt_to_unique[i] = it->second;
                ++out.dedup_saved;
            } else {
                const uint32_t uid = static_cast<uint32_t>(out.unique_prompts.size());
                seen.emplace(prompts[i], uid);
                out.unique_prompts.push_back(prompts[i]);
                out.unique_token_ids.push_back(encode_imggen_prompt(prompts[i]));
                out.prompt_to_unique[i] = uid;
            }
        }
        out.bpe_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return out;
    }

private:
    static constexpr size_t kPieceCacheMaxEntries = 4096u;

    struct CpSpan {
        uint32_t cp;
        size_t   off;
        size_t   len;
    };

    struct ByteSpan {
        size_t off;
        size_t len;
    };

    struct MergeTarget {
        uint32_t rank;
        uint32_t merged_id;
    };

    struct PairKeyHash {
        size_t operator()(uint64_t k) const noexcept {
            k ^= (k >> 33);
            k *= 0xff51afd7ed558ccdULL;
            k ^= (k >> 33);
            k *= 0xc4ceb9fe1a85ec53ULL;
            k ^= (k >> 33);
            return static_cast<size_t>(k);
        }
    };

    static inline uint64_t make_pair_key(uint32_t a, uint32_t b) noexcept {
        return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    }

    static std::string utf8_from_cp(uint32_t cp) {
        std::string out;
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        return out;
    }

    static std::vector<CpSpan> decode_utf8(const char *s, size_t n) {
        std::vector<CpSpan> out;
        out.reserve(n);
        size_t i = 0u;
        while (i < n) {
            const unsigned char c0 = static_cast<unsigned char>(s[i]);
            if (c0 < 0x80u) {
                out.push_back({c0, i, 1u});
                i += 1u;
            } else if ((c0 & 0xE0u) == 0xC0u && i + 1u < n) {
                uint32_t cp = (static_cast<uint32_t>(c0 & 0x1Fu) << 6) |
                              static_cast<uint32_t>(static_cast<unsigned char>(s[i + 1u]) & 0x3Fu);
                out.push_back({cp, i, 2u});
                i += 2u;
            } else if ((c0 & 0xF0u) == 0xE0u && i + 2u < n) {
                uint32_t cp = (static_cast<uint32_t>(c0 & 0x0Fu) << 12) |
                              (static_cast<uint32_t>(static_cast<unsigned char>(s[i + 1u]) & 0x3Fu) << 6) |
                              static_cast<uint32_t>(static_cast<unsigned char>(s[i + 2u]) & 0x3Fu);
                out.push_back({cp, i, 3u});
                i += 3u;
            } else if ((c0 & 0xF8u) == 0xF0u && i + 3u < n) {
                uint32_t cp = (static_cast<uint32_t>(c0 & 0x07u) << 18) |
                              (static_cast<uint32_t>(static_cast<unsigned char>(s[i + 1u]) & 0x3Fu) << 12) |
                              (static_cast<uint32_t>(static_cast<unsigned char>(s[i + 2u]) & 0x3Fu) << 6) |
                              static_cast<uint32_t>(static_cast<unsigned char>(s[i + 3u]) & 0x3Fu);
                out.push_back({cp, i, 4u});
                i += 4u;
            } else {
                out.push_back({c0, i, 1u});
                i += 1u;
            }
        }
        return out;
    }

    static bool is_letter(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp >= 0x00C0u && cp <= 0x02AFu && cp != 0x00D7u && cp != 0x00F7u) return true;
        if (cp >= 0x0370u && cp <= 0x052Fu) return true;
        if (cp >= 0x0590u && cp <= 0x06FFu) return true;
        if (cp >= 0x3040u && cp <= 0x30FFu) return true;
        if (cp >= 0x3400u && cp <= 0x4DBFu) return true;
        if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;
        if (cp >= 0xAC00u && cp <= 0xD7AFu) return true;
        if (cp >= 0xF900u && cp <= 0xFAFFu) return true;
        if (cp >= 0x20000u && cp <= 0x2CEAFu) return true;
        return false;
    }

    static bool is_digit(uint32_t cp) {
        return (cp >= '0' && cp <= '9') || (cp >= 0xFF10u && cp <= 0xFF19u);
    }

    static bool is_newline(uint32_t cp) {
        return cp == '\n' || cp == '\r';
    }

    static bool is_whitespace(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
               cp == '\v' || cp == '\f' || cp == 0x00A0u || cp == 0x3000u;
    }

    static char ascii_lower(uint32_t cp) {
        if (cp >= 'A' && cp <= 'Z') return static_cast<char>(cp - 'A' + 'a');
        if (cp < 128u) return static_cast<char>(cp);
        return '\0';
    }

    static size_t match_contraction(const std::vector<CpSpan> &cps, size_t i) {
        if (i + 1u >= cps.size() || cps[i].cp != '\'') return 0u;
        const char c1 = ascii_lower(cps[i + 1u].cp);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2u;
        if (i + 2u < cps.size()) {
            const char c2 = ascii_lower(cps[i + 2u].cp);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3u;
        }
        return 0u;
    }

    static std::vector<ByteSpan> pre_tokenize_spans(const char *seg, size_t seg_len) {
        std::vector<ByteSpan> pieces;
        const auto cps = decode_utf8(seg, seg_len);
        const size_t n = cps.size();
        pieces.reserve(n / 2u + 4u);
        size_t i = 0u;

        auto emit = [&](size_t a, size_t b) {
            if (b <= a) return;
            const size_t start = cps[a].off;
            const size_t end   = cps[b - 1u].off + cps[b - 1u].len;
            pieces.push_back(ByteSpan{start, end - start});
        };

        while (i < n) {

            const size_t clen = match_contraction(cps, i);
            if (clen > 0u) {
                emit(i, i + clen);
                i += clen;
                continue;
            }

            const uint32_t c = cps[i].cp;

            if (is_letter(c)) {
                size_t j = i + 1u;
                while (j < n && is_letter(cps[j].cp)) ++j;
                emit(i, j);
                i = j;
                continue;
            }
            if (!is_newline(c) && !is_digit(c) && (i + 1u < n) && is_letter(cps[i + 1u].cp)) {
                size_t j = i + 2u;
                while (j < n && is_letter(cps[j].cp)) ++j;
                emit(i, j);
                i = j;
                continue;
            }

            if (is_digit(c)) {
                emit(i, i + 1u);
                ++i;
                continue;
            }

            {
                size_t p = i;
                if (c == ' ' && (i + 1u < n) && !is_whitespace(cps[i + 1u].cp) &&
                    !is_letter(cps[i + 1u].cp) && !is_digit(cps[i + 1u].cp)) {
                    p = i + 1u;
                }
                if (!is_whitespace(cps[p].cp) && !is_letter(cps[p].cp) && !is_digit(cps[p].cp)) {
                    size_t j = p + 1u;
                    while (j < n && !is_whitespace(cps[j].cp) && !is_letter(cps[j].cp) && !is_digit(cps[j].cp)) ++j;
                    while (j < n && is_newline(cps[j].cp)) ++j;
                    emit(i, j);
                    i = j;
                    continue;
                }
            }

            if (is_whitespace(c)) {
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < n && is_whitespace(cps[j].cp)) {
                    if (is_newline(cps[j].cp)) last_nl = j;
                    ++j;
                }
                if (last_nl != std::string::npos) {
                    emit(i, last_nl + 1u);
                    i = last_nl + 1u;
                } else if (j < n && (j - i) > 1u) {

                    emit(i, j - 1u);
                    i = j - 1u;
                } else {
                    emit(i, j);
                    i = j;
                }
                continue;
            }

            emit(i, i + 1u);
            ++i;
        }
        return pieces;
    }

    void init_byte_encoder() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t extra = 0u;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (256u + extra++);
            byte_to_u8_[b] = utf8_from_cp(cp);
            byte_sym_id_[b] = 0u;
        }
    }

    uint32_t intern_symbol(const std::string &sym) {
        auto it = sym_to_id_.find(sym);
        if (it != sym_to_id_.end()) return it->second;
        const uint32_t id = static_cast<uint32_t>(sym_vocab_id_.size());
        sym_to_id_.emplace(sym, id);
        auto vit = vocab_.find(sym);
        sym_vocab_id_.push_back((vit != vocab_.end()) ? vit->second : -1);
        return id;
    }

    void build_fast_id_tables() {
        sym_to_id_.reserve(vocab_.size() + merges_.size() + 512u);
        sym_vocab_id_.reserve(vocab_.size() + merges_.size() + 512u);
        for (int b = 0; b < 256; ++b) {
            byte_sym_id_[b] = intern_symbol(byte_to_u8_[b]);
        }
        pair_merges_.reserve(merges_.size() * 2u + 64u);
        for (const auto &kv : merges_) {
            const std::string &line = kv.first;
            const uint32_t rank     = kv.second;
            const size_t sp = line.find(' ');
            if (sp == std::string::npos || sp == 0u || sp + 1u >= line.size()) continue;
            const std::string a = line.substr(0u, sp);
            const std::string b = line.substr(sp + 1u);
            const uint32_t ida  = intern_symbol(a);
            const uint32_t idb  = intern_symbol(b);
            const uint32_t idab = intern_symbol(a + b);
            const uint64_t pk   = make_pair_key(ida, idb);
            auto pit = pair_merges_.find(pk);
            if (pit == pair_merges_.end() || rank < pit->second.rank) {
                pair_merges_[pk] = MergeTarget{rank, idab};
            }
        }
    }

    void encode_piece_fast(const char *pc, size_t pc_len, std::vector<int32_t> &tok_out) const {
        tok_out.clear();
        if (pc_len == 0u) return;

        uint32_t stack_syms[64];
        std::vector<uint32_t> heap_syms;
        uint32_t *syms = stack_syms;
        size_t n = pc_len;
        if (n > 64u) {
            heap_syms.resize(n);
            syms = heap_syms.data();
        }
        for (size_t i = 0u; i < n; ++i) {
            syms[i] = byte_sym_id_[static_cast<unsigned char>(pc[i])];
        }

        while (n > 1u) {
            uint32_t best_rank   = std::numeric_limits<uint32_t>::max();
            uint32_t best_merged = 0u;
            size_t   best_idx    = std::string::npos;
            for (size_t i = 0u; i + 1u < n; ++i) {
                const auto it = pair_merges_.find(make_pair_key(syms[i], syms[i + 1u]));
                if (it != pair_merges_.end() && it->second.rank < best_rank) {
                    best_rank   = it->second.rank;
                    best_merged = it->second.merged_id;
                    best_idx    = i;
                }
            }
            if (best_idx == std::string::npos) break;
            syms[best_idx] = best_merged;
            for (size_t j = best_idx + 1u; j + 1u < n; ++j) {
                syms[j] = syms[j + 1u];
            }
            --n;
        }

        tok_out.reserve(n);
        for (size_t i = 0u; i < n; ++i) {
            const int32_t vid = sym_vocab_id_[syms[i]];
            if (vid >= 0) tok_out.push_back(vid);
        }
    }

    void encode_segment(const char *seg, size_t seg_len, std::vector<int32_t> &out) const {
        const auto pieces = pre_tokenize_spans(seg, seg_len);
        std::string pc_key;
        std::vector<int32_t> local_toks;
        for (const auto &sp : pieces) {
            if (sp.len == 0u) continue;
            if (sp.len <= 128u) {
                pc_key.assign(seg + sp.off, sp.len);
                {
                    std::lock_guard<std::mutex> lk(cache_mu_);
                    const auto it = piece_cache_.find(pc_key);
                    if (it != piece_cache_.end()) {
                        out.insert(out.end(), it->second.begin(), it->second.end());
                        piece_hits_.fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                }
                piece_misses_.fetch_add(1u, std::memory_order_relaxed);
                encode_piece_fast(seg + sp.off, sp.len, local_toks);
                out.insert(out.end(), local_toks.begin(), local_toks.end());
                {
                    std::lock_guard<std::mutex> lk(cache_mu_);
                    if (piece_cache_.size() >= kPieceCacheMaxEntries) {
                        piece_cache_.clear();
                    }
                    piece_cache_.emplace(pc_key, local_toks);
                }
            } else {
                encode_piece_fast(seg + sp.off, sp.len, local_toks);
                out.insert(out.end(), local_toks.begin(), local_toks.end());
            }
        }
    }

    bool load_vocab_json(const std::string &path, std::string *err_out) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            if (err_out) *err_out = "Cannot open vocab.json: " + path;
            return false;
        }
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        size_t pos = 0u;
        const size_t len = s.size();
        auto skip_ws = [&]() {
            while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
        };
        auto parse_str = [&](std::string &out) -> bool {
            skip_ws();
            if (pos >= len || s[pos] != '"') return false;
            ++pos;
            out.clear();
            while (pos < len) {
                const char c = s[pos++];
                if (c == '"') return true;
                if (c == '\\') {
                    if (pos >= len) return false;
                    const char e = s[pos++];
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
                            for (int k = 0; k < 4; ++k) {
                                const char h = s[pos++];
                                cp <<= 4;
                                if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                                else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                                else return false;
                            }
                            out += utf8_from_cp(cp);
                            break;
                        }
                        default: out.push_back(e); break;
                    }
                } else {
                    out.push_back(c);
                }
            }
            return false;
        };

        skip_ws();
        if (pos >= len || s[pos] != '{') {
            if (err_out) *err_out = "Malformed vocab.json header";
            return false;
        }
        ++pos;
        vocab_.reserve(160000u);
        for (;;) {
            skip_ws();
            if (pos < len && s[pos] == '}') break;
            std::string key;
            if (!parse_str(key)) {
                if (err_out) *err_out = "Malformed vocab.json key";
                return false;
            }
            skip_ws();
            if (pos >= len || s[pos] != ':') return false;
            ++pos;
            skip_ws();
            int32_t val = 0;
            bool any = false;
            while (pos < len && s[pos] >= '0' && s[pos] <= '9') {
                val = val * 10 + (s[pos++] - '0');
                any = true;
            }
            if (!any) return false;
            vocab_.emplace(std::move(key), val);
            skip_ws();
            if (pos < len && s[pos] == ',') { ++pos; continue; }
            if (pos < len && s[pos] == '}') break;
            return false;
        }
        return !vocab_.empty();
    }

    bool load_merges_txt(const std::string &path, std::string *err_out) {
        std::ifstream f(path);
        if (!f) {
            if (err_out) *err_out = "Cannot open merges.txt: " + path;
            return false;
        }
        merges_.reserve(160000u);
        std::string line;
        uint32_t rank = 0u;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            merges_.emplace(std::move(line), rank++);
        }
        return !merges_.empty();
    }

    std::string                                                     byte_to_u8_[256];
    uint32_t                                                        byte_sym_id_[256];
    std::unordered_map<std::string, int32_t>                        vocab_;
    std::unordered_map<std::string, uint32_t>                       merges_;
    std::unordered_map<std::string, int32_t>                        specials_;
    std::unordered_map<std::string, uint32_t>                       sym_to_id_;
    std::vector<int32_t>                                            sym_vocab_id_;
    std::unordered_map<uint64_t, MergeTarget, PairKeyHash>          pair_merges_;
    mutable std::mutex                                              cache_mu_;
    mutable std::unordered_map<std::string, std::vector<int32_t>>   piece_cache_;
    mutable std::atomic<uint64_t>                                   piece_hits_{0u};
    mutable std::atomic<uint64_t>                                   piece_misses_{0u};
    bool                                                            loaded_ = false;
};

}

#endif
