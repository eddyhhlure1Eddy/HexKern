#ifndef HF_DAEMON_STREAM_PATCH_H
#define HF_DAEMON_STREAM_PATCH_H

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__aarch64__)
#  include <arm_neon.h>
#endif

#if !defined(_WIN32)
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

#ifndef HF_STREAM_USE_ZLIB
#  define HF_STREAM_USE_ZLIB 0
#endif

#if HF_STREAM_USE_ZLIB
#  include <zlib.h>
#endif

#include "vae_overlap_fast_stream.h"

namespace hf {
namespace stream {

enum class StreamImageFormat : uint32_t {
    PNG_MT   = 0u,
    PNG_FAST = 1u,
    PNG_RLE  = 2u,
    QOI      = 3u,
    RGB24    = 4u,
};

inline const char *wire_format_name(StreamImageFormat fmt) {
    switch (fmt) {
        case StreamImageFormat::PNG_MT:
        case StreamImageFormat::PNG_FAST:
        case StreamImageFormat::PNG_RLE:  return "png";
        case StreamImageFormat::QOI:      return "qoi";
        case StreamImageFormat::RGB24:    return "rgb24";
        default:                          return "png";
    }
}

inline const char *codec_profile_name(StreamImageFormat fmt) {
    switch (fmt) {
        case StreamImageFormat::PNG_MT:   return HF_STREAM_USE_ZLIB ? "png_zlib_mt" : "png_zerodep_lz77";
        case StreamImageFormat::PNG_FAST: return HF_STREAM_USE_ZLIB ? "png_zlib_l1" : "png_zerodep_lz77";
        case StreamImageFormat::PNG_RLE:  return HF_STREAM_USE_ZLIB ? "png_zlib_rle" : "png_zerodep_lz77";
        case StreamImageFormat::QOI:      return "qoi_lossless";
        case StreamImageFormat::RGB24:    return "rgb24_raw";
        default:                          return "png_zerodep_lz77";
    }
}

inline StreamImageFormat parse_stream_format(const std::string &s) {
    if (s == "png_mt" || s == "png") return StreamImageFormat::PNG_MT;
    if (s == "png_fast" || s == "png_st") return StreamImageFormat::PNG_FAST;
    if (s == "png_rle") return StreamImageFormat::PNG_RLE;
    if (s == "qoi") return StreamImageFormat::QOI;
    if (s == "rgb24" || s == "raw") return StreamImageFormat::RGB24;
    return StreamImageFormat::PNG_MT;
}

struct InferStreamOpts {
    bool              stream_events = false;
    StreamImageFormat format        = StreamImageFormat::PNG_MT;
    uint32_t          png_threads   = 2u;
    bool              has_prompt_b64 = false;
    std::string       prompt_b64;
};

struct JobStreamCallbacks {

    std::function<void(uint32_t seq_len, double te_ms, bool cache_hit)> on_te;

    std::function<void(uint32_t done, uint32_t total, uint32_t img_id,
                       uint32_t frames_done, uint32_t frames_total)> on_step;

    std::function<void(uint32_t img_id, double dit_done_ms)> on_image_dit_done;

    std::function<void(uint32_t image_id, uint32_t h_lat, uint32_t w_lat,
                       std::vector<float> &&latent_nchw)> on_final_latent;
    std::function<void()> on_vae_drain_ready;
    std::function<void()> on_dit_complete;
    std::function<bool(double &vae_tail_ms_out, double &vae_sum_ms_out,
                       double &vae_hidden_ms_out, uint32_t &nonfinite_out)> wait_final_vae;
    std::function<void()> on_job_abort;
};

inline bool parse_stream_kv(const std::string &k, const std::string &v,
                            InferStreamOpts &opts, bool &live_te_out) {
    if (k == "stream_events") {
        opts.stream_events = (v == "1" || v == "true");
        return true;
    }
    if (k == "stream_fmt") {
        opts.format = parse_stream_format(v);
        return true;
    }
    if (k == "stream_png_threads") {
        const unsigned long nt = std::strtoul(v.c_str(), nullptr, 10);
        opts.png_threads = static_cast<uint32_t>(std::clamp<unsigned long>(nt, 1ul, 4ul));
        return true;
    }
    if (k == "prompt_b64") {
        opts.has_prompt_b64 = true;
        opts.prompt_b64     = v;
        live_te_out         = true;
        return true;
    }
    return false;
}

inline std::string ping_capability_json_fragment() {
    std::ostringstream oss;
    oss << ",\"stream_events\":true"
        << ",\"prompt_b64\":true"
        << ",\"stream_zlib\":" << (HF_STREAM_USE_ZLIB ? "true" : "false")
        << ",\"stream_formats\":[\"png\",\"png_mt\",\"png_fast\",\"png_rle\",\"qoi\",\"rgb24\"]";
    return oss.str();
}

inline bool decode_base64_str(const std::string &in, std::string &out) {
    out.clear();
    if (in.empty()) return true;
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.reserve((in.size() * 3u) / 4u + 4u);
    uint32_t acc = 0u;
    int bits = 0;
    for (unsigned char ch : in) {
        if (ch == '=') break;
        const int8_t val = kDec[ch];
        if (val < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

inline uint32_t ieee_crc32(const uint8_t *data, size_t len, uint32_t seed = 0u) {
#if HF_STREAM_USE_ZLIB
    return static_cast<uint32_t>(::crc32(static_cast<uLong>(seed), data, static_cast<uInt>(len)));
#else
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = seed ^ 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        c = kTable[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
#endif
}

inline uint32_t adler32_fast(const uint8_t *data, size_t len) {
#if HF_STREAM_USE_ZLIB
    return static_cast<uint32_t>(::adler32(1UL, data, static_cast<uInt>(len)));
#else
    constexpr uint32_t kMod = 65521u;
    uint32_t s1 = 1u, s2 = 0u;
    size_t i = 0u;
    while (i < len) {
        const size_t blk = std::min<size_t>(len - i, 5552u);
        for (size_t j = 0u; j < blk; ++j) {
            s1 += data[i + j];
            s2 += s1;
        }
        s1 %= kMod;
        s2 %= kMod;
        i += blk;
    }
    return (s2 << 16) | s1;
#endif
}

inline uint32_t adler32_combine_fast(uint32_t adler1, uint32_t adler2, size_t len2) {
#if HF_STREAM_USE_ZLIB
    return static_cast<uint32_t>(
        ::adler32_combine(static_cast<uLong>(adler1), static_cast<uLong>(adler2),
                          static_cast<z_off_t>(len2)));
#else
    constexpr uint64_t kBase = 65521ULL;
    const uint64_t rem  = static_cast<uint64_t>(len2) % kBase;
    uint64_t sum1 = static_cast<uint64_t>(adler1 & 0xFFFFu);
    uint64_t sum2 = (rem * sum1) % kBase;
    sum1 = (sum1 + static_cast<uint64_t>(adler2 & 0xFFFFu) + kBase - 1ULL) % kBase;
    sum2 = (sum2 + static_cast<uint64_t>((adler1 >> 16) & 0xFFFFu) +
            static_cast<uint64_t>((adler2 >> 16) & 0xFFFFu) + kBase - rem) % kBase;
    return static_cast<uint32_t>((sum2 << 16) | sum1);
#endif
}

inline void append_be32(std::vector<uint8_t> &dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >>  8) & 0xFFu));
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
}

struct RgbConvertStats {
    uint32_t nonfinite_count = 0u;
    float    vmin            = 0.0f;
    float    vmax            = 1.0f;
    double   convert_ms      = 0.0;
};

inline bool chw_f32_to_rgb24(const float *rgb_chw, uint32_t w, uint32_t h,
                             std::vector<uint8_t> &rgb24_out,
                             RgbConvertStats *stats_out = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
    const size_t total = 3u * plane;
    if (!rgb_chw || plane == 0u) return false;

    bool has_finite = false;
    float vmin = 0.0f;
    float vmax = 0.0f;
    uint32_t nonfin = 0u;

    for (size_t i = 0u; i < total; ++i) {
        const float v = rgb_chw[i];
        if (!std::isfinite(v)) {
            ++nonfin;
            continue;
        }
        if (!has_finite) {
            vmin = vmax = v;
            has_finite = true;
        } else {
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
    }
    if (!has_finite) {
        vmin = 0.0f;
        vmax = 1.0f;
    }

    const int mode = (vmax > 2.0f) ? 1 : 0;
    rgb24_out.resize(total);
    uint8_t *dst = rgb24_out.data();
    const float *pr = rgb_chw;
    const float *pg = rgb_chw + plane;
    const float *pb = rgb_chw + 2u * plane;

    auto cvt_scalar = [mode](float x) -> uint8_t {
        float c = x;
        if (std::isnan(c)) c = 0.0f;
        else if (std::isinf(c)) c = (c > 0.0f) ? 1.0f : 0.0f;
        float fv = 0.0f;
        if (mode == 0) {
            fv = std::floor((c * 0.5f + 0.5f) * 255.0f + 0.5f);
        } else if (mode == 1) {
            fv = std::floor(c + 0.5f);
        } else {
            fv = std::floor(c * 255.0f + 0.5f);
        }
        if (fv <= 0.0f) return 0u;
        if (fv >= 255.0f) return 255u;
        return static_cast<uint8_t>(fv);
    };

    size_t i = 0u;
#if defined(__aarch64__)
    if (nonfin == 0u) {
        const float32x4_t v_half = vdupq_n_f32(0.5f);
        const float32x4_t v_255  = vdupq_n_f32(255.0f);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        auto map4 = [&](float32x4_t x) -> uint16x4_t {
            float32x4_t fv;
            if (mode == 0) {
                float32x4_t t = vmlaq_f32(v_half, x, v_half);
                fv = vrndmq_f32(vmlaq_f32(v_half, t, v_255));
            } else if (mode == 1) {
                fv = vrndmq_f32(vaddq_f32(x, v_half));
            } else {
                fv = vrndmq_f32(vmlaq_f32(v_half, x, v_255));
            }
            fv = vminq_f32(v_255, vmaxq_f32(v_zero, fv));
            return vqmovun_s32(vcvtq_s32_f32(fv));
        };
        for (; i + 8u <= plane; i += 8u) {
            uint16x8_t r16 = vcombine_u16(map4(vld1q_f32(pr + i)), map4(vld1q_f32(pr + i + 4u)));
            uint16x8_t g16 = vcombine_u16(map4(vld1q_f32(pg + i)), map4(vld1q_f32(pg + i + 4u)));
            uint16x8_t b16 = vcombine_u16(map4(vld1q_f32(pb + i)), map4(vld1q_f32(pb + i + 4u)));
            uint8x8x3_t rgb;
            rgb.val[0] = vqmovn_u16(r16);
            rgb.val[1] = vqmovn_u16(g16);
            rgb.val[2] = vqmovn_u16(b16);
            vst3_u8(dst + 3u * i, rgb);
        }
    }
#endif
    for (; i < plane; ++i) {
        dst[3u * i + 0u] = cvt_scalar(pr[i]);
        dst[3u * i + 1u] = cvt_scalar(pg[i]);
        dst[3u * i + 2u] = cvt_scalar(pb[i]);
    }

    if (stats_out) {
        stats_out->nonfinite_count = nonfin;
        stats_out->vmin            = vmin;
        stats_out->vmax            = vmax;
        stats_out->convert_ms      = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

inline bool encode_rgb24_to_qoi(const uint8_t *rgb24, uint32_t w, uint32_t h,
                                std::vector<uint8_t> &out) {
    if (!rgb24 || w == 0u || h == 0u) return false;
    const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h);
    out.clear();
    out.reserve(npix * 2u + 32u);

    out.push_back('q'); out.push_back('o'); out.push_back('i'); out.push_back('f');
    append_be32(out, w);
    append_be32(out, h);
    out.push_back(3u);
    out.push_back(0u);

    struct Px { uint8_t r, g, b, a; };
    std::array<Px, 64> index{};
    Px prev{0u, 0u, 0u, 255u};
    uint32_t run = 0u;

    for (size_t p = 0u; p < npix; ++p) {
        const Px cur{rgb24[3u * p + 0u], rgb24[3u * p + 1u], rgb24[3u * p + 2u], 255u};
        if (cur.r == prev.r && cur.g == prev.g && cur.b == prev.b) {
            ++run;
            if (run == 62u || p + 1u == npix) {
                out.push_back(static_cast<uint8_t>(0xC0u | (run - 1u)));
                run = 0u;
            }
            continue;
        }
        if (run > 0u) {
            out.push_back(static_cast<uint8_t>(0xC0u | (run - 1u)));
            run = 0u;
        }
        const uint32_t hidx = (static_cast<uint32_t>(cur.r) * 3u +
                               static_cast<uint32_t>(cur.g) * 5u +
                               static_cast<uint32_t>(cur.b) * 7u +
                               255u * 11u) & 63u;
        const Px &slot = index[hidx];
        if (slot.r == cur.r && slot.g == cur.g && slot.b == cur.b && slot.a == 255u) {
            out.push_back(static_cast<uint8_t>(hidx));
        } else {
            index[hidx] = cur;
            const int8_t vr = static_cast<int8_t>(cur.r - prev.r);
            const int8_t vg = static_cast<int8_t>(cur.g - prev.g);
            const int8_t vb = static_cast<int8_t>(cur.b - prev.b);
            const int8_t vg_r = static_cast<int8_t>(vr - vg);
            const int8_t vg_b = static_cast<int8_t>(vb - vg);
            if (vr > -3 && vr < 2 && vg > -3 && vg < 2 && vb > -3 && vb < 2) {
                out.push_back(static_cast<uint8_t>(
                    0x40u | ((vr + 2) << 4) | ((vg + 2) << 2) | (vb + 2)));
            } else if (vg_r > -9 && vg_r < 8 && vg > -33 && vg < 32 && vg_b > -9 && vg_b < 8) {
                out.push_back(static_cast<uint8_t>(0x80u | (vg + 32)));
                out.push_back(static_cast<uint8_t>(((vg_r + 8) << 4) | (vg_b + 8)));
            } else {
                out.push_back(0xFEu);
                out.push_back(cur.r);
                out.push_back(cur.g);
                out.push_back(cur.b);
            }
        }
        prev = cur;
    }

    for (int i = 0; i < 7; ++i) out.push_back(0x00u);
    out.push_back(0x01u);
    return true;
}

namespace png_detail {

inline void apply_sub_filter_rows(const uint8_t *rgb24, uint32_t w,
                                  uint32_t y_begin, uint32_t y_end,
                                  uint8_t *filtered_out) {
    const size_t row_bytes = static_cast<size_t>(w) * 3u;
    const size_t stride    = row_bytes + 1u;
    for (uint32_t y = y_begin; y < y_end; ++y) {
        const uint8_t *src = rgb24 + static_cast<size_t>(y) * row_bytes;
        uint8_t *dst = filtered_out + static_cast<size_t>(y - y_begin) * stride;
        dst[0] = 1u;
        if (row_bytes >= 3u) {
            dst[1] = src[0];
            dst[2] = src[1];
            dst[3] = src[2];
            size_t x = 3u;
#if defined(__aarch64__)
            for (; x + 16u <= row_bytes; x += 16u) {
                uint8x16_t cur  = vld1q_u8(src + x);
                uint8x16_t left = vld1q_u8(src + x - 3u);
                vst1q_u8(dst + 1u + x, vsubq_u8(cur, left));
            }
#endif
            for (; x < row_bytes; ++x) {
                dst[1u + x] = static_cast<uint8_t>(src[x] - src[x - 3u]);
            }
        }
    }
}

inline void append_png_chunk(std::vector<uint8_t> &png, const char type4[4],
                             const uint8_t *payload, size_t len) {
    append_be32(png, static_cast<uint32_t>(len));
    const size_t type_pos = png.size();
    png.insert(png.end(), type4, type4 + 4u);
    if (len > 0u && payload) {
        png.insert(png.end(), payload, payload + len);
    }
    const uint32_t crc = ieee_crc32(png.data() + type_pos, 4u + len, 0u);
    append_be32(png, crc);
}

inline void write_png_header_and_idat(uint32_t w, uint32_t h,
                                      const uint8_t *zlib_stream, size_t zlib_len,
                                      std::vector<uint8_t> &png_out) {
    static constexpr uint8_t kSig[8] = {137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u};
    png_out.clear();
    png_out.reserve(zlib_len + 64u);
    png_out.insert(png_out.end(), kSig, kSig + 8u);

    uint8_t ihdr[13] = {};
    ihdr[0] = static_cast<uint8_t>((w >> 24) & 0xFFu);
    ihdr[1] = static_cast<uint8_t>((w >> 16) & 0xFFu);
    ihdr[2] = static_cast<uint8_t>((w >>  8) & 0xFFu);
    ihdr[3] = static_cast<uint8_t>(w & 0xFFu);
    ihdr[4] = static_cast<uint8_t>((h >> 24) & 0xFFu);
    ihdr[5] = static_cast<uint8_t>((h >> 16) & 0xFFu);
    ihdr[6] = static_cast<uint8_t>((h >>  8) & 0xFFu);
    ihdr[7] = static_cast<uint8_t>(h & 0xFFu);
    ihdr[8] = 8u;
    ihdr[9] = 2u;
    ihdr[10] = 0u; ihdr[11] = 0u; ihdr[12] = 0u;
    append_png_chunk(png_out, "IHDR", ihdr, 13u);
    append_png_chunk(png_out, "IDAT", zlib_stream, zlib_len);
    append_png_chunk(png_out, "IEND", nullptr, 0u);
}

struct BitWriter {
    std::vector<uint8_t> &buf;
    uint64_t bitbuf = 0ULL;
    int      bitcnt = 0;

    explicit BitWriter(std::vector<uint8_t> &b) : buf(b) {}

    inline void put_bits(uint32_t val, int n) {
        bitbuf |= (static_cast<uint64_t>(val) << bitcnt);
        bitcnt += n;
        while (bitcnt >= 8) {
            buf.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
            bitbuf >>= 8;
            bitcnt -= 8;
        }
    }

    inline void put_bits_rev(uint32_t val, int n) {
        uint32_t rev = 0u;
        for (int i = 0; i < n; ++i) {
            rev = (rev << 1) | ((val >> i) & 1u);
        }
        put_bits(rev, n);
    }

    inline void emit_fixed_litlen(uint32_t sym) {
        if (sym <= 143u) {
            put_bits_rev(0x30u + sym, 8);
        } else if (sym <= 255u) {
            put_bits_rev(0x190u + (sym - 144u), 9);
        } else if (sym <= 279u) {
            put_bits_rev(sym - 256u, 7);
        } else {
            put_bits_rev(0xC0u + (sym - 280u), 8);
        }
    }

    inline void flush_byte() {
        if (bitcnt > 0) {
            buf.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
            bitbuf = 0ULL;
            bitcnt = 0;
        }
    }
};

inline void deflate_fixed_lz77_raw(const uint8_t *src, size_t len, bool is_final,
                                   std::vector<uint8_t> &out) {
    static constexpr uint16_t kLenBase[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
        35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static constexpr uint8_t kLenExtra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,
        3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static constexpr uint16_t kDistBase[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
        257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static constexpr uint8_t kDistExtra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,
        7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };

    BitWriter bw(out);

    bw.put_bits(is_final ? 1u : 0u, 1);
    bw.put_bits(1u, 2);

    constexpr size_t kHashBits = 14u;
    constexpr size_t kHashSize = 1u << kHashBits;
    std::vector<int32_t> head(kHashSize, -1);

    size_t pos = 0u;
    while (pos < len) {
        size_t best_len = 0u;
        size_t best_dist = 0u;
        if (pos + 3u < len) {
            const uint32_t v = static_cast<uint32_t>(src[pos]) |
                               (static_cast<uint32_t>(src[pos + 1u]) << 8) |
                               (static_cast<uint32_t>(src[pos + 2u]) << 16);
            const uint32_t h = ((v * 2654435761u) >> (32u - kHashBits)) & (kHashSize - 1u);
            const int32_t prev = head[h];
            head[h] = static_cast<int32_t>(pos);
            if (prev >= 0) {
                const size_t dist = pos - static_cast<size_t>(prev);
                if (dist > 0u && dist <= 32768u &&
                    src[prev] == src[pos] && src[prev + 1] == src[pos + 1u] &&
                    src[prev + 2] == src[pos + 2u]) {
                    size_t ml = 3u;
                    const size_t lim = std::min<size_t>(258u, len - pos);
                    while (ml < lim && src[static_cast<size_t>(prev) + ml] == src[pos + ml]) {
                        ++ml;
                    }
                    best_len = ml;
                    best_dist = dist;
                }
            }
        }
        if (best_len >= 4u) {
            uint32_t lc = 0u;
            while (lc + 1u < 29u && kLenBase[lc + 1u] <= best_len) ++lc;
            bw.emit_fixed_litlen(257u + lc);
            if (kLenExtra[lc] > 0u) {
                bw.put_bits(static_cast<uint32_t>(best_len - kLenBase[lc]), kLenExtra[lc]);
            }
            uint32_t dc = 0u;
            while (dc + 1u < 30u && kDistBase[dc + 1u] <= best_dist) ++dc;
            bw.put_bits_rev(dc, 5);
            if (kDistExtra[dc] > 0u) {
                bw.put_bits(static_cast<uint32_t>(best_dist - kDistBase[dc]), kDistExtra[dc]);
            }
            pos += best_len;
        } else {
            bw.emit_fixed_litlen(src[pos]);
            ++pos;
        }
    }
    bw.emit_fixed_litlen(256u);
    if (!is_final) {

        bw.put_bits(0u, 1);
        bw.put_bits(0u, 2);
        bw.flush_byte();
        out.push_back(0x00u); out.push_back(0x00u);
        out.push_back(0xFFu); out.push_back(0xFFu);
    } else {
        bw.flush_byte();
    }
}

#if HF_STREAM_USE_ZLIB
inline bool deflate_band_zlib(const uint8_t *src, size_t len, int level, int strategy,
                              bool is_final, std::vector<uint8_t> &raw_out, uint32_t &adler_out) {
    adler_out = static_cast<uint32_t>(::adler32(1UL, src, static_cast<uInt>(len)));
    z_stream zs{};
    if (::deflateInit2(&zs, level, Z_DEFLATED, -15, 8, strategy) != Z_OK) return false;
    const size_t bound = static_cast<size_t>(::deflateBound(&zs, static_cast<uLong>(len))) + 32u;
    raw_out.resize(bound);
    zs.next_in   = const_cast<Bytef *>(src);
    zs.avail_in  = static_cast<uInt>(len);
    zs.next_out  = raw_out.data();
    zs.avail_out = static_cast<uInt>(raw_out.size());
    const int flush = is_final ? Z_FINISH : Z_SYNC_FLUSH;
    const int rc = ::deflate(&zs, flush);
    const size_t produced = static_cast<size_t>(zs.total_out);
    ::deflateEnd(&zs);
    if (is_final ? (rc != Z_STREAM_END) : (rc != Z_OK)) return false;
    raw_out.resize(produced);
    return true;
}
#endif

}

inline bool encode_rgb24_to_png(const uint8_t *rgb24, uint32_t w, uint32_t h,
                                StreamImageFormat fmt, uint32_t num_threads,
                                std::vector<uint8_t> &png_out) {
    if (!rgb24 || w == 0u || h == 0u) return false;
    const size_t stride = static_cast<size_t>(w) * 3u + 1u;
    const bool allow_mt = (fmt == StreamImageFormat::PNG_MT || fmt == StreamImageFormat::PNG_RLE) &&
                          (h >= 128u);
    const uint32_t eff_t = allow_mt ? std::clamp<uint32_t>(num_threads, 1u, 4u) : 1u;

    auto compress_band = [&](const uint8_t *filt, size_t blen, bool is_last,
                             std::vector<uint8_t> &raw_out, uint32_t &adl_out) -> bool {
#if HF_STREAM_USE_ZLIB
        const int strategy = (fmt == StreamImageFormat::PNG_RLE) ? Z_RLE : Z_DEFAULT_STRATEGY;
        return png_detail::deflate_band_zlib(filt, blen, 1, strategy, is_last, raw_out, adl_out);
#else
        raw_out.clear();
        raw_out.reserve(blen + 32u);
        png_detail::deflate_fixed_lz77_raw(filt, blen, is_last, raw_out);
        adl_out = adler32_fast(filt, blen);
        return true;
#endif
    };

    if (eff_t == 1u) {
        std::vector<uint8_t> filtered(static_cast<size_t>(h) * stride);
        png_detail::apply_sub_filter_rows(rgb24, w, 0u, h, filtered.data());

        std::vector<uint8_t> raw;
        uint32_t adl = 1u;
        if (!compress_band(filtered.data(), filtered.size(), true, raw, adl)) return false;

        std::vector<uint8_t> zbuf;
        zbuf.reserve(raw.size() + 8u);
        zbuf.push_back(0x78u);
        zbuf.push_back(0x01u);
        zbuf.insert(zbuf.end(), raw.begin(), raw.end());
        append_be32(zbuf, adl);
        png_detail::write_png_header_and_idat(w, h, zbuf.data(), zbuf.size(), png_out);
        return true;
    }

    std::vector<std::vector<uint8_t>> band_raw(eff_t);
    std::vector<uint32_t> band_adler(eff_t, 1u);
    std::vector<size_t> band_uncomp(eff_t, 0u);
    std::vector<uint8_t> band_ok(eff_t, 0u);

    auto run_band = [&](uint32_t t) {
        const uint32_t y0 = (h * t) / eff_t;
        const uint32_t y1 = (h * (t + 1u)) / eff_t;
        const size_t blen = static_cast<size_t>(y1 - y0) * stride;
        band_uncomp[t] = blen;
        std::vector<uint8_t> filt(blen);
        png_detail::apply_sub_filter_rows(rgb24, w, y0, y1, filt.data());
        const bool is_last = (t + 1u == eff_t);
        if (compress_band(filt.data(), blen, is_last, band_raw[t], band_adler[t])) {
            band_ok[t] = 1u;
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(eff_t - 1u);
    for (uint32_t t = 1u; t < eff_t; ++t) workers.emplace_back(run_band, t);
    run_band(0u);
    for (auto &th : workers) {
        if (th.joinable()) th.join();
    }

    size_t total_raw = 0u;
    for (uint32_t t = 0u; t < eff_t; ++t) {
        if (!band_ok[t]) return false;
        total_raw += band_raw[t].size();
    }

    std::vector<uint8_t> zbuf;
    zbuf.reserve(total_raw + 16u);
    zbuf.push_back(0x78u);
    zbuf.push_back(0x01u);
    uint32_t combined_adler = band_adler[0];
    for (uint32_t t = 0u; t < eff_t; ++t) {
        zbuf.insert(zbuf.end(), band_raw[t].begin(), band_raw[t].end());
        if (t > 0u) {
            combined_adler = adler32_combine_fast(combined_adler, band_adler[t], band_uncomp[t]);
        }
    }
    append_be32(zbuf, combined_adler);
    png_detail::write_png_header_and_idat(w, h, zbuf.data(), zbuf.size(), png_out);
    return true;
}

inline bool encode_rgb24(const uint8_t *rgb24, uint32_t w, uint32_t h,
                         StreamImageFormat fmt, uint32_t png_threads,
                         std::vector<uint8_t> &out) {
    switch (fmt) {
        case StreamImageFormat::PNG_MT:
        case StreamImageFormat::PNG_FAST:
        case StreamImageFormat::PNG_RLE:
            return encode_rgb24_to_png(rgb24, w, h, fmt, png_threads, out);
        case StreamImageFormat::QOI:
            return encode_rgb24_to_qoi(rgb24, w, h, out);
        case StreamImageFormat::RGB24:
            out.assign(rgb24, rgb24 + static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
            return true;
        default:
            return false;
    }
}

#if !defined(_WIN32)
class CtrlStreamWriter {
public:
    explicit CtrlStreamWriter(int fd)
        : fd_(fd), t0_(std::chrono::steady_clock::now()) {
        if (fd_ >= 0) {
            int one = 1;
            (void)::setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            int sndbuf = 2 * 1024 * 1024;
            (void)::setsockopt(fd_, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
        }
    }

    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0_).count();
    }

    bool ok() const { return ok_.load(std::memory_order_acquire); }
    std::mutex &write_mutex() { return mu_; }

    bool send_json_line(const std::string &json_no_nl) {
        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ < 0 || !ok_.load(std::memory_order_relaxed)) return false;
        std::string line = json_no_nl;
        line.push_back('\n');
        return send_all_locked(line.data(), line.size());
    }

    bool send_te_event(uint32_t job_id, uint32_t seq_len, double te_ms, bool cache_hit) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "{\"event\":\"te\",\"job_id\":" << job_id
            << ",\"seq_len\":" << seq_len
            << ",\"te_ms\":" << te_ms
            << ",\"cache_hit\":" << (cache_hit ? "true" : "false")
            << ",\"t_ms\":" << elapsed_ms() << "}";
        return send_json_line(oss.str());
    }

    bool send_step_event(uint32_t job_id, uint32_t done, uint32_t total,
                         uint32_t img_id, uint32_t frames_done, uint32_t frames_total) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "{\"event\":\"step\",\"job_id\":" << job_id
            << ",\"done\":" << done
            << ",\"total\":" << total
            << ",\"img\":" << img_id
            << ",\"frames_done\":" << frames_done
            << ",\"frames_total\":" << frames_total
            << ",\"t_ms\":" << elapsed_ms() << "}";
        return send_json_line(oss.str());
    }

    bool send_error_event(uint32_t job_id, const std::string &err_msg) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "{\"event\":\"error\",\"ok\":false,\"job_id\":" << job_id
            << ",\"error\":\"" << escape_json_str(err_msg) << "\""
            << ",\"t_ms\":" << elapsed_ms() << "}";
        return send_json_line(oss.str());
    }

    bool send_image_frame(uint32_t job_id, uint32_t index, uint32_t seed,
                          uint32_t width, uint32_t height,
                          const char *fmt_name, const char *codec_profile,
                          const uint8_t *payload, size_t len, uint32_t crc32_val,
                          double vae_ms, double encode_ms,
                          double *send_ms_out = nullptr, double *t_sent_ms_out = nullptr) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "{\"event\":\"image\",\"job_id\":" << job_id
            << ",\"index\":" << index
            << ",\"seed\":" << seed
            << ",\"width\":" << width
            << ",\"height\":" << height
            << ",\"format\":\"" << fmt_name << "\""
            << ",\"codec\":\"" << codec_profile << "\""
            << ",\"bytes\":" << len
            << ",\"crc32\":" << crc32_val
            << ",\"vae_ms\":" << vae_ms
            << ",\"encode_ms\":" << encode_ms
            << ",\"t_ms\":" << elapsed_ms() << "}\n";
        const std::string hdr = oss.str();

        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ < 0 || !ok_.load(std::memory_order_relaxed)) return false;
        const auto ts0 = std::chrono::steady_clock::now();
        const bool sent_ok = hf::v7_tail::send_iov_all(fd_, hdr.data(), hdr.size(), payload, len);
        if (!sent_ok) ok_.store(false, std::memory_order_release);
        const double sms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ts0).count();
        if (send_ms_out) *send_ms_out = sms;
        if (t_sent_ms_out) *t_sent_ms_out = elapsed_ms();
        return sent_ok;
    }

    static std::string escape_json_str(const std::string &s) {
        std::string out;
        out.reserve(s.size() + 8u);
        for (char c : s) {
            if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (static_cast<unsigned char>(c) >= 0x20u) out.push_back(c);
        }
        return out;
    }

private:
    bool send_all_locked(const void *buf, size_t len) {
        const uint8_t *p = static_cast<const uint8_t *>(buf);
        size_t sent = 0u;
        while (sent < len) {
            const ssize_t n = ::send(fd_, p + sent, len - sent, MSG_NOSIGNAL);
            if (n <= 0) {
                ok_.store(false, std::memory_order_release);
                return false;
            }
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    int                                   fd_ = -1;
    std::chrono::steady_clock::time_point t0_;
    std::mutex                            mu_;
    std::atomic<bool>                     ok_{true};
};

struct StreamPipelineStats {
    uint32_t images_sent     = 0u;
    uint32_t nonfinite_count = 0u;
    uint64_t total_bytes     = 0u;
    double   encode_sum_ms   = 0.0;
    double   send_sum_ms     = 0.0;
    double   first_image_ms  = 0.0;
    double   tail_wait_ms    = 0.0;
    bool     all_ok          = true;
};

class AsyncStreamImagePipeline {
public:
    AsyncStreamImagePipeline(CtrlStreamWriter &writer, uint32_t job_id, uint32_t base_seed,
                             uint32_t width, uint32_t height, const InferStreamOpts &opts)
        : writer_(writer),
          job_id_(job_id),
          base_seed_(base_seed),
          width_(width),
          height_(height),
          opts_(opts) {
        worker_ = std::thread([this]() { run_loop(); });
    }

    ~AsyncStreamImagePipeline() { abort_and_join(); }

    AsyncStreamImagePipeline(const AsyncStreamImagePipeline &) = delete;
    AsyncStreamImagePipeline &operator=(const AsyncStreamImagePipeline &) = delete;

    static hf::v7_tail::PersistentFastPngPool &shared_png_pool() {
        static hf::v7_tail::PersistentFastPngPool pool(4u);
        return pool;
    }

    static hf::v7_tail::FastStreamCodec map_fast_codec(StreamImageFormat fmt) {
        switch (fmt) {
            case StreamImageFormat::PNG_RLE:  return hf::v7_tail::FastStreamCodec::PNG_RLE_MT;
            case StreamImageFormat::PNG_MT:
            case StreamImageFormat::PNG_FAST: return hf::v7_tail::FastStreamCodec::PNG_L1_MT;
            case StreamImageFormat::QOI:      return hf::v7_tail::FastStreamCodec::QOI_FAST;
            case StreamImageFormat::RGB24:    return hf::v7_tail::FastStreamCodec::RGB24_RAW;
            default:                          return hf::v7_tail::FastStreamCodec::PNG_RLE_MT;
        }
    }

    void enqueue(uint32_t image_id, double vae_ms, std::vector<float> &&rgb_chw) {
        Item it{};
        it.image_id = image_id;
        it.vae_ms   = vae_ms;
        it.is_u8    = false;
        it.rgb_chw  = std::move(rgb_chw);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (aborted_ || closed_) return;
            ++in_flight_;
            q_.push_back(std::move(it));
        }
        cv_in_.notify_one();
    }

    void enqueue_u8(uint32_t image_id, double vae_ms, std::vector<uint8_t> &&rgb_chw_u8) {
        Item it{};
        it.image_id   = image_id;
        it.vae_ms     = vae_ms;
        it.is_u8      = true;
        it.rgb_chw_u8 = std::move(rgb_chw_u8);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (aborted_ || closed_) return;
            ++in_flight_;
            q_.push_back(std::move(it));
        }
        cv_in_.notify_one();
    }

    void finish_and_stats(StreamPipelineStats &stats_out) {
        const auto tw0 = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_in_.notify_all();
        if (worker_.joinable()) worker_.join();
        const double tw_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tw0).count();
        stats_out = stats_;
        stats_out.tail_wait_ms = tw_ms;
    }

    void abort_and_join() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            aborted_ = true;
            closed_  = true;
            q_.clear();
        }
        cv_in_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

private:
    struct Item {
        uint32_t             image_id = 0u;
        double               vae_ms   = 0.0;
        bool                 is_u8    = false;
        std::vector<float>   rgb_chw;
        std::vector<uint8_t> rgb_chw_u8;
    };

    void run_loop() {
        std::vector<uint8_t> rgb24;
        std::vector<uint8_t> encoded;
        const auto fast_codec = map_fast_codec(opts_.format);
        for (;;) {
            Item it{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_in_.wait(lk, [&]() { return aborted_ || closed_ || !q_.empty(); });
                if (aborted_ || (closed_ && q_.empty())) return;
                it = std::move(q_.front());
                q_.pop_front();
            }

            const auto te0 = std::chrono::steady_clock::now();
            uint32_t nf_cnt = 0u;
            bool ok = true;
            if (it.is_u8) {
                hf::v7_tail::chw_u8_to_hwc_rgb24_fast(it.rgb_chw_u8.data(), width_, height_, rgb24);
                { std::vector<uint8_t>().swap(it.rgb_chw_u8); }
            } else {
                ok = hf::v7_tail::chw_f32_to_hwc_rgb24_fast(it.rgb_chw.data(), width_, height_, rgb24, &nf_cnt);

                { std::vector<float>().swap(it.rgb_chw); }
            }
            if (ok) {
                ok = shared_png_pool().encode(rgb24.data(), width_, height_, fast_codec, encoded);
            }
            const double enc_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - te0).count();

            uint32_t crc = 0u;
            if (ok) {
                crc = hf::v7_tail::fast_crc32(encoded.data(), encoded.size(), 0u);
            }

            double send_ms = 0.0;
            double t_sent_ms = 0.0;
            if (ok) {
                ok = writer_.send_image_frame(
                    job_id_, it.image_id, base_seed_ + it.image_id,
                    width_, height_,
                    wire_format_name(opts_.format), hf::v7_tail::fast_codec_profile_name(fast_codec),
                    encoded.data(), encoded.size(), crc,
                    it.vae_ms, enc_ms, &send_ms, &t_sent_ms);
            }

            stats_.nonfinite_count += nf_cnt;
            stats_.encode_sum_ms   += enc_ms;
            stats_.send_sum_ms     += send_ms;
            if (ok) {
                ++stats_.images_sent;
                stats_.total_bytes += static_cast<uint64_t>(encoded.size());
                if (stats_.first_image_ms <= 0.0) {
                    stats_.first_image_ms = t_sent_ms;
                }
            } else {
                stats_.all_ok = false;
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                if (in_flight_ > 0u) --in_flight_;
            }
        }
    }

    CtrlStreamWriter       &writer_;
    uint32_t                job_id_    = 0u;
    uint32_t                base_seed_ = 0u;
    uint32_t                width_     = 0u;
    uint32_t                height_    = 0u;
    InferStreamOpts         opts_{};
    std::mutex              mu_;
    std::condition_variable cv_in_;
    std::deque<Item>        q_;
    uint32_t                in_flight_ = 0u;
    bool                    closed_    = false;
    bool                    aborted_   = false;
    StreamPipelineStats     stats_{};
    std::thread             worker_;
};

inline std::string wrap_outcome_json_as_done_event(const std::string &legacy_outcome_json,
                                                   const InferStreamOpts &opts,
                                                   const StreamPipelineStats &st) {
    if (legacy_outcome_json.size() < 2u || legacy_outcome_json.front() != '{' ||
        legacy_outcome_json.back() != '}') {
        return "{\"event\":\"done\",\"ok\":false,\"error\":\"malformed_outcome_json\"}";
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "{\"event\":\"done\","
        << legacy_outcome_json.substr(1u, legacy_outcome_json.size() - 2u)
        << ",\"stream_events\":true"
        << ",\"stream_format\":\"" << wire_format_name(opts.format) << "\""
        << ",\"stream_codec\":\"" << codec_profile_name(opts.format) << "\""
        << ",\"stream_images_sent\":" << st.images_sent
        << ",\"stream_bytes_total\":" << st.total_bytes
        << ",\"stream_encode_sum_ms\":" << st.encode_sum_ms
        << ",\"stream_send_sum_ms\":" << st.send_sum_ms
        << ",\"stream_first_image_ms\":" << st.first_image_ms
        << ",\"stream_tail_ms\":" << st.tail_wait_ms
        << ",\"stream_nonfinite_count\":" << st.nonfinite_count
        << ",\"stream_all_ok\":" << (st.all_ok ? "true" : "false")
        << "}";
    return oss.str();
}
#endif

}
}

#endif
