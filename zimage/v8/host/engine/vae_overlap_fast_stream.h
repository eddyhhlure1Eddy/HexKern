#ifndef HF_V7_VAE_OVERLAP_FAST_STREAM_H
#define HF_V7_VAE_OVERLAP_FAST_STREAM_H

#include "hf_cpu_affinity_v5p2.h"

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
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#  include <arm_neon.h>
#endif

#if !defined(_WIN32)
#  include <errno.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <sys/socket.h>
#  include <sys/uio.h>
#  include <unistd.h>
#endif

#ifndef HF_STREAM_USE_ZLIB
#  define HF_STREAM_USE_ZLIB 0
#endif

#if HF_STREAM_USE_ZLIB
#  include <zlib.h>
#endif

namespace hf {
namespace v7_tail {

enum class V7VaeOverlapMode : uint32_t {
    FOUR_PHONE_FAST = 0u,
    HYBRID_R0_DRAIN = 1u,
    R0_LOCAL        = 2u,
};

inline bool vae_dit_overlap_enabled() {
    const char *ev = std::getenv("HF_VAE_DIT_OVERLAP");
    return (ev && (ev[0] == '1' || ev[0] == 't' || ev[0] == 'T'));
}

enum class V7VaeSchedule : uint32_t {
    DRAIN     = 0u,
    IMMEDIATE = 1u,
    TAIL      = 2u,
};

enum class V7VaeDrainTrigger : uint32_t {
    R0_DONE = 0u,
    R1_DONE = 1u,
    R2_DONE = 2u,
};

inline std::atomic<int> &v7_vae_schedule_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}
inline void set_v7_vae_schedule_override(int mode) {
    v7_vae_schedule_override_slot().store(mode, std::memory_order_release);
}
inline int get_v7_vae_schedule_override() {
    return v7_vae_schedule_override_slot().load(std::memory_order_acquire);
}

inline V7VaeSchedule parse_v7_vae_schedule_env() {
    const int ov = get_v7_vae_schedule_override();
    if (ov == 0) return V7VaeSchedule::DRAIN;
    if (ov == 1) return V7VaeSchedule::IMMEDIATE;
    if (ov == 2) return V7VaeSchedule::TAIL;
    const char *ev = std::getenv("HF_V7_VAE_SCHEDULE");
    if (!ev || ev[0] == '\0') {
        return vae_dit_overlap_enabled() ? V7VaeSchedule::IMMEDIATE : V7VaeSchedule::DRAIN;
    }
    if (std::strcmp(ev, "immediate") == 0 || std::strcmp(ev, "imm") == 0 || std::strcmp(ev, "p3") == 0) {
        return V7VaeSchedule::IMMEDIATE;
    }
    if (std::strcmp(ev, "tail") == 0 || std::strcmp(ev, "after_dit") == 0) {
        return V7VaeSchedule::TAIL;
    }
    return V7VaeSchedule::DRAIN;
}

inline const char *v7_vae_schedule_name(V7VaeSchedule s) {
    switch (s) {
        case V7VaeSchedule::DRAIN:     return "drain";
        case V7VaeSchedule::IMMEDIATE: return "immediate";
        case V7VaeSchedule::TAIL:      return "tail";
        default:                       return "drain";
    }
}

inline std::atomic<int> &v7_vae_drain_trigger_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}
inline void set_v7_vae_drain_trigger_override(int trig) {
    v7_vae_drain_trigger_override_slot().store(trig, std::memory_order_release);
}
inline int get_v7_vae_drain_trigger_override() {
    return v7_vae_drain_trigger_override_slot().load(std::memory_order_acquire);
}

inline V7VaeDrainTrigger parse_v7_vae_drain_trigger_env() {
    const int ov = get_v7_vae_drain_trigger_override();
    if (ov == 0) return V7VaeDrainTrigger::R0_DONE;
    if (ov == 1) return V7VaeDrainTrigger::R1_DONE;
    if (ov == 2) return V7VaeDrainTrigger::R2_DONE;
    const char *ev = std::getenv("HF_V7_VAE_DRAIN_TRIGGER");
    if (!ev || ev[0] == '\0') return V7VaeDrainTrigger::R0_DONE;
    if (std::strcmp(ev, "r1_done") == 0 || std::strcmp(ev, "r1") == 0) {
        return V7VaeDrainTrigger::R1_DONE;
    }
    if (std::strcmp(ev, "r2_done") == 0 || std::strcmp(ev, "r2") == 0) {
        return V7VaeDrainTrigger::R2_DONE;
    }
    return V7VaeDrainTrigger::R0_DONE;
}

inline const char *v7_vae_drain_trigger_name(V7VaeDrainTrigger t) {
    switch (t) {
        case V7VaeDrainTrigger::R0_DONE: return "r0_done";
        case V7VaeDrainTrigger::R1_DONE: return "r1_done";
        case V7VaeDrainTrigger::R2_DONE: return "r2_done";
        default:                         return "r0_done";
    }
}

inline V7VaeOverlapMode parse_v7_vae_mode_env() {
    const char *ev = std::getenv("HF_V7_VAE_MODE");
    if (!ev || ev[0] == '\0') return V7VaeOverlapMode::FOUR_PHONE_FAST;
    if (std::strcmp(ev, "hybrid_r0_drain") == 0 || std::strcmp(ev, "hybrid") == 0) {
        return V7VaeOverlapMode::HYBRID_R0_DRAIN;
    }
    if (std::strcmp(ev, "r0_local") == 0 || std::strcmp(ev, "local") == 0) {
        return V7VaeOverlapMode::R0_LOCAL;
    }
    return V7VaeOverlapMode::FOUR_PHONE_FAST;
}

inline const char *v7_vae_mode_name(V7VaeOverlapMode m) {
    switch (m) {
        case V7VaeOverlapMode::FOUR_PHONE_FAST: return "4phone_fast";
        case V7VaeOverlapMode::HYBRID_R0_DRAIN: return "hybrid_r0_drain";
        case V7VaeOverlapMode::R0_LOCAL:        return "r0_local";
        default:                                return "4phone_fast";
    }
}

#if !defined(_WIN32)
inline void arm_tcp_quickack_once(int fd) {
    if (fd < 0) return;
#ifdef TCP_QUICKACK
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
}

inline void configure_lowlat_vae_or_ctrl_socket(int fd, int sndbuf_bytes = 4 * 1024 * 1024,
                                                int rcvbuf_bytes = 2 * 1024 * 1024,
                                                int busy_poll_us = 0) {
    if (fd < 0) return;
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    if (sndbuf_bytes > 0) {
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndbuf_bytes, sizeof(sndbuf_bytes));
    }
    if (rcvbuf_bytes > 0) {
        (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf_bytes, sizeof(rcvbuf_bytes));
    }

    (void)busy_poll_us;
    arm_tcp_quickack_once(fd);
}

class BufferedCtrlLineReader {
public:
    static constexpr size_t kChunkBytes   = 16384u;
    static constexpr size_t kMaxLineBytes = 131072u;

    explicit BufferedCtrlLineReader(int fd = -1) : fd_(fd) {
        buf_.reserve(kChunkBytes * 2u);
        if (fd_ >= 0) {
            configure_lowlat_vae_or_ctrl_socket(fd_, 4 * 1024 * 1024, 512 * 1024, 0);
        }
    }

    void reset(int fd) {
        fd_ = fd;
        buf_.clear();
        read_pos_ = 0u;
        if (fd_ >= 0) {
            configure_lowlat_vae_or_ctrl_socket(fd_, 4 * 1024 * 1024, 512 * 1024, 0);
        }
    }

    bool read_line(std::string &line_out) {
        line_out.clear();
        if (fd_ < 0) return false;

        for (;;) {
            for (size_t i = read_pos_; i < buf_.size(); ++i) {
                if (buf_[i] == '\n') {
                    const size_t len = i - read_pos_;
                    line_out.assign(buf_.data() + read_pos_, len);
                    while (!line_out.empty() && line_out.back() == '\r') {
                        line_out.pop_back();
                    }
                    read_pos_ = i + 1u;
                    compact_if_needed();
                    arm_tcp_quickack_once(fd_);
                    return true;
                }
            }

            if (buf_.size() - read_pos_ >= kMaxLineBytes) {
                line_out.assign(buf_.data() + read_pos_, kMaxLineBytes);
                read_pos_ += kMaxLineBytes;
                compact_if_needed();
                return true;
            }

            compact_if_needed();
            char tmp[kChunkBytes];
            ssize_t n = 0;
            do {
                n = ::recv(fd_, tmp, sizeof(tmp), 0);
            } while (n < 0 && errno == EINTR);

            if (n <= 0) {
                if (read_pos_ < buf_.size()) {
                    line_out.assign(buf_.data() + read_pos_, buf_.size() - read_pos_);
                    while (!line_out.empty() && line_out.back() == '\r') {
                        line_out.pop_back();
                    }
                    buf_.clear();
                    read_pos_ = 0u;
                    return !line_out.empty();
                }
                return false;
            }
            buf_.insert(buf_.end(), tmp, tmp + n);
        }
    }

private:
    void compact_if_needed() {
        if (read_pos_ == 0u) return;
        if (read_pos_ >= buf_.size()) {
            buf_.clear();
            read_pos_ = 0u;
        } else if (read_pos_ >= kChunkBytes) {
            const size_t rem = buf_.size() - read_pos_;
            std::memmove(buf_.data(), buf_.data() + read_pos_, rem);
            buf_.resize(rem);
            read_pos_ = 0u;
        }
    }

    int               fd_       = -1;
    std::vector<char> buf_;
    size_t            read_pos_ = 0u;
};
#endif

class InitNoiseRamCache {
public:
    explicit InitNoiseRamCache(size_t max_entries = 8u) : max_entries_(max_entries) {}

    bool load_or_get(const std::string &path, size_t expected_elems, std::vector<float> &out) {
        if (path.empty()) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = cache_.find(path);
            if (it != cache_.end() && it->second.size() == expected_elems) {
                out = it->second;
                ++hits_;
                return true;
            }
        }
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) return false;
        const std::streamsize sz = ifs.tellg();
        if (sz <= 0 || (static_cast<size_t>(sz) != expected_elems * sizeof(float))) return false;
        ifs.seekg(0, std::ios::beg);
        std::vector<float> tmp(expected_elems);
        if (!ifs.read(reinterpret_cast<char *>(tmp.data()), sz)) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (cache_.size() >= max_entries_) cache_.clear();
            cache_[path] = tmp;
            ++misses_;
        }
        out = std::move(tmp);
        return true;
    }

    uint64_t hits() const {
        std::lock_guard<std::mutex> lk(mu_);
        return hits_;
    }

private:
    size_t                                     max_entries_ = 8u;
    mutable std::mutex                         mu_;
    std::map<std::string, std::vector<float>>  cache_;
    uint64_t                                   hits_        = 0u;
    uint64_t                                   misses_      = 0u;
};

inline void chw_u8_to_hwc_rgb24_fast(const uint8_t *chw_u8, uint32_t w, uint32_t h,
                                     std::vector<uint8_t> &rgb24_out) {
    const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
    rgb24_out.resize(3u * plane);
    if (!chw_u8 || plane == 0u) return;

    const uint8_t *pr = chw_u8;
    const uint8_t *pg = chw_u8 + plane;
    const uint8_t *pb = chw_u8 + 2u * plane;
    uint8_t *dst      = rgb24_out.data();

    size_t i = 0u;
#if defined(__aarch64__) || defined(__ARM_NEON)
    for (; i + 16u <= plane; i += 16u) {
        uint8x16x3_t v;
        v.val[0] = vld1q_u8(pr + i);
        v.val[1] = vld1q_u8(pg + i);
        v.val[2] = vld1q_u8(pb + i);
        vst3q_u8(dst + 3u * i, v);
    }
#endif
    for (; i < plane; ++i) {
        dst[3u * i + 0u] = pr[i];
        dst[3u * i + 1u] = pg[i];
        dst[3u * i + 2u] = pb[i];
    }
}

inline bool chw_f32_to_hwc_rgb24_fast(const float *rgb_chw, uint32_t w, uint32_t h,
                                      std::vector<uint8_t> &rgb24_out,
                                      uint32_t *nonfinite_out = nullptr) {
    const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
    const size_t total = 3u * plane;
    if (!rgb_chw || plane == 0u) return false;

    uint32_t nonfin = 0u;
    float vmax = 1.0f;
#if defined(__aarch64__)
    uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bad_any  = vdupq_n_u32(0u);
    float32x4_t vmax_v  = vdupq_n_f32(-1e30f);
    size_t k = 0u;
    for (; k + 4u <= total; k += 4u) {
        float32x4_t fv = vld1q_f32(rgb_chw + k);
        uint32x4_t  uv = vreinterpretq_u32_f32(fv);
        uint32x4_t  is_nan_inf = vceqq_u32(vandq_u32(uv, exp_mask), exp_mask);
        bad_any = vorrq_u32(bad_any, is_nan_inf);
        vmax_v  = vmaxq_f32(vmax_v, vbslq_f32(is_nan_inf, vdupq_n_f32(-1e30f), fv));
    }
    const bool any_bad_vec = (vmaxvq_u32(bad_any) != 0u);
    vmax = vmaxvq_f32(vmax_v);
    if (any_bad_vec) {
        nonfin = 0u;
        vmax = -1e30f;
        k = 0u;
    }
    for (; k < total; ++k) {
        const float v = rgb_chw[k];
        if (!std::isfinite(v)) { ++nonfin; continue; }
        if (v > vmax) vmax = v;
    }
#else
    vmax = -1e30f;
    for (size_t k = 0u; k < total; ++k) {
        const float v = rgb_chw[k];
        if (!std::isfinite(v)) { ++nonfin; continue; }
        if (v > vmax) vmax = v;
    }
#endif
    if (vmax < -1e20f) vmax = 1.0f;
    if (nonfinite_out) *nonfinite_out = nonfin;

    const int mode = (vmax > 2.0f) ? 1 : 0;
    rgb24_out.resize(total);
    uint8_t *dst      = rgb24_out.data();
    const float *pr   = rgb_chw;
    const float *pg   = rgb_chw + plane;
    const float *pb   = rgb_chw + 2u * plane;

    size_t i = 0u;
#if defined(__aarch64__)
    if (nonfin == 0u) {
        const float32x4_t v_half = vdupq_n_f32(0.5f);
        const float32x4_t v_255  = vdupq_n_f32(255.0f);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);
        auto map4 = [&](float32x4_t x) -> uint16x4_t {
            float32x4_t fv = (mode == 0)
                ? vrndmq_f32(vmlaq_f32(v_half, vmlaq_f32(v_half, x, v_half), v_255))
                : vrndmq_f32(vaddq_f32(x, v_half));
            fv = vminq_f32(v_255, vmaxq_f32(v_zero, fv));
            return vqmovun_s32(vcvtq_s32_f32(fv));
        };
        for (; i + 8u <= plane; i += 8u) {
            uint8x8x3_t rgb;
            rgb.val[0] = vqmovn_u16(vcombine_u16(map4(vld1q_f32(pr + i)), map4(vld1q_f32(pr + i + 4u))));
            rgb.val[1] = vqmovn_u16(vcombine_u16(map4(vld1q_f32(pg + i)), map4(vld1q_f32(pg + i + 4u))));
            rgb.val[2] = vqmovn_u16(vcombine_u16(map4(vld1q_f32(pb + i)), map4(vld1q_f32(pb + i + 4u))));
            vst3_u8(dst + 3u * i, rgb);
        }
    }
#endif
    auto cvt1 = [mode](float x) -> uint8_t {
        float c = std::isnan(x) ? 0.0f : (std::isinf(x) ? (x > 0.0f ? 1.0f : 0.0f) : x);
        float fv = (mode == 0) ? std::floor((c * 0.5f + 0.5f) * 255.0f + 0.5f)
                               : std::floor(c + 0.5f);
        if (fv <= 0.0f) return 0u;
        if (fv >= 255.0f) return 255u;
        return static_cast<uint8_t>(fv);
    };
    for (; i < plane; ++i) {
        dst[3u * i + 0u] = cvt1(pr[i]);
        dst[3u * i + 1u] = cvt1(pg[i]);
        dst[3u * i + 2u] = cvt1(pb[i]);
    }
    return true;
}

enum class FastStreamCodec : uint32_t {
    PNG_RLE_MT = 0u,
    PNG_L1_MT  = 1u,
    QOI_FAST   = 2u,
    RGB24_RAW  = 3u,
};

inline FastStreamCodec parse_fast_codec(const std::string &s) {
    if (s == "png_rle" || s == "png_fast" || s == "v7_fast") return FastStreamCodec::PNG_RLE_MT;
    if (s == "png_mt" || s == "png")                         return FastStreamCodec::PNG_L1_MT;
    if (s == "qoi")                                          return FastStreamCodec::QOI_FAST;
    if (s == "rgb24" || s == "raw")                          return FastStreamCodec::RGB24_RAW;
    return FastStreamCodec::PNG_RLE_MT;
}

inline const char *fast_wire_format_name(FastStreamCodec c) {
    switch (c) {
        case FastStreamCodec::PNG_RLE_MT:
        case FastStreamCodec::PNG_L1_MT:  return "png";
        case FastStreamCodec::QOI_FAST:   return "qoi";
        case FastStreamCodec::RGB24_RAW:  return "rgb24";
        default:                          return "png";
    }
}

inline const char *fast_codec_profile_name(FastStreamCodec c) {
    switch (c) {
        case FastStreamCodec::PNG_RLE_MT: return HF_STREAM_USE_ZLIB ? "v7_png_zlib_rle_pool" : "v7_png_lz77_pool";
        case FastStreamCodec::PNG_L1_MT:  return HF_STREAM_USE_ZLIB ? "v7_png_zlib_l1_pool"  : "v7_png_lz77_pool";
        case FastStreamCodec::QOI_FAST:   return "v7_qoi_lossless";
        case FastStreamCodec::RGB24_RAW:  return "v7_rgb24_raw";
        default:                          return "v7_png_zlib_rle_pool";
    }
}

inline uint32_t fast_crc32(const uint8_t *data, size_t len, uint32_t seed = 0u) {
#if HF_STREAM_USE_ZLIB
    return static_cast<uint32_t>(::crc32(static_cast<uLong>(seed), data, static_cast<uInt>(len)));
#else
    static const std::array<uint32_t, 256> kTab = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = seed ^ 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) c = kTab[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
#endif
}

inline uint32_t fast_crc32_combine(uint32_t crc1, uint32_t crc2, size_t len2) {
#if HF_STREAM_USE_ZLIB
    return static_cast<uint32_t>(::crc32_combine(static_cast<uLong>(crc1), static_cast<uLong>(crc2),
                                                 static_cast<z_off_t>(len2)));
#else
    if (len2 == 0u) return crc1;
    auto gf2_mat_vec = [](const uint32_t mat[32], uint32_t vec) -> uint32_t {
        uint32_t sum = 0u;
        int idx = 0;
        while (vec != 0u) {
            if (vec & 1u) sum ^= mat[idx];
            vec >>= 1;
            ++idx;
        }
        return sum;
    };
    auto gf2_mat_sq = [&](uint32_t sq[32], const uint32_t mat[32]) {
        for (int n = 0; n < 32; ++n) sq[n] = gf2_mat_vec(mat, mat[n]);
    };
    uint32_t even[32], odd[32];
    odd[0] = 0xEDB88320u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; ++n) { odd[n] = row; row <<= 1; }
    gf2_mat_sq(even, odd);
    gf2_mat_sq(odd, even);
    uint32_t c1 = crc1;
    size_t rem = len2;
    do {
        gf2_mat_sq(even, odd);
        if (rem & 1u) c1 = gf2_mat_vec(even, c1);
        rem >>= 1;
        if (rem == 0u) break;
        gf2_mat_sq(odd, even);
        if (rem & 1u) c1 = gf2_mat_vec(odd, c1);
        rem >>= 1;
    } while (rem != 0u);
    return c1 ^ crc2;
#endif
}

inline uint32_t fast_adler32(const uint8_t *data, size_t len) {
#if HF_STREAM_USE_ZLIB
    return static_cast<uint32_t>(::adler32(1UL, data, static_cast<uInt>(len)));
#else
    constexpr uint32_t kMod = 65521u;
    uint32_t s1 = 1u, s2 = 0u;
    size_t i = 0u;
    while (i < len) {
        const size_t blk = std::min<size_t>(len - i, 5552u);
        for (size_t j = 0u; j < blk; ++j) { s1 += data[i + j]; s2 += s1; }
        s1 %= kMod; s2 %= kMod;
        i += blk;
    }
    return (s2 << 16) | s1;
#endif
}

inline uint32_t fast_adler32_combine(uint32_t a1, uint32_t a2, size_t len2) {
#if HF_STREAM_USE_ZLIB
    return static_cast<uint32_t>(::adler32_combine(static_cast<uLong>(a1), static_cast<uLong>(a2),
                                                   static_cast<z_off_t>(len2)));
#else
    constexpr uint64_t kBase = 65521ULL;
    const uint64_t rem  = static_cast<uint64_t>(len2) % kBase;
    uint64_t sum1 = static_cast<uint64_t>(a1 & 0xFFFFu);
    uint64_t sum2 = (rem * sum1) % kBase;
    sum1 = (sum1 + static_cast<uint64_t>(a2 & 0xFFFFu) + kBase - 1ULL) % kBase;
    sum2 = (sum2 + static_cast<uint64_t>((a1 >> 16) & 0xFFFFu) +
            static_cast<uint64_t>((a2 >> 16) & 0xFFFFu) + kBase - rem) % kBase;
    return static_cast<uint32_t>((sum2 << 16) | sum1);
#endif
}

inline void put_be32(std::vector<uint8_t> &dst, uint32_t v) {
    dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    dst.push_back(static_cast<uint8_t>((v >>  8) & 0xFFu));
    dst.push_back(static_cast<uint8_t>(v & 0xFFu));
}

inline bool encode_qoi_fast(const uint8_t *rgb24, uint32_t w, uint32_t h, std::vector<uint8_t> &out) {
    if (!rgb24 || w == 0u || h == 0u) return false;
    const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h);
    out.clear();
    out.reserve(npix * 2u + 32u);
    out.push_back('q'); out.push_back('o'); out.push_back('i'); out.push_back('f');
    put_be32(out, w);
    put_be32(out, h);
    out.push_back(3u);
    out.push_back(0u);

    struct Px { uint8_t r, g, b, a; };
    std::array<Px, 64> idx{};
    Px prev{0u, 0u, 0u, 255u};
    uint32_t run = 0u;
    for (size_t p = 0u; p < npix; ++p) {
        const Px cur{rgb24[3u * p], rgb24[3u * p + 1u], rgb24[3u * p + 2u], 255u};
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
        const uint32_t hidx = (cur.r * 3u + cur.g * 5u + cur.b * 7u + 255u * 11u) & 63u;
        if (idx[hidx].r == cur.r && idx[hidx].g == cur.g && idx[hidx].b == cur.b && idx[hidx].a == 255u) {
            out.push_back(static_cast<uint8_t>(hidx));
        } else {
            idx[hidx] = cur;
            const int8_t vr = static_cast<int8_t>(cur.r - prev.r);
            const int8_t vg = static_cast<int8_t>(cur.g - prev.g);
            const int8_t vb = static_cast<int8_t>(cur.b - prev.b);
            const int8_t vgr = static_cast<int8_t>(vr - vg);
            const int8_t vgb = static_cast<int8_t>(vb - vg);
            if (vr > -3 && vr < 2 && vg > -3 && vg < 2 && vb > -3 && vb < 2) {
                out.push_back(static_cast<uint8_t>(0x40u | ((vr + 2) << 4) | ((vg + 2) << 2) | (vb + 2)));
            } else if (vgr > -9 && vgr < 8 && vg > -33 && vg < 32 && vgb > -9 && vgb < 8) {
                out.push_back(static_cast<uint8_t>(0x80u | (vg + 32)));
                out.push_back(static_cast<uint8_t>(((vgr + 8) << 4) | (vgb + 8)));
            } else {
                out.push_back(0xFEu);
                out.push_back(cur.r); out.push_back(cur.g); out.push_back(cur.b);
            }
        }
        prev = cur;
    }
    for (int i = 0; i < 7; ++i) out.push_back(0x00u);
    out.push_back(0x01u);
    return true;
}

inline bool tail_trace_enabled() {
    static const bool enabled = [] {
        const char *s = std::getenv("HF_W4_VAE_TRACE");
        return s && s[0] == '1';
    }();
    return enabled;
}

inline double tail_clock_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct TailPng {
    std::vector<uint8_t> bytes;
    uint32_t crc = 0u;
};

class PersistentFastPngPool {
public:
    static constexpr uint32_t kMaxBands = 4u;

    explicit PersistentFastPngPool(uint32_t num_bands = 4u)
        : num_bands_(std::clamp<uint32_t>(num_bands, 1u, kMaxBands)) {
        if (num_bands_ > 1u) {
            workers_.reserve(num_bands_ - 1u);
            for (uint32_t b = 1u; b < num_bands_; ++b) {
                workers_.emplace_back([this, b]() { worker_loop(b); });
            }
        }
    }

    ~PersistentFastPngPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_go_.notify_all();
        for (auto &th : workers_) {
            if (th.joinable()) th.join();
        }
#if HF_STREAM_USE_ZLIB
        for (uint32_t b = 0u; b < kMaxBands; ++b) {
            if (band_zs_init_[b]) {
                ::deflateEnd(&band_zs_[b]);
                band_zs_init_[b] = false;
            }
        }
#endif
    }

    PersistentFastPngPool(const PersistentFastPngPool &) = delete;
    PersistentFastPngPool &operator=(const PersistentFastPngPool &) = delete;

    bool encode(const uint8_t *rgb24, uint32_t w, uint32_t h, FastStreamCodec codec,
                std::vector<uint8_t> &out, uint32_t *crc32_out = nullptr) {
        if (!rgb24 || w == 0u || h == 0u) return false;
        if (codec == FastStreamCodec::RGB24_RAW) {
            out.assign(rgb24, rgb24 + static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
            if (crc32_out) *crc32_out = fast_crc32(out.data(), out.size(), 0u);
            return true;
        }
        if (codec == FastStreamCodec::QOI_FAST) {
            const bool ok = encode_qoi_fast(rgb24, w, h, out);
            if (crc32_out) *crc32_out = ok ? fast_crc32(out.data(), out.size(), 0u) : 0u;
            return ok;
        }
        return encode_png_impl(nullptr, rgb24, w, h, codec, out, crc32_out);
    }

    bool encode_chw_u8(const uint8_t *chw_u8, uint32_t w, uint32_t h, FastStreamCodec codec,
                       std::vector<uint8_t> &out, uint32_t *crc32_out = nullptr) {
        if (!chw_u8 || w == 0u || h == 0u) return false;
        if (codec == FastStreamCodec::PNG_RLE_MT || codec == FastStreamCodec::PNG_L1_MT) {
            return encode_png_impl(chw_u8, nullptr, w, h, codec, out, crc32_out);
        }
        std::vector<uint8_t> tmp_rgb24;
        chw_u8_to_hwc_rgb24_fast(chw_u8, w, h, tmp_rgb24);
        return encode(tmp_rgb24.data(), w, h, codec, out, crc32_out);
    }

    bool encode_core(uint32_t b, const uint8_t *chw, uint32_t w, uint32_t rows,
                     uint32_t num_cores = kMaxBands) {
        if (num_cores == 0u || num_cores > kMaxBands || b >= num_cores || !chw || !w || !rows) return false;
        const size_t len = (static_cast<size_t>(w) * 3u + 1u) * rows;
        band_filt_[b].resize(len);
        sub_filter_from_chw_u8(chw, w, rows, 0u, rows, band_filt_[b].data());
        compress_band(b, len, b + 1u == num_cores, true);
        return band_ok_[b];
    }

    const std::vector<uint8_t> &core_data(uint32_t b) const { return band_raw_[b]; }
    uint32_t core_adler(uint32_t b) const { return band_adler_[b]; }

    bool import_core(uint32_t b, const uint8_t *raw, size_t n, uint32_t adler,
                     uint32_t w, uint32_t rows) {
        if (b >= kMaxBands || !raw || !n || !w || !rows) return false;
        const size_t len = (static_cast<size_t>(w) * 3u + 1u) * rows;
        if (n > len + len / 16u + 128u) return false;
        band_raw_[b].assign(raw, raw + n);
        band_uncomp_[b] = len;
        band_adler_[b] = adler;
        band_crc_[b] = fast_crc32(raw, n, 0u);
        band_ok_[b] = true;
        return true;
    }

    bool join_cores(uint32_t w, uint32_t h, TailPng &png, uint32_t num_cores = kMaxBands) {
        if (num_cores == 0u || num_cores > kMaxBands) return false;
        size_t len = 0u;
        for (uint32_t b = 0; b < num_cores; ++b) len += band_uncomp_[b];
        if (len != (static_cast<size_t>(w) * 3u + 1u) * h) return false;
        return assemble_png(w, h, num_cores, png.bytes, &png.crc);
    }

private:
    bool encode_png_impl(const uint8_t *chw_u8, const uint8_t *rgb24, uint32_t w, uint32_t h,
                         FastStreamCodec codec, std::vector<uint8_t> &out, uint32_t *crc32_out) {
        const uint32_t eff_b = (h >= 64u) ? num_bands_ : 1u;
        cur_chw_u8_ = chw_u8;
        cur_rgb24_  = rgb24;
        cur_w_      = w;
        cur_h_      = h;
        cur_eff_b_  = eff_b;
        cur_rle_    = (codec == FastStreamCodec::PNG_RLE_MT);

        for (uint32_t b = 0u; b < eff_b; ++b) band_ok_[b] = false;

        if (eff_b > 1u) {
            pending_workers_.store(eff_b - 1u, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++gen_;
            }
            cv_go_.notify_all();
        }

        encode_band(0u);

        if (eff_b > 1u) {

            for (int sp = 0; sp < 256; ++sp) {
                if (pending_workers_.load(std::memory_order_acquire) == 0u) break;
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#else
                std::this_thread::yield();
#endif
            }
            if (pending_workers_.load(std::memory_order_acquire) != 0u) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_done_.wait(lk, [&]() { return pending_workers_.load(std::memory_order_acquire) == 0u; });
            }
        }

        return assemble_png(w, h, eff_b, out, crc32_out);
    }

    bool assemble_png(uint32_t w, uint32_t h, uint32_t eff_b,
                      std::vector<uint8_t> &out, uint32_t *crc32_out) {
        size_t total_raw = 0u;
        for (uint32_t b = 0u; b < eff_b; ++b) {
            if (!band_ok_[b]) return false;
            total_raw += band_raw_[b].size();
        }

        uint32_t adl = band_adler_[0];
        for (uint32_t b = 1u; b < eff_b; ++b) {
            adl = fast_adler32_combine(adl, band_adler_[b], band_uncomp_[b]);
        }
        const uint8_t adl_be[4] = {
            static_cast<uint8_t>((adl >> 24) & 0xFFu), static_cast<uint8_t>((adl >> 16) & 0xFFu),
            static_cast<uint8_t>((adl >>  8) & 0xFFu), static_cast<uint8_t>(adl & 0xFFu)
        };

        static constexpr uint8_t kIdatHdr[6] = {'I', 'D', 'A', 'T', 0x78u, 0x01u};
        uint32_t idat_crc = fast_crc32(kIdatHdr, 6u, 0u);
        for (uint32_t b = 0u; b < eff_b; ++b) {
            idat_crc = fast_crc32_combine(idat_crc, band_crc_[b], band_raw_[b].size());
        }
        idat_crc = fast_crc32(adl_be, 4u, idat_crc);

        const size_t zlen = 2u + total_raw + 4u;
        static constexpr uint8_t kSig[8] = {137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u};
        static constexpr uint8_t kIend[12] = {
            0u, 0u, 0u, 0u, 'I', 'E', 'N', 'D', 0xAEu, 0x42u, 0x60u, 0x82u
        };
        out.clear();
        out.reserve(57u + zlen);
        out.insert(out.end(), kSig, kSig + 8u);

        uint8_t ihdr[13] = {
            static_cast<uint8_t>((w >> 24) & 0xFFu), static_cast<uint8_t>((w >> 16) & 0xFFu),
            static_cast<uint8_t>((w >>  8) & 0xFFu), static_cast<uint8_t>(w & 0xFFu),
            static_cast<uint8_t>((h >> 24) & 0xFFu), static_cast<uint8_t>((h >> 16) & 0xFFu),
            static_cast<uint8_t>((h >>  8) & 0xFFu), static_cast<uint8_t>(h & 0xFFu),
            8u, 2u, 0u, 0u, 0u
        };
        put_be32(out, 13u);
        const size_t ihdr_tpos = out.size();
        out.push_back('I'); out.push_back('H'); out.push_back('D'); out.push_back('R');
        out.insert(out.end(), ihdr, ihdr + 13u);
        put_be32(out, fast_crc32(out.data() + ihdr_tpos, 17u, 0u));

        put_be32(out, static_cast<uint32_t>(zlen));
        out.insert(out.end(), kIdatHdr, kIdatHdr + 6u);

        for (uint32_t b = 0u; b < eff_b; ++b) {
            out.insert(out.end(), band_raw_[b].begin(), band_raw_[b].end());
        }
        out.insert(out.end(), adl_be, adl_be + 4u);
        put_be32(out, idat_crc);
        out.insert(out.end(), kIend, kIend + 12u);

        if (crc32_out != nullptr) {
            uint32_t fcrc = fast_crc32(out.data(), 43u, 0u);
            for (uint32_t b = 0u; b < eff_b; ++b) {
                fcrc = fast_crc32_combine(fcrc, band_crc_[b], band_raw_[b].size());
            }
            fcrc = fast_crc32(out.data() + (out.size() - 20u), 20u, fcrc);
            *crc32_out = fcrc;
        }
        return true;
    }

    static void sub_filter_from_chw_u8(const uint8_t *chw_u8, uint32_t w, uint32_t h,
                                       uint32_t y0, uint32_t y1, uint8_t *dst_filt) {
        const size_t plane  = static_cast<size_t>(w) * static_cast<size_t>(h);
        const size_t stride = static_cast<size_t>(w) * 3u + 1u;
        const uint8_t *pr0  = chw_u8;
        const uint8_t *pg0  = chw_u8 + plane;
        const uint8_t *pb0  = chw_u8 + 2u * plane;
        for (uint32_t y = y0; y < y1; ++y) {
            const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w);
            const uint8_t *pr = pr0 + row_off;
            const uint8_t *pg = pg0 + row_off;
            const uint8_t *pb = pb0 + row_off;
            uint8_t *dst = dst_filt + static_cast<size_t>(y - y0) * stride;
            dst[0] = 1u;
            if (w == 0u) continue;
            dst[1] = pr[0]; dst[2] = pg[0]; dst[3] = pb[0];
            uint32_t x = 1u;
#if defined(__aarch64__) || defined(__ARM_NEON)
            for (; x + 16u <= w; x += 16u) {
                uint8x16x3_t v;
                v.val[0] = vsubq_u8(vld1q_u8(pr + x), vld1q_u8(pr + x - 1u));
                v.val[1] = vsubq_u8(vld1q_u8(pg + x), vld1q_u8(pg + x - 1u));
                v.val[2] = vsubq_u8(vld1q_u8(pb + x), vld1q_u8(pb + x - 1u));
                vst3q_u8(dst + 1u + static_cast<size_t>(x) * 3u, v);
            }
#endif
            for (; x < w; ++x) {
                dst[1u + static_cast<size_t>(x) * 3u + 0u] = static_cast<uint8_t>(pr[x] - pr[x - 1u]);
                dst[1u + static_cast<size_t>(x) * 3u + 1u] = static_cast<uint8_t>(pg[x] - pg[x - 1u]);
                dst[1u + static_cast<size_t>(x) * 3u + 2u] = static_cast<uint8_t>(pb[x] - pb[x - 1u]);
            }
        }
    }

    static void sub_filter_rows(const uint8_t *rgb24, uint32_t w, uint32_t y0, uint32_t y1,
                                uint8_t *dst_filt) {
        const size_t row_b  = static_cast<size_t>(w) * 3u;
        const size_t stride = row_b + 1u;
        for (uint32_t y = y0; y < y1; ++y) {
            const uint8_t *src = rgb24 + static_cast<size_t>(y) * row_b;
            uint8_t *dst       = dst_filt + static_cast<size_t>(y - y0) * stride;
            dst[0] = 1u;
            if (row_b >= 3u) {
                dst[1] = src[0]; dst[2] = src[1]; dst[3] = src[2];
                size_t x = 3u;
#if defined(__aarch64__) || defined(__ARM_NEON)
                for (; x + 16u <= row_b; x += 16u) {
                    vst1q_u8(dst + 1u + x, vsubq_u8(vld1q_u8(src + x), vld1q_u8(src + x - 3u)));
                }
#endif
                for (; x < row_b; ++x) {
                    dst[1u + x] = static_cast<uint8_t>(src[x] - src[x - 3u]);
                }
            }
        }
    }

    static bool deflate_uncompressed_fallback(const uint8_t *src, size_t len, bool is_last,
                                              std::vector<uint8_t> &raw_out, uint32_t &adler_out) {
        adler_out = fast_adler32(src, len);
        raw_out.clear();
        raw_out.reserve(len + (len / 65535u + 2u) * 5u);
        size_t pos = 0u;
        while (pos < len) {
            const size_t blk = std::min<size_t>(65535u, len - pos);
            const bool final_blk = is_last && (pos + blk == len);
            raw_out.push_back(final_blk ? 0x01u : 0x00u);
            const uint16_t l16 = static_cast<uint16_t>(blk);
            const uint16_t n16 = static_cast<uint16_t>(~l16);
            raw_out.push_back(static_cast<uint8_t>(l16 & 0xFFu));
            raw_out.push_back(static_cast<uint8_t>((l16 >> 8) & 0xFFu));
            raw_out.push_back(static_cast<uint8_t>(n16 & 0xFFu));
            raw_out.push_back(static_cast<uint8_t>((n16 >> 8) & 0xFFu));
            raw_out.insert(raw_out.end(), src + pos, src + pos + blk);
            pos += blk;
        }
        return true;
    }

    void encode_band(uint32_t b) {
        const uint32_t y0   = (cur_h_ * b) / cur_eff_b_;
        const uint32_t y1   = (cur_h_ * (b + 1u)) / cur_eff_b_;
        const size_t stride = static_cast<size_t>(cur_w_) * 3u + 1u;
        const size_t blen   = static_cast<size_t>(y1 - y0) * stride;
        band_filt_[b].resize(blen);
        if (cur_chw_u8_ != nullptr) {
            sub_filter_from_chw_u8(cur_chw_u8_, cur_w_, cur_h_, y0, y1, band_filt_[b].data());
        } else {
            sub_filter_rows(cur_rgb24_, cur_w_, y0, y1, band_filt_[b].data());
        }
        compress_band(b, blen, b + 1u == cur_eff_b_, cur_rle_);
    }

    void compress_band(uint32_t b, size_t blen, bool is_last, bool rle) {
        band_uncomp_[b] = blen;
        (void)rle;
#if HF_STREAM_USE_ZLIB
        band_adler_[b] = static_cast<uint32_t>(
            ::adler32(1UL, band_filt_[b].data(), static_cast<uInt>(blen)));
        const int strat = rle ? Z_RLE : Z_DEFAULT_STRATEGY;
        z_stream &zs = band_zs_[b];
        if (!band_zs_init_[b] || band_zs_strat_[b] != strat) {
            if (band_zs_init_[b]) {
                ::deflateEnd(&zs);
                band_zs_init_[b] = false;
            }
            std::memset(&zs, 0, sizeof(zs));
            if (::deflateInit2(&zs, 1, Z_DEFLATED, -15, 8, strat) != Z_OK) {
                band_ok_[b] = false;
                return;
            }
            band_zs_init_[b]  = true;
            band_zs_strat_[b] = strat;
        } else {
            if (::deflateReset(&zs) != Z_OK) {
                band_ok_[b] = false;
                return;
            }
        }
        const size_t bound = static_cast<size_t>(::deflateBound(&zs, static_cast<uLong>(blen))) + 32u;
        band_raw_[b].resize(bound);
        zs.next_in   = band_filt_[b].data();
        zs.avail_in  = static_cast<uInt>(blen);
        zs.next_out  = band_raw_[b].data();
        zs.avail_out = static_cast<uInt>(band_raw_[b].size());
        const int rc = ::deflate(&zs, is_last ? Z_FINISH : Z_SYNC_FLUSH);
        const size_t produced = static_cast<size_t>(zs.total_out);
        if (zs.avail_in != 0u || (is_last ? (rc != Z_STREAM_END) : (rc != Z_OK || zs.avail_out == 0u))) {
            ::deflateEnd(&zs);
            band_zs_init_[b] = false;
            band_ok_[b] = false;
            return;
        }
        band_raw_[b].resize(produced);
        band_crc_[b] = fast_crc32(band_raw_[b].data(), produced, 0u);
        band_ok_[b] = true;
#else
        band_ok_[b] = deflate_uncompressed_fallback(
            band_filt_[b].data(), blen, is_last, band_raw_[b], band_adler_[b]);
        if (band_ok_[b]) {
            band_crc_[b] = fast_crc32(band_raw_[b].data(), band_raw_[b].size(), 0u);
        }
#endif
    }

    void worker_loop(uint32_t b) {
        if (hf::cpu_aff::vae_tail_fix_enabled()) {
            (void)hf::cpu_aff::restore_allowed_mask_unconditional();
        } else {
            (void)hf::cpu_aff::set_thread_background_nice(4);
        }
        uint64_t seen_gen = 0u;
        for (;;) {
            bool active = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
                active = (b < cur_eff_b_);
            }
            if (active) {
                encode_band(b);
                if (pending_workers_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    uint32_t                                      num_bands_       = 4u;
    std::mutex                                    mu_;
    std::condition_variable                       cv_go_;
    std::condition_variable                       cv_done_;
    bool                                          stop_            = false;
    uint64_t                                      gen_             = 0u;
    std::atomic<uint32_t>                         pending_workers_{0u};
    const uint8_t                                *cur_chw_u8_      = nullptr;
    const uint8_t                                *cur_rgb24_       = nullptr;
    uint32_t                                      cur_w_           = 0u;
    uint32_t                                      cur_h_           = 0u;
    uint32_t                                      cur_eff_b_       = 1u;
    bool                                          cur_rle_         = true;
    std::array<std::vector<uint8_t>, kMaxBands>   band_filt_;
    std::array<std::vector<uint8_t>, kMaxBands>   band_raw_;
    std::array<uint32_t, kMaxBands>               band_adler_{};
    std::array<uint32_t, kMaxBands>               band_crc_{};
    std::array<size_t, kMaxBands>                 band_uncomp_{};
    std::array<bool, kMaxBands>                   band_ok_{};
#if HF_STREAM_USE_ZLIB
    std::array<z_stream, kMaxBands>               band_zs_{};
    std::array<bool, kMaxBands>                   band_zs_init_{};
    std::array<int, kMaxBands>                    band_zs_strat_{};
#endif
    std::vector<std::thread>                      workers_;
};

#if !defined(_WIN32)
inline bool send_iov_all(int fd, const void *hdr, size_t hdr_len,
                         const void *pay, size_t pay_len) {
    if (fd < 0) return false;
    struct iovec iov[2];
    iov[0].iov_base = const_cast<void *>(hdr);
    iov[0].iov_len  = hdr_len;
    iov[1].iov_base = const_cast<void *>(pay);
    iov[1].iov_len  = pay_len;
    int iov_idx = 0;
    int iov_cnt = (pay_len > 0u && pay != nullptr) ? 2 : 1;

    while (iov_cnt > 0) {
        ssize_t n = 0;
        do {
            n = ::writev(fd, &iov[iov_idx], iov_cnt);
        } while (n < 0 && errno == EINTR);
        if (n <= 0) return false;
        size_t rem = static_cast<size_t>(n);
        while (iov_cnt > 0 && rem >= iov[iov_idx].iov_len) {
            rem -= iov[iov_idx].iov_len;
            ++iov_idx;
            --iov_cnt;
        }
        if (iov_cnt > 0 && rem > 0u) {
            iov[iov_idx].iov_base = static_cast<uint8_t *>(iov[iov_idx].iov_base) + rem;
            iov[iov_idx].iov_len -= rem;
        }
    }
    return true;
}

struct V7TailTelemetry {
    uint32_t images_decoded         = 0u;
    uint32_t images_streamed        = 0u;
    uint32_t vae_dit_overlap_images = 0u;
    uint32_t nonfinite_count        = 0u;
    uint64_t total_wire_bytes       = 0u;
    double   vae_sum_ms             = 0.0;
    double   vae_exposed_tail_ms    = 0.0;
    double   vae_hidden_ms          = 0.0;
    double   encode_sum_ms          = 0.0;
    double   send_sum_ms            = 0.0;
    double   stream_exposed_tail_ms = 0.0;
    double   first_image_sent_ms    = 0.0;
    bool     all_ok                 = true;
};

class V7OverlappedVaeStreamEngine {
public:

    using DecodeU8Fn = std::function<bool(uint32_t, const std::vector<float> &,
                                          uint32_t, uint32_t, bool,
                                          std::vector<uint8_t> &, uint32_t &)>;

    using DecodeF32Fn = std::function<bool(uint32_t, const std::vector<float> &,
                                           uint32_t, uint32_t, std::vector<float> &)>;

    struct DeferredVaeResult {
        uint32_t             image_id          = 0u;
        bool                 ok                = false;
        double               vae_ms            = 0.0;
        uint32_t             nan_count         = 0u;
        bool                 dit_still_running = false;
        std::vector<uint8_t> chw_u8;
    };
    using OnDeferredCompleteFn = std::function<void(DeferredVaeResult &&)>;
    using HasNextReadyFn       = std::function<bool()>;
    using DecodeU8PipelinedFn  = std::function<bool(uint32_t, const std::vector<float> &,
                                                    uint32_t, uint32_t, bool,
                                                    const HasNextReadyFn &,
                                                    const OnDeferredCompleteFn &,
                                                    std::vector<uint8_t> &, uint32_t &, bool &, TailPng *)>;
    using FlushPipelinedFn     = std::function<void(const OnDeferredCompleteFn &)>;

    explicit V7OverlappedVaeStreamEngine(uint32_t png_bands = 4u)
        : png_pool_(png_bands) {}

    ~V7OverlappedVaeStreamEngine() { stop(); }

    V7OverlappedVaeStreamEngine(const V7OverlappedVaeStreamEngine &) = delete;
    V7OverlappedVaeStreamEngine &operator=(const V7OverlappedVaeStreamEngine &) = delete;

    void set_pipelined_u8_hooks(DecodeU8PipelinedFn decode_pipe_fn, FlushPipelinedFn flush_pipe_fn) {
        decode_u8_pipelined_fn_ = std::move(decode_pipe_fn);
        flush_pipelined_fn_     = std::move(flush_pipe_fn);
    }

    void set_stream_all_png_in_tile_mode(bool enable) noexcept {
        stream_all_png_tile_.store(enable, std::memory_order_release);
    }

    void start(DecodeU8Fn decode_u8_fn, DecodeF32Fn decode_f32_fallback = nullptr) {
        stop();
        decode_u8_fn_  = std::move(decode_u8_fn);
        decode_f32_fn_ = std::move(decode_f32_fallback);
        stop_          = false;
        vae_thr_       = std::thread([this]() { vae_worker_loop(); });
        tx_thr_        = std::thread([this]() { encode_and_tx_loop(); });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_vae_.notify_all();
        cv_tx_.notify_all();
        if (vae_thr_.joinable()) vae_thr_.join();
        if (tx_thr_.joinable())  tx_thr_.join();
        vae_q_.clear();
        tx_q_.clear();
        vae_in_flight_ = 0u;
        tx_in_flight_  = 0u;
    }

    void begin_job(int ctrl_fd, std::mutex *ctrl_write_mu,
                   uint32_t job_id, uint32_t base_seed,
                   uint32_t width_px, uint32_t height_px,
                   uint32_t total_images, FastStreamCodec codec) {
        std::lock_guard<std::mutex> lk(mu_);
        ctrl_fd_       = ctrl_fd;
        ctrl_write_mu_ = ctrl_write_mu;
        job_id_        = job_id;
        base_seed_     = base_seed;
        width_px_      = width_px;
        height_px_     = height_px;
        total_images_  = total_images;
        submitted_count_ = 0u;
        codec_         = codec;
        dit_active_    = (total_images > 1u);
        vae_sched_     = parse_v7_vae_schedule_env();
        vae_release_gate_ = (total_images <= 1u) || (vae_sched_ == V7VaeSchedule::IMMEDIATE);
        vae_done_recorded_ = false;
        t_job0_        = std::chrono::steady_clock::now();
        t_vae_done_    = t_job0_;
        tel_           = V7TailTelemetry{};
        if (ctrl_fd_ >= 0) {

            configure_lowlat_vae_or_ctrl_socket(ctrl_fd_, 4 * 1024 * 1024, 512 * 1024, 0);
        }
    }

    void abort_job() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            dit_active_       = false;
            vae_release_gate_ = true;
            while (!vae_q_.empty()) {
                vae_q_.pop_front();
                if (vae_in_flight_ > 0u) --vae_in_flight_;
            }
            while (!tx_q_.empty()) {
                tx_q_.pop_front();
                if (tx_in_flight_ > 0u) --tx_in_flight_;
            }
        }
        cv_vae_.notify_all();
        cv_tx_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return stop_ || (vae_in_flight_ == 0u && tx_in_flight_ == 0u); });
        ctrl_fd_ = -1;
        ctrl_write_mu_ = nullptr;
    }

    void submit_final_latent_immediate(uint32_t image_id, uint32_t h_lat, uint32_t w_lat,
                                       std::vector<float> &&latent_nchw) {
        LatentTask task{};
        task.image_id = image_id;
        task.h_lat    = h_lat;
        task.w_lat    = w_lat;
        task.latent   = std::move(latent_nchw);
        bool wake_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return;
            if (tail_trace_enabled()) std::fprintf(stderr, "[W4-VAE] submit img=%u gate=%d t=%.3f\n",
                                                   image_id, int(vae_release_gate_), tail_clock_ms());
            ++submitted_count_;
            if (submitted_count_ >= total_images_) {
                dit_active_       = false;
                vae_release_gate_ = true;
            }
            ++vae_in_flight_;
            vae_q_.push_back(std::move(task));
            wake_now = vae_release_gate_;
        }
        if (wake_now) cv_vae_.notify_one();
    }

    void release_drain_window() {
        bool wake_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (vae_sched_ == V7VaeSchedule::DRAIN && !vae_release_gate_) {
                vae_release_gate_ = true;
                if (tail_trace_enabled()) std::fprintf(stderr, "[W4-VAE] drain queued=%zu t=%.3f\n",
                                                       vae_q_.size(), tail_clock_ms());
                ++drain_release_events_;
                wake_now = !vae_q_.empty();
            }
        }
        if (wake_now) cv_vae_.notify_one();
    }

    void notify_dit_complete() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            dit_active_       = false;
            vae_release_gate_ = true;
        }
        cv_vae_.notify_all();
    }

    uint64_t drain_release_events() const {
        std::lock_guard<std::mutex> lk(mu_);
        return drain_release_events_;
    }

    V7TailTelemetry wait_job_complete() {
        const auto t_dit_done = std::chrono::steady_clock::now();
        if (tail_trace_enabled()) std::fprintf(stderr, "[W4-VAE] wait_start t=%.3f\n", tail_clock_ms());
        {
            std::lock_guard<std::mutex> lk(mu_);
            dit_active_       = false;
            vae_release_gate_ = true;
        }
        cv_vae_.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return stop_ || (vae_in_flight_ == 0u && tx_in_flight_ == 0u); });
        }
        const auto t_all_done = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lk(mu_);
        const double total_tail_ms = std::chrono::duration<double, std::milli>(
            t_all_done - t_dit_done).count();
        double raw_vae_tail_ms = total_tail_ms;
        if (vae_done_recorded_) {
            raw_vae_tail_ms = std::chrono::duration<double, std::milli>(t_vae_done_ - t_dit_done).count();
            raw_vae_tail_ms = std::clamp(raw_vae_tail_ms, 0.0, total_tail_ms);
        }
        tel_.vae_exposed_tail_ms    = std::min(tel_.vae_sum_ms, raw_vae_tail_ms);
        tel_.vae_hidden_ms          = std::max(0.0, tel_.vae_sum_ms - tel_.vae_exposed_tail_ms);
        tel_.stream_exposed_tail_ms = std::max(0.0, total_tail_ms - tel_.vae_exposed_tail_ms);
        ctrl_fd_       = -1;
        ctrl_write_mu_ = nullptr;
        return tel_;
    }

private:
    struct LatentTask {
        uint32_t           image_id = 0u;
        uint32_t           h_lat    = 0u;
        uint32_t           w_lat    = 0u;
        std::vector<float> latent;
    };

    struct DecodedRgbTask {
        uint32_t             image_id  = 0u;
        double               vae_ms    = 0.0;
        uint32_t             gpu_nans  = 0u;
        bool                 is_u8_chw = true;
        TailPng              png;
        std::vector<uint8_t> chw_u8;
        std::vector<float>   chw_f32;
    };

    void vae_worker_loop() {

        if (hf::cpu_aff::vae_tail_fix_enabled()) {
            (void)hf::cpu_aff::restore_allowed_mask_unconditional();
        } else {
            (void)hf::cpu_aff::pin_this_thread(hf::cpu_aff::ThreadRole::VAE_WORKER, 0u);
            (void)hf::cpu_aff::set_thread_background_nice(4);
        }

        auto deliver_decoded = [&](DecodedRgbTask &&dt, bool ok, bool dit_run) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                tel_.vae_sum_ms += dt.vae_ms;
                tel_.nonfinite_count += dt.gpu_nans;
                if (dit_run) ++tel_.vae_dit_overlap_images;
                if (ok) {
                    ++tel_.images_decoded;
                    ++tx_in_flight_;
                    tx_q_.push_back(std::move(dt));
                } else {
                    tel_.all_ok = false;
                }
                if (vae_in_flight_ > 0u) --vae_in_flight_;
                if (vae_in_flight_ == 0u) {
                    t_vae_done_ = std::chrono::steady_clock::now();
                    vae_done_recorded_ = true;
                }
            }
            cv_tx_.notify_one();
            cv_done_.notify_all();
        };

        bool deferred_delivered = false;
        OnDeferredCompleteFn on_deferred = [&](DeferredVaeResult &&res) {
            deferred_delivered = true;
            DecodedRgbTask dt{};
            dt.image_id  = res.image_id;
            dt.vae_ms    = res.vae_ms;
            dt.gpu_nans  = res.nan_count;
            dt.is_u8_chw = true;
            dt.chw_u8    = std::move(res.chw_u8);
            deliver_decoded(std::move(dt), res.ok, res.dit_still_running);
        };

        auto flush_pending_guaranteed = [&](bool &pending_flag) {
            if (!pending_flag) return;
            deferred_delivered = false;
            if (flush_pipelined_fn_) {
                flush_pipelined_fn_(on_deferred);
            }
            if (!deferred_delivered) {

                DecodedRgbTask fail_dt{};
                deliver_decoded(std::move(fail_dt), false, false);
            }
            pending_flag = false;
        };

        HasNextReadyFn has_next_ready = [&]() -> bool {
            std::lock_guard<std::mutex> lk(mu_);
            return !stop_ && vae_release_gate_ && !vae_q_.empty();
        };

        bool has_pending = false;
        for (;;) {
            LatentTask lt{};
            bool dit_still_running = false;
            bool last_png = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (has_pending && (stop_ || vae_q_.empty() || !vae_release_gate_)) {
                    lk.unlock();
                    flush_pending_guaranteed(has_pending);
                    lk.lock();
                }
                cv_vae_.wait(lk, [&]() {
                    return stop_ || (!vae_q_.empty() && vae_release_gate_);
                });
                if (stop_ && vae_q_.empty()) {
                    lk.unlock();
                    flush_pending_guaranteed(has_pending);
                    return;
                }
                if (!vae_release_gate_ && !stop_) continue;
                lt = std::move(vae_q_.front());
                vae_q_.pop_front();
                dit_still_running = dit_active_;
                const bool tile_vpng_all = stream_all_png_tile_.load(std::memory_order_acquire);
                last_png = (codec_ == FastStreamCodec::PNG_RLE_MT) &&
                           (tile_vpng_all || (!dit_active_ && submitted_count_ == total_images_ && vae_q_.empty()));
            }

            DecodedRgbTask dt{};
            dt.image_id = lt.image_id;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!free_u8_bufs_.empty()) {
                    dt.chw_u8 = std::move(free_u8_bufs_.back());
                    free_u8_bufs_.pop_back();
                }
            }
            if (tail_trace_enabled()) std::fprintf(stderr, "[W4-VAE] pop img=%u busy=%d t=%.3f\n",
                                                   lt.image_id, int(dit_still_running), tail_clock_ms());
            const auto tv0 = std::chrono::steady_clock::now();
            bool ok = false;
            bool deferred = false;
            if (decode_u8_pipelined_fn_) {
                dt.is_u8_chw = true;
                const bool had_pending = has_pending;
                deferred_delivered = false;
                ok = decode_u8_pipelined_fn_(lt.image_id, lt.latent, lt.h_lat, lt.w_lat,
                                             dit_still_running, has_next_ready, on_deferred,
                                             dt.chw_u8, dt.gpu_nans, deferred, last_png ? &dt.png : nullptr);
                if (had_pending && !deferred_delivered) {

                    bool stale_pending = true;
                    flush_pending_guaranteed(stale_pending);
                }
                has_pending = deferred;
            } else if (decode_u8_fn_) {
                dt.is_u8_chw = true;
                ok = decode_u8_fn_(lt.image_id, lt.latent, lt.h_lat, lt.w_lat,
                                   dit_still_running, dt.chw_u8, dt.gpu_nans);
            } else if (decode_f32_fn_) {
                dt.is_u8_chw = false;
                ok = decode_f32_fn_(lt.image_id, lt.latent, lt.h_lat, lt.w_lat, dt.chw_f32);
            }
            dt.vae_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();

            { std::vector<float>().swap(lt.latent); }

            if (!deferred) {
                deliver_decoded(std::move(dt), ok, dit_still_running);
            }
        }
    }

    void encode_and_tx_loop() {
        if (hf::cpu_aff::vae_tail_fix_enabled()) {
            (void)hf::cpu_aff::restore_allowed_mask_unconditional();
        } else {
            (void)hf::cpu_aff::pin_this_thread(hf::cpu_aff::ThreadRole::ADALN_PRECOMP, 0u);
            (void)hf::cpu_aff::set_thread_background_nice(4);
        }
        std::vector<uint8_t> rgb24_buf;
        std::vector<uint8_t> wire_buf;
        for (;;) {
            DecodedRgbTask dt{};
            uint32_t jid = 0u, bseed = 0u, w = 0u, h = 0u;
            int fd = -1;
            std::mutex *wmu = nullptr;
            FastStreamCodec codec = FastStreamCodec::PNG_RLE_MT;
            std::chrono::steady_clock::time_point t0_job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_tx_.wait(lk, [&]() { return stop_ || !tx_q_.empty(); });
                if (stop_ && tx_q_.empty()) return;
                dt     = std::move(tx_q_.front());
                tx_q_.pop_front();
                jid    = job_id_;
                bseed  = base_seed_;
                w      = width_px_;
                h      = height_px_;
                fd     = ctrl_fd_;
                wmu    = ctrl_write_mu_;
                codec  = codec_;
                t0_job = t_job0_;
            }

            const auto te0 = std::chrono::steady_clock::now();
            uint32_t f32_nans = 0u;
            uint32_t crc = 0u;
            bool ok = true;
            const bool is_png_codec =
                (codec == FastStreamCodec::PNG_RLE_MT || codec == FastStreamCodec::PNG_L1_MT);
            const bool packed = !dt.png.bytes.empty();
            if (packed) {
                wire_buf.swap(dt.png.bytes);
                crc = dt.png.crc;
            } else if (dt.is_u8_chw && is_png_codec) {

                ok = png_pool_.encode_chw_u8(dt.chw_u8.data(), w, h, codec, wire_buf, &crc);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (free_u8_bufs_.size() < 3u && !dt.chw_u8.empty()) {
                        free_u8_bufs_.push_back(std::move(dt.chw_u8));
                    } else {
                        std::vector<uint8_t>().swap(dt.chw_u8);
                    }
                }
            } else {
                if (dt.is_u8_chw) {
                    chw_u8_to_hwc_rgb24_fast(dt.chw_u8.data(), w, h, rgb24_buf);
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (free_u8_bufs_.size() < 3u && !dt.chw_u8.empty()) {
                            free_u8_bufs_.push_back(std::move(dt.chw_u8));
                        } else {
                            std::vector<uint8_t>().swap(dt.chw_u8);
                        }
                    }
                } else {
                    ok = chw_f32_to_hwc_rgb24_fast(dt.chw_f32.data(), w, h, rgb24_buf, &f32_nans);
                    { std::vector<float>().swap(dt.chw_f32); }
                }
                if (ok) {
                    ok = png_pool_.encode(rgb24_buf.data(), w, h, codec, wire_buf, &crc);
                }
            }
            const double enc_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - te0).count();

            double send_ms = 0.0;
            double sent_elapsed_ms = 0.0;
            if (ok && fd >= 0) {
                const double t_hdr_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0_job).count();
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(3)
                    << "{\"event\":\"image\",\"job_id\":" << jid
                    << ",\"index\":" << dt.image_id
                    << ",\"seed\":" << (bseed + dt.image_id)
                    << ",\"width\":" << w
                    << ",\"height\":" << h
                    << ",\"format\":\"" << fast_wire_format_name(codec) << "\""
                    << ",\"codec\":\"" << fast_codec_profile_name(codec) << "\""
                    << ",\"bytes\":" << wire_buf.size()
                    << ",\"crc32\":" << crc
                    << ",\"vae_ms\":" << dt.vae_ms
                    << ",\"encode_ms\":" << enc_ms
                    << ",\"t_ms\":" << t_hdr_ms << "}\n";
                const std::string hdr = oss.str();

                const auto ts0 = std::chrono::steady_clock::now();
                if (wmu) {
                    std::lock_guard<std::mutex> wlk(*wmu);
                    ok = send_iov_all(fd, hdr.data(), hdr.size(), wire_buf.data(), wire_buf.size());
                } else {
                    ok = send_iov_all(fd, hdr.data(), hdr.size(), wire_buf.data(), wire_buf.size());
                }
                const auto ts1 = std::chrono::steady_clock::now();
                send_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                sent_elapsed_ms = std::chrono::duration<double, std::milli>(ts1 - t0_job).count();
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                if (tail_trace_enabled()) std::fprintf(stderr,
                    "[W4-VAE] tx img=%u vae=%.3f encode=%.3f write=%.3f bytes=%zu t=%.3f\n",
                    dt.image_id, dt.vae_ms, enc_ms, send_ms, wire_buf.size(), tail_clock_ms());
                tel_.nonfinite_count += f32_nans;
                tel_.encode_sum_ms   += enc_ms;
                tel_.send_sum_ms     += send_ms;
                if (ok) {
                    ++tel_.images_streamed;
                    tel_.total_wire_bytes += static_cast<uint64_t>(wire_buf.size());
                    if (tel_.first_image_sent_ms <= 0.0) {
                        tel_.first_image_sent_ms = sent_elapsed_ms;
                    }
                } else {
                    tel_.all_ok = false;
                }
                if (packed) {
                    wire_buf.swap(dt.png.bytes);
                    if (free_u8_bufs_.size() < 3u) free_u8_bufs_.push_back(std::move(dt.png.bytes));
                }
                if (tx_in_flight_ > 0u) --tx_in_flight_;
            }
            cv_done_.notify_all();
        }
    }

    PersistentFastPngPool                 png_pool_;
    DecodeU8Fn                            decode_u8_fn_;
    DecodeU8PipelinedFn                   decode_u8_pipelined_fn_;
    FlushPipelinedFn                      flush_pipelined_fn_;
    DecodeF32Fn                           decode_f32_fn_;
    mutable std::mutex                    mu_;
    std::condition_variable               cv_vae_;
    std::condition_variable               cv_tx_;
    std::condition_variable               cv_done_;
    std::deque<LatentTask>                vae_q_;
    std::deque<DecodedRgbTask>            tx_q_;
    std::vector<std::vector<uint8_t>>     free_u8_bufs_;
    uint32_t                              vae_in_flight_        = 0u;
    uint32_t                              tx_in_flight_         = 0u;
    uint32_t                              submitted_count_      = 0u;
    bool                                  stop_                 = false;
    bool                                  dit_active_           = false;
    V7VaeSchedule                         vae_sched_            = V7VaeSchedule::DRAIN;
    bool                                  vae_release_gate_     = true;
    uint64_t                              drain_release_events_ = 0u;
    int                                   ctrl_fd_       = -1;
    std::mutex                           *ctrl_write_mu_ = nullptr;
    uint32_t                              job_id_        = 0u;
    uint32_t                              base_seed_     = 0u;
    uint32_t                              width_px_      = 0u;
    uint32_t                              height_px_     = 0u;
    uint32_t                              total_images_  = 0u;
    FastStreamCodec                       codec_         = FastStreamCodec::PNG_RLE_MT;
    std::chrono::steady_clock::time_point t_job0_;
    std::chrono::steady_clock::time_point t_vae_done_;
    bool                                  vae_done_recorded_ = false;
    std::atomic<bool>                     stream_all_png_tile_{false};
    V7TailTelemetry                       tel_{};
    std::thread                           vae_thr_;
    std::thread                           tx_thr_;
};
#endif

}
}

#endif
