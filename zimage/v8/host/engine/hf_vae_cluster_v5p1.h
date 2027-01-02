#ifndef HF_VAE_CLUSTER_V5P1_H
#define HF_VAE_CLUSTER_V5P1_H
#ifndef HF_VAE_CLUSTER_V5_H
#  define HF_VAE_CLUSTER_V5_H
#endif
#ifndef HF_VAE_CLUSTER_V4_H
#  define HF_VAE_CLUSTER_V4_H
#endif

#include "hf_cpu_affinity_v5p2.h"
#include "hf_tcp_transport_v5p1.h"
#include "hf_zero_bubble_planner_v5.h"

#if defined(__ANDROID__)
#  include "hf_vae_ocl.h"
#endif
#include "vae_overlap_fast_stream.h"
#include "hf_vae_tile_v6.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#  include <arm_neon.h>
#endif

#ifndef HF_STREAM_USE_ZLIB
#  define HF_STREAM_USE_ZLIB 0
#endif

#if HF_STREAM_USE_ZLIB
#  include <zlib.h>
#endif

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
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace hf {

static constexpr int      kVaeMaxRanks          = 8;
static constexpr uint32_t kVaeBcastLatentTag    = 0x564C4154u;
static constexpr uint32_t kVaeBcastLatentF16Tag = 0x564C3136u;
static constexpr uint32_t kVaeStripU8ChwTag     = 0x56535538u;
static constexpr uint32_t kVaeStripF32ChwTag    = 0x56534633u;

static constexpr uint32_t kVaeFlagFusedMidStrip = (1u << 0);
static constexpr uint32_t kVaeFlagWireF32       = (1u << 1);
static constexpr uint32_t kVaeFlagWireFp16      = (1u << 2);
static constexpr uint32_t kVaeFlagDitActive     = (1u << 3);
static constexpr uint32_t kVaeFlagStaggerDrain  = (1u << 4);
static constexpr uint32_t kVaeFlagTailBurst     = (1u << 5);

static constexpr uint32_t kVaeFlagPngCore    = 1u << 6;
static constexpr uint32_t kVaePngCoreTag     = 0x56504e47u;
static constexpr uint32_t kVaePrewarmPingTag = 0x5650574du;

struct __attribute__((packed, aligned(8))) VaePrewarmPingHdr {
    uint32_t magic     = kVaePrewarmPingTag;
    uint32_t seq_id    = 1u;
    uint32_t num_ranks = 4u;
    uint32_t flags     = 0u;
};
static_assert(sizeof(VaePrewarmPingHdr) == 16u, "VaePrewarmPingHdr must remain 16 bytes");

enum class VaeWireRgbFmt : uint32_t {
    U8_RGB_CHW   = 0u,
    FP32_EXACT   = 1u,
    FP16_OUTLIER = 2u,
};

inline VaeWireRgbFmt parse_vae_wire_rgb_fmt_env() {
    const char *e = std::getenv("HF_VAE_WIRE_FMT");
    if (!e || e[0] == '\0') return VaeWireRgbFmt::U8_RGB_CHW;
    if (std::strcmp(e, "f32") == 0 || std::strcmp(e, "fp32") == 0 || std::strcmp(e, "F32") == 0) {
        return VaeWireRgbFmt::FP32_EXACT;
    }
    if (std::strcmp(e, "fp16") == 0 || std::strcmp(e, "fp16_outlier") == 0) {
        return VaeWireRgbFmt::FP16_OUTLIER;
    }
    return VaeWireRgbFmt::U8_RGB_CHW;
}

struct __attribute__((packed, aligned(8))) VaeLatentBcastHdr {
    uint32_t magic    = kVaeBcastLatentTag;
    uint32_t image_id = 0u;
    uint32_t h_lat    = 128u;
    uint32_t w_lat    = 128u;
    uint32_t y0_lat   = 0u;
    uint32_t y1_lat   = 48u;
    uint32_t cy0_lat  = 8u;
    uint32_t cy1_lat  = 40u;
};
static_assert(sizeof(VaeLatentBcastHdr) == 32u, "VaeLatentBcastHdr must be 32 bytes");

struct __attribute__((packed, aligned(8))) VaeLatentBcastF16Hdr {
    uint32_t magic     = kVaeBcastLatentF16Tag;
    uint32_t image_id  = 0u;
    uint32_t h_lat     = 128u;
    uint32_t w_lat     = 128u;
    uint32_t y0_lat    = 0u;
    uint32_t y1_lat    = 48u;
    uint32_t cy0_lat   = 8u;
    uint32_t cy1_lat   = 40u;
    uint32_t flags     = kVaeFlagFusedMidStrip;
    uint32_t num_ranks = 4u;
};
static_assert(sizeof(VaeLatentBcastF16Hdr) == 40u, "VaeLatentBcastF16Hdr must be 40 bytes");

struct __attribute__((packed, aligned(8))) VaeMidStripHdr {
    uint32_t image_id       = 0u;
    uint32_t h_strip_lat    = 48u;
    uint32_t w_lat          = 128u;
    uint32_t core_y0_lat    = 8u;
    uint32_t core_y1_lat    = 40u;
    uint32_t full_h_lat     = 128u;
    float    init_gn_64[64] = {};
};
static_assert(sizeof(VaeMidStripHdr) == 280u, "VaeMidStripHdr must be 280 bytes");

struct __attribute__((packed, aligned(8))) VaeStripReplyHdr {
    uint32_t magic        = kVaeStripU8ChwTag;
    uint32_t rank         = 0u;
    uint32_t h_core_out   = 256u;
    uint32_t w_out        = 1024u;
    uint32_t nan_count    = 0u;
    float    gpu_strip_ms = 0.0f;
};
static_assert(sizeof(VaeStripReplyHdr) == 24u, "VaeStripReplyHdr must be 24 bytes");

struct VaePngCoreHdr {
    VaeStripReplyHdr strip;
    uint32_t adler = 0u;
    uint32_t raw_bytes = 0u;
};
static_assert(sizeof(VaePngCoreHdr) == 32u, "Unexpected PNG core header");

inline bool vae_import_png_core(v7_tail::PersistentFastPngPool &dst, const HfWireHeader &sh,
                                const std::vector<uint8_t> &raw, uint32_t id, uint32_t r,
                                uint32_t w, uint32_t rows, float &gpu_ms,
                                uint32_t num_cores = v7_tail::PersistentFastPngPool::kMaxBands) {
    if (sh.msg_type != HF_WIRE_MSG_VAE_STRIP || sh.image_id != id || sh.src_rank != r ||
        sh.rows != 3u * rows || sh.cols != w || raw.size() < sizeof(VaeStripReplyHdr)) return false;
    VaeStripReplyHdr rh{};
    std::memcpy(&rh, raw.data(), sizeof(rh));
    if (rh.nan_count || rh.rank != r || rh.h_core_out != rows || rh.w_out != w || sh.block_id != rh.magic)
        return false;
    gpu_ms = rh.gpu_strip_ms;
    if (rh.magic == kVaePngCoreTag && raw.size() >= sizeof(VaePngCoreHdr)) {
        VaePngCoreHdr ph{};
        std::memcpy(&ph, raw.data(), sizeof(ph));
        return ph.raw_bytes == raw.size() - sizeof(ph) &&
               dst.import_core(r, raw.data() + sizeof(ph), ph.raw_bytes, ph.adler, w, rows);
    }
    return rh.magic == kVaeStripU8ChwTag && raw.size() == sizeof(rh) + 3u * size_t(rows) * w &&
           dst.encode_core(r, raw.data() + sizeof(rh), w, rows, num_cores);
}

struct VaeStripLayout {
    int y0 = 0, y1 = 0, cy0 = 0, cy1 = 0, core_h = 0;
    int h_strip() const { return y1 - y0; }
};

inline uint16_t vae_f32_to_f16(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4u);
    const uint32_t s = (x >> 16) & 0x8000u;
    const int e = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(s);
        const uint32_t m_sub = (m | 0x800000u) >> static_cast<uint32_t>(1 - e);
        return static_cast<uint16_t>(s | ((m_sub + 0x1000u) >> 13));
    }
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    const uint32_t rounded = (static_cast<uint32_t>(e) << 10) + ((m + 0x1000u) >> 13);
    if (rounded >= 0x7C00u) return static_cast<uint16_t>(s | 0x7BFFu);
    return static_cast<uint16_t>(s | rounded);
}

inline void vae_unscale_lat_nchw_f32_to_nhwc_f16(const float *lat_nchw,
                                                 int H_lat, int W_lat,
                                                 uint16_t *out_nhwc_f16) {
    const size_t hw = static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat);
    constexpr float kInvScale = 1.0f / 0.3611f;
    constexpr float kShift    = 0.1159f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const float32x4_t v_sc = vdupq_n_f32(kInvScale);
    const float32x4_t v_sh = vdupq_n_f32(kShift);

    size_t p = 0u;
    for (; p + 4u <= hw; p += 4u) {
        auto load4 = [&](size_t c) {
            const auto x = vld1q_f32(lat_nchw + c * hw + p);
            return vreinterpret_u16_f16(vcvt_f16_f32(vfmaq_f32(v_sh, x, v_sc)));
        };
        for (size_t c = 0u; c < 16u; c += 4u) {
            const auto ab = vzip_u16(load4(c), load4(c + 1u));
            const auto cd = vzip_u16(load4(c + 2u), load4(c + 3u));
            for (size_t i = 0u; i < 2u; ++i) {
                const auto xy = vzip_u32(vreinterpret_u32_u16(ab.val[i]), vreinterpret_u32_u16(cd.val[i]));
                uint16_t *dst = out_nhwc_f16 + (p + 2u * i) * 16u + c;
                vst1_u16(dst, vreinterpret_u16_u32(xy.val[0]));
                vst1_u16(dst + 16u, vreinterpret_u16_u32(xy.val[1]));
            }
        }
    }
    for (; p < hw; ++p) {
        for (size_t c = 0u; c < 16u; c += 4u) {
            const float x[4] = {lat_nchw[c * hw + p], lat_nchw[(c + 1u) * hw + p],
                                lat_nchw[(c + 2u) * hw + p], lat_nchw[(c + 3u) * hw + p]};
            const auto vf = vfmaq_f32(v_sh, vld1q_f32(x), v_sc);
            vst1_u16(out_nhwc_f16 + p * 16u + c, vreinterpret_u16_f16(vcvt_f16_f32(vf)));
        }
    }
#else
    for (size_t p = 0u; p < hw; ++p) {
        uint16_t *dst = out_nhwc_f16 + p * 16u;
        for (size_t c = 0u; c < 16u; ++c) {
            dst[c] = vae_f32_to_f16(lat_nchw[c * hw + p] * kInvScale + kShift);
        }
    }
#endif
}

inline const std::array<float, 256> &vae_u8_to_f32_lut() {
    static const std::array<float, 256> kLut = []() {
        std::array<float, 256> t{};
        for (size_t i = 0u; i < 256u; ++i) {
            t[i] = static_cast<float>(i) * (2.0f / 255.0f) - 1.0f;
        }
        return t;
    }();
    return kLut;
}

inline void vae_u8_chw_strip_to_f32_chw(const uint8_t *strip_u8_chw,
                                        float *dst_rgb_chw,
                                        size_t full_plane,
                                        size_t y_dst,
                                        size_t h_c,
                                        size_t W_out) {
    const size_t strip_plane = h_c * W_out;
    const auto &lut = vae_u8_to_f32_lut();
#if defined(__aarch64__) || defined(__ARM_NEON)
    const float32x4_t v_scale = vdupq_n_f32(2.0f / 255.0f);
    const float32x4_t v_bias  = vdupq_n_f32(-1.0f);
#endif
    for (size_t c = 0u; c < 3u; ++c) {
        const uint8_t *src = strip_u8_chw + c * strip_plane;
        float *dst = dst_rgb_chw + c * full_plane + y_dst * W_out;
        size_t i = 0u;
#if defined(__aarch64__) || defined(__ARM_NEON)
        for (; i + 16u <= strip_plane; i += 16u) {
            const uint8x16_t u8 = vld1q_u8(src + i);
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(u8));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(u8));
            vst1q_f32(dst + i +  0u, vfmaq_f32(v_bias, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),  v_scale));
            vst1q_f32(dst + i +  4u, vfmaq_f32(v_bias, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), v_scale));
            vst1q_f32(dst + i +  8u, vfmaq_f32(v_bias, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),  v_scale));
            vst1q_f32(dst + i + 12u, vfmaq_f32(v_bias, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), v_scale));
        }
#endif
        for (; i < strip_plane; ++i) {
            dst[i] = lut[src[i]];
        }
    }
}

inline void vae_merge_gn32_strips_chan(const float *const *loc_mv_ptrs,
                                       const int *core_rows,
                                       int num_ranks,
                                       float global_mean_rstd[64]) {
    if (!loc_mv_ptrs || !core_rows || num_ranks <= 0) {
        for (int g = 0; g < 32; ++g) {
            global_mean_rstd[g]      = 0.0f;
            global_mean_rstd[32 + g] = 1.0f;
        }
        return;
    }
    for (int g = 0; g < 32; ++g) {
        double n_valid = 0.0;
        double m_glob = 0.0;
        for (int r = 0; r < num_ranks; ++r) {
            if (!loc_mv_ptrs[r] || core_rows[r] <= 0) continue;
            const double mr = static_cast<double>(loc_mv_ptrs[r][g]);
            const double vr = static_cast<double>(loc_mv_ptrs[r][32 + g]);
            if (!std::isfinite(mr) || !std::isfinite(vr)) continue;
            const double nr = static_cast<double>(core_rows[r]);
            n_valid += nr;
            m_glob  += nr * mr;
        }
        if (n_valid <= 0.0 || !std::isfinite(m_glob)) {
            global_mean_rstd[g]      = 0.0f;
            global_mean_rstd[32 + g] = 1.0f;
            continue;
        }
        m_glob /= n_valid;
        if (!std::isfinite(m_glob)) {
            global_mean_rstd[g]      = 0.0f;
            global_mean_rstd[32 + g] = 1.0f;
            continue;
        }
        double v_glob = 0.0;
        for (int r = 0; r < num_ranks; ++r) {
            if (!loc_mv_ptrs[r] || core_rows[r] <= 0) continue;
            const double mr = static_cast<double>(loc_mv_ptrs[r][g]);
            const double vr_raw = static_cast<double>(loc_mv_ptrs[r][32 + g]);
            if (!std::isfinite(mr) || !std::isfinite(vr_raw)) continue;
            const double dm = mr - m_glob;
            const double vr = (vr_raw > 0.0) ? vr_raw : 0.0;
            v_glob += static_cast<double>(core_rows[r]) * (vr + dm * dm);
        }
        v_glob = (std::isfinite(v_glob) && v_glob > 0.0) ? (v_glob / n_valid) : 0.0;
        const double rstd = 1.0 / std::sqrt(v_glob + 1e-6);
        global_mean_rstd[g]      = static_cast<float>(m_glob);
        global_mean_rstd[32 + g] = (std::isfinite(rstd) && rstd > 0.0) ? static_cast<float>(rstd) : 1.0f;
    }
}

struct VaeWeightedStripPlan {
    int                                      num_ranks     = 4;
    int                                      H_lat         = 0;
    int                                      W_lat         = 0;
    int                                      eff_ov_lat    = 8;
    std::array<VaeStripLayout, kVaeMaxRanks> strips{};
    std::array<float, kVaeMaxRanks>          rank_speeds{};
    std::array<double, kVaeMaxRanks>         est_rank_ms{};
    double                                   max_rank_ms   = 0.0;
    double                                   avg_rank_ms   = 0.0;
    double                                   imbalance_pct = 0.0;
    int                                      max_strip_px  = 0;
    int                                      max_core_px   = 0;
    bool                                     valid         = false;
};

inline bool vae_strip_vram_ok(int core_h, int halo_sides, int ov, int H_lat, int W_lat) {
    if (core_h < 2 || (core_h & 1) != 0 || W_lat < 2 || (W_lat & 1) != 0) return false;
    const int hs = std::min(H_lat, core_h + halo_sides * ov);
    if (hs <= 0 || (hs & 1) != 0) return false;
    if (hs * W_lat > 58 * 128) return false;

    const int eff_s_ov = std::min(ov, 7);
    const int kept_u3  = std::min(hs, core_h + halo_sides * eff_s_ov);
    const int h_u2     = kept_u3 * 2;
    const int kept_u2  = std::min(h_u2, core_h * 2 + halo_sides * 6);
    const int h_u1     = kept_u2 * 2;
    const int kept_u1  = std::min(h_u1, core_h * 4 + halo_sides * 4);
    const int h_u0     = kept_u1 * 2;
    if ((h_u0 & 7) != 0) return false;

    constexpr size_t kBuf0Cap = 192u * 1024u * 1024u;
    constexpr size_t kBuf1Cap =  48u * 1024u * 1024u;
    constexpr size_t kOutPxCap = 384u * 1024u;

    const size_t s3_b  = static_cast<size_t>(hs) * static_cast<size_t>(W_lat) * 512u * 2u;
    const size_t s2_b  = static_cast<size_t>(h_u2) * static_cast<size_t>(W_lat * 2) * 512u * 2u;
    const size_t s1_b  = static_cast<size_t>(h_u1) * static_cast<size_t>(W_lat * 4) * 256u * 2u;
    const size_t q0_b  = static_cast<size_t>(h_u0 / 2) * static_cast<size_t>(W_lat * 8) * 128u * 2u;
    const size_t out_p = static_cast<size_t>(core_h * 8) * static_cast<size_t>(W_lat * 8);

    return (2u * s3_b <= kBuf0Cap) &&
           (s2_b <= kBuf1Cap) && (s2_b <= kBuf0Cap) &&
           (s1_b <= kBuf1Cap) && (4u * s1_b <= kBuf0Cap) &&
           (q0_b <= kBuf1Cap) && (4u * q0_b <= kBuf0Cap) &&
           (out_p <= kOutPxCap);
}

inline double vae_estimate_rank_work_units_ms(int core_h, int halo_sides, int ov, int H_lat, int W_lat) {
    const double w_scale  = static_cast<double>(W_lat) / 128.0;
    const double hw_scale = (static_cast<double>(H_lat) * static_cast<double>(W_lat)) / 16384.0;
    const double ov_scale = static_cast<double>(ov) / 8.0;
    const double s        = static_cast<double>(halo_sides);
    const double mid_fixed = 57.1 * hw_scale;
    const double mid_rows  = static_cast<double>(std::min(H_lat, core_h + halo_sides * (ov + 2)));
    const double mid_var   = 1.59 * mid_rows * w_scale;
    const double strip_var = (14.40 * static_cast<double>(core_h) + 46.8 * s * ov_scale) * w_scale;
    const double launch_ms = 24.0;
    return mid_fixed + mid_var + strip_var + launch_ms;
}

inline double vae_estimate_tile_rank_work_units_ms(int core_h, int halo_sides, int ov, int H_lat, int W_lat) {
    const double w_scale    = static_cast<double>(W_lat) / 128.0;
    const double ov_scale   = static_cast<double>(ov) / 8.0;
    const double s          = static_cast<double>(halo_sides);
    const double h_tile     = static_cast<double>(std::min(H_lat, core_h + halo_sides * ov));
    const double tile_area  = (h_tile * static_cast<double>(W_lat)) / 16384.0;
    const double mid_linear = 36.0 * tile_area;
    const double mid_attn   = 28.0 * tile_area * tile_area;
    const double strip_var  = (14.40 * static_cast<double>(core_h) + 46.8 * s * ov_scale) * w_scale;
    const double launch_ms  = 26.0;
    return mid_linear + mid_attn + strip_var + launch_ms;
}

static constexpr float kVaeSpeedV81Steady     = 1.18f;
static constexpr float kVaeSpeedV79CoolSteady = 1.00f;
static constexpr float kVaeSpeedV79WarmR3     = 0.90f;

inline std::array<float, kVaeMaxRanks> default_vae_rank_speeds(int num_ranks,
                                                               uint32_t v81_mask = 0x2u,
                                                               int warm_rank = 3) {
    std::array<float, kVaeMaxRanks> spd{};
    spd.fill(kVaeSpeedV79CoolSteady);
    for (int r = 0; r < std::min(num_ranks, kVaeMaxRanks); ++r) {
        if ((v81_mask & (1u << static_cast<unsigned>(r))) != 0u) {
            spd[static_cast<size_t>(r)] = kVaeSpeedV81Steady;
        } else if (r == warm_rank) {
            spd[static_cast<size_t>(r)] = kVaeSpeedV79WarmR3;
        } else {
            spd[static_cast<size_t>(r)] = kVaeSpeedV79CoolSteady;
        }
    }
    if (const char *env = std::getenv("HF_VAE_RANK_SPEEDS")) {
        if (env[0] != '\0') {
            int idx = 0;
            const char *p = env;
            while (*p != '\0' && idx < std::min(num_ranks, kVaeMaxRanks)) {
                char *endp = nullptr;
                const float v = std::strtof(p, &endp);
                if (endp == p) break;
                if (std::isfinite(v) && v > 0.25f && v < 4.0f) {
                    spd[static_cast<size_t>(idx)] = v;
                }
                ++idx;
                p = endp;
                while (*p == ',' || *p == ' ' || *p == ';') ++p;
            }
        }
    }
    return spd;
}

inline VaeWeightedStripPlan plan_vae_nstrips_weighted(int num_ranks,
                                                      int H_lat, int W_lat,
                                                      int req_ov_lat = 8,
                                                      const float *rank_speeds_in = nullptr,
                                                      uint32_t v81_mask = 0x2u,
                                                      int warm_rank = 3,
                                                      bool tile_mode = false) {
    VaeWeightedStripPlan plan{};
    plan.num_ranks = num_ranks;
    plan.H_lat     = H_lat;
    plan.W_lat     = W_lat;
    if (num_ranks < 1 || num_ranks > kVaeMaxRanks ||
        H_lat < 2 * num_ranks || W_lat < 2 ||
        (H_lat & 1) != 0 || (W_lat & 1) != 0 ||
        H_lat * W_lat > 16384) {
        return plan;
    }

    int ov = std::max(0, req_ov_lat) & ~1;
    if (ov > (H_lat / 2)) ov = (H_lat / 2) & ~1;
    plan.eff_ov_lat = ov;

    auto spd = default_vae_rank_speeds(num_ranks, v81_mask, warm_rank);
    if (rank_speeds_in != nullptr) {
        for (int r = 0; r < num_ranks; ++r) {
            const float v = rank_speeds_in[r];
            spd[static_cast<size_t>(r)] = (std::isfinite(v) && v > 0.25f && v < 4.0f) ? v : 1.0f;
        }
    }
    plan.rank_speeds = spd;

    auto halo_sides_of = [&](int r) -> int {
        if (num_ranks <= 1) return 0;
        return (r == 0 || r == num_ranks - 1) ? 1 : 2;
    };

    std::array<int, kVaeMaxRanks> core_h{};
    for (int r = 0; r < num_ranks; ++r) core_h[static_cast<size_t>(r)] = 2;
    int rem_pairs = (H_lat / 2) - num_ranks;

    while (rem_pairs > 0) {
        int best_r = -1;
        double best_next_ms = 1e30;
        for (int r = 0; r < num_ranks; ++r) {
            const int cand = core_h[static_cast<size_t>(r)] + 2;
            const int hs_sides = halo_sides_of(r);
            if (!vae_strip_vram_ok(cand, hs_sides, ov, H_lat, W_lat)) continue;
            const double work = tile_mode
                ? vae_estimate_tile_rank_work_units_ms(cand, hs_sides, ov, H_lat, W_lat)
                : vae_estimate_rank_work_units_ms(cand, hs_sides, ov, H_lat, W_lat);
            const double pred_ms = work / static_cast<double>(spd[static_cast<size_t>(r)]);
            if (pred_ms < best_next_ms) {
                best_next_ms = pred_ms;
                best_r = r;
            }
        }
        if (best_r < 0) {

            if (num_ranks == 1) {
                core_h[0] = H_lat;
                rem_pairs = 0;
                break;
            }
            return plan;
        }
        core_h[static_cast<size_t>(best_r)] += 2;
        --rem_pairs;
    }

    int cur = 0;
    int max_sp = 0;
    int max_cp = 0;
    double max_ms = 0.0;
    double sum_ms = 0.0;
    bool ok = true;

    for (int r = 0; r < num_ranks; ++r) {
        const int ch   = core_h[static_cast<size_t>(r)];
        const int next = cur + ch;
        const int y0   = std::max(0, cur - ov);
        const int y1   = std::min(H_lat, next + ov);
        const int hs   = y1 - y0;
        const int cy0  = cur - y0;
        const int cy1  = next - y0;
        plan.strips[static_cast<size_t>(r)] = VaeStripLayout{y0, y1, cy0, cy1, ch};
        cur = next;

        const int sp = hs * W_lat;
        const int cp = ch * W_lat;
        if (sp > max_sp) max_sp = sp;
        if (cp > max_cp) max_cp = cp;

        const int s_sides = halo_sides_of(r);
        const double w_ms = tile_mode
            ? vae_estimate_tile_rank_work_units_ms(ch, s_sides, ov, H_lat, W_lat)
            : vae_estimate_rank_work_units_ms(ch, s_sides, ov, H_lat, W_lat);
        const double r_ms = w_ms / static_cast<double>(spd[static_cast<size_t>(r)]);
        plan.est_rank_ms[static_cast<size_t>(r)] = r_ms;
        if (r_ms > max_ms) max_ms = r_ms;
        sum_ms += r_ms;

        if (ch <= 0 || (ch & 1) != 0 || hs <= 0 || (hs & 1) != 0) ok = false;
        if (y0 < 0 || y1 > H_lat || (y0 & 1) != 0 || (y1 & 1) != 0) ok = false;
        if (cy0 < 0 || cy0 >= cy1 || cy1 > hs || (cy0 & 1) != 0 || (cy1 & 1) != 0) ok = false;
        if ((y0 + cy0) != (next - ch) || (y0 + cy1) != next) ok = false;
        if (num_ranks > 1 && !vae_strip_vram_ok(ch, s_sides, ov, H_lat, W_lat)) ok = false;
    }
    if (cur != H_lat) ok = false;

    plan.max_strip_px  = max_sp;
    plan.max_core_px   = max_cp;
    plan.max_rank_ms   = max_ms;
    plan.avg_rank_ms   = (num_ranks > 0) ? (sum_ms / static_cast<double>(num_ranks)) : 0.0;
    plan.imbalance_pct = (plan.avg_rank_ms > 1e-6) ? (100.0 * (max_ms / plan.avg_rank_ms - 1.0)) : 0.0;
    plan.valid         = ok;
    return plan;
}

inline VaeWeightedStripPlan plan_vae_4strips_weighted(int H_lat, int W_lat,
                                                      int req_ov_lat = 8,
                                                      int hub_rank = 1,
                                                      const float *rank_speeds = nullptr,
                                                      int warm_rank = 3) {
    const uint32_t v81_mask = (hub_rank >= 0 && hub_rank < 4) ? (1u << static_cast<unsigned>(hub_rank)) : 0x2u;
    const int eff_warm = (warm_rank >= 0 && warm_rank < 4 && warm_rank != hub_rank) ? warm_rank : -1;
    return plan_vae_nstrips_weighted(4, H_lat, W_lat, req_ov_lat, rank_speeds, v81_mask, eff_warm);
}

inline VaeWeightedStripPlan plan_vae_5strips_balanced(int H_lat, int W_lat,
                                                      int req_ov_lat = 8,
                                                      uint32_t v81_mask = ((1u << 1) | (1u << 3)),
                                                      const float *rank_speeds = nullptr,
                                                      int warm_rank = 4) {
    const int eff_warm = (warm_rank >= 0 && warm_rank < 5 && ((v81_mask & (1u << static_cast<unsigned>(warm_rank))) == 0u))
                         ? warm_rank : -1;
    return plan_vae_nstrips_weighted(5, H_lat, W_lat, req_ov_lat, rank_speeds, v81_mask, eff_warm);
}

inline std::array<VaeStripLayout, 4> plan_vae_4strips(int H_lat, int ov_lat = 8,
                                                      int W_lat = 128, int hub_rank = 1) {
    const auto wp = plan_vae_4strips_weighted(H_lat, W_lat, ov_lat, hub_rank, nullptr, 3);
    std::array<VaeStripLayout, 4> out{};
    if (wp.valid) {
        for (size_t r = 0u; r < 4u; ++r) out[r] = wp.strips[r];
        return out;
    }
    const auto bp = zb::plan_vae_4strips_balanced(H_lat, W_lat, ov_lat, hub_rank);
    if (bp.valid) {
        for (size_t r = 0u; r < 4u; ++r) {
            out[r] = VaeStripLayout{bp.strips[r].y0, bp.strips[r].y1,
                                    bp.strips[r].cy0, bp.strips[r].cy1, bp.strips[r].core_h};
        }
        return out;
    }

    const int eff_ov = std::min(ov_lat, std::max(0, H_lat / 2)) & ~1;
    const int base_h = (H_lat / 4) & ~1;
    int cur = 0;
    for (int r = 0; r < 4; ++r) {
        const int next = (r == 3) ? H_lat : (cur + base_h);
        const int y0 = std::max(0, cur - eff_ov);
        const int y1 = std::min(H_lat, next + eff_ov);
        out[static_cast<size_t>(r)] = VaeStripLayout{y0, y1, cur - y0, next - y0, next - cur};
        cur = next;
    }
    return out;
}

class VaeAdaptiveLoadBalancer {
public:
    void configure(int num_ranks, uint32_t v81_mask, int warm_rank = 3) {
        num_ranks_ = std::clamp(num_ranks, 1, kVaeMaxRanks);
        v81_mask_  = v81_mask;
        warm_rank_ = warm_rank;
        speeds_    = default_vae_rank_speeds(num_ranks_, v81_mask_, warm_rank_);
        enabled_   = true;
        if (const char *e = std::getenv("HF_VAE_ADAPTIVE_BALANCE")) {
            if (e[0] == '0' && e[1] == '\0') enabled_ = false;
        }
        samples_ = 0u;
    }

    void configure_drain(int num_ranks, uint32_t v81_mask, int warm_rank = 3) {
        configure(num_ranks, v81_mask, warm_rank);
        const char *env = std::getenv("HF_VAE_RANK_SPEEDS");
        if (!env || env[0] == '\0') {

            if (num_ranks_ >= 3) {
                speeds_[0] = std::min(1.30f, speeds_[0] * 1.08f);
                const int drain_busy_rk = (warm_rank_ >= 1 && warm_rank_ < num_ranks_)
                                              ? warm_rank_
                                              : (num_ranks_ - 1);
                const float busy_scale = (num_ranks_ == 3) ? 0.85f : 0.91f;
                speeds_[static_cast<size_t>(drain_busy_rk)] =
                    std::max(0.65f, speeds_[static_cast<size_t>(drain_busy_rk)] * busy_scale);
            }
        }
    }

    void set_speeds(const float *spd, int n) {
        if (!spd || n <= 0) return;
        for (int r = 0; r < std::min(n, num_ranks_); ++r) {
            if (std::isfinite(spd[r]) && spd[r] > 0.25f && spd[r] < 4.0f) {
                speeds_[static_cast<size_t>(r)] = spd[r];
            }
        }
    }

    const std::array<float, kVaeMaxRanks> &speeds() const { return speeds_; }
    uint32_t samples() const { return samples_; }

    VaeWeightedStripPlan plan(int H_lat, int W_lat, int ov_lat = 8, bool tile_mode = false) const {
        return plan_vae_nstrips_weighted(num_ranks_, H_lat, W_lat, ov_lat,
                                         speeds_.data(), v81_mask_, warm_rank_, tile_mode);
    }

    void observe(const VaeWeightedStripPlan &used_plan, const float *measured_gpu_ms, bool tile_mode = false) {
        if (!enabled_ || !measured_gpu_ms || used_plan.num_ranks != num_ranks_ || num_ranks_ <= 1) return;
        std::array<double, kVaeMaxRanks> obs_spd{};
        double sum_spd = 0.0;
        for (int r = 0; r < num_ranks_; ++r) {
            const double t = static_cast<double>(measured_gpu_ms[r]);
            if (!std::isfinite(t) || t < 5.0 || t > 30000.0) return;
            const int s_sides = (r == 0 || r == num_ranks_ - 1) ? 1 : 2;
            const double w = tile_mode
                ? vae_estimate_tile_rank_work_units_ms(
                      used_plan.strips[static_cast<size_t>(r)].core_h, s_sides,
                      used_plan.eff_ov_lat, used_plan.H_lat, used_plan.W_lat)
                : vae_estimate_rank_work_units_ms(
                      used_plan.strips[static_cast<size_t>(r)].core_h, s_sides,
                      used_plan.eff_ov_lat, used_plan.H_lat, used_plan.W_lat);
            obs_spd[static_cast<size_t>(r)] = w / t;
            sum_spd += obs_spd[static_cast<size_t>(r)];
        }
        if (sum_spd <= 1e-9) return;
        const double mean_spd = sum_spd / static_cast<double>(num_ranks_);
        const double alpha    = (samples_ < 2u) ? 0.35 : 0.25;
        for (int r = 0; r < num_ranks_; ++r) {
            const double norm = std::clamp(obs_spd[static_cast<size_t>(r)] / mean_spd, 0.50, 1.65);
            const double cur  = static_cast<double>(speeds_[static_cast<size_t>(r)]);
            const double next = (1.0 - alpha) * cur + alpha * norm;
            if (std::fabs(next - cur) >= 0.005) {
                speeds_[static_cast<size_t>(r)] = static_cast<float>(std::clamp(next, 0.50, 1.65));
            }
        }
        ++samples_;
    }

private:
    int                              num_ranks_ = 4;
    uint32_t                         v81_mask_  = 0x2u;
    int                              warm_rank_ = 3;
    bool                             enabled_   = true;
    uint32_t                         samples_   = 0u;
    std::array<float, kVaeMaxRanks>  speeds_{
        kVaeSpeedV79CoolSteady, kVaeSpeedV81Steady, kVaeSpeedV79CoolSteady, kVaeSpeedV79WarmR3,
        kVaeSpeedV81Steady, kVaeSpeedV79CoolSteady, kVaeSpeedV79CoolSteady, kVaeSpeedV79CoolSteady};
};

enum class CdspDdrWindow : uint32_t {
    IDLE_BURST      = 0u,
    WAIT_RX_OR_DRAIN= 1u,
    CDSP_ACTIVE_DIT = 2u,
};

class VaeCdspWindowTracker {
public:
    VaeCdspWindowTracker() {
        auto &h = hf::cpu_aff::local_dit_window_hooks();
        h.on_active_enter.store([]() noexcept { VaeCdspWindowTracker::instance().enter_cdsp_active_block(); },
                                std::memory_order_release);
        h.on_active_leave.store([]() noexcept { VaeCdspWindowTracker::instance().leave_cdsp_active_block(); },
                                std::memory_order_release);
        h.on_drain_enter.store([]() noexcept { VaeCdspWindowTracker::instance().enter_wait_rx_or_drain(); },
                               std::memory_order_release);
        h.on_drain_leave.store([]() noexcept { VaeCdspWindowTracker::instance().leave_wait_rx_or_drain(); },
                               std::memory_order_release);
    }

    static VaeCdspWindowTracker &instance() {
        static VaeCdspWindowTracker inst;
        return inst;
    }

    void enter_cdsp_active_block() noexcept {
        hooks_observed_.store(true, std::memory_order_relaxed);
        const uint32_t prev = active_dit_depth_.fetch_add(1u, std::memory_order_acq_rel);
        if (prev == 0u && drain_window_depth_.load(std::memory_order_acquire) == 0u) {
            state_.store(static_cast<uint32_t>(CdspDdrWindow::CDSP_ACTIVE_DIT), std::memory_order_release);
        }
    }

    void leave_cdsp_active_block() noexcept {
        const uint32_t prev = active_dit_depth_.fetch_sub(1u, std::memory_order_acq_rel);
        if (prev <= 1u) {
            if (prev == 0u) active_dit_depth_.store(0u, std::memory_order_release);
            if (drain_window_depth_.load(std::memory_order_acquire) > 0u) {
                set_state_and_notify(CdspDdrWindow::WAIT_RX_OR_DRAIN);
            } else {
                set_state_and_notify(CdspDdrWindow::IDLE_BURST);
            }
        }
    }

    void enter_wait_rx_or_drain() noexcept {
        hooks_observed_.store(true, std::memory_order_relaxed);
        drain_window_depth_.fetch_add(1u, std::memory_order_acq_rel);
        set_state_and_notify(CdspDdrWindow::WAIT_RX_OR_DRAIN);
    }

    void leave_wait_rx_or_drain() noexcept {
        const uint32_t prev = drain_window_depth_.fetch_sub(1u, std::memory_order_acq_rel);
        if (prev <= 1u) {
            if (prev == 0u) drain_window_depth_.store(0u, std::memory_order_release);
            if (active_dit_depth_.load(std::memory_order_acquire) > 0u) {
                state_.store(static_cast<uint32_t>(CdspDdrWindow::CDSP_ACTIVE_DIT), std::memory_order_release);
            } else {
                set_state_and_notify(CdspDdrWindow::IDLE_BURST);
            }
        }
    }

    void notify_dit_tail_burst() noexcept {
        hooks_observed_.store(true, std::memory_order_relaxed);
        active_dit_depth_.store(0u, std::memory_order_release);
        tail_burst_epoch_.fetch_add(1u, std::memory_order_acq_rel);
        set_state_and_notify(CdspDdrWindow::IDLE_BURST);
    }

    bool is_dit_job_active() const noexcept {
        return active_dit_depth_.load(std::memory_order_acquire) > 0u;
    }

    CdspDdrWindow current_window() const noexcept {
        return static_cast<CdspDdrWindow>(state_.load(std::memory_order_acquire));
    }

    bool hooks_observed() const noexcept {
        return hooks_observed_.load(std::memory_order_relaxed);
    }

    uint64_t tail_burst_epoch() const noexcept {
        return tail_burst_epoch_.load(std::memory_order_acquire);
    }

    bool wait_low_ddr_window(bool dit_active, uint32_t max_hold_us, uint32_t fallback_pace_us) {
        if (!dit_active) {
            green_hits_.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        const uint64_t ep0 = tail_burst_epoch_.load(std::memory_order_acquire);
        const CdspDdrWindow w = current_window();
        if (w == CdspDdrWindow::WAIT_RX_OR_DRAIN) {
            green_hits_.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        if (w == CdspDdrWindow::CDSP_ACTIVE_DIT) {
            if (max_hold_us == 0u) return false;
            pace_waits_.fetch_add(1u, std::memory_order_relaxed);
            std::unique_lock<std::mutex> lk(mu_);
            const bool woken = cv_.wait_for(lk, std::chrono::microseconds(max_hold_us), [&]() {
                const CdspDdrWindow cur = current_window();
                return cur != CdspDdrWindow::CDSP_ACTIVE_DIT ||
                       tail_burst_epoch_.load(std::memory_order_acquire) != ep0;
            });
            if (woken) green_hits_.fetch_add(1u, std::memory_order_relaxed);
            return woken;
        }

        if (!hooks_observed_.load(std::memory_order_relaxed) && fallback_pace_us > 0u) {
            pace_waits_.fetch_add(1u, std::memory_order_relaxed);
            std::unique_lock<std::mutex> lk(mu_);
            const bool woken = cv_.wait_for(lk, std::chrono::microseconds(fallback_pace_us), [&]() {
                return current_window() == CdspDdrWindow::WAIT_RX_OR_DRAIN ||
                       tail_burst_epoch_.load(std::memory_order_acquire) != ep0;
            });
            if (woken) green_hits_.fetch_add(1u, std::memory_order_relaxed);
            return woken;
        }
        green_hits_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    uint64_t green_window_hits() const noexcept { return green_hits_.load(std::memory_order_relaxed); }
    uint64_t stagger_pace_waits() const noexcept { return pace_waits_.load(std::memory_order_relaxed); }

    void reset_for_test() noexcept {
        active_dit_depth_.store(0u, std::memory_order_release);
        drain_window_depth_.store(0u, std::memory_order_release);
        hooks_observed_.store(false, std::memory_order_release);
        state_.store(static_cast<uint32_t>(CdspDdrWindow::IDLE_BURST), std::memory_order_release);
        green_hits_.store(0u, std::memory_order_relaxed);
        pace_waits_.store(0u, std::memory_order_relaxed);
    }

private:
    void set_state_and_notify(CdspDdrWindow st) noexcept {
        state_.store(static_cast<uint32_t>(st), std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
    }

    std::atomic<uint32_t>   state_{static_cast<uint32_t>(CdspDdrWindow::IDLE_BURST)};
    std::atomic<uint32_t>   active_dit_depth_{0u};
    std::atomic<uint32_t>   drain_window_depth_{0u};
    std::atomic<bool>       hooks_observed_{false};
    std::atomic<uint64_t>   tail_burst_epoch_{0u};
    std::atomic<uint64_t>   green_hits_{0u};
    std::atomic<uint64_t>   pace_waits_{0u};
    std::mutex              mu_;
    std::condition_variable cv_;
};

inline VaeCdspWindowTracker &vae_cdsp_window() {
    return VaeCdspWindowTracker::instance();
}

struct ScopedCdspActiveWindow {
    ScopedCdspActiveWindow() noexcept  { vae_cdsp_window().enter_cdsp_active_block(); }
    ~ScopedCdspActiveWindow() noexcept { vae_cdsp_window().leave_cdsp_active_block(); }
    ScopedCdspActiveWindow(const ScopedCdspActiveWindow &) = delete;
    ScopedCdspActiveWindow &operator=(const ScopedCdspActiveWindow &) = delete;
};

struct ScopedCdspDrainWindow {
    ScopedCdspDrainWindow() noexcept  { vae_cdsp_window().enter_wait_rx_or_drain(); }
    ~ScopedCdspDrainWindow() noexcept { vae_cdsp_window().leave_wait_rx_or_drain(); }
    ScopedCdspDrainWindow(const ScopedCdspDrainWindow &) = delete;
    ScopedCdspDrainWindow &operator=(const ScopedCdspDrainWindow &) = delete;
};

class VaeDrainWindowScheduler {
public:
    VaeDrainWindowScheduler() { refresh_env(); }

    void refresh_env() {
        hold_us_ = 3500u;
        pace_us_ = 1200u;
        if (const char *eh = std::getenv("HF_VAE_STAGGER_HOLD_US")) {
            const int v = std::atoi(eh);
            hold_us_ = static_cast<uint32_t>(std::clamp(v, 0, 50000));
        }
        if (const char *ep = std::getenv("HF_VAE_STAGGER_PACE_US")) {
            const int v = std::atoi(ep);
            pace_us_ = static_cast<uint32_t>(std::clamp(v, 0, 20000));
        }
    }

    void wait_pre_launch_window(bool dit_active) const {
        if (!dit_active) return;
        const uint32_t pre_hold = std::min<uint32_t>(12000u, hold_us_ * 2u);
        (void)vae_cdsp_window().wait_low_ddr_window(true, pre_hold, pace_us_);
    }

    void pace_stage(int stage_id, bool is_heavy_stage) const {
        (void)stage_id;
        if (!is_heavy_stage) return;
        (void)vae_cdsp_window().wait_low_ddr_window(true, hold_us_, pace_us_);
    }

    uint32_t hold_us() const noexcept { return hold_us_; }
    uint32_t pace_us() const noexcept { return pace_us_; }

private:
    uint32_t hold_us_ = 3500u;
    uint32_t pace_us_ = 1200u;
};

class VaeNice10Lane {
public:
    VaeNice10Lane() = default;
    ~VaeNice10Lane() { stop(); }

    VaeNice10Lane(const VaeNice10Lane &) = delete;
    VaeNice10Lane &operator=(const VaeNice10Lane &) = delete;

    void start() {
        std::lock_guard<std::mutex> lk(mu_);
        if (started_) return;
        stop_ = false;
        busy_ = false;
        gen_  = 0u;
        thr_  = std::thread([this]() { run_loop(); });
        started_ = true;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stop_ = true;
            ++gen_;
        }
        cv_go_.notify_one();
        if (thr_.joinable()) thr_.join();
        std::lock_guard<std::mutex> lk(mu_);
        started_ = false;
        fn_ = nullptr;
    }

    void run_throttled(std::function<void()> fn) {
        if (!fn) return;
        start();
        std::unique_lock<std::mutex> lk(mu_);
        fn_   = std::move(fn);
        busy_ = true;
        ++gen_;
        cv_go_.notify_one();
        cv_done_.wait(lk, [&]() { return !busy_ || stop_; });
        fn_ = nullptr;
    }

private:
    void run_loop() {
        (void)hf::cpu_aff::pin_this_thread(hf::cpu_aff::ThreadRole::VAE_WORKER, 0u);
        (void)hf::cpu_aff::set_thread_background_nice(10);
        uint64_t seen = 0u;
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [&]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                task = std::move(fn_);
            }
            if (task) task();
            {
                std::lock_guard<std::mutex> lk(mu_);
                busy_ = false;
            }
            cv_done_.notify_one();
        }
    }

    std::mutex              mu_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
    std::function<void()>   fn_;
    std::thread             thr_;
    uint64_t                gen_     = 0u;
    bool                    started_ = false;
    bool                    busy_    = false;
    bool                    stop_    = false;
};

class VaeTailPngRlePool {
public:
    static constexpr uint32_t kMaxBands = 4u;

    explicit VaeTailPngRlePool(uint32_t num_bands = 4u)
        : num_bands_(std::clamp<uint32_t>(num_bands, 1u, kMaxBands)) {}

    ~VaeTailPngRlePool() { stop(); }

    VaeTailPngRlePool(const VaeTailPngRlePool &) = delete;
    VaeTailPngRlePool &operator=(const VaeTailPngRlePool &) = delete;

    void ensure_started() {
        std::lock_guard<std::mutex> lk(start_mu_);
        if (started_) return;
        stop_ = false;
        gen_  = 0u;
        if (num_bands_ > 1u) {
            workers_.reserve(num_bands_ - 1u);
            for (uint32_t b = 1u; b < num_bands_; ++b) {
                workers_.emplace_back([this, b]() { worker_loop(b); });
            }
        }
        started_ = true;
    }

    void stop() {
        std::lock_guard<std::mutex> slk(start_mu_);
        if (!started_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_go_.notify_all();
        for (auto &th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
        started_ = false;
    }

    bool encode_chw_u8(const uint8_t *chw_u8, uint32_t w, uint32_t h, std::vector<uint8_t> &png_out) {
        return encode_impl(chw_u8, nullptr, w, h, png_out);
    }

    bool encode_rgb24(const uint8_t *rgb24, uint32_t w, uint32_t h, std::vector<uint8_t> &png_out) {
        return encode_impl(nullptr, rgb24, w, h, png_out);
    }

private:
    static uint32_t crc32_calc(const uint8_t *data, size_t len) {
#if HF_STREAM_USE_ZLIB
        return static_cast<uint32_t>(::crc32(0UL, data, static_cast<uInt>(len)));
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
        uint32_t c = 0xFFFFFFFFu;
        for (size_t i = 0u; i < len; ++i) c = kTab[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
        return c ^ 0xFFFFFFFFu;
#endif
    }

    static uint32_t adler32_calc(const uint8_t *data, size_t len) {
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

    static uint32_t adler32_comb(uint32_t a1, uint32_t a2, size_t len2) {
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

    static void push_be32(std::vector<uint8_t> &dst, uint32_t v) {
        dst.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        dst.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        dst.push_back(static_cast<uint8_t>((v >>  8) & 0xFFu));
        dst.push_back(static_cast<uint8_t>(v & 0xFFu));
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

    static void sub_filter_from_rgb24(const uint8_t *rgb24, uint32_t w,
                                      uint32_t y0, uint32_t y1, uint8_t *dst_filt) {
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

#if !HF_STREAM_USE_ZLIB

    static uint32_t bit_rev(uint32_t v, int bits) {
        uint32_t r = 0u;
        for (int i = 0; i < bits; ++i) { r = (r << 1) | (v & 1u); v >>= 1; }
        return r;
    }

    static bool deflate_fixed_rle_band(const uint8_t *src, size_t len, bool is_last,
                                       std::vector<uint8_t> &raw_out, uint32_t &adler_out) {
        adler_out = adler32_calc(src, len);
        raw_out.clear();
        raw_out.reserve(len + 64u);
        uint64_t bitbuf = 0ULL;
        int bitcnt = 0;
        auto put_bits = [&](uint32_t val, int nbits) {
            bitbuf |= (static_cast<uint64_t>(val) << bitcnt);
            bitcnt += nbits;
            while (bitcnt >= 8) {
                raw_out.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
                bitbuf >>= 8;
                bitcnt -= 8;
            }
        };
        auto put_lit = [&](uint32_t sym) {
            if (sym <= 143u)      put_bits(bit_rev(0x30u + sym, 8), 8);
            else if (sym <= 255u) put_bits(bit_rev(0x190u + (sym - 144u), 9), 9);
            else if (sym <= 279u) put_bits(bit_rev(sym - 256u, 7), 7);
            else                  put_bits(bit_rev(0xC0u + (sym - 280u), 8), 8);
        };
        static constexpr uint16_t kLenBase[29] = {
            3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
        };
        static constexpr uint8_t kLenExtra[29] = {
            0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
        };

        put_bits(is_last ? 1u : 0u, 1);
        put_bits(1u, 2);

        size_t i = 0u;
        while (i < len) {
            const uint8_t b = src[i];
            put_lit(b);
            ++i;
            size_t run = 0u;
            while (i + run < len && run < 258u && src[i + run] == b) ++run;
            if (run >= 3u) {
                uint32_t code = 28u;
                for (uint32_t c = 0u; c < 29u; ++c) {
                    const uint32_t max_l = (c == 28u) ? 258u : static_cast<uint32_t>(kLenBase[c + 1u] - 1u);
                    if (run >= kLenBase[c] && run <= max_l) { code = c; break; }
                }
                put_lit(257u + code);
                if (kLenExtra[code] > 0u) {
                    put_bits(static_cast<uint32_t>(run - kLenBase[code]), static_cast<int>(kLenExtra[code]));
                }
                put_bits(0u, 5);
                i += run;
            }
        }
        put_lit(256u);
        if (!is_last) {

            put_bits(0u, 3);
            if (bitcnt > 0) {
                raw_out.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
                bitbuf = 0ULL;
                bitcnt = 0;
            }
            raw_out.push_back(0x00u); raw_out.push_back(0x00u);
            raw_out.push_back(0xFFu); raw_out.push_back(0xFFu);
        } else if (bitcnt > 0) {
            raw_out.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
        }
        return true;
    }
#endif

    void encode_band(uint32_t b) {
        const uint32_t y0   = (cur_h_ * b) / cur_eff_b_;
        const uint32_t y1   = (cur_h_ * (b + 1u)) / cur_eff_b_;
        const size_t stride = static_cast<size_t>(cur_w_) * 3u + 1u;
        const size_t blen   = static_cast<size_t>(y1 - y0) * stride;
        band_uncomp_[b]     = blen;
        band_filt_[b].resize(blen);
        if (cur_chw_u8_ != nullptr) {
            sub_filter_from_chw_u8(cur_chw_u8_, cur_w_, cur_h_, y0, y1, band_filt_[b].data());
        } else {
            sub_filter_from_rgb24(cur_rgb24_, cur_w_, y0, y1, band_filt_[b].data());
        }
        const bool is_last = (b + 1u == cur_eff_b_);
#if HF_STREAM_USE_ZLIB
        band_adler_[b] = adler32_calc(band_filt_[b].data(), blen);
        z_stream zs{};
        if (::deflateInit2(&zs, 1, Z_DEFLATED, -15, 8, Z_RLE) != Z_OK) {
            band_ok_[b] = false;
            return;
        }
        const size_t bound = static_cast<size_t>(::deflateBound(&zs, static_cast<uLong>(blen))) + 32u;
        band_raw_[b].resize(bound);
        zs.next_in   = band_filt_[b].data();
        zs.avail_in  = static_cast<uInt>(blen);
        zs.next_out  = band_raw_[b].data();
        zs.avail_out = static_cast<uInt>(band_raw_[b].size());
        const int rc = ::deflate(&zs, is_last ? Z_FINISH : Z_SYNC_FLUSH);
        const size_t produced = static_cast<size_t>(zs.total_out);
        ::deflateEnd(&zs);
        if (is_last ? (rc != Z_STREAM_END) : (rc != Z_OK)) {
            band_ok_[b] = false;
            return;
        }
        band_raw_[b].resize(produced);
        band_ok_[b] = true;
#else
        band_ok_[b] = deflate_fixed_rle_band(
            band_filt_[b].data(), blen, is_last, band_raw_[b], band_adler_[b]);
#endif
    }

    bool encode_impl(const uint8_t *chw_u8, const uint8_t *rgb24, uint32_t w, uint32_t h,
                     std::vector<uint8_t> &png_out) {
        if ((!chw_u8 && !rgb24) || w == 0u || h == 0u) return false;
        ensure_started();
        std::lock_guard<std::mutex> call_lk(call_mu_);

        const uint32_t eff_b = (h >= 32u) ? num_bands_ : 1u;
        cur_chw_u8_ = chw_u8;
        cur_rgb24_  = rgb24;
        cur_w_      = w;
        cur_h_      = h;
        cur_eff_b_  = eff_b;
        for (uint32_t b = 0u; b < eff_b; ++b) band_ok_[b] = false;

        if (eff_b > 1u) {
            pending_.store(eff_b - 1u, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++gen_;
            }
            cv_go_.notify_all();
        }
        encode_band(0u);

        if (eff_b > 1u) {
            for (int sp = 0; sp < 512; ++sp) {
                if (pending_.load(std::memory_order_acquire) == 0u) break;
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#else
                std::this_thread::yield();
#endif
            }
            if (pending_.load(std::memory_order_acquire) != 0u) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_done_.wait(lk, [&]() { return pending_.load(std::memory_order_acquire) == 0u; });
            }
        }

        size_t total_raw = 0u;
        for (uint32_t b = 0u; b < eff_b; ++b) {
            if (!band_ok_[b]) return false;
            total_raw += band_raw_[b].size();
        }

        zstream_.clear();
        zstream_.reserve(total_raw + 16u);
        zstream_.push_back(0x78u);
        zstream_.push_back(0x01u);
        uint32_t adl = band_adler_[0];
        for (uint32_t b = 0u; b < eff_b; ++b) {
            zstream_.insert(zstream_.end(), band_raw_[b].begin(), band_raw_[b].end());
            if (b > 0u) adl = adler32_comb(adl, band_adler_[b], band_uncomp_[b]);
        }
        push_be32(zstream_, adl);

        static constexpr uint8_t kSig[8] = {137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u};
        png_out.clear();
        png_out.reserve(zstream_.size() + 64u);
        png_out.insert(png_out.end(), kSig, kSig + 8u);
        auto add_chunk = [&](const char t4[4], const uint8_t *p, size_t n) {
            push_be32(png_out, static_cast<uint32_t>(n));
            const size_t tpos = png_out.size();
            png_out.insert(png_out.end(), t4, t4 + 4u);
            if (n > 0u && p) png_out.insert(png_out.end(), p, p + n);
            push_be32(png_out, crc32_calc(png_out.data() + tpos, 4u + n));
        };
        uint8_t ihdr[13] = {
            static_cast<uint8_t>((w >> 24) & 0xFFu), static_cast<uint8_t>((w >> 16) & 0xFFu),
            static_cast<uint8_t>((w >>  8) & 0xFFu), static_cast<uint8_t>(w & 0xFFu),
            static_cast<uint8_t>((h >> 24) & 0xFFu), static_cast<uint8_t>((h >> 16) & 0xFFu),
            static_cast<uint8_t>((h >>  8) & 0xFFu), static_cast<uint8_t>(h & 0xFFu),
            8u, 2u, 0u, 0u, 0u
        };
        add_chunk("IHDR", ihdr, 13u);
        add_chunk("IDAT", zstream_.data(), zstream_.size());
        add_chunk("IEND", nullptr, 0u);
        return true;
    }

    void worker_loop(uint32_t b) {

        uint64_t seen = 0u;
        for (;;) {
            bool active = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [&]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                active = (b < cur_eff_b_);
            }
            if (active) {
                encode_band(b);
                if (pending_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    uint32_t                                    num_bands_  = 4u;
    bool                                        started_    = false;
    bool                                        stop_       = false;
    uint64_t                                    gen_        = 0u;
    std::mutex                                  start_mu_;
    std::mutex                                  call_mu_;
    std::mutex                                  mu_;
    std::condition_variable                     cv_go_;
    std::condition_variable                     cv_done_;
    std::atomic<uint32_t>                       pending_{0u};
    const uint8_t                              *cur_chw_u8_ = nullptr;
    const uint8_t                              *cur_rgb24_  = nullptr;
    uint32_t                                    cur_w_      = 0u;
    uint32_t                                    cur_h_      = 0u;
    uint32_t                                    cur_eff_b_  = 1u;
    std::array<std::vector<uint8_t>, kMaxBands> band_filt_;
    std::array<std::vector<uint8_t>, kMaxBands> band_raw_;
    std::array<uint32_t, kMaxBands>             band_adler_{};
    std::array<size_t, kMaxBands>               band_uncomp_{};
    std::array<bool, kMaxBands>                 band_ok_{};
    std::vector<uint8_t>                        zstream_;
    std::vector<std::thread>                    workers_;
};

class VaePeerCommPool {
public:
    explicit VaePeerCommPool(uint16_t initial_peers = 0u) {
        if (initial_peers > 0u) configure(initial_peers);
    }
    ~VaePeerCommPool() { stop_all(); }

    VaePeerCommPool(const VaePeerCommPool &) = delete;
    VaePeerCommPool &operator=(const VaePeerCommPool &) = delete;

    void configure(uint16_t num_peers) {
        const uint16_t clamped = static_cast<uint16_t>(std::clamp<int>(num_peers, 1, kVaeMaxRanks - 1));
        if (configured_ && num_peers_ == clamped) return;
        stop_all();
        num_peers_ = clamped;
        stop_.store(false, std::memory_order_release);
        gen_.store(0u, std::memory_order_release);
        async_gen_.store(0u, std::memory_order_release);
        workers_.reserve(num_peers_);
        for (uint16_t idx = 0u; idx < num_peers_; ++idx) {
            workers_.emplace_back([this, idx]() { loop(idx); });
        }
        async_worker_ = std::thread([this]() { async_loop(); });
        configured_ = true;
    }

    void set_low_cpu_mode(bool low_cpu) noexcept {
        low_cpu_mode_.store(low_cpu, std::memory_order_release);
    }

    void stop_all() {
        if (!configured_) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1u, std::memory_order_release);
            async_gen_.fetch_add(1u, std::memory_order_release);
        }
        cv_go_.notify_all();
        cv_async_go_.notify_all();
        for (auto &w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
        if (async_worker_.joinable()) async_worker_.join();
        configured_ = false;
        num_peers_  = 0u;
    }

    uint16_t num_peers() const { return num_peers_; }

    void run_peers(const std::function<void(uint16_t)> &fn) {
        if (!configured_) configure(3u);
        std::lock_guard<std::mutex> call_lk(call_mu_);
        fn_ = &fn;
        remaining_.store(num_peers_, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_acq_rel);
        if (sleepers_.load(std::memory_order_acquire) > 0u) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_go_.notify_all();
        }
        wait_remaining_locked_out();
    }

    void start_peers(std::function<void(uint16_t)> fn) {
        if (!configured_) configure(3u);
        call_mu_.lock();
        fn_owned_ = std::move(fn);
        fn_       = &fn_owned_;
        remaining_.store(num_peers_, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_acq_rel);
        if (sleepers_.load(std::memory_order_acquire) > 0u) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_go_.notify_all();
        }
    }

    void wait_peers() {
        wait_remaining_locked_out();
        fn_       = nullptr;
        fn_owned_ = nullptr;
        call_mu_.unlock();
    }

    void start_async_task(std::function<void()> fn) {
        if (!configured_) configure(3u);
        async_call_mu_.lock();
        {
            std::lock_guard<std::mutex> lk(mu_);
            async_fn_ = std::move(fn);
            async_busy_.store(true, std::memory_order_release);
            async_gen_.fetch_add(1u, std::memory_order_release);
        }
        cv_async_go_.notify_one();
    }

    void wait_async_task() {
        const int spin_lim = low_cpu_mode_.load(std::memory_order_relaxed) ? 64 : 2048;
        for (int spin = 0; spin < spin_lim; ++spin) {
            if (!async_busy_.load(std::memory_order_acquire)) break;
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        if (async_busy_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_async_done_.wait(lk, [&]() { return !async_busy_.load(std::memory_order_acquire); });
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            async_fn_ = nullptr;
        }
        async_call_mu_.unlock();
    }

    void run_3peers(const std::function<void(uint16_t)> &fn) { run_peers(fn); }
    void start_3peers(std::function<void(uint16_t)> fn) { start_peers(std::move(fn)); }
    void wait_3peers() { wait_peers(); }

private:
    void wait_remaining_locked_out() {
        const int spin_lim = low_cpu_mode_.load(std::memory_order_relaxed) ? 64 : 4096;
        for (int spin = 0; spin < spin_lim; ++spin) {
            if (remaining_.load(std::memory_order_acquire) == 0u) return;
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0u; });
    }

    void loop(uint16_t idx) {
        if (hf::cpu_aff::vae_tail_fix_enabled()) {
            (void)hf::cpu_aff::restore_allowed_mask_unconditional();
        } else {
            (void)hf::cpu_aff::pin_this_thread(hf::cpu_aff::ThreadRole::VAE_WORKER, idx);
        }

        const uint16_t peer_rank = static_cast<uint16_t>(idx + 1u);
        uint64_t my_gen = 0u;
        for (;;) {
            if (!low_cpu_mode_.load(std::memory_order_relaxed)) {
                for (int sp = 0; sp < 4096; ++sp) {
                    if (gen_.load(std::memory_order_acquire) != my_gen ||
                        stop_.load(std::memory_order_acquire)) {
                        break;
                    }
#if defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#endif
                }
            }
            if (gen_.load(std::memory_order_acquire) == my_gen &&
                !stop_.load(std::memory_order_acquire)) {
                sleepers_.fetch_add(1u, std::memory_order_acq_rel);
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) ||
                           gen_.load(std::memory_order_acquire) != my_gen;
                });
                sleepers_.fetch_sub(1u, std::memory_order_release);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            my_gen = gen_.load(std::memory_order_acquire);
            const std::function<void(uint16_t)> *fn = fn_;
            if (fn) (*fn)(peer_rank);
            if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    void async_loop() {
        if (hf::cpu_aff::vae_tail_fix_enabled()) {
            (void)hf::cpu_aff::restore_allowed_mask_unconditional();
        } else {
            (void)hf::cpu_aff::pin_this_thread(hf::cpu_aff::ThreadRole::VAE_WORKER, 0u);
        }

        uint64_t my_gen = 0u;
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_async_go_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) ||
                           async_gen_.load(std::memory_order_acquire) != my_gen;
                });
                if (stop_.load(std::memory_order_acquire)) return;
                my_gen = async_gen_.load(std::memory_order_acquire);
                fn = async_fn_;
            }
            if (fn) fn();
            async_busy_.store(false, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu_);
                cv_async_done_.notify_one();
            }
        }
    }

    bool                                   configured_ = false;
    uint16_t                               num_peers_  = 0u;
    std::mutex                             call_mu_;
    std::mutex                             async_call_mu_;
    std::mutex                             mu_;
    std::condition_variable                cv_go_;
    std::condition_variable                cv_done_;
    std::condition_variable                cv_async_go_;
    std::condition_variable                cv_async_done_;
    std::function<void(uint16_t)>          fn_owned_;
    const std::function<void(uint16_t)>   *fn_ = nullptr;
    std::function<void()>                  async_fn_;
    std::atomic<uint32_t>                  remaining_{0u};
    std::atomic<uint32_t>                  sleepers_{0u};
    std::atomic<bool>                      async_busy_{false};
    std::atomic<bool>                      low_cpu_mode_{false};
    std::atomic<uint64_t>                  gen_{0u};
    std::atomic<uint64_t>                  async_gen_{0u};
    std::atomic<bool>                      stop_{false};
    std::vector<std::thread>               workers_;
    std::thread                            async_worker_;
};

#if defined(__ANDROID__) && !defined(_WIN32)

class VaeStripTxLane {
public:
    VaeStripTxLane() = default;
    ~VaeStripTxLane() { stop(); }

    VaeStripTxLane(const VaeStripTxLane &) = delete;
    VaeStripTxLane &operator=(const VaeStripTxLane &) = delete;

    void start(HfDualRailTcpMesh *mesh) {
        stop();
        mesh_ = mesh;
        failed_.store(false, std::memory_order_release);
        stop_   = false;
        busy_   = false;
        has_job_= false;
        thr_    = std::thread([this]() { tx_loop(); });
        started_= true;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stop_ = true;
        }
        cv_go_.notify_all();
        cv_done_.notify_all();
        if (thr_.joinable()) thr_.join();
        std::lock_guard<std::mutex> lk(mu_);
        started_ = false;
        busy_    = false;
        has_job_ = false;
        mesh_    = nullptr;
        job_.buf.clear();
        spare_buf_.clear();
    }

    bool has_failed() const noexcept {
        return failed_.load(std::memory_order_acquire);
    }

    bool enqueue_u8_strip(uint32_t image_id, uint32_t h_c_out, uint32_t w_out,
                          const VaeStripReplyHdr &rh, std::vector<uint8_t> &buf_inout) {
        if (!started_ || !mesh_) return false;
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return stop_ || !busy_; });
        if (stop_ || failed_.load(std::memory_order_acquire)) return false;
        job_.image_id = image_id;
        job_.h_c_out  = h_c_out;
        job_.w_out    = w_out;
        job_.rh       = rh;
        job_.buf.swap(buf_inout);
        buf_inout.swap(spare_buf_);
        buf_inout.clear();
        has_job_ = true;
        busy_    = true;
        lk.unlock();
        cv_go_.notify_one();
        return true;
    }

    bool flush() {
        if (!started_) return !failed_.load(std::memory_order_acquire);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return stop_ || !busy_; });
        return !failed_.load(std::memory_order_acquire);
    }

private:
    struct TxJob {
        uint32_t             image_id = 0u;
        uint32_t             h_c_out  = 0u;
        uint32_t             w_out    = 0u;
        VaeStripReplyHdr     rh{};
        std::vector<uint8_t> buf;
    };

    void tx_loop() {
        if (hf::cpu_aff::vae_tail_fix_enabled()) {
            (void)hf::cpu_aff::restore_allowed_mask_unconditional();
        } else {
            (void)hf::cpu_aff::pin_this_thread(hf::cpu_aff::ThreadRole::VAE_WORKER, 0u);
        }
        for (;;) {
            TxJob cur{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [&]() { return stop_ || has_job_; });
                if (stop_ && !has_job_) return;
                cur = std::move(job_);
                has_job_ = false;
            }
            if (mesh_ != nullptr) {
                const HfWireStatus st = mesh_->send_raw_frame_rail0_iov2(
                    0u, HF_WIRE_MSG_VAE_STRIP, 0u, cur.image_id,
                    kVaeStripU8ChwTag, 3u * cur.h_c_out, cur.w_out,
                    &cur.rh, sizeof(VaeStripReplyHdr), cur.buf.data(), cur.buf.size());
                if (st != HF_WIRE_OK) {
                    failed_.store(true, std::memory_order_release);
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                spare_buf_.swap(cur.buf);
                busy_ = false;
            }
            cv_done_.notify_all();
        }
    }

    HfDualRailTcpMesh      *mesh_    = nullptr;
    std::mutex              mu_;
    std::condition_variable cv_go_;
    std::condition_variable cv_done_;
    std::thread             thr_;
    TxJob                   job_{};
    std::vector<uint8_t>    spare_buf_;
    bool                    started_ = false;
    bool                    stop_    = false;
    bool                    busy_    = false;
    bool                    has_job_ = false;
    std::atomic<bool>       failed_{false};
};

class HfVaeClusterService {
public:
    HfVaeClusterService() = default;
    ~HfVaeClusterService() { shutdown(); }

    HfVaeClusterService(const HfVaeClusterService &) = delete;
    HfVaeClusterService &operator=(const HfVaeClusterService &) = delete;

    bool init(uint16_t rank,
              const std::string &vae_st_path,
              bool collaborative_4phone,
              hf_vae_ocl::GemmPrecision prec,
              const std::vector<TcpPeerEndpoint> &vae_peers_rail0,
              const std::vector<TcpPeerEndpoint> &vae_peers_rail1 = {},
              uint16_t vae_rail0_pct = 24u,
              uint16_t hub_rank = 1u,
              bool force_star_hub = false,
              std::string *err_out = nullptr,
              bool enable_r0_local_hybrid = false) {
        shutdown();
        rank_          = rank;
        hub_rank_      = hub_rank;
        collab_4phone_ = collaborative_4phone;
        r0_local_ready_= false;
        wire_rgb_fmt_  = parse_vae_wire_rgb_fmt_env();

        if (!collab_4phone_) {
            num_ranks_ = 1u;
            if (rank_ != 0u) {
                ready_ = true;
                return true;
            }
            if (!eng_.init(vae_st_path, prec, err_out, hf_vae_ocl::VaeMemMode::FULL_1K, false)) {
                return false;
            }
            ready_ = true;
            return true;
        }

        const size_t n_ep = vae_peers_rail0.size();
        num_ranks_ = static_cast<uint16_t>(std::clamp<size_t>(n_ep >= 2u ? n_ep : 4u, 2u, static_cast<size_t>(kVaeMaxRanks)));
        v81_mask_  = (hub_rank_ < num_ranks_) ? (1u << static_cast<unsigned>(hub_rank_)) : 0x2u;
        if (num_ranks_ >= 5u) v81_mask_ |= (1u << 3);
        const int warm_rk = (num_ranks_ >= 5u) ? 4 : ((num_ranks_ >= 4u && ((v81_mask_ & (1u << 3)) == 0u)) ? 3 : -1);
        balancer_.configure(static_cast<int>(num_ranks_), v81_mask_, warm_rk);
        balancer_drain_.configure_drain(static_cast<int>(num_ranks_), v81_mask_, warm_rk);

        (void)vae_peers_rail1;
        (void)vae_rail0_pct;
        (void)force_star_hub;
        vae_mesh_.set_codec_pools(&WireCodecPool::vae_pool(), &WireCodecPool::vae_pool());
        const std::vector<TcpPeerEndpoint> empty_rail1;
        if (!vae_mesh_.init_mesh(rank_, vae_peers_rail0, empty_rail1, 100u,
                                 30000u, 180u, err_out, 1500u, hub_rank, false)) {
            return false;
        }

        vae_mesh_.configure_lowlat_vae_sockets(0);

        bool eng_ok = false;
        if (rank_ == 0u && enable_r0_local_hybrid) {
            std::string full_err;
            if (eng_.init(vae_st_path, prec, &full_err, hf_vae_ocl::VaeMemMode::FULL_1K, false)) {
                eng_ok = true;
                r0_local_ready_ = true;
            } else {
                std::fprintf(stderr,
                             "[HF-VAE-R0] FULL_1K hybrid init fallback to STRIP_WITH_MID (%s)\n",
                             full_err.c_str());
                eng_.cleanup();
            }
        }
        if (!eng_ok) {

            if (!eng_.init(vae_st_path, prec, err_out, hf_vae_ocl::VaeMemMode::STRIP_WITH_MID, false)) {
                vae_mesh_.close_all();
                return false;
            }
        }
        ready_ = true;
        (void)vae_cdsp_window();
        stagger_sched_.refresh_env();
        bg_nice10_lane_.start();
        if (rank_ == 0u) {
            comm_pool_.configure(static_cast<uint16_t>(num_ranks_ - 1u));

        } else {
            strip_tx_lane_.start(&vae_mesh_);
            stop_worker_.store(false);
            worker_thr_ = std::thread([this]() { worker_loop(); });
        }
        return true;
    }

    void set_wire_rgb_format(VaeWireRgbFmt fmt) { wire_rgb_fmt_ = fmt; }
    VaeWireRgbFmt wire_rgb_format() const { return wire_rgb_fmt_; }
    void set_rank_speeds(const float *spd, int n) {
        balancer_.set_speeds(spd, n);
        balancer_drain_.set_speeds(spd, n);
    }
    uint16_t num_ranks() const { return num_ranks_; }
    VaeWeightedStripPlan last_strip_plan() const { return last_plan_; }

    size_t total_gpu_bytes() const { return eng_.total_gpu_bytes(); }
    bool is_ready() const { return ready_; }
    bool is_collaborative_4phone() const { return collab_4phone_; }
    bool r0_local_hybrid_ready() const { return r0_local_ready_; }
    bool vae_dual_rail_active() const { return vae_mesh_.dual_rail_active(); }
    uint32_t vae_rail1_mask() const { return vae_mesh_.rail1_peer_mask(); }
    WireStats vae_wire_stats() const { return vae_mesh_.stats(); }
    void reset_vae_counters() { vae_mesh_.reset_counters(); }
    uint64_t vae_rail1_failover_count() const { return vae_mesh_.rail1_failover_count(); }
    uint64_t vae_rail1_failover_bytes() const { return vae_mesh_.rail1_failover_bytes(); }
    uint64_t vae_rail1_drops_detected() const { return vae_mesh_.rail1_drops_detected(); }
    uint64_t vae_rail0_only_frames() const { return vae_mesh_.rail0_only_frames_sent(); }
    bool     vae_oneshot_active() const    { return vae_mesh_.oneshot_b12x_active(); }
    uint64_t vae_oneshot_gn32_rounds() const { return vae_mesh_.oneshot_gn32_udp_rounds(); }
    uint64_t vae_oneshot_tcp_fallbacks() const { return vae_mesh_.oneshot_gn32_tcp_fallbacks(); }
    uint64_t stagger_window_hits() const { return vae_cdsp_window().green_window_hits(); }
    uint64_t stagger_pace_waits() const  { return vae_cdsp_window().stagger_pace_waits(); }
    uint64_t tail_burst_count() const    { return tail_burst_count_.load(std::memory_order_relaxed); }
    bool     htp_ready() const           { return htp_eng_.is_ready(); }
    bool     htp_uses_w8a8() const       { return htp_eng_.uses_w8a8_hmx(); }
    size_t   htp_weight_va_bytes() const { return htp_eng_.weight_va_bytes(); }
    uint64_t tile_images_decoded() const { return tile_images_decoded_.load(std::memory_order_relaxed); }
    uint64_t tile_wire_bytes_saved() const { return tile_wire_bytes_saved_.load(std::memory_order_relaxed); }
    uint64_t htp_tiles_decoded() const   { return htp_tiles_decoded_.load(std::memory_order_relaxed); }

    bool attach_htp_backend(HfHeteroBackend *cdsp_bk,
                            const std::string &vae_st_path,
                            double avail_cdsp_va_mib = 512.0,
                            std::string *err_out = nullptr,
                            HfDmaBuffer *shared_big1 = nullptr,
                            HfDmaBuffer *shared_big0 = nullptr,
                            HfDmaBuffer *shared_dx = nullptr) {
        const auto bkind = vae_tile_v6::resolve_vae_backend();
        if (bkind == vae_tile_v6::VaeBackendKind::OCL || !cdsp_bk || !cdsp_bk->is_ready() || vae_st_path.empty()) {
            return false;
        }
        htp_eng_.bind_shared_dit_buffers(shared_big1, shared_big0, shared_dx);
        const double min_va_mib = htp_eng_.has_shared_dit_buffers() ? 80.0 : 260.0;
        if (bkind == vae_tile_v6::VaeBackendKind::AUTO && avail_cdsp_va_mib < min_va_mib) {
            if (err_out) *err_out = "Skipping optional HTP VAE under AUTO due to tight CDSP VA budget";
            return false;
        }
        return htp_eng_.init_from_safetensors(*cdsp_bk, vae_st_path, err_out);
    }

    bool prewarm_pipeline_rank0(uint32_t seq_id, double &ms_out) {
        ms_out = 0.0;
        if (!ready_ || rank_ != 0u) return false;
        const auto t0 = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> dec_lk(decode_mu_);
        finish_pending_gather_locked(nullptr);

        if (!collab_4phone_) {
            const bool ok_ocl = eng_.prewarm_lightweight();
            const bool ok_htp = !htp_eng_.is_ready() || htp_eng_.prewarm();
            ms_out = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            return ok_ocl && ok_htp;
        }

        VaePrewarmPingHdr ph{};
        ph.magic     = kVaePrewarmPingTag;
        ph.seq_id    = seq_id;
        ph.num_ranks = num_ranks_;
        ph.flags     = htp_eng_.is_ready() ? 1u : 0u;
        for (uint16_t r = 1u; r < num_ranks_; ++r) {
            if (vae_mesh_.send_raw_frame_rail0_iov2(
                    r, HF_WIRE_MSG_VAE_MID, 0u, seq_id, kVaePrewarmPingTag,
                    1u, sizeof(ph), &ph, sizeof(ph), nullptr, 0u) != HF_WIRE_OK) {
                return false;
            }
        }

        const bool ok_ocl = eng_.prewarm_lightweight();
        const bool ok_htp = !htp_eng_.is_ready() || htp_eng_.prewarm();

        float loc0[64]{}, glob0[64]{};
        for (int i = 0; i < 32; ++i) { loc0[i] = 0.0f; loc0[32 + i] = 1.0f; }
        bool gn_ok_all = true;
        if (vae_mesh_.oneshot_b12x_active() &&
            vae_mesh_.run_vae_gn32_round_oneshot_star(seq_id, 0u, 1u, 32, loc0, glob0, false)) {
            gn_ok_all = true;
        } else {
            std::array<std::array<float, 64>, kVaeMaxRanks> loc_r{};
            std::memcpy(loc_r[0].data(), loc0, sizeof(loc0));
            std::array<bool, kVaeMaxRanks> r_ok{};
            r_ok[0] = true;
            comm_pool_.run_peers([&](uint16_t r) {
                HfWireHeader gh{};
                if (vae_mesh_.recv_gn32_prio_fast(r, gh, loc_r[r].data()) == HF_WIRE_OK &&
                    gh.msg_type == HF_WIRE_MSG_VAE_GN_LOCAL) {
                    r_ok[r] = true;
                }
            });
            for (uint16_t r = 1u; r < num_ranks_; ++r) if (!r_ok[r]) gn_ok_all = false;
            if (gn_ok_all) {
                int dummy_rows[kVaeMaxRanks]{};
                const float *ptrs[kVaeMaxRanks]{};
                for (uint16_t r = 0u; r < num_ranks_; ++r) {
                    dummy_rows[r] = 32;
                    ptrs[r] = loc_r[r].data();
                }
                vae_merge_gn32_strips_chan(ptrs, dummy_rows, static_cast<int>(num_ranks_), glob0);
                comm_pool_.run_peers([&](uint16_t r) {
                    if (vae_mesh_.send_gn32_prio_fast(r, HF_WIRE_MSG_VAE_GN_GLOBAL, 0u,
                                                      seq_id, 0u, glob0) != HF_WIRE_OK) {
                        gn_ok_all = false;
                    }
                });
            }
        }
        ms_out = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return ok_ocl && ok_htp && gn_ok_all;
    }

    bool encode_tail_png_rle(const uint8_t *rgb_chw_u8, uint32_t w, uint32_t h,
                             std::vector<uint8_t> &png_out) {
        return tail_png_pool_.encode_chw_u8(rgb_chw_u8, w, h, png_out);
    }

    bool decode_rank0_tail_png_rle(uint32_t image_id,
                                   const std::vector<float> &lat_nchw_f32,
                                   uint32_t h_lat, uint32_t w_lat,
                                   std::vector<uint8_t> &png_out,
                                   uint32_t *nan_count_out = nullptr) {
        if (nan_count_out) *nan_count_out = 0u;
        vae_cdsp_window().notify_dit_tail_burst();
        std::vector<uint8_t> chw_u8;
        if (!decode_rank0_u8_ex(image_id, lat_nchw_f32, h_lat, w_lat, false, chw_u8)) {
            return false;
        }
        return tail_png_pool_.encode_chw_u8(chw_u8.data(), w_lat * 8u, h_lat * 8u, png_out);
    }

    bool decode_rank0_ex(uint32_t image_id,
                         const std::vector<float> &lat_nchw_f32,
                         uint32_t h_lat, uint32_t w_lat,
                         bool dit_still_active,
                         std::vector<float> &rgb_chw_out) {
        if (!ready_ || rank_ != 0u) return false;
        std::lock_guard<std::mutex> dec_lk(decode_mu_);
        finish_pending_gather_locked(nullptr);
        if (!collab_4phone_) {
            std::vector<uint8_t> rgb_u8;
            hf_vae_ocl::VaeGpuTiming tm{};
            return eng_.decode_full_1k(lat_nchw_f32.data(), static_cast<int>(h_lat), static_cast<int>(w_lat),
                                       rgb_chw_out, rgb_u8, &tm, false) && tm.nan_count == 0u;
        }
        return decode_collab_rank0(image_id, lat_nchw_f32, static_cast<int>(h_lat), static_cast<int>(w_lat),
                                   &rgb_chw_out, nullptr, dit_still_active);
    }

    bool decode_rank0(uint32_t image_id,
                      const std::vector<float> &lat_nchw_f32,
                      uint32_t h_lat, uint32_t w_lat,
                      std::vector<float> &rgb_chw_out) {
        return decode_rank0_ex(image_id, lat_nchw_f32, h_lat, w_lat, false, rgb_chw_out);
    }

    bool decode_rank0_u8_ex(uint32_t image_id,
                            const std::vector<float> &lat_nchw_f32,
                            uint32_t h_lat, uint32_t w_lat,
                            bool dit_still_active,
                            std::vector<uint8_t> &rgb_chw_u8_out) {
        if (!ready_ || rank_ != 0u) return false;
        std::lock_guard<std::mutex> dec_lk(decode_mu_);
        finish_pending_gather_locked(nullptr);
        if (!collab_4phone_) {
            if (vae_tile_v6::should_route_tile_to_htp(
                    vae_tile_v6::resolve_vae_backend(), htp_eng_.is_ready(), dit_still_active)) {
                lat_nhwc_f16_.resize(static_cast<size_t>(16u) * h_lat * w_lat);
                vae_unscale_lat_nchw_f32_to_nhwc_f16(
                    lat_nchw_f32.data(), static_cast<int>(h_lat), static_cast<int>(w_lat), lat_nhwc_f16_.data());
                uint32_t gnc = 0u, nans = 0u;
                double ms = 0.0;
                if (htp_eng_.decode_tile_nhwc_f16(
                        lat_nhwc_f16_.data(), static_cast<int>(h_lat), static_cast<int>(w_lat),
                        0, static_cast<int>(h_lat), nullptr, rgb_chw_u8_out, nullptr, gnc, nans, ms) &&
                    nans == 0u) {
                    htp_tiles_decoded_.fetch_add(1u, std::memory_order_relaxed);
                    return true;
                }
            }
            std::vector<float> f32_tmp;
            std::vector<uint8_t> hwc_tmp;
            hf_vae_ocl::VaeGpuTiming tm{};
            if (!eng_.decode_full_1k(lat_nchw_f32.data(), static_cast<int>(h_lat), static_cast<int>(w_lat),
                                     f32_tmp, hwc_tmp, &tm, false) || tm.nan_count != 0u) {
                return false;
            }
            const size_t plane = static_cast<size_t>(h_lat) * 8u * static_cast<size_t>(w_lat) * 8u;
            rgb_chw_u8_out.resize(3u * plane);
            for (size_t p = 0u; p < plane; ++p) {
                rgb_chw_u8_out[0u * plane + p] = hwc_tmp[p * 3u + 0u];
                rgb_chw_u8_out[1u * plane + p] = hwc_tmp[p * 3u + 1u];
                rgb_chw_u8_out[2u * plane + p] = hwc_tmp[p * 3u + 2u];
            }
            return true;
        }
        return decode_collab_rank0(image_id, lat_nchw_f32, static_cast<int>(h_lat), static_cast<int>(w_lat),
                                   nullptr, &rgb_chw_u8_out, dit_still_active);
    }

    bool decode_rank0_u8(uint32_t image_id,
                         const std::vector<float> &lat_nchw_f32,
                         uint32_t h_lat, uint32_t w_lat,
                         std::vector<uint8_t> &rgb_chw_u8_out) {
        return decode_rank0_u8_ex(image_id, lat_nchw_f32, h_lat, w_lat, false, rgb_chw_u8_out);
    }

    bool decode_local_r0_u8(uint32_t image_id,
                            const std::vector<float> &lat_nchw_f32,
                            uint32_t h_lat, uint32_t w_lat,
                            std::vector<uint8_t> &rgb_chw_u8_out,
                            uint32_t *nan_count_out = nullptr) {
        if (nan_count_out) *nan_count_out = 0u;
        if (!ready_ || rank_ != 0u) return false;
        if (eng_.mem_mode() != hf_vae_ocl::VaeMemMode::FULL_1K) {
            return decode_rank0_u8_ex(image_id, lat_nchw_f32, h_lat, w_lat, false, rgb_chw_u8_out);
        }
        std::lock_guard<std::mutex> dec_lk(decode_mu_);
        finish_pending_gather_locked(nullptr);
        hf_vae_ocl::VaeGpuTiming tm{};
        const bool ok = eng_.decode_lat_f32_strip_fused(
            lat_nchw_f32.data(), static_cast<int>(h_lat), static_cast<int>(w_lat),
            0, static_cast<int>(h_lat), 0, static_cast<int>(h_lat),
            nullptr, rgb_chw_u8_out, &tm, nullptr, false);
        if (nan_count_out) *nan_count_out = tm.nan_count;
        return ok && tm.nan_count == 0u;
    }

    struct PipelinedVaeDone {
        uint32_t             image_id          = 0u;
        bool                 ok                = false;
        double               vae_ms            = 0.0;
        uint32_t             nan_count         = 0u;
        bool                 dit_still_active  = false;
        std::vector<uint8_t> rgb_chw_u8;
    };
    using PipelinedDoneCb = std::function<void(PipelinedVaeDone &&)>;
    using HasNextReadyFn  = std::function<bool()>;

    bool decode_rank0_u8_v7(uint32_t image_id,
                            const std::vector<float> &lat_nchw_f32,
                            uint32_t h_lat, uint32_t w_lat,
                            bool dit_still_active,
                            uint32_t v7_mode_code,
                            std::vector<uint8_t> &rgb_chw_u8_out,
                            uint32_t &nan_count_out) {
        nan_count_out = 0u;
        if (!ready_ || rank_ != 0u) return false;

        const bool use_local =
            (!collab_4phone_) ||
            (r0_local_ready_ && (v7_mode_code == 2u || (v7_mode_code == 1u && dit_still_active)));
        if (use_local && r0_local_ready_) {
            return decode_local_r0_u8(image_id, lat_nchw_f32, h_lat, w_lat, rgb_chw_u8_out, &nan_count_out);
        }
        return decode_rank0_u8_ex(image_id, lat_nchw_f32, h_lat, w_lat, dit_still_active, rgb_chw_u8_out);
    }

    bool decode_rank0_u8_v7_pipelined(uint32_t image_id,
                                      const std::vector<float> &lat_nchw_f32,
                                      uint32_t h_lat, uint32_t w_lat,
                                      bool dit_still_active,
                                      uint32_t v7_mode_code,
                                      const HasNextReadyFn &has_next_ready,
                                      const PipelinedDoneCb &on_prev_done,
                                      std::vector<uint8_t> &rgb_chw_u8_out,
                                      uint32_t &nan_count_out,
                                      bool &deferred_out,
                                      v7_tail::TailPng *tail_png = nullptr) {
        nan_count_out = 0u;
        deferred_out  = false;
        if (!ready_ || rank_ != 0u) return false;
        const bool use_local =
            (!collab_4phone_) ||
            (r0_local_ready_ && (v7_mode_code == 2u || (v7_mode_code == 1u && dit_still_active)));
        if (use_local) {
            flush_pipelined_gather(on_prev_done);
            if (r0_local_ready_) {
                return decode_local_r0_u8(image_id, lat_nchw_f32, h_lat, w_lat, rgb_chw_u8_out, &nan_count_out);
            }
            return decode_rank0_u8_ex(image_id, lat_nchw_f32, h_lat, w_lat, dit_still_active, rgb_chw_u8_out);
        }
        std::lock_guard<std::mutex> dec_lk(decode_mu_);
        return decode_collab_rank0(image_id, lat_nchw_f32, static_cast<int>(h_lat), static_cast<int>(w_lat),
                                   nullptr, &rgb_chw_u8_out, dit_still_active,
                                   has_next_ready, on_prev_done, &deferred_out, tail_png);
    }

    void flush_pipelined_gather(const PipelinedDoneCb &on_prev_done) {
        std::lock_guard<std::mutex> dec_lk(decode_mu_);
        finish_pending_gather_locked(on_prev_done);
    }

    void shutdown() {
        if (ready_ && collab_4phone_) {
            if (rank_ == 0u) {
                for (uint16_t r = 1u; r < num_ranks_; ++r) {
                    vae_mesh_.send_shutdown(r);
                }
            }
            stop_worker_.store(true);
            vae_cdsp_window().notify_dit_tail_burst();
            vae_mesh_.abort_io();
            if (worker_thr_.joinable()) worker_thr_.join();
            strip_tx_lane_.stop();
            bg_nice10_lane_.stop();
            tail_png_pool_.stop();
            if (pending_gather_.active) {
                comm_pool_.wait_peers();
                pending_gather_.active = false;
                pending_gather_.rgb_chw_u8.clear();
            }
            comm_pool_.stop_all();
            vae_mesh_.close_all();
        } else {
            strip_tx_lane_.stop();
            bg_nice10_lane_.stop();
            tail_png_pool_.stop();
        }
        eng_.cleanup();
        ready_ = false;
        r0_local_ready_ = false;
    }

private:
    struct PendingGather {
        bool                             active           = false;
        uint32_t                         image_id         = 0u;
        bool                             dit_still_active = false;
        bool                             r0_place_ok      = false;
        double                           vae_gpu_ms       = 0.0;
        uint32_t                         nan_count        = 0u;
        VaeWeightedStripPlan             wp{};
        size_t                           plane            = 0u;
        size_t                           W_out            = 0u;
        std::array<size_t, kVaeMaxRanks> y_dst_px{};
        std::array<bool, kVaeMaxRanks>   g_ok{};
        std::array<float, kVaeMaxRanks>  measured_ms{};
        std::vector<uint8_t>             rgb_chw_u8;
    };

    bool place_u8_into_pending_locked(int rk, const uint8_t *su8, size_t len) {
        const size_t h_c = static_cast<size_t>(pending_gather_.wp.strips[static_cast<size_t>(rk)].core_h) * 8u;
        const size_t sp_px = h_c * pending_gather_.W_out;
        if (len != 3u * sp_px) return false;
        uint8_t *dst = pending_gather_.rgb_chw_u8.data();
        for (size_t c = 0u; c < 3u; ++c) {
            std::memcpy(dst + c * pending_gather_.plane + pending_gather_.y_dst_px[static_cast<size_t>(rk)] * pending_gather_.W_out,
                        su8 + c * sp_px, sp_px);
        }
        return true;
    }

    bool finish_pending_gather_core_locked(PipelinedVaeDone *done_out, std::vector<uint8_t> *direct_u8_out) {
        if (!pending_gather_.active) return true;
        comm_pool_.wait_peers();
        bool all_ok = pending_gather_.r0_place_ok;
        for (uint16_t r = 1u; r < num_ranks_; ++r) {
            if (!pending_gather_.g_ok[r]) all_ok = false;
        }
        if (all_ok) {
            VaeAdaptiveLoadBalancer &bal = pending_gather_.dit_still_active ? balancer_drain_ : balancer_;
            bal.observe(pending_gather_.wp, pending_gather_.measured_ms.data());
        }
        if (done_out != nullptr) {
            done_out->image_id         = pending_gather_.image_id;
            done_out->ok               = all_ok;
            done_out->vae_ms           = pending_gather_.vae_gpu_ms;
            done_out->nan_count        = pending_gather_.nan_count;
            done_out->dit_still_active = pending_gather_.dit_still_active;
            done_out->rgb_chw_u8.swap(pending_gather_.rgb_chw_u8);
        } else if (direct_u8_out != nullptr) {
            direct_u8_out->swap(pending_gather_.rgb_chw_u8);
        }
        pending_gather_.rgb_chw_u8.clear();
        pending_gather_.active = false;
        return all_ok;
    }

    void finish_pending_gather_locked(const PipelinedDoneCb &on_prev_done) {
        if (!pending_gather_.active) return;
        PipelinedVaeDone res{};
        (void)finish_pending_gather_core_locked(&res, nullptr);
        if (on_prev_done) {
            on_prev_done(std::move(res));
        }
    }

    void abort_and_drain_gn_peers_locked(uint32_t r_idx,
                                         uint32_t total_rounds,
                                         uint32_t image_id,
                                         const std::array<bool, kVaeMaxRanks> *peer_mask,
                                         const std::array<bool, kVaeMaxRanks> *already_sent,
                                         const std::array<bool, kVaeMaxRanks> *need_drain_local,
                                         std::array<bool, kVaeMaxRanks> *peers_entering_strip_out) {
        float abort_vec[64]{};
        abort_vec[32] = -1.0f;
        comm_pool_.run_peers([&](uint16_t r) {
            if (peer_mask && !(*peer_mask)[r]) return;
            const bool sent_this = (already_sent != nullptr) && (*already_sent)[r];
            if (sent_this) {
                if (r_idx + 1u < total_rounds) {
                    HfWireHeader gh{};
                    float dummy[64]{};
                    (void)vae_mesh_.recv_gn32_prio_fast(r, gh, dummy);
                    (void)vae_mesh_.send_gn32_prio_fast(
                        r, HF_WIRE_MSG_VAE_GN_GLOBAL, r_idx + 1u, image_id, 0u, abort_vec);
                } else if (peers_entering_strip_out != nullptr) {
                    (*peers_entering_strip_out)[r] = true;
                }
                return;
            }
            if (need_drain_local && (*need_drain_local)[r]) {
                HfWireHeader gh{};
                float dummy[64]{};
                (void)vae_mesh_.recv_gn32_prio_fast(r, gh, dummy);
            }
            (void)vae_mesh_.send_gn32_prio_fast(
                r, HF_WIRE_MSG_VAE_GN_GLOBAL, r_idx, image_id, 0u, abort_vec);
        });
    }

    void drain_tile_subtiles_from_peers_locked(const vae_tile_v6::VaeTilePlan &tplan,
                                               uint32_t sub_rows_px,
                                               bool want_f32,
                                               const std::array<bool, kVaeMaxRanks> &peer_mask) {
        bool any = false;
        for (uint16_t r = 1u; r < num_ranks_; ++r) {
            if (peer_mask[r]) { any = true; break; }
        }
        if (!any) return;
        comm_pool_.run_peers([&](uint16_t r) {
            if (!peer_mask[r]) return;
            auto &raw = strip_rx_scratch_[r];
            if (want_f32) {
                HfWireHeader sh{};
                (void)vae_mesh_.recv_bulk_raw_frame_rail0(r, sh, raw);
                return;
            }
            const uint32_t core_px = tplan.tiles[r].core_h_lat * 8u;
            const uint32_t n_subs  = vae_tile_v6::count_rank_subtiles(core_px, sub_rows_px);
            for (uint32_t s = 0u; s < n_subs; ++s) {
                HfWireHeader sh{};
                if (vae_mesh_.recv_bulk_raw_frame_rail0(r, sh, raw) != HF_WIRE_OK ||
                    sh.msg_type != HF_WIRE_MSG_VAE_STRIP) {
                    break;
                }
                if (raw.size() >= sizeof(vae_tile_v6::VaeSubTileVpngHdr)) {
                    vae_tile_v6::VaeSubTileVpngHdr sth{};
                    std::memcpy(&sth, raw.data(), sizeof(sth));
                    if (sth.magic == vae_tile_v6::kVaeSubTileAbortTag) break;
                }
            }
        });
    }

    void drain_strip_from_peers_locked(VaeWireRgbFmt eff_fmt,
                                       const std::array<bool, kVaeMaxRanks> &peer_mask) {
        bool any = false;
        for (uint16_t r = 1u; r < num_ranks_; ++r) {
            if (peer_mask[r]) { any = true; break; }
        }
        if (!any) return;
        comm_pool_.run_peers([&](uint16_t r) {
            if (!peer_mask[r]) return;
            HfWireHeader sh{};
            if (eff_fmt == VaeWireRgbFmt::FP16_OUTLIER) {
                std::vector<float> tmp_f32;
                (void)vae_mesh_.recv_frame(r, sh, tmp_f32);
            } else {
                auto &raw = strip_rx_scratch_[r];
                (void)vae_mesh_.recv_bulk_raw_frame_rail0(r, sh, raw);
            }
        });
    }

    bool decode_collab_tile_mode_rank0(uint32_t image_id,
                                       const std::vector<float> &lat_nchw_f32,
                                       int H_lat, int W_lat,
                                       std::vector<float> *rgb_chw_f32_out,
                                       std::vector<uint8_t> *rgb_chw_u8_out,
                                       bool dit_still_active,
                                       const PipelinedDoneCb &on_prev_done,
                                       v7_tail::TailPng *tail_png) {
        finish_pending_gather_locked(on_prev_done);
        const int req_halo = vae_tile_v6::configured_vae_tile_halo_lat();
        VaeAdaptiveLoadBalancer &active_bal =
            (dit_still_active && hf::cpu_aff::vae_tail_fix_enabled()) ? balancer_drain_ : balancer_;
        const auto wp = active_bal.plan(H_lat, W_lat, std::min(req_halo, 8), true);
        if (!wp.valid || wp.num_ranks != static_cast<int>(num_ranks_)) return false;
        last_plan_ = wp;

        int core_rows[kVaeMaxRanks]{};
        for (int r = 0; r < wp.num_ranks; ++r) core_rows[r] = wp.strips[static_cast<size_t>(r)].core_h;
        const auto tplan = vae_tile_v6::build_vae_tile_plan_from_cores(
            num_ranks_, static_cast<uint32_t>(H_lat), static_cast<uint32_t>(W_lat),
            static_cast<uint32_t>(req_halo), core_rows);
        if (!tplan.valid) return false;

        const bool local_dit_busy =
            dit_still_active &&
            (!hf::cpu_aff::vae_tail_fix_enabled() ||
             !vae_cdsp_window().hooks_observed() ||
             vae_cdsp_window().is_dit_job_active());
        comm_pool_.set_low_cpu_mode(local_dit_busy);
        if (local_dit_busy) {
            stagger_sched_.wait_pre_launch_window(true);
        } else if (!dit_still_active) {
            vae_cdsp_window().notify_dit_tail_burst();
            tail_burst_count_.fetch_add(1u, std::memory_order_relaxed);
        }

        const size_t exp_lat_elems = static_cast<size_t>(16) * static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat);
        if (lat_nchw_f32.size() != exp_lat_elems) return false;
        lat_nhwc_f16_.resize(exp_lat_elems);
        vae_unscale_lat_nchw_f32_to_nhwc_f16(lat_nchw_f32.data(), H_lat, W_lat, lat_nhwc_f16_.data());

        const VaeWireRgbFmt eff_fmt = (rgb_chw_f32_out == nullptr) ? VaeWireRgbFmt::U8_RGB_CHW : wire_rgb_fmt_;
        const bool want_f32  = (eff_fmt != VaeWireRgbFmt::U8_RGB_CHW);
        const bool want_vpng = (!want_f32 && tail_png != nullptr && HF_STREAM_USE_ZLIB);
        const uint32_t sub_rows_px = vae_tile_v6::configured_vae_subtile_rows_px();
        const auto cfg_bk = vae_tile_v6::resolve_vae_backend();

        uint32_t tflags = want_f32 ? vae_tile_v6::kTileFlagWireF32
                                   : (want_vpng ? vae_tile_v6::kTileFlagStreamVpng : vae_tile_v6::kTileFlagStreamU8);
        tflags |= dit_still_active ? vae_tile_v6::kTileFlagDitActive : vae_tile_v6::kTileFlagTailBurst;
        if (cfg_bk == vae_tile_v6::VaeBackendKind::HTP ||
            (cfg_bk == vae_tile_v6::VaeBackendKind::AUTO && !dit_still_active)) {
            tflags |= vae_tile_v6::kTileFlagPreferHtp;
        }

        std::array<uint16_t, kVaeMaxRanks> tx_order{};
        const uint16_t n_peers = static_cast<uint16_t>(num_ranks_ - 1u);
        for (uint16_t i = 0u; i < n_peers; ++i) tx_order[i] = static_cast<uint16_t>(i + 1u);
        std::sort(tx_order.begin(), tx_order.begin() + n_peers, [&](uint16_t a, uint16_t b) {
            return (static_cast<double>(tplan.tiles[a].h_tile_lat) / std::max(0.25f, wp.rank_speeds[a])) >
                   (static_cast<double>(tplan.tiles[b].h_tile_lat) / std::max(0.25f, wp.rank_speeds[b]));
        });

        std::array<bool, kVaeMaxRanks> tx_ok{};
        tx_ok[0] = true;
        comm_pool_.start_async_task([&]() {
            for (uint16_t idx = 0u; idx < n_peers; ++idx) {
                const uint16_t r = tx_order[idx];
                const auto th = vae_tile_v6::make_tile_packet_header(tplan, r, image_id, tflags, sub_rows_px);
                size_t tile_bytes = 0u;
                const uint16_t *tile_ptr = vae_tile_v6::tile_nhwc_f16_view(
                    lat_nhwc_f16_.data(), tplan, r, tile_bytes);
                tx_ok[r] = (vae_mesh_.send_raw_frame_rail0_iov2(
                    r, HF_WIRE_MSG_VAE_MID, 0u, image_id, vae_tile_v6::kVaeLatentTileF16Tag,
                    tplan.tiles[r].h_tile_lat, static_cast<uint32_t>(W_lat),
                    &th, sizeof(th), tile_ptr, tile_bytes) == HF_WIRE_OK);
            }
        });

        bool bcast_joined = false;
        auto ensure_tile_tx_joined = [&]() -> bool {
            if (!bcast_joined) {
                comm_pool_.wait_async_task();
                bcast_joined = true;
            }
            for (uint16_t r = 1u; r < num_ranks_; ++r) if (!tx_ok[r]) return false;
            return true;
        };

        static constexpr uint32_t kTileGnRounds = 30u;
        uint32_t round_idx = 0u;
        bool sync_ok = true;
        std::array<bool, kVaeMaxRanks> peers_entering_strip{};
        auto r0_gn30_cb = [&](const float loc0[64], float glob_out[64]) {
            if (round_idx == 0u && !ensure_tile_tx_joined()) {
                std::fprintf(stderr, "[HF-VAE-R0] VT16 tile TX failed before GN round 1, aborting reached peers\n");
                abort_and_drain_gn_peers_locked(
                    0u, kTileGnRounds, image_id, &tx_ok, nullptr, &tx_ok, &peers_entering_strip);
                sync_ok = false;
                glob_out[32] = -1.0f;
                return;
            }
            if (vae_mesh_.oneshot_b12x_active() &&
                vae_mesh_.run_vae_gn32_round_oneshot_star(
                    image_id, round_idx, kTileGnRounds, core_rows[0], loc0, glob_out, local_dit_busy)) {
                ++round_idx;
                return;
            }
            std::array<std::array<float, 64>, kVaeMaxRanks> loc_r{};
            std::memcpy(loc_r[0].data(), loc0, 64u * sizeof(float));
            std::array<bool, kVaeMaxRanks> gn_ok{};
            gn_ok[0] = true;
            comm_pool_.run_peers([&](uint16_t r) {
                HfWireHeader gh{};
                if (vae_mesh_.recv_gn32_prio_fast(r, gh, loc_r[r].data()) == HF_WIRE_OK &&
                    gh.msg_type == HF_WIRE_MSG_VAE_GN_LOCAL &&
                    std::isfinite(loc_r[r][32]) && loc_r[r][32] >= 0.0f) {
                    gn_ok[r] = true;
                }
            });
            for (uint16_t r = 1u; r < num_ranks_; ++r) {
                if (!gn_ok[r]) {
                    std::fprintf(stderr, "[HF-VAE-R0] VT16 GN32 peer R%u failed/aborted at round %u, broadcasting abort\n",
                                 static_cast<unsigned>(r), round_idx + 1u);
                    abort_and_drain_gn_peers_locked(
                        round_idx, kTileGnRounds, image_id, &tx_ok, nullptr, nullptr, &peers_entering_strip);
                    sync_ok = false;
                    glob_out[32] = -1.0f;
                    return;
                }
            }
            const float *ptrs[kVaeMaxRanks]{};
            for (uint16_t r = 0u; r < num_ranks_; ++r) ptrs[r] = loc_r[r].data();
            vae_merge_gn32_strips_chan(ptrs, core_rows, static_cast<int>(num_ranks_), glob_out);

            std::array<bool, kVaeMaxRanks> gn_tx_ok{};
            gn_tx_ok[0] = true;
            comm_pool_.run_peers([&](uint16_t r) {
                gn_tx_ok[r] = (vae_mesh_.send_gn32_prio_fast(
                    r, HF_WIRE_MSG_VAE_GN_GLOBAL, round_idx, image_id, 0u, glob_out) == HF_WIRE_OK);
            });
            for (uint16_t r = 1u; r < num_ranks_; ++r) {
                if (!gn_tx_ok[r]) {
                    std::fprintf(stderr, "[HF-VAE-R0] VT16 GN32 bcast failed at round %u (peer R%u), broadcasting abort\n",
                                 round_idx + 1u, static_cast<unsigned>(r));
                    abort_and_drain_gn_peers_locked(
                        round_idx, kTileGnRounds, image_id, &tx_ok, &gn_tx_ok, nullptr, &peers_entering_strip);
                    sync_ok = false;
                    glob_out[32] = -1.0f;
                    return;
                }
            }
            ++round_idx;
        };

        const auto &td0 = tplan.tiles[0];
        size_t r0_tile_bytes = 0u;
        const uint16_t *r0_tile_ptr = vae_tile_v6::tile_nhwc_f16_view(lat_nhwc_f16_.data(), tplan, 0u, r0_tile_bytes);
        (void)r0_tile_bytes;

        s0_f32_scratch_.clear();
        s0_u8_scratch_.clear();
        bool ok0 = false;
        uint32_t r0_gn_calls = 0u, r0_nans = 0u;
        float r0_pure_ms = 0.0f;
        const bool use_htp_r0 = vae_tile_v6::should_route_tile_to_htp(cfg_bk, htp_eng_.is_ready(), local_dit_busy);
        if (use_htp_r0) {
            double htp_ms = 0.0;
            ok0 = htp_eng_.decode_tile_nhwc_f16(
                r0_tile_ptr, static_cast<int>(td0.h_tile_lat), W_lat,
                static_cast<int>(td0.local_cy0), static_cast<int>(td0.local_cy1),
                want_f32 ? &s0_f32_scratch_ : nullptr,
                s0_u8_scratch_, r0_gn30_cb, r0_gn_calls, r0_nans, htp_ms);
            r0_pure_ms = static_cast<float>(htp_ms);
            if (ok0) htp_tiles_decoded_.fetch_add(1u, std::memory_order_relaxed);
        } else {
            hf_vae_ocl::VaeGpuTiming st0{};
            if (local_dit_busy) {
                eng_.set_stage_pace_callback([this](int st_id, bool heavy) {
                    stagger_sched_.pace_stage(st_id, heavy);
                });
                bg_nice10_lane_.run_throttled([&]() {
                    ok0 = eng_.decode_lat_f16_tile_local(
                        r0_tile_ptr, static_cast<int>(td0.h_tile_lat), W_lat,
                        static_cast<int>(td0.local_cy0), static_cast<int>(td0.local_cy1),
                        want_f32 ? &s0_f32_scratch_ : nullptr,
                        s0_u8_scratch_, &st0, r0_gn30_cb, false);
                });
                eng_.set_stage_pace_callback(nullptr);
            } else {
                eng_.set_stage_pace_callback(nullptr);
                ok0 = eng_.decode_lat_f16_tile_local(
                    r0_tile_ptr, static_cast<int>(td0.h_tile_lat), W_lat,
                    static_cast<int>(td0.local_cy0), static_cast<int>(td0.local_cy1),
                    want_f32 ? &s0_f32_scratch_ : nullptr,
                    s0_u8_scratch_, &st0, r0_gn30_cb, false);
            }
            r0_gn_calls = st0.gn_sync_calls;
            r0_nans     = st0.nan_count;
            r0_pure_ms  = static_cast<float>(st0.pure_gpu_ms > 0.0 ? st0.pure_gpu_ms : st0.total_ms);
        }
        const bool tx_joined_ok = ensure_tile_tx_joined();
        if (!ok0 || !tx_joined_ok || !sync_ok || r0_nans != 0u || r0_gn_calls != kTileGnRounds) {
            if (sync_ok) {
                if (round_idx < kTileGnRounds) {

                    abort_and_drain_gn_peers_locked(
                        round_idx, kTileGnRounds, image_id, &tx_ok, nullptr, &tx_ok, &peers_entering_strip);
                } else {

                    for (uint16_t r = 1u; r < num_ranks_; ++r) {
                        if (tx_ok[r]) peers_entering_strip[r] = true;
                    }
                }
            }
            drain_tile_subtiles_from_peers_locked(tplan, sub_rows_px, want_f32, peers_entering_strip);
            return false;
        }

        const uint32_t H_out = static_cast<uint32_t>(H_lat) * 8u;
        const uint32_t W_out = static_cast<uint32_t>(W_lat) * 8u;
        const size_t plane   = static_cast<size_t>(H_out) * static_cast<size_t>(W_out);

        if (want_f32) {
            if (rgb_chw_f32_out) rgb_chw_f32_out->resize(3u * plane);
            auto place_f32 = [&](uint32_t rk, const float *sf32, size_t n_el) -> bool {
                const size_t h_c = static_cast<size_t>(tplan.tiles[rk].core_h_lat) * 8u;
                const size_t y_px = static_cast<size_t>(tplan.tiles[rk].y0_lat) * 8u;
                const size_t sp_px = h_c * W_out;
                if (n_el != 3u * sp_px || !rgb_chw_f32_out) return false;
                for (size_t c = 0u; c < 3u; ++c) {
                    std::memcpy(rgb_chw_f32_out->data() + c * plane + y_px * W_out,
                                sf32 + c * sp_px, sp_px * sizeof(float));
                }
                return true;
            };
            std::array<bool, kVaeMaxRanks> g_ok{};
            g_ok[0] = place_f32(0u, s0_f32_scratch_.data(), s0_f32_scratch_.size());
            comm_pool_.run_peers([&](uint16_t r) {
                HfWireHeader sh{};
                auto &raw = strip_rx_scratch_[r];
                if (vae_mesh_.recv_bulk_raw_frame_rail0(r, sh, raw) != HF_WIRE_OK ||
                    sh.msg_type != HF_WIRE_MSG_VAE_STRIP || raw.size() < sizeof(VaeStripReplyHdr)) return;
                VaeStripReplyHdr rh{};
                std::memcpy(&rh, raw.data(), sizeof(rh));
                if (rh.nan_count != 0u || rh.magic != kVaeStripF32ChwTag) return;
                const size_t pb = raw.size() - sizeof(rh);
                if ((pb % sizeof(float)) == 0u) {
                    g_ok[r] = place_f32(r, reinterpret_cast<const float *>(raw.data() + sizeof(rh)), pb / sizeof(float));
                }
            });
            for (uint16_t r = 0u; r < num_ranks_; ++r) if (!g_ok[r]) return false;
            tile_images_decoded_.fetch_add(1u, std::memory_order_relaxed);
            tile_wire_bytes_saved_.fetch_add(
                tplan.peer_bcast_f16_bytes - tplan.peer_tile_f16_bytes, std::memory_order_relaxed);
            return true;
        }

        subtile_asm_.begin(image_id, W_out, H_out, tplan, sub_rows_px);
        std::array<bool, kVaeMaxRanks> rx_ok{};

        comm_pool_.start_peers([&](uint16_t r) {
            const uint32_t core_px = tplan.tiles[r].core_h_lat * 8u;
            const uint32_t n_subs  = vae_tile_v6::count_rank_subtiles(core_px, sub_rows_px);
            auto &raw = strip_rx_scratch_[r];
            bool peer_ok = true;
            for (uint32_t s = 0u; s < n_subs; ++s) {
                HfWireHeader sh{};
                if (vae_mesh_.recv_bulk_raw_frame_rail0(r, sh, raw) != HF_WIRE_OK ||
                    sh.msg_type != HF_WIRE_MSG_VAE_STRIP) {
                    return;
                }
                if (raw.size() >= sizeof(vae_tile_v6::VaeSubTileVpngHdr)) {
                    vae_tile_v6::VaeSubTileVpngHdr sth{};
                    std::memcpy(&sth, raw.data(), sizeof(sth));
                    if (sth.magic == vae_tile_v6::kVaeSubTileAbortTag) {
                        return;
                    }
                    if (raw.size() == sizeof(vae_tile_v6::VaeSubTileVpngHdr) ||
                        !subtile_asm_.ingest_packet(
                            sth, raw.data() + sizeof(sth), raw.size() - sizeof(sth))) {

                        peer_ok = false;
                    }
                } else {
                    peer_ok = false;
                }
            }
            rx_ok[r] = peer_ok;
        });

        const uint32_t r0_core_px = td0.core_h_lat * 8u;
        auto ingest_r0_cb = [&](const vae_tile_v6::VaeSubTileVpngHdr &sth,
                                const uint8_t *pay, size_t pay_len) -> bool {
            return subtile_asm_.ingest_packet(sth, pay, pay_len);
        };
        rx_ok[0] = want_vpng
            ? vae_tile_v6::stream_encode_rank_subtiles_vpng(
                  image_id, 0u, num_ranks_, 0u, r0_core_px, W_out, sub_rows_px,
                  r0_pure_ms, s0_u8_scratch_.data(), ingest_r0_cb)
            : vae_tile_v6::stream_encode_rank_subtiles_u8(
                  image_id, 0u, num_ranks_, 0u, r0_core_px, W_out, sub_rows_px,
                  r0_pure_ms, s0_u8_scratch_.data(), ingest_r0_cb);

        comm_pool_.wait_peers();
        for (uint16_t r = 0u; r < num_ranks_; ++r) {
            if (!rx_ok[r]) return false;
        }
        if (!subtile_asm_.all_received()) return false;

        active_bal.observe(wp, subtile_asm_.measured_rank_gpu_ms(), true);
        tile_images_decoded_.fetch_add(1u, std::memory_order_relaxed);
        tile_wire_bytes_saved_.fetch_add(
            tplan.peer_bcast_f16_bytes - tplan.peer_tile_f16_bytes, std::memory_order_relaxed);

        if (want_vpng) {
            if (rgb_chw_u8_out) tail_png->bytes.swap(*rgb_chw_u8_out);
            return subtile_asm_.assemble_png(*tail_png);
        }
        if (rgb_chw_u8_out) {
            return subtile_asm_.assemble_chw_u8(*rgb_chw_u8_out);
        }
        return true;
    }

    bool decode_collab_rank0(uint32_t image_id,
                             const std::vector<float> &lat_nchw_f32,
                             int H_lat, int W_lat,
                             std::vector<float> *rgb_chw_f32_out,
                             std::vector<uint8_t> *rgb_chw_u8_out,
                             bool dit_still_active = false,
                             const HasNextReadyFn &has_next_ready = nullptr,
                             const PipelinedDoneCb &on_prev_done = nullptr,
                             bool *deferred_out = nullptr,
                             v7_tail::TailPng *tail_png = nullptr) {
        if (deferred_out) *deferred_out = false;
        if (vae_tile_v6::vae_tile_mode_enabled()) {
            return decode_collab_tile_mode_rank0(
                image_id, lat_nchw_f32, H_lat, W_lat, rgb_chw_f32_out, rgb_chw_u8_out,
                dit_still_active, on_prev_done, tail_png);
        }
        const auto t_dec0 = std::chrono::steady_clock::now();
        VaeAdaptiveLoadBalancer &active_bal =
            (dit_still_active && hf::cpu_aff::vae_tail_fix_enabled()) ? balancer_drain_ : balancer_;
        const auto wp = active_bal.plan(H_lat, W_lat, 8);
        if (!wp.valid || wp.num_ranks != static_cast<int>(num_ranks_)) {
            finish_pending_gather_locked(on_prev_done);
            return false;
        }
        last_plan_ = wp;
        const bool local_dit_busy =
            dit_still_active &&
            (!hf::cpu_aff::vae_tail_fix_enabled() ||
             !vae_cdsp_window().hooks_observed() ||
             vae_cdsp_window().is_dit_job_active());
        comm_pool_.set_low_cpu_mode(local_dit_busy);
        if (local_dit_busy) {

            stagger_sched_.wait_pre_launch_window(true);
        } else if (!dit_still_active) {

            vae_cdsp_window().notify_dit_tail_burst();
            tail_burst_count_.fetch_add(1u, std::memory_order_relaxed);
        }

        const size_t exp_lat_elems = static_cast<size_t>(16) * static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat);
        if (lat_nchw_f32.size() != exp_lat_elems) {
            finish_pending_gather_locked(on_prev_done);
            return false;
        }
        const size_t f16_bytes = exp_lat_elems * sizeof(uint16_t);

        lat_nhwc_f16_.resize(exp_lat_elems);
        vae_unscale_lat_nchw_f32_to_nhwc_f16(lat_nchw_f32.data(), H_lat, W_lat, lat_nhwc_f16_.data());

        int core_rows[kVaeMaxRanks]{};
        size_t y_dst_px[kVaeMaxRanks]{};
        size_t acc_y = 0u;
        for (int r = 0; r < wp.num_ranks; ++r) {
            core_rows[r] = wp.strips[static_cast<size_t>(r)].core_h;
            y_dst_px[r]  = acc_y;
            acc_y += static_cast<size_t>(core_rows[r]) * 8u;
        }

        const VaeWireRgbFmt eff_fmt = (rgb_chw_f32_out == nullptr) ? VaeWireRgbFmt::U8_RGB_CHW : wire_rgb_fmt_;
        static const bool core_enabled = [] {
            const char *s = std::getenv("HF_W4_PNG_CORES");
            return !s || s[0] != '0';
        }();
        const bool png_cores = HF_STREAM_USE_ZLIB && core_enabled && tail_png && !dit_still_active &&
                               num_ranks_ >= 2u && num_ranks_ <= v7_tail::PersistentFastPngPool::kMaxBands &&
                               eff_fmt == VaeWireRgbFmt::U8_RGB_CHW && hf::cpu_aff::vae_tail_fix_enabled();
        uint32_t bcast_flags = kVaeFlagFusedMidStrip;
        if (png_cores) bcast_flags |= kVaeFlagPngCore;
        if (eff_fmt == VaeWireRgbFmt::FP32_EXACT)        bcast_flags |= kVaeFlagWireF32;
        else if (eff_fmt == VaeWireRgbFmt::FP16_OUTLIER) bcast_flags |= kVaeFlagWireFp16;
        if (dit_still_active) {
            bcast_flags |= (kVaeFlagDitActive | kVaeFlagStaggerDrain);
        } else {
            bcast_flags |= kVaeFlagTailBurst;
        }

        std::array<uint16_t, kVaeMaxRanks> tx_order{};
        const uint16_t n_peers = static_cast<uint16_t>(num_ranks_ - 1u);
        for (uint16_t i = 0u; i < n_peers; ++i) tx_order[i] = static_cast<uint16_t>(i + 1u);
        const double w_scale_pre  = static_cast<double>(W_lat) / 128.0;
        const double hw_scale_pre = (static_cast<double>(H_lat) * static_cast<double>(W_lat)) / 16384.0;
        auto est_pre_gn0_ms = [&](uint16_t rk) -> double {
            const int hs_sides = (rk == 0u || rk + 1u == num_ranks_) ? 1 : 2;
            const double mid_rows = static_cast<double>(
                std::min(H_lat, wp.strips[rk].core_h + hs_sides * (wp.eff_ov_lat + 2)));
            const double work = 57.1 * hw_scale_pre + 1.20 * mid_rows * w_scale_pre;
            return work / std::max(0.25, static_cast<double>(wp.rank_speeds[rk]));
        };
        std::sort(tx_order.begin(), tx_order.begin() + n_peers, [&](uint16_t a, uint16_t b) {
            return est_pre_gn0_ms(a) > est_pre_gn0_ms(b);
        });

        std::array<bool, kVaeMaxRanks> tx_ok{};
        tx_ok[0] = true;

        const bool trace = v7_tail::tail_trace_enabled();
        const double prep_end = trace ? v7_tail::tail_clock_ms() : 0.0;
        double bcast_ms = 0.0;
        comm_pool_.start_async_task([&]() {
            for (uint16_t idx = 0u; idx < n_peers; ++idx) {
                const uint16_t r = tx_order[idx];
                const auto &sp = wp.strips[r];
                VaeLatentBcastF16Hdr lh{};
                lh.magic     = kVaeBcastLatentF16Tag;
                lh.image_id  = image_id;
                lh.h_lat     = static_cast<uint32_t>(H_lat);
                lh.w_lat     = static_cast<uint32_t>(W_lat);
                lh.y0_lat    = static_cast<uint32_t>(sp.y0);
                lh.y1_lat    = static_cast<uint32_t>(sp.y1);
                lh.cy0_lat   = static_cast<uint32_t>(sp.cy0);
                lh.cy1_lat   = static_cast<uint32_t>(sp.cy1);
                lh.flags     = bcast_flags;
                lh.num_ranks = static_cast<uint32_t>(num_ranks_);

                tx_ok[r] = (vae_mesh_.send_raw_frame_rail0_iov2(
                    r, HF_WIRE_MSG_VAE_MID, 0u, image_id, kVaeBcastLatentF16Tag,
                    static_cast<uint32_t>(H_lat), static_cast<uint32_t>(W_lat),
                    &lh, sizeof(VaeLatentBcastF16Hdr),
                    lat_nhwc_f16_.data(), f16_bytes) == HF_WIRE_OK);
            }
            if (trace) bcast_ms = v7_tail::tail_clock_ms() - prep_end;
        });

        bool bcast_joined = false;
        auto ensure_bcast_joined = [&]() -> bool {
            if (!bcast_joined) {
                comm_pool_.wait_async_task();
                bcast_joined = true;
            }
            for (uint16_t r = 1u; r < num_ranks_; ++r) {
                if (!tx_ok[r]) return false;
            }
            return true;
        };

        static constexpr uint32_t kFusedGnRounds = 27u;
        uint32_t round_idx = 0u;
        bool sync_ok = true;
        std::array<bool, kVaeMaxRanks> peers_entering_strip{};
        hf_vae_ocl::GlobalGnSyncFn r0_cb = [&](const float loc0[64], float glob_out[64]) {
            if (round_idx == 0u) {

                finish_pending_gather_locked(on_prev_done);
                if (!ensure_bcast_joined()) {
                    std::fprintf(stderr, "[HF-VAE-R0] FP16 latent bcast failed before GN round 1, aborting reached peers\n");
                    abort_and_drain_gn_peers_locked(
                        0u, kFusedGnRounds, image_id, &tx_ok, nullptr, &tx_ok, &peers_entering_strip);
                    sync_ok = false;
                    glob_out[32] = -1.0f;
                    return;
                }
            }

            if (vae_mesh_.oneshot_b12x_active()) {
                if (vae_mesh_.run_vae_gn32_round_oneshot_star(
                        image_id, round_idx, kFusedGnRounds, core_rows[0], loc0, glob_out, local_dit_busy)) {
                    ++round_idx;
                    return;
                }
            }
            std::array<std::array<float, 64>, kVaeMaxRanks> loc_r{};
            std::memcpy(loc_r[0].data(), loc0, 64u * sizeof(float));
            std::array<bool, kVaeMaxRanks> gn_ok{};
            gn_ok[0] = true;
            comm_pool_.run_peers([&](uint16_t r) {
                HfWireHeader gh{};
                if (vae_mesh_.recv_gn32_prio_fast(r, gh, loc_r[r].data()) == HF_WIRE_OK &&
                    gh.msg_type == HF_WIRE_MSG_VAE_GN_LOCAL &&
                    std::isfinite(loc_r[r][32]) && loc_r[r][32] >= 0.0f) {
                    gn_ok[r] = true;
                }
            });
            for (uint16_t r = 1u; r < num_ranks_; ++r) {
                if (!gn_ok[r]) {
                    std::fprintf(stderr, "[HF-VAE-R0] GN32 eth0 recv/abort failed at round %u (peer R%u), broadcasting abort\n",
                                 round_idx + 1u, static_cast<unsigned>(r));
                    abort_and_drain_gn_peers_locked(
                        round_idx, kFusedGnRounds, image_id, &tx_ok, nullptr, nullptr, &peers_entering_strip);
                    sync_ok = false;
                    glob_out[32] = -1.0f;
                    return;
                }
            }
            const float *ptrs[kVaeMaxRanks]{};
            for (uint16_t r = 0u; r < num_ranks_; ++r) ptrs[r] = loc_r[r].data();
            vae_merge_gn32_strips_chan(ptrs, core_rows, static_cast<int>(num_ranks_), glob_out);

            std::array<bool, kVaeMaxRanks> gn_tx_ok{};
            gn_tx_ok[0] = true;
            comm_pool_.run_peers([&](uint16_t r) {
                gn_tx_ok[r] = (vae_mesh_.send_gn32_prio_fast(r, HF_WIRE_MSG_VAE_GN_GLOBAL, round_idx,
                                                             image_id, 0u, glob_out) == HF_WIRE_OK);
            });
            for (uint16_t r = 1u; r < num_ranks_; ++r) {
                if (!gn_tx_ok[r]) {
                    std::fprintf(stderr, "[HF-VAE-R0] GN32 eth0 bcast failed at round %u (peer R%u), broadcasting abort\n",
                                 round_idx + 1u, static_cast<unsigned>(r));
                    abort_and_drain_gn_peers_locked(
                        round_idx, kFusedGnRounds, image_id, &tx_ok, &gn_tx_ok, nullptr, &peers_entering_strip);
                    sync_ok = false;
                    glob_out[32] = -1.0f;
                    return;
                }
            }
            ++round_idx;
        };

        const auto &sp0 = wp.strips[0];
        const bool need_f32_gpu = (eff_fmt != VaeWireRgbFmt::U8_RGB_CHW);
        s0_f32_scratch_.clear();
        s0_u8_scratch_.clear();
        hf_vae_ocl::VaeGpuTiming st0{};
        bool ok0 = false;
        if (local_dit_busy) {

            eng_.set_stage_pace_callback([this](int st_id, bool heavy) {
                stagger_sched_.pace_stage(st_id, heavy);
            });
            bg_nice10_lane_.run_throttled([&]() {
                ok0 = eng_.decode_lat_f16_strip_fused(
                    lat_nhwc_f16_.data(), H_lat, W_lat,
                    sp0.y0, sp0.y1, sp0.cy0, sp0.cy1,
                    need_f32_gpu ? &s0_f32_scratch_ : nullptr,
                    s0_u8_scratch_, &st0, r0_cb, false);
            });
            eng_.set_stage_pace_callback(nullptr);
        } else {

            eng_.set_stage_pace_callback(nullptr);
            ok0 = eng_.decode_lat_f16_strip_fused(
                lat_nhwc_f16_.data(), H_lat, W_lat,
                sp0.y0, sp0.y1, sp0.cy0, sp0.cy1,
                need_f32_gpu ? &s0_f32_scratch_ : nullptr,
                s0_u8_scratch_, &st0, r0_cb, false);
        }

        finish_pending_gather_locked(on_prev_done);
        const bool bcast_ok = ensure_bcast_joined();
        if (!ok0 || !bcast_ok || !sync_ok || st0.nan_count != 0u || st0.gn_sync_calls != kFusedGnRounds) {
            if (sync_ok) {
                if (round_idx < kFusedGnRounds) {
                    abort_and_drain_gn_peers_locked(
                        round_idx, kFusedGnRounds, image_id, &tx_ok, nullptr, &tx_ok, &peers_entering_strip);
                } else {
                    for (uint16_t r = 1u; r < num_ranks_; ++r) {
                        if (tx_ok[r]) peers_entering_strip[r] = true;
                    }
                }
            }
            drain_strip_from_peers_locked(eff_fmt, peers_entering_strip);
            return false;
        }

        if (trace) std::fprintf(stderr,
            "[W4-VAE] dec img=%u rank=0 prep=%.3f bcast_async=%.3f ocl=%.3f gn_cb=%.3f calls=%u png=%d t=%.3f\n",
            image_id, prep_end - std::chrono::duration<double, std::milli>(t_dec0.time_since_epoch()).count(),
            bcast_ms, st0.total_ms, st0.gn_sync_wait_ms, st0.gn_sync_calls, int(png_cores), v7_tail::tail_clock_ms());

        const size_t H_out = static_cast<size_t>(H_lat) * 8u;
        const size_t W_out = static_cast<size_t>(W_lat) * 8u;
        const size_t plane = H_out * W_out;
        const float r0_pure_ms = static_cast<float>(st0.pure_gpu_ms > 0.0 ? st0.pure_gpu_ms : st0.total_ms);

        if (png_cores) {
            std::array<bool, kVaeMaxRanks> valid{};
            std::array<float, kVaeMaxRanks> gpu_ms{};
            gpu_ms[0] = r0_pure_ms;
            const uint32_t w = static_cast<uint32_t>(W_out);
            comm_pool_.start_peers([&](uint16_t r) {
                HfWireHeader sh{};
                auto &raw = strip_rx_scratch_[r];
                if (vae_mesh_.recv_bulk_raw_frame_rail0(r, sh, raw) != HF_WIRE_OK) return;
                const uint32_t rows = static_cast<uint32_t>(core_rows[r]) * 8u;
                valid[r] = vae_import_png_core(core_png_, sh, raw, image_id, r, w, rows, gpu_ms[r], num_ranks_);
                if (trace) std::fprintf(stderr, "[W4-VAE] rx img=%u src=%u bytes=%zu t=%.3f\n",
                                        image_id, unsigned(r), raw.size(), v7_tail::tail_clock_ms());
            });
            const uint32_t rows = static_cast<uint32_t>(core_rows[0]) * 8u;
            valid[0] = s0_u8_scratch_.size() == 3u * rows * W_out &&
                       core_png_.encode_core(0u, s0_u8_scratch_.data(), w, rows, num_ranks_);
            const double packed = trace ? v7_tail::tail_clock_ms() : 0.0;
            comm_pool_.wait_peers();
            for (uint16_t r = 0u; r < num_ranks_; ++r) if (!valid[r]) return false;
            active_bal.observe(wp, gpu_ms.data());
            const double joined = trace ? v7_tail::tail_clock_ms() : 0.0;
            if (rgb_chw_u8_out) tail_png->bytes.swap(*rgb_chw_u8_out);
            const bool ok = core_png_.join_cores(w, static_cast<uint32_t>(H_out), *tail_png, num_ranks_);
            if (trace) std::fprintf(stderr, "[W4-VAE] png img=%u r0_pack_end=%.3f rx_join=%.3f t=%.3f\n",
                                    image_id, packed, joined, v7_tail::tail_clock_ms());
            return ok;
        }

        if (eff_fmt == VaeWireRgbFmt::U8_RGB_CHW && rgb_chw_f32_out == nullptr &&
            rgb_chw_u8_out != nullptr && deferred_out != nullptr && hf::cpu_aff::vae_tail_fix_enabled()) {
            pending_gather_.active           = true;
            pending_gather_.image_id         = image_id;
            pending_gather_.dit_still_active = dit_still_active;
            pending_gather_.r0_place_ok      = false;
            pending_gather_.vae_gpu_ms       = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_dec0).count();
            pending_gather_.nan_count        = st0.nan_count;
            pending_gather_.wp               = wp;
            pending_gather_.plane            = plane;
            pending_gather_.W_out            = W_out;
            for (int r = 0; r < kVaeMaxRanks; ++r) {
                pending_gather_.y_dst_px[static_cast<size_t>(r)]    = y_dst_px[r];
                pending_gather_.g_ok[static_cast<size_t>(r)]        = false;
                pending_gather_.measured_ms[static_cast<size_t>(r)] = 0.0f;
            }
            pending_gather_.g_ok[0]        = true;
            pending_gather_.measured_ms[0] = r0_pure_ms;
            pending_gather_.rgb_chw_u8.swap(*rgb_chw_u8_out);
            pending_gather_.rgb_chw_u8.resize(3u * plane);

            comm_pool_.start_peers([this](uint16_t r) {
                HfWireHeader sh{};
                auto &raw = strip_rx_scratch_[r];
                if (vae_mesh_.recv_bulk_raw_frame_rail0(r, sh, raw) != HF_WIRE_OK ||
                    sh.msg_type != HF_WIRE_MSG_VAE_STRIP ||
                    raw.size() < sizeof(VaeStripReplyHdr)) {
                    return;
                }
                VaeStripReplyHdr rh{};
                std::memcpy(&rh, raw.data(), sizeof(VaeStripReplyHdr));
                if (rh.nan_count != 0u || rh.magic != kVaeStripU8ChwTag) return;
                pending_gather_.measured_ms[r] = rh.gpu_strip_ms;
                const uint8_t *payload = raw.data() + sizeof(VaeStripReplyHdr);
                const size_t pay_bytes = raw.size() - sizeof(VaeStripReplyHdr);
                pending_gather_.g_ok[r] = place_u8_into_pending_locked(static_cast<int>(r), payload, pay_bytes);
                if (v7_tail::tail_trace_enabled()) std::fprintf(stderr,
                    "[W4-VAE] rx img=%u src=%u bytes=%zu t=%.3f\n", sh.image_id, unsigned(r), raw.size(),
                    v7_tail::tail_clock_ms());
            });

            pending_gather_.r0_place_ok =
                place_u8_into_pending_locked(0, s0_u8_scratch_.data(), s0_u8_scratch_.size());

            if (has_next_ready && has_next_ready()) {
                *deferred_out = true;
                return true;
            }
            return finish_pending_gather_core_locked(nullptr, rgb_chw_u8_out);
        }

        if (rgb_chw_f32_out) rgb_chw_f32_out->resize(3u * plane);
        if (rgb_chw_u8_out)  rgb_chw_u8_out->resize(3u * plane);

        auto place_strip_u8 = [&](int rk, const uint8_t *su8, size_t len) -> bool {
            const size_t h_c = static_cast<size_t>(wp.strips[static_cast<size_t>(rk)].core_h) * 8u;
            const size_t sp_px = h_c * W_out;
            if (len != 3u * sp_px) return false;
            if (rgb_chw_u8_out) {
                for (size_t c = 0u; c < 3u; ++c) {
                    std::memcpy(rgb_chw_u8_out->data() + c * plane + y_dst_px[rk] * W_out,
                                su8 + c * sp_px, sp_px);
                }
            }
            if (rgb_chw_f32_out) {
                vae_u8_chw_strip_to_f32_chw(su8, rgb_chw_f32_out->data(), plane, y_dst_px[rk], h_c, W_out);
            }
            return true;
        };

        auto place_strip_f32 = [&](int rk, const float *sf32, size_t n_elems) -> bool {
            const size_t h_c = static_cast<size_t>(wp.strips[static_cast<size_t>(rk)].core_h) * 8u;
            const size_t sp_px = h_c * W_out;
            if (n_elems != 3u * sp_px) return false;
            if (rgb_chw_f32_out) {
                for (size_t c = 0u; c < 3u; ++c) {
                    std::memcpy(rgb_chw_f32_out->data() + c * plane + y_dst_px[rk] * W_out,
                                sf32 + c * sp_px, sp_px * sizeof(float));
                }
            }
            return true;
        };

        std::array<bool, kVaeMaxRanks> g_ok{};
        g_ok[0] = true;
        std::array<float, kVaeMaxRanks> measured_ms{};
        measured_ms[0] = r0_pure_ms;

        comm_pool_.start_peers([&](uint16_t r) {
            HfWireHeader sh{};
            if (eff_fmt == VaeWireRgbFmt::FP16_OUTLIER) {
                std::vector<float> sr_f32;
                if (vae_mesh_.recv_frame(r, sh, sr_f32) == HF_WIRE_OK &&
                    sh.msg_type == HF_WIRE_MSG_VAE_STRIP) {
                    g_ok[r] = place_strip_f32(static_cast<int>(r), sr_f32.data(), sr_f32.size());
                }
                return;
            }
            auto &raw = strip_rx_scratch_[r];
            if (vae_mesh_.recv_bulk_raw_frame_rail0(r, sh, raw) != HF_WIRE_OK ||
                sh.msg_type != HF_WIRE_MSG_VAE_STRIP ||
                raw.size() < sizeof(VaeStripReplyHdr)) {
                return;
            }
            VaeStripReplyHdr rh{};
            std::memcpy(&rh, raw.data(), sizeof(VaeStripReplyHdr));
            if (rh.nan_count != 0u) return;
            measured_ms[r] = rh.gpu_strip_ms;
            const uint8_t *payload = raw.data() + sizeof(VaeStripReplyHdr);
            const size_t pay_bytes = raw.size() - sizeof(VaeStripReplyHdr);
            if (rh.magic == kVaeStripU8ChwTag) {
                g_ok[r] = place_strip_u8(static_cast<int>(r), payload, pay_bytes);
            } else if (rh.magic == kVaeStripF32ChwTag && (pay_bytes % sizeof(float)) == 0u) {
                g_ok[r] = place_strip_f32(static_cast<int>(r),
                                          reinterpret_cast<const float *>(payload),
                                          pay_bytes / sizeof(float));
            }
        });

        const bool ok_r0_place = need_f32_gpu ? place_strip_f32(0, s0_f32_scratch_.data(), s0_f32_scratch_.size())
                                              : place_strip_u8(0, s0_u8_scratch_.data(), s0_u8_scratch_.size());
        comm_pool_.wait_peers();
        if (!ok_r0_place) return false;

        for (uint16_t r = 1u; r < num_ranks_; ++r) {
            if (!g_ok[r]) return false;
        }

        active_bal.observe(wp, measured_ms.data());
        return true;
    }

    void worker_loop() {

        (void)hf::cpu_aff::pin_this_thread(hf::cpu_aff::ThreadRole::VAE_WORKER, 0u);
        std::vector<uint16_t> mid_full_local;
        std::vector<uint8_t> raw;
        std::vector<float> s_f32_reuse;
        std::vector<uint8_t> s_u8_chw_reuse;
        while (!stop_worker_.load()) {
            if (strip_tx_lane_.has_failed()) {
                std::fprintf(stderr, "[HF-VAE-R%u] worker_loop exit: strip_tx_lane failed\n", rank_);
                break;
            }
            HfWireHeader hdr{};
            const HfWireStatus rx_st = vae_mesh_.recv_raw_frame_rail0_idle(0u, hdr, raw);
            if (rx_st != HF_WIRE_OK) {
                if (!stop_worker_.load()) {
                    std::fprintf(stderr, "[HF-VAE-R%u] worker_loop exit: recv_raw_frame_rail0_idle st=%d\n",
                                 rank_, static_cast<int>(rx_st));
                }
                break;
            }
            if (hdr.msg_type == HF_WIRE_MSG_CTRL_SHUTDOWN) break;
            if (hdr.msg_type != HF_WIRE_MSG_VAE_MID) {
                std::fprintf(stderr, "[HF-VAE-R%u] worker_loop exit: unexpected msg_type=%u\n",
                             rank_, static_cast<unsigned>(hdr.msg_type));
                break;
            }

            if (hdr.block_id == kVaePrewarmPingTag && raw.size() == sizeof(VaePrewarmPingHdr)) {
                if (!strip_tx_lane_.flush()) break;
                VaePrewarmPingHdr ph{};
                std::memcpy(&ph, raw.data(), sizeof(ph));
                (void)eng_.prewarm_lightweight();
                if (htp_eng_.is_ready()) (void)htp_eng_.prewarm();
                float loc_mv[64]{}, glob_mr[64]{};
                for (int i = 0; i < 32; ++i) { loc_mv[i] = 0.0f; loc_mv[32 + i] = 1.0f; }
                if (!(vae_mesh_.oneshot_b12x_active() &&
                      vae_mesh_.run_vae_gn32_round_oneshot_star(
                          ph.seq_id, 0u, 1u, 32, loc_mv, glob_mr, false))) {
                    if (vae_mesh_.send_gn32_prio_fast(
                            0u, HF_WIRE_MSG_VAE_GN_LOCAL, 0u, ph.seq_id, rank_, loc_mv) != HF_WIRE_OK) {
                        break;
                    }
                    HfWireHeader gh{};
                    if (vae_mesh_.recv_gn32_prio_fast(0u, gh, glob_mr) != HF_WIRE_OK) break;
                }
                continue;
            }

            if (hdr.block_id == vae_tile_v6::kVaeLatentTileF16Tag &&
                raw.size() >= sizeof(vae_tile_v6::VaeLatentTilePktHdr)) {
                if (!strip_tx_lane_.flush()) break;
                vae_tile_v6::VaeLatentTilePktHdr th{};
                std::memcpy(&th, raw.data(), sizeof(th));
                const uint32_t core_h_lat = (th.y1_lat > th.y0_lat) ? (th.y1_lat - th.y0_lat) : 0u;
                const uint32_t h_tile_lat = th.halo_top + core_h_lat + th.halo_bot;
                const size_t exp_tile_bytes =
                    static_cast<size_t>(16u) * h_tile_lat * th.full_w_lat * sizeof(uint16_t);
                if (th.magic != vae_tile_v6::kVaeLatentTileF16Tag ||
                    core_h_lat == 0u || th.y1_lat > th.full_h_lat ||
                    raw.size() != sizeof(th) + exp_tile_bytes) {
                    break;
                }
                const uint16_t *tile_f16 = reinterpret_cast<const uint16_t *>(raw.data() + sizeof(th));
                const bool tail_burst = (th.flags & vae_tile_v6::kTileFlagTailBurst) != 0u;
                const bool dit_active = !tail_burst && ((th.flags & vae_tile_v6::kTileFlagDitActive) != 0u);
                if (tail_burst) {
                    vae_cdsp_window().notify_dit_tail_burst();
                    tail_burst_count_.fetch_add(1u, std::memory_order_relaxed);
                }
                const bool local_dit_busy =
                    dit_active &&
                    (!hf::cpu_aff::vae_tail_fix_enabled() ||
                     !vae_cdsp_window().hooks_observed() ||
                     vae_cdsp_window().is_dit_job_active());

                static constexpr uint32_t kTileGnRounds = 30u;
                uint32_t round_idx = 0u;
                bool sync_ok = true;
                bool gn_wire_err = false;
                const int my_core_rows = static_cast<int>(core_h_lat);
                auto w_gn30_cb = [&](const float loc_mv[64], float glob_mr[64]) {
                    if (vae_mesh_.oneshot_b12x_active() &&
                        vae_mesh_.run_vae_gn32_round_oneshot_star(
                            th.image_id, round_idx, kTileGnRounds, my_core_rows, loc_mv, glob_mr, local_dit_busy)) {
                        if (glob_mr[32] < 0.0f || !std::isfinite(glob_mr[32])) {
                            std::fprintf(stderr, "[HF-VAE-R%u] VT16 GN32 abort sentinel via UDP at round %u\n",
                                         rank_, round_idx + 1u);
                            sync_ok = false;
                            glob_mr[32] = -1.0f;
                            return;
                        }
                        ++round_idx;
                        return;
                    }
                    if (vae_mesh_.send_gn32_prio_fast(
                            0u, HF_WIRE_MSG_VAE_GN_LOCAL, round_idx, th.image_id, rank_, loc_mv) != HF_WIRE_OK) {
                        gn_wire_err = true;
                        sync_ok = false;
                        glob_mr[32] = -1.0f;
                        return;
                    }
                    HfWireHeader gh{};
                    if (vae_mesh_.recv_gn32_prio_fast(0u, gh, glob_mr) != HF_WIRE_OK ||
                        gh.msg_type != HF_WIRE_MSG_VAE_GN_GLOBAL) {
                        gn_wire_err = true;
                        sync_ok = false;
                        glob_mr[32] = -1.0f;
                        return;
                    }
                    if (glob_mr[32] < 0.0f || !std::isfinite(glob_mr[32])) {
                        std::fprintf(stderr, "[HF-VAE-R%u] VT16 GN32 abort sentinel received at round %u\n",
                                     rank_, round_idx + 1u);
                        sync_ok = false;
                        glob_mr[32] = -1.0f;
                        return;
                    }
                    ++round_idx;
                };

                const bool want_f32  = (th.flags & vae_tile_v6::kTileFlagWireF32) != 0u;
                const bool want_vpng = !want_f32 && ((th.flags & vae_tile_v6::kTileFlagStreamVpng) != 0u);
                s_f32_reuse.clear();
                s_u8_chw_reuse.clear();

                const auto cfg_bk = vae_tile_v6::resolve_vae_backend();
                const bool prefer_htp = ((th.flags & vae_tile_v6::kTileFlagPreferHtp) != 0u) ||
                                        (cfg_bk == vae_tile_v6::VaeBackendKind::HTP);
                const bool use_htp_w = prefer_htp &&
                    vae_tile_v6::should_route_tile_to_htp(
                        (cfg_bk == vae_tile_v6::VaeBackendKind::OCL) ? vae_tile_v6::VaeBackendKind::AUTO : cfg_bk,
                        htp_eng_.is_ready(), local_dit_busy);

                bool ok = false;
                uint32_t gn_calls = 0u, nans = 0u;
                float pure_ms = 0.0f;
                const int cy0_loc = static_cast<int>(th.halo_top);
                const int cy1_loc = static_cast<int>(th.halo_top + core_h_lat);

                if (use_htp_w) {
                    double htp_ms = 0.0;
                    ok = htp_eng_.decode_tile_nhwc_f16(
                        tile_f16, static_cast<int>(h_tile_lat), static_cast<int>(th.full_w_lat),
                        cy0_loc, cy1_loc, want_f32 ? &s_f32_reuse : nullptr,
                        s_u8_chw_reuse, w_gn30_cb, gn_calls, nans, htp_ms);
                    pure_ms = static_cast<float>(htp_ms);
                    if (ok) htp_tiles_decoded_.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    hf_vae_ocl::VaeGpuTiming stm{};
                    if (local_dit_busy) {
                        eng_.set_stage_pace_callback([this](int st_id, bool heavy) {
                            stagger_sched_.pace_stage(st_id, heavy);
                        });
                        bg_nice10_lane_.run_throttled([&]() {
                            ok = eng_.decode_lat_f16_tile_local(
                                tile_f16, static_cast<int>(h_tile_lat), static_cast<int>(th.full_w_lat),
                                cy0_loc, cy1_loc, want_f32 ? &s_f32_reuse : nullptr,
                                s_u8_chw_reuse, &stm, w_gn30_cb, false);
                        });
                        eng_.set_stage_pace_callback(nullptr);
                    } else {
                        eng_.set_stage_pace_callback(nullptr);
                        ok = eng_.decode_lat_f16_tile_local(
                            tile_f16, static_cast<int>(h_tile_lat), static_cast<int>(th.full_w_lat),
                            cy0_loc, cy1_loc, want_f32 ? &s_f32_reuse : nullptr,
                            s_u8_chw_reuse, &stm, w_gn30_cb, false);
                    }
                    gn_calls = stm.gn_sync_calls;
                    nans     = stm.nan_count;
                    pure_ms  = static_cast<float>(stm.pure_gpu_ms > 0.0 ? stm.pure_gpu_ms : stm.total_ms);
                }

                const uint32_t h_c_out = core_h_lat * 8u;
                const uint32_t w_out   = th.full_w_lat * 8u;
                const uint32_t y0_px   = th.y0_lat * 8u;

                auto send_vt16_abort_strip = [&]() -> bool {
                    if (want_f32) {
                        VaeStripReplyHdr rh{};
                        rh.magic        = kVaeStripF32ChwTag;
                        rh.rank         = rank_;
                        rh.h_core_out   = h_c_out;
                        rh.w_out        = w_out;
                        rh.nan_count    = std::max<uint32_t>(1u, nans);
                        rh.gpu_strip_ms = pure_ms;
                        return vae_mesh_.send_raw_frame_rail0_iov2(
                            0u, HF_WIRE_MSG_VAE_STRIP, 0u, th.image_id,
                            kVaeStripF32ChwTag, 3u * h_c_out, w_out,
                            &rh, sizeof(rh), nullptr, 0u) == HF_WIRE_OK;
                    }
                    vae_tile_v6::VaeSubTileVpngHdr ah{};
                    ah.magic    = vae_tile_v6::kVaeSubTileAbortTag;
                    ah.image_id = th.image_id;
                    ah.rank     = rank_;
                    ah.width_px = w_out;
                    return vae_mesh_.send_raw_frame_rail0_iov2(
                        0u, HF_WIRE_MSG_VAE_STRIP, 0u, th.image_id,
                        ah.magic, 0u, w_out, &ah, sizeof(ah), nullptr, 0u) == HF_WIRE_OK;
                };

                if (!ok || !sync_ok || nans != 0u || gn_calls != kTileGnRounds) {
                    std::fprintf(stderr, "[HF-VAE-R%u] VT16 job %u err (ok=%d sync=%d wire=%d nan=%u gn=%u rd=%u)\n",
                                 rank_, th.image_id, ok ? 1 : 0, sync_ok ? 1 : 0,
                                 gn_wire_err ? 1 : 0, nans, gn_calls, round_idx);
                    if (gn_wire_err) break;
                    if (sync_ok && round_idx < kTileGnRounds) {

                        float loc_abort[64]{}, glob_reply[64]{};
                        loc_abort[32] = -1.0f;
                        if (vae_mesh_.send_gn32_prio_fast(
                                0u, HF_WIRE_MSG_VAE_GN_LOCAL, round_idx, th.image_id, rank_, loc_abort) != HF_WIRE_OK) {
                            break;
                        }
                        HfWireHeader gh{};
                        if (vae_mesh_.recv_gn32_prio_fast(0u, gh, glob_reply) != HF_WIRE_OK ||
                            gh.msg_type != HF_WIRE_MSG_VAE_GN_GLOBAL) {
                            break;
                        }
                    } else if (sync_ok && round_idx == kTileGnRounds) {

                        if (!send_vt16_abort_strip()) break;
                    }
                    continue;
                }

                if (want_f32) {
                    VaeStripReplyHdr rh{};
                    rh.magic        = kVaeStripF32ChwTag;
                    rh.rank         = rank_;
                    rh.h_core_out   = h_c_out;
                    rh.w_out        = w_out;
                    rh.nan_count    = 0u;
                    rh.gpu_strip_ms = pure_ms;
                    const size_t pb = s_f32_reuse.size() * sizeof(float);
                    if (vae_mesh_.send_raw_frame_rail0_iov2(
                            0u, HF_WIRE_MSG_VAE_STRIP, 0u, th.image_id,
                            kVaeStripF32ChwTag, 3u * h_c_out, w_out,
                            &rh, sizeof(rh), s_f32_reuse.data(), pb) != HF_WIRE_OK) {
                        break;
                    }
                    continue;
                }

                bool wire_tx_err = false;
                auto send_sub_cb = [&](const vae_tile_v6::VaeSubTileVpngHdr &sth,
                                       const uint8_t *pay, size_t pay_len) -> bool {
                    if (vae_mesh_.send_raw_frame_rail0_iov2(
                            0u, HF_WIRE_MSG_VAE_STRIP, sth.sub_idx, th.image_id,
                            sth.magic, 3u * sth.rows_px, w_out,
                            &sth, sizeof(sth), pay, pay_len) != HF_WIRE_OK) {
                        wire_tx_err = true;
                        return false;
                    }
                    return true;
                };
                const bool tx_sub_ok = want_vpng
                    ? vae_tile_v6::stream_encode_rank_subtiles_vpng(
                          th.image_id, rank_, static_cast<uint16_t>(th.num_tiles),
                          y0_px, h_c_out, w_out, th.sub_rows, pure_ms,
                          s_u8_chw_reuse.data(), send_sub_cb)
                    : vae_tile_v6::stream_encode_rank_subtiles_u8(
                          th.image_id, rank_, static_cast<uint16_t>(th.num_tiles),
                          y0_px, h_c_out, w_out, th.sub_rows, pure_ms,
                          s_u8_chw_reuse.data(), send_sub_cb);
                if (!tx_sub_ok) {
                    if (wire_tx_err) break;

                    std::fprintf(stderr, "[HF-VAE-R%u] VT16 subtile encode err job %u, sending abort & keeping worker alive\n",
                                 rank_, th.image_id);
                    if (!send_vt16_abort_strip()) break;
                }
                continue;
            }

            if (hdr.block_id == kVaeBcastLatentF16Tag && raw.size() >= sizeof(VaeLatentBcastF16Hdr)) {
                VaeLatentBcastF16Hdr lh{};
                std::memcpy(&lh, raw.data(), sizeof(VaeLatentBcastF16Hdr));
                const size_t exp_f16_bytes = static_cast<size_t>(16u) * lh.h_lat * lh.w_lat * sizeof(uint16_t);
                if (lh.magic != kVaeBcastLatentF16Tag ||
                    raw.size() != sizeof(VaeLatentBcastF16Hdr) + exp_f16_bytes ||
                    lh.y1_lat <= lh.y0_lat || lh.y1_lat > lh.h_lat) {
                    break;
                }
                const uint16_t *lat_f16 = reinterpret_cast<const uint16_t *>(raw.data() + sizeof(VaeLatentBcastF16Hdr));
                const bool tail_burst = ((lh.flags & kVaeFlagTailBurst) != 0u);
                const bool dit_active = !tail_burst && (((lh.flags & kVaeFlagDitActive) != 0u) ||
                                                        ((lh.flags & kVaeFlagStaggerDrain) != 0u));
                if (tail_burst) {
                    vae_cdsp_window().notify_dit_tail_burst();
                    tail_burst_count_.fetch_add(1u, std::memory_order_relaxed);
                }

                const bool local_dit_busy =
                    dit_active &&
                    (!hf::cpu_aff::vae_tail_fix_enabled() ||
                     !vae_cdsp_window().hooks_observed() ||
                     vae_cdsp_window().is_dit_job_active());

                static constexpr uint32_t kFusedGnRounds = 27u;
                uint32_t round_idx = 0u;
                bool sync_ok = true;
                bool gn_wire_err = false;
                const int my_core_rows = static_cast<int>(lh.cy1_lat - lh.cy0_lat);
                hf_vae_ocl::GlobalGnSyncFn w_cb = [&](const float loc_mv[64], float glob_mr[64]) {

                    if (vae_mesh_.oneshot_b12x_active()) {
                        if (vae_mesh_.run_vae_gn32_round_oneshot_star(
                                lh.image_id, round_idx, kFusedGnRounds, my_core_rows, loc_mv, glob_mr, local_dit_busy)) {
                            if (glob_mr[32] < 0.0f || !std::isfinite(glob_mr[32])) {
                                std::fprintf(stderr, "[HF-VAE-R%u] GN32 abort sentinel received via UDP at round %u\n",
                                             rank_, round_idx + 1u);
                                sync_ok = false;
                                glob_mr[32] = -1.0f;
                                return;
                            }
                            ++round_idx;
                            return;
                        }
                    }
                    if (vae_mesh_.send_gn32_prio_fast(0u, HF_WIRE_MSG_VAE_GN_LOCAL, round_idx,
                                                      lh.image_id, rank_, loc_mv) != HF_WIRE_OK) {
                        std::fprintf(stderr, "[HF-VAE-R%u] GN32 eth0 send failed at round %u\n", rank_, round_idx + 1u);
                        gn_wire_err = true;
                        sync_ok = false;
                        glob_mr[32] = -1.0f;
                        return;
                    }
                    HfWireHeader gh{};
                    if (vae_mesh_.recv_gn32_prio_fast(0u, gh, glob_mr) != HF_WIRE_OK ||
                        gh.msg_type != HF_WIRE_MSG_VAE_GN_GLOBAL) {
                        std::fprintf(stderr, "[HF-VAE-R%u] GN32 eth0 recv failed at round %u\n", rank_, round_idx + 1u);
                        gn_wire_err = true;
                        sync_ok = false;
                        glob_mr[32] = -1.0f;
                        return;
                    }
                    if (glob_mr[32] < 0.0f || !std::isfinite(glob_mr[32])) {
                        std::fprintf(stderr, "[HF-VAE-R%u] GN32 abort sentinel received at round %u\n",
                                     rank_, round_idx + 1u);
                        sync_ok = false;
                        glob_mr[32] = -1.0f;
                        return;
                    }
                    ++round_idx;
                };

                const bool want_f32  = ((lh.flags & kVaeFlagWireF32) != 0u);
                const bool want_fp16 = ((lh.flags & kVaeFlagWireFp16) != 0u);
                s_f32_reuse.clear();
                s_u8_chw_reuse.clear();
                hf_vae_ocl::VaeGpuTiming stm{};
                bool ok = false;
                if (local_dit_busy) {
                    eng_.set_stage_pace_callback([this](int st_id, bool heavy) {
                        stagger_sched_.pace_stage(st_id, heavy);
                    });
                    bg_nice10_lane_.run_throttled([&]() {
                        ok = eng_.decode_lat_f16_strip_fused(
                            lat_f16, static_cast<int>(lh.h_lat), static_cast<int>(lh.w_lat),
                            static_cast<int>(lh.y0_lat), static_cast<int>(lh.y1_lat),
                            static_cast<int>(lh.cy0_lat), static_cast<int>(lh.cy1_lat),
                            (want_f32 || want_fp16) ? &s_f32_reuse : nullptr,
                            s_u8_chw_reuse, &stm, w_cb, false);
                    });
                    eng_.set_stage_pace_callback(nullptr);
                } else {
                    eng_.set_stage_pace_callback(nullptr);
                    ok = eng_.decode_lat_f16_strip_fused(
                        lat_f16, static_cast<int>(lh.h_lat), static_cast<int>(lh.w_lat),
                        static_cast<int>(lh.y0_lat), static_cast<int>(lh.y1_lat),
                        static_cast<int>(lh.cy0_lat), static_cast<int>(lh.cy1_lat),
                        (want_f32 || want_fp16) ? &s_f32_reuse : nullptr,
                        s_u8_chw_reuse, &stm, w_cb, false);
                }
                if (!ok || !sync_ok || stm.nan_count != 0u || stm.gn_sync_calls != kFusedGnRounds) {
                    std::fprintf(stderr, "[HF-VAE-R%u] PathA job %u err (ok=%d sync=%d wire=%d nan=%u gn=%u rd=%u), recovering\n",
                                 rank_, lh.image_id, ok ? 1 : 0, sync_ok ? 1 : 0,
                                 gn_wire_err ? 1 : 0, stm.nan_count, stm.gn_sync_calls, round_idx);
                    if (gn_wire_err) break;
                    if (sync_ok && round_idx < kFusedGnRounds) {
                        float loc_abort[64]{}, glob_reply[64]{};
                        loc_abort[32] = -1.0f;
                        if (vae_mesh_.send_gn32_prio_fast(
                                0u, HF_WIRE_MSG_VAE_GN_LOCAL, round_idx, lh.image_id, rank_, loc_abort) != HF_WIRE_OK) {
                            break;
                        }
                        HfWireHeader gh{};
                        if (vae_mesh_.recv_gn32_prio_fast(0u, gh, glob_reply) != HF_WIRE_OK ||
                            gh.msg_type != HF_WIRE_MSG_VAE_GN_GLOBAL) {
                            break;
                        }
                    } else if (sync_ok && round_idx == kFusedGnRounds && !want_fp16) {
                        if (!strip_tx_lane_.flush()) break;
                        const uint32_t h_c_err = (lh.cy1_lat - lh.cy0_lat) * 8u;
                        const uint32_t w_err   = lh.w_lat * 8u;
                        VaeStripReplyHdr rh{};
                        rh.magic        = want_f32 ? kVaeStripF32ChwTag : kVaeStripU8ChwTag;
                        rh.rank         = rank_;
                        rh.h_core_out   = h_c_err;
                        rh.w_out        = w_err;
                        rh.nan_count    = std::max<uint32_t>(1u, stm.nan_count);
                        rh.gpu_strip_ms = 0.0f;
                        if (vae_mesh_.send_raw_frame_rail0_iov2(
                                0u, HF_WIRE_MSG_VAE_STRIP, 0u, lh.image_id,
                                rh.magic, 3u * h_c_err, w_err, &rh, sizeof(rh), nullptr, 0u) != HF_WIRE_OK) {
                            break;
                        }
                    }
                    continue;
                }

                if (v7_tail::tail_trace_enabled()) std::fprintf(stderr,
                    "[W4-VAE] dec img=%u rank=%u ocl=%.3f gn_cb=%.3f calls=%u busy=%d t=%.3f\n",
                    lh.image_id, unsigned(rank_), stm.total_ms, stm.gn_sync_wait_ms, stm.gn_sync_calls,
                    int(local_dit_busy), v7_tail::tail_clock_ms());
                const uint32_t h_c_out = (lh.cy1_lat - lh.cy0_lat) * 8u;
                const uint32_t w_out   = lh.w_lat * 8u;
                const float pure_ms    = static_cast<float>(stm.pure_gpu_ms > 0.0 ? stm.pure_gpu_ms : stm.total_ms);

                if (want_fp16) {
                    if (!strip_tx_lane_.flush()) break;
                    if (vae_mesh_.send_frame(0u, HF_WIRE_MSG_VAE_STRIP, 0u, lh.image_id, rank_,
                                             3u * h_c_out, w_out, HF_WIRE_ENC_FP16_OUTLIER_F32,
                                             s_f32_reuse.data()) != HF_WIRE_OK) {
                        break;
                    }
                } else if (want_f32) {
                    if (!strip_tx_lane_.flush()) break;
                    VaeStripReplyHdr rh{};
                    rh.magic        = kVaeStripF32ChwTag;
                    rh.rank         = rank_;
                    rh.h_core_out   = h_c_out;
                    rh.w_out        = w_out;
                    rh.nan_count    = stm.nan_count;
                    rh.gpu_strip_ms = pure_ms;
                    const size_t pb = s_f32_reuse.size() * sizeof(float);
                    if (vae_mesh_.send_raw_frame_rail0_iov2(
                            0u, HF_WIRE_MSG_VAE_STRIP, 0u, lh.image_id,
                            kVaeStripF32ChwTag, 3u * h_c_out, w_out,
                            &rh, sizeof(VaeStripReplyHdr), s_f32_reuse.data(), pb) != HF_WIRE_OK) {
                        break;
                    }
                } else {
                    VaeStripReplyHdr rh{};
                    rh.magic        = kVaeStripU8ChwTag;
                    rh.rank         = rank_;
                    rh.h_core_out   = h_c_out;
                    rh.w_out        = w_out;
                    rh.nan_count    = stm.nan_count;
                    rh.gpu_strip_ms = pure_ms;
                    if (tail_burst && (lh.flags & kVaeFlagPngCore) &&
                        num_ranks_ >= 2u && num_ranks_ <= v7_tail::PersistentFastPngPool::kMaxBands &&
                        s_u8_chw_reuse.size() == 3u * static_cast<size_t>(h_c_out) * w_out &&
                        core_png_.encode_core(rank_, s_u8_chw_reuse.data(), w_out, h_c_out, num_ranks_) &&
                        core_png_.core_data(rank_).size() + sizeof(VaePngCoreHdr) <
                            s_u8_chw_reuse.size() + sizeof(VaeStripReplyHdr)) {
                        if (!strip_tx_lane_.flush()) break;
                        const auto &raw_core = core_png_.core_data(rank_);
                        if (v7_tail::tail_trace_enabled()) std::fprintf(stderr,
                            "[W4-VAE] pack img=%u rank=%u bytes=%zu t=%.3f\n", lh.image_id, unsigned(rank_),
                            raw_core.size(), v7_tail::tail_clock_ms());
                        rh.magic = kVaePngCoreTag;
                        VaePngCoreHdr ph{rh, core_png_.core_adler(rank_), static_cast<uint32_t>(raw_core.size())};
                        if (vae_mesh_.send_raw_frame_rail0_iov2(
                                0u, HF_WIRE_MSG_VAE_STRIP, 0u, lh.image_id, rh.magic, 3u * h_c_out, w_out,
                                &ph, sizeof(ph), raw_core.data(), raw_core.size()) != HF_WIRE_OK) break;
                    } else if (hf::cpu_aff::vae_tail_fix_enabled()) {

                        if (!strip_tx_lane_.enqueue_u8_strip(lh.image_id, h_c_out, w_out, rh, s_u8_chw_reuse)) {
                            break;
                        }
                    } else {
                        if (vae_mesh_.send_raw_frame_rail0_iov2(
                                0u, HF_WIRE_MSG_VAE_STRIP, 0u, lh.image_id,
                                kVaeStripU8ChwTag, 3u * h_c_out, w_out,
                                &rh, sizeof(VaeStripReplyHdr), s_u8_chw_reuse.data(), s_u8_chw_reuse.size()) != HF_WIRE_OK) {
                            break;
                        }
                    }
                }
                continue;
            }
            if (!strip_tx_lane_.flush()) break;

            uint32_t img_id = 0u;
            uint32_t h_strip_lat = 0u;
            uint32_t w_lat = 0u;
            uint32_t core_y0_lat = 0u;
            uint32_t core_y1_lat = 0u;
            float init_gn_64[64]{};
            const uint16_t *mid_ptr = nullptr;

            if (hdr.block_id == kVaeBcastLatentTag && raw.size() >= sizeof(VaeLatentBcastHdr)) {
                VaeLatentBcastHdr lh{};
                std::memcpy(&lh, raw.data(), sizeof(VaeLatentBcastHdr));
                const size_t exp_lat_bytes = static_cast<size_t>(16u) * lh.h_lat * lh.w_lat * sizeof(float);
                if (lh.magic != kVaeBcastLatentTag ||
                    raw.size() != sizeof(VaeLatentBcastHdr) + exp_lat_bytes ||
                    lh.y1_lat <= lh.y0_lat || lh.y1_lat > lh.h_lat) {
                    break;
                }
                const float *lat_ptr = reinterpret_cast<const float *>(raw.data() + sizeof(VaeLatentBcastHdr));
                hf_vae_ocl::VaeGpuTiming mid_tm{};
                if (!eng_.decode_mid_only(lat_ptr, static_cast<int>(lh.h_lat), static_cast<int>(lh.w_lat),
                                          mid_full_local, &mid_tm, false, init_gn_64)) {
                    std::fprintf(stderr, "[HF-VAE-R%u] PathB mid_only err job %u, recovering\n", rank_, lh.image_id);
                    continue;
                }
                img_id      = lh.image_id;
                h_strip_lat = lh.y1_lat - lh.y0_lat;
                w_lat       = lh.w_lat;
                core_y0_lat = lh.cy0_lat;
                core_y1_lat = lh.cy1_lat;
                mid_ptr     = mid_full_local.data() + static_cast<size_t>(lh.y0_lat) * static_cast<size_t>(lh.w_lat) * 512u;
            } else if (raw.size() >= sizeof(VaeMidStripHdr)) {
                VaeMidStripHdr mh{};
                std::memcpy(&mh, raw.data(), sizeof(VaeMidStripHdr));
                const size_t exp_slice_bytes = static_cast<size_t>(mh.h_strip_lat) * static_cast<size_t>(mh.w_lat) * 512u * 2u;
                if (raw.size() != sizeof(VaeMidStripHdr) + exp_slice_bytes) break;
                img_id      = mh.image_id;
                h_strip_lat = mh.h_strip_lat;
                w_lat       = mh.w_lat;
                core_y0_lat = mh.core_y0_lat;
                core_y1_lat = mh.core_y1_lat;
                std::memcpy(init_gn_64, mh.init_gn_64, sizeof(init_gn_64));
                mid_ptr     = reinterpret_cast<const uint16_t *>(raw.data() + sizeof(VaeMidStripHdr));
            } else {
                break;
            }

            uint32_t round_idx = 0u;
            bool sync_ok = true;
            const int my_core_rows_b = static_cast<int>(core_y1_lat - core_y0_lat);
            hf_vae_ocl::GlobalGnSyncFn w_cb = [&](const float loc_mv[64], float glob_mr[64]) {

                if (vae_mesh_.oneshot_b12x_active()) {
                    if (vae_mesh_.run_vae_gn32_round_oneshot_star(
                            img_id, round_idx, 24u, my_core_rows_b, loc_mv, glob_mr)) {
                        if (glob_mr[32] < 0.0f || !std::isfinite(glob_mr[32])) {
                            sync_ok = false;
                            glob_mr[32] = -1.0f;
                            return;
                        }
                        ++round_idx;
                        return;
                    }
                }
                if (vae_mesh_.send_gn32_prio_fast(0u, HF_WIRE_MSG_VAE_GN_LOCAL, round_idx,
                                                  img_id, rank_, loc_mv) != HF_WIRE_OK) {
                    sync_ok = false;
                    glob_mr[32] = -1.0f;
                    return;
                }
                HfWireHeader gh{};
                if (vae_mesh_.recv_gn32_prio_fast(0u, gh, glob_mr) != HF_WIRE_OK ||
                    gh.msg_type != HF_WIRE_MSG_VAE_GN_GLOBAL) {
                    sync_ok = false;
                    glob_mr[32] = -1.0f;
                    return;
                }
                if (glob_mr[32] < 0.0f || !std::isfinite(glob_mr[32])) {
                    sync_ok = false;
                    glob_mr[32] = -1.0f;
                    return;
                }
                ++round_idx;
            };

            std::vector<float> s_f32;
            std::vector<uint8_t> s_u8;
            hf_vae_ocl::VaeGpuTiming stm{};
            const bool ok = eng_.decode_strip_up3_to_out(
                mid_ptr, static_cast<int>(h_strip_lat), static_cast<int>(w_lat),
                static_cast<int>(core_y0_lat), static_cast<int>(core_y1_lat),
                s_f32, s_u8, &stm, w_cb, false, init_gn_64);
            if (!ok || !sync_ok || stm.nan_count != 0u) {
                std::fprintf(stderr, "[HF-VAE-R%u] PathB strip err job %u (ok=%d sync=%d nan=%u), recovering\n",
                             rank_, img_id, ok ? 1 : 0, sync_ok ? 1 : 0, stm.nan_count);
                continue;
            }

            const uint32_t h_c_out = (core_y1_lat - core_y0_lat) * 8u;
            const uint32_t w_out   = w_lat * 8u;
            if (vae_mesh_.send_frame(0u, HF_WIRE_MSG_VAE_STRIP, 0u, img_id, rank_,
                                     3u * h_c_out, w_out, HF_WIRE_ENC_FP16_OUTLIER_F32, s_f32.data()) != HF_WIRE_OK) {
                break;
            }
        }
    }

    uint16_t                                     rank_          = 0u;
    uint16_t                                     hub_rank_      = 1u;
    uint16_t                                     num_ranks_     = 4u;
    uint32_t                                     v81_mask_      = 0x2u;
    bool                                         collab_4phone_ = false;
    bool                                         r0_local_ready_= false;
    bool                                         ready_         = false;
    VaeWireRgbFmt                                wire_rgb_fmt_  = VaeWireRgbFmt::U8_RGB_CHW;
    std::atomic<bool>                            stop_worker_{false};
    std::atomic<uint64_t>                        tail_burst_count_{0u};
    std::atomic<uint64_t>                        tile_images_decoded_{0u};
    std::atomic<uint64_t>                        tile_wire_bytes_saved_{0u};
    std::atomic<uint64_t>                        htp_tiles_decoded_{0u};
    hf_vae_ocl::HfVaeOclEngine                   eng_;
    vae_tile_v6::HfVaeHtpTileEngine              htp_eng_;
    vae_tile_v6::VaeSubTileStreamAssembler       subtile_asm_;
    HfDualRailTcpMesh                            vae_mesh_;
    VaePeerCommPool                              comm_pool_;
    VaeAdaptiveLoadBalancer                      balancer_;
    VaeAdaptiveLoadBalancer                      balancer_drain_;
    VaeDrainWindowScheduler                      stagger_sched_;
    VaeNice10Lane                                bg_nice10_lane_;
    VaeStripTxLane                               strip_tx_lane_;
    v7_tail::PersistentFastPngPool               core_png_{1u};
    VaeTailPngRlePool                            tail_png_pool_{4u};
    VaeWeightedStripPlan                         last_plan_{};
    PendingGather                                pending_gather_{};
    std::thread                                  worker_thr_;
    std::mutex                                   decode_mu_;
    std::vector<uint16_t>                        lat_nhwc_f16_;
    std::vector<uint8_t>                         bcast_pkt_;
    std::vector<float>                           s0_f32_scratch_;
    std::vector<uint8_t>                         s0_u8_scratch_;
    std::array<std::vector<uint8_t>, kVaeMaxRanks> gn_rx_scratch_;
    std::array<std::vector<uint8_t>, kVaeMaxRanks> strip_rx_scratch_;
};
#endif

#if !defined(_WIN32)

#endif

}

#endif
