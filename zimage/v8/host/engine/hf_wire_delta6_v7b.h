#ifndef HF_WIRE_DELTA6_V7B_H
#define HF_WIRE_DELTA6_V7B_H

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__aarch64__) || defined(__ARM_NEON)
#  include <arm_neon.h>
#endif

#include "hf_wire_fast_codec.h"

namespace hf {

static constexpr uint32_t kDelta6Magic       = 0x36444648u;
static constexpr uint32_t kDelta6GroupSize   = 64u;
static constexpr uint32_t kDelta6MaxSlots    = 8u;
static constexpr uint32_t kDelta6MaxSubs     = 16u;
static constexpr float    kDelta6Fp16Thresh  = 32768.0f;
static constexpr float    kDelta6MinRms      = 1e-6f;
static constexpr float    kDelta6MaxRms      = 262144.0f;
static constexpr float    kDelta6MinScale    = 1e-8f;

inline uint16_t delta6_sanitize_f16_bits(uint16_t h) noexcept {
    return wire_fast::sanitize_f16_bits(h);
}

inline float delta6_sanitize_recon(float o) noexcept {
    return wire_fast::sanitize_recon_f32(o);
}

#if defined(__aarch64__) && defined(__ARM_NEON)
inline uint16x4_t delta6_clamp_f32x4_to_f16_safe(float32x4_t v) noexcept {
    return wire_fast::clamp_f32x4_to_f16_safe_neon(v);
}
#endif

enum Delta6Flags : uint32_t {
    kDelta6FlagIsDelta    = 1u << 0,
    kDelta6FlagHasAlpha   = 1u << 1,
    kDelta6FlagCommitBase = 1u << 2,
    kDelta6FlagBits8      = 1u << 3,
    kDelta6FlagBits5      = 1u << 4,
};

inline bool is_delta_alpha_encoding(HfWireEncoding enc) noexcept {
    return enc == HF_WIRE_ENC_DELTA6_ALPHA ||
           enc == HF_WIRE_ENC_DELTA5_ALPHA ||
           enc == HF_WIRE_ENC_DELTA6_SAFE  ||
           enc == HF_WIRE_ENC_DELTA8_SAFE;
}

inline uint32_t delta_alpha_bits(HfWireEncoding enc) noexcept {
    if (enc == HF_WIRE_ENC_DELTA5_ALPHA) return 5u;
    if (enc == HF_WIRE_ENC_DELTA8_SAFE)  return 8u;
    return 6u;
}

inline size_t delta6_group_bytes(bool is_delta, uint32_t delta_bits = 6u) noexcept {
    if (!is_delta || delta_bits == 8u) return 66u;
    if (delta_bits == 5u) return 42u;
    return 50u;
}

struct __attribute__((packed)) WireDelta6Hdr {
    uint32_t sub_magic;
    uint32_t rows;
    uint32_t cols;
    uint32_t n_txt_rows;
    uint32_t flags;
    uint32_t step_idx;
    uint16_t image_slot;
    uint16_t sub_idx;
    uint32_t num_elem_bypass;
};
static_assert(sizeof(WireDelta6Hdr) == 32u, "WireDelta6Hdr must be 32 bytes");

struct Delta6SubBuf {
    uint32_t              rows       = 0u;
    uint32_t              cols       = 0u;
    uint32_t              last_step  = 0xFFFFFFFFu;
    uint64_t              epoch      = 0u;
    std::vector<uint16_t> base_f16;

    bool matches(uint64_t ep, uint32_t expect_step, uint32_t r, uint32_t c) const {
        return epoch == ep && last_step == expect_step && rows == r && cols == c &&
               base_f16.size() == static_cast<size_t>(r) * static_cast<size_t>(c);
    }

    uint16_t *prepare(uint64_t ep, uint32_t r, uint32_t c) {
        const size_t n = static_cast<size_t>(r) * static_cast<size_t>(c);
        if (base_f16.size() != n) base_f16.resize(n);
        rows  = r;
        cols  = c;
        epoch = ep;
        return base_f16.data();
    }
};

struct Delta6PeerState {
    uint64_t epoch = 1u;
    std::array<std::array<Delta6SubBuf, kDelta6MaxSubs>, kDelta6MaxSlots> subs{};

    void reset_epoch() {
        ++epoch;
        if (epoch == 0u) epoch = 1u;
    }

    void clear_memory() {
        reset_epoch();
        for (auto &sl : subs) {
            for (auto &sb : sl) {
                sb.last_step = 0xFFFFFFFFu;
                std::vector<uint16_t>().swap(sb.base_f16);
            }
        }
    }

    Delta6SubBuf *slot_for(uint32_t image_id, uint32_t sub_idx) {
        if (sub_idx >= kDelta6MaxSubs) return nullptr;
        return &subs[image_id % kDelta6MaxSlots][sub_idx];
    }

    const Delta6SubBuf *slot_for(uint32_t image_id, uint32_t sub_idx) const {
        if (sub_idx >= kDelta6MaxSubs) return nullptr;
        return &subs[image_id % kDelta6MaxSlots][sub_idx];
    }

    void record_from_fp16_outlier_payload(uint32_t image_id, uint32_t sub_idx, uint32_t step_idx,
                                          uint32_t rows, uint32_t cols,
                                          const uint8_t *payload, size_t payload_len) {
        if (step_idx != 0u || !payload || payload_len < sizeof(WireFp16OutlierHdr)) return;
        WireFp16OutlierHdr hdr{};
        std::memcpy(&hdr, payload, sizeof(hdr));
        if (hdr.sub_magic != kOutlierF16Magic) return;
        Delta6SubBuf *sb = slot_for(image_id, sub_idx);
        if (!sb) return;
        const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        const size_t f16_bytes = numel * sizeof(uint16_t);
        const size_t sp_bytes  = static_cast<size_t>(hdr.outlier_count) * sizeof(WireOutlierEntry);
        if (payload_len < sizeof(WireFp16OutlierHdr) + f16_bytes) return;
        uint16_t *dst = sb->prepare(epoch, rows, cols);
        if (f16_bytes > 0u) {
            std::memcpy(dst, payload + sizeof(WireFp16OutlierHdr), f16_bytes);
            for (size_t i = 0u; i < numel; ++i) {
                if ((dst[i] & 0x7C00u) == 0x7C00u) dst[i] = delta6_sanitize_f16_bits(dst[i]);
            }
        }
        if (hdr.outlier_count > 0u && payload_len >= sizeof(WireFp16OutlierHdr) + f16_bytes + sp_bytes) {
            const uint8_t *sp = payload + sizeof(WireFp16OutlierHdr) + f16_bytes;
            for (uint32_t k = 0u; k < hdr.outlier_count; ++k) {
                WireOutlierEntry e{};
                std::memcpy(&e, sp + static_cast<size_t>(k) * sizeof(e), sizeof(e));
                if (e.idx < numel && std::isfinite(e.val)) {
                    dst[e.idx] = wire_fast::clamp_f32_to_f16_finite(e.val);
                }
            }
        }
        sb->last_step = step_idx;
    }

    void record_from_f32_tensor(uint32_t image_id, uint32_t sub_idx, uint32_t step_idx,
                                uint32_t rows, uint32_t cols, const float *src_f32) {
        if (step_idx != 0u || !src_f32) return;
        Delta6SubBuf *sb = slot_for(image_id, sub_idx);
        if (!sb) return;
        const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        uint16_t *dst = sb->prepare(epoch, rows, cols);
        size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; i + 8u <= numel; i += 8u) {
            vst1_u16(dst + i,      delta6_clamp_f32x4_to_f16_safe(vld1q_f32(src_f32 + i)));
            vst1_u16(dst + i + 4u, delta6_clamp_f32x4_to_f16_safe(vld1q_f32(src_f32 + i + 4u)));
        }
#endif
        for (; i < numel; ++i) {
            float v = src_f32[i];
            if (!std::isfinite(v)) v = 0.0f;
            else if (v > 65504.0f) v = 65504.0f;
            else if (v < -65504.0f) v = -65504.0f;
            dst[i] = wire_f32_to_f16_fast(v);
        }
        sb->last_step = step_idx;
    }

    void record_from_bf16_tensor(uint32_t image_id, uint32_t sub_idx, uint32_t step_idx,
                                 uint32_t rows, uint32_t cols, const uint16_t *src_bf16) {
        if (step_idx != 0u || !src_bf16) return;
        Delta6SubBuf *sb = slot_for(image_id, sub_idx);
        if (!sb) return;
        const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        uint16_t *dst = sb->prepare(epoch, rows, cols);
        size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; i + 8u <= numel; i += 8u) {
            float32x4_t f0, f1;
            wire_fast::bf16x8_to_f32x4x2_neon(vld1q_u16(src_bf16 + i), f0, f1);
            vst1q_u16(dst + i, vcombine_u16(
                delta6_clamp_f32x4_to_f16_safe(f0),
                delta6_clamp_f32x4_to_f16_safe(f1)));
        }
#endif
        for (; i < numel; ++i) {
            float v = wire_fast::bf16_to_f32_scalar(src_bf16[i]);
            if (!std::isfinite(v)) v = 0.0f;
            else if (v > 65504.0f) v = 65504.0f;
            else if (v < -65504.0f) v = -65504.0f;
            dst[i] = wire_f32_to_f16_fast(v);
        }
        sb->last_step = step_idx;
    }

    bool record_from_chrms_payload(uint32_t image_id, uint32_t sub_idx, uint32_t step_idx,
                                   uint32_t rows, uint32_t cols, HfWireEncoding enc,
                                   const uint8_t *payload, size_t payload_len,
                                   WireCodecPool *pool_ptr = nullptr) {
        if (step_idx != 0u || !payload || payload_len < 4u || cols == 0u) return false;
        Delta6SubBuf *sb = slot_for(image_id, sub_idx);
        if (!sb) return false;

        uint32_t sub_magic = 0u;
        std::memcpy(&sub_magic, payload, 4u);
        if (sub_magic == kOutlierF16Magic) {
            record_from_fp16_outlier_payload(image_id, sub_idx, step_idx, rows, cols, payload, payload_len);
            return true;
        }
        if (sub_magic == kChRmsQ8Magic)        enc = HF_WIRE_ENC_CHRMS_Q8;
        else if (sub_magic == kChRmsQ8HqMagic) enc = HF_WIRE_ENC_CHRMS_Q8_HQ;
        else if (sub_magic == kChRmsQ9Magic)   enc = HF_WIRE_ENC_CHRMS_Q9;
        else return false;

        uint32_t n_txt = 0u, g_sz = 64u, k_byp = 0u, num_sp16 = 0u, num_sp32 = 0u;
        size_t hdr_sz = 0u;
        if (enc == HF_WIRE_ENC_CHRMS_Q8) {
            hdr_sz = sizeof(WireChRmsQ8Hdr);
            if (payload_len < hdr_sz) return false;
            WireChRmsQ8Hdr oh{};
            std::memcpy(&oh, payload, hdr_sz);
            if (oh.rows != rows || oh.cols != cols || oh.n_txt_rows > rows ||
                oh.group_size != 64u || (cols % 64u) != 0u) return false;
            n_txt = oh.n_txt_rows; g_sz = 64u; num_sp32 = oh.num_elem_bypass;
        } else if (enc == HF_WIRE_ENC_CHRMS_Q8_HQ) {
            hdr_sz = sizeof(WireChRmsHqHdr);
            if (payload_len < hdr_sz) return false;
            WireChRmsHqHdr oh{};
            std::memcpy(&oh, payload, hdr_sz);
            if (oh.rows != rows || oh.cols != cols || oh.n_txt_rows > rows ||
                oh.group_size != 32u || (cols % 32u) != 0u) return false;
            n_txt = oh.n_txt_rows; g_sz = 32u; k_byp = oh.num_ch_bypass;
            num_sp16 = oh.num_f16_bypass; num_sp32 = oh.num_f32_bypass;
        } else {
            hdr_sz = sizeof(WireChRmsQ9Hdr);
            if (payload_len < hdr_sz) return false;
            WireChRmsQ9Hdr oh{};
            std::memcpy(&oh, payload, hdr_sz);
            if (oh.rows != rows || oh.cols != cols || oh.n_txt_rows > rows ||
                oh.group_size != 64u || (cols % 64u) != 0u) return false;
            n_txt = oh.n_txt_rows; g_sz = 64u; k_byp = oh.num_ch_bypass;
            num_sp32 = oh.num_f32_bypass;
        }

        const uint32_t n_img = rows - n_txt;
        const uint32_t n_grp = cols / g_sz;
        const size_t txt_sz    = static_cast<size_t>(n_txt) * cols * sizeof(uint16_t);
        const size_t rms_sz    = (n_img > 0u) ? (static_cast<size_t>(cols) * sizeof(float)) : 0u;
        const size_t scales_sz = static_cast<size_t>(n_img) * n_grp * sizeof(uint16_t);
        const size_t qhi_sz    = static_cast<size_t>(n_img) * cols;
        const size_t qlo_sz    = (enc == HF_WIRE_ENC_CHRMS_Q9) ? (static_cast<size_t>(n_img) * (cols / 8u)) : 0u;
        const size_t ch_ids_sz = static_cast<size_t>(k_byp) * sizeof(uint16_t);
        const size_t ch_f16_sz = static_cast<size_t>(k_byp) * static_cast<size_t>(n_img) * sizeof(uint16_t);
        const size_t sp16_sz   = static_cast<size_t>(num_sp16) * sizeof(WireFp16OutlierEntry);
        const size_t sp32_sz   = static_cast<size_t>(num_sp32) * sizeof(WireOutlierEntry);
        const size_t base_sz   = hdr_sz + txt_sz + rms_sz + scales_sz + qhi_sz + qlo_sz + ch_ids_sz + ch_f16_sz;
        if (payload_len != base_sz + sp16_sz + sp32_sz) return false;

        const uint8_t  *p         = payload + hdr_sz;
        const uint16_t *txt_src   = reinterpret_cast<const uint16_t *>(p); p += txt_sz;
        const float    *col_rms   = reinterpret_cast<const float *>(p);    p += rms_sz;
        const uint16_t *scales    = reinterpret_cast<const uint16_t *>(p); p += scales_sz;
        const uint8_t  *qhi_ptr   = p;                                     p += qhi_sz;
        const uint8_t  *qlo_ptr   = p;                                     p += qlo_sz;
        const uint16_t *ch_ids_p  = reinterpret_cast<const uint16_t *>(p); p += ch_ids_sz;
        const uint16_t *ch_f16_p  = reinterpret_cast<const uint16_t *>(p); p += ch_f16_sz;
        const uint8_t  *sp16_base = p;                                     p += sp16_sz;
        const uint8_t  *sp32_base = p;

        for (uint32_t k = 0u; k < k_byp; ++k) {
            uint16_t cid = 0u;
            std::memcpy(&cid, ch_ids_p + k, sizeof(uint16_t));
            if (cid >= cols) return false;
        }

        const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        uint16_t *dst = sb->prepare(epoch, rows, cols);
        WireCodecPool &pool = pool_ptr ? *pool_ptr : WireCodecPool::tx_pool();
        const uint32_t nth = (numel >= 65536u) ? std::min<uint32_t>(4u, pool.num_threads()) : 1u;

        auto clamp_row_f32_to_f16 = [](const float *src_r, uint16_t *dst_r, uint32_t n) {
            uint32_t c = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            for (; c + 8u <= n; c += 8u) {
                vst1_u16(dst_r + c,      delta6_clamp_f32x4_to_f16_safe(vld1q_f32(src_r + c)));
                vst1_u16(dst_r + c + 4u, delta6_clamp_f32x4_to_f16_safe(vld1q_f32(src_r + c + 4u)));
            }
#endif
            for (; c < n; ++c) {
                float v = src_r[c];
                if (!std::isfinite(v)) v = 0.0f;
                else if (v > 65504.0f) v = 65504.0f;
                else if (v < -65504.0f) v = -65504.0f;
                dst_r[c] = wire_f32_to_f16_fast(v);
            }
        };

        pool.parallel_run(nth, [&](uint32_t tid) {
            if (n_txt > 0u) {
                const size_t txt_el = static_cast<size_t>(n_txt) * cols;
                const size_t e0 = (txt_el * tid) / nth;
                const size_t e1 = (txt_el * (tid + 1u)) / nth;
                for (size_t i = e0; i < e1; ++i) {
                    float v = wire_f16_to_f32_fast(txt_src[i]);
                    if (!std::isfinite(v)) v = 0.0f;
                    else if (v > 65504.0f) v = 65504.0f;
                    else if (v < -65504.0f) v = -65504.0f;
                    dst[i] = wire_f32_to_f16_fast(v);
                }
            }
            if (n_img > 0u) {
                const uint32_t ir0 = (n_img * tid) / nth;
                const uint32_t ir1 = (n_img * (tid + 1u)) / nth;
                std::vector<float> row_tmp(cols);
                uint32_t dc0 = 0u, dc1 = 0u, dc2 = 0u;
                for (uint32_t ir = ir0; ir < ir1; ++ir) {
                    const uint16_t *sc_row  = scales + static_cast<size_t>(ir) * n_grp;
                    const uint8_t  *qhi_row = qhi_ptr + static_cast<size_t>(ir) * cols;
                    if (enc == HF_WIRE_ENC_CHRMS_Q8) {
                        hotpath_v5p2::chrms_q8_decode_rows_fused_crc_neon(
                            0u, cols, 0u, 1u, col_rms, sc_row,
                            reinterpret_cast<const int8_t *>(qhi_row), row_tmp.data(), false, dc0, dc1);
                    } else if (enc == HF_WIRE_ENC_CHRMS_Q8_HQ) {
                        hotpath_v5p2::chrms_q8_hq_decode_rows_fused_crc_neon(
                            0u, cols, 0u, 1u, col_rms, sc_row,
                            reinterpret_cast<const int8_t *>(qhi_row), row_tmp.data(), false, dc0, dc1);
                    } else {
                        const uint8_t *qlo_row = qlo_ptr + static_cast<size_t>(ir) * (cols / 8u);
                        hotpath_v5p2::chrms_q9_decode_rows_fused_crc_neon(
                            0u, cols, 0u, 1u, col_rms, sc_row,
                            qhi_row, qlo_row, row_tmp.data(), false, dc0, dc1, dc2);
                    }
                    clamp_row_f32_to_f16(row_tmp.data(),
                                         dst + static_cast<size_t>(n_txt + ir) * cols, cols);
                }
            }
        });

        for (uint32_t ki = 0u; ki < k_byp; ++ki) {
            uint16_t cid = 0u;
            std::memcpy(&cid, ch_ids_p + ki, sizeof(uint16_t));
            const uint16_t *col_h = ch_f16_p + static_cast<size_t>(ki) * n_img;
            for (uint32_t ir = 0u; ir < n_img; ++ir) {
                float v = wire_f16_to_f32_fast(col_h[ir]);
                if (!std::isfinite(v)) v = 0.0f;
                else if (v > 65504.0f) v = 65504.0f;
                else if (v < -65504.0f) v = -65504.0f;
                dst[static_cast<size_t>(n_txt + ir) * cols + cid] = wire_f32_to_f16_fast(v);
            }
        }
        for (uint32_t k = 0u; k < num_sp16; ++k) {
            WireFp16OutlierEntry e{};
            std::memcpy(&e, sp16_base + static_cast<size_t>(k) * sizeof(e), sizeof(e));
            if (e.idx < numel) {
                float v = wire_f16_to_f32_fast(e.val_f16);
                if (!std::isfinite(v)) v = 0.0f;
                else if (v > 65504.0f) v = 65504.0f;
                else if (v < -65504.0f) v = -65504.0f;
                dst[e.idx] = wire_f32_to_f16_fast(v);
            }
        }
        for (uint32_t k = 0u; k < num_sp32; ++k) {
            WireOutlierEntry e{};
            std::memcpy(&e, sp32_base + static_cast<size_t>(k) * sizeof(e), sizeof(e));
            if (e.idx < numel) {
                float v = e.val;
                if (!std::isfinite(v)) v = 0.0f;
                else if (v > 65504.0f) v = 65504.0f;
                else if (v < -65504.0f) v = -65504.0f;
                dst[e.idx] = wire_f32_to_f16_fast(v);
            }
        }
        sb->last_step = step_idx;
        return true;
    }
};

inline uint16_t delta6_clamp_f32_to_f16(float x) {
    if (!std::isfinite(x)) return 0u;
    if (x >  65504.0f) x =  65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    return wire_f32_to_f16_fast(x);
}

inline size_t delta6_base_payload_bytes(uint32_t rows, uint32_t cols, uint32_t n_txt_in,
                                        bool is_delta, uint32_t delta_bits = 6u) {
    if (cols == 0u || (cols % kDelta6GroupSize) != 0u) return 0u;
    const uint32_t n_txt = (n_txt_in > 0u && rows > n_txt_in) ? n_txt_in : 0u;
    const uint32_t n_img = rows - n_txt;
    const uint32_t ng    = cols / kDelta6GroupSize;
    const size_t hdr_sz  = sizeof(WireDelta6Hdr);
    const size_t txt_sz  = static_cast<size_t>(n_txt) * cols * sizeof(uint16_t);
    const size_t rms_sz  = (n_img > 0u) ? (static_cast<size_t>(cols) * sizeof(float)) : 0u;
    const size_t alp_sz  = (n_img > 0u && is_delta) ? (static_cast<size_t>(cols) * sizeof(uint16_t)) : 0u;
    const size_t grp_b   = delta6_group_bytes(is_delta, delta_bits);
    const size_t body_sz = static_cast<size_t>(n_img) * ng * grp_b;
    return hdr_sz + txt_sz + rms_sz + alp_sz + body_sz;
}

inline size_t delta6_max_payload_bytes(uint32_t rows, uint32_t cols, uint32_t n_txt_in) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    return delta6_base_payload_bytes(rows, cols, n_txt_in, false) + numel * sizeof(WireOutlierEntry);
}

static constexpr float kDelta5MaxSigma = 3.25942f;

static constexpr float kDelta5MidPos[15] = {
    0.021760f, 0.065398f, 0.109378f, 0.153946f, 0.199390f,
    0.246033f, 0.294288f, 0.344675f, 0.397901f, 0.454974f,
    0.517343f, 0.587305f, 0.668874f, 0.770205f, 0.913601f
};

static constexpr float kDelta5Lut[32] = {
    -1.000000f,
    -1.000000f, -0.827203f, -0.713207f, -0.624541f, -0.550070f, -0.484617f, -0.425330f, -0.370473f,
    -0.318877f, -0.269698f, -0.222368f, -0.176412f, -0.131479f, -0.087278f, -0.043519f,
     0.000000f,
     0.043519f,  0.087278f,  0.131479f,  0.176412f,  0.222368f,  0.269698f,  0.318877f,
     0.370473f,  0.425330f,  0.484617f,  0.550070f,  0.624541f,  0.713207f,  0.827203f,  1.000000f
};

static inline uint8_t delta5_quant_lloyd(float y) noexcept {
    const float ay = std::fabs(y);
    int idx = 0;
    if (ay >= kDelta5MidPos[7]) {
        if (ay >= kDelta5MidPos[11]) {
            if (ay >= kDelta5MidPos[13]) idx = (ay >= kDelta5MidPos[14]) ? 15 : 14;
            else                         idx = (ay >= kDelta5MidPos[12]) ? 13 : 12;
        } else {
            if (ay >= kDelta5MidPos[9])  idx = (ay >= kDelta5MidPos[10]) ? 11 : 10;
            else                         idx = (ay >= kDelta5MidPos[8])  ?  9 :  8;
        }
    } else {
        if (ay >= kDelta5MidPos[3]) {
            if (ay >= kDelta5MidPos[5])  idx = (ay >= kDelta5MidPos[6])  ?  7 :  6;
            else                         idx = (ay >= kDelta5MidPos[4])  ?  5 :  4;
        } else {
            if (ay >= kDelta5MidPos[1])  idx = (ay >= kDelta5MidPos[2])  ?  3 :  2;
            else                         idx = (ay >= kDelta5MidPos[0])  ?  1 :  0;
        }
    }
    return static_cast<uint8_t>((y < 0.0f) ? (16 - idx) : (16 + idx));
}

inline void delta5_pack64(const uint8_t u5[64], uint8_t dst40[40]) {
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint8_t *s = u5 + k * 8u;
        const uint64_t w =
            (static_cast<uint64_t>(s[0] & 0x1Fu) <<  0) |
            (static_cast<uint64_t>(s[1] & 0x1Fu) <<  5) |
            (static_cast<uint64_t>(s[2] & 0x1Fu) << 10) |
            (static_cast<uint64_t>(s[3] & 0x1Fu) << 15) |
            (static_cast<uint64_t>(s[4] & 0x1Fu) << 20) |
            (static_cast<uint64_t>(s[5] & 0x1Fu) << 25) |
            (static_cast<uint64_t>(s[6] & 0x1Fu) << 30) |
            (static_cast<uint64_t>(s[7] & 0x1Fu) << 35);
        uint8_t *d = dst40 + k * 5u;
        d[0] = static_cast<uint8_t>(w & 0xFFu);
        d[1] = static_cast<uint8_t>((w >>  8) & 0xFFu);
        d[2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
        d[3] = static_cast<uint8_t>((w >> 24) & 0xFFu);
        d[4] = static_cast<uint8_t>((w >> 32) & 0xFFu);
    }
}

inline void delta5_unpack64(const uint8_t src40[40], int8_t q64[64]) {
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint8_t *s = src40 + k * 5u;
        const uint64_t w =
            static_cast<uint64_t>(s[0]) |
            (static_cast<uint64_t>(s[1]) <<  8) |
            (static_cast<uint64_t>(s[2]) << 16) |
            (static_cast<uint64_t>(s[3]) << 24) |
            (static_cast<uint64_t>(s[4]) << 32);
        int8_t *d = q64 + k * 8u;
        d[0] = static_cast<int8_t>(static_cast<int>((w >>  0) & 0x1Fu) - 16);
        d[1] = static_cast<int8_t>(static_cast<int>((w >>  5) & 0x1Fu) - 16);
        d[2] = static_cast<int8_t>(static_cast<int>((w >> 10) & 0x1Fu) - 16);
        d[3] = static_cast<int8_t>(static_cast<int>((w >> 15) & 0x1Fu) - 16);
        d[4] = static_cast<int8_t>(static_cast<int>((w >> 20) & 0x1Fu) - 16);
        d[5] = static_cast<int8_t>(static_cast<int>((w >> 25) & 0x1Fu) - 16);
        d[6] = static_cast<int8_t>(static_cast<int>((w >> 30) & 0x1Fu) - 16);
        d[7] = static_cast<int8_t>(static_cast<int>((w >> 35) & 0x1Fu) - 16);
    }
}

inline void delta6_pack64(const uint8_t u6[64], uint8_t dst48[48]) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint8x16x4_t v = vld4q_u8(u6);
    uint8x16x3_t packed;
    packed.val[0] = vorrq_u8(v.val[0], vshlq_n_u8(v.val[1], 6));
    packed.val[1] = vorrq_u8(vshrq_n_u8(v.val[1], 2), vshlq_n_u8(v.val[2], 4));
    packed.val[2] = vorrq_u8(vshrq_n_u8(v.val[2], 4), vshlq_n_u8(v.val[3], 2));
    vst3q_u8(dst48, packed);
#else
    for (uint32_t k = 0u; k < 16u; ++k) {
        const uint8_t a = static_cast<uint8_t>(u6[4u * k + 0u] & 0x3Fu);
        const uint8_t b = static_cast<uint8_t>(u6[4u * k + 1u] & 0x3Fu);
        const uint8_t c = static_cast<uint8_t>(u6[4u * k + 2u] & 0x3Fu);
        const uint8_t d = static_cast<uint8_t>(u6[4u * k + 3u] & 0x3Fu);
        dst48[3u * k + 0u] = static_cast<uint8_t>(a | (b << 6));
        dst48[3u * k + 1u] = static_cast<uint8_t>((b >> 2) | (c << 4));
        dst48[3u * k + 2u] = static_cast<uint8_t>((c >> 4) | (d << 2));
    }
#endif
}

inline void delta6_unpack64(const uint8_t src48[48], int8_t q64[64]) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint8x16_t mask6 = vdupq_n_u8(0x3Fu);
    const uint8x16_t bias  = vdupq_n_u8(32u);
    const uint8x16x3_t p   = vld3q_u8(src48);
    const uint8x16_t u0    = vandq_u8(p.val[0], mask6);
    const uint8x16_t u1    = vandq_u8(vorrq_u8(vshrq_n_u8(p.val[0], 6), vshlq_n_u8(p.val[1], 2)), mask6);
    const uint8x16_t u2    = vandq_u8(vorrq_u8(vshrq_n_u8(p.val[1], 4), vshlq_n_u8(p.val[2], 4)), mask6);
    const uint8x16_t u3    = vshrq_n_u8(p.val[2], 2);
    int8x16x4_t sq;
    sq.val[0] = vreinterpretq_s8_u8(vsubq_u8(u0, bias));
    sq.val[1] = vreinterpretq_s8_u8(vsubq_u8(u1, bias));
    sq.val[2] = vreinterpretq_s8_u8(vsubq_u8(u2, bias));
    sq.val[3] = vreinterpretq_s8_u8(vsubq_u8(u3, bias));
    vst4q_s8(q64, sq);
#else
    for (uint32_t k = 0u; k < 16u; ++k) {
        const uint8_t b0 = src48[3u * k + 0u];
        const uint8_t b1 = src48[3u * k + 1u];
        const uint8_t b2 = src48[3u * k + 2u];
        const uint8_t u0 = static_cast<uint8_t>(b0 & 0x3Fu);
        const uint8_t u1 = static_cast<uint8_t>(((b0 >> 6) | (b1 << 2)) & 0x3Fu);
        const uint8_t u2 = static_cast<uint8_t>(((b1 >> 4) | (b2 << 4)) & 0x3Fu);
        const uint8_t u3 = static_cast<uint8_t>(b2 >> 2);
        q64[4u * k + 0u] = static_cast<int8_t>(static_cast<int>(u0) - 32);
        q64[4u * k + 1u] = static_cast<int8_t>(static_cast<int>(u1) - 32);
        q64[4u * k + 2u] = static_cast<int8_t>(static_cast<int>(u2) - 32);
        q64[4u * k + 3u] = static_cast<int8_t>(static_cast<int>(u3) - 32);
    }
#endif
}

struct Delta6Scratch {
    static constexpr uint32_t kMaxThreads = 8u;
    uint32_t stride_cols = 0u;
    std::vector<double> acc_xx;
    std::vector<double> acc_xb;
    std::vector<double> acc_bb;
    std::vector<float>  alpha_f32;
    std::vector<float>  col_inv;
    std::array<std::vector<wire_fast::OutlierEntry>, kMaxThreads> sp;

    void prepare(uint32_t nth, uint32_t cols) {
        stride_cols = (cols + 15u) & ~15u;
        const size_t n2 = static_cast<size_t>(nth) * stride_cols;
        if (acc_xx.size()    < n2) acc_xx.resize(n2);
        if (acc_xb.size()    < n2) acc_xb.resize(n2);
        if (acc_bb.size()    < n2) acc_bb.resize(n2);
        if (alpha_f32.size() < stride_cols) alpha_f32.resize(stride_cols);
        if (col_inv.size()   < stride_cols) col_inv.resize(stride_cols);
        for (uint32_t t = 0u; t < nth && t < kMaxThreads; ++t) sp[t].clear();
    }
};

template <bool kSrcIsBf16>
inline bool delta6_encode_raw_impl(const std::conditional_t<kSrcIsBf16, uint16_t, float> *src,
                                   uint32_t rows, uint32_t cols,
                                   uint32_t step_idx, uint32_t image_id, uint32_t sub_idx,
                                   uint32_t chrms_txt_rows,
                                   Delta6PeerState *state,
                                   uint8_t *dst, size_t dst_cap, size_t *out_bytes,
                                   WireCodecDiag *diag = nullptr,
                                   WireCodecPool *pool_ptr = nullptr,
                                   uint32_t delta_bits = 6u,
                                   uint32_t *out_crc32c = nullptr,
                                   uint32_t magic_override = 0u,
                                   bool skip_commit_base = false) {
    using SrcT = std::conditional_t<kSrcIsBf16, uint16_t, float>;
    (void)pool_ptr;
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if ((!src && numel > 0u) || !dst || !out_bytes || cols == 0u || (cols % kDelta6GroupSize) != 0u) {
        return false;
    }
    if (delta_bits != 5u && delta_bits != 6u && delta_bits != 8u) delta_bits = 6u;
    if (diag) *diag = WireCodecDiag{};

    const uint32_t n_txt = (chrms_txt_rows > 0u && rows > chrms_txt_rows) ? chrms_txt_rows : 0u;
    const uint32_t n_img = rows - n_txt;
    const uint32_t ng    = cols / kDelta6GroupSize;

    Delta6SubBuf *sb = state ? state->slot_for(image_id, sub_idx) : nullptr;
    const bool use_delta = (sb != nullptr) && (n_img > 0u) && (step_idx >= 1u) &&
                           sb->matches(state->epoch, step_idx - 1u, rows, cols);
    const bool commit_base = (sb != nullptr) && !skip_commit_base;
    const uint32_t eff_bits = use_delta ? delta_bits : 8u;

    const size_t base_sz = delta6_base_payload_bytes(rows, cols, n_txt, use_delta, eff_bits);
    if (dst_cap < base_sz) return false;

    uint16_t *base_ptr = nullptr;
    if (use_delta) {
        base_ptr = sb->base_f16.data();
    } else if (commit_base) {
        base_ptr = sb->prepare(state->epoch, rows, cols);
    }

    const size_t hdr_sz = sizeof(WireDelta6Hdr);
    const size_t txt_sz = static_cast<size_t>(n_txt) * cols * sizeof(uint16_t);
    const size_t rms_sz = (n_img > 0u) ? (static_cast<size_t>(cols) * sizeof(float)) : 0u;
    const size_t alp_sz = (n_img > 0u && use_delta) ? (static_cast<size_t>(cols) * sizeof(uint16_t)) : 0u;
    const size_t grp_b  = delta6_group_bytes(use_delta, eff_bits);
    const size_t row_body_bytes = static_cast<size_t>(ng) * grp_b;

    const int   qmax_i        = (eff_bits == 5u) ? 15 : ((eff_bits == 6u) ? 31 : 127);
    const float inv_qmax      = 1.0f / static_cast<float>(qmax_i);
    const float z_clip_lo     = (eff_bits == 5u) ? 4.8f : 0.0f;
    const bool  is_safe_magic = (magic_override == wire_fast::kMagicDelta6Safe ||
                                 magic_override == wire_fast::kMagicDelta8Safe);
    const float z_hard_bypass = (eff_bits == 5u) ? 16.0f
                              : (eff_bits == 8u ? (is_safe_magic ? wire_fast::kDefaultZThrDelta8 : 64.0f)
                                                : (is_safe_magic ? wire_fast::kDefaultZThrDelta6 : 16.0f));

    uint16_t *txt_dst   = reinterpret_cast<uint16_t *>(dst + hdr_sz);
    float    *col_rms   = reinterpret_cast<float *>(dst + hdr_sz + txt_sz);
    uint16_t *alpha_f16 = reinterpret_cast<uint16_t *>(dst + hdr_sz + txt_sz + rms_sz);
    uint8_t  *body_dst  = dst + hdr_sz + txt_sz + rms_sz + alp_sz;

    wire_fast::FastWirePool &pool = wire_fast::FastWirePool::tx_pool();
    const uint32_t max_nth = std::min<uint32_t>(pool.num_threads(), Delta6Scratch::kMaxThreads);
    const uint32_t nth = (numel >= 65536u)
        ? std::min<uint32_t>(wire_fast::FastWirePool::active_threads(), max_nth)
        : 1u;
    const bool want_crc = (out_crc32c != nullptr);

    thread_local Delta6Scratch sc_tls;
    Delta6Scratch *sc_ptr = &sc_tls;
    sc_ptr->prepare(nth, cols);
    float *alpha_f32 = sc_ptr->alpha_f32.data();
    float *col_inv   = sc_ptr->col_inv.data();
    const uint32_t sc_stride = sc_ptr->stride_cols;

    std::array<uint32_t, Delta6Scratch::kMaxThreads> crc_txt{};
    std::array<size_t,   Delta6Scratch::kMaxThreads> len_txt{};
    std::array<uint32_t, Delta6Scratch::kMaxThreads> crc_body{};
    std::array<size_t,   Delta6Scratch::kMaxThreads> len_body{};
    std::atomic<uint32_t> nf_tot{0u};
    wire_fast::FastSpinBarrier bar(nth);

    const uint32_t stat_stride = (n_img >= 512u) ? 4u : ((n_img >= 128u) ? 2u : 1u);
    const uint32_t n_sub       = (n_img > 0u) ? ((n_img + stat_stride - 1u) / stat_stride) : 0u;

    pool.parallel_run(nth, [&](uint32_t tid) {
        uint32_t loc_nf = 0u;
        auto &loc_sp = sc_ptr->sp[tid];

        if (n_txt > 0u) {
            const size_t txt_el = static_cast<size_t>(n_txt) * cols;
            const size_t nblk32 = txt_el / 32u;
            const size_t e0 = ((nblk32 * tid) / nth) * 32u;
            const size_t e1 = (tid + 1u == nth) ? txt_el : (((nblk32 * (tid + 1u)) / nth) * 32u);
            if constexpr (kSrcIsBf16) {
                crc_txt[tid] = wire_fast::kernels::fp16_outlier_encode_range_bf16_neon(
                    src, e0, e1, txt_dst, commit_base ? base_ptr : nullptr, loc_sp, loc_nf, kDelta6Fp16Thresh, want_crc);
            } else {
                crc_txt[tid] = wire_fast::kernels::fp16_outlier_encode_range_neon(
                    src, e0, e1, txt_dst, commit_base ? base_ptr : nullptr, loc_sp, loc_nf, kDelta6Fp16Thresh, want_crc);
            }
            len_txt[tid] = (e1 - e0) * sizeof(uint16_t);
        }

        if (n_img > 0u) {

            double *s_xx = sc_ptr->acc_xx.data() + static_cast<size_t>(tid) * sc_stride;
            double *s_xb = sc_ptr->acc_xb.data() + static_cast<size_t>(tid) * sc_stride;
            double *s_bb = sc_ptr->acc_bb.data() + static_cast<size_t>(tid) * sc_stride;
            std::memset(s_xx, 0, cols * sizeof(double));
            if (use_delta) {
                std::memset(s_xb, 0, cols * sizeof(double));
                std::memset(s_bb, 0, cols * sizeof(double));
            }
            const uint32_t s0 = (n_sub * tid) / nth;
            const uint32_t s1 = (n_sub * (tid + 1u)) / nth;
            for (uint32_t s = s0; s < s1; ++s) {
                const uint32_t r = n_txt + s * stat_stride;
                const SrcT *sp   = src + static_cast<size_t>(r) * cols;
                if (use_delta) {
                    const uint16_t *bp = base_ptr + static_cast<size_t>(r) * cols;
                    uint32_t c = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                    const float32x4_t vthr  = vdupq_n_f32(kDelta6Fp16Thresh);
                    const float32x4_t vbmax = vdupq_n_f32(65504.0f);
                    const float32x4_t vzero = vdupq_n_f32(0.0f);
                    for (; c + 8u <= cols; c += 8u) {
                        float32x4_t rx0, rx1;
                        if constexpr (kSrcIsBf16) {
                            wire_fast::bf16x8_to_f32x4x2_neon(vld1q_u16(sp + c), rx0, rx1);
                        } else {
                            rx0 = vld1q_f32(sp + c + 0u);
                            rx1 = vld1q_f32(sp + c + 4u);
                        }
                        const float16x8_t bh  = vreinterpretq_f16_u16(vld1q_u16(bp + c));
                        const float32x4_t rb0 = vcvt_f32_f16(vget_low_f16(bh));
                        const float32x4_t rb1 = vcvt_f32_f16(vget_high_f16(bh));
                        const uint32x4_t  ok0 = vandq_u32(vcaleq_f32(rx0, vthr), vcaleq_f32(rb0, vbmax));
                        const uint32x4_t  ok1 = vandq_u32(vcaleq_f32(rx1, vthr), vcaleq_f32(rb1, vbmax));
                        const float32x4_t x0  = vbslq_f32(ok0, rx0, vzero);
                        const float32x4_t x1  = vbslq_f32(ok1, rx1, vzero);
                        const float32x4_t b0  = vbslq_f32(ok0, rb0, vzero);
                        const float32x4_t b1  = vbslq_f32(ok1, rb1, vzero);
                        const float32x4_t xx0 = vmulq_f32(x0, x0);
                        const float32x4_t xx1 = vmulq_f32(x1, x1);
                        const float32x4_t xb0 = vmulq_f32(x0, b0);
                        const float32x4_t xb1 = vmulq_f32(x1, b1);
                        const float32x4_t bb0 = vmulq_f32(b0, b0);
                        const float32x4_t bb1 = vmulq_f32(b1, b1);
                        vst1q_f64(s_xx + c + 0u, vaddq_f64(vld1q_f64(s_xx + c + 0u), vcvt_f64_f32(vget_low_f32(xx0))));
                        vst1q_f64(s_xx + c + 2u, vaddq_f64(vld1q_f64(s_xx + c + 2u), vcvt_high_f64_f32(xx0)));
                        vst1q_f64(s_xx + c + 4u, vaddq_f64(vld1q_f64(s_xx + c + 4u), vcvt_f64_f32(vget_low_f32(xx1))));
                        vst1q_f64(s_xx + c + 6u, vaddq_f64(vld1q_f64(s_xx + c + 6u), vcvt_high_f64_f32(xx1)));
                        vst1q_f64(s_xb + c + 0u, vaddq_f64(vld1q_f64(s_xb + c + 0u), vcvt_f64_f32(vget_low_f32(xb0))));
                        vst1q_f64(s_xb + c + 2u, vaddq_f64(vld1q_f64(s_xb + c + 2u), vcvt_high_f64_f32(xb0)));
                        vst1q_f64(s_xb + c + 4u, vaddq_f64(vld1q_f64(s_xb + c + 4u), vcvt_f64_f32(vget_low_f32(xb1))));
                        vst1q_f64(s_xb + c + 6u, vaddq_f64(vld1q_f64(s_xb + c + 6u), vcvt_high_f64_f32(xb1)));
                        vst1q_f64(s_bb + c + 0u, vaddq_f64(vld1q_f64(s_bb + c + 0u), vcvt_f64_f32(vget_low_f32(bb0))));
                        vst1q_f64(s_bb + c + 2u, vaddq_f64(vld1q_f64(s_bb + c + 2u), vcvt_high_f64_f32(bb0)));
                        vst1q_f64(s_bb + c + 4u, vaddq_f64(vld1q_f64(s_bb + c + 4u), vcvt_f64_f32(vget_low_f32(bb1))));
                        vst1q_f64(s_bb + c + 6u, vaddq_f64(vld1q_f64(s_bb + c + 6u), vcvt_high_f64_f32(bb1)));
                    }
#endif
                    for (; c < cols; ++c) {
                        float xv = 0.0f;
                        if constexpr (kSrcIsBf16) xv = wire_fast::bf16_to_f32_scalar(sp[c]);
                        else                      xv = sp[c];
                        const float bv = wire_f16_to_f32_fast(delta6_sanitize_f16_bits(bp[c]));
                        if (std::isfinite(xv) && std::fabs(xv) <= kDelta6Fp16Thresh && std::isfinite(bv)) {
                            const double xd = static_cast<double>(xv);
                            const double bd = static_cast<double>(bv);
                            s_xx[c] += xd * xd;
                            s_xb[c] += xd * bd;
                            s_bb[c] += bd * bd;
                        }
                    }
                } else {
                    uint32_t c = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                    const float32x4_t vthr  = vdupq_n_f32(kDelta6Fp16Thresh);
                    const float32x4_t vzero = vdupq_n_f32(0.0f);
                    for (; c + 8u <= cols; c += 8u) {
                        float32x4_t rx0, rx1;
                        if constexpr (kSrcIsBf16) {
                            wire_fast::bf16x8_to_f32x4x2_neon(vld1q_u16(sp + c), rx0, rx1);
                        } else {
                            rx0 = vld1q_f32(sp + c + 0u);
                            rx1 = vld1q_f32(sp + c + 4u);
                        }
                        const float32x4_t x0  = vbslq_f32(vcaleq_f32(rx0, vthr), rx0, vzero);
                        const float32x4_t x1  = vbslq_f32(vcaleq_f32(rx1, vthr), rx1, vzero);
                        const float32x4_t xx0 = vmulq_f32(x0, x0);
                        const float32x4_t xx1 = vmulq_f32(x1, x1);
                        vst1q_f64(s_xx + c + 0u, vaddq_f64(vld1q_f64(s_xx + c + 0u), vcvt_f64_f32(vget_low_f32(xx0))));
                        vst1q_f64(s_xx + c + 2u, vaddq_f64(vld1q_f64(s_xx + c + 2u), vcvt_high_f64_f32(xx0)));
                        vst1q_f64(s_xx + c + 4u, vaddq_f64(vld1q_f64(s_xx + c + 4u), vcvt_f64_f32(vget_low_f32(xx1))));
                        vst1q_f64(s_xx + c + 6u, vaddq_f64(vld1q_f64(s_xx + c + 6u), vcvt_high_f64_f32(xx1)));
                    }
#endif
                    for (; c < cols; ++c) {
                        float xv = 0.0f;
                        if constexpr (kSrcIsBf16) xv = wire_fast::bf16_to_f32_scalar(sp[c]);
                        else                      xv = sp[c];
                        if (std::isfinite(xv) && std::fabs(xv) <= kDelta6Fp16Thresh) {
                            const double xd = static_cast<double>(xv);
                            s_xx[c] += xd * xd;
                        }
                    }
                }
            }
            bar.wait();

            const uint32_t c0 = (cols * tid) / nth;
            const uint32_t c1 = (cols * (tid + 1u)) / nth;
            const double inv_ns = 1.0 / static_cast<double>(std::max<uint32_t>(1u, n_sub));
            for (uint32_t c = c0; c < c1; ++c) {
                double t_xx = 0.0, t_xb = 0.0, t_bb = 0.0;
                for (uint32_t t = 0u; t < nth; ++t) {
                    const size_t idx = static_cast<size_t>(t) * sc_stride + c;
                    if (std::isfinite(sc_ptr->acc_xx[idx])) t_xx += sc_ptr->acc_xx[idx];
                    if (use_delta) {
                        if (std::isfinite(sc_ptr->acc_xb[idx])) t_xb += sc_ptr->acc_xb[idx];
                        if (std::isfinite(sc_ptr->acc_bb[idx])) t_bb += sc_ptr->acc_bb[idx];
                    }
                }
                double res_sq = t_xx;
                if (use_delta) {
                    double a_raw = 1.0;
                    if (t_bb > 1e-12 && std::isfinite(t_xb) && std::isfinite(t_bb)) {
                        const double ratio = t_xb / t_bb;
                        if (std::isfinite(ratio)) a_raw = std::clamp(ratio, 0.0, 2.0);
                    }
                    const uint16_t ah = delta6_sanitize_f16_bits(wire_f32_to_f16_fast(static_cast<float>(a_raw)));
                    const float af    = wire_f16_to_f32_fast(ah);
                    alpha_f16[c] = ah;
                    alpha_f32[c] = af;
                    const double ad = static_cast<double>(af);
                    res_sq = t_xx - 2.0 * ad * t_xb + ad * ad * t_bb;
                    if (!std::isfinite(res_sq) || res_sq < 0.0) res_sq = 0.0;
                }
                double rms_d = std::sqrt(std::max(0.0, res_sq * inv_ns));
                if (!std::isfinite(rms_d) || rms_d < static_cast<double>(kDelta6MinRms)) {
                    rms_d = static_cast<double>(kDelta6MinRms);
                } else if (rms_d > static_cast<double>(kDelta6MaxRms)) {
                    rms_d = static_cast<double>(kDelta6MaxRms);
                }
                const float rms = static_cast<float>(rms_d);
                col_rms[c] = rms;
                col_inv[c] = 1.0f / rms;
            }
            bar.wait();

            const uint32_t r0 = (n_img * tid) / nth;
            const uint32_t r1 = (n_img * (tid + 1u)) / nth;
            const size_t max_th_z_sp = std::max<size_t>(128u, (numel / 128u) / std::max<uint32_t>(1u, nth));
            size_t th_z_sp_used = 0u;
            uint32_t row_crc = 0u;
            alignas(64) float pred_v[64];
            alignas(64) float norm_v[64];
            alignas(64) uint8_t uq[64];

            for (uint32_t lr = r0; lr < r1; ++lr) {
                const uint32_t r = n_txt + lr;
                const SrcT  * __restrict sp_row = src + static_cast<size_t>(r) * cols;
                uint16_t    * __restrict bp_row = base_ptr ? (base_ptr + static_cast<size_t>(r) * cols) : nullptr;
                uint8_t     * __restrict dp_row = body_dst + static_cast<size_t>(lr) * row_body_bytes;

                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t off = g * kDelta6GroupSize;
                    const SrcT  * __restrict sp = sp_row + off;
                    const float * __restrict ci = col_inv + off;
                    const float * __restrict cr = col_rms + off;
                    uint8_t     * __restrict dp = dp_row + static_cast<size_t>(g) * grp_b;
                    uint16_t    * __restrict bp = bp_row ? (bp_row + off) : nullptr;

                    float amax = 0.0f;
                    const float z_clip_eff = (z_clip_lo > 0.0f)
                        ? ((th_z_sp_used < max_th_z_sp) ? z_clip_lo : 6.5f)
                        : 0.0f;
                    const float z_fast_thr = (z_clip_eff > 0.0f) ? z_clip_eff : z_hard_bypass;
                    bool any_special = false;

#if defined(__aarch64__) && defined(__ARM_NEON)
                    if (g + 2u < ng) {
                        __builtin_prefetch(sp_row + off + 128u, 0, 0);
                        if (bp_row) __builtin_prefetch(bp_row + off + 128u, 0, 0);
                    }
                    const float32x4_t vfthr = vdupq_n_f32(kDelta6Fp16Thresh);
                    const float32x4_t vzthr = vdupq_n_f32(z_fast_thr);
                    uint32x4_t ok_v = vdupq_n_u32(0xFFFFFFFFu);
                    float32x4_t vmax0 = vdupq_n_f32(0.0f);
                    float32x4_t vmax1 = vdupq_n_f32(0.0f);
                    if (use_delta) {
                        const float * __restrict ap = alpha_f32 + off;
                        for (uint32_t k = 0u; k < 64u; k += 8u) {
                            float32x4_t x0, x1;
                            if constexpr (kSrcIsBf16) {
                                wire_fast::bf16x8_to_f32x4x2_neon(vld1q_u16(sp + k), x0, x1);
                            } else {
                                x0 = vld1q_f32(sp + k + 0u);
                                x1 = vld1q_f32(sp + k + 4u);
                            }
                            const float16x8_t bh = vreinterpretq_f16_u16(vld1q_u16(bp + k));
                            const float32x4_t p0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(bh)),  vld1q_f32(ap + k + 0u));
                            const float32x4_t p1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(bh)), vld1q_f32(ap + k + 4u));
                            vst1q_f32(pred_v + k + 0u, p0);
                            vst1q_f32(pred_v + k + 4u, p1);
                            const float32x4_t n0 = vmulq_f32(vsubq_f32(x0, p0), vld1q_f32(ci + k + 0u));
                            const float32x4_t n1 = vmulq_f32(vsubq_f32(x1, p1), vld1q_f32(ci + k + 4u));
                            vst1q_f32(norm_v + k + 0u, n0);
                            vst1q_f32(norm_v + k + 4u, n1);
                            ok_v = vandq_u32(ok_v, vandq_u32(
                                vandq_u32(vcaleq_f32(x0, vfthr), vcaleq_f32(x1, vfthr)),
                                vandq_u32(vcaleq_f32(n0, vzthr), vcaleq_f32(n1, vzthr))));
                            vmax0 = vmaxq_f32(vmax0, vabsq_f32(n0));
                            vmax1 = vmaxq_f32(vmax1, vabsq_f32(n1));
                        }
                    } else {
                        for (uint32_t k = 0u; k < 64u; k += 8u) {
                            float32x4_t x0, x1;
                            if constexpr (kSrcIsBf16) {
                                wire_fast::bf16x8_to_f32x4x2_neon(vld1q_u16(sp + k), x0, x1);
                            } else {
                                x0 = vld1q_f32(sp + k + 0u);
                                x1 = vld1q_f32(sp + k + 4u);
                            }
                            const float32x4_t n0 = vmulq_f32(x0, vld1q_f32(ci + k + 0u));
                            const float32x4_t n1 = vmulq_f32(x1, vld1q_f32(ci + k + 4u));
                            vst1q_f32(norm_v + k + 0u, n0);
                            vst1q_f32(norm_v + k + 4u, n1);
                            ok_v = vandq_u32(ok_v, vandq_u32(
                                vandq_u32(vcaleq_f32(x0, vfthr), vcaleq_f32(x1, vfthr)),
                                vandq_u32(vcaleq_f32(n0, vzthr), vcaleq_f32(n1, vzthr))));
                            vmax0 = vmaxq_f32(vmax0, vabsq_f32(n0));
                            vmax1 = vmaxq_f32(vmax1, vabsq_f32(n1));
                        }
                    }
                    if (__builtin_expect(vminvq_u32(ok_v) != 0xFFFFFFFFu, 0)) {
                        any_special = true;
                    } else {
                        amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
                    }
#else
                    (void)z_fast_thr;
                    any_special = true;
#endif
                    if (any_special) {
                        amax = 0.0f;
                        uint32_t grp_z_sp = 0u;
                        const float *ap = use_delta ? (alpha_f32 + off) : nullptr;
                        for (uint32_t k = 0u; k < 64u; ++k) {
                            float pv = 0.0f;
                            if (use_delta) {
                                const float bv = wire_f16_to_f32_fast(delta6_sanitize_f16_bits(bp[k]));
                                const float p_raw = bv * ap[k];
                                pv = std::isfinite(p_raw) ? p_raw : 0.0f;
                                pred_v[k] = pv;
                            }
                            float xv = 0.0f;
                            if constexpr (kSrcIsBf16) xv = wire_fast::bf16_to_f32_scalar(sp[k]);
                            else                      xv = sp[k];
                            const uint32_t flat_idx = static_cast<uint32_t>(static_cast<size_t>(r) * cols + off + k);
                            if (!std::isfinite(xv)) {
                                ++loc_nf;
                                norm_v[k] = 0.0f;
                                loc_sp.push_back(wire_fast::OutlierEntry{flat_idx, xv});
                            } else if (std::fabs(xv) > kDelta6Fp16Thresh) {
                                norm_v[k] = 0.0f;
                                loc_sp.push_back(wire_fast::OutlierEntry{flat_idx, xv});
                            } else {
                                const float nv  = (xv - pv) * ci[k];
                                const float anv = std::fabs(nv);
                                if (!std::isfinite(nv) || anv > z_hard_bypass) {

                                    norm_v[k] = 0.0f;
                                    loc_sp.push_back(wire_fast::OutlierEntry{flat_idx, xv});
                                } else if (z_clip_eff > 0.0f && anv > z_clip_eff && grp_z_sp < 8u) {
                                    ++grp_z_sp;
                                    ++th_z_sp_used;
                                    norm_v[k] = 0.0f;
                                    loc_sp.push_back(wire_fast::OutlierEntry{flat_idx, xv});
                                } else {
                                    norm_v[k] = nv;
                                    if (anv > amax) amax = anv;
                                }
                            }
                        }
                    }

                    if (use_delta && eff_bits == 5u) {
                        double sq_sum = 0.0;
                        for (uint32_t k = 0u; k < 64u; ++k) {
                            const double nvd = static_cast<double>(norm_v[k]);
                            sq_sum += nvd * nvd;
                        }
                        const float g_rms = static_cast<float>(std::sqrt(std::max(0.0, sq_sum * (1.0 / 64.0))));
                        const float c_lim = kDelta5MaxSigma * g_rms;
                        const float eff_max = (std::isfinite(c_lim) && c_lim > kDelta6MinScale && c_lim < amax)
                                                  ? c_lim : amax;
                        float sc_raw = eff_max;
                        if (!std::isfinite(sc_raw) || sc_raw < kDelta6MinScale) sc_raw = kDelta6MinScale;
                        else if (sc_raw > 65504.0f) sc_raw = 65504.0f;
                        const uint16_t hsc = delta6_sanitize_f16_bits(wire_f32_to_f16_fast(sc_raw));
                        const float sc_f   = wire_f16_to_f32_fast(hsc);
                        const float qinv   = (std::isfinite(sc_f) && sc_f > 1e-20f) ? (1.0f / sc_f) : 0.0f;
                        std::memcpy(dp, &hsc, 2u);
                        const float *lut = kDelta5Lut;
                        for (uint32_t k = 0u; k < 64u; ++k) {
                            const uint8_t u = delta5_quant_lloyd(norm_v[k] * qinv);
                            uq[k] = u;
                            if (commit_base && bp) {
                                const float rec = delta6_sanitize_recon(pred_v[k] + (lut[u] * sc_f) * cr[k]);
                                bp[k] = delta6_clamp_f32_to_f16(rec);
                            }
                        }
                        delta5_pack64(uq, dp + 2u);
                    } else if (use_delta && eff_bits == 6u) {
                        float sc_raw = amax * inv_qmax;
                        if (!std::isfinite(sc_raw) || sc_raw < kDelta6MinScale) sc_raw = kDelta6MinScale;
                        else if (sc_raw > 65504.0f) sc_raw = 65504.0f;
                        const uint16_t hsc = delta6_sanitize_f16_bits(wire_f32_to_f16_fast(sc_raw));
                        const float sc_f   = wire_f16_to_f32_fast(hsc);
                        const float qinv   = (std::isfinite(sc_f) && sc_f > 1e-20f) ? (1.0f / sc_f) : 0.0f;
                        std::memcpy(dp, &hsc, 2u);

#if defined(__aarch64__) && defined(__ARM_NEON)
                        const int16x4_t qlim  = vdup_n_s16(31);
                        const int16x4_t qneg  = vdup_n_s16(-31);
                        const int8x16_t vbias = vdupq_n_s8(32);
                        for (uint32_t k = 0u; k < 64u; k += 16u) {
                            const int16x4_t c0 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  0u), qinv)))));
                            const int16x4_t c1 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  4u), qinv)))));
                            const int16x4_t c2 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  8u), qinv)))));
                            const int16x4_t c3 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k + 12u), qinv)))));
                            const int8x16_t s8 = vcombine_s8(vqmovn_s16(vcombine_s16(c0, c1)), vqmovn_s16(vcombine_s16(c2, c3)));
                            vst1q_u8(uq + k, vreinterpretq_u8_s8(vaddq_s8(s8, vbias)));
                            if (commit_base && bp) {
                                const float32x4_t r0 = vfmaq_f32(vld1q_f32(pred_v + k +  0u), vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c0)), sc_f), vld1q_f32(cr + k +  0u));
                                const float32x4_t r1 = vfmaq_f32(vld1q_f32(pred_v + k +  4u), vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c1)), sc_f), vld1q_f32(cr + k +  4u));
                                const float32x4_t r2 = vfmaq_f32(vld1q_f32(pred_v + k +  8u), vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c2)), sc_f), vld1q_f32(cr + k +  8u));
                                const float32x4_t r3 = vfmaq_f32(vld1q_f32(pred_v + k + 12u), vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c3)), sc_f), vld1q_f32(cr + k + 12u));
                                vst1q_u16(bp + k + 0u, vcombine_u16(
                                    delta6_clamp_f32x4_to_f16_safe(r0),
                                    delta6_clamp_f32x4_to_f16_safe(r1)));
                                vst1q_u16(bp + k + 8u, vcombine_u16(
                                    delta6_clamp_f32x4_to_f16_safe(r2),
                                    delta6_clamp_f32x4_to_f16_safe(r3)));
                            }
                        }
#else
                        for (uint32_t k = 0u; k < 64u; ++k) {
                            const int q = wire_fast::round_rne_clamp_i32(norm_v[k] * qinv, -31, 31);
                            uq[k] = static_cast<uint8_t>(q + 32);
                            if (commit_base && bp) {
                                const float rec = delta6_sanitize_recon(std::fmaf(static_cast<float>(q) * sc_f, cr[k], pred_v[k]));
                                bp[k] = delta6_clamp_f32_to_f16(rec);
                            }
                        }
#endif
                        delta6_pack64(uq, dp + 2u);
                    } else {

                        float sc_raw = amax * (1.0f / 127.0f);
                        if (!std::isfinite(sc_raw) || sc_raw < kDelta6MinScale) sc_raw = kDelta6MinScale;
                        else if (sc_raw > 65504.0f) sc_raw = 65504.0f;
                        const uint16_t hsc = delta6_sanitize_f16_bits(wire_f32_to_f16_fast(sc_raw));
                        const float sc_f   = wire_f16_to_f32_fast(hsc);
                        const float qinv   = (std::isfinite(sc_f) && sc_f > 1e-20f) ? (1.0f / sc_f) : 0.0f;
                        std::memcpy(dp, &hsc, 2u);
                        int8_t *qp = reinterpret_cast<int8_t *>(dp + 2u);
#if defined(__aarch64__) && defined(__ARM_NEON)
                        const int16x4_t qlim = vdup_n_s16(127);
                        const int16x4_t qneg = vdup_n_s16(-127);
                        for (uint32_t k = 0u; k < 64u; k += 16u) {
                            const int16x4_t c0 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  0u), qinv)))));
                            const int16x4_t c1 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  4u), qinv)))));
                            const int16x4_t c2 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  8u), qinv)))));
                            const int16x4_t c3 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k + 12u), qinv)))));
                            const int8x16_t s8 = vcombine_s8(vqmovn_s16(vcombine_s16(c0, c1)), vqmovn_s16(vcombine_s16(c2, c3)));
                            vst1q_s8(qp + k, s8);
                            if (commit_base && bp) {
                                const float32x4_t q0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c0)), sc_f);
                                const float32x4_t q1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c1)), sc_f);
                                const float32x4_t q2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c2)), sc_f);
                                const float32x4_t q3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c3)), sc_f);
                                float32x4_t r0, r1, r2, r3;
                                if (use_delta) {
                                    r0 = vfmaq_f32(vld1q_f32(pred_v + k +  0u), q0, vld1q_f32(cr + k +  0u));
                                    r1 = vfmaq_f32(vld1q_f32(pred_v + k +  4u), q1, vld1q_f32(cr + k +  4u));
                                    r2 = vfmaq_f32(vld1q_f32(pred_v + k +  8u), q2, vld1q_f32(cr + k +  8u));
                                    r3 = vfmaq_f32(vld1q_f32(pred_v + k + 12u), q3, vld1q_f32(cr + k + 12u));
                                } else {
                                    r0 = vmulq_f32(q0, vld1q_f32(cr + k +  0u));
                                    r1 = vmulq_f32(q1, vld1q_f32(cr + k +  4u));
                                    r2 = vmulq_f32(q2, vld1q_f32(cr + k +  8u));
                                    r3 = vmulq_f32(q3, vld1q_f32(cr + k + 12u));
                                }
                                vst1q_u16(bp + k + 0u, vcombine_u16(
                                    delta6_clamp_f32x4_to_f16_safe(r0),
                                    delta6_clamp_f32x4_to_f16_safe(r1)));
                                vst1q_u16(bp + k + 8u, vcombine_u16(
                                    delta6_clamp_f32x4_to_f16_safe(r2),
                                    delta6_clamp_f32x4_to_f16_safe(r3)));
                            }
                        }
#else
                        for (uint32_t k = 0u; k < 64u; ++k) {
                            const int q = wire_fast::round_rne_clamp_i32(norm_v[k] * qinv, -127, 127);
                            qp[k] = static_cast<int8_t>(q);
                            if (commit_base && bp) {
                                const float qs  = static_cast<float>(q) * sc_f;
                                const float rec = delta6_sanitize_recon(use_delta ? std::fmaf(qs, cr[k], pred_v[k]) : (qs * cr[k]));
                                bp[k] = delta6_clamp_f32_to_f16(rec);
                            }
                        }
#endif
                    }
                }
                if (want_crc) {
                    row_crc = wire_fast::crc32c_fast(dp_row, row_body_bytes, row_crc);
                }
            }
            crc_body[tid] = row_crc;
            len_body[tid] = static_cast<size_t>(r1 - r0) * row_body_bytes;
        }
        if (loc_nf > 0u) nf_tot.fetch_add(loc_nf, std::memory_order_relaxed);
    });

    size_t n_out = 0u;
    for (uint32_t t = 0u; t < nth; ++t) n_out += sc_ptr->sp[t].size();
    const size_t sp_sz    = n_out * sizeof(WireOutlierEntry);
    const size_t total_sz = base_sz + sp_sz;
    if (total_sz > dst_cap) return false;

    uint8_t *sp_dst = dst + base_sz;
    for (uint32_t t = 0u; t < nth; ++t) {
        if (!sc_ptr->sp[t].empty()) {
            const size_t nb = sc_ptr->sp[t].size() * sizeof(WireOutlierEntry);
            std::memcpy(sp_dst, sc_ptr->sp[t].data(), nb);
            sp_dst += nb;
            if (commit_base && base_ptr) {
                for (const auto &e : sc_ptr->sp[t]) {
                    if (e.idx < numel && std::isfinite(e.val)) {
                        base_ptr[e.idx] = delta6_clamp_f32_to_f16(e.val);
                    }
                }
            }
        }
    }

    uint32_t bit_flag = 0u;
    if (use_delta && eff_bits == 5u) {
        bit_flag = kDelta6FlagBits5;
    } else if (eff_bits == 8u && (use_delta || is_safe_magic)) {
        bit_flag = kDelta6FlagBits8;
    }

    WireDelta6Hdr hdr{};
    hdr.sub_magic       = (magic_override != 0u) ? magic_override : kDelta6Magic;
    hdr.rows            = rows;
    hdr.cols            = cols;
    hdr.n_txt_rows      = n_txt;
    hdr.flags           = (use_delta ? (kDelta6FlagIsDelta | kDelta6FlagHasAlpha) : 0u) |
                          bit_flag |
                          (commit_base ? kDelta6FlagCommitBase : 0u) |
                          (is_safe_magic ? wire_fast::kFlagZeroClip : 0u);
    hdr.step_idx        = step_idx;
    hdr.image_slot      = static_cast<uint16_t>(image_id % kDelta6MaxSlots);
    hdr.sub_idx         = static_cast<uint16_t>(sub_idx);
    hdr.num_elem_bypass = static_cast<uint32_t>(n_out);
    std::memcpy(dst, &hdr, sizeof(hdr));

    if (commit_base && sb) {
        sb->last_step = step_idx;
    }

    if (want_crc) {
        uint32_t comb = wire_fast::crc32c_fast(dst, hdr_sz);
        if (txt_sz > 0u) {
            for (uint32_t t = 0u; t < nth; ++t) comb = wire_fast::crc32c_combine(comb, crc_txt[t], len_txt[t]);
        }
        if (rms_sz > 0u) comb = wire_fast::crc32c_combine(comb, wire_fast::crc32c_fast(col_rms, rms_sz), rms_sz);
        if (alp_sz > 0u) comb = wire_fast::crc32c_combine(comb, wire_fast::crc32c_fast(alpha_f16, alp_sz), alp_sz);
        if (n_img > 0u) {
            for (uint32_t t = 0u; t < nth; ++t) comb = wire_fast::crc32c_combine(comb, crc_body[t], len_body[t]);
        }
        if (sp_sz > 0u) comb = wire_fast::crc32c_combine(comb, wire_fast::crc32c_fast(dst + base_sz, sp_sz), sp_sz);
        *out_crc32c = comb;
    }

    *out_bytes = total_sz;
    if (diag) {
        diag->payload_bytes   = total_sz;
        diag->sparse_outliers = static_cast<uint32_t>(n_out);
        diag->nonfinite_count = nf_tot.load(std::memory_order_relaxed);
    }
    return true;
}

inline bool delta6_encode_raw(const float *src, uint32_t rows, uint32_t cols,
                              uint32_t step_idx, uint32_t image_id, uint32_t sub_idx,
                              uint32_t chrms_txt_rows,
                              Delta6PeerState *state,
                              uint8_t *dst, size_t dst_cap, size_t *out_bytes,
                              WireCodecDiag *diag = nullptr,
                              WireCodecPool *pool_ptr = nullptr,
                              uint32_t delta_bits = 6u,
                              uint32_t *out_crc32c = nullptr,
                              uint32_t magic_override = 0u,
                              bool skip_commit_base = false) {
    return delta6_encode_raw_impl<false>(
        src, rows, cols, step_idx, image_id, sub_idx, chrms_txt_rows, state,
        dst, dst_cap, out_bytes, diag, pool_ptr, delta_bits, out_crc32c,
        magic_override, skip_commit_base);
}

inline bool delta6_encode_bf16_raw(const uint16_t *src_bf16, uint32_t rows, uint32_t cols,
                                   uint32_t step_idx, uint32_t image_id, uint32_t sub_idx,
                                   uint32_t chrms_txt_rows,
                                   Delta6PeerState *state,
                                   uint8_t *dst, size_t dst_cap, size_t *out_bytes,
                                   WireCodecDiag *diag = nullptr,
                                   WireCodecPool *pool_ptr = nullptr,
                                   uint32_t delta_bits = 6u,
                                   uint32_t *out_crc32c = nullptr,
                                   uint32_t magic_override = 0u,
                                   bool skip_commit_base = false) {
    return delta6_encode_raw_impl<true>(
        src_bf16, rows, cols, step_idx, image_id, sub_idx, chrms_txt_rows, state,
        dst, dst_cap, out_bytes, diag, pool_ptr, delta_bits, out_crc32c,
        magic_override, skip_commit_base);
}

template <bool kDstIsBf16>
inline bool delta6_decode_raw_impl(const uint8_t *src, size_t src_bytes,
                                   uint32_t expect_rows, uint32_t expect_cols,
                                   Delta6PeerState *state,
                                   std::conditional_t<kDstIsBf16, uint16_t, float> *dst_out,
                                   WireCodecPool *pool_ptr = nullptr,
                                   const uint32_t *expected_crc32c = nullptr,
                                   uint32_t *computed_crc32c_out = nullptr) {
    using DstT = std::conditional_t<kDstIsBf16, uint16_t, float>;
    (void)pool_ptr;
    if (!src || !dst_out || src_bytes < sizeof(WireDelta6Hdr)) return false;
    WireDelta6Hdr hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    const bool valid_magic = (hdr.sub_magic == kDelta6Magic ||
                              hdr.sub_magic == wire_fast::kMagicDelta6Safe ||
                              hdr.sub_magic == wire_fast::kMagicDelta8Safe);
    if (!valid_magic || hdr.rows != expect_rows || hdr.cols != expect_cols ||
        hdr.cols == 0u || (hdr.cols % kDelta6GroupSize) != 0u || hdr.n_txt_rows > hdr.rows) {
        return false;
    }

    const bool is_safe_magic = (hdr.sub_magic == wire_fast::kMagicDelta6Safe ||
                                hdr.sub_magic == wire_fast::kMagicDelta8Safe);
    const bool is_delta    = (hdr.flags & kDelta6FlagIsDelta) != 0u;
    const bool has_alpha   = (hdr.flags & kDelta6FlagHasAlpha) != 0u;
    const bool commit_base = (hdr.flags & kDelta6FlagCommitBase) != 0u;
    const uint32_t d_bits  = ((hdr.flags & kDelta6FlagBits8) != 0u) ? 8u
                           : ((!is_safe_magic && (hdr.flags & kDelta6FlagBits5) != 0u) ? 5u : 6u);
    const uint32_t n_txt   = hdr.n_txt_rows;
    const uint32_t n_img   = hdr.rows - n_txt;
    const uint32_t ng      = hdr.cols / kDelta6GroupSize;
    const size_t grp_b     = delta6_group_bytes(is_delta, d_bits);
    const size_t row_body_bytes = static_cast<size_t>(ng) * grp_b;

    const size_t hdr_sz  = sizeof(WireDelta6Hdr);
    const size_t txt_sz  = static_cast<size_t>(n_txt) * hdr.cols * sizeof(uint16_t);
    const size_t rms_sz  = (n_img > 0u) ? (static_cast<size_t>(hdr.cols) * sizeof(float)) : 0u;
    const size_t alp_sz  = (n_img > 0u && is_delta && has_alpha)
                               ? (static_cast<size_t>(hdr.cols) * sizeof(uint16_t)) : 0u;
    const size_t body_sz = static_cast<size_t>(n_img) * row_body_bytes;
    const size_t base_sz = hdr_sz + txt_sz + rms_sz + alp_sz + body_sz;
    const size_t sp_sz   = static_cast<size_t>(hdr.num_elem_bypass) * sizeof(WireOutlierEntry);
    const size_t exp_sz  = base_sz + sp_sz;
    if (src_bytes != exp_sz) return false;

    Delta6SubBuf *sb = state ? state->slot_for(hdr.image_slot, hdr.sub_idx) : nullptr;
    if (is_delta) {
        if (!sb || !state || hdr.step_idx == 0u ||
            !sb->matches(state->epoch, hdr.step_idx - 1u, hdr.rows, hdr.cols)) {
            return false;
        }
    }
    uint16_t *base_ptr = nullptr;
    if (is_delta) {
        base_ptr = sb->base_f16.data();
    } else if (commit_base && sb && state) {
        base_ptr = sb->prepare(state->epoch, hdr.rows, hdr.cols);
    }

    const uint16_t *txt_src   = reinterpret_cast<const uint16_t *>(src + hdr_sz);
    const float    *col_rms_w = reinterpret_cast<const float *>(src + hdr_sz + txt_sz);
    const uint16_t *alpha_f16 = reinterpret_cast<const uint16_t *>(src + hdr_sz + txt_sz + rms_sz);
    const uint8_t  *body_src  = src + hdr_sz + txt_sz + rms_sz + alp_sz;

    thread_local std::vector<float> col_rms_safe_tls;
    const float *col_rms = col_rms_w;
    if (n_img > 0u) {
        if (col_rms_safe_tls.size() < hdr.cols) col_rms_safe_tls.resize(hdr.cols);
        for (uint32_t c = 0u; c < hdr.cols; ++c) {
            float v = 0.0f;
            std::memcpy(&v, col_rms_w + c, sizeof(float));
            if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
            else if (v > kDelta6MaxRms) v = kDelta6MaxRms;
            col_rms_safe_tls[c] = v;
        }
        col_rms = col_rms_safe_tls.data();
    }

    thread_local std::vector<float> alpha_tls;
    const float *alpha_ptr = nullptr;
    if (n_img > 0u && is_delta && has_alpha) {
        if (alpha_tls.size() < hdr.cols) alpha_tls.resize(hdr.cols);
        for (uint32_t c = 0u; c < hdr.cols; ++c) {
            const float a = wire_f16_to_f32_fast(delta6_sanitize_f16_bits(alpha_f16[c]));
            alpha_tls[c] = std::isfinite(a) ? std::clamp(a, -4.0f, 4.0f) : 1.0f;
        }
        alpha_ptr = alpha_tls.data();
    }

    const size_t numel = static_cast<size_t>(hdr.rows) * hdr.cols;
    wire_fast::FastWirePool &pool = wire_fast::FastWirePool::rx_pool();
    const uint32_t max_nth = std::min<uint32_t>(pool.num_threads(), Delta6Scratch::kMaxThreads);
    const uint32_t nth = (numel >= 65536u)
        ? std::min<uint32_t>(wire_fast::FastWirePool::active_threads(), max_nth)
        : 1u;
    const bool want_crc = (expected_crc32c != nullptr || computed_crc32c_out != nullptr);

    std::array<uint32_t, Delta6Scratch::kMaxThreads> crc_txt{};
    std::array<size_t,   Delta6Scratch::kMaxThreads> len_txt{};
    std::array<uint32_t, Delta6Scratch::kMaxThreads> crc_body{};
    std::array<size_t,   Delta6Scratch::kMaxThreads> len_body{};

    pool.parallel_run(nth, [&](uint32_t tid) {

        if (n_txt > 0u) {
            const size_t txt_el = static_cast<size_t>(n_txt) * hdr.cols;
            const size_t nblk32 = txt_el / 32u;
            const size_t e0 = ((nblk32 * tid) / nth) * 32u;
            const size_t e1 = (tid + 1u == nth) ? txt_el : (((nblk32 * (tid + 1u)) / nth) * 32u);
            if constexpr (kDstIsBf16) {
                crc_txt[tid] = wire_fast::kernels::fp16_outlier_decode_range_bf16_neon(
                    txt_src, e0, e1, dst_out, commit_base ? base_ptr : nullptr, want_crc);
            } else {
                crc_txt[tid] = wire_fast::kernels::fp16_outlier_decode_range_neon(
                    txt_src, e0, e1, dst_out, commit_base ? base_ptr : nullptr, want_crc);
            }
            len_txt[tid] = (e1 - e0) * sizeof(uint16_t);
        }

        if (n_img > 0u) {
            const uint32_t r0 = (n_img * tid) / nth;
            const uint32_t r1 = (n_img * (tid + 1u)) / nth;
            uint32_t row_crc = 0u;
            alignas(64) int8_t q64[64];
            for (uint32_t lr = r0; lr < r1; ++lr) {
                const uint32_t r = n_txt + lr;
                DstT          * __restrict dp_row = dst_out + static_cast<size_t>(r) * hdr.cols;
                uint16_t      * __restrict bp_row = base_ptr ? (base_ptr + static_cast<size_t>(r) * hdr.cols) : nullptr;
                const uint8_t * __restrict sp_row = body_src + static_cast<size_t>(lr) * row_body_bytes;

                if (want_crc) {
                    row_crc = wire_fast::crc32c_fast(sp_row, row_body_bytes, row_crc);
                }

                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t off = g * kDelta6GroupSize;
                    const uint8_t * __restrict sp = sp_row + static_cast<size_t>(g) * grp_b;
                    const float   * __restrict cr = col_rms + off;
                    DstT          * __restrict dp = dp_row + off;
                    uint16_t      * __restrict bp = bp_row ? (bp_row + off) : nullptr;

                    uint16_t hsc = 0u;
                    std::memcpy(&hsc, sp, 2u);
                    const float sc_raw_d = wire_f16_to_f32_fast(delta6_sanitize_f16_bits(hsc));
                    const float sc_f     = (std::isfinite(sc_raw_d) && sc_raw_d > 0.0f) ? sc_raw_d : 0.0f;

                    if (is_delta && d_bits == 5u) {
                        const float *ap = alpha_ptr ? (alpha_ptr + off) : nullptr;
                        delta5_unpack64(sp + 2u, q64);
                        const float *lut = kDelta5Lut;
                        constexpr int bias_i = 16;
                        for (uint32_t k = 0u; k < 64u; ++k) {
                            const float a  = ap ? ap[k] : 1.0f;
                            const float pv = wire_f16_to_f32_fast(delta6_sanitize_f16_bits(bp[k])) * a;
                            const uint32_t u_idx = static_cast<uint32_t>(static_cast<int>(q64[k]) + bias_i) & 31u;
                            const float qv = lut[u_idx];
                            const float o  = delta6_sanitize_recon(pv + (qv * sc_f) * cr[k]);
                            if constexpr (kDstIsBf16) dp[k] = wire_fast::f32_to_bf16_rne_scalar(o);
                            else                      dp[k] = o;
                            if (commit_base) bp[k] = delta6_clamp_f32_to_f16(o);
                        }
                    } else {
                        const int8_t *q_src = nullptr;
                        if (is_delta && d_bits == 6u) {
                            delta6_unpack64(sp + 2u, q64);
                            q_src = q64;
                        } else {
                            q_src = reinterpret_cast<const int8_t *>(sp + 2u);
                        }
                        const float *ap = alpha_ptr ? (alpha_ptr + off) : nullptr;
#if defined(__aarch64__) && defined(__ARM_NEON)
                        if (g + 2u < ng) {
                            __builtin_prefetch(sp_row + static_cast<size_t>(g + 2u) * grp_b, 0, 0);
                            if (bp_row) __builtin_prefetch(bp_row + off + 128u, 0, 0);
                        }
                        for (uint32_t k = 0u; k < 64u; k += 16u) {
                            const int8x16_t b8 = vld1q_s8(q_src + k);
                            const int16x8_t lo = vmovl_s8(vget_low_s8(b8));
                            const int16x8_t hi = vmovl_high_s8(b8);
                            const float32x4_t q0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), sc_f);
                            const float32x4_t q1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(lo)),          sc_f);
                            const float32x4_t q2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), sc_f);
                            const float32x4_t q3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(hi)),          sc_f);
                            float32x4_t o0, o1, o2, o3;
                            if (is_delta) {
                                const float16x8_t bh0 = vreinterpretq_f16_u16(vld1q_u16(bp + k + 0u));
                                const float16x8_t bh1 = vreinterpretq_f16_u16(vld1q_u16(bp + k + 8u));
                                float32x4_t p0 = vcvt_f32_f16(vget_low_f16(bh0));
                                float32x4_t p1 = vcvt_f32_f16(vget_high_f16(bh0));
                                float32x4_t p2 = vcvt_f32_f16(vget_low_f16(bh1));
                                float32x4_t p3 = vcvt_f32_f16(vget_high_f16(bh1));
                                if (ap) {
                                    p0 = vmulq_f32(p0, vld1q_f32(ap + k +  0u));
                                    p1 = vmulq_f32(p1, vld1q_f32(ap + k +  4u));
                                    p2 = vmulq_f32(p2, vld1q_f32(ap + k +  8u));
                                    p3 = vmulq_f32(p3, vld1q_f32(ap + k + 12u));
                                }
                                o0 = wire_fast::clamp_f32x4_finite_neon(vfmaq_f32(p0, q0, vld1q_f32(cr + k +  0u)));
                                o1 = wire_fast::clamp_f32x4_finite_neon(vfmaq_f32(p1, q1, vld1q_f32(cr + k +  4u)));
                                o2 = wire_fast::clamp_f32x4_finite_neon(vfmaq_f32(p2, q2, vld1q_f32(cr + k +  8u)));
                                o3 = wire_fast::clamp_f32x4_finite_neon(vfmaq_f32(p3, q3, vld1q_f32(cr + k + 12u)));
                            } else {
                                o0 = wire_fast::clamp_f32x4_finite_neon(vmulq_f32(q0, vld1q_f32(cr + k +  0u)));
                                o1 = wire_fast::clamp_f32x4_finite_neon(vmulq_f32(q1, vld1q_f32(cr + k +  4u)));
                                o2 = wire_fast::clamp_f32x4_finite_neon(vmulq_f32(q2, vld1q_f32(cr + k +  8u)));
                                o3 = wire_fast::clamp_f32x4_finite_neon(vmulq_f32(q3, vld1q_f32(cr + k + 12u)));
                            }
                            if constexpr (kDstIsBf16) {
                                vst1q_u16(dp + k + 0u, vcombine_u16(
                                    wire_fast::f32x4_to_bf16_rne_finite_neon(o0),
                                    wire_fast::f32x4_to_bf16_rne_finite_neon(o1)));
                                vst1q_u16(dp + k + 8u, vcombine_u16(
                                    wire_fast::f32x4_to_bf16_rne_finite_neon(o2),
                                    wire_fast::f32x4_to_bf16_rne_finite_neon(o3)));
                            } else {
                                vst1q_f32(dp + k +  0u, o0);
                                vst1q_f32(dp + k +  4u, o1);
                                vst1q_f32(dp + k +  8u, o2);
                                vst1q_f32(dp + k + 12u, o3);
                            }
                            if (commit_base && bp) {
                                vst1q_u16(bp + k + 0u, vreinterpretq_u16_f16(vcombine_f16(
                                    vcvt_f16_f32(o0), vcvt_f16_f32(o1))));
                                vst1q_u16(bp + k + 8u, vreinterpretq_u16_f16(vcombine_f16(
                                    vcvt_f16_f32(o2), vcvt_f16_f32(o3))));
                            }
                        }
#else
                        for (uint32_t k = 0u; k < 64u; ++k) {
                            const float qs = static_cast<float>(q_src[k]) * sc_f;
                            float o = 0.0f;
                            if (is_delta) {
                                const float a  = ap ? ap[k] : 1.0f;
                                const float pv = wire_f16_to_f32_fast(delta6_sanitize_f16_bits(bp[k])) * a;
                                o = delta6_sanitize_recon(std::fmaf(qs, cr[k], pv));
                            } else {
                                o = delta6_sanitize_recon(qs * cr[k]);
                            }
                            if constexpr (kDstIsBf16) dp[k] = wire_fast::f32_to_bf16_rne_scalar(o);
                            else                      dp[k] = o;
                            if (commit_base && bp) bp[k] = delta6_clamp_f32_to_f16(o);
                        }
#endif
                    }
                }
            }
            crc_body[tid] = row_crc;
            len_body[tid] = static_cast<size_t>(r1 - r0) * row_body_bytes;
        }
    });

    const uint8_t *sp_ptr = src + base_sz;
    for (uint32_t i = 0u; i < hdr.num_elem_bypass; ++i) {
        WireOutlierEntry e{};
        std::memcpy(&e, sp_ptr + static_cast<size_t>(i) * sizeof(e), sizeof(e));
        if (e.idx >= numel) return false;
        if constexpr (kDstIsBf16) dst_out[e.idx] = wire_fast::f32_to_bf16_rne_scalar(e.val);
        else                      dst_out[e.idx] = e.val;
        if (commit_base && base_ptr && std::isfinite(e.val)) {
            base_ptr[e.idx] = delta6_clamp_f32_to_f16(e.val);
        }
    }

    if (commit_base && sb) {
        sb->last_step = hdr.step_idx;
    }

    if (want_crc) {
        uint32_t comb = wire_fast::crc32c_fast(src, hdr_sz);
        if (txt_sz > 0u) {
            for (uint32_t t = 0u; t < nth; ++t) comb = wire_fast::crc32c_combine(comb, crc_txt[t], len_txt[t]);
        }
        if (rms_sz > 0u) comb = wire_fast::crc32c_combine(comb, wire_fast::crc32c_fast(col_rms_w, rms_sz), rms_sz);
        if (alp_sz > 0u) comb = wire_fast::crc32c_combine(comb, wire_fast::crc32c_fast(alpha_f16, alp_sz), alp_sz);
        if (n_img > 0u) {
            for (uint32_t t = 0u; t < nth; ++t) comb = wire_fast::crc32c_combine(comb, crc_body[t], len_body[t]);
        }
        if (sp_sz > 0u) comb = wire_fast::crc32c_combine(comb, wire_fast::crc32c_fast(sp_ptr, sp_sz), sp_sz);
        if (computed_crc32c_out) *computed_crc32c_out = comb;
        if (expected_crc32c && comb != *expected_crc32c) return false;
    }
    return true;
}

inline bool delta6_decode_raw(const uint8_t *src, size_t src_bytes,
                              uint32_t expect_rows, uint32_t expect_cols,
                              Delta6PeerState *state,
                              float *dst_f32,
                              WireCodecPool *pool_ptr = nullptr,
                              const uint32_t *expected_crc32c = nullptr,
                              uint32_t *computed_crc32c_out = nullptr) {
    return delta6_decode_raw_impl<false>(
        src, src_bytes, expect_rows, expect_cols, state, dst_f32,
        pool_ptr, expected_crc32c, computed_crc32c_out);
}

inline bool delta6_decode_bf16_raw(const uint8_t *src, size_t src_bytes,
                                   uint32_t expect_rows, uint32_t expect_cols,
                                   Delta6PeerState *state,
                                   uint16_t *dst_bf16,
                                   WireCodecPool *pool_ptr = nullptr,
                                   const uint32_t *expected_crc32c = nullptr,
                                   uint32_t *computed_crc32c_out = nullptr) {
    return delta6_decode_raw_impl<true>(
        src, src_bytes, expect_rows, expect_cols, state, dst_bf16,
        pool_ptr, expected_crc32c, computed_crc32c_out);
}

}

#endif
