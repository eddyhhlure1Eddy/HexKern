#ifndef HF_HOST_HOTPATH_NEON_V5P2_H
#define HF_HOST_HOTPATH_NEON_V5P2_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#  include <arm_neon.h>
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#  include <arm_acle.h>
#endif
#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
#  include <nmmintrin.h>
#endif

namespace hf {
namespace hotpath_v5p2 {

inline float fast_fma_f32(float a, float b, float c) {
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(__aarch64__)
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

inline float fast_exp_f32_lane(float x) {

    x = std::min(std::max(x, -87.33654475f), 88.72283905f);
    constexpr float kLog2E  = 1.44269504088896341f;
    constexpr float kLn2Hi  = 0.69314575195312500f;
    constexpr float kLn2Lo  = 1.42860676533018705e-6f;
    constexpr float kC2     = 0.50000000000000000f;
    constexpr float kC3     = 0.16666667163372040f;
    constexpr float kC4     = 0.04166666790843010f;
    constexpr float kC5     = 0.008333333767950535f;
    constexpr float kC6     = 0.001388888922519982f;
    constexpr float kC7     = 0.00019841270113829523f;

    const float n = std::round(x * kLog2E);
    float r = fast_fma_f32(-n, kLn2Hi, x);
    r       = fast_fma_f32(-n, kLn2Lo, r);

    float p = fast_fma_f32(r, kC7, kC6);
    p = fast_fma_f32(r, p, kC5);
    p = fast_fma_f32(r, p, kC4);
    p = fast_fma_f32(r, p, kC3);
    p = fast_fma_f32(r, p, kC2);
    p = fast_fma_f32(r * r, p, r + 1.0f);

    const int32_t ni = static_cast<int32_t>(n);
    const uint32_t exp_bits = static_cast<uint32_t>(ni + 127) << 23u;
    float pow2n = 0.0f;
    std::memcpy(&pow2n, &exp_bits, sizeof(float));
    return p * pow2n;
}

inline float fast_silu_f32_lane(float x) {

    const float e = fast_exp_f32_lane(-std::fabs(x));
    const float frac = e / (1.0f + e);
    return (x >= 0.0f) ? fast_fma_f32(-x, frac, x) : (x * frac);
}

inline float fast_tanh_f32_lane(float x) {
    const float ax = std::fabs(x);
    float res = 0.0f;
    if (ax <= 0.25f) {
        const float x2 = ax * ax;

        float q = fast_fma_f32(x2, -17.0f / 315.0f, 2.0f / 15.0f);
        q = fast_fma_f32(x2, q, -1.0f / 3.0f);
        res = fast_fma_f32(ax * x2, q, ax);
    } else if (ax >= 9.0f) {
        res = 1.0f;
    } else {
        const float e = fast_exp_f32_lane(-2.0f * ax);
        res = (1.0f - e) / (1.0f + e);
    }
    return (x < 0.0f) ? -res : res;
}

#if defined(__ARM_NEON) || defined(__aarch64__)

inline float32x4_t exp_f32x4_neon(float32x4_t x) {
    const float32x4_t v_lo   = vdupq_n_f32(-87.33654475f);
    const float32x4_t v_hi   = vdupq_n_f32(88.72283905f);
    x = vminq_f32(vmaxq_f32(x, v_lo), v_hi);

    const float32x4_t v_log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t v_ln2hi = vdupq_n_f32(0.69314575195312500f);
    const float32x4_t v_ln2lo = vdupq_n_f32(1.42860676533018705e-6f);

    const float32x4_t n = vrndaq_f32(vmulq_f32(x, v_log2e));
    float32x4_t r = vfmsq_f32(x, n, v_ln2hi);
    r             = vfmsq_f32(r, n, v_ln2lo);

    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.001388888922519982f), r, vdupq_n_f32(0.00019841270113829523f));
    p = vfmaq_f32(vdupq_n_f32(0.008333333767950535f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.04166666790843010f),  r, p);
    p = vfmaq_f32(vdupq_n_f32(0.16666667163372040f),  r, p);
    p = vfmaq_f32(vdupq_n_f32(0.50000000000000000f),  r, p);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), vmulq_f32(r, r), p);

    const int32x4_t ni    = vcvtq_s32_f32(n);
    const int32x4_t ebits = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(ebits));
}

inline float32x4_t silu_f32x4_neon(float32x4_t x) {
    const float32x4_t e     = exp_f32x4_neon(vnegq_f32(vabsq_f32(x)));
    const float32x4_t frac  = vdivq_f32(e, vaddq_f32(vdupq_n_f32(1.0f), e));
    const float32x4_t pos_v = vfmsq_f32(x, x, frac);
    const float32x4_t neg_v = vmulq_f32(x, frac);
    const uint32x4_t  is_ge = vcgeq_f32(x, vdupq_n_f32(0.0f));
    return vbslq_f32(is_ge, pos_v, neg_v);
}

inline float32x4_t tanh_f32x4_neon(float32x4_t x) {
    const float32x4_t ax    = vabsq_f32(x);
    const float32x4_t vone  = vdupq_n_f32(1.0f);

    const float32x4_t x2 = vmulq_f32(ax, ax);
    float32x4_t q = vfmaq_f32(vdupq_n_f32(2.0f / 15.0f), x2, vdupq_n_f32(-17.0f / 315.0f));
    q             = vfmaq_f32(vdupq_n_f32(-1.0f / 3.0f), x2, q);
    const float32x4_t poly = vfmaq_f32(ax, vmulq_f32(ax, x2), q);

    const float32x4_t e    = exp_f32x4_neon(vmulq_f32(vdupq_n_f32(-2.0f), ax));
    const float32x4_t expf = vdivq_f32(vsubq_f32(vone, e), vaddq_f32(vone, e));

    const uint32x4_t is_small = vcleq_f32(ax, vdupq_n_f32(0.25f));
    const uint32x4_t is_sat   = vcgeq_f32(ax, vdupq_n_f32(9.0f));
    float32x4_t mag = vbslq_f32(is_small, poly, expf);
    mag             = vbslq_f32(is_sat, vone, mag);

    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    const uint32x4_t signed_u  = vorrq_u32(vandq_u32(vreinterpretq_u32_f32(x), sign_mask),
                                           vreinterpretq_u32_f32(mag));
    return vreinterpretq_f32_u32(signed_u);
}

#endif

inline void silu_vec_f32_neon(const float *src, float *dst, uint32_t n) {
    uint32_t i = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        vst1q_f32(dst + i + 0u, silu_f32x4_neon(vld1q_f32(src + i + 0u)));
        vst1q_f32(dst + i + 4u, silu_f32x4_neon(vld1q_f32(src + i + 4u)));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, silu_f32x4_neon(vld1q_f32(src + i)));
    }
#endif
    for (; i < n; ++i) dst[i] = fast_silu_f32_lane(src[i]);
}

inline void fp32_to_fp16_neon(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0u;
#if (defined(__ARM_NEON) || defined(__aarch64__)) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; i + 16u <= n; i += 16u) {
        const float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + i + 0u));
        const float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + i + 4u));
        const float16x4_t h2 = vcvt_f16_f32(vld1q_f32(src + i + 8u));
        const float16x4_t h3 = vcvt_f16_f32(vld1q_f32(src + i + 12u));
        vst1q_u16(dst + i + 0u, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
        vst1q_u16(dst + i + 8u, vreinterpretq_u16_f16(vcombine_f16(h2, h3)));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
    }
#endif
    for (; i < n; ++i) {
        uint32_t f = 0u;
        std::memcpy(&f, src + i, sizeof(float));
        const uint32_t sign = (f >> 16u) & 0x8000u;
        const int32_t  exp  = static_cast<int32_t>((f >> 23u) & 0xFFu) - 127 + 15;
        uint32_t       man  = f & 0x7FFFFFu;
        if (exp <= 0) {
            if (exp < -10) {
                dst[i] = static_cast<uint16_t>(sign);
            } else {
                man |= 0x800000u;
                const uint32_t shift = static_cast<uint32_t>(14 - exp);
                const uint32_t r = (man >> (shift - 1u)) & 1u;
                dst[i] = static_cast<uint16_t>(sign | ((man >> shift) + r));
            }
        } else if (exp >= 31) {
            dst[i] = static_cast<uint16_t>(sign | 0x7BFFu);
        } else {
            const uint32_t round_bit = (man >> 12u) & 1u;
            const uint32_t h = (static_cast<uint32_t>(exp) << 10u) | (man >> 13u);
            dst[i] = static_cast<uint16_t>(sign | (h + round_bit));
        }
    }
}

inline void fp16_to_fp32_neon(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0u;
#if (defined(__ARM_NEON) || defined(__aarch64__)) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; i + 16u <= n; i += 16u) {
        const float16x8_t h01 = vreinterpretq_f16_u16(vld1q_u16(src + i + 0u));
        const float16x8_t h23 = vreinterpretq_f16_u16(vld1q_u16(src + i + 8u));
        vst1q_f32(dst + i + 0u,  vcvt_f32_f16(vget_low_f16(h01)));
        vst1q_f32(dst + i + 4u,  vcvt_f32_f16(vget_high_f16(h01)));
        vst1q_f32(dst + i + 8u,  vcvt_f32_f16(vget_low_f16(h23)));
        vst1q_f32(dst + i + 12u, vcvt_f32_f16(vget_high_f16(h23)));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
    }
#endif
    for (; i < n; ++i) {
        const uint32_t h    = src[i];
        const uint32_t sign = (h & 0x8000u) << 16u;
        uint32_t       exp  = (h >> 10u) & 0x1Fu;
        uint32_t       man  = h & 0x3FFu;
        uint32_t       f    = 0u;
        if (exp == 0u) {
            if (man == 0u) {
                f = sign;
            } else {
                exp = 127u - 14u;
                while ((man & 0x400u) == 0u) { man <<= 1u; --exp; }
                man &= 0x3FFu;
                f = sign | (exp << 23u) | (man << 13u);
            }
        } else if (exp == 31u) {
            f = sign | 0x7F800000u | (man << 13u);
        } else {
            f = sign | ((exp + 112u) << 23u) | (man << 13u);
        }
        std::memcpy(dst + i, &f, sizeof(float));
    }
}

inline uint16_t f32_to_bf16_rne_scalar(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_to_f32_scalar(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline void fp32_to_bf16_rne_neon(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const uint32x4_t v_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t v_one  = vdupq_n_u32(1u);
    for (; i + 16u <= n; i += 16u) {
        uint32x4_t u0 = vreinterpretq_u32_f32(vld1q_f32(src + i +  0u));
        uint32x4_t u1 = vreinterpretq_u32_f32(vld1q_f32(src + i +  4u));
        uint32x4_t u2 = vreinterpretq_u32_f32(vld1q_f32(src + i +  8u));
        uint32x4_t u3 = vreinterpretq_u32_f32(vld1q_f32(src + i + 12u));
        u0 = vaddq_u32(u0, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u0, 16), v_one)));
        u1 = vaddq_u32(u1, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u1, 16), v_one)));
        u2 = vaddq_u32(u2, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u2, 16), v_one)));
        u3 = vaddq_u32(u3, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u3, 16), v_one)));
        vst1_u16(dst + i +  0u, vshrn_n_u32(u0, 16));
        vst1_u16(dst + i +  4u, vshrn_n_u32(u1, 16));
        vst1_u16(dst + i +  8u, vshrn_n_u32(u2, 16));
        vst1_u16(dst + i + 12u, vshrn_n_u32(u3, 16));
    }
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t u0 = vreinterpretq_u32_f32(vld1q_f32(src + i));
        u0 = vaddq_u32(u0, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u0, 16), v_one)));
        vst1_u16(dst + i, vshrn_n_u32(u0, 16));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_bf16_rne_scalar(src[i]);
}

inline void stream_copy_f32_neon(float *dst, const float *src, size_t n) {
    if (dst == src || n == 0u) return;
#if defined(__ARM_NEON) || defined(__aarch64__)
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        if (i + 64u < n) __builtin_prefetch(src + i + 64u, 0, 0);
        const float32x4_t v0 = vld1q_f32(src + i + 0u);
        const float32x4_t v1 = vld1q_f32(src + i + 4u);
        const float32x4_t v2 = vld1q_f32(src + i + 8u);
        const float32x4_t v3 = vld1q_f32(src + i + 12u);
        vst1q_f32(dst + i + 0u,  v0);
        vst1q_f32(dst + i + 4u,  v1);
        vst1q_f32(dst + i + 8u,  v2);
        vst1q_f32(dst + i + 12u, v3);
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vld1q_f32(src + i));
    }
    for (; i < n; ++i) dst[i] = src[i];
#else
    std::memcpy(dst, src, n * sizeof(float));
#endif
}

inline void gemv_nt_4row_f32_neon(const float *x, const float *w, const float *b,
                                  float *y, uint32_t N, uint32_t K) {

    static constexpr uint32_t kBlockK = 64u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    if ((K & 7u) == 0u) {
        uint32_t n = 0u;
        for (; n + 4u <= N; n += 4u) {
            const float *w0 = w + static_cast<size_t>(n + 0u) * K;
            const float *w1 = w + static_cast<size_t>(n + 1u) * K;
            const float *w2 = w + static_cast<size_t>(n + 2u) * K;
            const float *w3 = w + static_cast<size_t>(n + 3u) * K;
            if (n + 8u <= N) {
                __builtin_prefetch(w0 + 4u * K, 0, 0);
                __builtin_prefetch(w1 + 4u * K, 0, 0);
            }
            float64x2_t t0 = vdupq_n_f64(0.0), t1 = vdupq_n_f64(0.0);
            float64x2_t t2 = vdupq_n_f64(0.0), t3 = vdupq_n_f64(0.0);
            for (uint32_t kb = 0u; kb < K; kb += kBlockK) {
                const uint32_t ke = std::min<uint32_t>(kb + kBlockK, K);
                float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
                float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
                float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
                for (uint32_t k = kb; k < ke; k += 8u) {
                    const float32x4_t vx0 = vld1q_f32(x + k + 0u);
                    const float32x4_t vx1 = vld1q_f32(x + k + 4u);
                    a0 = vfmaq_f32(a0, vx0, vld1q_f32(w0 + k + 0u));
                    b0 = vfmaq_f32(b0, vx1, vld1q_f32(w0 + k + 4u));
                    a1 = vfmaq_f32(a1, vx0, vld1q_f32(w1 + k + 0u));
                    b1 = vfmaq_f32(b1, vx1, vld1q_f32(w1 + k + 4u));
                    a2 = vfmaq_f32(a2, vx0, vld1q_f32(w2 + k + 0u));
                    b2 = vfmaq_f32(b2, vx1, vld1q_f32(w2 + k + 4u));
                    a3 = vfmaq_f32(a3, vx0, vld1q_f32(w3 + k + 0u));
                    b3 = vfmaq_f32(b3, vx1, vld1q_f32(w3 + k + 4u));
                }
                const float32x4_t s0 = vaddq_f32(a0, b0);
                const float32x4_t s1 = vaddq_f32(a1, b1);
                const float32x4_t s2 = vaddq_f32(a2, b2);
                const float32x4_t s3 = vaddq_f32(a3, b3);
                t0 = vaddq_f64(t0, vaddq_f64(vcvt_f64_f32(vget_low_f32(s0)), vcvt_high_f64_f32(s0)));
                t1 = vaddq_f64(t1, vaddq_f64(vcvt_f64_f32(vget_low_f32(s1)), vcvt_high_f64_f32(s1)));
                t2 = vaddq_f64(t2, vaddq_f64(vcvt_f64_f32(vget_low_f32(s2)), vcvt_high_f64_f32(s2)));
                t3 = vaddq_f64(t3, vaddq_f64(vcvt_f64_f32(vget_low_f32(s3)), vcvt_high_f64_f32(s3)));
            }
            const float64x2_t p01 = vpaddq_f64(t0, t1);
            const float64x2_t p23 = vpaddq_f64(t2, t3);
            const float32x4_t sum = vcvt_high_f32_f64(vcvt_f32_f64(p01), p23);
            const float32x4_t vb  = b ? vld1q_f32(b + n) : vdupq_n_f32(0.0f);
            vst1q_f32(y + n, vaddq_f32(vb, sum));
        }
        for (; n < N; ++n) {
            const float *wn = w + static_cast<size_t>(n) * K;
            float64x2_t t = vdupq_n_f64(0.0);
            for (uint32_t kb = 0u; kb < K; kb += kBlockK) {
                const uint32_t ke = std::min<uint32_t>(kb + kBlockK, K);
                float32x4_t a = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f);
                for (uint32_t k = kb; k < ke; k += 8u) {
                    a  = vfmaq_f32(a,  vld1q_f32(x + k + 0u), vld1q_f32(wn + k + 0u));
                    a2 = vfmaq_f32(a2, vld1q_f32(x + k + 4u), vld1q_f32(wn + k + 4u));
                }
                const float32x4_t s = vaddq_f32(a, a2);
                t = vaddq_f64(t, vaddq_f64(vcvt_f64_f32(vget_low_f32(s)), vcvt_high_f64_f32(s)));
            }
            y[n] = static_cast<float>((b ? static_cast<double>(b[n]) : 0.0) + vaddvq_f64(t));
        }
        return;
    }
#endif

    for (uint32_t n = 0u; n < N; ++n) {
        const float *wn = w + static_cast<size_t>(n) * K;
        double t[4] = {0.0, 0.0, 0.0, 0.0};
        for (uint32_t kb = 0u; kb < K; kb += kBlockK) {
            const uint32_t ke = std::min<uint32_t>(kb + kBlockK, K);
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t k = kb;
            for (; k + 8u <= ke; k += 8u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    a[j] = fast_fma_f32(x[k + j],      wn[k + j],      a[j]);
                    c[j] = fast_fma_f32(x[k + 4u + j], wn[k + 4u + j], c[j]);
                }
            }
            for (; k < ke; ++k) a[k & 3u] = fast_fma_f32(x[k], wn[k], a[k & 3u]);
            for (uint32_t j = 0u; j < 4u; ++j) t[j] += static_cast<double>(a[j] + c[j]);
        }
        const double sum = (t[0] + t[1]) + (t[2] + t[3]);
        y[n] = static_cast<float>((b ? static_cast<double>(b[n]) : 0.0) + sum);
    }
}

inline void linear_nt_4x4_f32_neon(const float *x, const float *w, const float *b, float *y,
                                   uint32_t r0, uint32_t r1, uint32_t N, uint32_t K) {
    if (r1 <= r0) return;
    if (r1 - r0 == 1u) {
        gemv_nt_4row_f32_neon(x + static_cast<size_t>(r0) * K, w, b,
                              y + static_cast<size_t>(r0) * N, N, K);
        return;
    }
#if defined(__ARM_NEON) || defined(__aarch64__)
    static constexpr uint32_t kBlockK = 64u;
    if ((K & 3u) == 0u) {
        uint32_t r = r0;
        for (; r + 4u <= r1; r += 4u) {
            const float *x0 = x + static_cast<size_t>(r + 0u) * K;
            const float *x1 = x + static_cast<size_t>(r + 1u) * K;
            const float *x2 = x + static_cast<size_t>(r + 2u) * K;
            const float *x3 = x + static_cast<size_t>(r + 3u) * K;
            float *y0 = y + static_cast<size_t>(r + 0u) * N;
            float *y1 = y + static_cast<size_t>(r + 1u) * N;
            float *y2 = y + static_cast<size_t>(r + 2u) * N;
            float *y3 = y + static_cast<size_t>(r + 3u) * N;

            uint32_t n = 0u;
            for (; n + 4u <= N; n += 4u) {
                const float *w0 = w + static_cast<size_t>(n + 0u) * K;
                const float *w1 = w + static_cast<size_t>(n + 1u) * K;
                const float *w2 = w + static_cast<size_t>(n + 2u) * K;
                const float *w3 = w + static_cast<size_t>(n + 3u) * K;
                float64x2_t t00 = vdupq_n_f64(0.0), t01 = vdupq_n_f64(0.0), t02 = vdupq_n_f64(0.0), t03 = vdupq_n_f64(0.0);
                float64x2_t t10 = vdupq_n_f64(0.0), t11 = vdupq_n_f64(0.0), t12 = vdupq_n_f64(0.0), t13 = vdupq_n_f64(0.0);
                float64x2_t t20 = vdupq_n_f64(0.0), t21 = vdupq_n_f64(0.0), t22 = vdupq_n_f64(0.0), t23 = vdupq_n_f64(0.0);
                float64x2_t t30 = vdupq_n_f64(0.0), t31 = vdupq_n_f64(0.0), t32 = vdupq_n_f64(0.0), t33 = vdupq_n_f64(0.0);
                for (uint32_t kb = 0u; kb < K; kb += kBlockK) {
                    const uint32_t ke = std::min<uint32_t>(kb + kBlockK, K);
                    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                    for (uint32_t k = kb; k < ke; k += 4u) {
                        const float32x4_t vx0 = vld1q_f32(x0 + k);
                        const float32x4_t vx1 = vld1q_f32(x1 + k);
                        const float32x4_t vx2 = vld1q_f32(x2 + k);
                        const float32x4_t vx3 = vld1q_f32(x3 + k);
                        const float32x4_t vw0 = vld1q_f32(w0 + k);
                        const float32x4_t vw1 = vld1q_f32(w1 + k);
                        const float32x4_t vw2 = vld1q_f32(w2 + k);
                        const float32x4_t vw3 = vld1q_f32(w3 + k);
                        c00 = vfmaq_f32(c00, vx0, vw0); c01 = vfmaq_f32(c01, vx0, vw1); c02 = vfmaq_f32(c02, vx0, vw2); c03 = vfmaq_f32(c03, vx0, vw3);
                        c10 = vfmaq_f32(c10, vx1, vw0); c11 = vfmaq_f32(c11, vx1, vw1); c12 = vfmaq_f32(c12, vx1, vw2); c13 = vfmaq_f32(c13, vx1, vw3);
                        c20 = vfmaq_f32(c20, vx2, vw0); c21 = vfmaq_f32(c21, vx2, vw1); c22 = vfmaq_f32(c22, vx2, vw2); c23 = vfmaq_f32(c23, vx2, vw3);
                        c30 = vfmaq_f32(c30, vx3, vw0); c31 = vfmaq_f32(c31, vx3, vw1); c32 = vfmaq_f32(c32, vx3, vw2); c33 = vfmaq_f32(c33, vx3, vw3);
                    }
                    auto acc64 = [](float64x2_t t, float32x4_t c) {
                        return vaddq_f64(t, vaddq_f64(vcvt_f64_f32(vget_low_f32(c)), vcvt_high_f64_f32(c)));
                    };
                    t00 = acc64(t00, c00); t01 = acc64(t01, c01); t02 = acc64(t02, c02); t03 = acc64(t03, c03);
                    t10 = acc64(t10, c10); t11 = acc64(t11, c11); t12 = acc64(t12, c12); t13 = acc64(t13, c13);
                    t20 = acc64(t20, c20); t21 = acc64(t21, c21); t22 = acc64(t22, c22); t23 = acc64(t23, c23);
                    t30 = acc64(t30, c30); t31 = acc64(t31, c31); t32 = acc64(t32, c32); t33 = acc64(t33, c33);
                }
                const float32x4_t vb = b ? vld1q_f32(b + n) : vdupq_n_f32(0.0f);
                auto pack4 = [](float64x2_t a, float64x2_t b2, float64x2_t c, float64x2_t d) {
                    return vcvt_high_f32_f64(vcvt_f32_f64(vpaddq_f64(a, b2)), vpaddq_f64(c, d));
                };
                vst1q_f32(y0 + n, vaddq_f32(vb, pack4(t00, t01, t02, t03)));
                vst1q_f32(y1 + n, vaddq_f32(vb, pack4(t10, t11, t12, t13)));
                vst1q_f32(y2 + n, vaddq_f32(vb, pack4(t20, t21, t22, t23)));
                vst1q_f32(y3 + n, vaddq_f32(vb, pack4(t30, t31, t32, t33)));
            }
            for (; n < N; ++n) {
                const float *wn = w + static_cast<size_t>(n) * K;
                float64x2_t t0 = vdupq_n_f64(0.0), t1 = vdupq_n_f64(0.0), t2 = vdupq_n_f64(0.0), t3 = vdupq_n_f64(0.0);
                for (uint32_t kb = 0u; kb < K; kb += kBlockK) {
                    const uint32_t ke = std::min<uint32_t>(kb + kBlockK, K);
                    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
                    for (uint32_t k = kb; k < ke; k += 4u) {
                        const float32x4_t vw = vld1q_f32(wn + k);
                        c0 = vfmaq_f32(c0, vld1q_f32(x0 + k), vw);
                        c1 = vfmaq_f32(c1, vld1q_f32(x1 + k), vw);
                        c2 = vfmaq_f32(c2, vld1q_f32(x2 + k), vw);
                        c3 = vfmaq_f32(c3, vld1q_f32(x3 + k), vw);
                    }
                    t0 = vaddq_f64(t0, vaddq_f64(vcvt_f64_f32(vget_low_f32(c0)), vcvt_high_f64_f32(c0)));
                    t1 = vaddq_f64(t1, vaddq_f64(vcvt_f64_f32(vget_low_f32(c1)), vcvt_high_f64_f32(c1)));
                    t2 = vaddq_f64(t2, vaddq_f64(vcvt_f64_f32(vget_low_f32(c2)), vcvt_high_f64_f32(c2)));
                    t3 = vaddq_f64(t3, vaddq_f64(vcvt_f64_f32(vget_low_f32(c3)), vcvt_high_f64_f32(c3)));
                }
                const double bv = b ? static_cast<double>(b[n]) : 0.0;
                y0[n] = static_cast<float>(bv + vaddvq_f64(t0)); y1[n] = static_cast<float>(bv + vaddvq_f64(t1));
                y2[n] = static_cast<float>(bv + vaddvq_f64(t2)); y3[n] = static_cast<float>(bv + vaddvq_f64(t3));
            }
        }
        for (; r < r1; ++r) {
            gemv_nt_4row_f32_neon(x + static_cast<size_t>(r) * K, w, b,
                                  y + static_cast<size_t>(r) * N, N, K);
        }
        return;
    }
#endif
    for (uint32_t r = r0; r < r1; ++r) {
        gemv_nt_4row_f32_neon(x + static_cast<size_t>(r) * K, w, b,
                              y + static_cast<size_t>(r) * N, N, K);
    }
}

inline void rms_norm_row_f32_neon(const float *xr, const float *w, float *dr,
                                  uint32_t dim, float eps) {
    static constexpr uint32_t kBlk = 64u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    if ((dim & 15u) == 0u) {
        float64x2_t tot0 = vdupq_n_f64(0.0), tot1 = vdupq_n_f64(0.0);
        for (uint32_t cb = 0u; cb < dim; cb += kBlk) {
            const uint32_t ce = std::min<uint32_t>(cb + kBlk, dim);
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            for (uint32_t c = cb; c < ce; c += 16u) {
                const float32x4_t x0 = vld1q_f32(xr + c + 0u);
                const float32x4_t x1 = vld1q_f32(xr + c + 4u);
                const float32x4_t x2 = vld1q_f32(xr + c + 8u);
                const float32x4_t x3 = vld1q_f32(xr + c + 12u);
                s0 = vfmaq_f32(s0, x0, x0);
                s1 = vfmaq_f32(s1, x1, x1);
                s2 = vfmaq_f32(s2, x2, x2);
                s3 = vfmaq_f32(s3, x3, x3);
            }
            const float32x4_t bs = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            tot0 = vaddq_f64(tot0, vcvt_f64_f32(vget_low_f32(bs)));
            tot1 = vaddq_f64(tot1, vcvt_high_f64_f32(bs));
        }
        const double sum_sq = vaddvq_f64(vaddq_f64(tot0, tot1));
        const float32x4_t vinv = vdupq_n_f32(
            static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps))));
        for (uint32_t c = 0u; c < dim; c += 16u) {
            vst1q_f32(dr + c + 0u,  vmulq_f32(vmulq_f32(vld1q_f32(xr + c + 0u),  vinv), vld1q_f32(w + c + 0u)));
            vst1q_f32(dr + c + 4u,  vmulq_f32(vmulq_f32(vld1q_f32(xr + c + 4u),  vinv), vld1q_f32(w + c + 4u)));
            vst1q_f32(dr + c + 8u,  vmulq_f32(vmulq_f32(vld1q_f32(xr + c + 8u),  vinv), vld1q_f32(w + c + 8u)));
            vst1q_f32(dr + c + 12u, vmulq_f32(vmulq_f32(vld1q_f32(xr + c + 12u), vinv), vld1q_f32(w + c + 12u)));
        }
        return;
    }
#endif
    double tot = 0.0;
    for (uint32_t cb = 0u; cb < dim; cb += kBlk) {
        const uint32_t ce = std::min<uint32_t>(cb + kBlk, dim);
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t c = cb;
        for (; c + 4u <= ce; c += 4u) {
            for (uint32_t j = 0u; j < 4u; ++j) s[j] = fast_fma_f32(xr[c + j], xr[c + j], s[j]);
        }
        for (; c < ce; ++c) s[c & 3u] = fast_fma_f32(xr[c], xr[c], s[c & 3u]);
        tot += static_cast<double>(s[0]) + static_cast<double>(s[1]) +
               static_cast<double>(s[2]) + static_cast<double>(s[3]);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(tot / static_cast<double>(dim) + static_cast<double>(eps)));
    for (uint32_t i = 0u; i < dim; ++i) dr[i] = (xr[i] * inv) * w[i];
}

inline void layer_norm_no_affine_mod_row_neon(const float *xr, const float *scale, float *dr,
                                              uint32_t dim, float eps) {
    static constexpr uint32_t kBlk = 64u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    if ((dim & 15u) == 0u) {
        float64x2_t ms0 = vdupq_n_f64(0.0), ms1 = vdupq_n_f64(0.0);
        for (uint32_t cb = 0u; cb < dim; cb += kBlk) {
            const uint32_t ce = std::min<uint32_t>(cb + kBlk, dim);
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            for (uint32_t c = cb; c < ce; c += 16u) {
                s0 = vaddq_f32(s0, vld1q_f32(xr + c + 0u));
                s1 = vaddq_f32(s1, vld1q_f32(xr + c + 4u));
                s2 = vaddq_f32(s2, vld1q_f32(xr + c + 8u));
                s3 = vaddq_f32(s3, vld1q_f32(xr + c + 12u));
            }
            const float32x4_t bs = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            ms0 = vaddq_f64(ms0, vcvt_f64_f32(vget_low_f32(bs)));
            ms1 = vaddq_f64(ms1, vcvt_high_f64_f32(bs));
        }
        const float mean = static_cast<float>(vaddvq_f64(vaddq_f64(ms0, ms1)) / static_cast<double>(dim));
        const float32x4_t vm = vdupq_n_f32(mean);

        float64x2_t vs0 = vdupq_n_f64(0.0), vs1 = vdupq_n_f64(0.0);
        for (uint32_t cb = 0u; cb < dim; cb += kBlk) {
            const uint32_t ce = std::min<uint32_t>(cb + kBlk, dim);
            float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
            float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
            for (uint32_t c = cb; c < ce; c += 16u) {
                const float32x4_t d0 = vsubq_f32(vld1q_f32(xr + c + 0u),  vm);
                const float32x4_t d1 = vsubq_f32(vld1q_f32(xr + c + 4u),  vm);
                const float32x4_t d2 = vsubq_f32(vld1q_f32(xr + c + 8u),  vm);
                const float32x4_t d3 = vsubq_f32(vld1q_f32(xr + c + 12u), vm);
                v0 = vfmaq_f32(v0, d0, d0);
                v1 = vfmaq_f32(v1, d1, d1);
                v2 = vfmaq_f32(v2, d2, d2);
                v3 = vfmaq_f32(v3, d3, d3);
            }
            const float32x4_t bv = vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3));
            vs0 = vaddq_f64(vs0, vcvt_f64_f32(vget_low_f32(bv)));
            vs1 = vaddq_f64(vs1, vcvt_high_f64_f32(bv));
        }
        const double var = vaddvq_f64(vaddq_f64(vs0, vs1)) / static_cast<double>(dim);
        const float32x4_t vinv = vdupq_n_f32(static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps))));
        for (uint32_t c = 0u; c < dim; c += 16u) {
            const float32x4_t d0 = vsubq_f32(vld1q_f32(xr + c + 0u),  vm);
            const float32x4_t d1 = vsubq_f32(vld1q_f32(xr + c + 4u),  vm);
            const float32x4_t d2 = vsubq_f32(vld1q_f32(xr + c + 8u),  vm);
            const float32x4_t d3 = vsubq_f32(vld1q_f32(xr + c + 12u), vm);
            vst1q_f32(dr + c + 0u,  vmulq_f32(d0, vfmaq_f32(vinv, vinv, vld1q_f32(scale + c + 0u))));
            vst1q_f32(dr + c + 4u,  vmulq_f32(d1, vfmaq_f32(vinv, vinv, vld1q_f32(scale + c + 4u))));
            vst1q_f32(dr + c + 8u,  vmulq_f32(d2, vfmaq_f32(vinv, vinv, vld1q_f32(scale + c + 8u))));
            vst1q_f32(dr + c + 12u, vmulq_f32(d3, vfmaq_f32(vinv, vinv, vld1q_f32(scale + c + 12u))));
        }
        return;
    }
#endif
    double mtot = 0.0;
    for (uint32_t cb = 0u; cb < dim; cb += kBlk) {
        const uint32_t ce = std::min<uint32_t>(cb + kBlk, dim);
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t c = cb;
        for (; c + 4u <= ce; c += 4u) {
            for (uint32_t j = 0u; j < 4u; ++j) s[j] += xr[c + j];
        }
        for (; c < ce; ++c) s[c & 3u] += xr[c];
        mtot += static_cast<double>(s[0]) + static_cast<double>(s[1]) +
                static_cast<double>(s[2]) + static_cast<double>(s[3]);
    }
    const float mean = static_cast<float>(mtot / static_cast<double>(dim));

    double vtot = 0.0;
    for (uint32_t cb = 0u; cb < dim; cb += kBlk) {
        const uint32_t ce = std::min<uint32_t>(cb + kBlk, dim);
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t c = cb;
        for (; c + 4u <= ce; c += 4u) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float d = xr[c + j] - mean;
                s[j] = fast_fma_f32(d, d, s[j]);
            }
        }
        for (; c < ce; ++c) {
            const float d = xr[c] - mean;
            s[c & 3u] = fast_fma_f32(d, d, s[c & 3u]);
        }
        vtot += static_cast<double>(s[0]) + static_cast<double>(s[1]) +
                static_cast<double>(s[2]) + static_cast<double>(s[3]);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(vtot / static_cast<double>(dim) + static_cast<double>(eps)));
    for (uint32_t i = 0u; i < dim; ++i) {
        dr[i] = (xr[i] - mean) * fast_fma_f32(inv, scale[i], inv);
    }
}

inline void layer_norm_no_affine_mod_row_bf16_neon(const uint16_t *xr_bf16, const float *scale, float *dr,
                                                   uint32_t dim, float eps) {
    static constexpr uint32_t kBlk = 64u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    if ((dim & 15u) == 0u) {
        auto ld_bf16_f32 = [](const uint16_t *p) -> float32x4_t {
            return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(p)), 16));
        };
        float64x2_t ms0 = vdupq_n_f64(0.0), ms1 = vdupq_n_f64(0.0);
        for (uint32_t cb = 0u; cb < dim; cb += kBlk) {
            const uint32_t ce = std::min<uint32_t>(cb + kBlk, dim);
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            for (uint32_t c = cb; c < ce; c += 16u) {
                s0 = vaddq_f32(s0, ld_bf16_f32(xr_bf16 + c + 0u));
                s1 = vaddq_f32(s1, ld_bf16_f32(xr_bf16 + c + 4u));
                s2 = vaddq_f32(s2, ld_bf16_f32(xr_bf16 + c + 8u));
                s3 = vaddq_f32(s3, ld_bf16_f32(xr_bf16 + c + 12u));
            }
            const float32x4_t bs = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            ms0 = vaddq_f64(ms0, vcvt_f64_f32(vget_low_f32(bs)));
            ms1 = vaddq_f64(ms1, vcvt_high_f64_f32(bs));
        }
        const float mean = static_cast<float>(vaddvq_f64(vaddq_f64(ms0, ms1)) / static_cast<double>(dim));
        const float32x4_t vm = vdupq_n_f32(mean);

        float64x2_t vs0 = vdupq_n_f64(0.0), vs1 = vdupq_n_f64(0.0);
        for (uint32_t cb = 0u; cb < dim; cb += kBlk) {
            const uint32_t ce = std::min<uint32_t>(cb + kBlk, dim);
            float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
            float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
            for (uint32_t c = cb; c < ce; c += 16u) {
                const float32x4_t d0 = vsubq_f32(ld_bf16_f32(xr_bf16 + c + 0u),  vm);
                const float32x4_t d1 = vsubq_f32(ld_bf16_f32(xr_bf16 + c + 4u),  vm);
                const float32x4_t d2 = vsubq_f32(ld_bf16_f32(xr_bf16 + c + 8u),  vm);
                const float32x4_t d3 = vsubq_f32(ld_bf16_f32(xr_bf16 + c + 12u), vm);
                v0 = vfmaq_f32(v0, d0, d0);
                v1 = vfmaq_f32(v1, d1, d1);
                v2 = vfmaq_f32(v2, d2, d2);
                v3 = vfmaq_f32(v3, d3, d3);
            }
            const float32x4_t bv = vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3));
            vs0 = vaddq_f64(vs0, vcvt_f64_f32(vget_low_f32(bv)));
            vs1 = vaddq_f64(vs1, vcvt_high_f64_f32(bv));
        }
        const double var = vaddvq_f64(vaddq_f64(vs0, vs1)) / static_cast<double>(dim);
        const float32x4_t vinv = vdupq_n_f32(static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps))));
        for (uint32_t c = 0u; c < dim; c += 16u) {
            const float32x4_t d0 = vsubq_f32(ld_bf16_f32(xr_bf16 + c + 0u),  vm);
            const float32x4_t d1 = vsubq_f32(ld_bf16_f32(xr_bf16 + c + 4u),  vm);
            const float32x4_t d2 = vsubq_f32(ld_bf16_f32(xr_bf16 + c + 8u),  vm);
            const float32x4_t d3 = vsubq_f32(ld_bf16_f32(xr_bf16 + c + 12u), vm);
            vst1q_f32(dr + c + 0u,  vmulq_f32(d0, vfmaq_f32(vinv, vinv, vld1q_f32(scale + c + 0u))));
            vst1q_f32(dr + c + 4u,  vmulq_f32(d1, vfmaq_f32(vinv, vinv, vld1q_f32(scale + c + 4u))));
            vst1q_f32(dr + c + 8u,  vmulq_f32(d2, vfmaq_f32(vinv, vinv, vld1q_f32(scale + c + 8u))));
            vst1q_f32(dr + c + 12u, vmulq_f32(d3, vfmaq_f32(vinv, vinv, vld1q_f32(scale + c + 12u))));
        }
        return;
    }
#endif
    double mtot = 0.0;
    for (uint32_t cb = 0u; cb < dim; cb += kBlk) {
        const uint32_t ce = std::min<uint32_t>(cb + kBlk, dim);
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t c = cb;
        for (; c + 4u <= ce; c += 4u) {
            for (uint32_t j = 0u; j < 4u; ++j) s[j] += bf16_to_f32_scalar(xr_bf16[c + j]);
        }
        for (; c < ce; ++c) s[c & 3u] += bf16_to_f32_scalar(xr_bf16[c]);
        mtot += static_cast<double>(s[0]) + static_cast<double>(s[1]) +
                static_cast<double>(s[2]) + static_cast<double>(s[3]);
    }
    const float mean = static_cast<float>(mtot / static_cast<double>(dim));

    double vtot = 0.0;
    for (uint32_t cb = 0u; cb < dim; cb += kBlk) {
        const uint32_t ce = std::min<uint32_t>(cb + kBlk, dim);
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t c = cb;
        for (; c + 4u <= ce; c += 4u) {
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float d = bf16_to_f32_scalar(xr_bf16[c + j]) - mean;
                s[j] = fast_fma_f32(d, d, s[j]);
            }
        }
        for (; c < ce; ++c) {
            const float d = bf16_to_f32_scalar(xr_bf16[c]) - mean;
            s[c & 3u] = fast_fma_f32(d, d, s[c & 3u]);
        }
        vtot += static_cast<double>(s[0]) + static_cast<double>(s[1]) +
                static_cast<double>(s[2]) + static_cast<double>(s[3]);
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(vtot / static_cast<double>(dim) + static_cast<double>(eps)));
    for (uint32_t i = 0u; i < dim; ++i) {
        dr[i] = (bf16_to_f32_scalar(xr_bf16[i]) - mean) * fast_fma_f32(inv, scale[i], inv);
    }
}

inline void adaln_block_slice_fused_f32_neon(const float *W, const float *bias, const float *t_emb,
                                             const float *an1, const float *an2,
                                             const float *fn1, const float *fn2,
                                             float *eff_base, uint32_t dim, uint32_t in_dim,
                                             uint32_t c0, uint32_t c1, bool only_an1) {
    auto run_vec = [&](uint32_t slot_idx, const float *nw, bool use_tanh) {
        const float *Ws = W + static_cast<size_t>(slot_idx * dim + c0) * in_dim;
        const float *bs = bias + static_cast<size_t>(slot_idx * dim + c0);
        const float *ns = nw + c0;
        float       *ds = eff_base + static_cast<size_t>(slot_idx * dim + c0);
        const uint32_t n = c1 - c0;

#if defined(__ARM_NEON) || defined(__aarch64__)
        if ((in_dim & 7u) == 0u) {
            uint32_t i = 0u;
            const float32x4_t vone = vdupq_n_f32(1.0f);
            for (; i + 4u <= n; i += 4u) {
                const float *w0 = Ws + static_cast<size_t>(i + 0u) * in_dim;
                const float *w1 = Ws + static_cast<size_t>(i + 1u) * in_dim;
                const float *w2 = Ws + static_cast<size_t>(i + 2u) * in_dim;
                const float *w3 = Ws + static_cast<size_t>(i + 3u) * in_dim;
                if (i + 8u <= n) {
                    __builtin_prefetch(w0 + 4u * in_dim, 0, 0);
                    __builtin_prefetch(w1 + 4u * in_dim, 0, 0);
                }
                float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
                float32x4_t a1 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), b2 = vdupq_n_f32(0.0f);
                float32x4_t a3 = vdupq_n_f32(0.0f), b3 = vdupq_n_f32(0.0f);
                for (uint32_t k = 0u; k < in_dim; k += 8u) {
                    const float32x4_t vt0 = vld1q_f32(t_emb + k + 0u);
                    const float32x4_t vt1 = vld1q_f32(t_emb + k + 4u);
                    a0 = vfmaq_f32(a0, vt0, vld1q_f32(w0 + k + 0u));
                    b0 = vfmaq_f32(b0, vt1, vld1q_f32(w0 + k + 4u));
                    a1 = vfmaq_f32(a1, vt0, vld1q_f32(w1 + k + 0u));
                    b1 = vfmaq_f32(b1, vt1, vld1q_f32(w1 + k + 4u));
                    a2 = vfmaq_f32(a2, vt0, vld1q_f32(w2 + k + 0u));
                    b2 = vfmaq_f32(b2, vt1, vld1q_f32(w2 + k + 4u));
                    a3 = vfmaq_f32(a3, vt0, vld1q_f32(w3 + k + 0u));
                    b3 = vfmaq_f32(b3, vt1, vld1q_f32(w3 + k + 4u));
                }
                const float32x4_t s0 = vaddq_f32(a0, b0);
                const float32x4_t s1 = vaddq_f32(a1, b1);
                const float32x4_t s2 = vaddq_f32(a2, b2);
                const float32x4_t s3 = vaddq_f32(a3, b3);
                const float32x4_t raw = vaddq_f32(vld1q_f32(bs + i), vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3)));
                const float32x4_t mod = use_tanh ? tanh_f32x4_neon(raw) : vaddq_f32(vone, raw);
                vst1q_f32(ds + i, vmulq_f32(vld1q_f32(ns + i), mod));
            }
            for (; i < n; ++i) {
                const float *wi = Ws + static_cast<size_t>(i) * in_dim;
                float32x4_t a0 = vdupq_n_f32(0.0f), b0 = vdupq_n_f32(0.0f);
                for (uint32_t k = 0u; k < in_dim; k += 8u) {
                    a0 = vfmaq_f32(a0, vld1q_f32(t_emb + k + 0u), vld1q_f32(wi + k + 0u));
                    b0 = vfmaq_f32(b0, vld1q_f32(t_emb + k + 4u), vld1q_f32(wi + k + 4u));
                }
                const float raw = bs[i] + vaddvq_f32(vaddq_f32(a0, b0));
                ds[i] = ns[i] * (use_tanh ? fast_tanh_f32_lane(raw) : (1.0f + raw));
            }
            return;
        }
#endif
        for (uint32_t i = 0u; i < n; ++i) {
            const float *wi = Ws + static_cast<size_t>(i) * in_dim;
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t k = 0u;
            for (; k + 8u <= in_dim; k += 8u) {
                for (uint32_t j = 0u; j < 4u; ++j) {
                    a[j] = fast_fma_f32(t_emb[k + j],      wi[k + j],      a[j]);
                    b[j] = fast_fma_f32(t_emb[k + 4u + j], wi[k + 4u + j], b[j]);
                }
            }
            for (; k < in_dim; ++k) a[k & 3u] = fast_fma_f32(t_emb[k], wi[k], a[k & 3u]);
            const float raw = bs[i] + ((a[0] + b[0]) + (a[1] + b[1])) + ((a[2] + b[2]) + (a[3] + b[3]));
            ds[i] = ns[i] * (use_tanh ? fast_tanh_f32_lane(raw) : (1.0f + raw));
        }
    };

    run_vec(0u, an1, false);
    if (only_an1) return;
    run_vec(1u, an2, true);
    run_vec(2u, fn1, false);
    run_vec(3u, fn2, true);
}

inline void final_layer_adaln_silu_linear_neon(const float *t_emb, const float *ada_w,
                                               const float *ada_b, float *scale_out,
                                               uint32_t hidden_dim = 3840u, uint32_t in_dim = 256u) {
    alignas(64) float t_silu[256];
    silu_vec_f32_neon(t_emb, t_silu, in_dim);
    gemv_nt_4row_f32_neon(t_silu, ada_w, ada_b, scale_out, hidden_dim, in_dim);
}

inline void embed_x_rows_fused_neon(const float *latent_nchw, uint32_t h_lat, uint32_t w_lat,
                                    const float *x_w, const float *x_b,
                                    float *x_dst_ptr, uint32_t py0, uint32_t py1,
                                    uint32_t hidden_dim = 3840u) {
    static constexpr uint32_t kC = 16u;
    static constexpr uint32_t kPatchDim = 64u;
    const uint32_t w_len = w_lat / 2u;
    const size_t plane = static_cast<size_t>(h_lat) * w_lat;

    alignas(64) float p_tile[4u * kPatchDim];

    for (uint32_t py = py0; py < py1; ++py) {
        const uint32_t y0 = py * 2u;
        const uint32_t y1 = y0 + 1u;
        uint32_t px = 0u;
        while (px < w_len) {
            const uint32_t cnt = std::min<uint32_t>(4u, w_len - px);
            const uint32_t x0_base = px * 2u;

            if (cnt == 4u) {

                for (uint32_t c = 0u; c < kC; ++c) {
                    const float *r0 = latent_nchw + static_cast<size_t>(c) * plane + static_cast<size_t>(y0) * w_lat + x0_base;
                    const float *r1 = latent_nchw + static_cast<size_t>(c) * plane + static_cast<size_t>(y1) * w_lat + x0_base;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    const float32x4_t u0 = vld1q_f32(r0 + 0u);
                    const float32x4_t u1 = vld1q_f32(r0 + 4u);
                    const float32x4_t d0 = vld1q_f32(r1 + 0u);
                    const float32x4_t d1 = vld1q_f32(r1 + 4u);
                    p_tile[0u * kPatchDim + 0u * kC + c] = vgetq_lane_f32(u0, 0);
                    p_tile[0u * kPatchDim + 1u * kC + c] = vgetq_lane_f32(u0, 1);
                    p_tile[1u * kPatchDim + 0u * kC + c] = vgetq_lane_f32(u0, 2);
                    p_tile[1u * kPatchDim + 1u * kC + c] = vgetq_lane_f32(u0, 3);
                    p_tile[2u * kPatchDim + 0u * kC + c] = vgetq_lane_f32(u1, 0);
                    p_tile[2u * kPatchDim + 1u * kC + c] = vgetq_lane_f32(u1, 1);
                    p_tile[3u * kPatchDim + 0u * kC + c] = vgetq_lane_f32(u1, 2);
                    p_tile[3u * kPatchDim + 1u * kC + c] = vgetq_lane_f32(u1, 3);

                    p_tile[0u * kPatchDim + 2u * kC + c] = vgetq_lane_f32(d0, 0);
                    p_tile[0u * kPatchDim + 3u * kC + c] = vgetq_lane_f32(d0, 1);
                    p_tile[1u * kPatchDim + 2u * kC + c] = vgetq_lane_f32(d0, 2);
                    p_tile[1u * kPatchDim + 3u * kC + c] = vgetq_lane_f32(d0, 3);
                    p_tile[2u * kPatchDim + 2u * kC + c] = vgetq_lane_f32(d1, 0);
                    p_tile[2u * kPatchDim + 3u * kC + c] = vgetq_lane_f32(d1, 1);
                    p_tile[3u * kPatchDim + 2u * kC + c] = vgetq_lane_f32(d1, 2);
                    p_tile[3u * kPatchDim + 3u * kC + c] = vgetq_lane_f32(d1, 3);
#else
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        p_tile[k * kPatchDim + 0u * kC + c] = r0[2u * k + 0u];
                        p_tile[k * kPatchDim + 1u * kC + c] = r0[2u * k + 1u];
                        p_tile[k * kPatchDim + 2u * kC + c] = r1[2u * k + 0u];
                        p_tile[k * kPatchDim + 3u * kC + c] = r1[2u * k + 1u];
                    }
#endif
                }
            } else {
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t x0 = (px + k) * 2u;
                    for (uint32_t c = 0u; c < kC; ++c) {
                        const float *r0 = latent_nchw + static_cast<size_t>(c) * plane + static_cast<size_t>(y0) * w_lat + x0;
                        const float *r1 = latent_nchw + static_cast<size_t>(c) * plane + static_cast<size_t>(y1) * w_lat + x0;
                        p_tile[k * kPatchDim + 0u * kC + c] = r0[0];
                        p_tile[k * kPatchDim + 1u * kC + c] = r0[1];
                        p_tile[k * kPatchDim + 2u * kC + c] = r1[0];
                        p_tile[k * kPatchDim + 3u * kC + c] = r1[1];
                    }
                }
            }

            float *dst_block = x_dst_ptr + static_cast<size_t>(py * w_len + px) * hidden_dim;
            linear_nt_4x4_f32_neon(p_tile, x_w, x_b, dst_block, 0u, cnt, hidden_dim, kPatchDim);
            px += cnt;
        }
    }
}

inline void embed_x_rows_fused_bf16_neon(const float *latent_nchw, uint32_t h_lat, uint32_t w_lat,
                                         const float *x_w, const float *x_b,
                                         uint16_t *x_dst_bf16, uint32_t py0, uint32_t py1,
                                         uint32_t hidden_dim = 3840u) {
    static constexpr uint32_t kC = 16u;
    static constexpr uint32_t kPatchDim = 64u;
    if (hidden_dim > 3840u) return;
    const uint32_t w_len = w_lat / 2u;
    const size_t plane = static_cast<size_t>(h_lat) * w_lat;

    alignas(64) float p_tile[4u * kPatchDim];
    alignas(64) float y_tile[4u * 3840u];

    for (uint32_t py = py0; py < py1; ++py) {
        const uint32_t y0 = py * 2u;
        const uint32_t y1 = y0 + 1u;
        uint32_t px = 0u;
        while (px < w_len) {
            const uint32_t cnt = std::min<uint32_t>(4u, w_len - px);
            const uint32_t x0_base = px * 2u;

            if (cnt == 4u) {
                for (uint32_t c = 0u; c < kC; ++c) {
                    const float *r0 = latent_nchw + static_cast<size_t>(c) * plane + static_cast<size_t>(y0) * w_lat + x0_base;
                    const float *r1 = latent_nchw + static_cast<size_t>(c) * plane + static_cast<size_t>(y1) * w_lat + x0_base;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    const float32x4_t u0 = vld1q_f32(r0 + 0u);
                    const float32x4_t u1 = vld1q_f32(r0 + 4u);
                    const float32x4_t d0 = vld1q_f32(r1 + 0u);
                    const float32x4_t d1 = vld1q_f32(r1 + 4u);
                    p_tile[0u * kPatchDim + 0u * kC + c] = vgetq_lane_f32(u0, 0);
                    p_tile[0u * kPatchDim + 1u * kC + c] = vgetq_lane_f32(u0, 1);
                    p_tile[1u * kPatchDim + 0u * kC + c] = vgetq_lane_f32(u0, 2);
                    p_tile[1u * kPatchDim + 1u * kC + c] = vgetq_lane_f32(u0, 3);
                    p_tile[2u * kPatchDim + 0u * kC + c] = vgetq_lane_f32(u1, 0);
                    p_tile[2u * kPatchDim + 1u * kC + c] = vgetq_lane_f32(u1, 1);
                    p_tile[3u * kPatchDim + 0u * kC + c] = vgetq_lane_f32(u1, 2);
                    p_tile[3u * kPatchDim + 1u * kC + c] = vgetq_lane_f32(u1, 3);

                    p_tile[0u * kPatchDim + 2u * kC + c] = vgetq_lane_f32(d0, 0);
                    p_tile[0u * kPatchDim + 3u * kC + c] = vgetq_lane_f32(d0, 1);
                    p_tile[1u * kPatchDim + 2u * kC + c] = vgetq_lane_f32(d0, 2);
                    p_tile[1u * kPatchDim + 3u * kC + c] = vgetq_lane_f32(d0, 3);
                    p_tile[2u * kPatchDim + 2u * kC + c] = vgetq_lane_f32(d1, 0);
                    p_tile[2u * kPatchDim + 3u * kC + c] = vgetq_lane_f32(d1, 1);
                    p_tile[3u * kPatchDim + 2u * kC + c] = vgetq_lane_f32(d1, 2);
                    p_tile[3u * kPatchDim + 3u * kC + c] = vgetq_lane_f32(d1, 3);
#else
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        p_tile[k * kPatchDim + 0u * kC + c] = r0[2u * k + 0u];
                        p_tile[k * kPatchDim + 1u * kC + c] = r0[2u * k + 1u];
                        p_tile[k * kPatchDim + 2u * kC + c] = r1[2u * k + 0u];
                        p_tile[k * kPatchDim + 3u * kC + c] = r1[2u * k + 1u];
                    }
#endif
                }
            } else {
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint32_t x0 = (px + k) * 2u;
                    for (uint32_t c = 0u; c < kC; ++c) {
                        const float *r0 = latent_nchw + static_cast<size_t>(c) * plane + static_cast<size_t>(y0) * w_lat + x0;
                        const float *r1 = latent_nchw + static_cast<size_t>(c) * plane + static_cast<size_t>(y1) * w_lat + x0;
                        p_tile[k * kPatchDim + 0u * kC + c] = r0[0];
                        p_tile[k * kPatchDim + 1u * kC + c] = r0[1];
                        p_tile[k * kPatchDim + 2u * kC + c] = r1[0];
                        p_tile[k * kPatchDim + 3u * kC + c] = r1[1];
                    }
                }
            }

            linear_nt_4x4_f32_neon(p_tile, x_w, x_b, y_tile, 0u, cnt, hidden_dim, kPatchDim);
            uint16_t *dst_block = x_dst_bf16 + static_cast<size_t>(py * w_len + px) * hidden_dim;
            fp32_to_bf16_rne_neon(y_tile, dst_block, static_cast<size_t>(cnt) * hidden_dim);
            px += cnt;
        }
    }
}

inline void final_layer_tile_range_neon(const float *x_img, uint32_t h_lat, uint32_t w_lat,
                                        const float *scale_3840, const float *lin_w, const float *lin_b,
                                        float *vel_nchw_out, uint32_t r0, uint32_t r1,
                                        uint32_t hidden_dim = 3840u) {
    static constexpr uint32_t kC = 16u;
    static constexpr uint32_t kPatchDim = 64u;
    const uint32_t w_len = w_lat / 2u;
    const size_t plane   = static_cast<size_t>(h_lat) * w_lat;

    alignas(64) float tile_mod[4u * 3840u];
    alignas(64) float tile_raw[4u * kPatchDim];
    if (hidden_dim > 3840u) return;

    uint32_t r = r0;
    while (r < r1) {
        const uint32_t py = r / w_len;
        const uint32_t px = r % w_len;

        const uint32_t row_rem = w_len - px;
        const uint32_t cnt = std::min<uint32_t>(4u, std::min<uint32_t>(r1 - r, row_rem));

        for (uint32_t k = 0u; k < cnt; ++k) {
            layer_norm_no_affine_mod_row_neon(
                x_img + static_cast<size_t>(r + k) * hidden_dim,
                scale_3840,
                tile_mod + static_cast<size_t>(k) * hidden_dim,
                hidden_dim, 1e-6f);
        }
        linear_nt_4x4_f32_neon(tile_mod, lin_w, lin_b, tile_raw, 0u, cnt, kPatchDim, hidden_dim);

        const uint32_t y0 = py * 2u;
        const uint32_t y1 = y0 + 1u;
        const uint32_t x0 = px * 2u;

        if (cnt == 4u) {

            for (uint32_t c = 0u; c < kC; ++c) {
                alignas(16) float buf0[8];
                alignas(16) float buf1[8];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const float *sp = tile_raw + static_cast<size_t>(k) * kPatchDim;
                    buf0[2u * k + 0u] = sp[0u * kC + c];
                    buf0[2u * k + 1u] = sp[1u * kC + c];
                    buf1[2u * k + 0u] = sp[2u * kC + c];
                    buf1[2u * k + 1u] = sp[3u * kC + c];
                }
                float *dst0 = vel_nchw_out + static_cast<size_t>(c) * plane + static_cast<size_t>(y0) * w_lat + x0;
                float *dst1 = vel_nchw_out + static_cast<size_t>(c) * plane + static_cast<size_t>(y1) * w_lat + x0;
#if defined(__ARM_NEON) || defined(__aarch64__)
                vst1q_f32(dst0 + 0u, vnegq_f32(vld1q_f32(buf0 + 0u)));
                vst1q_f32(dst0 + 4u, vnegq_f32(vld1q_f32(buf0 + 4u)));
                vst1q_f32(dst1 + 0u, vnegq_f32(vld1q_f32(buf1 + 0u)));
                vst1q_f32(dst1 + 4u, vnegq_f32(vld1q_f32(buf1 + 4u)));
#else
                for (uint32_t j = 0u; j < 8u; ++j) {
                    dst0[j] = -buf0[j];
                    dst1[j] = -buf1[j];
                }
#endif
            }
        } else {
            for (uint32_t k = 0u; k < cnt; ++k) {
                const uint32_t xx = (px + k) * 2u;
                const float *sp = tile_raw + static_cast<size_t>(k) * kPatchDim;
                for (uint32_t c = 0u; c < kC; ++c) {
                    float *dst0 = vel_nchw_out + static_cast<size_t>(c) * plane + static_cast<size_t>(y0) * w_lat + xx;
                    float *dst1 = vel_nchw_out + static_cast<size_t>(c) * plane + static_cast<size_t>(y1) * w_lat + xx;
                    dst0[0] = -sp[0u * kC + c];
                    dst0[1] = -sp[1u * kC + c];
                    dst1[0] = -sp[2u * kC + c];
                    dst1[1] = -sp[3u * kC + c];
                }
            }
        }
        r += cnt;
    }
}

inline void final_layer_tile_range_bf16_neon(const uint16_t *x_img_bf16, uint32_t h_lat, uint32_t w_lat,
                                             const float *scale_3840, const float *lin_w, const float *lin_b,
                                             float *vel_nchw_out, uint32_t r0, uint32_t r1,
                                             uint32_t hidden_dim = 3840u) {
    static constexpr uint32_t kC = 16u;
    static constexpr uint32_t kPatchDim = 64u;
    const uint32_t w_len = w_lat / 2u;
    const size_t plane   = static_cast<size_t>(h_lat) * w_lat;

    alignas(64) float tile_mod[4u * 3840u];
    alignas(64) float tile_raw[4u * kPatchDim];
    if (hidden_dim > 3840u) return;

    uint32_t r = r0;
    while (r < r1) {
        const uint32_t py = r / w_len;
        const uint32_t px = r % w_len;
        const uint32_t row_rem = w_len - px;
        const uint32_t cnt = std::min<uint32_t>(4u, std::min<uint32_t>(r1 - r, row_rem));

        for (uint32_t k = 0u; k < cnt; ++k) {
            layer_norm_no_affine_mod_row_bf16_neon(
                x_img_bf16 + static_cast<size_t>(r + k) * hidden_dim,
                scale_3840,
                tile_mod + static_cast<size_t>(k) * hidden_dim,
                hidden_dim, 1e-6f);
        }
        linear_nt_4x4_f32_neon(tile_mod, lin_w, lin_b, tile_raw, 0u, cnt, kPatchDim, hidden_dim);

        const uint32_t y0 = py * 2u;
        const uint32_t y1 = y0 + 1u;
        const uint32_t x0 = px * 2u;

        if (cnt == 4u) {
            for (uint32_t c = 0u; c < kC; ++c) {
                alignas(16) float buf0[8];
                alignas(16) float buf1[8];
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const float *sp = tile_raw + static_cast<size_t>(k) * kPatchDim;
                    buf0[2u * k + 0u] = sp[0u * kC + c];
                    buf0[2u * k + 1u] = sp[1u * kC + c];
                    buf1[2u * k + 0u] = sp[2u * kC + c];
                    buf1[2u * k + 1u] = sp[3u * kC + c];
                }
                float *dst0 = vel_nchw_out + static_cast<size_t>(c) * plane + static_cast<size_t>(y0) * w_lat + x0;
                float *dst1 = vel_nchw_out + static_cast<size_t>(c) * plane + static_cast<size_t>(y1) * w_lat + x0;
#if defined(__ARM_NEON) || defined(__aarch64__)
                vst1q_f32(dst0 + 0u, vnegq_f32(vld1q_f32(buf0 + 0u)));
                vst1q_f32(dst0 + 4u, vnegq_f32(vld1q_f32(buf0 + 4u)));
                vst1q_f32(dst1 + 0u, vnegq_f32(vld1q_f32(buf1 + 0u)));
                vst1q_f32(dst1 + 4u, vnegq_f32(vld1q_f32(buf1 + 4u)));
#else
                for (uint32_t j = 0u; j < 8u; ++j) {
                    dst0[j] = -buf0[j];
                    dst1[j] = -buf1[j];
                }
#endif
            }
        } else {
            for (uint32_t k = 0u; k < cnt; ++k) {
                const uint32_t xx = (px + k) * 2u;
                const float *sp = tile_raw + static_cast<size_t>(k) * kPatchDim;
                for (uint32_t c = 0u; c < kC; ++c) {
                    float *dst0 = vel_nchw_out + static_cast<size_t>(c) * plane + static_cast<size_t>(y0) * w_lat + xx;
                    float *dst1 = vel_nchw_out + static_cast<size_t>(c) * plane + static_cast<size_t>(y1) * w_lat + xx;
                    dst0[0] = -sp[0u * kC + c];
                    dst0[1] = -sp[1u * kC + c];
                    dst1[0] = -sp[2u * kC + c];
                    dst1[1] = -sp[3u * kC + c];
                }
            }
        }
        r += cnt;
    }
}

inline void sa_ode_denoised_neon_f64w(const float *x_pred, const float *vel,
                                      double sigma_i, float *denoised_out, size_t n) {
    size_t k = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float64x2_t vsig = vdupq_n_f64(sigma_i);
    for (; k + 8u <= n; k += 8u) {
        const float32x4_t x0 = vld1q_f32(x_pred + k + 0u);
        const float32x4_t x1 = vld1q_f32(x_pred + k + 4u);
        const float32x4_t v0 = vld1q_f32(vel + k + 0u);
        const float32x4_t v1 = vld1q_f32(vel + k + 4u);

        const float64x2_t d0 = vfmsq_f64(vcvt_f64_f32(vget_low_f32(x0)),  vsig, vcvt_f64_f32(vget_low_f32(v0)));
        const float64x2_t d1 = vfmsq_f64(vcvt_high_f64_f32(x0),           vsig, vcvt_high_f64_f32(v0));
        const float64x2_t d2 = vfmsq_f64(vcvt_f64_f32(vget_low_f32(x1)),  vsig, vcvt_f64_f32(vget_low_f32(v1)));
        const float64x2_t d3 = vfmsq_f64(vcvt_high_f64_f32(x1),           vsig, vcvt_high_f64_f32(v1));

        vst1q_f32(denoised_out + k + 0u, vcvt_high_f32_f64(vcvt_f32_f64(d0), d1));
        vst1q_f32(denoised_out + k + 4u, vcvt_high_f32_f64(vcvt_f32_f64(d2), d3));
    }
#endif
    for (; k < n; ++k) {
        denoised_out[k] = static_cast<float>(static_cast<double>(x_pred[k]) - sigma_i * static_cast<double>(vel[k]));
    }
}

inline void sa_ode_denoised_neon_f32(const float *x_pred, const float *vel,
                                     float sigma_i, float *denoised_out, size_t n) {
    size_t k = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t vsig = vdupq_n_f32(sigma_i);
    for (; k + 16u <= n; k += 16u) {
        vst1q_f32(denoised_out + k + 0u,  vfmsq_f32(vld1q_f32(x_pred + k + 0u),  vsig, vld1q_f32(vel + k + 0u)));
        vst1q_f32(denoised_out + k + 4u,  vfmsq_f32(vld1q_f32(x_pred + k + 4u),  vsig, vld1q_f32(vel + k + 4u)));
        vst1q_f32(denoised_out + k + 8u,  vfmsq_f32(vld1q_f32(x_pred + k + 8u),  vsig, vld1q_f32(vel + k + 8u)));
        vst1q_f32(denoised_out + k + 12u, vfmsq_f32(vld1q_f32(x_pred + k + 12u), vsig, vld1q_f32(vel + k + 12u)));
    }
#endif
    for (; k < n; ++k) {
        denoised_out[k] = fast_fma_f32(-sigma_i, vel[k], x_pred[k]);
    }
}

inline void sa_ode_linear_combine_neon_f64w(const float *x_in, double ratio,
                                            const float * const *preds, const double *b,
                                            int ord, float *dst, size_t n) {
    size_t k = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float64x2_t vr = vdupq_n_f64(ratio);
    float64x2_t vb[4];
    for (int j = 0; j < ord && j < 4; ++j) vb[j] = vdupq_n_f64(b[j]);

    if (ord >= 1 && ord <= 4) {
        for (; k + 4u <= n; k += 4u) {
            const float32x4_t xv = vld1q_f32(x_in + k);
            float64x2_t a0 = vmulq_f64(vr, vcvt_f64_f32(vget_low_f32(xv)));
            float64x2_t a1 = vmulq_f64(vr, vcvt_high_f64_f32(xv));
            for (int j = 0; j < ord; ++j) {
                const float32x4_t pv = vld1q_f32(preds[j] + k);
                a0 = vfmaq_f64(a0, vb[j], vcvt_f64_f32(vget_low_f32(pv)));
                a1 = vfmaq_f64(a1, vb[j], vcvt_high_f64_f32(pv));
            }
            vst1q_f32(dst + k, vcvt_high_f32_f64(vcvt_f32_f64(a0), a1));
        }
    }
#endif
    for (; k < n; ++k) {
        double acc = ratio * static_cast<double>(x_in[k]);
        for (int j = 0; j < ord; ++j) {
            acc += b[j] * static_cast<double>(preds[j][k]);
        }
        dst[k] = static_cast<float>(acc);
    }
}

inline void sa_ode_linear_combine_neon_f32(const float *x_in, float ratio,
                                           const float * const *preds, const float *b,
                                           int ord, float *dst, size_t n) {
    size_t k = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t vr = vdupq_n_f32(ratio);
    float32x4_t vb[4];
    for (int j = 0; j < ord && j < 4; ++j) vb[j] = vdupq_n_f32(b[j]);
    if (ord >= 1 && ord <= 4) {
        for (; k + 16u <= n; k += 16u) {
            float32x4_t a0 = vmulq_f32(vr, vld1q_f32(x_in + k + 0u));
            float32x4_t a1 = vmulq_f32(vr, vld1q_f32(x_in + k + 4u));
            float32x4_t a2 = vmulq_f32(vr, vld1q_f32(x_in + k + 8u));
            float32x4_t a3 = vmulq_f32(vr, vld1q_f32(x_in + k + 12u));
            for (int j = 0; j < ord; ++j) {
                a0 = vfmaq_f32(a0, vb[j], vld1q_f32(preds[j] + k + 0u));
                a1 = vfmaq_f32(a1, vb[j], vld1q_f32(preds[j] + k + 4u));
                a2 = vfmaq_f32(a2, vb[j], vld1q_f32(preds[j] + k + 8u));
                a3 = vfmaq_f32(a3, vb[j], vld1q_f32(preds[j] + k + 12u));
            }
            vst1q_f32(dst + k + 0u,  a0);
            vst1q_f32(dst + k + 4u,  a1);
            vst1q_f32(dst + k + 8u,  a2);
            vst1q_f32(dst + k + 12u, a3);
        }
    }
#endif
    for (; k < n; ++k) {
        float acc = ratio * x_in[k];
        for (int j = 0; j < ord; ++j) acc = fast_fma_f32(b[j], preds[j][k], acc);
        dst[k] = acc;
    }
}

struct SaOdeRingStateV5p2 {
    static constexpr uint32_t kMaxOrder = 4u;

    size_t             n_elems = 0u;
    std::vector<float> x_state;
    std::vector<float> x_pred;
    std::vector<float> pred_ring[kMaxOrder];
    uint32_t           ring_head  = 0u;
    uint32_t           ring_count = 0u;

    void init_from(const float *noise, size_t n) {
        n_elems = n;
        x_state.resize(n);
        x_pred.resize(n);
        stream_copy_f32_neon(x_state.data(), noise, n);
        stream_copy_f32_neon(x_pred.data(), noise, n);
        for (uint32_t i = 0u; i < kMaxOrder; ++i) {
            if (pred_ring[i].size() != n) pred_ring[i].resize(n);
        }
        ring_head  = 0u;
        ring_count = 0u;
    }

    float *push_slot() {
        float *p = pred_ring[ring_head].data();
        ring_head = (ring_head + 1u) % kMaxOrder;
        if (ring_count < kMaxOrder) ++ring_count;
        return p;
    }

    const float *recent_ptr(uint32_t ord, uint32_t j) const {
        const uint32_t newest = (ring_head + kMaxOrder - 1u) % kMaxOrder;
        const uint32_t age    = (ord - 1u) - j;
        const uint32_t slot   = (newest + kMaxOrder - age) % kMaxOrder;
        return pred_ring[slot].data();
    }
};

inline void assemble_noise_refiner_dx_neon(float *dx_dma_ptr,
                                           const float *txt_ref, uint32_t n_txt_pad,
                                           const float *latent_nchw, uint32_t h_lat, uint32_t w_lat,
                                           const float *x_w, const float *x_b,
                                           const float *x_pad_tok, uint32_t n_img_pad_extra,
                                           uint32_t hidden_dim = 3840u) {
    const size_t txt_elems = static_cast<size_t>(n_txt_pad) * hidden_dim;
    stream_copy_f32_neon(dx_dma_ptr, txt_ref, txt_elems);

    float *img_dst = dx_dma_ptr + txt_elems;
    const uint32_t h_len = h_lat / 2u;
    const uint32_t w_len = w_lat / 2u;
    const uint32_t n_img = h_len * w_len;
    embed_x_rows_fused_neon(latent_nchw, h_lat, w_lat, x_w, x_b, img_dst, 0u, h_len, hidden_dim);

    for (uint32_t e = 0u; e < n_img_pad_extra; ++e) {
        float *dst = img_dst + static_cast<size_t>(n_img + e) * hidden_dim;
        if (x_pad_tok) {
            stream_copy_f32_neon(dst, x_pad_tok, hidden_dim);
        } else {
            std::memset(dst, 0, static_cast<size_t>(hidden_dim) * sizeof(float));
        }
    }
}

struct DxCoherencyTracker {
    bool     d_x_dirty_on_dsp = false;
    uint32_t total_rows_valid = 0u;
    uint64_t dsp_nop_flushes  = 0u;
    uint64_t dmabuf_sync_bytes_to_dev   = 0u;
    uint64_t dmabuf_sync_bytes_from_dev = 0u;

    void reset() {
        d_x_dirty_on_dsp = false;
        total_rows_valid = 0u;
    }

    bool need_acp4b1_flush_before_cpu_write() const {
        return d_x_dirty_on_dsp;
    }

    void mark_acp4b1_flushed() {
        d_x_dirty_on_dsp = false;
        ++dsp_nop_flushes;
    }

    void record_cpu_sync_to_dev(size_t synced_bytes, uint32_t rows_written) {
        dmabuf_sync_bytes_to_dev += synced_bytes;
        if (rows_written > total_rows_valid) total_rows_valid = rows_written;
    }

    void record_cpu_sync_from_dev(size_t synced_bytes) {
        dmabuf_sync_bytes_from_dev += synced_bytes;
    }

    static bool resolve_prefix_inv_nop(uint32_t inv_prefix_rows, uint64_t d_x_base_va,
                                       uint32_t hidden_dim, uint64_t &va_a_out, uint32_t &size_a_out) {
        if (inv_prefix_rows == 0u) return false;
        va_a_out   = d_x_base_va;
        size_a_out = static_cast<uint32_t>(static_cast<size_t>(inv_prefix_rows) * hidden_dim * sizeof(float));
        return true;
    }

    void on_block_exec_complete(uint32_t M_block, uint32_t row_offset,
                                uint32_t trim_start, uint32_t trim_end,
                                bool keep_x_on_dsp) {
        const bool has_trim = (trim_end > trim_start && trim_end <= M_block &&
                               (trim_start > 0u || trim_end < M_block));
        const bool partial_flush = has_trim || (row_offset > 0u);

        d_x_dirty_on_dsp = keep_x_on_dsp || partial_flush;
        if (row_offset + M_block > total_rows_valid) total_rows_valid = row_offset + M_block;
    }

    void on_phase1_attn_complete(uint32_t M_full) {
        d_x_dirty_on_dsp = true;
        total_rows_valid = M_full;
    }

    void on_ffn_strip_complete(bool used_strip_io_buf, uint32_t strip_idx,
                               uint32_t num_strips, uint32_t row_end) {
        if (used_strip_io_buf) {

            d_x_dirty_on_dsp = true;
            return;
        }
        if ((strip_idx + 1u >= num_strips) && (row_end >= total_rows_valid)) {
            d_x_dirty_on_dsp = false;
        } else {
            d_x_dirty_on_dsp = true;
        }
    }
};

inline uint32_t crc32c_gf2_matrix_times(const uint32_t *mat, uint32_t vec) noexcept {
    uint32_t sum = 0u;
    int i = 0;
    while (vec != 0u) {
        if (vec & 1u) sum ^= mat[i];
        vec >>= 1u;
        ++i;
    }
    return sum;
}

inline void crc32c_gf2_matrix_square(uint32_t *square, const uint32_t *mat) noexcept {
    for (int n = 0; n < 32; ++n) {
        square[n] = crc32c_gf2_matrix_times(mat, mat[n]);
    }
}

inline const std::array<std::array<uint32_t, 32>, 32> &crc32c_pow2_byte_mats() noexcept {
    static const std::array<std::array<uint32_t, 32>, 32> mats = []() {
        std::array<std::array<uint32_t, 32>, 32> out{};
        uint32_t odd[32]{};
        uint32_t even[32]{};
        odd[0] = 0x82F63B78u;
        uint32_t row = 1u;
        for (int n = 1; n < 32; ++n) {
            odd[n] = row;
            row <<= 1u;
        }

        crc32c_gf2_matrix_square(even, odd);
        crc32c_gf2_matrix_square(odd, even);
        crc32c_gf2_matrix_square(even, odd);
        for (int n = 0; n < 32; ++n) out[0][n] = even[n];
        for (int k = 1; k < 32; ++k) {
            crc32c_gf2_matrix_square(out[static_cast<size_t>(k)].data(),
                                     out[static_cast<size_t>(k - 1)].data());
        }
        return out;
    }();
    return mats;
}

inline uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, size_t len2) noexcept {
    if (len2 == 0u) return crc1;
    const auto &mats = crc32c_pow2_byte_mats();
    size_t rem = len2;
    uint32_t bit = 0u;
    while (rem != 0u && bit < 32u) {
        if (rem & 1u) {
            crc1 = crc32c_gf2_matrix_times(mats[bit].data(), crc1);
        }
        rem >>= 1u;
        ++bit;
    }

    while (rem != 0u) {
        crc1 = crc32c_gf2_matrix_times(mats[31].data(), crc1);
        crc1 = crc32c_gf2_matrix_times(mats[31].data(), crc1);
        --rem;
    }
    return crc1 ^ crc2;
}

inline uint32_t crc32c_linear_core(const uint8_t *p, size_t nbytes, uint32_t init = 0u) noexcept {
    uint32_t crc = ~init;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    while (nbytes >= 32u) {
        uint64_t v0, v1, v2, v3;
        std::memcpy(&v0, p +  0u, 8u);
        std::memcpy(&v1, p +  8u, 8u);
        std::memcpy(&v2, p + 16u, 8u);
        std::memcpy(&v3, p + 24u, 8u);
        crc = __crc32cd(crc, v0);
        crc = __crc32cd(crc, v1);
        crc = __crc32cd(crc, v2);
        crc = __crc32cd(crc, v3);
        p += 32u;
        nbytes -= 32u;
    }
    while (nbytes >= 8u) {
        uint64_t v;
        std::memcpy(&v, p, 8u);
        crc = __crc32cd(crc, v);
        p += 8u;
        nbytes -= 8u;
    }
    if (nbytes >= 4u) {
        uint32_t v;
        std::memcpy(&v, p, 4u);
        crc = __crc32cw(crc, v);
        p += 4u;
        nbytes -= 4u;
    }
    if (nbytes >= 2u) {
        uint16_t v;
        std::memcpy(&v, p, 2u);
        crc = __crc32ch(crc, v);
        p += 2u;
        nbytes -= 2u;
    }
    if (nbytes >= 1u) {
        crc = __crc32cb(crc, *p);
    }
    return ~crc;
#elif defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
    uint64_t crc64 = crc;
    while (nbytes >= 8u) {
        uint64_t v;
        std::memcpy(&v, p, 8u);
        crc64 = _mm_crc32_u64(crc64, v);
        p += 8u;
        nbytes -= 8u;
    }
    crc = static_cast<uint32_t>(crc64);
    if (nbytes >= 4u) {
        uint32_t v;
        std::memcpy(&v, p, 4u);
        crc = _mm_crc32_u32(crc, v);
        p += 4u;
        nbytes -= 4u;
    }
    if (nbytes >= 2u) {
        uint16_t v;
        std::memcpy(&v, p, 2u);
        crc = _mm_crc32_u16(crc, v);
        p += 2u;
        nbytes -= 2u;
    }
    if (nbytes >= 1u) {
        crc = _mm_crc32_u8(crc, *p);
    }
    return ~crc;
#else

    static const std::array<std::array<uint32_t, 256>, 8> tbl = []() {
        std::array<std::array<uint32_t, 256>, 8> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[0][i] = c;
        }
        for (size_t s = 1u; s < 8u; ++s) {
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint32_t prev = t[s - 1u][i];
                t[s][i] = (prev >> 8u) ^ t[0][prev & 0xFFu];
            }
        }
        return t;
    }();
    while (nbytes >= 8u) {
        uint32_t lo = 0u, hi = 0u;
        std::memcpy(&lo, p,      4u);
        std::memcpy(&hi, p + 4u, 4u);
        crc ^= lo;
        crc = tbl[7][crc & 0xFFu] ^
              tbl[6][(crc >> 8u) & 0xFFu] ^
              tbl[5][(crc >> 16u) & 0xFFu] ^
              tbl[4][(crc >> 24u) & 0xFFu] ^
              tbl[3][hi & 0xFFu] ^
              tbl[2][(hi >> 8u) & 0xFFu] ^
              tbl[1][(hi >> 16u) & 0xFFu] ^
              tbl[0][(hi >> 24u) & 0xFFu];
        p += 8u;
        nbytes -= 8u;
    }
    while (nbytes > 0u) {
        crc = tbl[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8u);
        --nbytes;
    }
    return ~crc;
#endif
}

inline uint32_t crc32c_hw_or_slice8(const void *data, size_t nbytes, uint32_t init = 0u) noexcept {
    const uint8_t *p = static_cast<const uint8_t *>(data);
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    if (nbytes >= 3072u) {
        const size_t chunk = (nbytes / 3u) & ~static_cast<size_t>(7u);
        const uint8_t *p0 = p;
        const uint8_t *p1 = p + chunk;
        const uint8_t *p2 = p + 2u * chunk;
        uint32_t c0 = ~init;
        uint32_t c1 = ~0u;
        uint32_t c2 = ~0u;
        for (size_t off = 0u; off < chunk; off += 8u) {
            uint64_t v0, v1, v2;
            std::memcpy(&v0, p0 + off, 8u);
            std::memcpy(&v1, p1 + off, 8u);
            std::memcpy(&v2, p2 + off, 8u);
            c0 = __crc32cd(c0, v0);
            c1 = __crc32cd(c1, v1);
            c2 = __crc32cd(c2, v2);
        }
        uint32_t comb = crc32c_combine(~c0, ~c1, chunk);
        comb = crc32c_combine(comb, ~c2, chunk);
        const size_t done = 3u * chunk;
        if (done < nbytes) {
            return crc32c_linear_core(p + done, nbytes - done, comb);
        }
        return comb;
    }
#endif
    return crc32c_linear_core(p, nbytes, init);
}

inline uint16_t hot_f32_to_f16(float f) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vf = vdupq_n_f32(f);
    return vget_lane_u16(vreinterpret_u16_f16(vcvt_f16_f32(vf)), 0);
#else
    uint16_t out = 0u;
    fp32_to_fp16_neon(&f, &out, 1u);
    return out;
#endif
}

inline float hot_f16_to_f32(uint16_t h) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint16x4_t vu = vdup_n_u16(h);
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vu)), 0);
#else
    float out = 0.0f;
    fp16_to_fp32_neon(&h, &out, 1u);
    return out;
#endif
}

inline uint16_t hot_f32_to_f16_scale(float sc, float &sc_dequant_out) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    const float16_t h = static_cast<float16_t>(sc);
    uint16_t u = 0u;
    std::memcpy(&u, &h, sizeof(u));
    sc_dequant_out = static_cast<float>(h);
    return u;
#else
    const uint16_t u = hot_f32_to_f16(sc);
    sc_dequant_out = hot_f16_to_f32(u);
    return u;
#endif
}

inline void chrms_scan_col_rms_tile_neon(const float * __restrict src,
                                         uint32_t r0, uint32_t r1, uint32_t cols,
                                         float * __restrict lsq_out,
                                         float fp16_safe_thresh = 32768.0f) noexcept {
    std::memset(lsq_out, 0, static_cast<size_t>(cols) * sizeof(float));
    static constexpr uint32_t kRowTile = 32u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vfthr = vdupq_n_f32(fp16_safe_thresh);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    for (uint32_t rb = r0; rb < r1; rb += kRowTile) {
        const uint32_t rb_end = std::min<uint32_t>(r1, rb + kRowTile);
        uint32_t c = 0u;
        for (; c + 16u <= cols; c += 16u) {
            float32x4_t s0 = vld1q_f32(lsq_out + c +  0u);
            float32x4_t s1 = vld1q_f32(lsq_out + c +  4u);
            float32x4_t s2 = vld1q_f32(lsq_out + c +  8u);
            float32x4_t s3 = vld1q_f32(lsq_out + c + 12u);
            uint32_t r = rb;
            for (; r + 4u <= rb_end; r += 4u) {
                const float *p0 = src + static_cast<size_t>(r + 0u) * cols + c;
                const float *p1 = src + static_cast<size_t>(r + 1u) * cols + c;
                const float *p2 = src + static_cast<size_t>(r + 2u) * cols + c;
                const float *p3 = src + static_cast<size_t>(r + 3u) * cols + c;
                if (r + 8u <= rb_end) {
                    __builtin_prefetch(src + static_cast<size_t>(r + 4u) * cols + c, 0, 0);
                    __builtin_prefetch(src + static_cast<size_t>(r + 5u) * cols + c, 0, 0);
                }
                const float *ps[4] = {p0, p1, p2, p3};
                for (int j = 0; j < 4; ++j) {
                    const float32x4_t v0 = vld1q_f32(ps[j] +  0u);
                    const float32x4_t v1 = vld1q_f32(ps[j] +  4u);
                    const float32x4_t v2 = vld1q_f32(ps[j] +  8u);
                    const float32x4_t v3 = vld1q_f32(ps[j] + 12u);
                    const float32x4_t c0 = vbslq_f32(vcaleq_f32(v0, vfthr), v0, vzero);
                    const float32x4_t c1 = vbslq_f32(vcaleq_f32(v1, vfthr), v1, vzero);
                    const float32x4_t c2 = vbslq_f32(vcaleq_f32(v2, vfthr), v2, vzero);
                    const float32x4_t c3 = vbslq_f32(vcaleq_f32(v3, vfthr), v3, vzero);
                    s0 = vfmaq_f32(s0, c0, c0);
                    s1 = vfmaq_f32(s1, c1, c1);
                    s2 = vfmaq_f32(s2, c2, c2);
                    s3 = vfmaq_f32(s3, c3, c3);
                }
            }
            for (; r < rb_end; ++r) {
                const float *pr = src + static_cast<size_t>(r) * cols + c;
                const float32x4_t v0 = vld1q_f32(pr +  0u);
                const float32x4_t v1 = vld1q_f32(pr +  4u);
                const float32x4_t v2 = vld1q_f32(pr +  8u);
                const float32x4_t v3 = vld1q_f32(pr + 12u);
                const float32x4_t c0 = vbslq_f32(vcaleq_f32(v0, vfthr), v0, vzero);
                const float32x4_t c1 = vbslq_f32(vcaleq_f32(v1, vfthr), v1, vzero);
                const float32x4_t c2 = vbslq_f32(vcaleq_f32(v2, vfthr), v2, vzero);
                const float32x4_t c3 = vbslq_f32(vcaleq_f32(v3, vfthr), v3, vzero);
                s0 = vfmaq_f32(s0, c0, c0);
                s1 = vfmaq_f32(s1, c1, c1);
                s2 = vfmaq_f32(s2, c2, c2);
                s3 = vfmaq_f32(s3, c3, c3);
            }
            vst1q_f32(lsq_out + c +  0u, s0);
            vst1q_f32(lsq_out + c +  4u, s1);
            vst1q_f32(lsq_out + c +  8u, s2);
            vst1q_f32(lsq_out + c + 12u, s3);
        }
        for (; c < cols; ++c) {
            float s = lsq_out[c];
            for (uint32_t r = rb; r < rb_end; ++r) {
                const float v = src[static_cast<size_t>(r) * cols + c];
                if (std::isfinite(v) && std::fabs(v) <= fp16_safe_thresh) s += v * v;
            }
            lsq_out[c] = s;
        }
    }
#else
    for (uint32_t rb = r0; rb < r1; rb += kRowTile) {
        const uint32_t rb_end = std::min<uint32_t>(r1, rb + kRowTile);
        for (uint32_t r = rb; r < rb_end; ++r) {
            const float *rp = src + static_cast<size_t>(r) * cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float v = rp[c];
                if (std::isfinite(v) && std::fabs(v) <= fp16_safe_thresh) {
                    lsq_out[c] += v * v;
                }
            }
        }
    }
#endif
}

template <typename EmitF32Fn>
inline uint32_t fp16_outlier_encode_range_fused_crc_neon(const float * __restrict src,
                                                         size_t i0, size_t i1,
                                                         uint16_t * __restrict dst16,
                                                         EmitF32Fn &&emit_f32,
                                                         uint32_t &loc_nf,
                                                         float fp16_safe_thresh = 32768.0f,
                                                         bool compute_crc = true) {
    uint32_t crc = 0u;
    static constexpr size_t kL1Chunk = 512u;
    size_t i = i0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vthr = vdupq_n_f32(fp16_safe_thresh);
#endif
    while (i < i1) {
        const size_t blk_end = std::min<size_t>(i1, i + kL1Chunk);
        size_t j = i;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; j + 16u <= blk_end; j += 16u) {
            const float32x4_t f0 = vld1q_f32(src + j +  0u);
            const float32x4_t f1 = vld1q_f32(src + j +  4u);
            const float32x4_t f2 = vld1q_f32(src + j +  8u);
            const float32x4_t f3 = vld1q_f32(src + j + 12u);
            const uint32x4_t ok01 = vandq_u32(vcaleq_f32(f0, vthr), vcaleq_f32(f1, vthr));
            const uint32x4_t ok23 = vandq_u32(vcaleq_f32(f2, vthr), vcaleq_f32(f3, vthr));
            if (__builtin_expect(vminvq_u32(vandq_u32(ok01, ok23)) == 0xFFFFFFFFu, 1)) {
                vst1_u16(dst16 + j +  0u, vreinterpret_u16_f16(vcvt_f16_f32(f0)));
                vst1_u16(dst16 + j +  4u, vreinterpret_u16_f16(vcvt_f16_f32(f1)));
                vst1_u16(dst16 + j +  8u, vreinterpret_u16_f16(vcvt_f16_f32(f2)));
                vst1_u16(dst16 + j + 12u, vreinterpret_u16_f16(vcvt_f16_f32(f3)));
            } else {
                for (size_t k = 0u; k < 16u; ++k) {
                    const float v = src[j + k];
                    if (!std::isfinite(v)) {
                        ++loc_nf;
                        dst16[j + k] = 0u;
                        emit_f32(static_cast<uint32_t>(j + k), v);
                    } else if (std::fabs(v) > fp16_safe_thresh) {
                        dst16[j + k] = 0u;
                        emit_f32(static_cast<uint32_t>(j + k), v);
                    } else {
                        dst16[j + k] = hot_f32_to_f16(v);
                    }
                }
            }
        }
#endif
        for (; j < blk_end; ++j) {
            const float v = src[j];
            if (!std::isfinite(v)) {
                ++loc_nf;
                dst16[j] = 0u;
                emit_f32(static_cast<uint32_t>(j), v);
            } else if (std::fabs(v) > fp16_safe_thresh) {
                dst16[j] = 0u;
                emit_f32(static_cast<uint32_t>(j), v);
            } else {
                dst16[j] = hot_f32_to_f16(v);
            }
        }
        if (compute_crc) {
            crc = crc32c_hw_or_slice8(dst16 + i, (blk_end - i) * sizeof(uint16_t), crc);
        }
        i = blk_end;
    }
    return crc;
}

inline uint32_t fp16_outlier_decode_range_fused_crc_neon(const uint16_t * __restrict src16,
                                                         size_t i0, size_t i1,
                                                         float * __restrict dst,
                                                         bool compute_crc = true) noexcept {
    uint32_t crc = 0u;
    static constexpr size_t kL1Chunk = 512u;
    size_t i = i0;
    while (i < i1) {
        const size_t blk_end = std::min<size_t>(i1, i + kL1Chunk);
        if (compute_crc) {
            crc = crc32c_hw_or_slice8(src16 + i, (blk_end - i) * sizeof(uint16_t), crc);
        }
        size_t j = i;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; j + 16u <= blk_end; j += 16u) {
            vst1q_f32(dst + j +  0u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src16 + j +  0u))));
            vst1q_f32(dst + j +  4u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src16 + j +  4u))));
            vst1q_f32(dst + j +  8u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src16 + j +  8u))));
            vst1q_f32(dst + j + 12u, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src16 + j + 12u))));
        }
#endif
        for (; j < blk_end; ++j) {
            dst[j] = hot_f16_to_f32(src16[j]);
        }
        i = blk_end;
    }
    return crc;
}

template <typename EmitF32Fn>
inline void chrms_q8_encode_rows_fused_crc_neon(const float * __restrict src,
                                                uint32_t n_txt, uint32_t cols,
                                                uint32_t ir0, uint32_t ir1,
                                                const float * __restrict col_inv,
                                                uint16_t * __restrict scales,
                                                int8_t * __restrict qdata,
                                                EmitF32Fn &&emit_f32,
                                                uint32_t &loc_nf,
                                                bool compute_crc,
                                                uint32_t &crc_scales_out,
                                                uint32_t &crc_qdata_out,
                                                float fp16_safe_thresh = 32768.0f,
                                                float extreme_z_thresh = 6.5f) {
    static constexpr uint32_t kG = 64u;
    static constexpr float kMinScale = 1e-8f;
    const uint32_t n_grp = cols / kG;
    uint32_t crc_sc = 0u;
    uint32_t crc_qd = 0u;

    auto encode_slow_g64 = [&](const float *rp_g, const float *inv_g, size_t base_idx,
                               uint16_t *sc_slot, int8_t *q_dst) {
        alignas(64) float norm_v[kG];
        float amax = 0.0f;
        for (uint32_t k = 0u; k < kG; ++k) {
            const float v = rp_g[k];
            if (!std::isfinite(v)) {
                ++loc_nf;
                norm_v[k] = 0.0f;
                emit_f32(static_cast<uint32_t>(base_idx + k), v);
                continue;
            }
            const float nv  = v * inv_g[k];
            const float anv = std::fabs(nv);
            if (std::fabs(v) > fp16_safe_thresh || anv > extreme_z_thresh) {
                norm_v[k] = 0.0f;
                emit_f32(static_cast<uint32_t>(base_idx + k), v);
            } else {
                norm_v[k] = nv;
                if (anv > amax) amax = anv;
            }
        }
        const float sc = std::max(amax * (1.0f / 127.0f), kMinScale);
        float sc_f = 0.0f;
        *sc_slot = hot_f32_to_f16_scale(sc, sc_f);
        const float qinv = 1.0f / std::max(sc_f, kMinScale);
        for (uint32_t k = 0u; k < kG; ++k) {
            const int q = static_cast<int>(std::lrintf(norm_v[k] * qinv));
            q_dst[k] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    };

#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vzthr   = vdupq_n_f32(extreme_z_thresh);
    const float32x4_t vfthr   = vdupq_n_f32(fp16_safe_thresh);
    const int8x16_t   vmin127 = vdupq_n_s8(-127);
#endif

    for (uint32_t ir = ir0; ir < ir1; ++ir) {
        const size_t roff = static_cast<size_t>(n_txt + ir) * cols;
        const float *rp   = src + roff;
        uint16_t *sc_row  = scales + static_cast<size_t>(ir) * n_grp;
        int8_t   *q_row   = qdata  + static_cast<size_t>(ir) * cols;

        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t c0 = g * kG;
            const float *rp_g  = rp + c0;
            const float *inv_g = col_inv + c0;
            int8_t *q_dst      = q_row + c0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (g + 2u < n_grp) __builtin_prefetch(rp + c0 + 2u * kG, 0, 0);
            uint32x4_t ok;
            float32x4_t am;
            float32x4_t n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15;
#define HF_HP_G64_LD(NOUT, OFF, FIRST) do {                                      \
    const float32x4_t f_ = vld1q_f32(rp_g + (OFF));                              \
    const float32x4_t n_ = vmulq_f32(f_, vld1q_f32(inv_g + (OFF)));              \
    (NOUT) = n_;                                                                 \
    const uint32x4_t m_ = vandq_u32(vcaleq_f32(n_, vzthr), vcaleq_f32(f_, vfthr)); \
    if (FIRST) { ok = m_; am = vabsq_f32(n_); }                                  \
    else { ok = vandq_u32(ok, m_); am = vmaxq_f32(am, vabsq_f32(n_)); }          \
} while (0)
            HF_HP_G64_LD(n0,   0u, 1); HF_HP_G64_LD(n1,   4u, 0);
            HF_HP_G64_LD(n2,   8u, 0); HF_HP_G64_LD(n3,  12u, 0);
            HF_HP_G64_LD(n4,  16u, 0); HF_HP_G64_LD(n5,  20u, 0);
            HF_HP_G64_LD(n6,  24u, 0); HF_HP_G64_LD(n7,  28u, 0);
            HF_HP_G64_LD(n8,  32u, 0); HF_HP_G64_LD(n9,  36u, 0);
            HF_HP_G64_LD(n10, 40u, 0); HF_HP_G64_LD(n11, 44u, 0);
            HF_HP_G64_LD(n12, 48u, 0); HF_HP_G64_LD(n13, 52u, 0);
            HF_HP_G64_LD(n14, 56u, 0); HF_HP_G64_LD(n15, 60u, 0);
#undef HF_HP_G64_LD
            if (__builtin_expect(vminvq_u32(ok) != 0xFFFFFFFFu, 0)) {
                encode_slow_g64(rp_g, inv_g, roff + c0, sc_row + g, q_dst);
                continue;
            }
            const float amax = vmaxvq_f32(am);
            const float sc = std::max(amax * (1.0f / 127.0f), kMinScale);
            float sc_f = 0.0f;
            sc_row[g] = hot_f32_to_f16_scale(sc, sc_f);
            const float qinv = 1.0f / std::max(sc_f, kMinScale);
            const float32x4_t vqinv = vdupq_n_f32(qinv);
            auto pack16 = [&](float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d, uint32_t off) {
                const int16x8_t s01 = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a, vqinv))),
                                                      vcvtnq_s32_f32(vmulq_f32(b, vqinv)));
                const int16x8_t s23 = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(c, vqinv))),
                                                      vcvtnq_s32_f32(vmulq_f32(d, vqinv)));
                vst1q_s8(q_dst + off, vmaxq_s8(vqmovn_high_s16(vqmovn_s16(s01), s23), vmin127));
            };
            pack16(n0,  n1,  n2,  n3,   0u);
            pack16(n4,  n5,  n6,  n7,  16u);
            pack16(n8,  n9,  n10, n11, 32u);
            pack16(n12, n13, n14, n15, 48u);
#else
            alignas(64) float norm_v[kG];
            float amax = 0.0f;
            bool fast_ok = true;
            for (uint32_t k = 0u; k < kG; ++k) {
                const float v   = rp_g[k];
                const float av  = std::fabs(v);
                const float nv  = v * inv_g[k];
                const float anv = std::fabs(nv);
                norm_v[k] = nv;
                if (!(av <= fp16_safe_thresh) || !(anv <= extreme_z_thresh)) {
                    fast_ok = false;
                    break;
                }
                if (anv > amax) amax = anv;
            }
            if (!fast_ok) {
                encode_slow_g64(rp_g, inv_g, roff + c0, sc_row + g, q_dst);
                continue;
            }
            const float sc = std::max(amax * (1.0f / 127.0f), kMinScale);
            float sc_f = 0.0f;
            sc_row[g] = hot_f32_to_f16_scale(sc, sc_f);
            const float qinv = 1.0f / std::max(sc_f, kMinScale);
            for (uint32_t k = 0u; k < kG; ++k) {
                const int q = static_cast<int>(std::lrintf(norm_v[k] * qinv));
                q_dst[k] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
#endif
        }

        if (compute_crc) {
            crc_sc = crc32c_hw_or_slice8(sc_row, static_cast<size_t>(n_grp) * sizeof(uint16_t), crc_sc);
            crc_qd = crc32c_hw_or_slice8(q_row,  static_cast<size_t>(cols),                     crc_qd);
        }
    }
    crc_scales_out = crc_sc;
    crc_qdata_out  = crc_qd;
}

inline void chrms_q8_decode_rows_fused_crc_neon(uint32_t n_txt, uint32_t cols,
                                                uint32_t ir0, uint32_t ir1,
                                                const float * __restrict col_rms,
                                                const uint16_t * __restrict scales,
                                                const int8_t * __restrict qdata,
                                                float * __restrict dst,
                                                bool compute_crc,
                                                uint32_t &crc_scales_out,
                                                uint32_t &crc_qdata_out) noexcept {
    static constexpr uint32_t kG = 64u;
    const uint32_t n_grp = cols / kG;
    uint32_t crc_sc = 0u;
    uint32_t crc_qd = 0u;

    for (uint32_t ir = ir0; ir < ir1; ++ir) {
        float * __restrict dst_row = dst + static_cast<size_t>(n_txt + ir) * cols;
        const uint16_t * __restrict sc_row = scales + static_cast<size_t>(ir) * n_grp;
        const int8_t   * __restrict q_row  = qdata  + static_cast<size_t>(ir) * cols;

        if (compute_crc) {
            crc_sc = crc32c_hw_or_slice8(sc_row, static_cast<size_t>(n_grp) * sizeof(uint16_t), crc_sc);
            crc_qd = crc32c_hw_or_slice8(q_row,  static_cast<size_t>(cols),                     crc_qd);
        }
#if defined(__aarch64__) && defined(__ARM_NEON)
        uint32_t g = 0u;
        for (; g + 4u <= n_grp; g += 4u) {
            const float32x4_t vsc4 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(sc_row + g)));
            const float32x4_t vscs[4] = {
                vdupq_laneq_f32(vsc4, 0), vdupq_laneq_f32(vsc4, 1),
                vdupq_laneq_f32(vsc4, 2), vdupq_laneq_f32(vsc4, 3),
            };
            if (g + 8u <= n_grp) __builtin_prefetch(q_row + (g + 4u) * kG, 0, 0);
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t c0 = (g + sub) * kG;
                const float32x4_t vsc = vscs[sub];
                const int8_t *qg = q_row + c0;
                const float  *rg = col_rms + c0;
                float        *dg = dst_row + c0;
                for (uint32_t k = 0u; k < kG; k += 16u) {
                    const int8x16_t qv = vld1q_s8(qg + k);
                    const int16x8_t w0 = vmovl_s8(vget_low_s8(qv));
                    const int16x8_t w1 = vmovl_high_s8(qv);
                    const float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))), vsc);
                    const float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w0)),          vsc);
                    const float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))), vsc);
                    const float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w1)),          vsc);
                    vst1q_f32(dg + k +  0u, vmulq_f32(f0, vld1q_f32(rg + k +  0u)));
                    vst1q_f32(dg + k +  4u, vmulq_f32(f1, vld1q_f32(rg + k +  4u)));
                    vst1q_f32(dg + k +  8u, vmulq_f32(f2, vld1q_f32(rg + k +  8u)));
                    vst1q_f32(dg + k + 12u, vmulq_f32(f3, vld1q_f32(rg + k + 12u)));
                }
            }
        }
        for (; g < n_grp; ++g) {
            const uint32_t c0 = g * kG;
            const float32x4_t vsc = vdupq_n_f32(hot_f16_to_f32(sc_row[g]));
            const int8_t *qg = q_row + c0;
            const float  *rg = col_rms + c0;
            float        *dg = dst_row + c0;
            for (uint32_t k = 0u; k < kG; k += 16u) {
                const int8x16_t qv = vld1q_s8(qg + k);
                const int16x8_t w0 = vmovl_s8(vget_low_s8(qv));
                const int16x8_t w1 = vmovl_high_s8(qv);
                const float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))), vsc);
                const float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w0)),          vsc);
                const float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))), vsc);
                const float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w1)),          vsc);
                vst1q_f32(dg + k +  0u, vmulq_f32(f0, vld1q_f32(rg + k +  0u)));
                vst1q_f32(dg + k +  4u, vmulq_f32(f1, vld1q_f32(rg + k +  4u)));
                vst1q_f32(dg + k +  8u, vmulq_f32(f2, vld1q_f32(rg + k +  8u)));
                vst1q_f32(dg + k + 12u, vmulq_f32(f3, vld1q_f32(rg + k + 12u)));
            }
        }
#else
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t c0 = g * kG;
            const float sc = hot_f16_to_f32(sc_row[g]);
            const int8_t *qg = q_row + c0;
            const float  *rg = col_rms + c0;
            float        *dg = dst_row + c0;
            for (uint32_t k = 0u; k < kG; ++k) {
                dg[k] = (static_cast<float>(qg[k]) * sc) * rg[k];
            }
        }
#endif
    }
    crc_scales_out = crc_sc;
    crc_qdata_out  = crc_qd;
}

template <typename EmitF32Fn, typename EmitF16Fn>
inline void chrms_q8_hq_encode_rows_fused_crc_neon(const float * __restrict src,
                                                   uint32_t n_txt, uint32_t cols,
                                                   uint32_t ir0, uint32_t ir1,
                                                   const float * __restrict col_inv_masked,
                                                   const uint8_t * __restrict col_is_bypass,
                                                   uint16_t * __restrict scales,
                                                   int8_t * __restrict qdata,
                                                   EmitF32Fn &&emit_f32,
                                                   EmitF16Fn &&emit_f16,
                                                   uint32_t &loc_nf,
                                                   bool compute_crc,
                                                   uint32_t &crc_scales_out,
                                                   uint32_t &crc_qdata_out,
                                                   float fp16_safe_thresh = 32768.0f,
                                                   float tight_z_thresh = 3.8f) {
    static constexpr uint32_t kG = 32u;
    static constexpr float kMinScale = 1e-8f;
    const uint32_t n_grp = cols / kG;
    uint32_t crc_sc = 0u;
    uint32_t crc_qd = 0u;

    auto encode_slow_g32 = [&](const float *rp_g, const float *inv_g, const uint8_t *byp_g,
                               size_t base_idx, uint16_t *sc_slot, int8_t *q_dst) {
        alignas(64) float norm_v[kG];
        float amax = 0.0f;
        for (uint32_t k = 0u; k < kG; ++k) {
            if (byp_g && byp_g[k]) {
                norm_v[k] = 0.0f;
                continue;
            }
            const float v = rp_g[k];
            if (!std::isfinite(v)) {
                ++loc_nf;
                norm_v[k] = 0.0f;
                emit_f32(static_cast<uint32_t>(base_idx + k), v);
                continue;
            }
            const float av  = std::fabs(v);
            if (av > fp16_safe_thresh) {
                norm_v[k] = 0.0f;
                emit_f32(static_cast<uint32_t>(base_idx + k), v);
                continue;
            }
            const float nv  = v * inv_g[k];
            const float anv = std::fabs(nv);
            if (anv > tight_z_thresh) {
                norm_v[k] = 0.0f;
                emit_f16(static_cast<uint32_t>(base_idx + k), hot_f32_to_f16(v));
            } else {
                norm_v[k] = nv;
                if (anv > amax) amax = anv;
            }
        }
        const float sc = std::max(amax * (1.0f / 127.0f), kMinScale);
        float sc_f = 0.0f;
        *sc_slot = hot_f32_to_f16_scale(sc, sc_f);
        const float qinv = 1.0f / std::max(sc_f, kMinScale);
        for (uint32_t k = 0u; k < kG; ++k) {
            const int q = static_cast<int>(std::lrintf(norm_v[k] * qinv));
            q_dst[k] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    };

#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vzthr   = vdupq_n_f32(tight_z_thresh);
    const float32x4_t vfthr   = vdupq_n_f32(fp16_safe_thresh);
    const int8x16_t   vmin127 = vdupq_n_s8(-127);
#endif

    for (uint32_t ir = ir0; ir < ir1; ++ir) {
        const size_t roff = static_cast<size_t>(n_txt + ir) * cols;
        const float *rp   = src + roff;
        uint16_t *sc_row  = scales + static_cast<size_t>(ir) * n_grp;
        int8_t   *q_row   = qdata  + static_cast<size_t>(ir) * cols;

        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t c0  = g * kG;
            const float *rp_g  = rp + c0;
            const float *inv_g = col_inv_masked + c0;
            const uint8_t *byp_g = col_is_bypass ? (col_is_bypass + c0) : nullptr;
            int8_t *q_dst      = q_row + c0;
#if defined(__aarch64__) && defined(__ARM_NEON)
            uint32x4_t ok;
            float32x4_t am;
            float32x4_t n0, n1, n2, n3, n4, n5, n6, n7;
#define HF_HP_G32_LD(NOUT, OFF, FIRST) do {                                      \
    const float32x4_t f_ = vld1q_f32(rp_g + (OFF));                              \
    const float32x4_t n_ = vmulq_f32(f_, vld1q_f32(inv_g + (OFF)));              \
    (NOUT) = n_;                                                                 \
    const uint32x4_t m_ = vandq_u32(vcaleq_f32(n_, vzthr), vcaleq_f32(f_, vfthr)); \
    if (FIRST) { ok = m_; am = vabsq_f32(n_); }                                  \
    else { ok = vandq_u32(ok, m_); am = vmaxq_f32(am, vabsq_f32(n_)); }          \
} while (0)
            HF_HP_G32_LD(n0,  0u, 1); HF_HP_G32_LD(n1,  4u, 0);
            HF_HP_G32_LD(n2,  8u, 0); HF_HP_G32_LD(n3, 12u, 0);
            HF_HP_G32_LD(n4, 16u, 0); HF_HP_G32_LD(n5, 20u, 0);
            HF_HP_G32_LD(n6, 24u, 0); HF_HP_G32_LD(n7, 28u, 0);
#undef HF_HP_G32_LD
            if (__builtin_expect(vminvq_u32(ok) != 0xFFFFFFFFu, 0)) {
                encode_slow_g32(rp_g, inv_g, byp_g, roff + c0, sc_row + g, q_dst);
                continue;
            }
            const float amax = vmaxvq_f32(am);
            const float sc = std::max(amax * (1.0f / 127.0f), kMinScale);
            float sc_f = 0.0f;
            sc_row[g] = hot_f32_to_f16_scale(sc, sc_f);
            const float qinv = 1.0f / std::max(sc_f, kMinScale);
            const float32x4_t vqinv = vdupq_n_f32(qinv);
            {
                const int16x8_t s01 = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(n0, vqinv))),
                                                      vcvtnq_s32_f32(vmulq_f32(n1, vqinv)));
                const int16x8_t s23 = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(n2, vqinv))),
                                                      vcvtnq_s32_f32(vmulq_f32(n3, vqinv)));
                vst1q_s8(q_dst + 0u, vmaxq_s8(vqmovn_high_s16(vqmovn_s16(s01), s23), vmin127));
            }
            {
                const int16x8_t s01 = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(n4, vqinv))),
                                                      vcvtnq_s32_f32(vmulq_f32(n5, vqinv)));
                const int16x8_t s23 = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(n6, vqinv))),
                                                      vcvtnq_s32_f32(vmulq_f32(n7, vqinv)));
                vst1q_s8(q_dst + 16u, vmaxq_s8(vqmovn_high_s16(vqmovn_s16(s01), s23), vmin127));
            }
#else
            alignas(64) float norm_v[kG];
            float amax = 0.0f;
            bool fast_ok = true;
            for (uint32_t k = 0u; k < kG; ++k) {
                const float v   = rp_g[k];
                const float av  = std::fabs(v);
                const float nv  = v * inv_g[k];
                const float anv = std::fabs(nv);
                norm_v[k] = nv;
                if (!(av <= fp16_safe_thresh) || !(anv <= tight_z_thresh)) {
                    fast_ok = false;
                    break;
                }
                if (anv > amax) amax = anv;
            }
            if (!fast_ok) {
                encode_slow_g32(rp_g, inv_g, byp_g, roff + c0, sc_row + g, q_dst);
                continue;
            }
            const float sc = std::max(amax * (1.0f / 127.0f), kMinScale);
            float sc_f = 0.0f;
            sc_row[g] = hot_f32_to_f16_scale(sc, sc_f);
            const float qinv = 1.0f / std::max(sc_f, kMinScale);
            for (uint32_t k = 0u; k < kG; ++k) {
                const int q = static_cast<int>(std::lrintf(norm_v[k] * qinv));
                q_dst[k] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
#endif
        }
        if (compute_crc) {
            crc_sc = crc32c_hw_or_slice8(sc_row, static_cast<size_t>(n_grp) * sizeof(uint16_t), crc_sc);
            crc_qd = crc32c_hw_or_slice8(q_row,  static_cast<size_t>(cols),                     crc_qd);
        }
    }
    crc_scales_out = crc_sc;
    crc_qdata_out  = crc_qd;
}

inline void chrms_q8_hq_decode_rows_fused_crc_neon(uint32_t n_txt, uint32_t cols,
                                                   uint32_t ir0, uint32_t ir1,
                                                   const float * __restrict col_rms,
                                                   const uint16_t * __restrict scales,
                                                   const int8_t * __restrict qdata,
                                                   float * __restrict dst,
                                                   bool compute_crc,
                                                   uint32_t &crc_scales_out,
                                                   uint32_t &crc_qdata_out) noexcept {
    static constexpr uint32_t kG = 32u;
    const uint32_t n_grp = cols / kG;
    uint32_t crc_sc = 0u;
    uint32_t crc_qd = 0u;

    for (uint32_t ir = ir0; ir < ir1; ++ir) {
        float * __restrict dst_row = dst + static_cast<size_t>(n_txt + ir) * cols;
        const uint16_t * __restrict sc_row = scales + static_cast<size_t>(ir) * n_grp;
        const int8_t   * __restrict q_row  = qdata  + static_cast<size_t>(ir) * cols;
        if (compute_crc) {
            crc_sc = crc32c_hw_or_slice8(sc_row, static_cast<size_t>(n_grp) * sizeof(uint16_t), crc_sc);
            crc_qd = crc32c_hw_or_slice8(q_row,  static_cast<size_t>(cols),                     crc_qd);
        }
#if defined(__aarch64__) && defined(__ARM_NEON)
        uint32_t g = 0u;
        for (; g + 4u <= n_grp; g += 4u) {
            const float32x4_t vsc4 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(sc_row + g)));
            const float32x4_t vscs[4] = {
                vdupq_laneq_f32(vsc4, 0), vdupq_laneq_f32(vsc4, 1),
                vdupq_laneq_f32(vsc4, 2), vdupq_laneq_f32(vsc4, 3),
            };
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t c0 = (g + sub) * kG;
                const float32x4_t vsc = vscs[sub];
                const int8_t *qg = q_row + c0;
                const float  *rg = col_rms + c0;
                float        *dg = dst_row + c0;
                for (uint32_t k = 0u; k < kG; k += 16u) {
                    const int8x16_t qv = vld1q_s8(qg + k);
                    const int16x8_t w0 = vmovl_s8(vget_low_s8(qv));
                    const int16x8_t w1 = vmovl_high_s8(qv);
                    const float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))), vsc);
                    const float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w0)),          vsc);
                    const float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))), vsc);
                    const float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w1)),          vsc);
                    vst1q_f32(dg + k +  0u, vmulq_f32(f0, vld1q_f32(rg + k +  0u)));
                    vst1q_f32(dg + k +  4u, vmulq_f32(f1, vld1q_f32(rg + k +  4u)));
                    vst1q_f32(dg + k +  8u, vmulq_f32(f2, vld1q_f32(rg + k +  8u)));
                    vst1q_f32(dg + k + 12u, vmulq_f32(f3, vld1q_f32(rg + k + 12u)));
                }
            }
        }
        for (; g < n_grp; ++g) {
            const uint32_t c0 = g * kG;
            const float32x4_t vsc = vdupq_n_f32(hot_f16_to_f32(sc_row[g]));
            const int8_t *qg = q_row + c0;
            const float  *rg = col_rms + c0;
            float        *dg = dst_row + c0;
            for (uint32_t k = 0u; k < kG; k += 16u) {
                const int8x16_t qv = vld1q_s8(qg + k);
                const int16x8_t w0 = vmovl_s8(vget_low_s8(qv));
                const int16x8_t w1 = vmovl_high_s8(qv);
                const float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))), vsc);
                const float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w0)),          vsc);
                const float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))), vsc);
                const float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w1)),          vsc);
                vst1q_f32(dg + k +  0u, vmulq_f32(f0, vld1q_f32(rg + k +  0u)));
                vst1q_f32(dg + k +  4u, vmulq_f32(f1, vld1q_f32(rg + k +  4u)));
                vst1q_f32(dg + k +  8u, vmulq_f32(f2, vld1q_f32(rg + k +  8u)));
                vst1q_f32(dg + k + 12u, vmulq_f32(f3, vld1q_f32(rg + k + 12u)));
            }
        }
#else
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t c0 = g * kG;
            const float sc = hot_f16_to_f32(sc_row[g]);
            const int8_t *qg = q_row + c0;
            const float  *rg = col_rms + c0;
            float        *dg = dst_row + c0;
            for (uint32_t k = 0u; k < kG; ++k) {
                dg[k] = (static_cast<float>(qg[k]) * sc) * rg[k];
            }
        }
#endif
    }
    crc_scales_out = crc_sc;
    crc_qdata_out  = crc_qd;
}

template <typename EmitF32Fn>
inline void chrms_q9_encode_rows_fused_crc_neon(const float * __restrict src,
                                                uint32_t n_txt, uint32_t cols,
                                                uint32_t ir0, uint32_t ir1,
                                                const float * __restrict col_inv_masked,
                                                const uint8_t * __restrict col_is_bypass,
                                                uint16_t * __restrict scales,
                                                uint8_t * __restrict q_hi,
                                                uint8_t * __restrict q_lo,
                                                EmitF32Fn &&emit_f32,
                                                uint32_t &loc_nf,
                                                bool compute_crc,
                                                uint32_t &crc_scales_out,
                                                uint32_t &crc_qhi_out,
                                                uint32_t &crc_qlo_out,
                                                float fp16_safe_thresh = 32768.0f,
                                                float extreme_z_thresh = 6.5f) {
    static constexpr uint32_t kG = 64u;
    static constexpr float kMinScale = 1e-8f;
    const uint32_t n_grp      = cols / kG;
    const uint32_t qlo_stride = cols / 8u;
    uint32_t crc_sc = 0u, crc_hi = 0u, crc_lo = 0u;

    auto encode_slow_q9_g64 = [&](const float *rp_g, const float *inv_g, const uint8_t *byp_g,
                                  size_t base_idx, uint16_t *sc_slot, uint8_t *hi_dst, uint8_t *lo_dst) {
        alignas(64) float norm_v[kG];
        float amax = 0.0f;
        for (uint32_t k = 0u; k < kG; ++k) {
            if (byp_g && byp_g[k]) {
                norm_v[k] = 0.0f;
                continue;
            }
            const float v = rp_g[k];
            if (!std::isfinite(v)) {
                ++loc_nf;
                norm_v[k] = 0.0f;
                emit_f32(static_cast<uint32_t>(base_idx + k), v);
                continue;
            }
            const float nv  = v * inv_g[k];
            const float anv = std::fabs(nv);
            if (std::fabs(v) > fp16_safe_thresh || anv > extreme_z_thresh) {
                norm_v[k] = 0.0f;
                emit_f32(static_cast<uint32_t>(base_idx + k), v);
            } else {
                norm_v[k] = nv;
                if (anv > amax) amax = anv;
            }
        }
        const float sc = std::max(amax * (1.0f / 255.0f), kMinScale);
        float sc_f = 0.0f;
        *sc_slot = hot_f32_to_f16_scale(sc, sc_f);
        const float qinv = 1.0f / std::max(sc_f, kMinScale);
        for (uint32_t b = 0u; b < 8u; ++b) {
            uint8_t mask = 0u;
            for (uint32_t bit = 0u; bit < 8u; ++bit) {
                const uint32_t k = b * 8u + bit;
                const int q9 = std::clamp(static_cast<int>(std::lrintf(norm_v[k] * qinv)), -255, 255);
                const uint32_t u9 = static_cast<uint32_t>(q9 + 255);
                hi_dst[k] = static_cast<uint8_t>(u9 >> 1u);
                mask |= static_cast<uint8_t>((u9 & 1u) << bit);
            }
            lo_dst[b] = mask;
        }
    };

#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vzthr   = vdupq_n_f32(extreme_z_thresh);
    const float32x4_t vfthr   = vdupq_n_f32(fp16_safe_thresh);
    const int16x8_t   vmin255 = vdupq_n_s16(-255);
    const int16x8_t   vmax255 = vdupq_n_s16(255);
    const int16x8_t   voff255 = vdupq_n_s16(255);
    const uint8x16_t  vone8   = vdupq_n_u8(1u);
    static const uint8_t kBitPos[16] = {
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u
    };
    const uint8x16_t vbitpos = vld1q_u8(kBitPos);
#endif

    for (uint32_t ir = ir0; ir < ir1; ++ir) {
        const size_t roff = static_cast<size_t>(n_txt + ir) * cols;
        const float *rp   = src + roff;
        uint16_t *sc_row  = scales + static_cast<size_t>(ir) * n_grp;
        uint8_t  *hi_row  = q_hi   + static_cast<size_t>(ir) * cols;
        uint8_t  *lo_row  = q_lo   + static_cast<size_t>(ir) * qlo_stride;

        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t c0  = g * kG;
            const float *rp_g  = rp + c0;
            const float *inv_g = col_inv_masked + c0;
            const uint8_t *byp_g = col_is_bypass ? (col_is_bypass + c0) : nullptr;
            uint8_t *hi_dst    = hi_row + c0;
            uint8_t *lo_dst    = lo_row + g * 8u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            uint32x4_t ok;
            float32x4_t am;
            float32x4_t n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15;
#define HF_HP_Q9_LD(NOUT, OFF, FIRST) do {                                       \
    const float32x4_t f_ = vld1q_f32(rp_g + (OFF));                              \
    const float32x4_t n_ = vmulq_f32(f_, vld1q_f32(inv_g + (OFF)));              \
    (NOUT) = n_;                                                                 \
    const uint32x4_t m_ = vandq_u32(vcaleq_f32(n_, vzthr), vcaleq_f32(f_, vfthr)); \
    if (FIRST) { ok = m_; am = vabsq_f32(n_); }                                  \
    else { ok = vandq_u32(ok, m_); am = vmaxq_f32(am, vabsq_f32(n_)); }          \
} while (0)
            HF_HP_Q9_LD(n0,   0u, 1); HF_HP_Q9_LD(n1,   4u, 0);
            HF_HP_Q9_LD(n2,   8u, 0); HF_HP_Q9_LD(n3,  12u, 0);
            HF_HP_Q9_LD(n4,  16u, 0); HF_HP_Q9_LD(n5,  20u, 0);
            HF_HP_Q9_LD(n6,  24u, 0); HF_HP_Q9_LD(n7,  28u, 0);
            HF_HP_Q9_LD(n8,  32u, 0); HF_HP_Q9_LD(n9,  36u, 0);
            HF_HP_Q9_LD(n10, 40u, 0); HF_HP_Q9_LD(n11, 44u, 0);
            HF_HP_Q9_LD(n12, 48u, 0); HF_HP_Q9_LD(n13, 52u, 0);
            HF_HP_Q9_LD(n14, 56u, 0); HF_HP_Q9_LD(n15, 60u, 0);
#undef HF_HP_Q9_LD
            if (__builtin_expect(vminvq_u32(ok) != 0xFFFFFFFFu, 0)) {
                encode_slow_q9_g64(rp_g, inv_g, byp_g, roff + c0, sc_row + g, hi_dst, lo_dst);
                continue;
            }
            const float amax = vmaxvq_f32(am);
            const float sc = std::max(amax * (1.0f / 255.0f), kMinScale);
            float sc_f = 0.0f;
            sc_row[g] = hot_f32_to_f16_scale(sc, sc_f);
            const float qinv = 1.0f / std::max(sc_f, kMinScale);
            const float32x4_t vqinv = vdupq_n_f32(qinv);
            auto pack16_q9 = [&](float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d,
                                 uint32_t hi_off, uint32_t lo_off) {
                int16x8_t s01 = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(a, vqinv))),
                                                vcvtnq_s32_f32(vmulq_f32(b, vqinv)));
                int16x8_t s23 = vqmovn_high_s32(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(c, vqinv))),
                                                vcvtnq_s32_f32(vmulq_f32(d, vqinv)));
                s01 = vmaxq_s16(vminq_s16(s01, vmax255), vmin255);
                s23 = vmaxq_s16(vminq_s16(s23, vmax255), vmin255);
                const uint16x8_t u01 = vreinterpretq_u16_s16(vaddq_s16(s01, voff255));
                const uint16x8_t u23 = vreinterpretq_u16_s16(vaddq_s16(s23, voff255));

                const uint8x16_t qh = vcombine_u8(vshrn_n_u16(u01, 1), vshrn_n_u16(u23, 1));
                vst1q_u8(hi_dst + hi_off, qh);

                const uint8x16_t ql = vandq_u8(vcombine_u8(vmovn_u16(u01), vmovn_u16(u23)), vone8);
                const uint8x16_t wt = vmulq_u8(ql, vbitpos);
                lo_dst[lo_off + 0u] = vaddv_u8(vget_low_u8(wt));
                lo_dst[lo_off + 1u] = vaddv_u8(vget_high_u8(wt));
            };
            pack16_q9(n0,  n1,  n2,  n3,   0u, 0u);
            pack16_q9(n4,  n5,  n6,  n7,  16u, 2u);
            pack16_q9(n8,  n9,  n10, n11, 32u, 4u);
            pack16_q9(n12, n13, n14, n15, 48u, 6u);
#else
            alignas(64) float norm_v[kG];
            float amax = 0.0f;
            bool fast_ok = true;
            for (uint32_t k = 0u; k < kG; ++k) {
                const float v   = rp_g[k];
                const float av  = std::fabs(v);
                const float nv  = v * inv_g[k];
                const float anv = std::fabs(nv);
                norm_v[k] = nv;
                if (!(av <= fp16_safe_thresh) || !(anv <= extreme_z_thresh)) {
                    fast_ok = false;
                    break;
                }
                if (anv > amax) amax = anv;
            }
            if (!fast_ok) {
                encode_slow_q9_g64(rp_g, inv_g, byp_g, roff + c0, sc_row + g, hi_dst, lo_dst);
                continue;
            }
            const float sc = std::max(amax * (1.0f / 255.0f), kMinScale);
            float sc_f = 0.0f;
            sc_row[g] = hot_f32_to_f16_scale(sc, sc_f);
            const float qinv = 1.0f / std::max(sc_f, kMinScale);
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint8_t mask = 0u;
                for (uint32_t bit = 0u; bit < 8u; ++bit) {
                    const uint32_t k = b * 8u + bit;
                    const int q9 = std::clamp(static_cast<int>(std::lrintf(norm_v[k] * qinv)), -255, 255);
                    const uint32_t u9 = static_cast<uint32_t>(q9 + 255);
                    hi_dst[k] = static_cast<uint8_t>(u9 >> 1u);
                    mask |= static_cast<uint8_t>((u9 & 1u) << bit);
                }
                lo_dst[b] = mask;
            }
#endif
        }
        if (compute_crc) {
            crc_sc = crc32c_hw_or_slice8(sc_row, static_cast<size_t>(n_grp) * sizeof(uint16_t), crc_sc);
            crc_hi = crc32c_hw_or_slice8(hi_row, static_cast<size_t>(cols),                     crc_hi);
            crc_lo = crc32c_hw_or_slice8(lo_row, static_cast<size_t>(qlo_stride),               crc_lo);
        }
    }
    crc_scales_out = crc_sc;
    crc_qhi_out    = crc_hi;
    crc_qlo_out    = crc_lo;
}

inline void chrms_q9_decode_rows_fused_crc_neon(uint32_t n_txt, uint32_t cols,
                                                uint32_t ir0, uint32_t ir1,
                                                const float * __restrict col_rms,
                                                const uint16_t * __restrict scales,
                                                const uint8_t * __restrict q_hi,
                                                const uint8_t * __restrict q_lo,
                                                float * __restrict dst,
                                                bool compute_crc,
                                                uint32_t &crc_scales_out,
                                                uint32_t &crc_qhi_out,
                                                uint32_t &crc_qlo_out) noexcept {
    static constexpr uint32_t kG = 64u;
    const uint32_t n_grp      = cols / kG;
    const uint32_t qlo_stride = cols / 8u;
    uint32_t crc_sc = 0u, crc_hi = 0u, crc_lo = 0u;

#if defined(__aarch64__) && defined(__ARM_NEON)
    static const uint8_t kBitPos[16] = {
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
        1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u
    };
    const uint8x16_t vbitpos = vld1q_u8(kBitPos);
    const int16x8_t  voff255 = vdupq_n_s16(255);
#endif

    for (uint32_t ir = ir0; ir < ir1; ++ir) {
        float * __restrict dst_row = dst + static_cast<size_t>(n_txt + ir) * cols;
        const uint16_t * __restrict sc_row = scales + static_cast<size_t>(ir) * n_grp;
        const uint8_t  * __restrict hi_row = q_hi   + static_cast<size_t>(ir) * cols;
        const uint8_t  * __restrict lo_row = q_lo   + static_cast<size_t>(ir) * qlo_stride;
        if (compute_crc) {
            crc_sc = crc32c_hw_or_slice8(sc_row, static_cast<size_t>(n_grp) * sizeof(uint16_t), crc_sc);
            crc_hi = crc32c_hw_or_slice8(hi_row, static_cast<size_t>(cols),                     crc_hi);
            crc_lo = crc32c_hw_or_slice8(lo_row, static_cast<size_t>(qlo_stride),               crc_lo);
        }
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t c0 = g * kG;
            const float32x4_t vsc = vdupq_n_f32(hot_f16_to_f32(sc_row[g]));
            const uint8_t *hg = hi_row + c0;
            const uint8_t *lg = lo_row + g * 8u;
            const float   *rg = col_rms + c0;
            float         *dg = dst_row + c0;
            for (uint32_t q16 = 0u; q16 < 4u; ++q16) {
                const uint32_t k = q16 * 16u;
                const uint8x16_t qh = vld1q_u8(hg + k);
                const uint8x16_t packed = vcombine_u8(vdup_n_u8(lg[q16 * 2u + 0u]),
                                                      vdup_n_u8(lg[q16 * 2u + 1u]));
                const uint8x16_t ql = vshrq_n_u8(vtstq_u8(packed, vbitpos), 7);
                const uint16x8_t u0 = vorrq_u16(vshll_n_u8(vget_low_u8(qh),  1), vmovl_u8(vget_low_u8(ql)));
                const uint16x8_t u1 = vorrq_u16(vshll_high_n_u8(qh,          1), vmovl_high_u8(ql));
                const int16x8_t  w0 = vsubq_s16(vreinterpretq_s16_u16(u0), voff255);
                const int16x8_t  w1 = vsubq_s16(vreinterpretq_s16_u16(u1), voff255);
                const float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))), vsc);
                const float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w0)),          vsc);
                const float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))), vsc);
                const float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w1)),          vsc);
                vst1q_f32(dg + k +  0u, vmulq_f32(f0, vld1q_f32(rg + k +  0u)));
                vst1q_f32(dg + k +  4u, vmulq_f32(f1, vld1q_f32(rg + k +  4u)));
                vst1q_f32(dg + k +  8u, vmulq_f32(f2, vld1q_f32(rg + k +  8u)));
                vst1q_f32(dg + k + 12u, vmulq_f32(f3, vld1q_f32(rg + k + 12u)));
            }
        }
#else
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t c0 = g * kG;
            const float sc = hot_f16_to_f32(sc_row[g]);
            const uint8_t *hg = hi_row + c0;
            const uint8_t *lg = lo_row + g * 8u;
            const float   *rg = col_rms + c0;
            float         *dg = dst_row + c0;
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint8_t bits = lg[b];
                for (uint32_t bit = 0u; bit < 8u; ++bit) {
                    const uint32_t k = b * 8u + bit;
                    const int u9 = (static_cast<int>(hg[k]) << 1) | ((bits >> bit) & 1);
                    const int q9 = u9 - 255;
                    dg[k] = (static_cast<float>(q9) * sc) * rg[k];
                }
            }
        }
#endif
    }
    crc_scales_out = crc_sc;
    crc_qhi_out    = crc_hi;
    crc_qlo_out    = crc_lo;
}

}
}

#endif
