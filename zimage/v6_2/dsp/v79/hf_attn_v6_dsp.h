#ifndef HF_ATTN_V6_DSP_H
#define HF_ATTN_V6_DSP_H

#include "hf_hetero_abi.h"
#include "hf_hw_primitives.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define HF_ATTN_MAX_H       64u
#define HF_ATTN_MAX_KT      80u
#define HF_ATTN_MAX_TXT_T   16u
#define HF_ATTN_COL_Q       4096u
#define HF_ATTN_COL_QT      8192u
#define HF_ATTN_COL_O       8192u
#define HF_ATTN_COL_N       256u
#define HF_ATTN_KT_BYTES    8192u
#define HF_ATTN_MID         40
#define HF_ATTN_PSHIFT_OCT  4u
#define HF_ATTN_BOOST_OCT   6
#define HF_ATTN_MIN_L       64u
#ifndef HF_FLAG_EXT_ATTN_EXACT_TXT
#define HF_FLAG_EXT_ATTN_EXACT_TXT (1u << 22)
#endif
#ifndef HF_ATTN_EXACT_TXT_NONE
#define HF_ATTN_EXACT_TXT_NONE     0xFFFFu
#endif

static inline uint32_t hf_attn_f16_bits(float f) {
    const uint32_t u = hf_f32_bits(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int32_t  h = (int32_t)(((u & 0x7FFFFFFFu) + 0x1000u) >> 13) - (112 << 10);
    if (h < 0x400) return s;
    return s | (h > 0x7BFF ? 0x7BFFu : (uint32_t)h);
}

static inline float hf_attn_f16_val(uint32_t h) {
    union { uint32_t u; float f; } x;
    x.u = ((h & 0x8000u) << 16) | (((h & 0x7FFFu) << 13) + (112u << 23));
    return x.f;
}

static inline HVX_Vector hf_attn_splat_f16(float f) {
    return Q6_Vh_vsplat_R((int32_t)hf_attn_f16_bits(f));
}

static inline HVX_Vector hf_attn_narrow_hi_lo(HVX_Vector hi, HVX_Vector lo) {
    return Q6_Vhf_vcvt_VsfVsf(lo, hi);
}

static inline HVX_VectorPair hf_attn_seq_f16_to_f32pair(HVX_Vector v_seq) {
    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_seq), Q6_Vh_vsplat_R(0x3C00));
}

static inline HVX_Vector hf_attn_f32pair_to_seq_f16(HVX_Vector v0, HVX_Vector v1) {
    return Q6_Vh_vdeal_Vh(hf_f32pair_to_hmx_f16(v0, v1));
}

static inline float hf_attn_hsum_f32(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    uint32_t u = (uint32_t)Q6_R_vextract_VR(v, 0);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float hf_attn_hmax_f16(HVX_Vector v) {
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 2));
    HVX_VectorPair fp = Q6_Wsf_vmpy_VhfVhf(v, Q6_Vh_vsplat_R(0x3C00));
    union { uint32_t u; float f; } x;
    x.u = (uint32_t)Q6_R_vextract_VR(Q6_V_lo_W(fp), 0);
    return x.f;
}

static inline void hf_attn_init_scale_f16(uint8_t *scl_256b, uint16_t f16_val) {
    volatile uint32_t *p = (volatile uint32_t *)scl_256b;
    for (uint32_t i = 0; i < 32u; ++i) {
        p[i]       = (uint32_t)f16_val;
        p[32u + i] = 0u;
    }
}

static inline void hf_attn_l2fetch(const void *p, uint32_t width, uint32_t stride, uint32_t height) {
    const uint64_t ctl = ((uint64_t)stride << 32) | ((uint64_t)width << 16) | height;
    asm volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctl));
}

static inline HVX_Vector hf_attn_recip_f32(HVX_Vector v) {
    const HVX_Vector two = hf_vsplat_f32(2.0f);
    HVX_Vector x = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), v);
    for (int i = 0; i < 3; ++i) {
        x = Q6_Vsf_vmpy_VsfVsf(x, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(v, x)));
    }
    return x;
}

static inline HVX_Vector hf_attn_exp2_fast_f32(HVX_Vector vx) {
    const HVX_Vector v_lo   = hf_vsplat_f32(-126.0f);
    const HVX_Vector v_hi   = hf_vsplat_f32(126.0f);
    const HVX_Vector v_half = hf_vsplat_f32(0.5f);
    const HVX_Vector v_sign = Q6_V_vsplat_R(0x80000000u);
    HVX_Vector x     = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, vx));
    HVX_Vector v_adj = Q6_V_vor_VV(Q6_V_vand_VV(x, v_sign), v_half);
    HVX_Vector ki    = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(x, v_adj));
    HVX_Vector r     = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_equals_Vw(ki));
    HVX_Vector p     = hf_vsplat_f32(0.05550410866f);
    p = Q6_Vsf_vadd_VsfVsf(hf_vsplat_f32(0.24022650696f), Q6_Vsf_vmpy_VsfVsf(p, r));
    p = Q6_Vsf_vadd_VsfVsf(hf_vsplat_f32(0.69314718056f), Q6_Vsf_vmpy_VsfVsf(p, r));
    p = Q6_Vsf_vadd_VsfVsf(hf_vsplat_f32(1.0f),           Q6_Vsf_vmpy_VsfVsf(p, r));
    HVX_Vector exp_i = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ki, Q6_V_vsplat_R(127)), 23);
    return Q6_Vsf_vmpy_VsfVsf(p, exp_i);
}

static inline HVX_Vector hf_attn_exp2_clamped_f32(HVX_Vector vx) {
    const HVX_Vector v_lo = hf_vsplat_f32(-24.0f);
    const HVX_VectorPred q_ok = Q6_Q_vcmp_gt_VsfVsf(vx, v_lo);
    return Q6_V_vand_QV(q_ok, hf_attn_exp2_fast_f32(vx));
}

#define HF_ATTN_T16_EX 0,0, 19,0, 35,0, 50,0, 62,0, 72,0, 80,0, 85,0, 88,0, 88,0, 85,0, 79,0, 70,0, 58,0, 42,0, 23,0
static const uint8_t hf_attn_tab_ex[128] __attribute__((aligned(128))) = {
    HF_ATTN_T16_EX, HF_ATTN_T16_EX, HF_ATTN_T16_EX, HF_ATTN_T16_EX
};

typedef struct {
    hf_env_t       *env;
    const uint8_t  *q, *k, *v;
    uint8_t        *o;
    uint32_t        H, L_q, L_k, L_img, exact_txt;
    uint32_t        lt_q, lt_k, lk_img;
    uint32_t        br, N, NS, nkc, nk_rounds;
    uint32_t        o_row;
    uint32_t        kc[HF_ATTN_MAX_KT + 1u];
    size_t          col_s, col_w, s_img_off;
    uint8_t        *unit_f16;
    uint8_t        *kt_txt[2];
    uint8_t        *kb[2], *vb[2];
    uint8_t        *qw[2], *qtw[2], *sp[2], *ob[2], *sw[2], *nw[2];
    HVX_Vector     *tmp;
    float           ks[2][HF_ATTN_MAX_KT];
    float           koff_c[2][HF_ATTN_MAX_KT];
    float           koff_f[2][HF_ATTN_MAX_KT];
    HVX_Vector      kmu[2][2] __attribute__((aligned(128)));
    HVX_Vector      th_kmu[8][4] __attribute__((aligned(128)));
    uint32_t        hm, hq, hv;
    uint8_t         bad[HF_ATTN_MAX_H];
} hf_attn_ctx_t;

typedef struct {
    hf_attn_ctx_t *c;
    int32_t fin, soft, packq;
    int32_t kmh, ktxth;
    int32_t kah, kaj;
    int32_t vh;
    uint32_t vt0, vt1;
    int32_t pv, qk;
} hf_attn_round_t;

typedef struct { hf_attn_round_t cur, next; } hf_attn_step_t;

static inline void hf_attn_transpose_w(const HVX_Vector *in, uint32_t si,
                                       HVX_Vector *out, uint32_t so, HVX_Vector *tmp) {
    for (uint32_t j = 0u; j < 8u; ++j) {
        const HVX_VectorPair a  = Q6_W_vshuff_VVR(in[(j + 16u) * si], in[j * si], -4);
        const HVX_VectorPair b  = Q6_W_vshuff_VVR(in[(j + 24u) * si], in[(j + 8u) * si], -4);
        const HVX_VectorPair c0 = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -4);
        const HVX_VectorPair c1 = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -4);
        tmp[4u * j]      = Q6_V_lo_W(c0); tmp[4u * j + 1u] = Q6_V_hi_W(c0);
        tmp[4u * j + 2u] = Q6_V_lo_W(c1); tmp[4u * j + 3u] = Q6_V_hi_W(c1);
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        const HVX_VectorPair p0 = Q6_W_vshuff_VVR(tmp[j + 16u], tmp[j], -4),      p1 = Q6_W_vshuff_VVR(tmp[j + 20u], tmp[j + 4u], -4);
        const HVX_VectorPair p2 = Q6_W_vshuff_VVR(tmp[j + 24u], tmp[j + 8u], -4), p3 = Q6_W_vshuff_VVR(tmp[j + 28u], tmp[j + 12u], -4);
        const HVX_VectorPair q0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p0), -4), q1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p0), -4);
        const HVX_VectorPair q2 = Q6_W_vshuff_VVR(Q6_V_lo_W(p3), Q6_V_lo_W(p1), -4), q3 = Q6_W_vshuff_VVR(Q6_V_hi_W(p3), Q6_V_hi_W(p1), -4);
        const HVX_VectorPair r0 = Q6_W_vshuff_VVR(Q6_V_lo_W(q2), Q6_V_lo_W(q0), -4), r1 = Q6_W_vshuff_VVR(Q6_V_hi_W(q2), Q6_V_hi_W(q0), -4);
        const HVX_VectorPair r2 = Q6_W_vshuff_VVR(Q6_V_lo_W(q3), Q6_V_lo_W(q1), -4), r3 = Q6_W_vshuff_VVR(Q6_V_hi_W(q3), Q6_V_hi_W(q1), -4);
        HVX_Vector *d = out + (size_t)j * 8u * so;
        d[0] = Q6_V_lo_W(r0); d[so] = Q6_V_hi_W(r0); d[2u * so] = Q6_V_lo_W(r1); d[3u * so] = Q6_V_hi_W(r1);
        d[4u * so] = Q6_V_lo_W(r2); d[5u * so] = Q6_V_hi_W(r2); d[6u * so] = Q6_V_lo_W(r3); d[7u * so] = Q6_V_hi_W(r3);
    }
}

#define HF_ATTN_H32(z) do {                                                                                   \
    for (int _s = 0; _s < 5; ++_s) {                                                                          \
        const HVX_VectorPair _w = Q6_W_vdeal_VVR(Q6_V_hi_W(z), Q6_V_lo_W(z), -2);                             \
        (z) = Q6_W_vcombine_VV(Q6_Vhf_vsub_VhfVhf(Q6_V_lo_W(_w), Q6_V_hi_W(_w)),                              \
                               Q6_Vhf_vadd_VhfVhf(Q6_V_lo_W(_w), Q6_V_hi_W(_w)));                             \
    }                                                                                                         \
} while (0)

#define HF_ATTN_H4_K(a, b, half) do {                                                                         \
    const HVX_Vector _p = Q6_Vhf_vadd_VhfVhf((a), (b)), _q = Q6_Vhf_vsub_VhfVhf((a), (b));                    \
    const HVX_Vector _pe = Q6_Vh_vshuffe_VhVh(_q, _p), _po = Q6_Vh_vshuffo_VhVh(_q, _p);                      \
    const HVX_Vector _u = Q6_Vhf_vadd_VhfVhf(_pe, _po), _v = Q6_Vhf_vsub_VhfVhf(_pe, _po);                    \
    (a) = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vshuffe_VhVh(_v, _u), (half));                                             \
    (b) = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vshuffo_VhVh(_v, _u), (half));                                             \
} while (0)

#define HF_ATTN_R4(a, b, c, d) do {                                                                           \
    const HVX_Vector _p = Q6_Vhf_vadd_VhfVhf(a, b), _q = Q6_Vhf_vsub_VhfVhf(a, b);                            \
    const HVX_Vector _r = Q6_Vhf_vadd_VhfVhf(c, d), _t = Q6_Vhf_vsub_VhfVhf(c, d);                            \
    (a) = Q6_Vhf_vadd_VhfVhf(_p, _r); (b) = Q6_Vhf_vadd_VhfVhf(_q, _t);                                       \
    (c) = Q6_Vhf_vsub_VhfVhf(_p, _r); (d) = Q6_Vhf_vsub_VhfVhf(_q, _t);                                       \
} while (0)

#define HF_ATTN_R2W(a, b) do {                                                                                \
    const HVX_Vector _e = Q6_Vh_vshuffe_VhVh(b, a), _o = Q6_Vh_vshuffo_VhVh(b, a);                            \
    (a) = Q6_Vhf_vadd_VhfVhf(_e, _o); (b) = Q6_Vhf_vsub_VhfVhf(_e, _o);                                       \
    m = Q6_Vhf_vmax_VhfVhf(m, Q6_Vhf_vmax_VhfVhf(Q6_V_vand_VV(a, absm), Q6_V_vand_VV(b, absm)));              \
} while (0)

static void hf_attn_k_mean_part(hf_attn_ctx_t *c, uint32_t h, uint32_t ith, uint32_t nth) {
    const uint32_t step = (c->L_img >= 64u) ? 8u : 1u;
    const uint32_t off  = (step == 8u) ? 4u : 0u;
    const uint32_t n    = c->L_img / step;
    const uint32_t s0   = (ith * n) / nth, s1 = ((ith + 1u) * n) / nth;
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector l0 = Q6_V_vzero(), h0 = l0, l1 = l0, h1 = l0;
    const uint8_t *base = c->k + ((size_t)h * c->L_k + c->exact_txt) * 256u;
    for (uint32_t s = s0; s < s1; ++s) {
        const HVX_Vector *row = (const HVX_Vector *)(base + (size_t)(s * step + off) * 256u);
        const HVX_VectorPair p0 = Q6_Wsf_vmpy_VhfVhf(row[0], one);
        const HVX_VectorPair p1 = Q6_Wsf_vmpy_VhfVhf(row[1], one);
        l0 = Q6_Vsf_vadd_VsfVsf(l0, Q6_V_lo_W(p0)); h0 = Q6_Vsf_vadd_VsfVsf(h0, Q6_V_hi_W(p0));
        l1 = Q6_Vsf_vadd_VsfVsf(l1, Q6_V_lo_W(p1)); h1 = Q6_Vsf_vadd_VsfVsf(h1, Q6_V_hi_W(p1));
    }
    c->th_kmu[ith][0] = l0; c->th_kmu[ith][1] = h0;
    c->th_kmu[ith][2] = l1; c->th_kmu[ith][3] = h1;
}

static void hf_attn_k_mean_reduce(hf_attn_ctx_t *c, uint32_t h) {
    const uint32_t step = (c->L_img >= 64u) ? 8u : 1u;
    const uint32_t n    = c->L_img / step;
    const float invn = (n > 0u) ? (1.0f / (float)n) : 0.0f;
    uint16_t *dst0 = (uint16_t *)&c->kmu[h & 1u][0];
    uint16_t *dst1 = (uint16_t *)&c->kmu[h & 1u][1];
    const uint32_t nth = c->env->n_hvx;
    for (uint32_t k = 0u; k < 32u; ++k) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t i = 0u; i < nth; ++i) {
            s0 += ((const float *)&c->th_kmu[i][0])[k];
            s1 += ((const float *)&c->th_kmu[i][1])[k];
            s2 += ((const float *)&c->th_kmu[i][2])[k];
            s3 += ((const float *)&c->th_kmu[i][3])[k];
        }
        dst0[2u * k]      = (uint16_t)hf_attn_f16_bits(s0 * invn);
        dst0[2u * k + 1u] = (uint16_t)hf_attn_f16_bits(s1 * invn);
        dst1[2u * k]      = (uint16_t)hf_attn_f16_bits(s2 * invn);
        dst1[2u * k + 1u] = (uint16_t)hf_attn_f16_bits(s3 * invn);
    }
}

static void hf_attn_pack_k_txt(hf_attn_ctx_t *c, uint32_t h, uint32_t ith, uint32_t nth) {
    const uint8_t *base = c->k + (size_t)h * c->L_k * 256u;
    uint8_t *dst = c->kt_txt[h & 1u];
    const HVX_Vector mu0 = c->kmu[h & 1u][0];
    const HVX_Vector mu1 = c->kmu[h & 1u][1];
    const uint32_t ntxt_t  = c->exact_txt >> 5;
    const uint32_t total_r = ntxt_t * 16u;
    for (uint32_t idx = ith; idx < total_r; idx += nth) {
        const uint32_t tt = idx >> 4;
        const uint32_t r  = idx & 15u;
        const uint8_t *tbase = base + (size_t)tt * 32u * 256u;
        uint8_t *tdst = dst + (size_t)tt * HF_ATTN_KT_BYTES;
        const HVX_Vector *re = (const HVX_Vector *)(tbase + (size_t)(2u * r) * 256u);
        const HVX_Vector *ro = (const HVX_Vector *)(tbase + (size_t)(2u * r + 1u) * 256u);
        HVX_Vector e0 = Q6_Vhf_vsub_VhfVhf(re[0], mu0), o0 = Q6_Vhf_vsub_VhfVhf(ro[0], mu0);
        HVX_Vector e1 = Q6_Vhf_vsub_VhfVhf(re[1], mu1), o1 = Q6_Vhf_vsub_VhfVhf(ro[1], mu1);
        const HVX_VectorPair p0 = Q6_W_vshuff_VVR(o0, e0, -2);
        const HVX_VectorPair p1 = Q6_W_vshuff_VVR(o1, e1, -2);
        ((HVX_Vector *)(tdst + 0u * 2048u))[r] = Q6_V_lo_W(p0);
        ((HVX_Vector *)(tdst + 1u * 2048u))[r] = Q6_V_hi_W(p0);
        ((HVX_Vector *)(tdst + 2u * 2048u))[r] = Q6_V_lo_W(p1);
        ((HVX_Vector *)(tdst + 3u * 2048u))[r] = Q6_V_hi_W(p1);
    }
}

static inline void hf_attn_tile_range(const hf_attn_ctx_t *c, uint32_t j, uint32_t ith, uint32_t nth,
                                      uint32_t *t0, uint32_t *t1) {
    const uint32_t a = (j * c->lk_img) / c->nk_rounds, b = ((j + 1u) * c->lk_img) / c->nk_rounds;
    *t0 = a + (ith * (b - a)) / nth;
    *t1 = a + ((ith + 1u) * (b - a)) / nth;
}

__attribute__((noinline)) static void hf_attn_k_pack_tiles(hf_attn_ctx_t *c, uint32_t h, uint32_t j,
                                                           uint32_t ith, uint32_t nth) {
    uint32_t t0, t1;
    hf_attn_tile_range(c, j, ith, nth, &t0, &t1);
    HVX_Vector *buf = c->tmp + ith * 128u;
    const HVX_Vector absm = Q6_Vh_vsplat_R(0x7FFF), half = Q6_Vh_vsplat_R(0x3800);
    const HVX_Vector mu0  = c->kmu[h & 1u][0], mu1 = c->kmu[h & 1u][1];

    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t g0 = t * 16u, g1 = HF_MIN((t + 1u) * 16u, c->L_img / 4u);
        const HVX_Vector *in = (const HVX_Vector *)(c->k + ((size_t)h * c->L_k + c->exact_txt + g0 * 4u) * 256u);
        HVX_Vector *out = buf;
        HVX_Vector mx0 = Q6_V_vzero(), mx1 = mx0;
        for (uint32_t g = g0; g < g1; ++g, in += 8, out += 8) {
            HVX_Vector r0 = Q6_Vhf_vsub_VhfVhf(in[0], mu0), r2 = Q6_Vhf_vsub_VhfVhf(in[2], mu0);
            HVX_Vector r4 = Q6_Vhf_vsub_VhfVhf(in[4], mu0), r6 = Q6_Vhf_vsub_VhfVhf(in[6], mu0);
            HVX_Vector r1 = Q6_Vhf_vsub_VhfVhf(in[1], mu1), r3 = Q6_Vhf_vsub_VhfVhf(in[3], mu1);
            HVX_Vector r5 = Q6_Vhf_vsub_VhfVhf(in[5], mu1), r7 = Q6_Vhf_vsub_VhfVhf(in[7], mu1);
            HVX_VectorPair z0 = Q6_W_vcombine_VV(r2, r0), w0 = Q6_W_vcombine_VV(r6, r4);
            HVX_VectorPair z1 = Q6_W_vcombine_VV(r3, r1), w1 = Q6_W_vcombine_VV(r7, r5);
            HF_ATTN_H32(z0); HF_ATTN_H32(w0); HF_ATTN_H32(z1); HF_ATTN_H32(w1);
            HVX_Vector a0 = Q6_V_lo_W(z0), a1 = Q6_V_hi_W(z0), a2 = Q6_V_lo_W(w0), a3 = Q6_V_hi_W(w0);
            HVX_Vector b0 = Q6_V_lo_W(z1), b1 = Q6_V_hi_W(z1), b2 = Q6_V_lo_W(w1), b3 = Q6_V_hi_W(w1);
            HF_ATTN_H4_K(a0, b0, half); HF_ATTN_H4_K(a1, b1, half);
            HF_ATTN_H4_K(a2, b2, half); HF_ATTN_H4_K(a3, b3, half);
            out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
            out[4] = b0; out[5] = b1; out[6] = b2; out[7] = b3;
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(a0, absm)); mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(a1, absm));
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(a2, absm)); mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(a3, absm));
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(b0, absm)); mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(b1, absm));
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(b2, absm)); mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(b3, absm));
        }
        const float kmax     = hf_attn_hmax_f16(Q6_Vhf_vmax_VhfVhf(mx0, mx1));
        const uint32_t inv_b = hf_attn_f16_bits(126.9f / HF_MAX(kmax, 1e-2f));
        const float inv_f    = hf_attn_f16_val(inv_b);
        c->ks[h & 1u][t]     = 1.0f / inv_f;
        c->koff_c[h & 1u][t] = (-32.0f * HF_ATTN_MID + 8.0f) * inv_f;
        c->koff_f[h & 1u][t] = (-32.0f * HF_ATTN_MID + 1.0f) * inv_f;

        const HVX_Vector inv = Q6_Vh_vsplat_R((int32_t)inv_b);
        const HVX_Vector off = hf_attn_splat_f16(1536.0f + 128.0f);
        const HVX_Vector *bin = buf;
        uint8_t *dbase = c->kb[h & 1u] + (size_t)t * 8192u;
        for (uint32_t g = g0; g < g1; ++g, bin += 8) {
            uint8_t *d = dbase + (size_t)(g & 15u) * 128u;
            for (uint32_t f = 0u; f < 2u; ++f) {
                const HVX_Vector z0 = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(bin[4u * f],      inv), off);
                const HVX_Vector z1 = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(bin[4u * f + 1u], inv), off);
                const HVX_Vector w0 = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(bin[4u * f + 2u], inv), off);
                const HVX_Vector w1 = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(bin[4u * f + 3u], inv), off);
                const HVX_VectorPair tp = Q6_W_vdeal_VVR(Q6_Vb_vshuffe_VbVb(w1, z1), Q6_Vb_vshuffe_VbVb(w0, z0), -2);
                *(HVX_Vector *)(d + (size_t)(2u * f) * 2048u)      = Q6_V_lo_W(tp);
                *(HVX_Vector *)(d + (size_t)(2u * f + 1u) * 2048u) = Q6_V_hi_W(tp);
            }
        }
        if (g1 < (t + 1u) * 16u) {
            const HVX_Vector vzp_b = Q6_Vb_vsplat_R(128);
            for (uint32_t g = g1; g < (t + 1u) * 16u; ++g) {
                uint8_t *d = dbase + (size_t)(g & 15u) * 128u;
                *(HVX_Vector *)(d + 0u * 2048u) = vzp_b;
                *(HVX_Vector *)(d + 1u * 2048u) = vzp_b;
                *(HVX_Vector *)(d + 2u * 2048u) = vzp_b;
                *(HVX_Vector *)(d + 3u * 2048u) = vzp_b;
            }
        }
    }
}

static void hf_attn_pack_v(hf_attn_ctx_t *c, uint32_t h, uint32_t t0, uint32_t t1, uint32_t ith, uint32_t nth) {
    HVX_Vector *tmp = c->tmp + ith * 128u, *buf = tmp + 32;
    const uint32_t a = t0 + (ith * (t1 - t0)) / nth, b = t0 + ((ith + 1u) * (t1 - t0)) / nth;
    for (uint32_t t = a; t < b; ++t) {
        const HVX_Vector *in = (const HVX_Vector *)(c->v + ((size_t)h * c->L_k + t * 32u) * 256u);
        for (uint32_t f = 0u; f < 2u; ++f) {
            hf_attn_transpose_w(in + f, 2u, buf, 1u, tmp);
            HVX_Vector *d0 = (HVX_Vector *)(c->vb[h & 1u] + ((size_t)(2u * f) * c->lt_k + t) * 2048u);
            HVX_Vector *d1 = (HVX_Vector *)(c->vb[h & 1u] + ((size_t)(2u * f + 1u) * c->lt_k + t) * 2048u);
            for (uint32_t i = 0u; i < 16u; ++i) { d0[i] = buf[i]; d1[i] = buf[16u + i]; }
        }
    }
}

__attribute__((noinline)) static void hf_attn_pack_q_col(hf_attn_ctx_t *c, uint32_t h, uint32_t col,
                                                         uint8_t *qw, uint8_t *qtw, uint8_t *sw, HVX_Vector *tmp) {
    HVX_Vector *x = tmp + 32;
    const HVX_Vector *in = (const HVX_Vector *)(c->q + ((size_t)h * c->L_q + col * 32u) * 256u);
    hf_attn_transpose_w(in, 2u, x, 1u, tmp);
    hf_attn_transpose_w(in + 1, 2u, x + 32, 1u, tmp);

    if (c->exact_txt > 0u) {
        HVX_Vector *qd = (HVX_Vector *)qtw;
        for (uint32_t i = 0u; i < 64u; ++i) qd[i] = x[i];
    }

    const HVX_Vector half = Q6_Vh_vsplat_R(0x3800);
    for (uint32_t i = 0u; i < 16u; ++i) {
        HVX_Vector a = x[i], b = x[i + 16u], e = x[i + 32u], f = x[i + 48u];
        HF_ATTN_R4(a, b, e, f);
        x[i]       = Q6_Vhf_vmpy_VhfVhf(a, half);
        x[i + 16u] = Q6_Vhf_vmpy_VhfVhf(b, half);
        x[i + 32u] = Q6_Vhf_vmpy_VhfVhf(e, half);
        x[i + 48u] = Q6_Vhf_vmpy_VhfVhf(f, half);
    }

    const HVX_Vector absm = Q6_Vh_vsplat_R(0x7FFF);
    HVX_Vector m = Q6_V_vzero();
    for (HVX_Vector *y = x; y < x + 64; y += 16) {
        HVX_Vector y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3], y4 = y[4], y5 = y[5], y6 = y[6], y7 = y[7];
        HVX_Vector y8 = y[8], y9 = y[9], ya = y[10], yb = y[11], yc = y[12], yd = y[13], ye = y[14], yf = y[15];
        HF_ATTN_R4(y0, y1, y2, y3); HF_ATTN_R4(y4, y5, y6, y7); HF_ATTN_R4(y8, y9, ya, yb); HF_ATTN_R4(yc, yd, ye, yf);
        HF_ATTN_R4(y0, y4, y8, yc); HF_ATTN_R4(y1, y5, y9, yd); HF_ATTN_R4(y2, y6, ya, ye); HF_ATTN_R4(y3, y7, yb, yf);
        HF_ATTN_R2W(y0, y1); HF_ATTN_R2W(y2, y3); HF_ATTN_R2W(y4, y5); HF_ATTN_R2W(y6, y7);
        HF_ATTN_R2W(y8, y9); HF_ATTN_R2W(ya, yb); HF_ATTN_R2W(yc, yd); HF_ATTN_R2W(ye, yf);
        y[0] = y0; y[1] = y1; y[2] = y2; y[3] = y3; y[4] = y4; y[5] = y5; y[6] = y6; y[7] = y7;
        y[8] = y8; y[9] = y9; y[10] = ya; y[11] = yb; y[12] = yc; y[13] = yd; y[14] = ye; y[15] = yf;
    }

    const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00);
    m = Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(m, Q6_Vh_vshuffo_VhVh(m, m)), hf_attn_splat_f16(1e-2f));
    const HVX_Vector mf  = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(m, one));
    HVX_Vector inv       = Q6_Vsf_vmpy_VsfVsf(hf_vsplat_f32(126.9f), hf_attn_recip_f32(mf));
    const HVX_Vector ih  = hf_attn_narrow_hi_lo(inv, inv);
    const HVX_Vector isq = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(ih, one)), sq = hf_attn_recip_f32(isq);
    const HVX_Vector off = hf_attn_splat_f16(1536.0f);
    const HVX_Vector ones = Q6_Vb_vsplat_R(1);
    HVX_Vector sum = Q6_V_vzero(), *w = (HVX_Vector *)qw;
    for (uint32_t i = 0u; i < 64u; i += 4u) {
        const HVX_Vector a = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x[i],      ih), off);
        const HVX_Vector b = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x[i + 1u], ih), off);
        const HVX_Vector e = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x[i + 2u], ih), off);
        const HVX_Vector f = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x[i + 3u], ih), off);
        const HVX_Vector p = Q6_Vb_vshuffe_VbVb(b, a), q = Q6_Vb_vshuffe_VbVb(f, e);
        w[i >> 1] = p; w[(i >> 1) + 1u] = q;
        sum = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(sum, ones, p), ones, q);
    }

    const HVX_Vector neg_sum = Q6_Vw_vsub_VwVw(Q6_V_vzero(), sum);
    const HVX_Vector wb_sym  = Q6_Vw_vasl_VwR(neg_sum, 7);
    const HVX_Vector rnd = Q6_V_vsplat_R(0x1000), ex = Q6_V_vsplat_R(103 << 10), lim = Q6_V_vsplat_R(3 << 10);
    const HVX_Vector cb  = Q6_V_vsplat_R((128 << 23) - (3 << 10));
    const float *ks_row  = c->ks[h & 1u];
    const float *koc_row = c->koff_c[h & 1u];
    const float *kof_row = c->koff_f[h & 1u];

    for (uint32_t j = 0u; j < c->nkc; ++j) {
        const HVX_Vector sc   = Q6_Vsf_vmpy_VsfVsf(sq, hf_vsplat_f32(0.5f * ks_row[j]));
        const HVX_Vector fw   = Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(sc, rnd), 13), ex), lim);
        const HVX_Vector in_c = Q6_Vw_vadd_VwVw(wb_sym, Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(isq, hf_vsplat_f32(koc_row[j]))));
        const HVX_Vector in_f = Q6_Vw_vadd_VwVw(wb_sym, Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(isq, hf_vsplat_f32(kof_row[j]))));
        HVX_Vector *d = (HVX_Vector *)(sw + (size_t)j * 512u);
        d[0] = Q6_Vw_vadd_VwVw(fw, cb); d[1] = in_c;
        d[2] = fw;                      d[3] = in_f;
    }
}

static __attribute__((noinline)) HVX_Vector hf_attn_exp_tiles_b2(
    const uint8_t *__restrict__ s_base, uint8_t *__restrict__ p_base, uint32_t n_tiles,
    HVX_Vector ref, HVX_Vector thr1, HVX_Vector thr2, HVX_Vector tab
) {
    const HVX_Vector v191 = Q6_Vb_vsplat_R((int32_t)191u);
    const HVX_Vector v192 = Q6_Vb_vsplat_R((int32_t)192u);
    const HVX_Vector v64  = Q6_Vb_vsplat_R(64);
    const int32_t coef    = (int32_t)0xFF40FF40;
    const int32_t mul64   = (int32_t)0x40404040;
    HVX_Vector a0 = Q6_V_vzero(), a1 = a0, a2 = a0, a3 = a0;

    for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
        const HVX_Vector *__restrict__ sc = (const HVX_Vector *)(s_base + (size_t)ti * 4096u);
        const HVX_Vector *__restrict__ sf = sc + 16;
        HVX_Vector *__restrict__ p        = (HVX_Vector *)(p_base + (size_t)ti * 4096u);
        for (uint32_t v = 0u; v < 16u; v += 2u) {
            const HVX_Vector cv0 = sc[v],      cv1 = sc[v + 1u];
            const HVX_Vector er0 = Q6_Vb_vsub_VbVb(sf[v],      ref);
            const HVX_Vector er1 = Q6_Vb_vsub_VbVb(sf[v + 1u], ref);

            const HVX_VectorPred q1_0 = Q6_Q_vcmp_gt_VubVub(cv0, thr1);
            const HVX_VectorPred q1_1 = Q6_Q_vcmp_gt_VubVub(cv1, thr1);
            const HVX_VectorPred q2_0 = Q6_Q_and_QQ(Q6_Q_not_Q(q1_0), Q6_Q_and_QQ(Q6_Q_vcmp_gt_VubVub(cv0, thr2), Q6_Q_vcmp_gt_VubVub(er0, v191)));
            const HVX_VectorPred q2_1 = Q6_Q_and_QQ(Q6_Q_not_Q(q1_1), Q6_Q_and_QQ(Q6_Q_vcmp_gt_VubVub(cv1, thr2), Q6_Q_vcmp_gt_VubVub(er1, v191)));

            const HVX_Vector em0 = Q6_V_vmux_QVV(q1_0, er0, Q6_V_vand_QV(q2_0, Q6_Vb_vsub_VbVb(er0, v192)));
            const HVX_Vector em1 = Q6_V_vmux_QVV(q1_1, er1, Q6_V_vand_QV(q2_1, Q6_Vb_vsub_VbVb(er1, v192)));
            const HVX_Vector t0  = Q6_Vb_vlut32_VbVbR_nomatch(em0, tab, 0);
            const HVX_Vector t1  = Q6_Vb_vlut32_VbVbR_nomatch(em1, tab, 0);
            const HVX_VectorPair pp0 = Q6_Wh_vmpyacc_WhVubRb(
                Q6_Wh_vmpa_WubRb(Q6_W_vcombine_VV(t0, em0), coef), Q6_V_vand_QV(q1_0, v64), mul64);
            const HVX_VectorPair pp1 = Q6_Wh_vmpyacc_WhVubRb(
                Q6_Wh_vmpa_WubRb(Q6_W_vcombine_VV(t1, em1), coef), Q6_V_vand_QV(q1_1, v64), mul64);

            const HVX_Vector plo0 = Q6_V_lo_W(pp0), phi0 = Q6_V_hi_W(pp0);
            const HVX_Vector plo1 = Q6_V_lo_W(pp1), phi1 = Q6_V_hi_W(pp1);
            p[2u * v]      = plo0; p[2u * v + 1u] = phi0;
            p[2u * v + 2u] = plo1; p[2u * v + 3u] = phi1;
            a0 = Q6_Vqf16_vadd_Vqf16Vhf(a0, plo0);
            a1 = Q6_Vqf16_vadd_Vqf16Vhf(a1, phi0);
            a2 = Q6_Vqf16_vadd_Vqf16Vhf(a2, plo1);
            a3 = Q6_Vqf16_vadd_Vqf16Vhf(a3, phi1);
        }
    }
    return Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(a0, a1), Q6_Vqf16_vadd_Vqf16Vqf16(a2, a3));
}

__attribute__((noinline)) static bool hf_attn_softmax_col(const hf_attn_ctx_t *c, uint8_t *blk, HVX_Vector *norm) {
    const uint32_t nv_img = c->L_img / 4u;
    const uint8_t *s_img  = blk + c->s_img_off;

    HVX_Vector m0 = Q6_V_vzero(), m1 = m0, m2 = m0, m3 = m0;
    for (uint32_t i = 0u; i < nv_img; i += 16u) {
        const HVX_Vector *s = (const HVX_Vector *)(s_img + (size_t)(i / 16u) * 4096u);
        const uint32_t n = HF_MIN(nv_img - i, 16u);
        for (uint32_t v = 0u; v < n; v += 4u) {
            m0 = Q6_Vub_vmax_VubVub(m0, s[v]);      m1 = Q6_Vub_vmax_VubVub(m1, s[v + 1u]);
            m2 = Q6_Vub_vmax_VubVub(m2, s[v + 2u]); m3 = Q6_Vub_vmax_VubVub(m3, s[v + 3u]);
        }
    }
    HVX_Vector m_img = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(m0, m1), Q6_Vub_vmax_VubVub(m2, m3));
    m_img = Q6_Vub_vmax_VubVub(Q6_Vb_vshuffe_VbVb(m_img, m_img), Q6_Vb_vshuffo_VbVb(m_img, m_img));
    m_img = Q6_Vub_vmax_VubVub(Q6_Vh_vshuffe_VhVh(m_img, m_img), Q6_Vh_vshuffo_VhVh(m_img, m_img));

    HVX_Vector tot   = Q6_V_vzero();
    HVX_Vector m_use = m_img;
    bool bad = false;

    const uint32_t ntxt_t = c->exact_txt >> 5;
    if (ntxt_t > 0u) {
        const uint32_t ntxt_vecs = ntxt_t * 16u;
        HVX_Vector *stxt = (HVX_Vector *)blk;
        HVX_Vector vmax_hf = Q6_Vh_vsplat_R(0xFBFFu);
        for (uint32_t r = 0u; r < ntxt_vecs; ++r) vmax_hf = Q6_Vhf_vmax_VhfVhf(vmax_hf, stxt[r]);
        const HVX_VectorPair mp  = hf_hmx_f16_to_f32pair(vmax_hf);
        const HVX_Vector m_txt_f = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(mp), Q6_V_hi_W(mp));

        const HVX_Vector x2    = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(m_txt_f, m_txt_f), hf_vsplat_f32(47.0f));
        const HVX_Vector xi    = Q6_Vw_equals_Vsf(x2);
        const HVX_VectorPred q_lt = Q6_Q_vcmp_gt_VsfVsf(x2, Q6_Vsf_equals_Vw(xi));
        const HVX_Vector mtc   = Q6_Vw_vadd_VwVw(xi, Q6_V_vand_QR(q_lt, 1));
        const HVX_Vector mtc_b = Q6_Vw_vsub_VwVw(mtc, Q6_V_vsplat_R(2 * HF_ATTN_BOOST_OCT));

        const HVX_Vector mi32 = Q6_V_vand_VV(m_img, Q6_V_vsplat_R(0xFF));
        const HVX_Vector M32  = Q6_Vw_vmax_VwVw(mi32, mtc_b);

        const HVX_VectorPred q_bad = Q6_Q_or_QQ(
            Q6_Q_or_QQ(Q6_Q_vcmp_gt_VwVw(mi32, Q6_V_vsplat_R(254)), Q6_Q_vcmp_gt_VwVw(M32, Q6_V_vsplat_R(254))),
            Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(20), M32));
        HVX_Vector fb = Q6_V_vand_QR(q_bad, -1);
        for (int s = 64; s >= 4; s >>= 1) fb = Q6_V_vor_VV(fb, Q6_V_vror_VR(fb, s));
        bad = Q6_R_vextract_VR(fb, 0) != 0;

        const HVX_Vector mc  = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(M32, Q6_V_vzero()), Q6_V_vsplat_R(255));
        const HVX_Vector m2b = Q6_V_vor_VV(mc, Q6_Vw_vasl_VwR(mc, 8));
        m_use = Q6_V_vor_VV(m2b, Q6_Vw_vasl_VwR(m2b, 16));

        const float psh = (float)HF_ATTN_PSHIFT_OCT;
        const HVX_Vector s_add = Q6_Vsf_vsub_VsfVsf(
            hf_vsplat_f32(23.5f + psh),
            Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(M32), hf_vsplat_f32(0.5f)));
        const HVX_Vector v_max_e = hf_vsplat_f32((float)HF_ATTN_BOOST_OCT + psh);
        for (uint32_t r = 0u; r < ntxt_vecs; ++r) {
            const HVX_VectorPair sf = hf_hmx_f16_to_f32pair(stxt[r]);
            const HVX_Vector elo = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sf), s_add), v_max_e);
            const HVX_Vector ehi = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sf), s_add), v_max_e);
            const HVX_Vector plo = hf_attn_exp2_clamped_f32(elo);
            const HVX_Vector phi = hf_attn_exp2_clamped_f32(ehi);
            stxt[r] = hf_attn_narrow_hi_lo(phi, plo);
            tot = Q6_Vsf_vadd_VsfVsf(tot, Q6_Vsf_vadd_VsfVsf(plo, phi));
        }
    } else {
        const HVX_Vector mi32 = Q6_V_vand_VV(m_img, Q6_V_vsplat_R(0xFF));
        const HVX_VectorPred q_bad = Q6_Q_or_QQ(
            Q6_Q_vcmp_gt_VwVw(mi32, Q6_V_vsplat_R(254)),
            Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(20), mi32));
        HVX_Vector fb = Q6_V_vand_QR(q_bad, -1);
        for (int s = 64; s >= 4; s >>= 1) fb = Q6_V_vor_VV(fb, Q6_V_vror_VR(fb, s));
        bad = Q6_R_vextract_VR(fb, 0) != 0;
    }

    uint8_t *p_base       = blk + (size_t)ntxt_t * 2048u;
    const HVX_Vector thr1 = Q6_Vub_vsub_VubVub_sat(m_use, Q6_Vb_vsplat_R(29));
    const HVX_Vector thr2 = Q6_Vub_vmax_VubVub(Q6_Vub_vsub_VubVub_sat(m_use, Q6_Vb_vsplat_R(44)), Q6_Vb_vsplat_R(1));
    const HVX_Vector ref  = Q6_Vb_vadd_VbVb(Q6_Vh_vasl_VhR(Q6_V_vand_VV(m_use, Q6_Vb_vsplat_R(0x1F)), 3), Q6_Vb_vsplat_R(24));
    const HVX_Vector tab  = *(const HVX_Vector *)hf_attn_tab_ex;
    const HVX_Vector one  = Q6_Vh_vsplat_R(0x3C00);
    const int32_t coef    = (int32_t)0xFF40FF40;

#define HF_ATTN_SUM(q) do {                                                                                   \
    const HVX_VectorPair _s = Q6_Wsf_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(q), one);                                \
    tot = Q6_Vsf_vadd_VsfVsf(tot, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(_s), Q6_V_hi_W(_s)));                          \
} while (0)

    const uint32_t full_tiles = nv_img / 16u;
    uint32_t done = 0u;
    while (done < full_tiles) {
        const uint32_t n = HF_MIN(full_tiles - done, 4u);
        const HVX_Vector a = hf_attn_exp_tiles_b2(s_img + (size_t)done * 4096u, p_base + (size_t)done * 4096u, n, ref, thr1, thr2, tab);
        HF_ATTN_SUM(a);
        done += n;
    }
    if (done * 16u < nv_img) {
        const HVX_Vector *sc = (const HVX_Vector *)(s_img + (size_t)done * 4096u), *sf = sc + 16;
        HVX_Vector *p = (HVX_Vector *)(p_base + (size_t)done * 4096u);
        const HVX_Vector v191 = Q6_Vb_vsplat_R((int32_t)191u);
        const HVX_Vector v192 = Q6_Vb_vsplat_R((int32_t)192u);
        const HVX_Vector v64  = Q6_Vb_vsplat_R(64);
        const int32_t mul64   = (int32_t)0x40404040;
        HVX_Vector a0 = Q6_V_vzero(), a1 = a0;
        const uint32_t rem = nv_img - done * 16u;
        for (uint32_t v = 0u; v < rem; ++v) {
            const HVX_Vector cv = sc[v];
            const HVX_Vector er = Q6_Vb_vsub_VbVb(sf[v], ref);
            const HVX_VectorPred q_b1 = Q6_Q_vcmp_gt_VubVub(cv, thr1);
            const HVX_VectorPred q_b2 = Q6_Q_and_QQ(Q6_Q_not_Q(q_b1), Q6_Q_and_QQ(Q6_Q_vcmp_gt_VubVub(cv, thr2), Q6_Q_vcmp_gt_VubVub(er, v191)));
            const HVX_Vector em = Q6_V_vmux_QVV(q_b1, er, Q6_V_vand_QV(q_b2, Q6_Vb_vsub_VbVb(er, v192)));
            const HVX_Vector t  = Q6_Vb_vlut32_VbVbR_nomatch(em, tab, 0);
            const HVX_VectorPair pp = Q6_Wh_vmpyacc_WhVubRb(
                Q6_Wh_vmpa_WubRb(Q6_W_vcombine_VV(t, em), coef), Q6_V_vand_QV(q_b1, v64), mul64);
            const HVX_Vector plo = Q6_V_lo_W(pp), phi = Q6_V_hi_W(pp);
            p[2u * v] = plo; p[2u * v + 1u] = phi;
            a0 = Q6_Vqf16_vadd_Vqf16Vhf(a0, plo);
            a1 = Q6_Vqf16_vadd_Vqf16Vhf(a1, phi);
        }
        HF_ATTN_SUM(Q6_Vqf16_vadd_Vqf16Vqf16(a0, a1));
    }
#undef HF_ATTN_SUM

    tot = Q6_Vsf_vmax_VsfVsf(tot, hf_vsplat_f32(1e-30f));
    norm[0] = hf_attn_narrow_hi_lo(Q6_V_vzero(), hf_attn_recip_f32(tot));
    norm[1] = Q6_V_vzero();
    return bad;
}

static void hf_attn_finish_col(hf_attn_ctx_t *c, uint32_t h, uint32_t col, const uint8_t *ob, HVX_Vector *tmp) {
    const uint32_t so = c->o_row ? (2u * c->o_row) : 2u;
    const size_t base = c->o_row ? ((size_t)col * 32u * c->o_row + h) : ((size_t)h * c->L_q + col * 32u);
    HVX_Vector *out = (HVX_Vector *)(c->o + base * 256u);
    hf_attn_transpose_w((const HVX_Vector *)ob, 1u, out, so, tmp);
    hf_attn_transpose_w((const HVX_Vector *)(ob + 4096u), 1u, out + 1, so, tmp);
}

static inline void hf_attn_hmx_pv_col(const hf_attn_ctx_t *c, const uint8_t *v, const uint8_t *p,
                                      const uint8_t *norm, uint8_t *o) {
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)norm) : "memory");
    for (uint32_t d = 0u; d < 4u; ++d) {
        const uint8_t *a = v + (size_t)d * c->lt_k * 2048u, *w = p;
        for (uint32_t rem = c->lt_k; rem > 0u;) {
            const uint32_t n = hf_hmx_safe_chunk(a, 2048u, w, 2048u, rem);
            asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                         :: "r"(2048u * n - 1u), "r"(a), "r"(w) : "memory");
            a += (size_t)n * 2048u; w += (size_t)n * 2048u; rem -= n;
        }
        asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + (size_t)d * 2048u), "r"(0u) : "memory");
    }
}

static inline void hf_attn_hmx_qk_col(const hf_attn_ctx_t *c, const uint8_t *kt_txt, const uint8_t *k_img,
                                      const uint8_t *q_i8, const uint8_t *q_f16, const uint8_t *sw, uint8_t *s_blk) {
    const uint32_t ntxt_t = c->exact_txt >> 5;
    if (ntxt_t > 0u) {
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)c->unit_f16) : "memory");
        asm volatile("mxclracc.hf\n" ::: "memory");
        for (uint32_t tt = 0u; tt < ntxt_t; ++tt) {
            const uint8_t *ap = kt_txt + (size_t)tt * HF_ATTN_KT_BYTES;
            const uint8_t *wp = q_f16;
            for (uint32_t rem = 4u; rem > 0u;) {
                const uint32_t n = hf_hmx_safe_chunk(ap, 2048u, wp, 2048u, rem);
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(2048u * n - 1u), "r"(ap), "r"(wp) : "memory");
                ap += (size_t)n * 2048u; wp += (size_t)n * 2048u; rem -= n;
            }
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(s_blk + (size_t)tt * 2048u), "r"(0u) : "memory");
        }
        asm volatile("mxclracc\n" ::: "memory");
    }
    uint8_t *s = s_blk + c->s_img_off;
    for (uint32_t j = 0u; j < c->nkc; ++j) {
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(sw + (size_t)j * 512u) | 0u) : "memory");
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(sw + (size_t)j * 512u + 256u) | 1u) : "memory");
        for (uint32_t i = c->kc[j]; i < c->kc[j + 1u]; ++i, s += 4096u) {
            asm volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                         :: "r"(k_img + (size_t)i * 8192u), "r"(8191u), "r"(q_i8), "r"(4095u) : "memory");
            asm volatile("cvt.ub = acc(%0)\n" :: "r"(0x8001u) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(s), "r"(0u) : "memory");
            asm volatile("cvt.ub = acc(%0)\n" :: "r"(0x9002u) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(s + 2048u), "r"(0u) : "memory");
        }
    }
}

static void hf_attn_hvx_round(uint32_t ith, uint32_t nth, void *arg) {
    const hf_attn_round_t *r = &((const hf_attn_step_t *)arg)->cur;
    hf_attn_ctx_t *c = r->c;
    const uint32_t f0 = (ith * c->br) / nth, f1 = ((ith + 1u) * c->br) / nth;

    if (r->fin >= 0) {
        for (uint32_t i = f0; i < f1; ++i) {
            const uint32_t g = (uint32_t)r->fin * c->br + i;
            if (g < c->N) hf_attn_finish_col(c, g / c->lt_q, g % c->lt_q,
                                             c->ob[r->fin & 1] + (size_t)i * HF_ATTN_COL_O, c->tmp + ith * 128u);
        }
    }
    if (r->soft >= 0) {
        for (uint32_t i = f0; i < f1; ++i) {
            const uint32_t g = (uint32_t)r->soft * c->br + i;
            if (g < c->N && hf_attn_softmax_col(c, c->sp[r->soft & 1] + (size_t)i * c->col_s,
                                                (HVX_Vector *)(c->nw[r->soft & 1] + (size_t)i * HF_ATTN_COL_N))) {
                c->bad[g / c->lt_q] = 1u;
            }
        }
    }
    if (r->kmh >= 0)   hf_attn_k_mean_part(c, (uint32_t)r->kmh, ith, nth);
    if (r->ktxth >= 0) hf_attn_pack_k_txt(c, (uint32_t)r->ktxth, ith, nth);
    if (r->kah >= 0)   hf_attn_k_pack_tiles(c, (uint32_t)r->kah, (uint32_t)r->kaj, ith, nth);
    if (r->vh >= 0)    hf_attn_pack_v(c, (uint32_t)r->vh, r->vt0, r->vt1, ith, nth);
    if (r->packq >= 0) {
        for (uint32_t i = f0; i < f1; ++i) {
            const uint32_t g = (uint32_t)r->packq * c->br + i;
            if (g < c->N) {
                const uint32_t b = (uint32_t)r->packq & 1u;
                hf_attn_pack_q_col(c, g / c->lt_q, g % c->lt_q,
                                   c->qw[b] + (size_t)i * HF_ATTN_COL_Q,
                                   c->exact_txt ? (c->qtw[b] + (size_t)i * HF_ATTN_COL_QT) : NULL,
                                   c->sw[b] + (size_t)i * c->col_w,
                                   c->tmp + ith * 128u);
            }
        }
    }
}

static void hf_attn_hmx_round(void *arg) {
    const hf_attn_round_t *r = &((const hf_attn_step_t *)arg)->cur;
    hf_attn_ctx_t *c = r->c;
    if (r->pv >= 0) {
        asm volatile("mxclracc.hf\n" ::: "memory");
        const uint32_t b = (uint32_t)r->pv & 1u;
        for (uint32_t i = 0u; i < c->br; ++i) {
            const uint32_t g = (uint32_t)r->pv * c->br + i;
            if (g >= c->N) break;
            hf_attn_hmx_pv_col(c, c->vb[(g / c->lt_q) & 1u], c->sp[b] + (size_t)i * c->col_s,
                               c->nw[b] + (size_t)i * HF_ATTN_COL_N, c->ob[b] + (size_t)i * HF_ATTN_COL_O);
        }
    }
    if (r->qk >= 0) {
        asm volatile("mxclracc\n" ::: "memory");
        const uint32_t b = (uint32_t)r->qk & 1u;
        for (uint32_t i = 0u; i < c->br; ++i) {
            const uint32_t g = (uint32_t)r->qk * c->br + i;
            if (g >= c->N) break;
            const uint32_t hb = (g / c->lt_q) & 1u;
            hf_attn_hmx_qk_col(c, c->exact_txt ? c->kt_txt[hb] : NULL, c->kb[hb],
                               c->qw[b] + (size_t)i * HF_ATTN_COL_Q,
                               c->exact_txt ? (c->qtw[b] + (size_t)i * HF_ATTN_COL_QT) : NULL,
                               c->sw[b] + (size_t)i * c->col_w,
                               c->sp[b] + (size_t)i * c->col_s);
        }
    }
}

#define HF_ATTN_F(h) ((int32_t)(((h) * c->lt_q) / c->br))
#define HF_ATTN_E(h) ((int32_t)((((h) + 1u) * c->lt_q - 1u) / c->br))

static void hf_attn_plan(hf_attn_ctx_t *c, int32_t r, hf_attn_round_t *t) {
    const int32_t NS = (int32_t)c->NS, nkr = (int32_t)c->nk_rounds;
    memset(t, 0xFF, sizeof(*t));
    t->c = c;
    if (r - 2 >= 0 && r - 2 < NS) t->fin   = r - 2;
    if (r     >= 0 && r     < NS) t->soft  = r;
    if (r + 2 >= 0 && r + 2 < NS) t->packq = r + 2;
    if (r - 1 >= 0 && r - 1 < NS) t->pv    = r - 1;
    if (r + 1 >= 0 && r + 1 < NS) t->qk    = r + 1;

    while (c->hm < c->H && r > HF_ATTN_F(c->hm) - 3 - nkr) ++c->hm;
    if (c->hm < c->H && r == HF_ATTN_F(c->hm) - 3 - nkr) t->kmh = (int32_t)c->hm;

    while (c->hq < c->H && r > HF_ATTN_F(c->hq) - 3) ++c->hq;
    for (uint32_t h = c->hq; h < c->H && h < c->hq + 2u; ++h) {
        const int32_t j = r - (HF_ATTN_F(h) - 1 - nkr);
        if (j + 1 >= 0 && j + 1 < nkr) {
            t->kah = (int32_t)h; t->kaj = j + 1;
            if (c->exact_txt > 0u && j + 1 == 0) t->ktxth = (int32_t)h;
        }
    }
    while (c->hv < c->H && r > HF_ATTN_F(c->hv)) ++c->hv;
    if (c->hv < c->H) {
        const uint32_t h = c->hv;
        const int32_t b = HF_ATTN_F(h);
        const int32_t a = h >= 2u ? HF_ATTN_E(h - 2u) + 2 : (h == 1u ? HF_ATTN_F(0u) + 1 : -(nkr + 2));
        const int32_t s = b - 2 - nkr, before = HF_MAX(s - a, 0);
        const bool avoid = b - 2 >= a;
        const int32_t n = avoid ? before + 3 : b - a + 1;
        const int32_t i = !avoid ? r - a : (r < s ? r - a : (r >= b - 2 ? before + r - (b - 2) : -1));
        if (r >= a && i >= 0) {
            t->vh  = (int32_t)h;
            t->vt0 = (uint32_t)((i * (int32_t)c->lt_k) / n);
            t->vt1 = (uint32_t)(((i + 1) * (int32_t)c->lt_k) / n);
        }
    }
}

typedef struct {
    const __fp16 *Q, *K, *V;
    __fp16       *O;
    float        *scr;
    uint32_t      h, L_q, L_k, o_row;
} hf_attn_redo_ctx_t;

static void hf_attn_redo_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_attn_redo_ctx_t *r = (const hf_attn_redo_ctx_t *)arg;
    const uint32_t L_q = r->L_q, L_k = r->L_k;
    float *scores = r->scr + (size_t)ith * HF_ALIGN_UP(L_k, 32u);

    for (uint32_t q = ith; q < L_q; q += nth) {
        const HVX_Vector *qrow = (const HVX_Vector *)(r->Q + (size_t)q * 128u);
        const HVX_VectorPair qp0 = hf_attn_seq_f16_to_f32pair(qrow[0]);
        const HVX_VectorPair qp1 = hf_attn_seq_f16_to_f32pair(qrow[1]);
        const HVX_Vector q0 = Q6_V_lo_W(qp0), q1 = Q6_V_hi_W(qp0), q2 = Q6_V_lo_W(qp1), q3 = Q6_V_hi_W(qp1);

        float smax = -1e30f;
        for (uint32_t k = 0u; k < L_k; ++k) {
            const HVX_Vector *krow = (const HVX_Vector *)(r->K + (size_t)k * 128u);
            const HVX_VectorPair kp0 = hf_attn_seq_f16_to_f32pair(krow[0]);
            const HVX_VectorPair kp1 = hf_attn_seq_f16_to_f32pair(krow[1]);
            HVX_Vector acc = Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q0, Q6_V_lo_W(kp0)), Q6_Vsf_vmpy_VsfVsf(q1, Q6_V_hi_W(kp0))),
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q2, Q6_V_lo_W(kp1)), Q6_Vsf_vmpy_VsfVsf(q3, Q6_V_hi_W(kp1))));
            float s = hf_attn_hsum_f32(acc);
            scores[k] = s;
            if (s > smax) smax = s;
        }
        const HVX_Vector vm = hf_vsplat_f32(smax);
        HVX_Vector vtot = Q6_V_vzero();
        for (uint32_t k = 0u; k < L_k; k += 32u) {
            HVX_Vector d = Q6_Vsf_vsub_VsfVsf(hf_load_u(scores + k), vm);
            HVX_Vector p = hf_attn_exp2_fast_f32(d);
            p = Q6_V_vand_QV(Q6_Q_vcmp_gt_VsfVsf(d, hf_vsplat_f32(-125.0f)), p);
            hf_store_u(scores + k, p);
            vtot = Q6_Vsf_vadd_VsfVsf(vtot, p);
        }
        const float inv_tot = 1.0f / HF_MAX(hf_attn_hsum_f32(vtot), 1e-30f);
        HVX_Vector o0 = Q6_V_vzero(), o1 = o0, o2 = o0, o3 = o0;
        for (uint32_t k = 0u; k < L_k; ++k) {
            const float pk = scores[k];
            if (pk == 0.0f) continue;
            const HVX_Vector vp = hf_vsplat_f32(pk);
            const HVX_Vector *vrow = (const HVX_Vector *)(r->V + (size_t)k * 128u);
            const HVX_VectorPair vp0 = hf_attn_seq_f16_to_f32pair(vrow[0]);
            const HVX_VectorPair vp1 = hf_attn_seq_f16_to_f32pair(vrow[1]);
            o0 = Q6_Vsf_vadd_VsfVsf(o0, Q6_Vsf_vmpy_VsfVsf(vp, Q6_V_lo_W(vp0)));
            o1 = Q6_Vsf_vadd_VsfVsf(o1, Q6_Vsf_vmpy_VsfVsf(vp, Q6_V_hi_W(vp0)));
            o2 = Q6_Vsf_vadd_VsfVsf(o2, Q6_Vsf_vmpy_VsfVsf(vp, Q6_V_lo_W(vp1)));
            o3 = Q6_Vsf_vadd_VsfVsf(o3, Q6_Vsf_vmpy_VsfVsf(vp, Q6_V_hi_W(vp1)));
        }
        const HVX_Vector vi = hf_vsplat_f32(inv_tot);
        o0 = Q6_Vsf_vmpy_VsfVsf(o0, vi); o1 = Q6_Vsf_vmpy_VsfVsf(o1, vi);
        o2 = Q6_Vsf_vmpy_VsfVsf(o2, vi); o3 = Q6_Vsf_vmpy_VsfVsf(o3, vi);
        const size_t obase = r->o_row ? ((size_t)q * r->o_row + r->h) * 128u : ((size_t)r->h * L_q + q) * 128u;
        HVX_Vector *dst = (HVX_Vector *)(r->O + obase);
        dst[0] = hf_attn_f32pair_to_seq_f16(o0, o1);
        dst[1] = hf_attn_f32pair_to_seq_f16(o2, o3);
    }
}

static int hf_op_attn_v6_lossless(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    static hf_attn_ctx_t ctx;
    hf_attn_ctx_t *c = &ctx;
    memset(c, 0, sizeof(*c));

    const uint32_t L_q      = d->m;
    const uint32_t L_k      = d->n ? d->n : d->m;
    const uint32_t H        = d->param[0];
    const uint32_t o_row    = d->param[2] & 0xFFFFu;
    const uint32_t p2_txt   = (d->param[2] >> 16) & 0xFFFFu;
    const uint32_t req_txt  = p2_txt ? p2_txt : d->reserved[0];
    const bool     expl_txt = (d->flags & HF_FLAG_EXT_ATTN_EXACT_TXT) != 0u;
    const uint32_t nth      = env->n_hvx;

    if ((L_q & 31u) || (L_k & 31u) || L_q < 32u || L_k < HF_ATTN_MIN_L || H < 1u || H > HF_ATTN_MAX_H ||
        nth < 1u || nth > 8u || !env->hmx_start || !env->hmx_wait) {
        return -1;
    }

    uint32_t exact_txt = 0u;
    if (req_txt == HF_ATTN_EXACT_TXT_NONE) {
        exact_txt = 0u;
    } else if (expl_txt) {
        exact_txt = req_txt ? (uint32_t)HF_ALIGN_UP(req_txt, 32u) : 0u;
    } else if (req_txt != 0u) {
        exact_txt = (uint32_t)HF_ALIGN_UP(req_txt, 32u);
    } else {

        exact_txt = (L_k >= 64u) ? 32u : 0u;
    }
    if (exact_txt >= L_k || (exact_txt >> 5) > HF_ATTN_MAX_TXT_T) return -4;

    c->env       = env;
    c->H         = H;
    c->L_q       = L_q;
    c->L_k       = L_k;
    c->lt_q      = L_q / 32u;
    c->lt_k      = L_k / 32u;
    c->o_row     = o_row;
    c->q         = (const uint8_t *)(uintptr_t)d->va_a;
    c->k         = (const uint8_t *)(uintptr_t)d->va_b;
    c->v         = (const uint8_t *)(uintptr_t)d->va_b2;
    c->o         = (uint8_t *)(uintptr_t)d->va_c;
    c->exact_txt = exact_txt;
    c->L_img     = L_k - c->exact_txt;
    c->lk_img    = (c->L_img + 63u) / 64u;
    if (c->lk_img < 1u || c->lk_img > HF_ATTN_MAX_KT) return -2;

    const uint32_t ntxt_t = c->exact_txt >> 5;
    c->s_img_off = HF_ALIGN_UP((size_t)ntxt_t * 2048u + 4096u, 4096u);
    c->col_s     = c->s_img_off + (size_t)c->lk_img * 4096u;
    c->col_w     = (size_t)c->lk_img * 512u;

    const size_t kt_b   = (size_t)ntxt_t * HF_ATTN_KT_BYTES;
    const size_t kbytes = (size_t)c->lk_img * 8192u;
    const size_t vbytes = (size_t)c->lt_k * 8192u;
    const size_t qt_col = ntxt_t ? HF_ATTN_COL_QT : 0u;

    c->N = H * c->lt_q;
    bool br_ok = false;
    for (uint32_t try_br = 2u * nth; try_br >= 1u;) {
        c->br = try_br;
        int32_t gap = 1000;
        for (uint32_t h = 2u; h < H; ++h) gap = HF_MIN(gap, HF_ATTN_F(h) - HF_ATTN_E(h - 2u));
        if (H == 2u) gap = HF_ATTN_F(1u);
        if (H == 1u) gap = 10;
        if (gap >= 3) {
            c->nkc       = c->lk_img;
            c->nk_rounds = (uint32_t)HF_MIN(4, gap - 2);
            if (c->nk_rounds >= 1u) {
                const size_t need = 8192u + 2u * (HF_ALIGN_UP(kt_b, 8192u) + HF_ALIGN_UP(kbytes, 8192u) + HF_ALIGN_UP(vbytes, 8192u)
                                                + HF_ALIGN_UP((size_t)c->br * c->col_s, 8192u)
                                                + HF_ALIGN_UP((size_t)c->br * HF_ATTN_COL_Q, 8192u)
                                                + (qt_col ? HF_ALIGN_UP((size_t)c->br * qt_col, 8192u) : 0u)
                                                + HF_ALIGN_UP((size_t)c->br * HF_ATTN_COL_O, 8192u)
                                                + HF_ALIGN_UP((size_t)c->br * c->col_w, 8192u)
                                                + HF_ALIGN_UP((size_t)c->br * HF_ATTN_COL_N, 8192u))
                                  + HF_ALIGN_UP((size_t)nth * 16384u, 8192u);
                if (need <= env->vtcm_size - 16384u) { br_ok = true; break; }
            }
        }
        if (try_br > nth) try_br = nth;
        else if (try_br >= 4u) try_br -= 2u;
        else if (try_br > 1u) try_br = 1u;
        else break;
    }
    if (!br_ok) return -3;

    c->NS = (c->N + c->br - 1u) / c->br;
    for (uint32_t j = 0u; j <= c->nkc; ++j) c->kc[j] = j;

    uint8_t *p = (uint8_t *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 8192u);
#define HF_ATTN_TAKE(dst, n) do { (dst) = (void *)p; p += HF_ALIGN_UP((n), 8192u); } while (0)
    HF_ATTN_TAKE(c->unit_f16, 256u);
    hf_attn_init_scale_f16(c->unit_f16, 0x3C00u);
    for (uint32_t b = 0u; b < 2u; ++b) {
        if (kt_b) HF_ATTN_TAKE(c->kt_txt[b], kt_b);
        HF_ATTN_TAKE(c->kb[b], kbytes);
        HF_ATTN_TAKE(c->vb[b], vbytes);
        HF_ATTN_TAKE(c->sp[b], (size_t)c->br * c->col_s);
        HF_ATTN_TAKE(c->qw[b], (size_t)c->br * HF_ATTN_COL_Q);
        if (qt_col) HF_ATTN_TAKE(c->qtw[b], (size_t)c->br * qt_col);
        HF_ATTN_TAKE(c->ob[b], (size_t)c->br * HF_ATTN_COL_O);
        HF_ATTN_TAKE(c->sw[b], (size_t)c->br * c->col_w);
        HF_ATTN_TAKE(c->nw[b], (size_t)c->br * HF_ATTN_COL_N);
    }
    HF_ATTN_TAKE(c->tmp, (size_t)nth * 16384u);
#undef HF_ATTN_TAKE

    hf_attn_step_t step_s;
    int32_t r = -((int32_t)c->nk_rounds + 3);
    hf_attn_plan(c, r, &step_s.cur);
    for (; r < (int32_t)c->NS + 2; ++r) {
        hf_attn_plan(c, r + 1, &step_s.next);
        const bool hmx = (step_s.cur.pv >= 0 || step_s.cur.qk >= 0);
        if (hmx) env->hmx_start(env, hf_attn_hmx_round, &step_s);
        env->run_hvx(env, hf_attn_hvx_round, &step_s);
        if (hmx) env->hmx_wait(env);
        if (step_s.cur.kmh >= 0) hf_attn_k_mean_reduce(c, (uint32_t)step_s.cur.kmh);
        step_s.cur = step_s.next;
    }

    uint32_t nbad = 0u;
    for (uint32_t h = 0u; h < H; ++h) {
        if (!c->bad[h]) continue;
        ++nbad;
        hf_attn_redo_ctx_t rc;
        rc.Q     = (const __fp16 *)(uintptr_t)d->va_a + (size_t)h * L_q * 128u;
        rc.K     = (const __fp16 *)(uintptr_t)d->va_b + (size_t)h * L_k * 128u;
        rc.V     = (const __fp16 *)(uintptr_t)d->va_b2 + (size_t)h * L_k * 128u;
        rc.O     = (__fp16 *)(uintptr_t)d->va_c;
        rc.scr   = (float *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 128u);
        rc.h     = h;
        rc.L_q   = L_q;
        rc.L_k   = L_k;
        rc.o_row = o_row;
        env->run_hvx(env, hf_attn_redo_worker, &rc);
    }

    if (st) {
        st->ops_done    = 4ULL * H * L_q * L_k * 128u;
        st->route_taken = 64u;
        st->extra[0]    = c->br;
        st->extra[1]    = c->NS;
        st->extra[2]    = nbad;
        st->extra[3]    = c->exact_txt;
    }
    return 0;
}

#endif
