#ifndef HF_ATTN_V7_DSP_H
#define HF_ATTN_V7_DSP_H

#include "hf_hetero_abi.h"
#include "hf_hw_primitives.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef HF_ON_QURT
#include <HAP_perf.h>
static inline uint64_t hf_v7_pcycles(void) { return HAP_perf_get_pcycles(); }
#else
static inline uint64_t hf_v7_pcycles(void) {
    uint64_t c = 0;
    asm volatile("%0 = pcycle" : "=r"(c));
    return c;
}
#endif

#define HF_V7_MAX_H         64u
#define HF_V7_MAX_KT        80u
#define HF_V7_MAX_TXT_T     16u
#define HF_V7_SG            4u
#define HF_V7_LADDER_RUNS   24u
#define HF_V7_COL_Q         4096u
#define HF_V7_COL_QT        8192u
#define HF_V7_COL_O_F16     8192u
#define HF_V7_COL_O_I8      24576u
#define HF_V7_COL_N         256u
#define HF_V7_KT_BYTES      8192u
#define HF_V7_MID           40
#define HF_V7_PSHIFT_OCT    0u
#define HF_V7_BOOST_OCT     6
#define HF_V7_MIN_L         64u
#define HF_V7_MAX_BR        16u

#ifndef HF_FLAG_EXT_ATTN_EXACT_TXT
#define HF_FLAG_EXT_ATTN_EXACT_TXT   (1u << 22)
#endif
#ifndef HF_FLAG_EXT_ATTN_PREPACKED_V
#define HF_FLAG_EXT_ATTN_PREPACKED_V (1u << 26)
#endif
#ifndef HF_ATTN_EXACT_TXT_NONE
#define HF_ATTN_EXACT_TXT_NONE       0xFFFFu
#endif

#define HF_V7_F_I8_PV          (1u << 0)
#define HF_V7_F_NO_ZERO_SKIP   (1u << 1)
#define HF_V7_F_NKC64          (1u << 2)
#define HF_V7_F_KLADDER_SQRT2  (1u << 3)
#define HF_V7_F_H128           (1u << 4)
#define HF_V7_F_NO_L2FETCH     (1u << 5)
#define HF_V7_F_THR_12OCT      (1u << 6)
#define HF_V7_F_PREPACKED_V    (1u << 7)
#define HF_V7_F_PROF           (1u << 31)

#ifndef HF_ROUTE_ATTN_V7_DSP
#define HF_ROUTE_ATTN_V7_DSP   81u
#endif

static inline uint32_t hf_v7_f16_bits(float f) {
    const uint32_t u = hf_f32_bits(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int32_t  h = (int32_t)(((u & 0x7FFFFFFFu) + 0x1000u) >> 13) - (112 << 10);
    if (h < 0x400) return s;
    return s | (h > 0x7BFF ? 0x7BFFu : (uint32_t)h);
}

static inline float hf_v7_f16_val(uint32_t h) {
    union { uint32_t u; float f; } x;
    x.u = ((h & 0x8000u) << 16) | (((h & 0x7FFFu) << 13) + (112u << 23));
    return x.f;
}

static inline HVX_Vector hf_v7_splat_f16(float f) {
    return Q6_Vh_vsplat_R((int32_t)hf_v7_f16_bits(f));
}

static inline HVX_Vector hf_v7_narrow_hi_lo(HVX_Vector hi, HVX_Vector lo) {
    return Q6_Vhf_vcvt_VsfVsf(lo, hi);
}

static inline HVX_VectorPair hf_v7_seq_f16_to_f32pair(HVX_Vector v_seq) {
    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_seq), Q6_Vh_vsplat_R(0x3C00));
}

static inline HVX_Vector hf_v7_f32pair_to_seq_f16(HVX_Vector v0, HVX_Vector v1) {
    return Q6_Vh_vdeal_Vh(hf_f32pair_to_hmx_f16(v0, v1));
}

static inline float hf_v7_hsum_f32(HVX_Vector v) {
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

static inline float hf_v7_hmax_f16(HVX_Vector v) {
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

static inline void hf_v7_init_scale_f16(uint8_t *scl_256b, uint16_t f16_val) {
    volatile uint32_t *p = (volatile uint32_t *)scl_256b;
    for (uint32_t i = 0; i < 32u; ++i) {
        p[i]       = (uint32_t)f16_val;
        p[32u + i] = 0u;
    }
}

static inline void hf_v7_l2fetch(const void *p, uint32_t width, uint32_t stride, uint32_t height) {
    const uint64_t ctl = ((uint64_t)stride << 32) | ((uint64_t)width << 16) | height;
    asm volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctl));
}

static const uint32_t hf_v7_rcp31_lut[33] = {
    0u,
    0x80000000u, 0x40000000u, 0x2AAAAAABu, 0x20000000u,
    0x1999999Au, 0x15555556u, 0x12492493u, 0x10000000u,
    0x0E38E38Fu, 0x0CCCCCCDu, 0x0BA2E8BBu, 0x0AAAAAABu,
    0x09D89D8Au, 0x0924924Au, 0x08888889u, 0x08000000u,
    0x07878788u, 0x071C71C8u, 0x06BCA1B0u, 0x06666667u,
    0x06186187u, 0x05D1745Eu, 0x0590B217u, 0x05555556u,
    0x051EB852u, 0x04EC4EC5u, 0x04BDA130u, 0x04924925u,
    0x0469EE59u, 0x04444445u, 0x04210843u, 0x04000000u
};

static inline uint32_t hf_v7_compute_rcp31(uint32_t d) {
    if (d <= 32u) return hf_v7_rcp31_lut[d];

    uint64_t rem = (1ULL << 31) + (uint64_t)d - 1ULL;
    uint32_t q = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        const uint64_t sub = ((uint64_t)d) << bit;
        if (rem >= sub) {
            rem -= sub;
            q |= (1u << bit);
        }
    }
    return q;
}

static inline uint32_t hf_v7_div_mul31(uint32_t n, uint32_t m31) {
    return (uint32_t)(((uint64_t)n * (uint64_t)m31) >> 31);
}

static inline HVX_Vector hf_v7_recip_f32(HVX_Vector v) {
    const HVX_Vector two = hf_vsplat_f32(2.0f);
    HVX_Vector x = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), v);
    x = Q6_Vsf_vmpy_VsfVsf(x, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(v, x)));
    x = Q6_Vsf_vmpy_VsfVsf(x, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(v, x)));
    x = Q6_Vsf_vmpy_VsfVsf(x, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(v, x)));
    return x;
}

static inline HVX_Vector hf_v7_exp2_fast_f32(HVX_Vector vx) {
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

static inline HVX_Vector hf_v7_exp2_clamped_f32(HVX_Vector vx) {
    const HVX_Vector v_lo = hf_vsplat_f32(-24.0f);
    const HVX_VectorPred q_ok = Q6_Q_vcmp_gt_VsfVsf(vx, v_lo);
    return Q6_V_vand_QV(q_ok, hf_v7_exp2_fast_f32(vx));
}

static inline void hf_v7_exp2_clamped_f32_x2(
    HVX_Vector vx0, HVX_Vector vx1, HVX_Vector v_cut,
    HVX_Vector *__restrict__ out0, HVX_Vector *__restrict__ out1
) {
    const HVX_Vector v_lo   = hf_vsplat_f32(-126.0f);
    const HVX_Vector v_hi   = hf_vsplat_f32(126.0f);
    const HVX_Vector v_half = hf_vsplat_f32(0.5f);
    const HVX_Vector v_sign = Q6_V_vsplat_R(0x80000000u);
    const HVX_Vector c3     = hf_vsplat_f32(0.05550410866f);
    const HVX_Vector c2     = hf_vsplat_f32(0.24022650696f);
    const HVX_Vector c1     = hf_vsplat_f32(0.69314718056f);
    const HVX_Vector c0     = hf_vsplat_f32(1.0f);
    const HVX_Vector v127   = Q6_V_vsplat_R(127);

    const HVX_VectorPred q0 = Q6_Q_vcmp_gt_VsfVsf(vx0, v_cut);
    const HVX_VectorPred q1 = Q6_Q_vcmp_gt_VsfVsf(vx1, v_cut);

    HVX_Vector x0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, vx0));
    HVX_Vector x1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, vx1));
    HVX_Vector a0 = Q6_V_vor_VV(Q6_V_vand_VV(x0, v_sign), v_half);
    HVX_Vector a1 = Q6_V_vor_VV(Q6_V_vand_VV(x1, v_sign), v_half);
    HVX_Vector k0 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(x0, a0));
    HVX_Vector k1 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(x1, a1));
    HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(x0, Q6_Vsf_equals_Vw(k0));
    HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(x1, Q6_Vsf_equals_Vw(k1));

    HVX_Vector p0 = Q6_Vsf_vadd_VsfVsf(c2, Q6_Vsf_vmpy_VsfVsf(c3, r0));
    HVX_Vector p1 = Q6_Vsf_vadd_VsfVsf(c2, Q6_Vsf_vmpy_VsfVsf(c3, r1));
    p0 = Q6_Vsf_vadd_VsfVsf(c1, Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(c1, Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p0 = Q6_Vsf_vadd_VsfVsf(c0, Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(c0, Q6_Vsf_vmpy_VsfVsf(p1, r1));

    HVX_Vector e0 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k0, v127), 23);
    HVX_Vector e1 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k1, v127), 23);
    *out0 = Q6_V_vand_QV(q0, Q6_Vsf_vmpy_VsfVsf(p0, e0));
    *out1 = Q6_V_vand_QV(q1, Q6_Vsf_vmpy_VsfVsf(p1, e1));
}

static inline float hf_v7_anchor_ladder(float kmax, float anchor) {
    if (kmax < 1e-4f) return 126.9f;
    float s = (anchor > 1e-2f) ? anchor : 1.0f;
    while (kmax > s) s *= 2.0f;
    while (kmax <= 0.42f * s && s > 2e-2f) s *= 0.5f;
    return s;
}

static inline float hf_v7_sqrtf_fast(float x) {
    if (x <= 0.0f) return 0.0f;
    uint32_t u = hf_f32_bits(x);
    u = 0x5F375A86u - (u >> 1);
    float y;
    memcpy(&y, &u, 4);
    const float xh = 0.5f * x;
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    return x * y;
}

#define HF_V7_T16_EX 0,0, 19,0, 35,0, 50,0, 62,0, 72,0, 80,0, 85,0, 88,0, 88,0, 85,0, 79,0, 70,0, 58,0, 42,0, 23,0
static const uint8_t hf_v7_tab_ex[128] __attribute__((aligned(128))) = {
    HF_V7_T16_EX, HF_V7_T16_EX, HF_V7_T16_EX, HF_V7_T16_EX
};

typedef struct {
    uint64_t total_cyc;
    uint64_t loop_cyc;
    uint64_t hmx_active_cyc;
    uint64_t hmx_qk_txt_cyc;
    uint64_t hmx_qk_img_cyc;
    uint64_t hmx_pv_cyc;
    uint64_t hvx_wall_cyc;
    uint64_t hmx_wait_cyc;
    uint64_t hvx_fin_cyc;
    uint64_t hvx_soft_cyc;
    uint64_t hvx_kmean_cyc;
    uint64_t hvx_kpack_cyc;
    uint64_t hvx_vpack_cyc;
    uint64_t hvx_qpack_cyc;
    uint64_t redo_cyc;
    uint64_t meta_br_ns;
} hf_v7_prof_t;

typedef struct __attribute__((aligned(128))) {
    int32_t psum_u8[32];
    float   w_txt_norm[32];
    float   w_img_norm[32];
    float   vmu_w[32];
} hf_v7_col_i8meta_t;

typedef struct {
    hf_env_t       *env;
    const uint8_t  *q, *k, *v;
    uint8_t        *o;
    uint32_t        H, L_q, L_k, L_img, exact_txt;
    uint32_t        lt_q, lt_k, lt_img, lk_img;
    uint32_t        br, N, NS, nk_rounds, max_k_runs;
    uint32_t        rcp_nth, rcp_ltq, rcp_br, rcp_nkr;
    int32_t         head_f[HF_V7_MAX_H];
    int32_t         head_e[HF_V7_MAX_H];
    uint32_t        o_row;
    uint32_t        v7_flags;
    bool            use_i8_pv;
    bool            prepacked_v;
    bool            do_prof;
    size_t          col_s, col_w, col_o, s_img_off;
    uint8_t        *unit_f16;
    uint8_t        *int_s0, *int_s1, *int_s2, *int_s3;
    uint8_t        *kt_txt[2];
    uint8_t        *kb[2], *vb[2], *vb_txt[2];
    uint8_t        *qw[2], *qtw[2], *sp[2], *ob[2], *sw[2], *nw[2];
    HVX_Vector     *tmp;

    uint32_t        nkc[2];
    float           k_anchor[2];
    uint32_t        kc[2][HF_V7_MAX_KT + 1u];
    uint32_t        k_invb[2][HF_V7_MAX_KT];
    float           ks_raw[2][HF_V7_MAX_KT];
    float           koff_c_raw[2][HF_V7_MAX_KT];
    float           koff_f_raw[2][HF_V7_MAX_KT];
    float           ks_grp[2][HF_V7_MAX_KT];
    float           koff_c_grp[2][HF_V7_MAX_KT];
    float           koff_f_grp[2][HF_V7_MAX_KT];
    uint64_t        nz_mask[2][HF_V7_MAX_BR][3u];
    uint32_t        nz_tiles_skipped;
    uint32_t        nz_tiles_total;
    HVX_Vector      kmu[2][2] __attribute__((aligned(128)));
    HVX_Vector      th_kmu[8][4] __attribute__((aligned(128)));
    HVX_Vector      th_ksq[8] __attribute__((aligned(128)));

    HVX_Vector      vmu_f16[4][2] __attribute__((aligned(128)));
    HVX_Vector      vinv_f16[4][2] __attribute__((aligned(128)));
    float           vmu_f32[4][128] __attribute__((aligned(128)));
    float           vch_s[4][128] __attribute__((aligned(128)));
    int32_t         vsum_u8[4][128] __attribute__((aligned(128)));
    HVX_Vector      th_vmu[8][4] __attribute__((aligned(128)));
    HVX_Vector      th_vmax[8][2] __attribute__((aligned(128)));
    int32_t         th_vsum[2][8][128] __attribute__((aligned(128)));
    hf_v7_col_i8meta_t i8meta[2][HF_V7_MAX_BR];
    uint32_t        hm, hq, hv;
    uint8_t         bad[HF_V7_MAX_H];
    hf_v7_prof_t    prof;
} hf_v7_ctx_t;

typedef struct {
    hf_v7_ctx_t *c;
    int32_t fin, soft, packq;
    int32_t kmh, vmxh, ktxth;
    int32_t kah, kaj;
    int32_t vh;
    uint32_t vt0, vt1;
    bool    v_is_first, v_is_last;
    int32_t pv, qk;
} hf_v7_round_t;

typedef struct { hf_v7_round_t cur, next; } hf_v7_step_t;

static inline void hf_v7_transpose_w(const HVX_Vector *__restrict__ in, uint32_t si,
                                     HVX_Vector *__restrict__ out, uint32_t so,
                                     HVX_Vector *__restrict__ tmp) {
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

#define HF_V7_H32(z) do {                                                                                     \
    for (int _s = 0; _s < 5; ++_s) {                                                                          \
        const HVX_VectorPair _w = Q6_W_vdeal_VVR(Q6_V_hi_W(z), Q6_V_lo_W(z), -2);                             \
        (z) = Q6_W_vcombine_VV(Q6_Vhf_vsub_VhfVhf(Q6_V_lo_W(_w), Q6_V_hi_W(_w)),                              \
                               Q6_Vhf_vadd_VhfVhf(Q6_V_lo_W(_w), Q6_V_hi_W(_w)));                             \
    }                                                                                                         \
} while (0)

#define HF_V7_H4_K(a, b, half) do {                                                                           \
    const HVX_Vector _p = Q6_Vhf_vadd_VhfVhf((a), (b)), _q = Q6_Vhf_vsub_VhfVhf((a), (b));                    \
    const HVX_Vector _pe = Q6_Vh_vshuffe_VhVh(_q, _p), _po = Q6_Vh_vshuffo_VhVh(_q, _p);                      \
    const HVX_Vector _u = Q6_Vhf_vadd_VhfVhf(_pe, _po), _v = Q6_Vhf_vsub_VhfVhf(_pe, _po);                    \
    (a) = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vshuffe_VhVh(_v, _u), (half));                                             \
    (b) = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vshuffo_VhVh(_v, _u), (half));                                             \
} while (0)

#define HF_V7_R4(a, b, c, d) do {                                                                             \
    const HVX_Vector _p = Q6_Vhf_vadd_VhfVhf(a, b), _q = Q6_Vhf_vsub_VhfVhf(a, b);                            \
    const HVX_Vector _r = Q6_Vhf_vadd_VhfVhf(c, d), _t = Q6_Vhf_vsub_VhfVhf(c, d);                            \
    (a) = Q6_Vhf_vadd_VhfVhf(_p, _r); (b) = Q6_Vhf_vadd_VhfVhf(_q, _t);                                       \
    (c) = Q6_Vhf_vsub_VhfVhf(_p, _r); (d) = Q6_Vhf_vsub_VhfVhf(_q, _t);                                       \
} while (0)

#define HF_V7_R2W(a, b) do {                                                                                  \
    const HVX_Vector _e = Q6_Vh_vshuffe_VhVh(b, a), _o = Q6_Vh_vshuffo_VhVh(b, a);                            \
    (a) = Q6_Vhf_vadd_VhfVhf(_e, _o); (b) = Q6_Vhf_vsub_VhfVhf(_e, _o);                                       \
    m = Q6_Vhf_vmax_VhfVhf(m, Q6_Vhf_vmax_VhfVhf(Q6_V_vand_VV(a, absm), Q6_V_vand_VV(b, absm)));              \
} while (0)

static void hf_v7_kv_mean_part(hf_v7_ctx_t *c, uint32_t h, uint32_t ith, uint32_t nth) {
    (void)nth;
    const uint32_t step_sh = (c->L_img >= 64u) ? 3u : 0u;
    const uint32_t step    = 1u << step_sh;
    const uint32_t off     = (step_sh == 3u) ? 4u : 0u;
    const uint32_t n       = c->L_img >> step_sh;
    const uint32_t s0      = hf_v7_div_mul31(ith * n, c->rcp_nth);
    const uint32_t s1      = hf_v7_div_mul31((ith + 1u) * n, c->rcp_nth);
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector kl0 = Q6_V_vzero(), kh0 = kl0, kl1 = kl0, kh1 = kl0, ksq = kl0;
    const uint8_t *kbase = c->k + ((size_t)h * c->L_k + c->exact_txt) * 256u;
    const bool do_pf = ((c->v7_flags & HF_V7_F_NO_L2FETCH) == 0u);
    if (do_pf && s0 < s1) {
        hf_v7_l2fetch(kbase + (size_t)(s0 * step + off) * 256u, 256u, step * 256u, HF_MIN(s1 - s0, 32u));
    }
    for (uint32_t s = s0; s < s1; ++s) {
        const HVX_Vector *row = (const HVX_Vector *)(kbase + (size_t)(s * step + off) * 256u);
        const HVX_VectorPair p0 = Q6_Wsf_vmpy_VhfVhf(row[0], one);
        const HVX_VectorPair p1 = Q6_Wsf_vmpy_VhfVhf(row[1], one);
        const HVX_Vector l0 = Q6_V_lo_W(p0), h0 = Q6_V_hi_W(p0);
        const HVX_Vector l1 = Q6_V_lo_W(p1), h1 = Q6_V_hi_W(p1);
        kl0 = Q6_Vsf_vadd_VsfVsf(kl0, l0); kh0 = Q6_Vsf_vadd_VsfVsf(kh0, h0);
        kl1 = Q6_Vsf_vadd_VsfVsf(kl1, l1); kh1 = Q6_Vsf_vadd_VsfVsf(kh1, h1);
        ksq = Q6_Vsf_vadd_VsfVsf(ksq, Q6_Vsf_vadd_VsfVsf(
            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(l0, l0), Q6_Vsf_vmpy_VsfVsf(h0, h0)),
            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(l1, l1), Q6_Vsf_vmpy_VsfVsf(h1, h1))));
    }
    c->th_kmu[ith][0] = kl0; c->th_kmu[ith][1] = kh0;
    c->th_kmu[ith][2] = kl1; c->th_kmu[ith][3] = kh1;
    c->th_ksq[ith]    = ksq;

    if (c->use_i8_pv) {
        HVX_Vector vl0 = Q6_V_vzero(), vh0 = vl0, vl1 = vl0, vh1 = vl0;
        const uint8_t *vbase = c->v + ((size_t)h * c->L_k + c->exact_txt) * 256u;
        if (do_pf && s0 < s1) {
            hf_v7_l2fetch(vbase + (size_t)(s0 * step + off) * 256u, 256u, step * 256u, HF_MIN(s1 - s0, 32u));
        }
        for (uint32_t s = s0; s < s1; ++s) {
            const HVX_Vector *row = (const HVX_Vector *)(vbase + (size_t)(s * step + off) * 256u);
            const HVX_VectorPair p0 = Q6_Wsf_vmpy_VhfVhf(row[0], one);
            const HVX_VectorPair p1 = Q6_Wsf_vmpy_VhfVhf(row[1], one);
            vl0 = Q6_Vsf_vadd_VsfVsf(vl0, Q6_V_lo_W(p0)); vh0 = Q6_Vsf_vadd_VsfVsf(vh0, Q6_V_hi_W(p0));
            vl1 = Q6_Vsf_vadd_VsfVsf(vl1, Q6_V_lo_W(p1)); vh1 = Q6_Vsf_vadd_VsfVsf(vh1, Q6_V_hi_W(p1));
        }
        c->th_vmu[ith][0] = vl0; c->th_vmu[ith][1] = vh0;
        c->th_vmu[ith][2] = vl1; c->th_vmu[ith][3] = vh1;
    }
}

static void hf_v7_kv_mean_reduce(hf_v7_ctx_t *c, uint32_t h) {
    const uint32_t step_sh = (c->L_img >= 64u) ? 3u : 0u;
    const uint32_t n       = c->L_img >> step_sh;
    const float invn = (n > 0u) ? hf_rcp_pos_f32_exact((float)n) : 0.0f;
    uint16_t *kdst0 = (uint16_t *)&c->kmu[h & 1u][0];
    uint16_t *kdst1 = (uint16_t *)&c->kmu[h & 1u][1];
    const uint32_t nth = c->env->n_hvx;
    float mu_sq_sum = 0.0f, k_sq_sum = 0.0f;
    for (uint32_t k = 0u; k < 32u; ++k) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, sq = 0.0f;
        for (uint32_t i = 0u; i < nth; ++i) {
            s0 += ((const float *)&c->th_kmu[i][0])[k];
            s1 += ((const float *)&c->th_kmu[i][1])[k];
            s2 += ((const float *)&c->th_kmu[i][2])[k];
            s3 += ((const float *)&c->th_kmu[i][3])[k];
            sq += ((const float *)&c->th_ksq[i])[k];
        }
        const float m0 = s0 * invn, m1 = s1 * invn, m2 = s2 * invn, m3 = s3 * invn;
        mu_sq_sum += m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3;
        k_sq_sum  += sq * invn;
        kdst0[2u * k]      = (uint16_t)hf_v7_f16_bits(m0);
        kdst0[2u * k + 1u] = (uint16_t)hf_v7_f16_bits(m1);
        kdst1[2u * k]      = (uint16_t)hf_v7_f16_bits(m2);
        kdst1[2u * k + 1u] = (uint16_t)hf_v7_f16_bits(m3);
    }

    const float k_var   = HF_MAX((k_sq_sum - mu_sq_sum) * (1.0f / 128.0f), 1e-8f);
    const float k_sigma = hf_v7_sqrtf_fast(k_var);
    c->k_anchor[h & 1u] = HF_MAX(33.0f * k_sigma, 1e-2f);
    if (c->use_i8_pv) {
        const uint32_t h4 = h & 3u;
        uint16_t *vdst0 = (uint16_t *)&c->vmu_f16[h4][0];
        uint16_t *vdst1 = (uint16_t *)&c->vmu_f16[h4][1];
        float *vf = c->vmu_f32[h4];
        for (uint32_t k = 0u; k < 32u; ++k) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t i = 0u; i < nth; ++i) {
                s0 += ((const float *)&c->th_vmu[i][0])[k];
                s1 += ((const float *)&c->th_vmu[i][1])[k];
                s2 += ((const float *)&c->th_vmu[i][2])[k];
                s3 += ((const float *)&c->th_vmu[i][3])[k];
            }

            uint16_t b0 = (uint16_t)hf_v7_f16_bits(s0 * invn);
            uint16_t b1 = (uint16_t)hf_v7_f16_bits(s1 * invn);
            uint16_t b2 = (uint16_t)hf_v7_f16_bits(s2 * invn);
            uint16_t b3 = (uint16_t)hf_v7_f16_bits(s3 * invn);
            vdst0[2u * k]      = b0; vf[2u * k]            = hf_v7_f16_val(b0);
            vdst0[2u * k + 1u] = b1; vf[2u * k + 1u]       = hf_v7_f16_val(b1);
            vdst1[2u * k]      = b2; vf[64u + 2u * k]      = hf_v7_f16_val(b2);
            vdst1[2u * k + 1u] = b3; vf[64u + 2u * k + 1u] = hf_v7_f16_val(b3);
        }
    }
}

static void hf_v7_v_max_part(hf_v7_ctx_t *c, uint32_t h, uint32_t ith, uint32_t nth) {
    (void)nth;
    const uint32_t h4 = h & 3u;
    const HVX_Vector mu0 = c->vmu_f16[h4][0], mu1 = c->vmu_f16[h4][1];
    const HVX_Vector absm = Q6_Vh_vsplat_R(0x7FFF);
    const uint32_t r0 = hf_v7_div_mul31(ith * c->L_img, c->rcp_nth);
    const uint32_t r1 = hf_v7_div_mul31((ith + 1u) * c->L_img, c->rcp_nth);
    const uint8_t *base = c->v + ((size_t)h * c->L_k + c->exact_txt) * 256u;
    HVX_Vector mx0 = Q6_V_vzero(), mx1 = mx0;
    const bool do_pf = ((c->v7_flags & HF_V7_F_NO_L2FETCH) == 0u);
    if (do_pf && r0 < r1) {
        hf_v7_l2fetch(base + (size_t)r0 * 256u, HF_MIN((r1 - r0) * 256u, 32768u), 32768u, 1u);
    }
    for (uint32_t r = r0; r < r1; ++r) {
        const HVX_Vector *row = (const HVX_Vector *)(base + (size_t)r * 256u);
        mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(Q6_Vhf_vsub_VhfVhf(row[0], mu0), absm));
        mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(Q6_Vhf_vsub_VhfVhf(row[1], mu1), absm));
    }
    c->th_vmax[ith][0] = mx0;
    c->th_vmax[ith][1] = mx1;
}

static void hf_v7_v_max_reduce(hf_v7_ctx_t *c, uint32_t h) {
    const uint32_t h4 = h & 3u;
    const uint32_t nth = c->env->n_hvx;
    uint16_t *inv0 = (uint16_t *)&c->vinv_f16[h4][0];
    uint16_t *inv1 = (uint16_t *)&c->vinv_f16[h4][1];
    float *vs = c->vch_s[h4];
    for (uint32_t d = 0u; d < 64u; ++d) {
        float m0 = 0.0f, m1 = 0.0f;
        for (uint32_t i = 0u; i < nth; ++i) {
            float a = hf_v7_f16_val(((const uint16_t *)&c->th_vmax[i][0])[d]);
            float b = hf_v7_f16_val(((const uint16_t *)&c->th_vmax[i][1])[d]);
            if (a > m0) m0 = a;
            if (b > m1) m1 = b;
        }
        if (m0 < 1e-6f) {
            inv0[d] = 0u;
            vs[d]   = 0.0f;
        } else {
            uint32_t ib = hf_v7_f16_bits(126.9f * hf_rcp_pos_f32_exact(m0));
            inv0[d] = (uint16_t)ib;
            vs[d]   = hf_rcp_pos_f32_exact(hf_v7_f16_val(ib));
        }
        if (m1 < 1e-6f) {
            inv1[d]     = 0u;
            vs[64u + d] = 0.0f;
        } else {
            uint32_t ib = hf_v7_f16_bits(126.9f * hf_rcp_pos_f32_exact(m1));
            inv1[d]     = (uint16_t)ib;
            vs[64u + d] = hf_rcp_pos_f32_exact(hf_v7_f16_val(ib));
        }
    }

    memset(c->th_vsum[h & 1u], 0, (size_t)nth * 128u * sizeof(int32_t));
}

static void hf_v7_v_sum_reduce(hf_v7_ctx_t *c, uint32_t h) {
    const uint32_t hb = h & 1u, h4 = h & 3u;
    const uint32_t nth = c->env->n_hvx;
    for (uint32_t d = 0u; d < 128u; ++d) {
        int32_t s = 0;
        for (uint32_t i = 0u; i < nth; ++i) s += c->th_vsum[hb][i][d];
        c->vsum_u8[h4][d] = s;
    }
}

static void hf_v7_pack_k_txt(hf_v7_ctx_t *c, uint32_t h, uint32_t ith, uint32_t nth) {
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
        uint8_t *tdst = dst + (size_t)tt * HF_V7_KT_BYTES;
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

static inline void hf_v7_tile_range(const hf_v7_ctx_t *c, uint32_t j, uint32_t ith, uint32_t nth,
                                    uint32_t *t0, uint32_t *t1) {
    (void)nth;
    const uint32_t a = hf_v7_div_mul31(j * c->lk_img, c->rcp_nkr);
    const uint32_t b = hf_v7_div_mul31((j + 1u) * c->lk_img, c->rcp_nkr);
    const uint32_t span = b - a;
    *t0 = a + hf_v7_div_mul31(ith * span, c->rcp_nth);
    *t1 = a + hf_v7_div_mul31((ith + 1u) * span, c->rcp_nth);
}

__attribute__((noinline)) static void hf_v7_k_pack_tiles(hf_v7_ctx_t *c, uint32_t h, uint32_t j,
                                                         uint32_t ith, uint32_t nth) {
    uint32_t t0, t1;
    hf_v7_tile_range(c, j, ith, nth, &t0, &t1);
    HVX_Vector *buf = c->tmp + ith * 128u;
    const HVX_Vector absm = Q6_Vh_vsplat_R(0x7FFF), half = Q6_Vh_vsplat_R(0x3800);
    const uint32_t hb = h & 1u;
    const HVX_Vector mu0  = c->kmu[hb][0], mu1 = c->kmu[hb][1];
    const bool use_ladder = ((c->v7_flags & HF_V7_F_NKC64) == 0u);
    const bool pow2_2x    = ((c->v7_flags & HF_V7_F_KLADDER_SQRT2) == 0u);
    const bool use_h128   = ((c->v7_flags & HF_V7_F_H128) != 0u);
    const bool do_pf      = ((c->v7_flags & HF_V7_F_NO_L2FETCH) == 0u);

    if (do_pf && t0 < t1) {
        hf_v7_l2fetch(c->k + ((size_t)h * c->L_k + c->exact_txt + t0 * 64u) * 256u, 16384u, 16384u, 1u);
    }
    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t g0 = t * 16u, g1 = HF_MIN((t + 1u) * 16u, c->L_img >> 2);
        const HVX_Vector *in = (const HVX_Vector *)(c->k + ((size_t)h * c->L_k + c->exact_txt + g0 * 4u) * 256u);
        if (do_pf && t + 1u < t1) {
            hf_v7_l2fetch(c->k + ((size_t)h * c->L_k + c->exact_txt + (t + 1u) * 64u) * 256u, 16384u, 16384u, 1u);
        }
        HVX_Vector *out = buf;
        HVX_Vector mx0 = Q6_V_vzero(), mx1 = mx0;
        for (uint32_t g = g0; g < g1; ++g, in += 8, out += 8) {
            HVX_Vector r0 = Q6_Vhf_vsub_VhfVhf(in[0], mu0), r2 = Q6_Vhf_vsub_VhfVhf(in[2], mu0);
            HVX_Vector r4 = Q6_Vhf_vsub_VhfVhf(in[4], mu0), r6 = Q6_Vhf_vsub_VhfVhf(in[6], mu0);
            HVX_Vector r1 = Q6_Vhf_vsub_VhfVhf(in[1], mu1), r3 = Q6_Vhf_vsub_VhfVhf(in[3], mu1);
            HVX_Vector r5 = Q6_Vhf_vsub_VhfVhf(in[5], mu1), r7 = Q6_Vhf_vsub_VhfVhf(in[7], mu1);
            HVX_VectorPair z0 = Q6_W_vcombine_VV(r2, r0), w0 = Q6_W_vcombine_VV(r6, r4);
            HVX_VectorPair z1 = Q6_W_vcombine_VV(r3, r1), w1 = Q6_W_vcombine_VV(r7, r5);
            HF_V7_H32(z0); HF_V7_H32(w0); HF_V7_H32(z1); HF_V7_H32(w1);
            HVX_Vector a0 = Q6_V_lo_W(z0), a1 = Q6_V_hi_W(z0), a2 = Q6_V_lo_W(w0), a3 = Q6_V_hi_W(w0);
            HVX_Vector b0 = Q6_V_lo_W(z1), b1 = Q6_V_hi_W(z1), b2 = Q6_V_lo_W(w1), b3 = Q6_V_hi_W(w1);
            if (use_h128) {
                HF_V7_H4_K(a0, b0, half); HF_V7_H4_K(a1, b1, half);
                HF_V7_H4_K(a2, b2, half); HF_V7_H4_K(a3, b3, half);
            }
            out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
            out[4] = b0; out[5] = b1; out[6] = b2; out[7] = b3;
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(a0, absm)); mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(a1, absm));
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(a2, absm)); mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(a3, absm));
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(b0, absm)); mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(b1, absm));
            mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(b2, absm)); mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(b3, absm));
        }
        const float kmax = hf_v7_hmax_f16(Q6_Vhf_vmax_VhfVhf(mx0, mx1));
        float keff;
        if (kmax < 1e-4f) {
            keff = 126.9f;
        } else if (use_ladder) {
            if (!pow2_2x) {

                float s = c->k_anchor[hb];
                while (kmax > s) s *= 1.41421356f;
                while (kmax <= 0.70710678f * s && s > 2e-2f) s *= 0.70710678f;
                keff = s;
            } else {
                keff = hf_v7_anchor_ladder(kmax, c->k_anchor[hb]);
            }
        } else {
            keff = HF_MAX(kmax, 1e-2f);
        }
        const uint32_t inv_b = hf_v7_f16_bits(126.9f * hf_rcp_pos_f32_exact(keff));
        const float inv_f    = hf_v7_f16_val(inv_b);
        c->k_invb[hb][t]     = inv_b;
        c->ks_raw[hb][t]     = hf_rcp_pos_f32_exact(inv_f);
        c->koff_c_raw[hb][t] = (-32.0f * HF_V7_MID + 8.0f) * inv_f;
        c->koff_f_raw[hb][t] = (kmax < 1e-4f) ? (-32.0f * HF_V7_MID + 16.0f) * inv_f
                                              : (-32.0f * HF_V7_MID + 1.0f)  * inv_f;

        const HVX_Vector inv = Q6_Vh_vsplat_R((int32_t)inv_b);
        const HVX_Vector off = hf_v7_splat_f16(1536.0f + 128.0f);
        const HVX_Vector *bin = buf;
        uint8_t *dbase = c->kb[hb] + (size_t)t * 8192u;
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

typedef struct {
    uint8_t *kb_base;
    uint32_t count;
    uint32_t tile_idx[HF_V7_MAX_KT];
    int16_t  tile_q15[HF_V7_MAX_KT];
} hf_v7_krescale_ctx_t;

static void hf_v7_rescale_k_tiles_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v7_krescale_ctx_t *rs = (const hf_v7_krescale_ctx_t *)arg;
    const HVX_Vector v128 = Q6_Vh_vsplat_R(128);
    const uint32_t total_vecs = rs->count * 64u;
    for (uint32_t idx = ith; idx < total_vecs; idx += nth) {
        const uint32_t k  = idx >> 6;
        const uint32_t v  = idx & 63u;
        const uint32_t t  = rs->tile_idx[k];
        const HVX_Vector vq15 = Q6_Vh_vsplat_R((int32_t)rs->tile_q15[k]);
        HVX_Vector *kv = (HVX_Vector *)(rs->kb_base + (size_t)t * 8192u);
        HVX_VectorPair wu = Q6_Wuh_vunpack_Vub(kv[v]);
        HVX_Vector slo = Q6_Vh_vsub_VhVh(Q6_V_lo_W(wu), v128);
        HVX_Vector shi = Q6_Vh_vsub_VhVh(Q6_V_hi_W(wu), v128);
        HVX_Vector rlo = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(slo, vq15), v128);
        HVX_Vector rhi = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(shi, vq15), v128);
        kv[v] = Q6_Vub_vpack_VhVh_sat(rhi, rlo);
    }
}

static void hf_v7_finalize_k_runs(hf_v7_ctx_t *c, uint32_t h) {
    const uint32_t hb = h & 1u;
    const uint32_t nt = c->lk_img;
    if ((c->v7_flags & HF_V7_F_NKC64) != 0u) {
        c->nkc[hb] = nt;
        for (uint32_t t = 0u; t < nt; ++t) {
            c->kc[hb][t]         = t;
            c->ks_grp[hb][t]     = c->ks_raw[hb][t];
            c->koff_c_grp[hb][t] = c->koff_c_raw[hb][t];
            c->koff_f_grp[hb][t] = c->koff_f_raw[hb][t];
        }
        c->kc[hb][nt] = nt;
        return;
    }

    const uint32_t cap = c->max_k_runs;
    uint32_t r_beg[HF_V7_MAX_KT + 1u];
    uint32_t r_rep[HF_V7_MAX_KT];
    uint32_t nr = 0u, t = 0u;
    while (t < nt) {
        const uint32_t ref_b = c->k_invb[hb][t];
        r_beg[nr] = t;
        r_rep[nr] = t;
        ++t;
        while (t < nt && c->k_invb[hb][t] == ref_b) ++t;
        ++nr;
    }
    r_beg[nr] = nt;

    if (nr > cap) {

        while (nr > cap && nr >= 2u) {
            uint32_t best_i = nr - 2u;
            float best_cost = 1e30f;
            for (int32_t ii = (int32_t)nr - 2; ii >= 0; --ii) {
                const uint32_t i = (uint32_t)ii;
                const uint32_t ta = r_rep[i], tb = r_rep[i + 1u];
                const bool za = (c->koff_f_raw[hb][ta] > c->koff_c_raw[hb][ta]);
                const bool zb = (c->koff_f_raw[hb][tb] > c->koff_c_raw[hb][tb]);
                float cost;
                if (za || zb) {
                    cost = 0.0f;
                } else {
                    const float sa = c->ks_raw[hb][ta], sb = c->ks_raw[hb][tb];
                    cost = (sa >= sb) ? (sa / sb) : (sb / sa);
                }
                if (cost < best_cost) {
                    best_cost = cost;
                    best_i = i;
                    if (cost <= 1.0001f) break;
                }
            }
            const uint32_t ta = r_rep[best_i], tb = r_rep[best_i + 1u];
            const bool za = (c->koff_f_raw[hb][ta] > c->koff_c_raw[hb][ta]);
            const bool zb = (c->koff_f_raw[hb][tb] > c->koff_c_raw[hb][tb]);
            uint32_t winner;
            if (za && !zb)      winner = tb;
            else if (zb && !za) winner = ta;
            else                winner = (c->ks_raw[hb][ta] >= c->ks_raw[hb][tb]) ? ta : tb;
            r_rep[best_i] = winner;
            for (uint32_t j = best_i + 1u; j < nr - 1u; ++j) {
                r_beg[j] = r_beg[j + 1u];
                r_rep[j] = r_rep[j + 1u];
            }
            r_beg[nr - 1u] = nt;
            --nr;
        }

        hf_v7_krescale_ctx_t rs;
        rs.kb_base = c->kb[hb];
        rs.count   = 0u;
        for (uint32_t r = 0u; r < nr; ++r) {
            const uint32_t rep   = r_rep[r];
            const uint32_t inv_w = c->k_invb[hb][rep];
            const float    ks_w  = c->ks_raw[hb][rep];
            const float    koc_w = c->koff_c_raw[hb][rep];
            const float    kof_w = c->koff_f_raw[hb][rep];
            for (uint32_t tk = r_beg[r]; tk < r_beg[r + 1u]; ++tk) {
                if (c->k_invb[hb][tk] == inv_w) continue;
                const bool zt = (c->koff_f_raw[hb][tk] > c->koff_c_raw[hb][tk]);
                if (!zt && ks_w > 1e-12f) {
                    const float ratio = c->ks_raw[hb][tk] / ks_w;
                    int32_t q15 = (int32_t)(ratio * 32768.0f + 0.5f);
                    if (q15 < 1) q15 = 1;
                    if (q15 > 32767) q15 = 32767;
                    rs.tile_idx[rs.count] = tk;
                    rs.tile_q15[rs.count] = (int16_t)q15;
                    ++rs.count;
                }
                c->k_invb[hb][tk]     = inv_w;
                c->ks_raw[hb][tk]     = ks_w;
                c->koff_c_raw[hb][tk] = koc_w;
                c->koff_f_raw[hb][tk] = kof_w;
            }
        }
        if (rs.count > 0u) {
            c->env->run_hvx(c->env, hf_v7_rescale_k_tiles_worker, &rs);
        }
    }

    for (uint32_t r = 0u; r < nr; ++r) {
        const uint32_t rep = r_rep[r];
        c->kc[hb][r]         = r_beg[r];
        c->ks_grp[hb][r]     = c->ks_raw[hb][rep];
        c->koff_c_grp[hb][r] = c->koff_c_raw[hb][rep];
        c->koff_f_grp[hb][r] = c->koff_f_raw[hb][rep];
    }
    c->kc[hb][nr] = nt;
    c->nkc[hb] = nr;
}

static void hf_v7_pack_v_f16(hf_v7_ctx_t *c, uint32_t h, uint32_t t0, uint32_t t1, uint32_t ith, uint32_t nth) {
    (void)nth;
    const uint32_t span = t1 - t0;
    const uint32_t a = t0 + hf_v7_div_mul31(ith * span, c->rcp_nth);
    const uint32_t b = t0 + hf_v7_div_mul31((ith + 1u) * span, c->rcp_nth);
    const bool do_pf = ((c->v7_flags & HF_V7_F_NO_L2FETCH) == 0u);
    if (c->prepacked_v) {
        const size_t h_off = (size_t)h * 4u * c->lt_k * 2048u;
        for (uint32_t d = 0u; d < 4u; ++d) {
            const uint8_t *sbase = c->v + h_off + (size_t)d * c->lt_k * 2048u;
            uint8_t       *dbase = c->vb[h & 1u] + (size_t)d * c->lt_k * 2048u;
            if (do_pf && a < b) {
                hf_v7_l2fetch(sbase + (size_t)a * 2048u, HF_MIN((b - a) * 2048u, 32768u), 32768u, 1u);
            }
            for (uint32_t t = a; t < b; ++t) {
                const HVX_Vector *sv = (const HVX_Vector *)(sbase + (size_t)t * 2048u);
                HVX_Vector       *dv = (HVX_Vector *)(dbase + (size_t)t * 2048u);
                for (uint32_t i = 0u; i < 16u; ++i) dv[i] = sv[i];
            }
        }
        return;
    }
    HVX_Vector *tmp = c->tmp + ith * 128u, *buf = tmp + 32;
    if (do_pf && a < b) {
        hf_v7_l2fetch(c->v + ((size_t)h * c->L_k + a * 32u) * 256u, 8192u, 8192u, 1u);
    }
    for (uint32_t t = a; t < b; ++t) {
        const HVX_Vector *in = (const HVX_Vector *)(c->v + ((size_t)h * c->L_k + t * 32u) * 256u);
        if (do_pf && t + 1u < b) {
            hf_v7_l2fetch(c->v + ((size_t)h * c->L_k + (t + 1u) * 32u) * 256u, 8192u, 8192u, 1u);
        }
        for (uint32_t f = 0u; f < 2u; ++f) {
            hf_v7_transpose_w(in + f, 2u, buf, 1u, tmp);
            HVX_Vector *d0 = (HVX_Vector *)(c->vb[h & 1u] + ((size_t)(2u * f) * c->lt_k + t) * 2048u);
            HVX_Vector *d1 = (HVX_Vector *)(c->vb[h & 1u] + ((size_t)(2u * f + 1u) * c->lt_k + t) * 2048u);
            for (uint32_t i = 0u; i < 16u; ++i) { d0[i] = buf[i]; d1[i] = buf[16u + i]; }
        }
    }
}

static void hf_v7_pack_v_i8(hf_v7_ctx_t *c, uint32_t h, uint32_t t0, uint32_t t1, bool pack_txt,
                            uint32_t ith, uint32_t nth) {
    HVX_Vector *tmp = c->tmp + ith * 128u;
    HVX_Vector *qbuf = tmp + 32;
    HVX_Vector *tbuf = tmp + 64;
    const uint32_t hb = h & 1u, h4 = h & 3u;
    const uint32_t ntxt_t = c->exact_txt >> 5;
    const bool do_pf = ((c->v7_flags & HF_V7_F_NO_L2FETCH) == 0u);

    if (pack_txt && ntxt_t > 0u) {
        for (uint32_t tt = ith; tt < ntxt_t; tt += nth) {
            const HVX_Vector *in = (const HVX_Vector *)(c->v + ((size_t)h * c->L_k + tt * 32u) * 256u);
            for (uint32_t f = 0u; f < 2u; ++f) {
                hf_v7_transpose_w(in + f, 2u, tbuf, 1u, tmp);
                HVX_Vector *d0 = (HVX_Vector *)(c->vb_txt[hb] + ((size_t)(2u * f) * ntxt_t + tt) * 2048u);
                HVX_Vector *d1 = (HVX_Vector *)(c->vb_txt[hb] + ((size_t)(2u * f + 1u) * ntxt_t + tt) * 2048u);
                for (uint32_t i = 0u; i < 16u; ++i) { d0[i] = tbuf[i]; d1[i] = tbuf[16u + i]; }
            }
        }
    }

    const uint32_t span = t1 - t0;
    const uint32_t a = t0 + hf_v7_div_mul31(ith * span, c->rcp_nth);
    const uint32_t b = t0 + hf_v7_div_mul31((ith + 1u) * span, c->rcp_nth);
    const HVX_Vector mu0  = c->vmu_f16[h4][0],  mu1  = c->vmu_f16[h4][1];
    const HVX_Vector inv0 = c->vinv_f16[h4][0], inv1 = c->vinv_f16[h4][1];
    const HVX_Vector off  = hf_v7_splat_f16(1536.0f + 128.0f);
    const HVX_Vector mask_lo = Q6_Vh_vsplat_R(0x00FF);

    HVX_Vector *vs_acc = (HVX_Vector *)c->th_vsum[hb][ith];
    HVX_Vector vs0 = vs_acc[0], vs1 = vs_acc[1], vs2 = vs_acc[2], vs3 = vs_acc[3];

    for (uint32_t t = a; t < b; ++t) {
        const HVX_Vector *in = (const HVX_Vector *)(c->v + ((size_t)h * c->L_k + c->exact_txt + t * 32u) * 256u);
        if (do_pf && t + 1u < b) {
            hf_v7_l2fetch(c->v + ((size_t)h * c->L_k + c->exact_txt + (t + 1u) * 32u) * 256u, 8192u, 8192u, 1u);
        }
        HVX_Vector s16_0 = Q6_V_vzero(), s16_1 = s16_0;

        for (uint32_t k = 0u; k < 32u; k += 4u) {
            const uint32_t idx[4] = { k, k + 2u, k + 1u, k + 3u };
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t kk = k + u;
                const HVX_Vector q0 = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vsub_VhfVhf(in[2u * kk],      mu0), inv0), off);
                const HVX_Vector q1 = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vsub_VhfVhf(in[2u * kk + 1u], mu1), inv1), off);
                s16_0 = Q6_Vh_vadd_VhVh(s16_0, Q6_V_vand_VV(q0, mask_lo));
                s16_1 = Q6_Vh_vadd_VhVh(s16_1, Q6_V_vand_VV(q1, mask_lo));
                qbuf[idx[u]] = Q6_Vb_vpacke_VhVh(q1, q0);
            }
        }

        const HVX_VectorPair w0 = Q6_Ww_vunpack_Vh(s16_0);
        const HVX_VectorPair w1 = Q6_Ww_vunpack_Vh(s16_1);
        vs0 = Q6_Vw_vadd_VwVw(vs0, Q6_V_lo_W(w0)); vs1 = Q6_Vw_vadd_VwVw(vs1, Q6_V_hi_W(w0));
        vs2 = Q6_Vw_vadd_VwVw(vs2, Q6_V_lo_W(w1)); vs3 = Q6_Vw_vadd_VwVw(vs3, Q6_V_hi_W(w1));

        hf_v7_transpose_w(qbuf, 1u, tbuf, 1u, tmp);
        HVX_Vector *d0 = (HVX_Vector *)(c->vb[hb] + (size_t)t * 2048u);
        HVX_Vector *d1 = (HVX_Vector *)(c->vb[hb] + ((size_t)c->lt_img + t) * 2048u);
        for (uint32_t i = 0u; i < 16u; ++i) { d0[i] = tbuf[i]; d1[i] = tbuf[16u + i]; }
    }
    vs_acc[0] = vs0; vs_acc[1] = vs1; vs_acc[2] = vs2; vs_acc[3] = vs3;
}

__attribute__((noinline)) static void hf_v7_pack_q_col(hf_v7_ctx_t *c, uint32_t h, uint32_t col,
                                                       uint8_t *qw, uint8_t *qtw, uint8_t *sw, HVX_Vector *tmp) {
    HVX_Vector *x = tmp + 32;
    const HVX_Vector *in = (const HVX_Vector *)(c->q + ((size_t)h * c->L_q + col * 32u) * 256u);
    if ((c->v7_flags & HF_V7_F_NO_L2FETCH) == 0u && col + 1u < c->lt_q) {
        hf_v7_l2fetch(c->q + ((size_t)h * c->L_q + (col + 1u) * 32u) * 256u, 8192u, 8192u, 1u);
    }
    hf_v7_transpose_w(in, 2u, x, 1u, tmp);
    hf_v7_transpose_w(in + 1, 2u, x + 32, 1u, tmp);

    if (c->exact_txt > 0u) {
        HVX_Vector *qd = (HVX_Vector *)qtw;
        for (uint32_t i = 0u; i < 64u; ++i) qd[i] = x[i];
    }

    if ((c->v7_flags & HF_V7_F_H128) != 0u) {
        const HVX_Vector half = Q6_Vh_vsplat_R(0x3800);
        for (uint32_t i = 0u; i < 16u; ++i) {
            HVX_Vector a = x[i], b = x[i + 16u], e = x[i + 32u], f = x[i + 48u];
            HF_V7_R4(a, b, e, f);
            x[i]       = Q6_Vhf_vmpy_VhfVhf(a, half);
            x[i + 16u] = Q6_Vhf_vmpy_VhfVhf(b, half);
            x[i + 32u] = Q6_Vhf_vmpy_VhfVhf(e, half);
            x[i + 48u] = Q6_Vhf_vmpy_VhfVhf(f, half);
        }
    }

    const HVX_Vector absm = Q6_Vh_vsplat_R(0x7FFF);
    HVX_Vector m = Q6_V_vzero();
    for (HVX_Vector *y = x; y < x + 64; y += 16) {
        HVX_Vector y0 = y[0], y1 = y[1], y2 = y[2], y3 = y[3], y4 = y[4], y5 = y[5], y6 = y[6], y7 = y[7];
        HVX_Vector y8 = y[8], y9 = y[9], ya = y[10], yb = y[11], yc = y[12], yd = y[13], ye = y[14], yf = y[15];
        HF_V7_R4(y0, y1, y2, y3); HF_V7_R4(y4, y5, y6, y7); HF_V7_R4(y8, y9, ya, yb); HF_V7_R4(yc, yd, ye, yf);
        HF_V7_R4(y0, y4, y8, yc); HF_V7_R4(y1, y5, y9, yd); HF_V7_R4(y2, y6, ya, ye); HF_V7_R4(y3, y7, yb, yf);
        HF_V7_R2W(y0, y1); HF_V7_R2W(y2, y3); HF_V7_R2W(y4, y5); HF_V7_R2W(y6, y7);
        HF_V7_R2W(y8, y9); HF_V7_R2W(ya, yb); HF_V7_R2W(yc, yd); HF_V7_R2W(ye, yf);
        y[0] = y0; y[1] = y1; y[2] = y2; y[3] = y3; y[4] = y4; y[5] = y5; y[6] = y6; y[7] = y7;
        y[8] = y8; y[9] = y9; y[10] = ya; y[11] = yb; y[12] = yc; y[13] = yd; y[14] = ye; y[15] = yf;
    }

    const HVX_Vector one = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector m_raw = Q6_Vhf_vmax_VhfVhf(m, Q6_Vh_vshuffo_VhVh(m, m));
    const HVX_VectorPred q_tiny = Q6_Q_vcmp_gt_VhfVhf(hf_v7_splat_f16(1e-4f), m_raw);
    m = Q6_V_vmux_QVV(q_tiny, hf_v7_splat_f16(126.9f), Q6_Vhf_vmax_VhfVhf(m_raw, hf_v7_splat_f16(1e-2f)));
    const HVX_Vector mf  = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(m, one));
    HVX_Vector inv       = Q6_Vsf_vmpy_VsfVsf(hf_vsplat_f32(126.9f), hf_v7_recip_f32(mf));
    const HVX_Vector ih  = hf_v7_narrow_hi_lo(inv, inv);
    const HVX_Vector isq = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(ih, one)), sq = hf_v7_recip_f32(isq);
    const HVX_Vector off = hf_v7_splat_f16(1536.0f);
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
    const uint32_t hb    = h & 1u;
    const uint32_t nruns = c->nkc[hb];
    const float *ks_row  = c->ks_grp[hb];
    const float *koc_row = c->koff_c_grp[hb];
    const float *kof_row = c->koff_f_grp[hb];

    for (uint32_t j = 0u; j < nruns; ++j) {
        const HVX_Vector sc   = Q6_Vsf_vmpy_VsfVsf(sq, hf_vsplat_f32(0.5f * ks_row[j]));
        const HVX_Vector fw   = Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(sc, rnd), 13), ex), lim);
        const HVX_Vector in_c = Q6_Vw_vadd_VwVw(wb_sym, Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(isq, hf_vsplat_f32(koc_row[j]))));
        const HVX_Vector in_f = Q6_Vw_vadd_VwVw(wb_sym, Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(isq, hf_vsplat_f32(kof_row[j]))));
        HVX_Vector *d = (HVX_Vector *)(sw + (size_t)j * 512u);
        d[0] = Q6_Vw_vadd_VwVw(fw, cb); d[1] = in_c;
        d[2] = fw;                      d[3] = in_f;
    }
}

static inline uint32_t hf_v7_vec_nonzero(HVX_Vector v) {
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 4));
    return (Q6_R_vextract_VR(v, 0) != 0) ? 1u : 0u;
}

static __attribute__((noinline)) HVX_Vector hf_v7_exp_vecs_f16(
    const HVX_Vector *__restrict__ sc,
    const HVX_Vector *__restrict__ sf,
    HVX_Vector *__restrict__ p,
    uint32_t n_vecs,
    HVX_Vector ref, HVX_Vector thr1, HVX_Vector tab
) {
    const int32_t coef = (int32_t)0xFF40FF40;
    HVX_Vector a0 = Q6_V_vzero(), a1 = a0, a2 = a0, a3 = a0;
    if (n_vecs < 2u) return a0;

    HVX_Vector em0 = Q6_V_vand_QV(Q6_Q_vcmp_gt_VubVub(sc[0], thr1), Q6_Vb_vsub_VbVb(sf[0], ref));
    HVX_Vector em1 = Q6_V_vand_QV(Q6_Q_vcmp_gt_VubVub(sc[1], thr1), Q6_Vb_vsub_VbVb(sf[1], ref));
    HVX_Vector t0  = Q6_Vb_vlut32_VbVbR_nomatch(em0, tab, 0);
    HVX_Vector t1  = Q6_Vb_vlut32_VbVbR_nomatch(em1, tab, 0);

    for (uint32_t v = 2u; v < n_vecs; v += 2u) {
        const HVX_VectorPair pp0 = Q6_Wh_vmpa_WubRb(Q6_W_vcombine_VV(t0, em0), coef);
        const HVX_VectorPair pp1 = Q6_Wh_vmpa_WubRb(Q6_W_vcombine_VV(t1, em1), coef);
        const HVX_Vector plo0 = Q6_V_lo_W(pp0), phi0 = Q6_V_hi_W(pp0);
        const HVX_Vector plo1 = Q6_V_lo_W(pp1), phi1 = Q6_V_hi_W(pp1);

        const HVX_VectorPred q0 = Q6_Q_vcmp_gt_VubVub(sc[v],      thr1);
        const HVX_VectorPred q1 = Q6_Q_vcmp_gt_VubVub(sc[v + 1u], thr1);
        const HVX_Vector nem0   = Q6_V_vand_QV(q0, Q6_Vb_vsub_VbVb(sf[v],      ref));
        const HVX_Vector nem1   = Q6_V_vand_QV(q1, Q6_Vb_vsub_VbVb(sf[v + 1u], ref));
        const HVX_Vector nt0    = Q6_Vb_vlut32_VbVbR_nomatch(nem0, tab, 0);
        const HVX_Vector nt1    = Q6_Vb_vlut32_VbVbR_nomatch(nem1, tab, 0);

        p[2u * v - 4u] = plo0; p[2u * v - 3u] = phi0;
        p[2u * v - 2u] = plo1; p[2u * v - 1u] = phi1;
        a0 = Q6_Vqf16_vadd_Vqf16Vhf(a0, plo0); a1 = Q6_Vqf16_vadd_Vqf16Vhf(a1, phi0);
        a2 = Q6_Vqf16_vadd_Vqf16Vhf(a2, plo1); a3 = Q6_Vqf16_vadd_Vqf16Vhf(a3, phi1);

        em0 = nem0; em1 = nem1; t0 = nt0; t1 = nt1;
    }

    const HVX_VectorPair pp0 = Q6_Wh_vmpa_WubRb(Q6_W_vcombine_VV(t0, em0), coef);
    const HVX_VectorPair pp1 = Q6_Wh_vmpa_WubRb(Q6_W_vcombine_VV(t1, em1), coef);
    const HVX_Vector plo0 = Q6_V_lo_W(pp0), phi0 = Q6_V_hi_W(pp0);
    const HVX_Vector plo1 = Q6_V_lo_W(pp1), phi1 = Q6_V_hi_W(pp1);
    p[2u * n_vecs - 4u] = plo0; p[2u * n_vecs - 3u] = phi0;
    p[2u * n_vecs - 2u] = plo1; p[2u * n_vecs - 1u] = phi1;
    a0 = Q6_Vqf16_vadd_Vqf16Vhf(a0, plo0); a1 = Q6_Vqf16_vadd_Vqf16Vhf(a1, phi0);
    a2 = Q6_Vqf16_vadd_Vqf16Vhf(a2, plo1); a3 = Q6_Vqf16_vadd_Vqf16Vhf(a3, phi1);
    return Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(a0, a1), Q6_Vqf16_vadd_Vqf16Vqf16(a2, a3));
}

__attribute__((noinline)) static bool hf_v7_softmax_col_f16(const hf_v7_ctx_t *c, uint8_t *blk,
                                                            HVX_Vector *norm, uint64_t *nz_mask,
                                                            HVX_Vector *t_max) {
    const uint32_t nv_img   = c->L_img >> 2;
    const uint32_t lk_img   = c->lk_img;
    const uint32_t n_sg     = (lk_img + (HF_V7_SG - 1u)) >> 2;
    const uint8_t *s_img    = blk + c->s_img_off;
    const bool     use_skip = ((c->v7_flags & HF_V7_F_NO_ZERO_SKIP) == 0u);

    nz_mask[0] = 0ULL; nz_mask[1] = 0ULL; nz_mask[2] = 0ULL;

    HVX_Vector m0 = Q6_V_vzero(), m1 = m0, m2 = m0, m3 = m0;
    for (uint32_t sg = 0u; sg < n_sg; ++sg) {
        const uint32_t t_base  = sg * HF_V7_SG;
        const uint32_t g_cnt   = HF_MIN(HF_V7_SG, lk_img - t_base);
        const uint32_t v_total = HF_MIN(g_cnt * 16u, nv_img - t_base * 16u);
        const HVX_Vector *sc_sg = (const HVX_Vector *)(s_img + (size_t)sg * 16384u);
        for (uint32_t k = 0u; k < g_cnt; ++k) {
            const uint32_t v0 = k * 16u;
            const uint32_t v1 = HF_MIN(v0 + 16u, v_total);
            HVX_Vector t0, t1, t2, t3;
            if (__builtin_expect((v1 - v0) == 16u, 1)) {
                const HVX_Vector *sp = sc_sg + v0;
                t0 = Q6_Vub_vmax_VubVub(sp[0],  sp[4]);  t1 = Q6_Vub_vmax_VubVub(sp[1],  sp[5]);
                t2 = Q6_Vub_vmax_VubVub(sp[2],  sp[6]);  t3 = Q6_Vub_vmax_VubVub(sp[3],  sp[7]);
                t0 = Q6_Vub_vmax_VubVub(t0,     sp[8]);  t1 = Q6_Vub_vmax_VubVub(t1,     sp[9]);
                t2 = Q6_Vub_vmax_VubVub(t2,     sp[10]); t3 = Q6_Vub_vmax_VubVub(t3,     sp[11]);
                t0 = Q6_Vub_vmax_VubVub(t0,     sp[12]); t1 = Q6_Vub_vmax_VubVub(t1,     sp[13]);
                t2 = Q6_Vub_vmax_VubVub(t2,     sp[14]); t3 = Q6_Vub_vmax_VubVub(t3,     sp[15]);
            } else {
                t0 = Q6_V_vzero(); t1 = t0; t2 = t0; t3 = t0;
                for (uint32_t v = v0; v < v1; v += 4u) {
                    t0 = Q6_Vub_vmax_VubVub(t0, sc_sg[v]);      t1 = Q6_Vub_vmax_VubVub(t1, sc_sg[v + 1u]);
                    t2 = Q6_Vub_vmax_VubVub(t2, sc_sg[v + 2u]); t3 = Q6_Vub_vmax_VubVub(t3, sc_sg[v + 3u]);
                }
            }
            m0 = Q6_Vub_vmax_VubVub(m0, t0); m1 = Q6_Vub_vmax_VubVub(m1, t1);
            m2 = Q6_Vub_vmax_VubVub(m2, t2); m3 = Q6_Vub_vmax_VubVub(m3, t3);
            if (use_skip) {
                t_max[t_base + k] = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(t0, t1), Q6_Vub_vmax_VubVub(t2, t3));
            }
        }
    }
    HVX_Vector m_img = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(m0, m1), Q6_Vub_vmax_VubVub(m2, m3));
    m_img = Q6_Vub_vmax_VubVub(Q6_Vb_vshuffe_VbVb(m_img, m_img), Q6_Vb_vshuffo_VbVb(m_img, m_img));
    m_img = Q6_Vub_vmax_VubVub(Q6_Vh_vshuffe_VhVh(m_img, m_img), Q6_Vh_vshuffo_VhVh(m_img, m_img));

    HVX_Vector tot   = Q6_V_vzero();
    HVX_Vector m_use = m_img;
    bool bad = false;

    const uint32_t ntxt_t = c->exact_txt >> 5;
    for (uint32_t tt = 0u; tt < ntxt_t; ++tt) nz_mask[tt >> 6] |= (1ULL << (tt & 63u));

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
        const HVX_Vector mtc_b = Q6_Vw_vsub_VwVw(mtc, Q6_V_vsplat_R(2 * HF_V7_BOOST_OCT));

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

        const HVX_Vector s_add = Q6_Vsf_vsub_VsfVsf(
            hf_vsplat_f32(23.5f),
            Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(M32), hf_vsplat_f32(0.5f)));
        const HVX_Vector v_max_e = hf_vsplat_f32((float)HF_V7_BOOST_OCT);
        const HVX_Vector v_cut   = hf_vsplat_f32(-24.0f);
        for (uint32_t r = 0u; r < ntxt_vecs; ++r) {
            const HVX_VectorPair sf = hf_hmx_f16_to_f32pair(stxt[r]);
            const HVX_Vector elo = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sf), s_add), v_max_e);
            const HVX_Vector ehi = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sf), s_add), v_max_e);
            HVX_Vector plo, phi;
            hf_v7_exp2_clamped_f32_x2(elo, ehi, v_cut, &plo, &phi);
            stxt[r] = hf_v7_narrow_hi_lo(phi, plo);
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
    const int32_t thr_off = ((c->v7_flags & HF_V7_F_THR_12OCT) != 0u) ? 24 : 29;
    const HVX_Vector thr1 = Q6_Vub_vsub_VubVub_sat(m_use, Q6_Vb_vsplat_R(thr_off));
    const HVX_Vector ref  = Q6_Vb_vadd_VbVb(Q6_Vh_vasl_VhR(Q6_V_vand_VV(m_use, Q6_Vb_vsplat_R(0x1F)), 3), Q6_Vb_vsplat_R(24));
    const HVX_Vector tab  = *(const HVX_Vector *)hf_v7_tab_ex;
    const HVX_Vector one  = Q6_Vh_vsplat_R(0x3C00);

#define HF_V7_SUM(q) do {                                                                                     \
    const HVX_VectorPair _s = Q6_Wsf_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(q), one);                                \
    tot = Q6_Vsf_vadd_VsfVsf(tot, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(_s), Q6_V_hi_W(_s)));                          \
} while (0)

    for (uint32_t sg = 0u; sg < n_sg; ++sg) {
        const uint32_t t_base  = sg * HF_V7_SG;
        const uint32_t g_cnt   = HF_MIN(HF_V7_SG, lk_img - t_base);
        const uint32_t v_total = HF_MIN(g_cnt * 16u, nv_img - t_base * 16u);
        const HVX_Vector *sc_sg = (const HVX_Vector *)(s_img + (size_t)sg * 16384u);
        const HVX_Vector *sf_sg = sc_sg + g_cnt * 16u;
        HVX_Vector       *p_sg  = (HVX_Vector *)(p_base + (size_t)sg * 16384u);
        const uint32_t full_mask = (1u << g_cnt) - 1u;

        uint32_t m4 = full_mask;
        if (use_skip) {
            HVX_Vector fl = Q6_V_vand_QR(Q6_Q_vcmp_gt_VubVub(t_max[t_base], thr1), 0x01010101);
            if (g_cnt > 1u) fl = Q6_V_vor_VV(fl, Q6_V_vand_QR(Q6_Q_vcmp_gt_VubVub(t_max[t_base + 1u], thr1), 0x02020202));
            if (g_cnt > 2u) fl = Q6_V_vor_VV(fl, Q6_V_vand_QR(Q6_Q_vcmp_gt_VubVub(t_max[t_base + 2u], thr1), 0x04040404));
            if (g_cnt > 3u) fl = Q6_V_vor_VV(fl, Q6_V_vand_QR(Q6_Q_vcmp_gt_VubVub(t_max[t_base + 3u], thr1), 0x08080808));
            fl = Q6_V_vor_VV(fl, Q6_V_vror_VR(fl, 64));
            fl = Q6_V_vor_VV(fl, Q6_V_vror_VR(fl, 32));
            fl = Q6_V_vor_VV(fl, Q6_V_vror_VR(fl, 16));
            fl = Q6_V_vor_VV(fl, Q6_V_vror_VR(fl, 8));
            fl = Q6_V_vor_VV(fl, Q6_V_vror_VR(fl, 4));
            uint32_t raw = (uint32_t)Q6_R_vextract_VR(fl, 0);
            m4 = (raw | (raw >> 8) | (raw >> 16) | (raw >> 24)) & full_mask;
        }
        if (m4 == 0u) continue;

        if (m4 == full_mask) {
            const HVX_Vector a = hf_v7_exp_vecs_f16(sc_sg, sf_sg, p_sg, v_total, ref, thr1, tab);
            HF_V7_SUM(a);
            const uint32_t k32_0 = ntxt_t + 2u * t_base;
            const uint32_t n_k32 = v_total >> 3;
            for (uint32_t u = 0u; u < n_k32; ++u) {
                const uint32_t idx = k32_0 + u;
                nz_mask[idx >> 6] |= (1ULL << (idx & 63u));
            }
        } else {
            HVX_Vector a_acc = Q6_V_vzero();
            for (uint32_t k = 0u; k < g_cnt; ++k) {
                if (((m4 >> k) & 1u) == 0u) continue;
                const uint32_t v0   = k * 16u;
                const uint32_t nv_k = HF_MIN(16u, v_total - v0);
                const HVX_Vector a  = hf_v7_exp_vecs_f16(sc_sg + v0, sf_sg + v0, p_sg + 2u * v0, nv_k, ref, thr1, tab);
                a_acc = Q6_Vqf16_vadd_Vqf16Vqf16(a_acc, a);
                const uint32_t k32 = ntxt_t + 2u * (t_base + k);
                nz_mask[k32 >> 6] |= (1ULL << (k32 & 63u));
                if (nv_k > 8u) nz_mask[(k32 + 1u) >> 6] |= (1ULL << ((k32 + 1u) & 63u));
            }
            HF_V7_SUM(a_acc);
        }
    }
#undef HF_V7_SUM

    tot = Q6_Vsf_vmax_VsfVsf(tot, hf_vsplat_f32(1e-30f));
    norm[0] = hf_v7_narrow_hi_lo(Q6_V_vzero(), hf_v7_recip_f32(tot));
    norm[1] = Q6_V_vzero();
    return bad;
}

static __attribute__((noinline)) void hf_v7_exp_vecs_u8_zex(
    const HVX_Vector *__restrict__ sc,
    const HVX_Vector *__restrict__ sf,
    HVX_Vector *__restrict__ dst,
    uint32_t n_vecs,
    HVX_Vector ref_i8, HVX_Vector thr_i8, HVX_Vector tab,
    HVX_Vector *out_psum_i32, HVX_Vector *out_zex_qf16
) {
    const int32_t coef    = (int32_t)0xFF40FF40;
    const HVX_Vector v4   = Q6_Vh_vsplat_R(0x4400);
    const HVX_Vector v80  = Q6_Vb_vsplat_R((int32_t)0x80u);
    const HVX_Vector ones = Q6_Vb_vsplat_R(1);
    HVX_Vector sum0 = Q6_V_vzero(), sum1 = sum0;
    HVX_Vector a0 = sum0, a1 = sum0, a2 = sum0, a3 = sum0;

    for (uint32_t v = 0u; v < n_vecs; v += 2u) {
        const HVX_VectorPred q0 = Q6_Q_vcmp_gt_VubVub(sc[v],      thr_i8);
        const HVX_VectorPred q1 = Q6_Q_vcmp_gt_VubVub(sc[v + 1u], thr_i8);
        const HVX_Vector em0 = Q6_V_vand_QV(q0, Q6_Vb_vsub_VbVb(sf[v],      ref_i8));
        const HVX_Vector em1 = Q6_V_vand_QV(q1, Q6_Vb_vsub_VbVb(sf[v + 1u], ref_i8));
        const HVX_Vector t0  = Q6_Vb_vlut32_VbVbR_nomatch(em0, tab, 0);
        const HVX_Vector t1  = Q6_Vb_vlut32_VbVbR_nomatch(em1, tab, 0);
        const HVX_VectorPair pp0 = Q6_Wh_vmpa_WubRb(Q6_W_vcombine_VV(t0, em0), coef);
        const HVX_VectorPair pp1 = Q6_Wh_vmpa_WubRb(Q6_W_vcombine_VV(t1, em1), coef);
        const HVX_Vector plo0 = Q6_V_lo_W(pp0), phi0 = Q6_V_hi_W(pp0);
        const HVX_Vector plo1 = Q6_V_lo_W(pp1), phi1 = Q6_V_hi_W(pp1);
        a0 = Q6_Vqf16_vadd_Vqf16Vhf(a0, plo0); a1 = Q6_Vqf16_vadd_Vqf16Vhf(a1, phi0);
        a2 = Q6_Vqf16_vadd_Vqf16Vhf(a2, plo1); a3 = Q6_Vqf16_vadd_Vqf16Vhf(a3, phi1);
        const HVX_Vector pu0 = Q6_Vb_vshuffe_VbVb(Q6_Vhf_vadd_VhfVhf(phi0, v4), Q6_Vhf_vadd_VhfVhf(plo0, v4));
        const HVX_Vector pu1 = Q6_Vb_vshuffe_VbVb(Q6_Vhf_vadd_VhfVhf(phi1, v4), Q6_Vhf_vadd_VhfVhf(plo1, v4));
        sum0 = Q6_Vw_vrmpyacc_VwVubVb(sum0, pu0, ones);
        sum1 = Q6_Vw_vrmpyacc_VwVubVb(sum1, pu1, ones);
        dst[v]      = Q6_V_vxor_VV(pu0, v80);
        dst[v + 1u] = Q6_V_vxor_VV(pu1, v80);
    }
    *out_psum_i32 = Q6_Vw_vadd_VwVw(sum0, sum1);
    *out_zex_qf16 = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(a0, a1), Q6_Vqf16_vadd_Vqf16Vqf16(a2, a3));
}

__attribute__((noinline)) static bool hf_v7_softmax_col_i8(const hf_v7_ctx_t *c, uint8_t *blk,
                                                           hf_v7_col_i8meta_t *meta) {
    const uint32_t nv_img = c->L_img >> 2;
    const uint32_t lk_img = c->lk_img;
    const uint32_t n_sg   = (lk_img + (HF_V7_SG - 1u)) >> 2;
    const uint8_t *s_img  = blk + c->s_img_off;

    HVX_Vector m0 = Q6_V_vzero(), m1 = m0, m2 = m0, m3 = m0;
    for (uint32_t sg = 0u; sg < n_sg; ++sg) {
        const uint32_t t_base  = sg * HF_V7_SG;
        const uint32_t g_cnt   = HF_MIN(HF_V7_SG, lk_img - t_base);
        const uint32_t v_total = HF_MIN(g_cnt * 16u, nv_img - t_base * 16u);
        const HVX_Vector *sc_sg = (const HVX_Vector *)(s_img + (size_t)sg * 16384u);
        for (uint32_t v = 0u; v < v_total; v += 4u) {
            m0 = Q6_Vub_vmax_VubVub(m0, sc_sg[v]);      m1 = Q6_Vub_vmax_VubVub(m1, sc_sg[v + 1u]);
            m2 = Q6_Vub_vmax_VubVub(m2, sc_sg[v + 2u]); m3 = Q6_Vub_vmax_VubVub(m3, sc_sg[v + 3u]);
        }
    }
    HVX_Vector m_img = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(m0, m1), Q6_Vub_vmax_VubVub(m2, m3));
    m_img = Q6_Vub_vmax_VubVub(Q6_Vb_vshuffe_VbVb(m_img, m_img), Q6_Vb_vshuffo_VbVb(m_img, m_img));
    m_img = Q6_Vub_vmax_VubVub(Q6_Vh_vshuffe_VhVh(m_img, m_img), Q6_Vh_vshuffo_VhVh(m_img, m_img));

    const HVX_Vector mi32 = Q6_V_vand_VV(m_img, Q6_V_vsplat_R(0xFF));
    const HVX_VectorPred q_bad = Q6_Q_or_QQ(
        Q6_Q_vcmp_gt_VwVw(mi32, Q6_V_vsplat_R(254)),
        Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(20), mi32));
    HVX_Vector fb = Q6_V_vand_QR(q_bad, -1);
    for (int s = 64; s >= 4; s >>= 1) fb = Q6_V_vor_VV(fb, Q6_V_vror_VR(fb, s));
    const bool bad = Q6_R_vextract_VR(fb, 0) != 0;

    const HVX_Vector m_img_f = Q6_Vsf_vsub_VsfVsf(
        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(mi32), hf_vsplat_f32(0.5f)),
        hf_vsplat_f32(23.5f));

    const uint32_t ntxt_t = c->exact_txt >> 5;
    HVX_Vector tot_txt = Q6_V_vzero();
    HVX_Vector m_txt_f = hf_vsplat_f32(-1e20f);
    if (ntxt_t > 0u) {
        const uint32_t ntxt_vecs = ntxt_t * 16u;
        HVX_Vector *stxt = (HVX_Vector *)blk;
        HVX_Vector vmax_hf = Q6_Vh_vsplat_R(0xFBFFu);
        for (uint32_t r = 0u; r < ntxt_vecs; ++r) vmax_hf = Q6_Vhf_vmax_VhfVhf(vmax_hf, stxt[r]);
        const HVX_VectorPair mp = hf_hmx_f16_to_f32pair(vmax_hf);
        m_txt_f = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(mp), Q6_V_hi_W(mp));
        const HVX_Vector neg_mt = Q6_Vsf_vsub_VsfVsf(Q6_V_vzero(), m_txt_f);
        const HVX_Vector v_cut  = hf_vsplat_f32(-24.0f);
        for (uint32_t r = 0u; r < ntxt_vecs; ++r) {
            const HVX_VectorPair sf = hf_hmx_f16_to_f32pair(stxt[r]);
            HVX_Vector plo, phi;
            hf_v7_exp2_clamped_f32_x2(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sf), neg_mt),
                                      Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sf), neg_mt), v_cut, &plo, &phi);
            stxt[r] = hf_v7_narrow_hi_lo(phi, plo);
            tot_txt = Q6_Vsf_vadd_VsfVsf(tot_txt, Q6_Vsf_vadd_VsfVsf(plo, phi));
        }
    }

    uint8_t *p_i8_base = blk + (size_t)ntxt_t * 2048u;
    const HVX_Vector thr_i8 = Q6_Vub_vsub_VubVub_sat(m_img, Q6_Vb_vsplat_R(20));
    const HVX_Vector ref_i8 = Q6_Vb_vadd_VbVb(Q6_Vh_vasl_VhR(Q6_V_vand_VV(m_img, Q6_Vb_vsplat_R(0x1F)), 3), Q6_Vb_vsplat_R(40));
    const HVX_Vector tab    = *(const HVX_Vector *)hf_v7_tab_ex;
    const HVX_Vector two_hf = Q6_Vh_vsplat_R(0x4000);

    HVX_Vector psum_i32 = Q6_V_vzero();
    HVX_Vector tot_img  = Q6_V_vzero();
    for (uint32_t sg = 0u; sg < n_sg; ++sg) {
        const uint32_t t_base  = sg * HF_V7_SG;
        const uint32_t g_cnt   = HF_MIN(HF_V7_SG, lk_img - t_base);
        const uint32_t v_total = HF_MIN(g_cnt * 16u, nv_img - t_base * 16u);
        const HVX_Vector *sc_sg = (const HVX_Vector *)(s_img + (size_t)sg * 16384u);
        const HVX_Vector *sf_sg = sc_sg + g_cnt * 16u;
        HVX_Vector       *dst_sg = (HVX_Vector *)(p_i8_base + (size_t)sg * 8192u);
        HVX_Vector ps_sg, z_sg;
        hf_v7_exp_vecs_u8_zex(sc_sg, sf_sg, dst_sg, v_total, ref_i8, thr_i8, tab, &ps_sg, &z_sg);
        psum_i32 = Q6_Vw_vadd_VwVw(psum_i32, ps_sg);
        const HVX_VectorPair zs = Q6_Wsf_vmpy_VhfVhf(Q6_Vhf_equals_Vqf16(z_sg), two_hf);
        tot_img = Q6_Vsf_vadd_VsfVsf(tot_img, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(zs), Q6_V_hi_W(zs)));
    }

    const HVX_Vector inv128   = hf_vsplat_f32(1.0f / 128.0f);
    const HVX_Vector M_common = (ntxt_t > 0u) ? Q6_Vsf_vmax_VsfVsf(m_txt_f, m_img_f) : m_img_f;
    const HVX_Vector w_txt    = (ntxt_t > 0u) ? hf_v7_exp2_clamped_f32(Q6_Vsf_vsub_VsfVsf(m_txt_f, M_common)) : Q6_V_vzero();
    const HVX_Vector w_img    = hf_v7_exp2_clamped_f32(Q6_Vsf_vsub_VsfVsf(m_img_f, M_common));
    const HVX_Vector sum_all  = Q6_Vsf_vmax_VsfVsf(
        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(w_txt, tot_txt), Q6_Vsf_vmpy_VsfVsf(w_img, tot_img)),
        hf_vsplat_f32(1e-30f));
    const HVX_Vector inv_all  = hf_v7_recip_f32(sum_all);

    *(HVX_Vector *)meta->psum_u8    = psum_i32;
    *(HVX_Vector *)meta->w_txt_norm = Q6_Vsf_vmpy_VsfVsf(w_txt, inv_all);
    *(HVX_Vector *)meta->w_img_norm = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(w_img, inv128), inv_all);
    *(HVX_Vector *)meta->vmu_w      = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(w_img, tot_img), inv_all);
    return bad;
}

static void hf_v7_finish_col_f16(hf_v7_ctx_t *c, uint32_t h, uint32_t col, const uint8_t *ob, HVX_Vector *tmp) {
    const uint32_t so = c->o_row ? (2u * c->o_row) : 2u;
    const size_t base = c->o_row ? ((size_t)col * 32u * c->o_row + h) : ((size_t)h * c->L_q + col * 32u);
    HVX_Vector *out = (HVX_Vector *)(c->o + base * 256u);
    hf_v7_transpose_w((const HVX_Vector *)ob, 1u, out, so, tmp);
    hf_v7_transpose_w((const HVX_Vector *)(ob + 4096u), 1u, out + 1, so, tmp);
}

static void hf_v7_finish_col_i8(hf_v7_ctx_t *c, uint32_t h, uint32_t col, const uint8_t *ob,
                                const hf_v7_col_i8meta_t *meta, HVX_Vector *tmp) {
    const uint32_t h4 = h & 3u;
    const bool has_txt = (c->exact_txt > 0u);
    const HVX_Vector v_psum128 = Q6_Vw_vasl_VwR(*(const HVX_Vector *)meta->psum_u8, 7);
    const HVX_Vector v_wtxt    = *(const HVX_Vector *)meta->w_txt_norm;
    const HVX_Vector v_wimg    = *(const HVX_Vector *)meta->w_img_norm;
    const HVX_Vector v_vmuw    = *(const HVX_Vector *)meta->vmu_w;
    const float   *vmu         = c->vmu_f32[h4];
    const float   *vch_s       = c->vch_s[h4];
    const int32_t *vsum        = c->vsum_u8[h4];

    const uint32_t so = c->o_row ? (2u * c->o_row) : 2u;
    const size_t base = c->o_row ? ((size_t)col * 32u * c->o_row + h) : ((size_t)h * c->L_q + col * 32u);
    HVX_Vector *out   = (HVX_Vector *)(c->o + base * 256u);
    HVX_Vector *obf   = tmp + 32;
    const HVX_Vector *otxt_base = (const HVX_Vector *)(ob + 16384u);

    for (uint32_t d = 0u; d < 2u; ++d) {
        const uint8_t *ct = ob + (size_t)d * 8192u;
        const HVX_Vector *o0 = (const HVX_Vector *)(ct + 0u),    *o1 = (const HVX_Vector *)(ct + 2048u);
        const HVX_Vector *o2 = (const HVX_Vector *)(ct + 4096u), *o3 = (const HVX_Vector *)(ct + 6144u);
        const HVX_Vector *otxt = otxt_base + d * 32u;

        for (uint32_t rg = 0u; rg < 16u; ++rg) {
            HVX_Vector vr[4];
            hf_hvx_unpack_4bank_rg(o0[rg], o1[rg], o2[rg], o3[rg], &vr[0], &vr[1], &vr[2], &vr[3]);
            HVX_Vector ot[4];
            if (has_txt) {
                const HVX_VectorPair tp0 = hf_hmx_f16_to_f32pair(otxt[2u * rg]);
                const HVX_VectorPair tp1 = hf_hmx_f16_to_f32pair(otxt[2u * rg + 1u]);
                ot[0] = Q6_V_lo_W(tp0); ot[1] = Q6_V_hi_W(tp0);
                ot[2] = Q6_V_lo_W(tp1); ot[3] = Q6_V_hi_W(tp1);
            }
            HVX_Vector out_f[4];
            const uint32_t db = d * 64u + rg * 4u;
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t dim = db + q;
                const HVX_Vector vc = Q6_Vw_vsub_VwVw(
                    Q6_Vw_vadd_VwVw(vr[q], Q6_V_vsplat_R(vsum[dim] << 7)), v_psum128);
                HVX_Vector y = Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vc), Q6_Vsf_vmpy_VsfVsf(v_wimg, hf_vsplat_f32(vch_s[dim]))),
                    Q6_Vsf_vmpy_VsfVsf(v_vmuw, hf_vsplat_f32(vmu[dim])));
                if (has_txt) y = Q6_Vsf_vadd_VsfVsf(y, Q6_Vsf_vmpy_VsfVsf(ot[q], v_wtxt));
                out_f[q] = y;
            }
            obf[2u * rg]      = hf_v7_narrow_hi_lo(out_f[1], out_f[0]);
            obf[2u * rg + 1u] = hf_v7_narrow_hi_lo(out_f[3], out_f[2]);
        }
        hf_v7_transpose_w(obf, 1u, out + d, so, tmp);
    }
}

static inline void hf_v7_hmx_pv_col_f16(hf_v7_ctx_t *c, const uint8_t *v, const uint8_t *p,
                                        const uint8_t *norm, const uint64_t *nz_mask, uint8_t *o) {

    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)norm) : "memory");
    const bool use_skip = ((c->v7_flags & HF_V7_F_NO_ZERO_SKIP) == 0u);
    const size_t dim_stride = (size_t)c->lt_k * 2048u;

    if (!use_skip) {
        for (uint32_t d = 0u; d < 4u; ++d) {
            const uint8_t *a = v + (size_t)d * dim_stride, *w = p;
            for (uint32_t rem = c->lt_k; rem > 0u;) {
                const uint32_t n = hf_hmx_safe_chunk(a, 2048u, w, 2048u, rem);
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(2048u * n - 1u), "r"(a), "r"(w) : "memory");
                a += (size_t)n * 2048u; w += (size_t)n * 2048u; rem -= n;
            }
            asm volatile("mxswapacc.hf\n" ::: "memory");
            if (d > 0u) {
                asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
                asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + (size_t)(d - 1u) * 2048u), "r"(0u) : "memory");
                asm volatile("mxswapacc.hf\n" ::: "memory");
            }
        }
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 3u * 2048u), "r"(0u) : "memory");
        return;
    }

    uint16_t run_s[96], run_e[96];
    uint32_t n_runs = 0u, active_tiles = 0u, pos = 0u;
    while (pos < c->lt_k) {
        const uint32_t wi = pos >> 6;
        uint64_t word = nz_mask[wi] >> (pos & 63u);
        if (word == 0ULL) { pos = (wi + 1u) << 6; continue; }
        pos += (uint32_t)__builtin_ctzll(word);
        if (pos >= c->lt_k) break;
        const uint32_t s_pos = pos;
        while (pos < c->lt_k) {
            const uint32_t wj = pos >> 6, sh = pos & 63u;
            uint64_t inv = (~nz_mask[wj]) >> sh;
            if (inv == 0ULL) pos = HF_MIN(c->lt_k, (wj + 1u) << 6);
            else { pos = HF_MIN(c->lt_k, pos + (uint32_t)__builtin_ctzll(inv)); break; }
        }
        run_s[n_runs] = (uint16_t)s_pos;
        run_e[n_runs] = (uint16_t)pos;
        active_tiles += (pos - s_pos);
        ++n_runs;
    }
    c->nz_tiles_total   += c->lt_k;
    c->nz_tiles_skipped += (c->lt_k - active_tiles);

    if (n_runs == 0u) {
        for (uint32_t d = 0u; d < 4u; ++d) {
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + (size_t)d * 2048u), "r"(0u) : "memory");
        }
        return;
    }

    for (uint32_t d = 0u; d < 4u; ++d) {
        const uint8_t *v_base = v + (size_t)d * dim_stride;
        for (uint32_t r = 0u; r < n_runs; ++r) {
            const uint8_t *a = v_base + (size_t)run_s[r] * 2048u;
            const uint8_t *w = p      + (size_t)run_s[r] * 2048u;
            for (uint32_t rem = (uint32_t)(run_e[r] - run_s[r]); rem > 0u;) {
                const uint32_t n = hf_hmx_safe_chunk(a, 2048u, w, 2048u, rem);
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(2048u * n - 1u), "r"(a), "r"(w) : "memory");
                a += (size_t)n * 2048u; w += (size_t)n * 2048u; rem -= n;
            }
        }
        asm volatile("mxswapacc.hf\n" ::: "memory");
        if (d > 0u) {
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + (size_t)(d - 1u) * 2048u), "r"(0u) : "memory");
            asm volatile("mxswapacc.hf\n" ::: "memory");
        }
    }
    asm volatile("mxswapacc.hf\n" ::: "memory");
    asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 3u * 2048u), "r"(0u) : "memory");
}

static inline void hf_v7_hmx_pv_col_i8(const hf_v7_ctx_t *c, const uint8_t *v_txt, const uint8_t *v_u8,
                                       const uint8_t *p_blk, uint8_t *o_blk) {
    const uint32_t ntxt_t = c->exact_txt >> 5;
    if (ntxt_t > 0u) {
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)c->unit_f16) : "memory");
        asm volatile("mxclracc.hf\n" ::: "memory");
        uint8_t *o_txt = o_blk + 16384u;
        for (uint32_t d = 0u; d < 4u; ++d) {
            const uint8_t *a = v_txt + (size_t)d * ntxt_t * 2048u, *w = p_blk;
            for (uint32_t rem = ntxt_t; rem > 0u;) {
                const uint32_t n = hf_hmx_safe_chunk(a, 2048u, w, 2048u, rem);
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(2048u * n - 1u), "r"(a), "r"(w) : "memory");
                a += (size_t)n * 2048u; w += (size_t)n * 2048u; rem -= n;
            }
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o_txt + (size_t)d * 2048u), "r"(0u) : "memory");
        }
    }

    hf_hmx_setup_4bank_int(c->int_s0, c->int_s1, c->int_s2, c->int_s3);
    const uint8_t *p_i8 = p_blk + (size_t)ntxt_t * 2048u;
    for (uint32_t d = 0u; d < 2u; ++d) {
        const uint8_t *a = v_u8 + (size_t)d * c->lt_img * 2048u;
        const uint8_t *w = p_i8;
        for (uint32_t rem = c->lt_img; rem > 0u;) {
            const uint32_t n = hf_hmx_safe_chunk(a, 2048u, w, 1024u, rem);
            asm volatile("{\n activation.ub = mxmem(%2, %0):deep\n weight.b = mxmem(%3, %1)\n}\n"
                         :: "r"(2048u * n - 1u), "r"(1024u * n - 1u), "r"(a), "r"(w) : "memory");
            a += (size_t)n * 2048u; w += (size_t)n * 1024u; rem -= n;
        }
        uint8_t *ct = o_blk + (size_t)d * 8192u;
        hf_hmx_drain_4bank_int(ct, ct + 2048u, ct + 4096u, ct + 6144u);
    }
}

static inline void hf_v7_hmx_qk_col(hf_v7_ctx_t *c, uint32_t hb, const uint8_t *kt_txt, const uint8_t *k_img,
                                    const uint8_t *q_i8, const uint8_t *q_f16, const uint8_t *sw, uint8_t *s_blk) {
    const uint32_t ntxt_t = c->exact_txt >> 5;
    if (ntxt_t > 0u) {
        uint64_t t0 = c->do_prof ? hf_v7_pcycles() : 0ULL;
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)c->unit_f16) : "memory");
        if (ntxt_t == 1u) {
            asm volatile("mxclracc.hf\n" ::: "memory");
            const uint8_t *ap = kt_txt, *wp = q_f16;
            for (uint32_t rem = 4u; rem > 0u;) {
                const uint32_t n = hf_hmx_safe_chunk(ap, 2048u, wp, 2048u, rem);
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(2048u * n - 1u), "r"(ap), "r"(wp) : "memory");
                ap += (size_t)n * 2048u; wp += (size_t)n * 2048u; rem -= n;
            }
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(s_blk), "r"(0u) : "memory");
        } else {
            asm volatile("mxclracc.hf\n" ::: "memory");
            asm volatile("mxswapacc.hf\n" ::: "memory");
            asm volatile("mxclracc.hf\n" ::: "memory");
            for (uint32_t tt = 0u; tt < ntxt_t; ++tt) {
                const uint8_t *ap = kt_txt + (size_t)tt * HF_V7_KT_BYTES;
                const uint8_t *wp = q_f16;
                for (uint32_t rem = 4u; rem > 0u;) {
                    const uint32_t n = hf_hmx_safe_chunk(ap, 2048u, wp, 2048u, rem);
                    asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                                 :: "r"(2048u * n - 1u), "r"(ap), "r"(wp) : "memory");
                    ap += (size_t)n * 2048u; wp += (size_t)n * 2048u; rem -= n;
                }
                asm volatile("mxswapacc.hf\n" ::: "memory");
                if (tt > 0u) {
                    asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
                    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(s_blk + (size_t)(tt - 1u) * 2048u), "r"(0u) : "memory");
                    asm volatile("mxswapacc.hf\n" ::: "memory");
                }
            }
            asm volatile("mxswapacc.hf\n" ::: "memory");
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(s_blk + (size_t)(ntxt_t - 1u) * 2048u), "r"(0u) : "memory");
        }
        asm volatile("mxclracc\n" ::: "memory");
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        if (c->do_prof) c->prof.hmx_qk_txt_cyc += hf_v7_pcycles() - t0;
    }

    uint64_t t1 = c->do_prof ? hf_v7_pcycles() : 0ULL;
    const uint32_t nruns = c->nkc[hb];
    const uint32_t *kc   = c->kc[hb];
    uint8_t *s_img       = s_blk + c->s_img_off;
    const uint32_t lk    = c->lk_img;

    for (uint32_t j = 0u; j < nruns; ++j) {
        const uint32_t b_lo  = (j & 1u) ? 2u : 0u;
        const uint32_t b_hi  = b_lo + 1u;
        const uint32_t c_ret = (j & 1u) ? 0xA001u : 0x8001u;
        const uint32_t c_clr = (j & 1u) ? 0xB002u : 0x9002u;
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(sw + (size_t)j * 512u) | b_lo) : "memory");
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(sw + (size_t)j * 512u + 256u) | b_hi) : "memory");

        const uint32_t i0 = kc[j], i1 = kc[j + 1u];
        if (i0 >= i1) continue;

        uint8_t *prev_sc = NULL, *prev_sf = NULL;
        for (uint32_t i = i0; i < i1; ++i) {
            const uint32_t sg    = i >> 2;
            const uint32_t kk    = i & 3u;
            const uint32_t g_cnt = HF_MIN(HF_V7_SG, lk - (sg << 2));
            uint8_t *s_sg = s_img + (size_t)sg * 16384u;
            uint8_t *s_c  = s_sg + (size_t)kk * 2048u;
            uint8_t *s_f  = s_sg + (size_t)(g_cnt + kk) * 2048u;
            asm volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                         :: "r"(k_img + (size_t)i * 8192u), "r"(8191u), "r"(q_i8), "r"(4095u) : "memory");
            asm volatile("mxswapacc\n" ::: "memory");
            if (i > i0) {
                asm volatile("cvt.ub = acc(%0)\n" :: "r"(c_ret) : "memory");
                asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_sc), "r"(0u) : "memory");
                asm volatile("cvt.ub = acc(%0)\n" :: "r"(c_clr) : "memory");
                asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_sf), "r"(0u) : "memory");
                asm volatile("mxswapacc\n" ::: "memory");
            }
            prev_sc = s_c;
            prev_sf = s_f;
        }
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("cvt.ub = acc(%0)\n" :: "r"(c_ret) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_sc), "r"(0u) : "memory");
        asm volatile("cvt.ub = acc(%0)\n" :: "r"(c_clr) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_sf), "r"(0u) : "memory");
    }
    if (c->do_prof) c->prof.hmx_qk_img_cyc += hf_v7_pcycles() - t1;
}

static void hf_v7_hvx_round(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v7_round_t *r = &((const hf_v7_step_t *)arg)->cur;
    hf_v7_ctx_t *c = r->c;
    const uint32_t f0   = hf_v7_div_mul31(ith * c->br, c->rcp_nth);
    const uint32_t f1   = hf_v7_div_mul31((ith + 1u) * c->br, c->rcp_nth);
    const uint32_t lt_q = c->lt_q;
    const bool p0 = (c->do_prof && ith == 0u);
    uint64_t t;

    if (r->fin >= 0 && f0 < f1) {
        t = p0 ? hf_v7_pcycles() : 0ULL;
        const uint32_t fb = (uint32_t)r->fin & 1u;
        uint32_t g = (uint32_t)r->fin * c->br + f0;
        if (g < c->N) {
            uint32_t h   = hf_v7_div_mul31(g, c->rcp_ltq);
            uint32_t col = g - h * lt_q;
            for (uint32_t i = f0; i < f1 && g < c->N; ++i, ++g) {
                if (c->use_i8_pv) {
                    hf_v7_finish_col_i8(c, h, col,
                                        c->ob[fb] + (size_t)i * c->col_o, &c->i8meta[fb][i], c->tmp + ith * 128u);
                } else {
                    hf_v7_finish_col_f16(c, h, col,
                                         c->ob[fb] + (size_t)i * c->col_o, c->tmp + ith * 128u);
                }
                if (++col == lt_q) { col = 0u; ++h; }
            }
        }
        if (p0) c->prof.hvx_fin_cyc += hf_v7_pcycles() - t;
    }
    if (r->soft >= 0 && f0 < f1) {
        t = p0 ? hf_v7_pcycles() : 0ULL;
        const uint32_t sb = (uint32_t)r->soft & 1u;
        uint32_t g = (uint32_t)r->soft * c->br + f0;
        if (g < c->N) {
            uint32_t h   = hf_v7_div_mul31(g, c->rcp_ltq);
            uint32_t col = g - h * lt_q;
            for (uint32_t i = f0; i < f1 && g < c->N; ++i, ++g) {
                bool is_bad = c->use_i8_pv
                    ? hf_v7_softmax_col_i8(c, c->sp[sb] + (size_t)i * c->col_s, &c->i8meta[sb][i])
                    : hf_v7_softmax_col_f16(c, c->sp[sb] + (size_t)i * c->col_s,
                                            (HVX_Vector *)(c->nw[sb] + (size_t)i * HF_V7_COL_N),
                                            c->nz_mask[sb][i], c->tmp + ith * 128u);
                if (is_bad) c->bad[h] = 1u;
                if (++col == lt_q) { col = 0u; ++h; }
            }
        }
        if (p0) c->prof.hvx_soft_cyc += hf_v7_pcycles() - t;
    }
    if (r->kmh >= 0) {
        t = p0 ? hf_v7_pcycles() : 0ULL;
        hf_v7_kv_mean_part(c, (uint32_t)r->kmh, ith, nth);
        if (p0) c->prof.hvx_kmean_cyc += hf_v7_pcycles() - t;
    }
    if (r->vmxh >= 0) {
        t = p0 ? hf_v7_pcycles() : 0ULL;
        hf_v7_v_max_part(c, (uint32_t)r->vmxh, ith, nth);
        if (p0) c->prof.hvx_vpack_cyc += hf_v7_pcycles() - t;
    }
    if (r->ktxth >= 0) {
        t = p0 ? hf_v7_pcycles() : 0ULL;
        hf_v7_pack_k_txt(c, (uint32_t)r->ktxth, ith, nth);
        if (p0) c->prof.hvx_kpack_cyc += hf_v7_pcycles() - t;
    }
    if (r->kah >= 0) {
        t = p0 ? hf_v7_pcycles() : 0ULL;
        hf_v7_k_pack_tiles(c, (uint32_t)r->kah, (uint32_t)r->kaj, ith, nth);
        if (p0) c->prof.hvx_kpack_cyc += hf_v7_pcycles() - t;
    }
    if (r->vh >= 0) {
        t = p0 ? hf_v7_pcycles() : 0ULL;
        if (c->use_i8_pv) hf_v7_pack_v_i8(c, (uint32_t)r->vh, r->vt0, r->vt1, r->v_is_first, ith, nth);
        else              hf_v7_pack_v_f16(c, (uint32_t)r->vh, r->vt0, r->vt1, ith, nth);
        if (p0) c->prof.hvx_vpack_cyc += hf_v7_pcycles() - t;
    }
    if (r->packq >= 0 && f0 < f1) {
        t = p0 ? hf_v7_pcycles() : 0ULL;
        const uint32_t b = (uint32_t)r->packq & 1u;
        uint32_t g = (uint32_t)r->packq * c->br + f0;
        if (g < c->N) {
            uint32_t h   = hf_v7_div_mul31(g, c->rcp_ltq);
            uint32_t col = g - h * lt_q;
            for (uint32_t i = f0; i < f1 && g < c->N; ++i, ++g) {
                hf_v7_pack_q_col(c, h, col,
                                 c->qw[b] + (size_t)i * HF_V7_COL_Q,
                                 c->exact_txt ? (c->qtw[b] + (size_t)i * HF_V7_COL_QT) : NULL,
                                 c->sw[b] + (size_t)i * c->col_w,
                                 c->tmp + ith * 128u);
                if (++col == lt_q) { col = 0u; ++h; }
            }
        }
        if (p0) c->prof.hvx_qpack_cyc += hf_v7_pcycles() - t;
    }
}

static void hf_v7_hmx_round(void *arg) {
    const hf_v7_round_t *r = &((const hf_v7_step_t *)arg)->cur;
    hf_v7_ctx_t *c = r->c;
    const uint32_t lt_q = c->lt_q;
    uint64_t ta0 = c->do_prof ? hf_v7_pcycles() : 0ULL;
    if (r->pv >= 0) {
        uint64_t tp0 = c->do_prof ? hf_v7_pcycles() : 0ULL;
        const uint32_t b = (uint32_t)r->pv & 1u;
        uint32_t g = (uint32_t)r->pv * c->br;
        if (g < c->N) {
            uint32_t h   = hf_v7_div_mul31(g, c->rcp_ltq);
            uint32_t col = g - h * lt_q;
            if (c->use_i8_pv) {
                for (uint32_t i = 0u; i < c->br && g < c->N; ++i, ++g) {
                    const uint32_t hb = h & 1u;
                    hf_v7_hmx_pv_col_i8(c, c->exact_txt ? c->vb_txt[hb] : NULL, c->vb[hb],
                                        c->sp[b] + (size_t)i * c->col_s,
                                        c->ob[b] + (size_t)i * c->col_o);
                    if (++col == lt_q) { col = 0u; ++h; }
                }
            } else {
                asm volatile("mxclracc.hf\n" ::: "memory");
                asm volatile("mxswapacc.hf\n" ::: "memory");
                asm volatile("mxclracc.hf\n" ::: "memory");
                for (uint32_t i = 0u; i < c->br && g < c->N; ++i, ++g) {
                    hf_v7_hmx_pv_col_f16(c, c->vb[h & 1u], c->sp[b] + (size_t)i * c->col_s,
                                         c->nw[b] + (size_t)i * HF_V7_COL_N, c->nz_mask[b][i],
                                         c->ob[b] + (size_t)i * c->col_o);
                    if (++col == lt_q) { col = 0u; ++h; }
                }
            }
        }
        if (c->do_prof) c->prof.hmx_pv_cyc += hf_v7_pcycles() - tp0;
    }
    if (r->qk >= 0) {
        const uint32_t b = (uint32_t)r->qk & 1u;
        uint32_t g = (uint32_t)r->qk * c->br;
        if (g < c->N) {
            if (c->exact_txt == 0u) {
                asm volatile("mxclracc\n" ::: "memory");
                asm volatile("mxswapacc\n" ::: "memory");
                asm volatile("mxclracc\n" ::: "memory");
            }
            uint32_t h   = hf_v7_div_mul31(g, c->rcp_ltq);
            uint32_t col = g - h * lt_q;
            for (uint32_t i = 0u; i < c->br && g < c->N; ++i, ++g) {
                const uint32_t hb = h & 1u;
                hf_v7_hmx_qk_col(c, hb, c->exact_txt ? c->kt_txt[hb] : NULL, c->kb[hb],
                                 c->qw[b] + (size_t)i * HF_V7_COL_Q,
                                 c->exact_txt ? (c->qtw[b] + (size_t)i * HF_V7_COL_QT) : NULL,
                                 c->sw[b] + (size_t)i * c->col_w,
                                 c->sp[b] + (size_t)i * c->col_s);
                if (++col == lt_q) { col = 0u; ++h; }
            }
        }
    }
    if (c->do_prof) c->prof.hmx_active_cyc += hf_v7_pcycles() - ta0;
}

#define HF_V7_F(h) (c->head_f[(h)])
#define HF_V7_E(h) (c->head_e[(h)])

static void hf_v7_plan(hf_v7_ctx_t *c, int32_t r, hf_v7_round_t *t) {
    const int32_t NS = (int32_t)c->NS, nkr = (int32_t)c->nk_rounds;
    t->c = c;
    t->fin = -1; t->soft = -1; t->packq = -1;
    t->kmh = -1; t->vmxh = -1; t->ktxth = -1;
    t->kah = -1; t->kaj  = -1; t->vh    = -1;
    t->vt0 = 0u; t->vt1  = 0u;
    t->v_is_first = false;
    t->v_is_last  = false;
    t->pv = -1; t->qk = -1;
    if (r - 2 >= 0 && r - 2 < NS) t->fin   = r - 2;
    if (r     >= 0 && r     < NS) t->soft  = r;
    if (r + 2 >= 0 && r + 2 < NS) t->packq = r + 2;
    if (r - 1 >= 0 && r - 1 < NS) t->pv    = r - 1;
    if (r + 1 >= 0 && r + 1 < NS) t->qk    = r + 1;

    while (c->hm < c->H && r > HF_V7_F(c->hm) - 2 - nkr) ++c->hm;
    for (uint32_t h = c->hm; h < c->H && h < c->hm + 2u; ++h) {
        if (r == HF_V7_F(h) - 3 - nkr) t->kmh = (int32_t)h;
        if (c->use_i8_pv && r == HF_V7_F(h) - 2 - nkr) t->vmxh = (int32_t)h;
    }

    while (c->hq < c->H && r > HF_V7_F(c->hq) - 3) ++c->hq;
    for (uint32_t h = c->hq; h < c->H && h < c->hq + 2u; ++h) {
        const int32_t j = r - (HF_V7_F(h) - 1 - nkr);
        if (j + 1 >= 0 && j + 1 < nkr) {
            t->kah = (int32_t)h; t->kaj = j + 1;
            if (c->exact_txt > 0u && j + 1 == 0) t->ktxth = (int32_t)h;
        }
    }

    while (c->hv < c->H && r > HF_V7_F(c->hv)) ++c->hv;
    if (c->hv < c->H) {
        const uint32_t h = c->hv;
        const int32_t b = HF_V7_F(h);
        if (c->use_i8_pv) {
            const int32_t a_free = h >= 2u ? (HF_V7_E(h - 2u) + 2) : (h == 1u ? (HF_V7_F(0u) + 1) : -(nkr + 1));
            const int32_t a_vmx  = b - 1 - nkr;
            const int32_t a      = HF_MAX(a_free, a_vmx);
            const int32_t n      = b - a + 1;
            if (r >= a && r <= b && n >= 1) {
                const uint32_t ui   = (uint32_t)(r - a);
                const uint32_t rcpn = hf_v7_compute_rcp31((uint32_t)n);
                t->vh         = (int32_t)h;
                t->vt0        = hf_v7_div_mul31(ui * c->lt_img, rcpn);
                t->vt1        = hf_v7_div_mul31((ui + 1u) * c->lt_img, rcpn);
                t->v_is_first = (ui == 0u);
                t->v_is_last  = (ui + 1u == (uint32_t)n);
            }
        } else {
            const int32_t a = h >= 2u ? HF_V7_E(h - 2u) + 2 : (h == 1u ? HF_V7_F(0u) + 1 : -(nkr + 2));
            const int32_t s = b - 2 - nkr, before = HF_MAX(s - a, 0);
            const bool avoid = b - 2 >= a;
            const int32_t n = avoid ? before + 3 : b - a + 1;
            const int32_t i = !avoid ? r - a : (r < s ? r - a : (r >= b - 2 ? before + r - (b - 2) : -1));
            if (r >= a && i >= 0 && n >= 1) {
                const uint32_t nth  = c->env->n_hvx;
                const uint32_t ng   = hf_v7_div_mul31(c->lt_k + nth - 1u, c->rcp_nth);
                const uint32_t rcpn = hf_v7_compute_rcp31((uint32_t)n);
                const uint32_t ui   = (uint32_t)i;
                const uint32_t g0   = hf_v7_div_mul31(ui * ng, rcpn);
                const uint32_t g1   = hf_v7_div_mul31((ui + 1u) * ng, rcpn);
                const uint32_t vt0  = HF_MIN(g0 * nth, c->lt_k);
                const uint32_t vt1  = HF_MIN(g1 * nth, c->lt_k);
                if (vt0 < vt1) {
                    t->vh  = (int32_t)h;
                    t->vt0 = vt0;
                    t->vt1 = vt1;
                }
            }
        }
    }
}

typedef struct {
    const __fp16 *Q, *K, *V;
    __fp16       *O;
    float        *scr;
    uint32_t      h, L_q, L_k, lt_k, o_row;
    bool          prepacked_v;
} hf_v7_redo_ctx_t;

static void hf_v7_redo_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v7_redo_ctx_t *r = (const hf_v7_redo_ctx_t *)arg;
    const uint32_t L_q = r->L_q, L_k = r->L_k;
    float *scores = r->scr + (size_t)ith * HF_ALIGN_UP(L_k, 32u);
    uint16_t v_unpack[128] __attribute__((aligned(128)));

    for (uint32_t q = ith; q < L_q; q += nth) {
        const HVX_Vector *qrow = (const HVX_Vector *)(r->Q + (size_t)q * 128u);
        const HVX_VectorPair qp0 = hf_v7_seq_f16_to_f32pair(qrow[0]);
        const HVX_VectorPair qp1 = hf_v7_seq_f16_to_f32pair(qrow[1]);
        const HVX_Vector q0 = Q6_V_lo_W(qp0), q1 = Q6_V_hi_W(qp0), q2 = Q6_V_lo_W(qp1), q3 = Q6_V_hi_W(qp1);

        float smax = -1e30f;
        for (uint32_t k = 0u; k < L_k; ++k) {
            const HVX_Vector *krow = (const HVX_Vector *)(r->K + (size_t)k * 128u);
            const HVX_VectorPair kp0 = hf_v7_seq_f16_to_f32pair(krow[0]);
            const HVX_VectorPair kp1 = hf_v7_seq_f16_to_f32pair(krow[1]);
            HVX_Vector acc = Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q0, Q6_V_lo_W(kp0)), Q6_Vsf_vmpy_VsfVsf(q1, Q6_V_hi_W(kp0))),
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q2, Q6_V_lo_W(kp1)), Q6_Vsf_vmpy_VsfVsf(q3, Q6_V_hi_W(kp1))));
            float s = hf_v7_hsum_f32(acc);
            scores[k] = s;
            if (s > smax) smax = s;
        }
        const HVX_Vector vm = hf_vsplat_f32(smax);
        HVX_Vector vtot = Q6_V_vzero();
        for (uint32_t k = 0u; k < L_k; k += 32u) {
            HVX_Vector d = Q6_Vsf_vsub_VsfVsf(hf_load_u(scores + k), vm);
            HVX_Vector p = hf_v7_exp2_fast_f32(d);
            p = Q6_V_vand_QV(Q6_Q_vcmp_gt_VsfVsf(d, hf_vsplat_f32(-125.0f)), p);
            hf_store_u(scores + k, p);
            vtot = Q6_Vsf_vadd_VsfVsf(vtot, p);
        }
        const float inv_tot = 1.0f / HF_MAX(hf_v7_hsum_f32(vtot), 1e-30f);
        HVX_Vector o0 = Q6_V_vzero(), o1 = o0, o2 = o0, o3 = o0;
        for (uint32_t k = 0u; k < L_k; ++k) {
            const float pk = scores[k];
            if (pk == 0.0f) continue;
            const HVX_Vector vp = hf_vsplat_f32(pk);
            const HVX_Vector *vrow = NULL;
            if (r->prepacked_v) {
                const uint32_t t = k >> 5, kk = k & 31u;
                const uint16_t *vbase = (const uint16_t *)r->V;
                for (uint32_t d4 = 0u; d4 < 4u; ++d4) {
                    const uint16_t *tile = vbase + ((size_t)d4 * r->lt_k + t) * 1024u;
                    for (uint32_t ri = 0u; ri < 16u; ++ri) {
                        v_unpack[d4 * 32u + 2u * ri]      = tile[ri * 64u + 2u * kk];
                        v_unpack[d4 * 32u + 2u * ri + 1u] = tile[ri * 64u + 2u * kk + 1u];
                    }
                }
                vrow = (const HVX_Vector *)v_unpack;
            } else {
                vrow = (const HVX_Vector *)(r->V + (size_t)k * 128u);
            }
            const HVX_VectorPair vp0 = hf_v7_seq_f16_to_f32pair(vrow[0]);
            const HVX_VectorPair vp1 = hf_v7_seq_f16_to_f32pair(vrow[1]);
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
        dst[0] = hf_v7_f32pair_to_seq_f16(o0, o1);
        dst[1] = hf_v7_f32pair_to_seq_f16(o2, o3);
    }
}

typedef struct {
    hf_v7_ctx_t *c;
    uint32_t     h;
    uint32_t     r_br;
    uint32_t     c0;
    uint32_t     cnt;
    uint32_t     prev_c0;
    uint32_t     prev_cnt;
    uint8_t     *unit_f16;
    uint8_t     *kt_all;
    uint8_t     *vt_all;
    uint8_t     *q_buf;
    uint8_t     *s_buf;
    uint8_t     *o_buf;
    uint8_t     *nw_buf;
    HVX_Vector  *tmp;
    float        sq, sk, sv;
    float        inv_sqsk, inv_sv;
    float        th_qmax[8], th_kmax[8], th_vmax[8];
} hf_v7_hmx_redo_t;

static inline float hf_v7_pow2_scale_for_max(float mx, int32_t target_exp) {
    if (mx < 1e-6f) return 1.0f;
    uint32_t u = hf_f32_bits(mx);
    int32_t e  = (int32_t)((u >> 23) & 0xFFu) - 127;
    int32_t sh = target_exp - e;
    if (sh < -14) sh = -14;
    if (sh > 12)  sh = 12;
    uint32_t su = (uint32_t)(sh + 127) << 23;
    float f;
    memcpy(&f, &su, 4);
    return f;
}

static void hf_v7_redo_max_worker(uint32_t ith, uint32_t nth, void *arg) {
    (void)nth;
    hf_v7_hmx_redo_t *rd = (hf_v7_hmx_redo_t *)arg;
    const hf_v7_ctx_t *c = rd->c;
    const HVX_Vector absm = Q6_Vh_vsplat_R(0x7FFF);
    const uint32_t h = rd->h;
    const uint32_t rcp_nth = c->rcp_nth;

    const uint32_t qa = hf_v7_div_mul31(ith * c->L_q, rcp_nth);
    const uint32_t qb = hf_v7_div_mul31((ith + 1u) * c->L_q, rcp_nth);
    HVX_Vector mq = Q6_V_vzero();
    for (uint32_t m = qa; m < qb; ++m) {
        const HVX_Vector *qr = (const HVX_Vector *)(c->q + ((size_t)h * c->L_q + m) * 256u);
        mq = Q6_Vhf_vmax_VhfVhf(mq, Q6_V_vand_VV(qr[0], absm));
        mq = Q6_Vhf_vmax_VhfVhf(mq, Q6_V_vand_VV(qr[1], absm));
    }
    rd->th_qmax[ith] = hf_v7_hmax_f16(mq);

    const uint32_t ka = hf_v7_div_mul31(ith * c->L_k, rcp_nth);
    const uint32_t kb = hf_v7_div_mul31((ith + 1u) * c->L_k, rcp_nth);
    HVX_Vector mk = Q6_V_vzero(), mv = Q6_V_vzero();
    for (uint32_t m = ka; m < kb; ++m) {
        const HVX_Vector *kr = (const HVX_Vector *)(c->k + ((size_t)h * c->L_k + m) * 256u);
        mk = Q6_Vhf_vmax_VhfVhf(mk, Q6_V_vand_VV(kr[0], absm));
        mk = Q6_Vhf_vmax_VhfVhf(mk, Q6_V_vand_VV(kr[1], absm));
    }
    if (c->prepacked_v) {
        const uint32_t tot_v = 4u * c->lt_k * 16u;
        const uint32_t va = hf_v7_div_mul31(ith * tot_v, rcp_nth);
        const uint32_t vb = hf_v7_div_mul31((ith + 1u) * tot_v, rcp_nth);
        const HVX_Vector *vp = (const HVX_Vector *)(c->v + (size_t)h * 4u * c->lt_k * 2048u);
        for (uint32_t i = va; i < vb; ++i) mv = Q6_Vhf_vmax_VhfVhf(mv, Q6_V_vand_VV(vp[i], absm));
    } else {
        for (uint32_t m = ka; m < kb; ++m) {
            const HVX_Vector *vr = (const HVX_Vector *)(c->v + ((size_t)h * c->L_k + m) * 256u);
            mv = Q6_Vhf_vmax_VhfVhf(mv, Q6_V_vand_VV(vr[0], absm));
            mv = Q6_Vhf_vmax_VhfVhf(mv, Q6_V_vand_VV(vr[1], absm));
        }
    }
    rd->th_kmax[ith] = hf_v7_hmax_f16(mk);
    rd->th_vmax[ith] = hf_v7_hmax_f16(mv);
}

static void hf_v7_redo_pack_kv_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v7_hmx_redo_t *rd = (const hf_v7_hmx_redo_t *)arg;
    const hf_v7_ctx_t *c = rd->c;
    const uint32_t h = rd->h;
    const HVX_Vector v_sk = hf_v7_splat_f16(rd->sk);
    const HVX_Vector v_sv = hf_v7_splat_f16(rd->sv);

    const uint8_t *kbase = c->k + (size_t)h * c->L_k * 256u;
    const uint32_t total_r = c->lt_k * 16u;
    for (uint32_t idx = ith; idx < total_r; idx += nth) {
        const uint32_t tt = idx >> 4;
        const uint32_t r  = idx & 15u;
        const uint8_t *tbase = kbase + (size_t)tt * 32u * 256u;
        uint8_t *tdst = rd->kt_all + (size_t)tt * HF_V7_KT_BYTES;
        const HVX_Vector *re = (const HVX_Vector *)(tbase + (size_t)(2u * r) * 256u);
        const HVX_Vector *ro = (const HVX_Vector *)(tbase + (size_t)(2u * r + 1u) * 256u);
        const HVX_Vector e0 = Q6_Vhf_vmpy_VhfVhf(re[0], v_sk), o0 = Q6_Vhf_vmpy_VhfVhf(ro[0], v_sk);
        const HVX_Vector e1 = Q6_Vhf_vmpy_VhfVhf(re[1], v_sk), o1 = Q6_Vhf_vmpy_VhfVhf(ro[1], v_sk);
        const HVX_VectorPair p0 = Q6_W_vshuff_VVR(o0, e0, -2);
        const HVX_VectorPair p1 = Q6_W_vshuff_VVR(o1, e1, -2);
        ((HVX_Vector *)(tdst + 0u * 2048u))[r] = Q6_V_lo_W(p0);
        ((HVX_Vector *)(tdst + 1u * 2048u))[r] = Q6_V_hi_W(p0);
        ((HVX_Vector *)(tdst + 2u * 2048u))[r] = Q6_V_lo_W(p1);
        ((HVX_Vector *)(tdst + 3u * 2048u))[r] = Q6_V_hi_W(p1);
    }

    const uint32_t ta = hf_v7_div_mul31(ith * c->lt_k, c->rcp_nth);
    const uint32_t tb = hf_v7_div_mul31((ith + 1u) * c->lt_k, c->rcp_nth);
    if (c->prepacked_v) {
        const size_t h_off = (size_t)h * 4u * c->lt_k * 2048u;
        for (uint32_t d = 0u; d < 4u; ++d) {
            const uint8_t *sbase = c->v + h_off + (size_t)d * c->lt_k * 2048u;
            uint8_t       *dbase = rd->vt_all + (size_t)d * c->lt_k * 2048u;
            for (uint32_t t = ta; t < tb; ++t) {
                const HVX_Vector *sv = (const HVX_Vector *)(sbase + (size_t)t * 2048u);
                HVX_Vector       *dv = (HVX_Vector *)(dbase + (size_t)t * 2048u);
                for (uint32_t i = 0u; i < 16u; ++i) dv[i] = Q6_Vhf_vmpy_VhfVhf(sv[i], v_sv);
            }
        }
    } else {
        HVX_Vector *tmp = rd->tmp + ith * 128u, *buf = tmp + 32;
        for (uint32_t t = ta; t < tb; ++t) {
            const HVX_Vector *in = (const HVX_Vector *)(c->v + ((size_t)h * c->L_k + t * 32u) * 256u);
            for (uint32_t f = 0u; f < 2u; ++f) {
                hf_v7_transpose_w(in + f, 2u, buf, 1u, tmp);
                HVX_Vector *d0 = (HVX_Vector *)(rd->vt_all + ((size_t)(2u * f) * c->lt_k + t) * 2048u);
                HVX_Vector *d1 = (HVX_Vector *)(rd->vt_all + ((size_t)(2u * f + 1u) * c->lt_k + t) * 2048u);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    d0[i] = Q6_Vhf_vmpy_VhfVhf(buf[i], v_sv);
                    d1[i] = Q6_Vhf_vmpy_VhfVhf(buf[16u + i], v_sv);
                }
            }
        }
    }
}

static void hf_v7_redo_pack_q_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v7_hmx_redo_t *rd = (const hf_v7_hmx_redo_t *)arg;
    const hf_v7_ctx_t *c = rd->c;
    const HVX_Vector v_sq = hf_v7_splat_f16(rd->sq);
    HVX_Vector *tmp = rd->tmp + ith * 128u, *x = tmp + 32;
    for (uint32_t i = ith; i < rd->cnt; i += nth) {
        const uint32_t col = rd->c0 + i;
        const HVX_Vector *in = (const HVX_Vector *)(c->q + ((size_t)rd->h * c->L_q + col * 32u) * 256u);
        hf_v7_transpose_w(in, 2u, x, 1u, tmp);
        hf_v7_transpose_w(in + 1, 2u, x + 32, 1u, tmp);
        HVX_Vector *qd = (HVX_Vector *)(rd->q_buf + (size_t)i * HF_V7_COL_QT);
        for (uint32_t j = 0u; j < 64u; ++j) qd[j] = Q6_Vhf_vmpy_VhfVhf(x[j], v_sq);
    }
}

static void hf_v7_redo_hmx_qk(void *arg) {
    const hf_v7_hmx_redo_t *rd = (const hf_v7_hmx_redo_t *)arg;
    const hf_v7_ctx_t *c = rd->c;
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)rd->unit_f16) : "memory");
    asm volatile("mxclracc.hf\n" ::: "memory");
    asm volatile("mxswapacc.hf\n" ::: "memory");
    asm volatile("mxclracc.hf\n" ::: "memory");
    for (uint32_t i = 0u; i < rd->cnt; ++i) {
        const uint8_t *q_f16 = rd->q_buf + (size_t)i * HF_V7_COL_QT;
        uint8_t       *s_blk = rd->s_buf + (size_t)i * c->lt_k * 2048u;
        for (uint32_t tt = 0u; tt < c->lt_k; ++tt) {
            const uint8_t *ap = rd->kt_all + (size_t)tt * HF_V7_KT_BYTES;
            const uint8_t *wp = q_f16;
            for (uint32_t rem = 4u; rem > 0u;) {
                const uint32_t n = hf_hmx_safe_chunk(ap, 2048u, wp, 2048u, rem);
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(2048u * n - 1u), "r"(ap), "r"(wp) : "memory");
                ap += (size_t)n * 2048u; wp += (size_t)n * 2048u; rem -= n;
            }
            asm volatile("mxswapacc.hf\n" ::: "memory");
            if (tt > 0u) {
                asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
                asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(s_blk + (size_t)(tt - 1u) * 2048u), "r"(0u) : "memory");
                asm volatile("mxswapacc.hf\n" ::: "memory");
            }
        }
        if (c->lt_k > 0u) {
            asm volatile("mxswapacc.hf\n" ::: "memory");
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(s_blk + (size_t)(c->lt_k - 1u) * 2048u), "r"(0u) : "memory");
        }
    }
}

static void hf_v7_redo_soft_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v7_hmx_redo_t *rd = (const hf_v7_hmx_redo_t *)arg;
    const hf_v7_ctx_t *c = rd->c;
    const uint32_t nvecs = c->lt_k * 16u;
    const HVX_Vector v_inv_sqsk = hf_vsplat_f32(rd->inv_sqsk);
    const HVX_Vector v_lo = hf_vsplat_f32(-125.0f);

    for (uint32_t i = ith; i < rd->cnt; i += nth) {
        HVX_Vector *sc = (HVX_Vector *)(rd->s_buf + (size_t)i * c->lt_k * 2048u);
        HVX_Vector vmax = hf_vsplat_f32(-1e30f);
        for (uint32_t r = 0u; r < nvecs; ++r) {
            const HVX_VectorPair sf = hf_hmx_f16_to_f32pair(sc[r]);
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(sf), Q6_V_hi_W(sf)));
        }
        vmax = Q6_Vsf_vmpy_VsfVsf(vmax, v_inv_sqsk);

        HVX_Vector tot = Q6_V_vzero();
        for (uint32_t r = 0u; r < nvecs; ++r) {
            const HVX_VectorPair sf = hf_hmx_f16_to_f32pair(sc[r]);
            const HVX_Vector dlo = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sf), v_inv_sqsk), vmax);
            const HVX_Vector dhi = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sf), v_inv_sqsk), vmax);
            HVX_Vector plo, phi;
            hf_v7_exp2_clamped_f32_x2(dlo, dhi, v_lo, &plo, &phi);
            sc[r] = hf_v7_narrow_hi_lo(phi, plo);
            tot = Q6_Vsf_vadd_VsfVsf(tot, Q6_Vsf_vadd_VsfVsf(plo, phi));
        }
        tot = Q6_Vsf_vmax_VsfVsf(tot, hf_vsplat_f32(1e-30f));
        HVX_Vector *nw = (HVX_Vector *)(rd->nw_buf + (size_t)i * HF_V7_COL_N);
        nw[0] = hf_v7_narrow_hi_lo(Q6_V_vzero(), hf_v7_recip_f32(tot));
        nw[1] = Q6_V_vzero();
    }
}

static void hf_v7_redo_hmx_pv(void *arg) {
    const hf_v7_hmx_redo_t *rd = (const hf_v7_hmx_redo_t *)arg;
    const hf_v7_ctx_t *c = rd->c;
    asm volatile("mxclracc.hf\n" ::: "memory");
    asm volatile("mxswapacc.hf\n" ::: "memory");
    asm volatile("mxclracc.hf\n" ::: "memory");
    for (uint32_t i = 0u; i < rd->cnt; ++i) {
        const uint8_t *p = rd->s_buf  + (size_t)i * c->lt_k * 2048u;
        const uint8_t *nw = rd->nw_buf + (size_t)i * HF_V7_COL_N;
        uint8_t       *o = rd->o_buf  + (size_t)i * HF_V7_COL_O_F16;
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)nw) : "memory");
        for (uint32_t d = 0u; d < 4u; ++d) {
            const uint8_t *a = rd->vt_all + (size_t)d * c->lt_k * 2048u;
            const uint8_t *w = p;
            for (uint32_t rem = c->lt_k; rem > 0u;) {
                const uint32_t n = hf_hmx_safe_chunk(a, 2048u, w, 2048u, rem);
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(2048u * n - 1u), "r"(a), "r"(w) : "memory");
                a += (size_t)n * 2048u; w += (size_t)n * 2048u; rem -= n;
            }
            asm volatile("mxswapacc.hf\n" ::: "memory");
            if (d > 0u) {
                asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
                asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + (size_t)(d - 1u) * 2048u), "r"(0u) : "memory");
                asm volatile("mxswapacc.hf\n" ::: "memory");
            }
        }
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 3u * 2048u), "r"(0u) : "memory");
    }
}

static void hf_v7_redo_fin_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v7_hmx_redo_t *rd = (const hf_v7_hmx_redo_t *)arg;
    hf_v7_ctx_t *c = rd->c;
    const HVX_Vector v_inv_sv = hf_vsplat_f32(rd->inv_sv);
    HVX_Vector *tmp = rd->tmp + ith * 128u;
    for (uint32_t i = ith; i < rd->cnt; i += nth) {
        HVX_Vector *ob = (HVX_Vector *)(rd->o_buf + (size_t)i * HF_V7_COL_O_F16);
        for (uint32_t j = 0u; j < 64u; ++j) {
            const HVX_VectorPair fp = hf_hmx_f16_to_f32pair(ob[j]);
            ob[j] = hf_v7_narrow_hi_lo(
                Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), v_inv_sv),
                Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp), v_inv_sv));
        }
        hf_v7_finish_col_f16(c, rd->h, rd->c0 + i, (const uint8_t *)ob, tmp);
    }
}

static void hf_v7_redo_fin_and_pack_q_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v7_hmx_redo_t *rd = (const hf_v7_hmx_redo_t *)arg;
    hf_v7_ctx_t *c = rd->c;
    const HVX_Vector v_inv_sv = hf_vsplat_f32(rd->inv_sv);
    HVX_Vector *tmp = rd->tmp + ith * 128u;
    for (uint32_t i = ith; i < rd->prev_cnt; i += nth) {
        HVX_Vector *ob = (HVX_Vector *)(rd->o_buf + (size_t)i * HF_V7_COL_O_F16);
        for (uint32_t j = 0u; j < 64u; ++j) {
            const HVX_VectorPair fp = hf_hmx_f16_to_f32pair(ob[j]);
            ob[j] = hf_v7_narrow_hi_lo(
                Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), v_inv_sv),
                Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp), v_inv_sv));
        }
        hf_v7_finish_col_f16(c, rd->h, rd->prev_c0 + i, (const uint8_t *)ob, tmp);
    }
    const HVX_Vector v_sq = hf_v7_splat_f16(rd->sq);
    HVX_Vector *x = tmp + 32;
    for (uint32_t i = ith; i < rd->cnt; i += nth) {
        const uint32_t col = rd->c0 + i;
        const HVX_Vector *in = (const HVX_Vector *)(c->q + ((size_t)rd->h * c->L_q + col * 32u) * 256u);
        hf_v7_transpose_w(in, 2u, x, 1u, tmp);
        hf_v7_transpose_w(in + 1, 2u, x + 32, 1u, tmp);
        HVX_Vector *qd = (HVX_Vector *)(rd->q_buf + (size_t)i * HF_V7_COL_QT);
        for (uint32_t j = 0u; j < 64u; ++j) qd[j] = Q6_Vhf_vmpy_VhfVhf(x[j], v_sq);
    }
}

static bool hf_v7_redo_hmx_head(hf_v7_ctx_t *c, uint32_t h) {
    hf_env_t *env = c->env;
    const uint32_t nth = env->n_hvx;
    const size_t kv_b  = HF_ALIGN_UP((size_t)c->lt_k * HF_V7_KT_BYTES, 8192u);
    const size_t tmp_b = HF_ALIGN_UP((size_t)nth * 16384u, 8192u);
    const size_t lim   = env->vtcm_size - 16384u;

    uint32_t r_br = 0u;
    const uint32_t tries[5] = { nth, 6u, 4u, 2u, 1u };
    for (int ti = 0; ti < 5; ++ti) {
        const uint32_t tb = HF_MIN(tries[ti], c->lt_q);
        if (tb == 0u) continue;
        const size_t need = 8192u + 2u * kv_b +
                            HF_ALIGN_UP((size_t)tb * HF_V7_COL_QT, 8192u) +
                            HF_ALIGN_UP((size_t)tb * c->lt_k * 2048u, 8192u) +
                            HF_ALIGN_UP((size_t)tb * HF_V7_COL_O_F16, 8192u) +
                            HF_ALIGN_UP((size_t)tb * HF_V7_COL_N, 8192u) +
                            tmp_b;
        if (need <= lim) { r_br = tb; break; }
    }
    if (r_br == 0u) return false;

    hf_v7_hmx_redo_t rd;
    memset(&rd, 0, sizeof(rd));
    rd.c    = c;
    rd.h    = h;
    rd.r_br = r_br;

    uint8_t *p = (uint8_t *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 8192u);
    rd.unit_f16 = p; p += 8192u;
    hf_v7_init_scale_f16(rd.unit_f16, 0x3C00u);
    rd.kt_all = p; p += kv_b;
    rd.vt_all = p; p += kv_b;
    rd.q_buf  = p; p += HF_ALIGN_UP((size_t)r_br * HF_V7_COL_QT, 8192u);
    rd.s_buf  = p; p += HF_ALIGN_UP((size_t)r_br * c->lt_k * 2048u, 8192u);
    rd.o_buf  = p; p += HF_ALIGN_UP((size_t)r_br * HF_V7_COL_O_F16, 8192u);
    rd.nw_buf = p; p += HF_ALIGN_UP((size_t)r_br * HF_V7_COL_N, 8192u);
    rd.tmp    = (HVX_Vector *)p;

    env->run_hvx(env, hf_v7_redo_max_worker, &rd);
    float qmx = 0.0f, kmx = 0.0f, vmx = 0.0f;
    for (uint32_t i = 0u; i < nth; ++i) {
        if (rd.th_qmax[i] > qmx) qmx = rd.th_qmax[i];
        if (rd.th_kmax[i] > kmx) kmx = rd.th_kmax[i];
        if (rd.th_vmax[i] > vmx) vmx = rd.th_vmax[i];
    }
    rd.sq       = hf_v7_pow2_scale_for_max(qmx, 2);
    rd.sk       = hf_v7_pow2_scale_for_max(kmx, 2);
    rd.sv       = hf_v7_pow2_scale_for_max(vmx, 3);
    rd.inv_sqsk = 1.0f / (rd.sq * rd.sk);
    rd.inv_sv   = 1.0f / rd.sv;

    env->run_hvx(env, hf_v7_redo_pack_kv_worker, &rd);

    if (c->lt_q > 0u) {
        rd.c0  = 0u;
        rd.cnt = HF_MIN(r_br, c->lt_q);
        env->run_hvx(env, hf_v7_redo_pack_q_worker, &rd);
        for (uint32_t c0 = 0u; c0 < c->lt_q; c0 += r_br) {
            rd.c0  = c0;
            rd.cnt = HF_MIN(r_br, c->lt_q - c0);
            env->run_hmx(env, hf_v7_redo_hmx_qk, &rd);
            env->run_hvx(env, hf_v7_redo_soft_worker, &rd);
            env->run_hmx(env, hf_v7_redo_hmx_pv, &rd);
            if (c0 + r_br < c->lt_q) {
                rd.prev_c0  = c0;
                rd.prev_cnt = rd.cnt;
                rd.c0       = c0 + r_br;
                rd.cnt      = HF_MIN(r_br, c->lt_q - rd.c0);
                env->run_hvx(env, hf_v7_redo_fin_and_pack_q_worker, &rd);
            } else {
                env->run_hvx(env, hf_v7_redo_fin_worker, &rd);
            }
        }
    }
    return true;
}

static int hf_op_attn_v7_lossless(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    static hf_v7_ctx_t ctx;
    hf_v7_ctx_t *c = &ctx;
    memset(c, 0, sizeof(*c));

    const uint32_t raw_p3      = d->param[3];
    const uint32_t v7_flags    = ((raw_p3 & 0x7FFFFF00u) == 0u) ? raw_p3 : 0u;
    const bool do_prof         = ((v7_flags & HF_V7_F_PROF) != 0u);
    const bool use_i8_pv       = ((v7_flags & HF_V7_F_I8_PV) != 0u);
    const bool prepacked_v     = (((v7_flags & HF_V7_F_PREPACKED_V) != 0u) ||
                                  ((d->flags & HF_FLAG_EXT_ATTN_PREPACKED_V) != 0u)) && !use_i8_pv;
    const bool force_nkc64     = ((v7_flags & HF_V7_F_NKC64) != 0u);
    uint64_t t_all0 = do_prof ? hf_v7_pcycles() : 0ULL;

    const uint32_t L_q      = d->m;
    const uint32_t L_k      = d->n ? d->n : d->m;
    const uint32_t H        = d->param[0];
    const uint32_t o_row    = d->param[2] & 0xFFFFu;
    const uint32_t p2_txt   = (d->param[2] >> 16) & 0xFFFFu;
    const uint32_t req_txt  = p2_txt ? p2_txt : d->reserved[0];
    const bool     expl_txt = (d->flags & HF_FLAG_EXT_ATTN_EXACT_TXT) != 0u;
    const uint32_t nth      = env->n_hvx;

    if ((L_q & 31u) || (L_k & 31u) || L_q < 32u || L_k < HF_V7_MIN_L || H < 1u || H > HF_V7_MAX_H ||
        nth < 1u || nth > 8u || !env->hmx_start || !env->hmx_wait) {
        return -1;
    }

    uint32_t exact_txt = 0u;
    if (req_txt == HF_ATTN_EXACT_TXT_NONE) exact_txt = 0u;
    else if (expl_txt) exact_txt = req_txt ? (uint32_t)HF_ALIGN_UP(req_txt, 32u) : 0u;
    else if (req_txt != 0u) exact_txt = (uint32_t)HF_ALIGN_UP(req_txt, 32u);
    else exact_txt = (L_k >= 64u) ? 32u : 0u;
    if (exact_txt >= L_k || (exact_txt >> 5) > HF_V7_MAX_TXT_T) return -4;

    c->env       = env;
    c->H         = H;
    c->L_q       = L_q;
    c->L_k       = L_k;
    c->lt_q      = L_q >> 5;
    c->lt_k      = L_k >> 5;
    c->o_row     = o_row;
    c->v7_flags    = v7_flags;
    c->use_i8_pv   = use_i8_pv;
    c->prepacked_v = prepacked_v;
    c->do_prof     = do_prof;
    c->q           = (const uint8_t *)(uintptr_t)d->va_a;
    c->k           = (const uint8_t *)(uintptr_t)d->va_b;
    c->v           = (const uint8_t *)(uintptr_t)d->va_b2;
    c->o           = (uint8_t *)(uintptr_t)d->va_c;
    c->exact_txt   = exact_txt;
    c->L_img       = L_k - c->exact_txt;
    c->lt_img      = c->L_img >> 5;
    c->lk_img      = (c->L_img + 63u) >> 6;
    if (c->lk_img < 1u || c->lk_img > HF_V7_MAX_KT) return -2;

    c->rcp_nth     = hf_v7_rcp31_lut[nth];
    c->rcp_ltq     = hf_v7_compute_rcp31(c->lt_q);

    const uint32_t ntxt_t = c->exact_txt >> 5;

    c->s_img_off  = HF_ALIGN_UP((size_t)ntxt_t * 2048u + 12288u, 4096u);
    {
        size_t cs_raw = c->s_img_off + (size_t)c->lk_img * 4096u;
        c->col_s      = ((cs_raw & 2048u) == 0u) ? (cs_raw + 2048u) : cs_raw;
    }
    c->col_o      = use_i8_pv ? HF_V7_COL_O_I8 : HF_V7_COL_O_F16;

    const size_t kt_b    = (size_t)ntxt_t * HF_V7_KT_BYTES;
    const size_t kbytes  = (size_t)c->lk_img * 8192u;
    const size_t vbytes  = use_i8_pv ? ((size_t)2u * c->lt_img * 2048u) : ((size_t)c->lt_k * 8192u);
    const size_t vtxt_b  = (use_i8_pv && ntxt_t) ? ((size_t)4u * ntxt_t * 2048u) : 0u;
    const size_t qt_col  = ntxt_t ? HF_V7_COL_QT : 0u;

    c->N = H * c->lt_q;
    bool br_ok = false;
    for (uint32_t try_br = HF_MIN(2u * nth, HF_V7_MAX_BR); try_br >= 1u;) {
        c->br = try_br;
        const uint32_t rcp_try = hf_v7_rcp31_lut[try_br];
        int32_t gap = 1000;
        for (uint32_t h = 2u; h < H; ++h) {
            const int32_t fh  = (int32_t)hf_v7_div_mul31(h * c->lt_q, rcp_try);
            const int32_t eh2 = (int32_t)hf_v7_div_mul31((h - 1u) * c->lt_q - 1u, rcp_try);
            gap = HF_MIN(gap, fh - eh2);
        }
        if (H == 2u) {
            const int32_t f1 = (int32_t)hf_v7_div_mul31(c->lt_q, rcp_try);
            gap = (f1 >= 2) ? HF_MAX(f1, 3) : 0;
        }
        if (H == 1u) gap = 10;
        if (gap >= 3) {
            c->nk_rounds = (uint32_t)HF_MIN(4, gap - 2);
            if (c->nk_rounds >= 1u) {

                const uint32_t runs_try[2] = { c->lk_img, force_nkc64 ? c->lk_img : HF_MIN(c->lk_img, HF_V7_LADDER_RUNS) };
                for (int ri = 0; ri < 2; ++ri) {
                    const uint32_t mkr = runs_try[ri];
                    const size_t cw    = (size_t)mkr * 512u;
                    const size_t need  = 16384u + 2u * (HF_ALIGN_UP(kt_b, 8192u) + HF_ALIGN_UP(kbytes, 8192u)
                                                      + HF_ALIGN_UP(vbytes, 8192u)
                                                      + (vtxt_b ? HF_ALIGN_UP(vtxt_b, 8192u) : 0u)
                                                      + HF_ALIGN_UP((size_t)c->br * c->col_s, 8192u)
                                                      + HF_ALIGN_UP((size_t)c->br * HF_V7_COL_Q, 8192u)
                                                      + (qt_col ? HF_ALIGN_UP((size_t)c->br * qt_col, 8192u) : 0u)
                                                      + HF_ALIGN_UP((size_t)c->br * c->col_o, 8192u)
                                                      + HF_ALIGN_UP((size_t)c->br * cw, 8192u)
                                                      + HF_ALIGN_UP((size_t)c->br * HF_V7_COL_N, 8192u))
                                       + HF_ALIGN_UP((size_t)nth * 16384u, 8192u);
                    if (need <= env->vtcm_size - 16384u) {
                        c->max_k_runs = mkr;
                        c->col_w      = cw;
                        br_ok = true;
                        break;
                    }
                }
                if (br_ok) break;
            }
        }
        if (try_br > nth) try_br = nth;
        else if (try_br >= 4u) try_br -= 2u;
        else if (try_br > 1u) try_br = 1u;
        else break;
    }
    if (!br_ok) return -3;

    c->rcp_br  = hf_v7_rcp31_lut[c->br];
    c->rcp_nkr = hf_v7_rcp31_lut[c->nk_rounds];
    c->NS      = hf_v7_div_mul31(c->N + c->br - 1u, c->rcp_br);
    for (uint32_t h = 0u; h < H; ++h) {
        c->head_f[h] = (int32_t)hf_v7_div_mul31(h * c->lt_q, c->rcp_br);
        c->head_e[h] = (int32_t)hf_v7_div_mul31((h + 1u) * c->lt_q - 1u, c->rcp_br);
    }

    uint8_t *p = (uint8_t *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 8192u);
#define HF_V7_TAKE(dst, n) do { (dst) = (void *)p; p += HF_ALIGN_UP((n), 8192u); } while (0)

    uint8_t *scl_blk = p; p += 8192u;
    c->unit_f16 = scl_blk + 0u;
    c->int_s0   = scl_blk + 256u;
    c->int_s1   = scl_blk + 512u;
    c->int_s2   = scl_blk + 768u;
    c->int_s3   = scl_blk + 1024u;
    hf_v7_init_scale_f16(c->unit_f16, 0x3C00u);
    hf_hmx_init_scale_int_zb(c->int_s0, 0u);
    hf_hmx_init_scale_int_zb(c->int_s1, 8u);
    hf_hmx_init_scale_int_zb(c->int_s2, 16u);
    hf_hmx_init_scale_int_zb(c->int_s3, 24u);

    for (uint32_t b = 0u; b < 2u; ++b) {
        if (kt_b)   HF_V7_TAKE(c->kt_txt[b], kt_b);
        HF_V7_TAKE(c->kb[b], kbytes);
        HF_V7_TAKE(c->vb[b], vbytes);
        if (vtxt_b) HF_V7_TAKE(c->vb_txt[b], vtxt_b);
        HF_V7_TAKE(c->sp[b], (size_t)c->br * c->col_s);
        HF_V7_TAKE(c->qw[b], (size_t)c->br * HF_V7_COL_Q);
        if (qt_col) HF_V7_TAKE(c->qtw[b], (size_t)c->br * qt_col);
        HF_V7_TAKE(c->ob[b], (size_t)c->br * c->col_o);
        HF_V7_TAKE(c->sw[b], (size_t)c->br * c->col_w);
        HF_V7_TAKE(c->nw[b], (size_t)c->br * HF_V7_COL_N);
    }
    HF_V7_TAKE(c->tmp, (size_t)nth * 16384u);
#undef HF_V7_TAKE

    uint64_t t_loop0 = do_prof ? hf_v7_pcycles() : 0ULL;
    hf_v7_step_t step_s;
    int32_t r = -((int32_t)c->nk_rounds + 3);
    hf_v7_plan(c, r, &step_s.cur);
    for (; r < (int32_t)c->NS + 2; ++r) {
        hf_v7_plan(c, r + 1, &step_s.next);
        const bool hmx = (step_s.cur.pv >= 0 || step_s.cur.qk >= 0);
        if (hmx) env->hmx_start(env, hf_v7_hmx_round, &step_s);
        uint64_t th0 = do_prof ? hf_v7_pcycles() : 0ULL;
        env->run_hvx(env, hf_v7_hvx_round, &step_s);
        uint64_t th1 = do_prof ? hf_v7_pcycles() : 0ULL;
        if (do_prof) c->prof.hvx_wall_cyc += (th1 - th0);
        if (hmx) {
            env->hmx_wait(env);
            if (do_prof) c->prof.hmx_wait_cyc += (hf_v7_pcycles() - th1);
        }
        if (step_s.cur.kmh >= 0) {
            uint64_t tk0 = do_prof ? hf_v7_pcycles() : 0ULL;
            hf_v7_kv_mean_reduce(c, (uint32_t)step_s.cur.kmh);
            if (do_prof) c->prof.hvx_kmean_cyc += (hf_v7_pcycles() - tk0);
        }
        if (step_s.cur.vmxh >= 0) {
            uint64_t tv0 = do_prof ? hf_v7_pcycles() : 0ULL;
            hf_v7_v_max_reduce(c, (uint32_t)step_s.cur.vmxh);
            if (do_prof) c->prof.hvx_vpack_cyc += (hf_v7_pcycles() - tv0);
        }
        if (step_s.cur.kah >= 0 && step_s.cur.kaj == (int32_t)c->nk_rounds - 1) {
            hf_v7_finalize_k_runs(c, (uint32_t)step_s.cur.kah);
        }
        if (step_s.cur.vh >= 0 && step_s.cur.v_is_last && c->use_i8_pv) {
            hf_v7_v_sum_reduce(c, (uint32_t)step_s.cur.vh);
        }
        step_s.cur = step_s.next;
    }
    if (do_prof) c->prof.loop_cyc = hf_v7_pcycles() - t_loop0;

    uint64_t t_redo0 = do_prof ? hf_v7_pcycles() : 0ULL;
    uint32_t nbad = 0u;
    for (uint32_t h = 0u; h < H; ++h) {
        if (!c->bad[h]) continue;
        ++nbad;
        if (hf_v7_redo_hmx_head(c, h)) continue;
        hf_v7_redo_ctx_t rc;
        rc.Q = (const __fp16 *)(uintptr_t)d->va_a + (size_t)h * L_q * 128u;
        rc.K = (const __fp16 *)(uintptr_t)d->va_b + (size_t)h * L_k * 128u;
        rc.V = (const __fp16 *)(uintptr_t)d->va_b2 + (size_t)h * L_k * 128u;
        rc.O = (__fp16 *)(uintptr_t)d->va_c;
        rc.scr = (float *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 128u);
        rc.h = h; rc.L_q = L_q; rc.L_k = L_k; rc.lt_k = c->lt_k; rc.o_row = o_row;
        rc.prepacked_v = c->prepacked_v;
        env->run_hvx(env, hf_v7_redo_worker, &rc);
    }
    if (do_prof) {
        c->prof.redo_cyc   = hf_v7_pcycles() - t_redo0;
        c->prof.total_cyc  = hf_v7_pcycles() - t_all0;
        c->prof.meta_br_ns = ((uint64_t)c->br << 32) | (uint64_t)c->NS;
        if (d->va_scale && d->size_scale >= sizeof(hf_v7_prof_t)) {
            memcpy((void *)(uintptr_t)d->va_scale, &c->prof, sizeof(hf_v7_prof_t));
        }
    }

    if (st) {
        st->ops_done    = 4ULL * H * L_q * L_k * 128u;
        st->route_taken = HF_ROUTE_ATTN_V7_DSP;
        st->extra[0]    = c->br;
        st->extra[1]    = (c->NS & 0xFFFFu) | ((c->nz_tiles_skipped & 0xFFFFu) << 16);
        st->extra[2]    = nbad;
        st->extra[3]    = c->exact_txt;
    }
    return 0;
}

#endif
