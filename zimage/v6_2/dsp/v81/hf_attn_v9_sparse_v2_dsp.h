#ifndef HF_ATTN_V9_SPARSE_DSP_H
#define HF_ATTN_V9_SPARSE_DSP_H
#define HF_ATTN_V9_SPARSE_V2_DSP_H 1

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_hw_primitives.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef HF_ON_QURT
#include <HAP_perf.h>
#include <qurt.h>
static inline uint64_t hf_v9s_pcycles(void) { return HAP_perf_get_pcycles(); }
#else
static inline uint64_t hf_v9s_pcycles(void) { return 0ULL; }
#endif

#define HF_V9S_TARGET_ARCH          81u
#define HF_V9S_OS_RESERVE           0u
#define HF_V9S_DEFAULT_NHVX         8u
#define HF_V9S_DEFAULT_NDMA         2u
#define HF_V9S_DMA_CHUNK_BYTES      131072u
#define HF_V9S_MAX_BR_TARGET        16u

#ifndef HF_OP_ATTN_V9_SPARSE
#define HF_OP_ATTN_V9_SPARSE        89u
#endif
#ifndef HF_ROUTE_ATTN_V9_SPARSE
#define HF_ROUTE_ATTN_V9_SPARSE     89u
#endif
#ifndef HF_FEAT_ATTN_V9_SPARSE
#define HF_FEAT_ATTN_V9_SPARSE      (1u << 31)
#endif
#ifndef HF_FEAT_NF4_2L_KV
#define HF_FEAT_NF4_2L_KV           (1u << 29)
#endif

#ifndef HF_V9S_F_I8_PV
#define HF_V9S_F_I8_PV              (1u << 0)
#endif
#ifndef HF_V9S_F_4B_PV
#define HF_V9S_F_4B_PV              (1u << 1)
#endif
#define HF_V9S_F_NKC64              (1u << 2)
#define HF_V9S_F_KLADDER_SQRT2      (1u << 3)
#define HF_V9S_F_H128               (1u << 4)
#define HF_V9S_F_NO_L2FETCH         (1u << 5)
#define HF_V9S_F_THR_12OCT          (1u << 6)
#define HF_V9S_F_PREPACKED_V        (1u << 7)
#define HF_V9S_F_FORCE_FP16_PV      (1u << 8)
#define HF_V9S_F_FORCE_4BANK_PV     (1u << 9)
#define HF_V9S_F_NO_ZERO_SKIP       (1u << 10)
#define HF_V9S_F_FORCE_V8           (1u << 14)
#define HF_V9S_F_FORCE_V7           (1u << 15)
#ifndef HF_V9S_F_SPARSE_E2E
#define HF_V9S_F_SPARSE_E2E         (1u << 16)
#endif
#ifndef HF_V9S_F_KV_NF4
#define HF_V9S_F_KV_NF4             (1u << 17)
#endif
#ifndef HF_V9S_MODE_SHIFT
#define HF_V9S_MODE_SHIFT           18u
#endif
#ifndef HF_V9S_MODE_AUTO
#define HF_V9S_MODE_AUTO            0u
#endif
#ifndef HF_V9S_MODE_STEP0_LOSSLESS
#define HF_V9S_MODE_STEP0_LOSSLESS  1u
#endif
#ifndef HF_V9S_MODE_BALANCED_72PCT
#define HF_V9S_MODE_BALANCED_72PCT  2u
#endif
#ifndef HF_V9S_MODE_TURBO_82PCT
#define HF_V9S_MODE_TURBO_82PCT     3u
#endif
#define HF_V9S_WLAT_SHIFT           20u
#define HF_V9S_F_PROF               (1u << 31)

#define HF_NF4_2L_KV_NIB_BYTES      2048u
#define HF_NF4_2L_KV_SUB_BYTES      128u
#define HF_NF4_2L_KV_TILE_BYTES     2176u
#define HF_NF4_2L_KV_META_BYTES     512u

#define HF_V9S_MAX_H                64u
#define HF_V9S_MAX_IMG_T            160u
#define HF_V9S_MAX_KT               80u
#define HF_V9S_MAX_TXT_T            16u
#define HF_V9S_MAX_TXT_COARSE       64u
#define HF_V9S_SG                   4u
#define HF_V9S_LADDER_RUNS          24u
#define HF_V9S_COL_Q                4096u
#define HF_V9S_COL_QT               8192u
#define HF_V9S_COL_O_F16            8192u
#define HF_V9S_COL_N_F16            256u
#define HF_V9S_KT_BYTES             8192u
#define HF_V9S_MID                  40
#define HF_V9S_BOOST_OCT            6
#define HF_V9S_MIN_L                64u
#define HF_V9S_MAX_BR               16u
#define HF_V9S_MAX_ROUNDS           4224u
#define HF_V9S_TMP_VECS             128u
#define HF_V9S_TMP_BYTES            (HF_V9S_TMP_VECS * 128u)

#ifndef HF_ATTN_PACK_HEAD_RANGE
#define HF_ATTN_PACK_HEAD_RANGE(head_start, head_count) \
    ((((uint32_t)(head_start)) & 0xFFFFu) | ((((uint32_t)(head_count)) & 0xFFFFu) << 16))
#endif

#ifndef HF_V9S_PROF_T_DEFINED
#define HF_V9S_PROF_T_DEFINED 1
typedef struct {
    union { uint64_t total_cyc;        uint64_t total_cy; };
    uint64_t loop_cyc;
    uint64_t coarse_oracle_cy;
    uint64_t hmx_qk_txt_cyc;
    union { uint64_t qk_hmx_cy;        uint64_t hmx_qk_img_cyc; };
    union { uint64_t pv_hmx_cy;        uint64_t hmx_pv_cyc; };
    uint64_t hvx_wall_cyc;
    uint64_t hvx_fin_cyc;
    union { uint64_t softmax_hvx_cy;   uint64_t hvx_soft_cyc; };
    uint64_t qk_total_tiles;
    uint64_t qk_kept_tiles;
    uint64_t qk_skipped_tiles;
    uint64_t pv_total_tiles;
    uint64_t pv_skipped_tiles;
    uint64_t redo_heads;
    uint64_t meta_br_ns;
} hf_v9s_prof_t;
#endif

static inline uint32_t hf_v9s_f16_bits(float f) {
    if (f >  65504.0f) f =  65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    const uint32_t u = hf_f32_bits(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int32_t  h = (int32_t)(((u & 0x7FFFFFFFu) + 0x1000u) >> 13) - (112 << 10);
    if (h < 0x400) return s;
    return s | (h > 0x7BFF ? 0x7BFFu : (uint32_t)h);
}

static inline float hf_v9s_f16_val(uint32_t h) {
    const uint32_t mag = h & 0x7FFFu;
    if (mag == 0u) return 0.0f;
    union { uint32_t u; float f; } x;
    if (mag < 0x0400u) {
        x.f = (float)mag * (1.0f / 16777216.0f);
        if (h & 0x8000u) x.f = -x.f;
        return x.f;
    }
    x.u = ((h & 0x8000u) << 16) | ((mag << 13) + (112u << 23));
    return x.f;
}

static inline float hf_v9s_sqrtf_fast(float x) {
    if (!(x > 0.0f)) return 0.0f;
    uint32_t u = hf_f32_bits(x);
    u = 0x5F375A86u - (u >> 1);
    float y;
    memcpy(&y, &u, 4u);
    const float xh = 0.5f * x;
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    return x * y;
}

static inline float hf_v9s_anchor_ladder(float kmax, float anchor) {
    if (!(kmax >= 1e-4f)) return 126.9f;
    if (!(kmax <= 65504.0f)) kmax = 65504.0f;
    float s = (anchor > 1e-2f && anchor <= 65504.0f) ? anchor : 1.0f;
    for (int _it = 0; _it < 24 && kmax > s; ++_it) s *= 2.0f;
    for (int _it = 0; _it < 24 && kmax <= 0.42f * s && s > 2e-2f; ++_it) s *= 0.5f;
    return s;
}

static inline void hf_v9s_init_scale_f16(uint8_t *scl_256b, uint16_t f16_val) {
    volatile uint32_t *p = (volatile uint32_t *)scl_256b;
    for (uint32_t i = 0u; i < 32u; ++i) {
        p[i]       = (uint32_t)f16_val;
        p[32u + i] = 0u;
    }
}

static inline void hf_v9s_l2fetch(const void *p, uint32_t width, uint32_t stride, uint32_t height) {
    if (width > HF_V9S_DMA_CHUNK_BYTES) width = HF_V9S_DMA_CHUNK_BYTES;
    if (stride > HF_V9S_DMA_CHUNK_BYTES) stride = HF_V9S_DMA_CHUNK_BYTES;
    const uint64_t ctl = ((uint64_t)stride << 32) | ((uint64_t)width << 16) | (uint64_t)height;
    asm volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctl));
}

static inline void hf_v9s_syncht(void) {
    asm volatile("syncht\n" ::: "memory");
}

static const uint32_t hf_v9s_rcp31_lut[33] = {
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

static inline uint32_t hf_v9s_compute_rcp31(uint32_t d) {
    if (d <= 32u) return hf_v9s_rcp31_lut[d];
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

static inline uint32_t hf_v9s_div_mul31(uint32_t n, uint32_t m31) {
    return (uint32_t)(((uint64_t)n * (uint64_t)m31) >> 31);
}

static inline size_t hf_v9s_nf4_head_stride(uint32_t exact_txt, uint32_t lt_img) {
    return HF_ALIGN_UP((size_t)exact_txt * 256u + HF_NF4_2L_KV_META_BYTES +
                       (size_t)lt_img * HF_NF4_2L_KV_TILE_BYTES, 128u);
}

static inline HVX_Vector hf_v9s_splat_f16(float f) {
    return Q6_Vh_vsplat_R((int32_t)hf_v9s_f16_bits(f));
}

static inline HVX_Vector hf_v9s_narrow_hi_lo(HVX_Vector hi, HVX_Vector lo) {
    return Q6_Vhf_vcvt_VsfVsf(lo, hi);
}

static inline HVX_VectorPair hf_v9s_seq_f16_to_f32pair(HVX_Vector v_seq) {
    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_seq), Q6_Vh_vsplat_R(0x3C00));
}

static inline HVX_Vector hf_v9s_f32pair_to_seq_f16(HVX_Vector v0, HVX_Vector v1) {
    return Q6_Vh_vdeal_Vh(hf_f32pair_to_hmx_f16(v0, v1));
}

static inline float hf_v9s_hsum_f32(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    uint32_t u = (uint32_t)Q6_R_vextract_VR(v, 0);
    float f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline float hf_v9s_hmax_abs_f16(HVX_Vector v_abs) {
    v_abs = Q6_Vuh_vmax_VuhVuh(v_abs, Q6_V_vror_VR(v_abs, 64));
    v_abs = Q6_Vuh_vmax_VuhVuh(v_abs, Q6_V_vror_VR(v_abs, 32));
    v_abs = Q6_Vuh_vmax_VuhVuh(v_abs, Q6_V_vror_VR(v_abs, 16));
    v_abs = Q6_Vuh_vmax_VuhVuh(v_abs, Q6_V_vror_VR(v_abs, 8));
    v_abs = Q6_Vuh_vmax_VuhVuh(v_abs, Q6_V_vror_VR(v_abs, 4));
    v_abs = Q6_Vuh_vmax_VuhVuh(v_abs, Q6_V_vror_VR(v_abs, 2));
    HVX_VectorPair fp = Q6_Wsf_vmpy_VhfVhf(v_abs, Q6_Vh_vsplat_R(0x3C00));
    union { uint32_t u; float f; } x;
    x.u = (uint32_t)Q6_R_vextract_VR(Q6_V_lo_W(fp), 0);
    return x.f;
}

static inline uint32_t hf_v9s_hor_any_u32(HVX_Vector v) {
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 4));
    return (uint32_t)Q6_R_vextract_VR(v, 0);
}

static inline HVX_Vector hf_v9s_recip_f32(HVX_Vector v) {
    const HVX_Vector two = hf_vsplat_f32(2.0f);
    HVX_Vector x = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), v);
    x = Q6_Vsf_vmpy_VsfVsf(x, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(v, x)));
    x = Q6_Vsf_vmpy_VsfVsf(x, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(v, x)));
    x = Q6_Vsf_vmpy_VsfVsf(x, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(v, x)));
    return x;
}

static inline HVX_Vector hf_v9s_recip_f32_fast16(HVX_Vector v) {
    const HVX_Vector two = hf_vsplat_f32(2.0f);
    HVX_Vector x = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF311C7), v);
    x = Q6_Vsf_vmpy_VsfVsf(x, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(v, x)));
    x = Q6_Vsf_vmpy_VsfVsf(x, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(v, x)));
    return x;
}

static inline HVX_Vector hf_v9s_exp2_fast_f32(HVX_Vector vx) {
    const HVX_Vector v_lo   = hf_vsplat_f32(-126.0f);
    const HVX_Vector v_hi   = hf_vsplat_f32(126.0f);
    const HVX_Vector v_half = hf_vsplat_f32(0.5f);
    const HVX_Vector v_sign = Q6_V_vsplat_R((int32_t)0x80000000u);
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

static inline void hf_v9s_exp2_clamped_f32_x2(
    HVX_Vector vx0, HVX_Vector vx1, HVX_Vector v_cut,
    HVX_Vector *__restrict__ out0, HVX_Vector *__restrict__ out1
) {

    const HVX_Vector offset=hf_vsplat_f32(12582912.f);
    const HVX_Vector c3     = hf_vsplat_f32(0.05550410866f);
    const HVX_Vector c2     = hf_vsplat_f32(0.24022650696f);
    const HVX_Vector c1     = hf_vsplat_f32(0.69314718056f);
    const HVX_Vector c0     = hf_vsplat_f32(1.0f);
    const HVX_Vector v127   = Q6_V_vsplat_R(127);

    const HVX_VectorPred q0 = Q6_Q_vcmp_gt_VsfVsf(vx0, v_cut);
    const HVX_VectorPred q1 = Q6_Q_vcmp_gt_VsfVsf(vx1, v_cut);
    const HVX_Vector x0=Q6_Vsf_vmax_VsfVsf(v_cut,vx0),x1=Q6_Vsf_vmax_VsfVsf(v_cut,vx1);
    const HVX_Vector k0=Q6_Vsf_vadd_VsfVsf(x0,offset),k1=Q6_Vsf_vadd_VsfVsf(x1,offset);
    const HVX_Vector r0=Q6_Vsf_vsub_VsfVsf(x0,Q6_Vsf_vsub_VsfVsf(k0,offset));
    const HVX_Vector r1=Q6_Vsf_vsub_VsfVsf(x1,Q6_Vsf_vsub_VsfVsf(k1,offset));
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

#define HF_V9S_T16_EX 0,0, 19,0, 35,0, 50,0, 62,0, 72,0, 80,0, 85,0, 88,0, 88,0, 85,0, 79,0, 70,0, 58,0, 42,0, 23,0
static const uint8_t hf_v9s_tab_ex[128] __attribute__((aligned(128))) = {
    HF_V9S_T16_EX, HF_V9S_T16_EX, HF_V9S_T16_EX, HF_V9S_T16_EX
};

static const int8_t hf_v9s_nf4_2l_lut128[128] __attribute__((aligned(128))) = {

     -16,  -79,  -11,  -55,   -8,  -42,   -6,  -31,   -5,  -23,   -3,  -15,   -1,   -7,    0,    0,
       1,    6,    3,   13,    4,   20,    5,   27,    7,   35,    9,   45,   11,   57,   16,   79,
     -32,  -95,  -22,  -66,  -17,  -50,  -13,  -38,   -9,  -27,   -6,  -18,   -3,   -9,    0,    0,
       3,    8,    5,   15,    8,   23,   11,   32,   14,   42,   18,   54,   23,   69,   32,   95,
     -48, -111,  -33,  -77,  -25,  -58,  -19,  -44,  -14,  -32,   -9,  -21,   -4,  -10,    0,    0,
       4,    9,    8,   18,   12,   27,   16,   38,   21,   49,   27,   63,   34,   80,   48,  111,
     -64, -127,  -44,  -88,  -33,  -67,  -25,  -50,  -18,  -36,  -12,  -23,   -6,  -12,    0,    0,
       5,   10,   10,   20,   16,   31,   21,   43,   28,   56,   36,   71,   46,   92,   64,  127,
};

static const uint8_t hf_v9s_nf4_grp16_idx[128] __attribute__((aligned(128))) = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,
    4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,
    6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7
};

typedef struct {
    uint8_t *kb_base;
    uint32_t count;
    uint32_t tile_idx[HF_V9S_MAX_KT];
    int16_t  tile_q15[HF_V9S_MAX_KT];
} hf_v9s_krescale_t;

typedef struct {
    int16_t  fin, soft, packq;
    int16_t  pv, qk;
    int8_t   kmh, ktxth, kah;
    int8_t   vh, kfin_h, vfin_h, v_is_first;
    uint16_t kt0, kt1;
    uint16_t vt0, vt1;
} hf_v9s_round_t;

typedef struct {
    hf_env_t       *env;
    const uint8_t  *q, *k, *v;
    uint8_t        *o;
    uint32_t        H_total, head_start, H;
    uint32_t        L_q, L_k, L_img, exact_txt;
    uint32_t        lt_q, lt_k, lt_img, lk_img, q_txt_t, n_txt_coarse;
    uint32_t        br, N, NS, nk_rounds, max_k_runs, n_rounds;
    uint32_t        rcp_nth, rcp_ltq, rcp_br, rcp_nkr;
    int32_t         head_f[HF_V9S_MAX_H];
    int32_t         head_e[HF_V9S_MAX_H];
    uint32_t        o_row;
    uint32_t        v9s_flags;
    uint32_t        sparse_mode;
    bool            prepacked_v;
    bool            use_sparse_e2e;
    bool            use_kv_nf4;
    bool            do_prof;

    int32_t         sketch_delta;
    int32_t         pv_thr_normal;

    size_t          col_s, col_w, col_o, s_img_off;
    size_t          k_nf4_stride, v_nf4_stride;

    uint8_t        *unit_f16;
    uint8_t        *kt_txt[2];
    uint8_t        *kb[2], *vb[2];
    uint8_t        *qw[2], *qtw[2], *sp[2], *ob[2], *sw[2], *nw[2];
    uint8_t        *k_bar_i8[2];
    uint8_t        *k_txt_i8[2];
    HVX_Vector     *tmp;

    atomic_uint     bar_cnt __attribute__((aligned(128)));
    atomic_uint     bar_gen __attribute__((aligned(128)));
    hf_v9s_krescale_t krs_active;
    hf_v9s_krescale_t krs_next;

    uint32_t        nkc[2];
    float           k_anchor[2];
    uint32_t        kc[2][HF_V9S_MAX_KT + 1u];
    uint32_t        k_invb[2][HF_V9S_MAX_KT];
    float           ks_raw[2][HF_V9S_MAX_KT];
    float           koff_c_raw[2][HF_V9S_MAX_KT];
    float           koff_f_raw[2][HF_V9S_MAX_KT];
    float           ks_grp[2][HF_V9S_MAX_KT];
    float           koff_c_grp[2][HF_V9S_MAX_KT];
    float           koff_f_grp[2][HF_V9S_MAX_KT];

    uint64_t        qk64_mask[4][HF_V9S_MAX_BR][2u] __attribute__((aligned(128)));
    uint64_t        nz_mask[2][HF_V9S_MAX_BR][3u]   __attribute__((aligned(128)));

    float           th_vmax_f32[2][8] __attribute__((aligned(128)));
    float           v_head_max[2];

    uint16_t        kmu_u16[2][128]        __attribute__((aligned(128)));
    uint16_t        knf4_s127_u16[2][128]  __attribute__((aligned(128)));
    uint16_t        vmu_u16[2][128]        __attribute__((aligned(128)));
    uint16_t        vnf4_s127_u16[2][128]  __attribute__((aligned(128)));
    float           th_kmu_f32[8][4][32]   __attribute__((aligned(128)));
    float           th_ksq_f32[8][32]      __attribute__((aligned(128)));

    uint64_t        qk_total_tiles;
    uint64_t        qk_kept_tiles;
    uint64_t        pv_total_tiles;
    uint64_t        pv_skipped_tiles;
    uint64_t        th_oracle_cy[8];
    uint8_t         bad[HF_V9S_MAX_H];
    hf_v9s_prof_t   prof;
} hf_v9s_ctx_t;

static hf_v9s_round_t hf_v9s_sched_buf[HF_V9S_MAX_ROUNDS] __attribute__((aligned(128)));

static inline void hf_v9s_transpose_w(const HVX_Vector *__restrict__ in, uint32_t si,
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

static inline void hf_v9s_transpose_w_split16(const HVX_Vector *__restrict__ in, uint32_t si,
                                              HVX_Vector *__restrict__ d0,
                                              HVX_Vector *__restrict__ d1,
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
        HVX_Vector *d = (j < 2u) ? (d0 + j * 8u) : (d1 + (j - 2u) * 8u);
        d[0] = Q6_V_lo_W(r0); d[1] = Q6_V_hi_W(r0); d[2] = Q6_V_lo_W(r1); d[3] = Q6_V_hi_W(r1);
        d[4] = Q6_V_lo_W(r2); d[5] = Q6_V_hi_W(r2); d[6] = Q6_V_lo_W(r3); d[7] = Q6_V_hi_W(r3);
    }
}

#define HF_V9S_H32(z) do {                                                                                    \
    for (int _s = 0; _s < 5; ++_s) {                                                                          \
        const HVX_VectorPair _w = Q6_W_vdeal_VVR(Q6_V_hi_W(z), Q6_V_lo_W(z), -2);                             \
        (z) = Q6_W_vcombine_VV(Q6_Vhf_vsub_VhfVhf(Q6_V_lo_W(_w), Q6_V_hi_W(_w)),                              \
                               Q6_Vhf_vadd_VhfVhf(Q6_V_lo_W(_w), Q6_V_hi_W(_w)));                             \
    }                                                                                                         \
} while (0)

#define HF_V9S_H4_K(a, b, half) do {                                                                          \
    const HVX_Vector _p = Q6_Vhf_vadd_VhfVhf((a), (b)), _q = Q6_Vhf_vsub_VhfVhf((a), (b));                    \
    const HVX_Vector _pe = Q6_Vh_vshuffe_VhVh(_q, _p), _po = Q6_Vh_vshuffo_VhVh(_q, _p);                      \
    const HVX_Vector _u = Q6_Vhf_vadd_VhfVhf(_pe, _po), _v = Q6_Vhf_vsub_VhfVhf(_pe, _po);                    \
    (a) = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vshuffe_VhVh(_v, _u), (half));                                             \
    (b) = Q6_Vhf_vmpy_VhfVhf(Q6_Vh_vshuffo_VhVh(_v, _u), (half));                                             \
} while (0)

#define HF_V9S_R4(a, b, c, d) do {                                                                            \
    const HVX_Vector _p = Q6_Vhf_vadd_VhfVhf(a, b), _q = Q6_Vhf_vsub_VhfVhf(a, b);                            \
    const HVX_Vector _r = Q6_Vhf_vadd_VhfVhf(c, d), _t = Q6_Vhf_vsub_VhfVhf(c, d);                            \
    (a) = Q6_Vhf_vadd_VhfVhf(_p, _r); (b) = Q6_Vhf_vadd_VhfVhf(_q, _t);                                       \
    (c) = Q6_Vhf_vsub_VhfVhf(_p, _r); (d) = Q6_Vhf_vsub_VhfVhf(_q, _t);                                       \
} while (0)

#define HF_V9S_R2W(a, b) do {                                                                                 \
    const HVX_Vector _e = Q6_Vh_vshuffe_VhVh(b, a), _o = Q6_Vh_vshuffo_VhVh(b, a);                            \
    (a) = Q6_Vhf_vadd_VhfVhf(_e, _o); (b) = Q6_Vhf_vsub_VhfVhf(_e, _o);                                       \
    m = Q6_Vuh_vmax_VuhVuh(m, Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(a, absm), Q6_V_vand_VV(b, absm)));              \
} while (0)

static inline void hf_v9s_nf4_prep_sub_luts(HVX_Vector v_sub,
                                            HVX_Vector *sub_e_lut,
                                            HVX_Vector *sub_o_lut) {
    const HVX_Vector v_70 = Q6_Vb_vsplat_R(0x70);
    const HVX_Vector se   = Q6_V_vand_VV(Q6_Vh_vasl_VhR(v_sub, 4), v_70);
    const HVX_Vector so   = Q6_V_vand_VV(v_sub, v_70);
    const HVX_VectorPair we = Q6_Wuh_vunpack_Vub(se);
    const HVX_VectorPair wo = Q6_Wuh_vunpack_Vub(so);
    *sub_e_lut = Q6_V_vor_VV(Q6_V_lo_W(we), Q6_Vh_vasl_VhR(Q6_V_hi_W(we), 8));
    *sub_o_lut = Q6_V_vor_VV(Q6_V_lo_W(wo), Q6_Vh_vasl_VhR(Q6_V_hi_W(wo), 8));
}

#define HF_V9S_NF4_DECODE_PAIR_BANK(v_pack, p_idx, BANK_IMM, v_grp, v_0f, se_lut, so_lut, nf4_lut, out_e, out_o) \
do {                                                                                                               \
    const HVX_Vector _vp = (v_pack);                                                                               \
    const HVX_Vector _go = Q6_Vb_vadd_VbVb((v_grp), Q6_Vb_vsplat_R((int32_t)((p_idx) * 8u)));                      \
    const HVX_Vector _se = Q6_Vb_vlut32_VbVbI(_go, (se_lut), BANK_IMM);                                            \
    const HVX_Vector _so = Q6_Vb_vlut32_VbVbI(_go, (so_lut), BANK_IMM);                                            \
    const HVX_Vector _ie = Q6_V_vor_VV(Q6_V_vand_VV(_vp, (v_0f)), _se);                                            \
    const HVX_Vector _io = Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(_vp, 4), (v_0f)), _so);                       \
    HVX_Vector _we = Q6_Vb_vlut32_VbVbI(_ie, (nf4_lut), 0);                                                        \
    _we = Q6_Vb_vlut32or_VbVbVbI(_we, _ie, (nf4_lut), 1);                                                          \
    _we = Q6_Vb_vlut32or_VbVbVbI(_we, _ie, (nf4_lut), 2);                                                          \
    _we = Q6_Vb_vlut32or_VbVbVbI(_we, _ie, (nf4_lut), 3);                                                          \
    HVX_Vector _wo = Q6_Vb_vlut32_VbVbI(_io, (nf4_lut), 0);                                                        \
    _wo = Q6_Vb_vlut32or_VbVbVbI(_wo, _io, (nf4_lut), 1);                                                          \
    _wo = Q6_Vb_vlut32or_VbVbVbI(_wo, _io, (nf4_lut), 2);                                                          \
    _wo = Q6_Vb_vlut32or_VbVbVbI(_wo, _io, (nf4_lut), 3);                                                          \
    (out_e) = _we;                                                                                                 \
    (out_o) = _wo;                                                                                                 \
} while (0)

static inline void hf_v9s_nf4_decode_tile_i8(const uint8_t *__restrict__ tile_ptr,
                                             HVX_Vector *__restrict__ out32) {
    const HVX_Vector *__restrict__ nib = (const HVX_Vector *)tile_ptr;
    const HVX_Vector v_sub   = *(const HVX_Vector *)(tile_ptr + HF_NF4_2L_KV_NIB_BYTES);
    const HVX_Vector v_grp   = *(const HVX_Vector *)hf_v9s_nf4_grp16_idx;
    const HVX_Vector nf4_lut = *(const HVX_Vector *)hf_v9s_nf4_2l_lut128;
    const HVX_Vector v_0f    = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector se_lut, so_lut;
    hf_v9s_nf4_prep_sub_luts(v_sub, &se_lut, &so_lut);

    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t p = q;
        HF_V9S_NF4_DECODE_PAIR_BANK(nib[p], p, 0, v_grp, v_0f, se_lut, so_lut, nf4_lut, out32[2u * p], out32[2u * p + 1u]);
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t p = 4u + q;
        HF_V9S_NF4_DECODE_PAIR_BANK(nib[p], p, 1, v_grp, v_0f, se_lut, so_lut, nf4_lut, out32[2u * p], out32[2u * p + 1u]);
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t p = 8u + q;
        HF_V9S_NF4_DECODE_PAIR_BANK(nib[p], p, 2, v_grp, v_0f, se_lut, so_lut, nf4_lut, out32[2u * p], out32[2u * p + 1u]);
    }
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t p = 12u + q;
        HF_V9S_NF4_DECODE_PAIR_BANK(nib[p], p, 3, v_grp, v_0f, se_lut, so_lut, nf4_lut, out32[2u * p], out32[2u * p + 1u]);
    }
}

static inline void hf_v9s_nf4_i8_to_f16_pair(
    HVX_Vector w_i8, HVX_Vector s127_lo, HVX_Vector s127_hi,
    HVX_Vector *f_lo, HVX_Vector *f_hi
) {
    const HVX_Vector v_x80  = Q6_Vb_vsplat_R((int32_t)0x80u);
    const HVX_Vector v_6000 = Q6_Vh_vsplat_R(0x6000);
    const HVX_Vector v_6100 = Q6_Vh_vsplat_R(0x6100);
    const HVX_VectorPair wu = Q6_Wuh_vunpack_Vub(Q6_V_vxor_VV(w_i8, v_x80));
    const HVX_Vector rlo = Q6_V_vor_VV(Q6_Vh_vasl_VhR(Q6_V_lo_W(wu), 1), v_6000);
    const HVX_Vector rhi = Q6_V_vor_VV(Q6_Vh_vasl_VhR(Q6_V_hi_W(wu), 1), v_6000);
    const HVX_Vector flo = Q6_Vhf_vsub_VhfVhf(rlo, v_6100);
    const HVX_Vector fhi = Q6_Vhf_vsub_VhfVhf(rhi, v_6100);
    *f_lo = Q6_Vhf_vmpy_VhfVhf(flo, s127_lo);
    *f_hi = Q6_Vhf_vmpy_VhfVhf(fhi, s127_hi);
}

static inline HVX_Vector hf_v9s_sketch(HVX_Vector a, HVX_Vector b, HVX_Vector scale) {
    const HVX_Vector off=hf_v9s_splat_f16(1536.0f);
    const HVX_Vector lo=hf_v9s_splat_f16(-127.0f), hi=hf_v9s_splat_f16(127.0f);
    a=Q6_Vhf_vmax_VhfVhf(lo,Q6_Vhf_vmin_VhfVhf(hi,Q6_Vhf_vmpy_VhfVhf(a,scale)));
    b=Q6_Vhf_vmax_VhfVhf(lo,Q6_Vhf_vmin_VhfVhf(hi,Q6_Vhf_vmpy_VhfVhf(b,scale)));
    return Q6_Vb_vpacke_VhVh(Q6_Vhf_vadd_VhfVhf(b,off),Q6_Vhf_vadd_VhfVhf(a,off));
}

__attribute__((noinline)) static void hf_v9s_kv_mean_part(hf_v9s_ctx_t *c, uint32_t h, uint32_t ith) {
    if (c->use_kv_nf4) return;
    const uint32_t step_sh = (c->L_img >= 64u) ? 3u : 0u;
    const uint32_t step    = 1u << step_sh;
    const uint32_t off     = (step_sh == 3u) ? 4u : 0u;
    const uint32_t n       = c->L_img >> step_sh;
    const uint32_t s0      = hf_v9s_div_mul31(ith * n, c->rcp_nth);
    const uint32_t s1      = hf_v9s_div_mul31((ith + 1u) * n, c->rcp_nth);
    const HVX_Vector one   = Q6_Vh_vsplat_R(0x3C00);
    HVX_Vector kl0 = Q6_V_vzero(), kh0 = kl0, kl1 = kl0, kh1 = kl0, ksq = kl0;
    const uint8_t *kbase = c->k + ((size_t)h * c->L_k + c->exact_txt) * 256u;
    const bool do_pf = ((c->v9s_flags & HF_V9S_F_NO_L2FETCH) == 0u);
    if (do_pf && s0 < s1) {
        hf_v9s_l2fetch(kbase + (size_t)(s0 * step + off) * 256u, 256u, step * 256u, HF_MIN(s1 - s0, 32u));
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
    *(HVX_Vector *)c->th_kmu_f32[ith][0] = kl0;
    *(HVX_Vector *)c->th_kmu_f32[ith][1] = kh0;
    *(HVX_Vector *)c->th_kmu_f32[ith][2] = kl1;
    *(HVX_Vector *)c->th_kmu_f32[ith][3] = kh1;
    *(HVX_Vector *)c->th_ksq_f32[ith]    = ksq;
}

static void hf_v9s_kv_mean_reduce_scalar(hf_v9s_ctx_t *c, uint32_t h) {
    const uint32_t hb = h & 1u;
    if (c->use_kv_nf4) {
        const uint16_t *km = (const uint16_t *)(c->k + (size_t)h * c->k_nf4_stride + (size_t)c->exact_txt * 256u);
        const uint16_t *vm = (const uint16_t *)(c->v + (size_t)h * c->v_nf4_stride + (size_t)c->exact_txt * 256u);
        float ksq = 0.0f;
        float vmx = 0.0f;
        for (uint32_t d = 0u; d < 128u; ++d) {
            const float ks = hf_v9s_f16_val(km[d]);
            c->kmu_u16[hb][d]       = km[128u + d];
            c->knf4_s127_u16[hb][d] = (uint16_t)hf_v9s_f16_bits(ks * (1.0f / 127.0f));
            ksq += ks * ks;
            const float vs = hf_v9s_f16_val(vm[d]);
            const float vu = hf_v9s_f16_val(vm[128u + d]);
            c->vmu_u16[hb][d]       = vm[128u + d];
            c->vnf4_s127_u16[hb][d] = (uint16_t)hf_v9s_f16_bits(vs * (1.0f / 127.0f));
            const float va = (vu < 0.0f ? -vu : vu) + (vs < 0.0f ? -vs : vs);
            if (va > vmx) vmx = va;
        }
        c->k_anchor[hb]   = HF_MAX(11.0f * hf_v9s_sqrtf_fast(HF_MAX(ksq * (1.0f / 128.0f), 1e-8f)), 1e-2f);
        c->v_head_max[hb] = vmx;
        return;
    }

    const uint32_t step_sh = (c->L_img >= 64u) ? 3u : 0u;
    const uint32_t n       = c->L_img >> step_sh;
    const float invn       = (n > 0u) ? hf_rcp_pos_f32_exact((float)n) : 0.0f;
    uint16_t *kdst0 = &c->kmu_u16[hb][0];
    uint16_t *kdst1 = &c->kmu_u16[hb][64];
    const uint32_t nth = c->env->n_hvx;
    float mu_sq_sum = 0.0f, k_sq_sum = 0.0f;
    for (uint32_t k = 0u; k < 32u; ++k) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, sq = 0.0f;
        for (uint32_t i = 0u; i < nth; ++i) {
            s0 += c->th_kmu_f32[i][0][k];
            s1 += c->th_kmu_f32[i][1][k];
            s2 += c->th_kmu_f32[i][2][k];
            s3 += c->th_kmu_f32[i][3][k];
            sq += c->th_ksq_f32[i][k];
        }
        const float m0 = s0 * invn, m1 = s1 * invn, m2 = s2 * invn, m3 = s3 * invn;
        mu_sq_sum += m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3;
        k_sq_sum  += sq * invn;
        kdst0[2u * k]      = (uint16_t)hf_v9s_f16_bits(m0);
        kdst0[2u * k + 1u] = (uint16_t)hf_v9s_f16_bits(m1);
        kdst1[2u * k]      = (uint16_t)hf_v9s_f16_bits(m2);
        kdst1[2u * k + 1u] = (uint16_t)hf_v9s_f16_bits(m3);
    }
    const float k_var   = HF_MAX((k_sq_sum - mu_sq_sum) * (1.0f / 128.0f), 1e-8f);
    const float k_sigma = hf_v9s_sqrtf_fast(k_var);
    c->k_anchor[hb]     = HF_MAX(33.0f * k_sigma, 1e-2f);
}

static void hf_v9s_v_max_reduce_scalar(hf_v9s_ctx_t *c, uint32_t h) {
    const uint32_t hb = h & 1u;
    const uint32_t nth = c->env->n_hvx;
    float mx = 0.0f;
    for (uint32_t i = 0u; i < nth; ++i) {
        if (c->th_vmax_f32[hb][i] > mx) mx = c->th_vmax_f32[hb][i];
    }
    c->v_head_max[hb] = mx;
}

__attribute__((noinline)) static void hf_v9s_pack_k_txt(hf_v9s_ctx_t *c, uint32_t h,
                                                        uint32_t ith, uint32_t nth) {
    const uint32_t hb = h & 1u;
    const uint8_t *base = c->use_kv_nf4
        ? (c->k + (size_t)h * c->k_nf4_stride)
        : (c->k + (size_t)h * c->L_k * 256u);
    uint8_t *dst = c->kt_txt[hb];
    const HVX_Vector mu0 = *(const HVX_Vector *)&c->kmu_u16[hb][0];
    const HVX_Vector mu1 = *(const HVX_Vector *)&c->kmu_u16[hb][64];
    const uint32_t ntxt_t  = c->exact_txt >> 5;
    const uint32_t total_r = ntxt_t * 16u;
    const bool do_coarse_txt = c->use_sparse_e2e && (c->n_txt_coarse > 0u);
    HVX_Vector *ktxt_i8 = do_coarse_txt ? (HVX_Vector *)c->k_txt_i8[hb] : NULL;

    for (uint32_t idx = ith; idx < total_r; idx += nth) {
        const uint32_t tt = idx >> 4;
        const uint32_t r  = idx & 15u;
        const uint8_t *tbase = base + (size_t)tt * 32u * 256u;
        uint8_t *tdst = dst + (size_t)tt * HF_V9S_KT_BYTES;
        const HVX_Vector *re = (const HVX_Vector *)(tbase + (size_t)(2u * r) * 256u);
        const HVX_Vector *ro = (const HVX_Vector *)(tbase + (size_t)(2u * r + 1u) * 256u);
        const HVX_Vector e0 = Q6_Vhf_vsub_VhfVhf(re[0], mu0), o0 = Q6_Vhf_vsub_VhfVhf(ro[0], mu0);
        const HVX_Vector e1 = Q6_Vhf_vsub_VhfVhf(re[1], mu1), o1 = Q6_Vhf_vsub_VhfVhf(ro[1], mu1);
        const HVX_VectorPair p0 = Q6_W_vshuff_VVR(o0, e0, -2);
        const HVX_VectorPair p1 = Q6_W_vshuff_VVR(o1, e1, -2);
        ((HVX_Vector *)(tdst + 0u * 2048u))[r] = Q6_V_lo_W(p0);
        ((HVX_Vector *)(tdst + 1u * 2048u))[r] = Q6_V_hi_W(p0);
        ((HVX_Vector *)(tdst + 2u * 2048u))[r] = Q6_V_lo_W(p1);
        ((HVX_Vector *)(tdst + 3u * 2048u))[r] = Q6_V_hi_W(p1);

        if (do_coarse_txt) {
            const uint32_t m_e = tt * 32u + 2u * r;
            if (m_e < c->n_txt_coarse) {
                const HVX_Vector sc=hf_v9s_splat_f16(16.0f);
                ktxt_i8[m_e] = hf_v9s_sketch(e0,e1,sc);
                ktxt_i8[m_e+1u] = hf_v9s_sketch(o0,o1,sc);
            }
        }
    }
}

__attribute__((noinline)) static void hf_v9s_k_pack_half32(
    hf_v9s_ctx_t *c, uint32_t h, uint32_t hb, uint32_t u,
    HVX_Vector *__restrict__ out_half, HVX_Vector *__restrict__ mx0_io, HVX_Vector *__restrict__ mx1_io
) {
    const HVX_Vector absm   = Q6_Vh_vsplat_R(0x7FFF);
    const HVX_Vector half_v = Q6_Vh_vsplat_R(0x3800);
    const bool use_h128     = ((c->v9s_flags & HF_V9S_F_H128) != 0u);
    const bool do_pool      = c->use_sparse_e2e;
    HVX_Vector mx0 = *mx0_io, mx1 = *mx1_io;
    HVX_Vector sum0 = Q6_V_vzero(), sum1 = sum0;

    if (c->use_kv_nf4) {
        const uint8_t *tile_ptr = c->k + (size_t)h * c->k_nf4_stride + (size_t)c->exact_txt * 256u
                                + HF_NF4_2L_KV_META_BYTES + (size_t)u * HF_NF4_2L_KV_TILE_BYTES;
        const HVX_Vector *__restrict__ nib = (const HVX_Vector *)tile_ptr;
        const HVX_Vector v_sub   = *(const HVX_Vector *)(tile_ptr + HF_NF4_2L_KV_NIB_BYTES);
        const HVX_Vector v_grp   = *(const HVX_Vector *)hf_v9s_nf4_grp16_idx;
        const HVX_Vector nf4_lut = *(const HVX_Vector *)hf_v9s_nf4_2l_lut128;
        const HVX_Vector v_0f    = Q6_Vb_vsplat_R(0x0F);
        const HVX_Vector ks0     = *(const HVX_Vector *)&c->knf4_s127_u16[hb][0];
        const HVX_Vector ks1     = *(const HVX_Vector *)&c->knf4_s127_u16[hb][64];
        HVX_Vector se_lut, so_lut;
        hf_v9s_nf4_prep_sub_luts(v_sub, &se_lut, &so_lut);

        HVX_Vector *__restrict__ out = out_half;
        for (uint32_t bank = 0u; bank < 4u; ++bank) {
            for (uint32_t gi = 0u; gi < 2u; ++gi, out += 8) {
                const uint32_t p0 = bank * 4u + gi * 2u, p1 = p0 + 1u;
                HVX_Vector w0, w1, w2, w3;
                if (bank == 0u) {
                    HF_V9S_NF4_DECODE_PAIR_BANK(nib[p0], p0, 0, v_grp, v_0f, se_lut, so_lut, nf4_lut, w0, w1);
                    HF_V9S_NF4_DECODE_PAIR_BANK(nib[p1], p1, 0, v_grp, v_0f, se_lut, so_lut, nf4_lut, w2, w3);
                } else if (bank == 1u) {
                    HF_V9S_NF4_DECODE_PAIR_BANK(nib[p0], p0, 1, v_grp, v_0f, se_lut, so_lut, nf4_lut, w0, w1);
                    HF_V9S_NF4_DECODE_PAIR_BANK(nib[p1], p1, 1, v_grp, v_0f, se_lut, so_lut, nf4_lut, w2, w3);
                } else if (bank == 2u) {
                    HF_V9S_NF4_DECODE_PAIR_BANK(nib[p0], p0, 2, v_grp, v_0f, se_lut, so_lut, nf4_lut, w0, w1);
                    HF_V9S_NF4_DECODE_PAIR_BANK(nib[p1], p1, 2, v_grp, v_0f, se_lut, so_lut, nf4_lut, w2, w3);
                } else {
                    HF_V9S_NF4_DECODE_PAIR_BANK(nib[p0], p0, 3, v_grp, v_0f, se_lut, so_lut, nf4_lut, w0, w1);
                    HF_V9S_NF4_DECODE_PAIR_BANK(nib[p1], p1, 3, v_grp, v_0f, se_lut, so_lut, nf4_lut, w2, w3);
                }
                HVX_Vector r0, r1, r2, r3, r4, r5, r6, r7;
                hf_v9s_nf4_i8_to_f16_pair(w0, ks0, ks1, &r0, &r1);
                hf_v9s_nf4_i8_to_f16_pair(w1, ks0, ks1, &r2, &r3);
                hf_v9s_nf4_i8_to_f16_pair(w2, ks0, ks1, &r4, &r5);
                hf_v9s_nf4_i8_to_f16_pair(w3, ks0, ks1, &r6, &r7);
                if (do_pool) {
                    sum0=Q6_Vhf_vadd_VhfVhf(sum0,r0);
                    sum1=Q6_Vhf_vadd_VhfVhf(sum1,r1);
                }
                HVX_VectorPair z0 = Q6_W_vcombine_VV(r2, r0), w0p = Q6_W_vcombine_VV(r6, r4);
                HVX_VectorPair z1 = Q6_W_vcombine_VV(r3, r1), w1p = Q6_W_vcombine_VV(r7, r5);
                HF_V9S_H32(z0); HF_V9S_H32(w0p); HF_V9S_H32(z1); HF_V9S_H32(w1p);
                HVX_Vector a0 = Q6_V_lo_W(z0), a1 = Q6_V_hi_W(z0), a2 = Q6_V_lo_W(w0p), a3 = Q6_V_hi_W(w0p);
                HVX_Vector b0 = Q6_V_lo_W(z1), b1 = Q6_V_hi_W(z1), b2 = Q6_V_lo_W(w1p), b3 = Q6_V_hi_W(w1p);
                if (use_h128) {
                    HF_V9S_H4_K(a0, b0, half_v); HF_V9S_H4_K(a1, b1, half_v);
                    HF_V9S_H4_K(a2, b2, half_v); HF_V9S_H4_K(a3, b3, half_v);
                }
                out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
                out[4] = b0; out[5] = b1; out[6] = b2; out[7] = b3;
                mx0 = Q6_Vuh_vmax_VuhVuh(mx0, Q6_V_vand_VV(a0, absm)); mx1 = Q6_Vuh_vmax_VuhVuh(mx1, Q6_V_vand_VV(a1, absm));
                mx0 = Q6_Vuh_vmax_VuhVuh(mx0, Q6_V_vand_VV(a2, absm)); mx1 = Q6_Vuh_vmax_VuhVuh(mx1, Q6_V_vand_VV(a3, absm));
                mx0 = Q6_Vuh_vmax_VuhVuh(mx0, Q6_V_vand_VV(b0, absm)); mx1 = Q6_Vuh_vmax_VuhVuh(mx1, Q6_V_vand_VV(b1, absm));
                mx0 = Q6_Vuh_vmax_VuhVuh(mx0, Q6_V_vand_VV(b2, absm)); mx1 = Q6_Vuh_vmax_VuhVuh(mx1, Q6_V_vand_VV(b3, absm));
            }
        }
    } else {
        const HVX_Vector mu0 = *(const HVX_Vector *)&c->kmu_u16[hb][0];
        const HVX_Vector mu1 = *(const HVX_Vector *)&c->kmu_u16[hb][64];
        const HVX_Vector *__restrict__ in = (const HVX_Vector *)(c->k + ((size_t)h * c->L_k + c->exact_txt + u * 32u) * 256u);
        HVX_Vector *__restrict__ out = out_half;
        for (uint32_t g = 0u; g < 8u; ++g, in += 8, out += 8) {
            const HVX_Vector r0 = Q6_Vhf_vsub_VhfVhf(in[0], mu0), r2 = Q6_Vhf_vsub_VhfVhf(in[2], mu0);
            const HVX_Vector r4 = Q6_Vhf_vsub_VhfVhf(in[4], mu0), r6 = Q6_Vhf_vsub_VhfVhf(in[6], mu0);
            const HVX_Vector r1 = Q6_Vhf_vsub_VhfVhf(in[1], mu1), r3 = Q6_Vhf_vsub_VhfVhf(in[3], mu1);
            const HVX_Vector r5 = Q6_Vhf_vsub_VhfVhf(in[5], mu1), r7 = Q6_Vhf_vsub_VhfVhf(in[7], mu1);
            if (do_pool) {
                    sum0=Q6_Vhf_vadd_VhfVhf(sum0,r0);
                    sum1=Q6_Vhf_vadd_VhfVhf(sum1,r1);
                }
            HVX_VectorPair z0 = Q6_W_vcombine_VV(r2, r0), w0p = Q6_W_vcombine_VV(r6, r4);
            HVX_VectorPair z1 = Q6_W_vcombine_VV(r3, r1), w1p = Q6_W_vcombine_VV(r7, r5);
            HF_V9S_H32(z0); HF_V9S_H32(w0p); HF_V9S_H32(z1); HF_V9S_H32(w1p);
            HVX_Vector a0 = Q6_V_lo_W(z0), a1 = Q6_V_hi_W(z0), a2 = Q6_V_lo_W(w0p), a3 = Q6_V_hi_W(w0p);
            HVX_Vector b0 = Q6_V_lo_W(z1), b1 = Q6_V_hi_W(z1), b2 = Q6_V_lo_W(w1p), b3 = Q6_V_hi_W(w1p);
            if (use_h128) {
                HF_V9S_H4_K(a0, b0, half_v); HF_V9S_H4_K(a1, b1, half_v);
                HF_V9S_H4_K(a2, b2, half_v); HF_V9S_H4_K(a3, b3, half_v);
            }
            out[0] = a0; out[1] = a1; out[2] = a2; out[3] = a3;
            out[4] = b0; out[5] = b1; out[6] = b2; out[7] = b3;
            mx0 = Q6_Vuh_vmax_VuhVuh(mx0, Q6_V_vand_VV(a0, absm)); mx1 = Q6_Vuh_vmax_VuhVuh(mx1, Q6_V_vand_VV(a1, absm));
            mx0 = Q6_Vuh_vmax_VuhVuh(mx0, Q6_V_vand_VV(a2, absm)); mx1 = Q6_Vuh_vmax_VuhVuh(mx1, Q6_V_vand_VV(a3, absm));
            mx0 = Q6_Vuh_vmax_VuhVuh(mx0, Q6_V_vand_VV(b0, absm)); mx1 = Q6_Vuh_vmax_VuhVuh(mx1, Q6_V_vand_VV(b1, absm));
            mx0 = Q6_Vuh_vmax_VuhVuh(mx0, Q6_V_vand_VV(b2, absm)); mx1 = Q6_Vuh_vmax_VuhVuh(mx1, Q6_V_vand_VV(b3, absm));
        }
    }

    if (do_pool) {
        ((HVX_Vector*)c->k_bar_i8[hb])[u]=hf_v9s_sketch(sum0,sum1,hf_v9s_splat_f16(2.0f));
    }
    *mx0_io = mx0;
    *mx1_io = mx1;
}

__attribute__((noinline)) static void hf_v9s_k_pack_tiles(hf_v9s_ctx_t *c, uint32_t h,
                                                          uint32_t kt0, uint32_t kt1,
                                                          uint32_t ith) {
    const uint32_t span = kt1 - kt0;
    const uint32_t t0   = kt0 + hf_v9s_div_mul31(ith * span, c->rcp_nth);
    const uint32_t t1   = kt0 + hf_v9s_div_mul31((ith + 1u) * span, c->rcp_nth);
    HVX_Vector *buf     = c->tmp + ith * HF_V9S_TMP_VECS;
    const uint32_t hb   = h & 1u;
    const bool use_ladder = ((c->v9s_flags & HF_V9S_F_NKC64) == 0u);
    const bool pow2_2x    = ((c->v9s_flags & HF_V9S_F_KLADDER_SQRT2) == 0u);
    const bool do_pf      = ((c->v9s_flags & HF_V9S_F_NO_L2FETCH) == 0u);
    const uint8_t *k_img_base = c->use_kv_nf4
        ? (c->k + (size_t)h * c->k_nf4_stride + (size_t)c->exact_txt * 256u + HF_NF4_2L_KV_META_BYTES)
        : (c->k + ((size_t)h * c->L_k + c->exact_txt) * 256u);
    const size_t k_pair_bytes = c->use_kv_nf4 ? (2u * HF_NF4_2L_KV_TILE_BYTES) : 16384u;

    if (do_pf && t0 < t1) {
        const uint32_t pf_cnt = HF_MIN(t1 - t0, 2u);
        hf_v9s_l2fetch(k_img_base + (size_t)t0 * k_pair_bytes,
                       (uint32_t)(pf_cnt * k_pair_bytes), (uint32_t)(pf_cnt * k_pair_bytes), 1u);
    }

    const HVX_Vector off = hf_v9s_splat_f16(1536.0f + 128.0f);
    for (uint32_t t = t0; t < t1; ++t) {
        const uint32_t u0 = 2u * t, u1 = u0 + 1u;
        const bool has_hi = (u1 < c->lt_img);
        if (do_pf && t + 2u < t1) {
            hf_v9s_l2fetch(k_img_base + (size_t)(t + 2u) * k_pair_bytes,
                           (uint32_t)k_pair_bytes, (uint32_t)k_pair_bytes, 1u);
        }
        HVX_Vector mx0 = Q6_V_vzero(), mx1 = mx0;
        hf_v9s_k_pack_half32(c, h, hb, u0, buf + 0u, &mx0, &mx1);
        if (has_hi) {
            hf_v9s_k_pack_half32(c, h, hb, u1, buf + 64u, &mx0, &mx1);
        }

        const float kmax = hf_v9s_hmax_abs_f16(Q6_Vuh_vmax_VuhVuh(mx0, mx1));
        float keff;
        if (!(kmax >= 1e-4f)) {
            keff = 126.9f;
        } else if (use_ladder) {
            if (!pow2_2x) {
                float s = (c->k_anchor[hb] > 1e-2f && c->k_anchor[hb] <= 65504.0f) ? c->k_anchor[hb] : 1.0f;
                for (int _it = 0; _it < 36 && kmax > s; ++_it) s *= 1.41421356f;
                for (int _it = 0; _it < 36 && kmax <= 0.70710678f * s && s > 2e-2f; ++_it) s *= 0.70710678f;
                keff = s;
            } else {
                keff = hf_v9s_anchor_ladder(kmax, c->k_anchor[hb]);
            }
        } else {
            keff = HF_MAX(kmax, 1e-2f);
        }
        const uint32_t inv_b = hf_v9s_f16_bits(HF_MIN(126.9f * hf_rcp_pos_f32_exact(keff), 65504.0f));
        const float inv_f    = hf_v9s_f16_val(inv_b);
        c->k_invb[hb][t]     = inv_b;
        c->ks_raw[hb][t]     = hf_rcp_pos_f32_exact(inv_f);
        c->koff_c_raw[hb][t] = (-32.0f * HF_V9S_MID + 8.0f) * inv_f;
        c->koff_f_raw[hb][t] = (kmax < 1e-4f) ? (-32.0f * HF_V9S_MID + 16.0f) * inv_f
                                              : (-32.0f * HF_V9S_MID + 1.0f)  * inv_f;

        const HVX_Vector inv = Q6_Vh_vsplat_R((int32_t)inv_b);
        const HVX_Vector *__restrict__ bin = buf;
        uint8_t *__restrict__ dbase = c->kb[hb] + (size_t)t * 8192u;
        const uint32_t n_groups = has_hi ? 16u : 8u;
        for (uint32_t g = 0u; g < n_groups; ++g, bin += 8) {
            uint8_t *d = dbase + (size_t)g * 128u;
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
        if (n_groups < 16u) {
            const HVX_Vector vzp_b = Q6_Vb_vsplat_R(128);
            for (uint32_t g = n_groups; g < 16u; ++g) {
                uint8_t *d = dbase + (size_t)g * 128u;
                *(HVX_Vector *)(d + 0u * 2048u) = vzp_b;
                *(HVX_Vector *)(d + 1u * 2048u) = vzp_b;
                *(HVX_Vector *)(d + 2u * 2048u) = vzp_b;
                *(HVX_Vector *)(d + 3u * 2048u) = vzp_b;
            }
        }
    }
}

__attribute__((noinline)) static void hf_v9s_rescale_k_tiles_inline(const hf_v9s_krescale_t *rs,
                                                                    uint32_t ith, uint32_t nth) {
    const HVX_Vector v128 = Q6_Vh_vsplat_R(128);
    const uint32_t total_vecs = rs->count * 64u;
    for (uint32_t idx = ith; idx < total_vecs; idx += nth) {
        const uint32_t k = idx >> 6, v = idx & 63u, t = rs->tile_idx[k];
        const HVX_Vector vq15 = Q6_Vh_vsplat_R((int32_t)rs->tile_q15[k]);
        HVX_Vector *kv = (HVX_Vector *)(rs->kb_base + (size_t)t * 8192u);
        HVX_VectorPair wu = Q6_Wuh_vunpack_Vub(kv[v]);
        HVX_Vector rlo = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vsub_VhVh(Q6_V_lo_W(wu), v128), vq15), v128);
        HVX_Vector rhi = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_Vh_vsub_VhVh(Q6_V_hi_W(wu), v128), vq15), v128);
        kv[v] = Q6_Vub_vpack_VhVh_sat(rhi, rlo);
    }
}

static void hf_v9s_finalize_k_runs_scalar(hf_v9s_ctx_t *c, uint32_t h) {
    const uint32_t hb = h & 1u, nt = c->lk_img;
    c->krs_next.count = 0u;
    if ((c->v9s_flags & HF_V9S_F_NKC64) != 0u) {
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
    uint32_t r_beg[HF_V9S_MAX_KT + 1u];
    uint32_t r_rep[HF_V9S_MAX_KT];
    uint32_t nr = 0u, t = 0u;
    while (t < nt) {
        const uint32_t ref_b = c->k_invb[hb][t];
        r_beg[nr] = t; r_rep[nr] = t; ++t;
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
                    cost = (sa >= sb) ? (sa * hf_rcp_pos_f32_exact(sb)) : (sb * hf_rcp_pos_f32_exact(sa));
                }
                if (cost < best_cost) { best_cost = cost; best_i = i; if (cost <= 1.0001f) break; }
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
                r_beg[j] = r_beg[j + 1u]; r_rep[j] = r_rep[j + 1u];
            }
            r_beg[nr - 1u] = nt;
            --nr;
        }
        c->krs_next.kb_base = c->kb[hb];
        c->krs_next.count   = 0u;
        for (uint32_t r = 0u; r < nr; ++r) {
            const uint32_t rep   = r_rep[r];
            const uint32_t inv_w = c->k_invb[hb][rep];
            const float    ks_w  = c->ks_raw[hb][rep];
            const float    koc_w = c->koff_c_raw[hb][rep];
            const float    kof_w = c->koff_f_raw[hb][rep];
            const float    inv_ksw = (ks_w > 1e-12f) ? hf_rcp_pos_f32_exact(ks_w) : 0.0f;
            for (uint32_t tk = r_beg[r]; tk < r_beg[r + 1u]; ++tk) {
                if (c->k_invb[hb][tk] == inv_w) continue;
                const bool zt = (c->koff_f_raw[hb][tk] > c->koff_c_raw[hb][tk]);
                if (!zt && inv_ksw > 0.0f) {
                    int32_t q15 = (int32_t)(c->ks_raw[hb][tk] * inv_ksw * 32768.0f + 0.5f);
                    if (q15 < 1) q15 = 1;
                    if (q15 > 32767) q15 = 32767;
                    c->krs_next.tile_idx[c->krs_next.count] = tk;
                    c->krs_next.tile_q15[c->krs_next.count] = (int16_t)q15;
                    ++c->krs_next.count;
                }
                c->k_invb[hb][tk] = inv_w; c->ks_raw[hb][tk] = ks_w;
                c->koff_c_raw[hb][tk] = koc_w; c->koff_f_raw[hb][tk] = kof_w;
            }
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

__attribute__((noinline)) static void hf_v9s_pack_v_f16(hf_v9s_ctx_t *c, uint32_t h,
                                                        uint32_t t0, uint32_t t1,
                                                        bool v_is_first, uint32_t ith) {
    const uint32_t hb     = h & 1u;
    const uint32_t ntxt_t = c->exact_txt >> 5;
    const uint32_t span   = (t1 > t0) ? (t1 - t0) : 0u;
    const uint32_t a      = t0 + hf_v9s_div_mul31(ith * span, c->rcp_nth);
    const uint32_t b      = t0 + hf_v9s_div_mul31((ith + 1u) * span, c->rcp_nth);
    const bool do_pf      = ((c->v9s_flags & HF_V9S_F_NO_L2FETCH) == 0u);
    const bool track_vmax = c->use_sparse_e2e && !c->use_kv_nf4;
    const HVX_Vector absm = Q6_Vh_vsplat_R(0x7FFF);
    HVX_Vector vmax_v     = Q6_V_vzero();

    if (c->prepacked_v) {
        const size_t h_off = (size_t)h * 4u * c->lt_k * 2048u;
        for (uint32_t d = 0u; d < 4u; ++d) {
            const uint8_t *__restrict__ sbase = c->v + h_off + (size_t)d * c->lt_k * 2048u;
            uint8_t       *__restrict__ dbase = c->vb[hb] + (size_t)d * c->lt_k * 2048u;
            if (do_pf && a < b) {
                hf_v9s_l2fetch(sbase + (size_t)a * 2048u, HF_MIN((b - a) * 2048u, 32768u), 32768u, 1u);
            }
            for (uint32_t t = a; t < b; ++t) {
                const HVX_Vector *__restrict__ sv = (const HVX_Vector *)(sbase + (size_t)t * 2048u);
                HVX_Vector       *__restrict__ dv = (HVX_Vector *)(dbase + (size_t)t * 2048u);
                for (uint32_t i = 0u; i < 16u; i += 4u) {
                    const HVX_Vector v0 = sv[i + 0u], v1 = sv[i + 1u], v2 = sv[i + 2u], v3 = sv[i + 3u];
                    dv[i + 0u] = v0; dv[i + 1u] = v1; dv[i + 2u] = v2; dv[i + 3u] = v3;
                    if (track_vmax) {
                        vmax_v = Q6_Vuh_vmax_VuhVuh(vmax_v, Q6_Vuh_vmax_VuhVuh(
                            Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(v0, absm), Q6_V_vand_VV(v1, absm)),
                            Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(v2, absm), Q6_V_vand_VV(v3, absm))));
                    }
                }
            }
        }
        if (track_vmax) {
            const float cur = hf_v9s_hmax_abs_f16(vmax_v);
            c->th_vmax_f32[hb][ith] = v_is_first ? cur : HF_MAX(c->th_vmax_f32[hb][ith], cur);
        }
        return;
    }

    HVX_Vector *tmp = c->tmp + ith * HF_V9S_TMP_VECS;
    if (c->use_kv_nf4) {
        HVX_Vector *qbuf = tmp + 32, *fbuf0 = tmp + 64, *fbuf1 = tmp + 96;
        const HVX_Vector vs0  = *(const HVX_Vector *)&c->vnf4_s127_u16[hb][0];
        const HVX_Vector vs1  = *(const HVX_Vector *)&c->vnf4_s127_u16[hb][64];
        const HVX_Vector vmu0 = *(const HVX_Vector *)&c->vmu_u16[hb][0];
        const HVX_Vector vmu1 = *(const HVX_Vector *)&c->vmu_u16[hb][64];
        const uint8_t *v_head = c->v + (size_t)h * c->v_nf4_stride;
        const uint8_t *v_img  = v_head + (size_t)c->exact_txt * 256u + HF_NF4_2L_KV_META_BYTES;
        uint8_t *vb_base = c->vb[hb];
        for (uint32_t t = a; t < b; ++t) {
            if (t < ntxt_t) {
                const HVX_Vector *in = (const HVX_Vector *)(v_head + (size_t)t * 8192u);
                hf_v9s_transpose_w_split16(in + 0u, 2u,
                                           (HVX_Vector *)(vb_base + ((size_t)0u * c->lt_k + t) * 2048u),
                                           (HVX_Vector *)(vb_base + ((size_t)1u * c->lt_k + t) * 2048u), tmp);
                hf_v9s_transpose_w_split16(in + 1u, 2u,
                                           (HVX_Vector *)(vb_base + ((size_t)2u * c->lt_k + t) * 2048u),
                                           (HVX_Vector *)(vb_base + ((size_t)3u * c->lt_k + t) * 2048u), tmp);
            } else {
                const uint32_t kt = t - ntxt_t;
                if (do_pf && t + 2u < b) {
                    hf_v9s_l2fetch(v_img + (size_t)(kt + 2u) * HF_NF4_2L_KV_TILE_BYTES,
                                   HF_NF4_2L_KV_TILE_BYTES, HF_NF4_2L_KV_TILE_BYTES, 1u);
                }
                hf_v9s_nf4_decode_tile_i8(v_img + (size_t)kt * HF_NF4_2L_KV_TILE_BYTES, qbuf);
                for (uint32_t k = 0u; k < 32u; ++k) {
                    HVX_Vector f0, f1;
                    hf_v9s_nf4_i8_to_f16_pair(qbuf[k], vs0, vs1, &f0, &f1);
                    fbuf0[k] = Q6_Vhf_vadd_VhfVhf(f0, vmu0);
                    fbuf1[k] = Q6_Vhf_vadd_VhfVhf(f1, vmu1);
                }
                hf_v9s_transpose_w_split16(fbuf0, 1u,
                                           (HVX_Vector *)(vb_base + ((size_t)0u * c->lt_k + t) * 2048u),
                                           (HVX_Vector *)(vb_base + ((size_t)1u * c->lt_k + t) * 2048u), tmp);
                hf_v9s_transpose_w_split16(fbuf1, 1u,
                                           (HVX_Vector *)(vb_base + ((size_t)2u * c->lt_k + t) * 2048u),
                                           (HVX_Vector *)(vb_base + ((size_t)3u * c->lt_k + t) * 2048u), tmp);
            }
        }
        return;
    }

    if (do_pf && a < b) {
        const uint32_t pf_cnt = HF_MIN(b - a, 2u);
        hf_v9s_l2fetch(c->v + ((size_t)h * c->L_k + a * 32u) * 256u, pf_cnt * 8192u, pf_cnt * 8192u, 1u);
    }
    uint8_t *vb_base = c->vb[hb];
    for (uint32_t t = a; t < b; ++t) {
        const HVX_Vector *in = (const HVX_Vector *)(c->v + ((size_t)h * c->L_k + t * 32u) * 256u);
        if (do_pf && t + 2u < b) {
            hf_v9s_l2fetch(c->v + ((size_t)h * c->L_k + (t + 2u) * 32u) * 256u, 8192u, 8192u, 1u);
        }
        HVX_Vector *d0 = (HVX_Vector *)(vb_base + ((size_t)0u * c->lt_k + t) * 2048u);
        HVX_Vector *d1 = (HVX_Vector *)(vb_base + ((size_t)1u * c->lt_k + t) * 2048u);
        HVX_Vector *d2 = (HVX_Vector *)(vb_base + ((size_t)2u * c->lt_k + t) * 2048u);
        HVX_Vector *d3 = (HVX_Vector *)(vb_base + ((size_t)3u * c->lt_k + t) * 2048u);
        hf_v9s_transpose_w_split16(in + 0u, 2u, d0, d1, tmp);
        hf_v9s_transpose_w_split16(in + 1u, 2u, d2, d3, tmp);
        if (track_vmax && t >= ntxt_t) {
            for (uint32_t i = 0u; i < 16u; i += 4u) {
                const HVX_Vector a0 = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(d0[i], absm), Q6_V_vand_VV(d0[i + 1u], absm));
                const HVX_Vector a1 = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(d0[i + 2u], absm), Q6_V_vand_VV(d0[i + 3u], absm));
                const HVX_Vector b0 = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(d1[i], absm), Q6_V_vand_VV(d1[i + 1u], absm));
                const HVX_Vector b1 = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(d1[i + 2u], absm), Q6_V_vand_VV(d1[i + 3u], absm));
                const HVX_Vector c0 = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(d2[i], absm), Q6_V_vand_VV(d2[i + 1u], absm));
                const HVX_Vector c1 = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(d2[i + 2u], absm), Q6_V_vand_VV(d2[i + 3u], absm));
                const HVX_Vector e0 = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(d3[i], absm), Q6_V_vand_VV(d3[i + 1u], absm));
                const HVX_Vector e1 = Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(d3[i + 2u], absm), Q6_V_vand_VV(d3[i + 3u], absm));
                vmax_v = Q6_Vuh_vmax_VuhVuh(vmax_v, Q6_Vuh_vmax_VuhVuh(
                    Q6_Vuh_vmax_VuhVuh(Q6_Vuh_vmax_VuhVuh(a0, a1), Q6_Vuh_vmax_VuhVuh(b0, b1)),
                    Q6_Vuh_vmax_VuhVuh(Q6_Vuh_vmax_VuhVuh(c0, c1), Q6_Vuh_vmax_VuhVuh(e0, e1))));
            }
        }
    }
    if (track_vmax) {
        const float cur = hf_v9s_hmax_abs_f16(vmax_v);
        c->th_vmax_f32[hb][ith] = v_is_first ? cur : HF_MAX(c->th_vmax_f32[hb][ith], cur);
    }
}

static inline HVX_Vector hf_v9s_pair_sum(HVX_Vector a, HVX_Vector b) {
    const HVX_VectorPair p = Q6_W_vdeal_VVR(b,a,-4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(p),Q6_V_hi_W(p));
}
static inline HVX_Vector hf_v9s_dot32(HVX_Vector q, const HVX_Vector *k) {
#define HF_V9S_DOT2(j) hf_v9s_pair_sum(Q6_Vw_vrmpy_VbVb(q,k[j]),Q6_Vw_vrmpy_VbVb(q,k[(j)+1]))
#define HF_V9S_DOT4(j) hf_v9s_pair_sum(HF_V9S_DOT2(j),HF_V9S_DOT2((j)+2))
#define HF_V9S_DOT8(j) hf_v9s_pair_sum(HF_V9S_DOT4(j),HF_V9S_DOT4((j)+4))
    return (hf_v9s_pair_sum(
        hf_v9s_pair_sum(HF_V9S_DOT8(0), HF_V9S_DOT8(8)),
        hf_v9s_pair_sum(HF_V9S_DOT8(16),HF_V9S_DOT8(24))));
#undef HF_V9S_DOT8
#undef HF_V9S_DOT4
#undef HF_V9S_DOT2
}
static const uint32_t hf_v9s_tile_bits[32] __attribute__((aligned(128))) = {
    1,1,2,2,4,4,8,8,16,16,32,32,64,64,128,128,256,256,512,512,1024,1024,2048,2048,
    4096,4096,8192,8192,16384,16384,32768,32768
};
static inline uint64_t hf_v9s_valid_bits(uint32_t n) {
    return n >= 64u ? ~0ULL : (1ULL << n) - 1ULL;
}
static inline void hf_v9s_coarse_oracle_col(
    hf_v9s_ctx_t *c, uint32_t hb, uint32_t col,
    HVX_Vector q_bar_i8,
    uint64_t *__restrict__ out_m64
) {
    const uint32_t lt=c->lt_img, nk=c->lk_img;
    const uint64_t live0=hf_v9s_valid_bits(nk), live1=nk>64u ? hf_v9s_valid_bits(nk-64u) : 0ULL;
    if (col<c->q_txt_t) {out_m64[0]=live0;out_m64[1]=live1;return;}
    const HVX_Vector low=Q6_V_vsplat_R(-0x40000000);
    HVX_Vector best=low;
    for(uint32_t i=0;i<c->n_txt_coarse;i+=32u) {
        HVX_Vector dot=hf_v9s_dot32(q_bar_i8,(const HVX_Vector*)c->k_txt_i8[hb]+i);
        best=Q6_Vw_vmax_VwVw(best,Q6_Vw_vsub_VwVw(dot,Q6_V_vsplat_R(16*2048)));
    }
    HVX_Vector upper[5];
    for(uint32_t i=0;i<lt;i+=32u) {
        HVX_Vector sh=hf_v9s_dot32(q_bar_i8,(const HVX_Vector*)c->k_bar_i8[hb]+i);
        if (i+32u>lt) sh=Q6_V_vmux_QVV(Q6_Q_vsetq_R((lt-i)*4u),sh,low);
        best=Q6_Vw_vmax_VwVw(best,sh);
        upper[i>>5]=sh;
    }
    for(int i=64;i>=4;i>>=1) best=Q6_Vw_vmax_VwVw(best,Q6_V_vror_VR(best,i));
    HVX_Vector thr=Q6_Vw_vsub_VwVw(best,Q6_V_vsplat_R(c->sketch_delta));
    const HVX_Vector bits=*(const HVX_Vector*)hf_v9s_tile_bits;
    uint64_t m[2]={0,0};
    for(uint32_t i=0;i<lt;i+=32u) {
        HVX_Vector fl=Q6_V_vand_QV(Q6_Q_vcmp_gt_VwVw(upper[i>>5],thr),bits);
        m[i>>7] |= (uint64_t)hf_v9s_hor_any_u32(fl) << ((i>>1)&63u);
    }
    const uint32_t self=(col-c->q_txt_t)>>1;
    if(self<nk) m[self>>6] |= 1ULL<<(self&63u);
    else m[0]|=1ULL;
    out_m64[0]=m[0]&live0;out_m64[1]=m[1]&live1;
}

static inline bool hf_v9s_all_keys(const hf_v9s_ctx_t *c,const uint64_t *mask) {
    return mask[0]==hf_v9s_valid_bits(c->lk_img) &&
        (c->lk_img<=64u || mask[1]==hf_v9s_valid_bits(c->lk_img-64u));
}

__attribute__((noinline)) static void hf_v9s_pack_q_col(hf_v9s_ctx_t *c, uint32_t h, uint32_t col,
                                                        uint32_t ith,
                                                        uint8_t *__restrict__ qw,
                                                        uint8_t *__restrict__ qtw,
                                                        uint8_t *__restrict__ sw,
                                                        uint64_t *__restrict__ out_m64,
                                                        HVX_Vector *__restrict__ tmp) {
    HVX_Vector *x_rot = tmp + 32;
    HVX_Vector *x_raw = (c->exact_txt > 0u && qtw != NULL) ? (HVX_Vector *)qtw : x_rot;
    const HVX_Vector *in = (const HVX_Vector *)(c->q + ((size_t)h * c->L_q + col * 32u) * 256u);
    if ((c->v9s_flags & HF_V9S_F_NO_L2FETCH) == 0u && col + 2u < c->lt_q) {
        hf_v9s_l2fetch(c->q + ((size_t)h * c->L_q + (col + 2u) * 32u) * 256u, 8192u, 8192u, 1u);
    }

    const uint32_t hb = h & 1u;

    if (c->use_sparse_e2e && (col<c->q_txt_t || ((col + h) % 5u)!=0u)) {
        out_m64[0]=hf_v9s_valid_bits(c->lk_img);
        out_m64[1]=c->lk_img>64u?hf_v9s_valid_bits(c->lk_img-64u):0ULL;
    } else if (c->use_sparse_e2e) {
        uint64_t to0 = c->do_prof ? hf_v9s_pcycles() : 0ULL;
        HVX_Vector q_bar_i8 = Q6_V_vzero();
        if (col >= c->q_txt_t) {
            HVX_Vector s0=Q6_V_vzero(),s1=s0;
#pragma unroll
            for (unsigned i=0;i<8;i++) {
                s0=Q6_Vhf_vadd_VhfVhf(s0,in[8*i]);
                s1=Q6_Vhf_vadd_VhfVhf(s1,in[8*i+1]);
            }
            q_bar_i8=hf_v9s_sketch(s0,s1,hf_v9s_splat_f16(16.0f));
        }
        hf_v9s_coarse_oracle_col(c,hb,col,q_bar_i8,out_m64);
        if (c->do_prof) c->th_oracle_cy[ith] += (hf_v9s_pcycles() - to0);
    }

    hf_v9s_transpose_w(in, 2u, x_raw, 1u, tmp);
    hf_v9s_transpose_w(in + 1, 2u, x_raw + 32, 1u, tmp);

    const HVX_Vector *src_h = x_raw;
    if ((c->v9s_flags & HF_V9S_F_H128) != 0u) {
        const HVX_Vector half = Q6_Vh_vsplat_R(0x3800);
        for (uint32_t i = 0u; i < 16u; ++i) {
            HVX_Vector a = src_h[i], b = src_h[i + 16u], e = src_h[i + 32u], f = src_h[i + 48u];
            HF_V9S_R4(a, b, e, f);
            x_rot[i]       = Q6_Vhf_vmpy_VhfVhf(a, half);
            x_rot[i + 16u] = Q6_Vhf_vmpy_VhfVhf(b, half);
            x_rot[i + 32u] = Q6_Vhf_vmpy_VhfVhf(e, half);
            x_rot[i + 48u] = Q6_Vhf_vmpy_VhfVhf(f, half);
        }
        src_h = x_rot;
    }

    const HVX_Vector absm = Q6_Vh_vsplat_R(0x7FFF);
    HVX_Vector m = Q6_V_vzero();
    for (uint32_t blk = 0u; blk < 64u; blk += 16u) {
        const HVX_Vector *ys = src_h + blk;
        HVX_Vector *yd       = x_rot + blk;
        HVX_Vector y0 = ys[0], y1 = ys[1], y2 = ys[2], y3 = ys[3], y4 = ys[4], y5 = ys[5], y6 = ys[6], y7 = ys[7];
        HVX_Vector y8 = ys[8], y9 = ys[9], ya = ys[10], yb = ys[11], yc = ys[12], yd_v = ys[13], ye = ys[14], yf = ys[15];
        HF_V9S_R4(y0, y1, y2, y3);   HF_V9S_R4(y4, y5, y6, y7);   HF_V9S_R4(y8, y9, ya, yb);   HF_V9S_R4(yc, yd_v, ye, yf);
        HF_V9S_R4(y0, y4, y8, yc);   HF_V9S_R4(y1, y5, y9, yd_v); HF_V9S_R4(y2, y6, ya, ye);   HF_V9S_R4(y3, y7, yb, yf);
        HF_V9S_R2W(y0, y1); HF_V9S_R2W(y2, y3); HF_V9S_R2W(y4, y5); HF_V9S_R2W(y6, y7);
        HF_V9S_R2W(y8, y9); HF_V9S_R2W(ya, yb); HF_V9S_R2W(yc, yd_v); HF_V9S_R2W(ye, yf);
        yd[0] = y0; yd[1] = y1; yd[2] = y2; yd[3] = y3; yd[4] = y4; yd[5] = y5; yd[6] = y6; yd[7] = y7;
        yd[8] = y8; yd[9] = y9; yd[10] = ya; yd[11] = yb; yd[12] = yc; yd[13] = yd_v; yd[14] = ye; yd[15] = yf;
    }

    const HVX_Vector one   = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector m_raw = Q6_Vuh_vmax_VuhVuh(m, Q6_Vh_vshuffo_VhVh(m, m));
    const HVX_VectorPred q_tiny = Q6_Q_vcmp_gt_VuhVuh(hf_v9s_splat_f16(1e-4f), m_raw);
    m = Q6_V_vmux_QVV(q_tiny, hf_v9s_splat_f16(126.9f), Q6_Vuh_vmax_VuhVuh(m_raw, hf_v9s_splat_f16(1e-2f)));
    const HVX_Vector mf  = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(m, one));
    HVX_Vector inv       = Q6_Vsf_vmpy_VsfVsf(hf_vsplat_f32(126.9f), hf_v9s_recip_f32_fast16(mf));
    const HVX_Vector ih  = hf_v9s_narrow_hi_lo(inv, inv);
    const HVX_Vector isq = Q6_V_lo_W(Q6_Wsf_vmpy_VhfVhf(ih, one)), sq = hf_v9s_recip_f32(isq);
    const HVX_Vector off = hf_v9s_splat_f16(1536.0f);
    const HVX_Vector ones = Q6_Vb_vsplat_R(1);
    HVX_Vector sum = Q6_V_vzero(), *w = (HVX_Vector *)qw;
    for (uint32_t i = 0u; i < 64u; i += 4u) {
        const HVX_Vector a = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x_rot[i],      ih), off);
        const HVX_Vector b = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x_rot[i + 1u], ih), off);
        const HVX_Vector e = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x_rot[i + 2u], ih), off);
        const HVX_Vector f = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x_rot[i + 3u], ih), off);
        const HVX_Vector p = Q6_Vb_vshuffe_VbVb(b, a), q = Q6_Vb_vshuffe_VbVb(f, e);
        w[i >> 1] = p; w[(i >> 1) + 1u] = q;
        sum = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(sum, ones, p), ones, q);
    }

    const HVX_Vector wb_sym = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vzero(), sum), 7);
    const HVX_Vector rnd = Q6_V_vsplat_R(0x1000), ex = Q6_V_vsplat_R(103 << 10), lim = Q6_V_vsplat_R(3 << 10);
    const HVX_Vector cb  = Q6_V_vsplat_R((128 << 23) - (3 << 10));
    const uint32_t nruns = c->nkc[hb];
    const float *ks_row  = c->ks_grp[hb], *koc_row = c->koff_c_grp[hb], *kof_row = c->koff_f_grp[hb];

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

static inline HVX_Vector hf_v9s_exp_vecs_f16_inline(
    const HVX_Vector *__restrict__ sc, const HVX_Vector *__restrict__ sf,
    HVX_Vector *__restrict__ p, uint32_t n_vecs,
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
        a0 = Q6_Vhf_vadd_VhfVhf(a0, plo0); a1 = Q6_Vhf_vadd_VhfVhf(a1, phi0);
        a2 = Q6_Vhf_vadd_VhfVhf(a2, plo1); a3 = Q6_Vhf_vadd_VhfVhf(a3, phi1);

        em0 = nem0; em1 = nem1; t0 = nt0; t1 = nt1;
    }

    const HVX_VectorPair pp0 = Q6_Wh_vmpa_WubRb(Q6_W_vcombine_VV(t0, em0), coef);
    const HVX_VectorPair pp1 = Q6_Wh_vmpa_WubRb(Q6_W_vcombine_VV(t1, em1), coef);
    const HVX_Vector plo0 = Q6_V_lo_W(pp0), phi0 = Q6_V_hi_W(pp0);
    const HVX_Vector plo1 = Q6_V_lo_W(pp1), phi1 = Q6_V_hi_W(pp1);
    p[2u * n_vecs - 4u] = plo0; p[2u * n_vecs - 3u] = phi0;
    p[2u * n_vecs - 2u] = plo1; p[2u * n_vecs - 1u] = phi1;
    a0 = Q6_Vhf_vadd_VhfVhf(a0, plo0); a1 = Q6_Vhf_vadd_VhfVhf(a1, phi0);
    a2 = Q6_Vhf_vadd_VhfVhf(a2, plo1); a3 = Q6_Vhf_vadd_VhfVhf(a3, phi1);
    return Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vadd_VhfVhf(a0, a1), Q6_Vhf_vadd_VhfVhf(a2, a3));
}

static __attribute__((noinline)) void hf_v9s_softmax_pass2_all_sgs(
    const uint8_t *__restrict__ s_img,
    uint8_t *__restrict__ p_base,
    const HVX_Vector *__restrict__ t_max32,
    HVX_Vector *__restrict__ norm,
    uint64_t *__restrict__ nz_mask,
    const HVX_Vector *__restrict__ m_use_and_tot,
    const uint64_t *__restrict__ qk_m64,
    uint32_t lk_img,
    uint32_t lt_img,
    uint32_t nv_img,
    uint32_t ntxt_t,
    int32_t  thr_off,
    bool     use_skip,
    bool     use_sparse
) {
    const HVX_Vector m_use = m_use_and_tot[0];
    HVX_Vector tot         = m_use_and_tot[1];
    const HVX_Vector thr1  = Q6_Vub_vsub_VubVub_sat(m_use, Q6_Vb_vsplat_R(thr_off));
    const HVX_Vector ref   = Q6_Vb_vadd_VbVb(Q6_Vh_vasl_VhR(Q6_V_vand_VV(m_use, Q6_Vb_vsplat_R(0x1F)), 3), Q6_Vb_vsplat_R(24));
    const HVX_Vector tab   = *(const HVX_Vector *)hf_v9s_tab_ex;
    const HVX_Vector one   = Q6_Vh_vsplat_R(0x3C00);

    (void)nv_img;
    const uint32_t groups = (lk_img + 3u) >> 2;
    for (uint32_t sg=0; sg<groups; ++sg) {
        const uint32_t base=sg<<2, g=HF_MIN(4u,lk_img-base);
        const uint32_t kept=use_sparse ? (uint32_t)(qk_m64[sg>>4] >> (base&63u))&15u : (1u<<g)-1u;
        if (!kept) continue;
        uint32_t mask=((kept&1u)*3u)|((kept&2u)*6u)|((kept&4u)*12u)|((kept&8u)*24u);
        mask &= (1u<<HF_MIN(8u,lt_img-2u*base))-1u;
        if (use_skip) {
            HVX_Vector fl=Q6_V_vzero();
#define HF_V9S_ADD_BITS(j,pat) do { if (kept & (1u<<(j))) { \
    HVX_Vector x=Q6_V_vand_QR(Q6_Q_vcmp_gt_VubVub(t_max32[base+(j)],thr1),pat); \
    fl=Q6_V_vor_VV(x,fl); }} while (0)
            if (use_sparse) {
                HF_V9S_ADD_BITS(0,0x02020101);
                HF_V9S_ADD_BITS(1,0x08080404);
                HF_V9S_ADD_BITS(2,0x20201010);
                HF_V9S_ADD_BITS(3,0x80804040);
            } else {
                HF_V9S_ADD_BITS(0,0x03030303);
                HF_V9S_ADD_BITS(1,0x0c0c0c0c);
                HF_V9S_ADD_BITS(2,0x30303030);
                HF_V9S_ADD_BITS(3,0xc0c0c0c0);
            }
#undef HF_V9S_ADD_BITS
            uint32_t raw=hf_v9s_hor_any_u32(fl);
            raw |= raw>>16; mask &= raw|(raw>>8);
        }
        if (!mask) continue;
        const uint32_t k32=ntxt_t+2u*base;
        nz_mask[k32>>6] |= (uint64_t)mask<<(k32&63u);
        if ((k32&63u)>56u) nz_mask[(k32>>6)+1u] |= mask>>(64u-(k32&63u));
        const HVX_Vector *sc=(const HVX_Vector *)(s_img+(size_t)sg*16384u);
        const HVX_Vector *sf=sc+16u*g;
        HVX_Vector *p=(HVX_Vector *)(p_base+(size_t)sg*16384u);
        HVX_Vector sum=Q6_V_vzero();
        do {
            const uint32_t j=__builtin_ctz(mask);
            const uint32_t n=__builtin_ctz(~(mask>>j));
            mask &= mask+(1u<<j);
            HVX_Vector a=hf_v9s_exp_vecs_f16_inline(sc+8u*j,sf+8u*j,p+16u*j,8u*n,ref,thr1,tab);
            sum=Q6_Vhf_vadd_VhfVhf(sum,a);
        } while(mask);
        const HVX_VectorPair sp=Q6_Wsf_vmpy_VhfVhf(sum,one);
        tot=Q6_Vsf_vadd_VsfVsf(tot,Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sp),Q6_V_hi_W(sp)));
    }
    tot = Q6_Vsf_vmax_VsfVsf(tot, hf_vsplat_f32(1e-30f));
    norm[0] = hf_v9s_narrow_hi_lo(Q6_V_vzero(), hf_v9s_recip_f32_fast16(tot));
    norm[1] = Q6_V_vzero();
}

__attribute__((noinline)) static bool hf_v9s_softmax_col_f16(
    const hf_v9s_ctx_t *c, uint32_t hb,
    uint8_t *__restrict__ blk, HVX_Vector *__restrict__ norm,
    uint64_t *__restrict__ nz_mask, const uint64_t *__restrict__ qk_m64,
    HVX_Vector *__restrict__ tmp_vtcm
) {
    const uint32_t nv_img   = c->L_img >> 2;
    const uint32_t lk_img   = c->lk_img;
    const uint32_t lt_img   = c->lt_img;
    const uint8_t *__restrict__ s_img = blk + c->s_img_off;
    const bool use_skip     = ((c->v9s_flags & HF_V9S_F_NO_ZERO_SKIP) == 0u);
    const bool use_sparse   = c->use_sparse_e2e && !hf_v9s_all_keys(c,qk_m64);
    HVX_Vector *__restrict__ t_max32 = tmp_vtcm;
    HVX_Vector *__restrict__ state   = tmp_vtcm + HF_V9S_MAX_KT;

    nz_mask[0] = 0ULL; nz_mask[1] = 0ULL; nz_mask[2] = 0ULL;
    HVX_Vector m0 = Q6_V_vzero(), m1 = m0, m2 = m0, m3 = m0;

    if (use_sparse) {
        for (uint32_t w = 0u; w < 2u; ++w) {
            uint64_t mask = qk_m64[w];
            const uint32_t base = w << 6;
            while (mask != 0ULL) {
                const uint32_t i  = base + (uint32_t)__builtin_ctzll(mask);
                mask &= mask - 1ULL;
                const uint32_t sg = i >> 2, kk = i & 3u;
                const HVX_Vector *sp = (const HVX_Vector *)(s_img + (size_t)sg * 16384u) + kk * 16u;
                const uint32_t u0 = 2u * i, u1 = u0 + 1u;
                const HVX_Vector a0 = Q6_Vub_vmax_VubVub(sp[0], sp[4]);
                const HVX_Vector a1 = Q6_Vub_vmax_VubVub(sp[1], sp[5]);
                const HVX_Vector a2 = Q6_Vub_vmax_VubVub(sp[2], sp[6]);
                const HVX_Vector a3 = Q6_Vub_vmax_VubVub(sp[3], sp[7]);
                HVX_Vector ma = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(a0,a1),Q6_Vub_vmax_VubVub(a2,a3));
                HVX_Vector mb = Q6_V_vzero();
                if (u1 < lt_img) {
                    const HVX_Vector b0 = Q6_Vub_vmax_VubVub(sp[8], sp[12]);
                    const HVX_Vector b1 = Q6_Vub_vmax_VubVub(sp[9], sp[13]);
                    const HVX_Vector b2 = Q6_Vub_vmax_VubVub(sp[10],sp[14]);
                    const HVX_Vector b3 = Q6_Vub_vmax_VubVub(sp[11],sp[15]);
                    mb = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(b0,b1),Q6_Vub_vmax_VubVub(b2,b3));
                }
                m0 = Q6_Vub_vmax_VubVub(m0, ma);
                m1 = Q6_Vub_vmax_VubVub(m1, mb);
                if (use_skip) {
                    ma = Q6_Vub_vmax_VubVub(ma,Q6_V_vror_VR(ma,2));
                    mb = Q6_Vub_vmax_VubVub(mb,Q6_V_vror_VR(mb,2));
                    t_max32[i] = Q6_Vh_vshuffe_VhVh(mb,ma);
                }
            }
        }
    } else {
        const uint32_t n_sg = (lk_img + (HF_V9S_SG - 1u)) >> 2;
        for (uint32_t sg = 0u; sg < n_sg; ++sg) {
            const uint32_t t_base  = sg * HF_V9S_SG;
            const uint32_t g_cnt   = HF_MIN(HF_V9S_SG, lk_img - t_base);
            const uint32_t v_total = HF_MIN(g_cnt * 16u, nv_img - t_base * 16u);
            const HVX_Vector *__restrict__ sc_sg = (const HVX_Vector *)(s_img + (size_t)sg * 16384u);
            for (uint32_t k = 0u; k < g_cnt; ++k) {
                const uint32_t v0 = k * 16u, v1 = HF_MIN(v0 + 16u, v_total);
                HVX_Vector t0, t1, t2, t3;
                if (__builtin_expect((v1 - v0) == 16u, 1)) {
                    const HVX_Vector *__restrict__ sp = sc_sg + v0;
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
                    t_max32[t_base + k] = Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(t0, t1), Q6_Vub_vmax_VubVub(t2, t3));
                }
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
        HVX_Vector *__restrict__ stxt = (HVX_Vector *)blk;
        HVX_Vector vmax_hf = Q6_Vh_vsplat_R((int32_t)0xFBFFu);
        HVX_Vector mx1=vmax_hf,mx2=mx1,mx3=mx1;
        for (uint32_t r=0; r<ntxt_vecs; r+=4) {
            vmax_hf=Q6_Vhf_vmax_VhfVhf(vmax_hf,stxt[r]);
            mx1=Q6_Vhf_vmax_VhfVhf(mx1,stxt[r+1]);
            mx2=Q6_Vhf_vmax_VhfVhf(mx2,stxt[r+2]);
            mx3=Q6_Vhf_vmax_VhfVhf(mx3,stxt[r+3]);
        }
        vmax_hf=Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(vmax_hf,mx1),Q6_Vhf_vmax_VhfVhf(mx2,mx3));
        const HVX_VectorPair mp  = hf_hmx_f16_to_f32pair(vmax_hf);
        const HVX_Vector m_txt_f = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(mp), Q6_V_hi_W(mp));

        const HVX_Vector x2    = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(m_txt_f, m_txt_f), hf_vsplat_f32(47.0f));
        const HVX_Vector xi    = Q6_Vw_equals_Vsf(x2);
        const HVX_VectorPred q_lt = Q6_Q_vcmp_gt_VsfVsf(x2, Q6_Vsf_equals_Vw(xi));
        const HVX_Vector mtc   = Q6_Vw_vadd_VwVw(xi, Q6_V_vand_QR(q_lt, 1));
        const HVX_Vector mtc_b = Q6_Vw_vsub_VwVw(mtc, Q6_V_vsplat_R(2 * HF_V9S_BOOST_OCT));

        const HVX_Vector mi32 = Q6_V_vand_VV(m_img, Q6_V_vsplat_R(0xFF));
        const HVX_Vector M32  = Q6_Vw_vmax_VwVw(mi32, mtc_b);

        const HVX_VectorPred q_bad = Q6_Q_or_QQ(
            Q6_Q_or_QQ(Q6_Q_vcmp_gt_VwVw(mi32, Q6_V_vsplat_R(254)), Q6_Q_vcmp_gt_VwVw(M32, Q6_V_vsplat_R(254))),
            Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(20), M32));
        bad = hf_v9s_hor_any_u32(Q6_V_vand_QR(q_bad, -1)) != 0u;

        const HVX_Vector mc  = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(M32, Q6_V_vzero()), Q6_V_vsplat_R(255));
        const HVX_Vector m2b = Q6_V_vor_VV(mc, Q6_Vw_vasl_VwR(mc, 8));
        m_use = Q6_V_vor_VV(m2b, Q6_Vw_vasl_VwR(m2b, 16));

        const HVX_Vector s_add = Q6_Vsf_vsub_VsfVsf(
            hf_vsplat_f32(23.5f),
            Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(M32), hf_vsplat_f32(0.5f)));
        const HVX_Vector v_max_e = hf_vsplat_f32((float)HF_V9S_BOOST_OCT);
        const HVX_Vector v_cut   = hf_vsplat_f32(-24.0f);

        const HVX_Vector live=Q6_V_vand_QR(
            Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_vadd_VsfVsf(m_txt_f,s_add),v_cut),-1);
        if (use_skip && hf_v9s_hor_any_u32(live)==0u) {
            nz_mask[0]=0ULL;
        } else {
            for (uint32_t r = 0u; r < ntxt_vecs; ++r) {
                const HVX_VectorPair sf = hf_hmx_f16_to_f32pair(stxt[r]);
                const HVX_Vector elo = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sf), s_add), v_max_e);
                const HVX_Vector ehi = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(sf), s_add), v_max_e);
                HVX_Vector plo, phi;
                hf_v9s_exp2_clamped_f32_x2(elo, ehi, v_cut, &plo, &phi);
                stxt[r] = hf_v9s_narrow_hi_lo(phi, plo);
                tot = Q6_Vsf_vadd_VsfVsf(tot, Q6_Vsf_vadd_VsfVsf(plo, phi));
            }
        }
    } else {
        const HVX_Vector mi32 = Q6_V_vand_VV(m_img, Q6_V_vsplat_R(0xFF));
        const HVX_VectorPred q_bad = Q6_Q_or_QQ(
            Q6_Q_vcmp_gt_VwVw(mi32, Q6_V_vsplat_R(254)),
            Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(20), mi32));
        bad = hf_v9s_hor_any_u32(Q6_V_vand_QR(q_bad, -1)) != 0u;
    }

    state[0] = m_use;
    state[1] = tot;
    int32_t thr_off;
    if (c->use_sparse_e2e) {

        thr_off = (c->v_head_max[hb] > 32.0f) ? 29 : c->pv_thr_normal;
    } else {
        thr_off = ((c->v9s_flags & HF_V9S_F_THR_12OCT) != 0u) ? 24 : 29;
    }
    hf_v9s_softmax_pass2_all_sgs(s_img, blk + (size_t)ntxt_t * 2048u, t_max32, norm, nz_mask,
                                 state, qk_m64, lk_img, lt_img, nv_img, ntxt_t, thr_off, use_skip, use_sparse);
    return bad;
}

__attribute__((noinline)) static void hf_v9s_finish_col_f16(hf_v9s_ctx_t *c, uint32_t h, uint32_t col,
                                                            const uint8_t *__restrict__ ob,
                                                            HVX_Vector *__restrict__ tmp) {
    const uint32_t so = c->o_row ? (2u * c->o_row) : 2u;
    const size_t base = c->o_row ? ((size_t)col * 32u * c->o_row + h) : ((size_t)h * c->L_q + col * 32u);
    HVX_Vector *__restrict__ out  = (HVX_Vector *)(c->o + base * 256u);
    HVX_Vector *__restrict__ lo64 = tmp + 32;

    hf_v9s_transpose_w((const HVX_Vector *)ob, 1u, lo64, 1u, tmp);

    const HVX_Vector *__restrict__ in1 = (const HVX_Vector *)(ob + 4096u);
    for (uint32_t j = 0u; j < 8u; ++j) {
        const HVX_VectorPair a  = Q6_W_vshuff_VVR(in1[j + 16u], in1[j], -4);
        const HVX_VectorPair b  = Q6_W_vshuff_VVR(in1[j + 24u], in1[j + 8u], -4);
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
        const HVX_Vector *__restrict__ l = lo64 + j * 8u;
        HVX_Vector *__restrict__ d = out + (size_t)j * 8u * so;
        d[0u * so + 0u] = l[0]; d[0u * so + 1u] = Q6_V_lo_W(r0);
        d[1u * so + 0u] = l[1]; d[1u * so + 1u] = Q6_V_hi_W(r0);
        d[2u * so + 0u] = l[2]; d[2u * so + 1u] = Q6_V_lo_W(r1);
        d[3u * so + 0u] = l[3]; d[3u * so + 1u] = Q6_V_hi_W(r1);
        d[4u * so + 0u] = l[4]; d[4u * so + 1u] = Q6_V_lo_W(r2);
        d[5u * so + 0u] = l[5]; d[5u * so + 1u] = Q6_V_hi_W(r2);
        d[6u * so + 0u] = l[6]; d[6u * so + 1u] = Q6_V_lo_W(r3);
        d[7u * so + 0u] = l[7]; d[7u * so + 1u] = Q6_V_hi_W(r3);
    }
}

static inline void hf_v9s_hmx_pv_col_f16(hf_v9s_ctx_t *c, const uint8_t *v, const uint8_t *p,
                                         const uint8_t *norm, const uint64_t *nz_mask, uint8_t *o) {
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)norm) : "memory");
    const bool use_skip = ((c->v9s_flags & HF_V9S_F_NO_ZERO_SKIP) == 0u);
    const size_t dim_stride = (size_t)c->lt_k * 2048u;

    if (!use_skip) {
        c->pv_total_tiles += (uint64_t)c->lt_k;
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
    c->pv_total_tiles   += (uint64_t)c->lt_k;
    c->pv_skipped_tiles += (uint64_t)(c->lt_k - active_tiles);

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

static inline void hf_v9s_hmx_qk_col_sparse(hf_v9s_ctx_t *c, uint32_t hb, const uint8_t *k_img,
                                            const uint8_t *q_i8, const uint8_t *sw, uint8_t *s_blk,
                                            const uint64_t *qk64_mask) {
    const uint32_t nruns  = c->nkc[hb];
    const uint32_t *kc    = c->kc[hb];
    uint8_t *s_img        = s_blk + c->s_img_off;
    const uint32_t lk     = c->lk_img;
    const uint32_t lt_img = c->lt_img;
    uint32_t act_run_par  = 0u;
    uint32_t kept_32t     = 0u;

    for (uint32_t j = 0u; j < nruns; ++j) {
        const uint32_t i0 = kc[j], i1 = kc[j + 1u];
        if (i0 >= i1) continue;
        uint64_t m0 = 0ULL, m1 = 0ULL;
        if (i0 < 64u) {
            const uint32_t e0   = (i1 < 64u) ? i1 : 64u;
            const uint32_t len0 = e0 - i0;
            const uint64_t sp0  = (len0 >= 64u) ? ~0ULL : (((1ULL << len0) - 1ULL) << i0);
            m0 = qk64_mask[0] & sp0;
        }
        if (i1 > 64u) {
            const uint32_t s1   = (i0 > 64u) ? (i0 - 64u) : 0u;
            const uint32_t len1 = (i1 - 64u) - s1;
            const uint64_t sp1  = (len1 >= 64u) ? ~0ULL : (((1ULL << len1) - 1ULL) << s1);
            m1 = qk64_mask[1] & sp1;
        }
        if ((m0 | m1) == 0ULL) continue;

        const uint32_t b_lo  = act_run_par ? 2u : 0u;
        const uint32_t c_ret = act_run_par ? 0xA001u : 0x8001u;
        const uint32_t c_clr = act_run_par ? 0xB002u : 0x9002u;
        act_run_par ^= 1u;
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(sw + (size_t)j * 512u) | b_lo) : "memory");
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(sw + (size_t)j * 512u + 256u) | (b_lo + 1u)) : "memory");

        uint32_t step = 0u;
        uint8_t *prev_sc = NULL, *prev_sf = NULL;
        for (uint32_t w = 0u; w < 2u; ++w) {
            uint64_t mask = (w == 0u) ? m0 : m1;
            const uint32_t base = w << 6;
            while (mask != 0ULL) {
                const uint32_t i = base + (uint32_t)__builtin_ctzll(mask);
                mask &= mask - 1ULL;
                const uint32_t sg = i >> 2, kk = i & 3u, g_cnt = HF_MIN(HF_V9S_SG, lk - (sg << 2));
                uint8_t *s_sg = s_img + (size_t)sg * 16384u;
                uint8_t *s_c  = s_sg + (size_t)kk * 2048u;
                uint8_t *s_f  = s_sg + (size_t)(g_cnt + kk) * 2048u;
                asm volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n"
                             :: "r"(k_img + (size_t)i * 8192u), "r"(8191u), "r"(q_i8), "r"(4095u) : "memory");
                asm volatile("mxswapacc\n" ::: "memory");
                if (step > 0u) {
                    asm volatile("cvt.ub = acc(%0)\n" :: "r"(c_ret) : "memory");
                    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_sc), "r"(0u) : "memory");
                    asm volatile("cvt.ub = acc(%0)\n" :: "r"(c_clr) : "memory");
                    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_sf), "r"(0u) : "memory");
                    asm volatile("mxswapacc\n" ::: "memory");
                }
                prev_sc = s_c; prev_sf = s_f;
                kept_32t += ((2u * i + 1u) < lt_img) ? 2u : 1u;
                ++step;
            }
        }
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("cvt.ub = acc(%0)\n" :: "r"(c_ret) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_sc), "r"(0u) : "memory");
        asm volatile("cvt.ub = acc(%0)\n" :: "r"(c_clr) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_sf), "r"(0u) : "memory");
    }
    c->qk_total_tiles += (uint64_t)lt_img;
    c->qk_kept_tiles  += (uint64_t)kept_32t;
}

static inline void hf_v9s_hmx_qk_col_dense(hf_v9s_ctx_t *c, uint32_t hb, const uint8_t *k_img,
                                           const uint8_t *q_i8, const uint8_t *sw, uint8_t *s_blk) {
    const uint32_t nruns = c->nkc[hb];
    const uint32_t *kc   = c->kc[hb];
    uint8_t *s_img       = s_blk + c->s_img_off;
    const uint32_t lk    = c->lk_img;

    for (uint32_t j = 0u; j < nruns; ++j) {
        const uint32_t b_lo  = (j & 1u) ? 2u : 0u;
        const uint32_t c_ret = (j & 1u) ? 0xA001u : 0x8001u;
        const uint32_t c_clr = (j & 1u) ? 0xB002u : 0x9002u;
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(sw + (size_t)j * 512u) | b_lo) : "memory");
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(sw + (size_t)j * 512u + 256u) | (b_lo + 1u)) : "memory");
        const uint32_t i0 = kc[j], i1 = kc[j + 1u];
        if (i0 >= i1) continue;
        uint8_t *prev_sc = NULL, *prev_sf = NULL;
        for (uint32_t i = i0; i < i1; ++i) {
            const uint32_t sg = i >> 2, kk = i & 3u, g_cnt = HF_MIN(HF_V9S_SG, lk - (sg << 2));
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
            prev_sc = s_c; prev_sf = s_f;
        }
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("cvt.ub = acc(%0)\n" :: "r"(c_ret) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_sc), "r"(0u) : "memory");
        asm volatile("cvt.ub = acc(%0)\n" :: "r"(c_clr) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_sf), "r"(0u) : "memory");
    }
    c->qk_total_tiles += (uint64_t)c->lt_img;
    c->qk_kept_tiles  += (uint64_t)c->lt_img;
}

static inline void hf_v9s_hvx_round_work(hf_v9s_ctx_t *c, const hf_v9s_round_t *r,
                                         uint32_t ith, uint32_t nth) {
    if (c->krs_active.count > 0u) {
        hf_v9s_rescale_k_tiles_inline(&c->krs_active, ith, nth);
    }

    const uint32_t f0   = hf_v9s_div_mul31(ith * c->br, c->rcp_nth);
    const uint32_t f1   = hf_v9s_div_mul31((ith + 1u) * c->br, c->rcp_nth);
    const uint32_t lt_q = c->lt_q;
    const bool p0       = (c->do_prof && ith == 0u);
    HVX_Vector *th_tmp  = c->tmp + ith * HF_V9S_TMP_VECS;
    uint64_t t;

    if (r->fin >= 0 && f0 < f1) {
        t = p0 ? hf_v9s_pcycles() : 0ULL;
        const uint32_t fb = (uint32_t)r->fin & 1u;
        uint32_t g = (uint32_t)r->fin * c->br + f0;
        if (g < c->N) {
            uint32_t h = hf_v9s_div_mul31(g, c->rcp_ltq), col = g - h * lt_q;
            for (uint32_t i = f0; i < f1 && g < c->N; ++i, ++g) {
                hf_v9s_finish_col_f16(c, h, col, c->ob[fb] + (size_t)i * c->col_o, th_tmp);
                if (++col == lt_q) { col = 0u; ++h; }
            }
        }
        if (p0) c->prof.hvx_fin_cyc += hf_v9s_pcycles() - t;
    }
    if (r->soft >= 0 && f0 < f1) {
        t = p0 ? hf_v9s_pcycles() : 0ULL;
        const uint32_t sb = (uint32_t)r->soft & 1u;
        const uint32_t s4 = (uint32_t)r->soft & 3u;
        uint32_t g = (uint32_t)r->soft * c->br + f0;
        if (g < c->N) {
            uint32_t h = hf_v9s_div_mul31(g, c->rcp_ltq), col = g - h * lt_q;
            for (uint32_t i = f0; i < f1 && g < c->N; ++i, ++g) {
                const bool is_bad = hf_v9s_softmax_col_f16(
                    c, h & 1u,
                    c->sp[sb] + (size_t)i * c->col_s,
                    (HVX_Vector *)(c->nw[sb] + (size_t)i * HF_V9S_COL_N_F16),
                    c->nz_mask[sb][i], c->qk64_mask[s4][i], th_tmp);
                if (is_bad) c->bad[h] = 1u;
                if (++col == lt_q) { col = 0u; ++h; }
            }
        }
        if (p0) c->prof.softmax_hvx_cy += hf_v9s_pcycles() - t;
    }
    if (r->kmh >= 0) hf_v9s_kv_mean_part(c, (uint32_t)r->kmh, ith);
    if (r->ktxth >= 0) hf_v9s_pack_k_txt(c, (uint32_t)r->ktxth, ith, nth);
    if (r->kah >= 0 && r->kt0 < r->kt1) {
        hf_v9s_k_pack_tiles(c, (uint32_t)r->kah, (uint32_t)r->kt0, (uint32_t)r->kt1, ith);
    }
    if (r->vh >= 0 && r->vt0 < r->vt1) {
        hf_v9s_pack_v_f16(c, (uint32_t)r->vh, (uint32_t)r->vt0, (uint32_t)r->vt1, r->v_is_first != 0, ith);
    }
    if (r->packq >= 0 && f0 < f1) {
        const uint32_t b  = (uint32_t)r->packq & 1u;
        const uint32_t s4 = (uint32_t)r->packq & 3u;
        uint32_t g = (uint32_t)r->packq * c->br + f0;
        if (g < c->N) {
            uint32_t h = hf_v9s_div_mul31(g, c->rcp_ltq), col = g - h * lt_q;
            for (uint32_t i = f0; i < f1 && g < c->N; ++i, ++g) {
                hf_v9s_pack_q_col(c, h, col, ith,
                                  c->qw[b] + (size_t)i * HF_V9S_COL_Q,
                                  c->exact_txt ? (c->qtw[b] + (size_t)i * HF_V9S_COL_QT) : NULL,
                                  c->sw[b] + (size_t)i * c->col_w,
                                  c->qk64_mask[s4][i], th_tmp);
                if (++col == lt_q) { col = 0u; ++h; }
            }
        }
    }
}

static inline void hf_v9s_hmx_round_work(hf_v9s_ctx_t *c, const hf_v9s_round_t *r) {
    if (r->pv < 0 && r->qk < 0) return;
    const uint32_t lt_q   = c->lt_q;
    const uint32_t ntxt_t = c->exact_txt >> 5;

    if (r->pv >= 0) {
        uint64_t tp0 = c->do_prof ? hf_v9s_pcycles() : 0ULL;
        const uint32_t b      = (uint32_t)r->pv & 1u;
        const uint32_t g_base = (uint32_t)r->pv * c->br;
        if (g_base < c->N) {
            asm volatile("mxclracc.hf\n" ::: "memory");
            asm volatile("mxswapacc.hf\n" ::: "memory");
            asm volatile("mxclracc.hf\n" ::: "memory");
            uint32_t g = g_base, h = hf_v9s_div_mul31(g, c->rcp_ltq), col = g - h * lt_q;
            for (uint32_t i = 0u; i < c->br && g < c->N; ++i, ++g) {
                hf_v9s_hmx_pv_col_f16(c, c->vb[h & 1u], c->sp[b] + (size_t)i * c->col_s,
                                      c->nw[b] + (size_t)i * HF_V9S_COL_N_F16, c->nz_mask[b][i],
                                      c->ob[b] + (size_t)i * c->col_o);
                if (++col == lt_q) { col = 0u; ++h; }
            }
        }
        if (c->do_prof) c->prof.pv_hmx_cy += hf_v9s_pcycles() - tp0;
    }

    if (r->qk >= 0) {
        const uint32_t b      = (uint32_t)r->qk & 1u;
        const uint32_t s4     = (uint32_t)r->qk & 3u;
        const uint32_t g_base = (uint32_t)r->qk * c->br;
        if (g_base < c->N) {
            if (ntxt_t > 0u) {
                uint64_t t0 = c->do_prof ? hf_v9s_pcycles() : 0ULL;
                asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)c->unit_f16) : "memory");
                asm volatile("mxclracc.hf\n" ::: "memory");
                asm volatile("mxswapacc.hf\n" ::: "memory");
                asm volatile("mxclracc.hf\n" ::: "memory");
                uint32_t g = g_base, h = hf_v9s_div_mul31(g, c->rcp_ltq), col = g - h * lt_q;
                uint8_t *prev_dst = NULL;
                for (uint32_t i = 0u; i < c->br && g < c->N; ++i, ++g) {
                    const uint8_t *kt_txt = c->kt_txt[h & 1u];
                    const uint8_t *q_f16  = c->qtw[b] + (size_t)i * HF_V9S_COL_QT;
                    uint8_t       *s_blk  = c->sp[b]  + (size_t)i * c->col_s;
                    for (uint32_t tt = 0u; tt < ntxt_t; ++tt) {
                        const uint8_t *ap = kt_txt + (size_t)tt * HF_V9S_KT_BYTES;
                        const uint8_t *wp = q_f16;
                        for (uint32_t rem = 4u; rem > 0u;) {
                            const uint32_t n = hf_hmx_safe_chunk(ap, 2048u, wp, 2048u, rem);
                            asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                                         :: "r"(2048u * n - 1u), "r"(ap), "r"(wp) : "memory");
                            ap += (size_t)n * 2048u; wp += (size_t)n * 2048u; rem -= n;
                        }
                        asm volatile("mxswapacc.hf\n" ::: "memory");
                        if (prev_dst != NULL) {
                            asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
                            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_dst), "r"(0u) : "memory");
                            asm volatile("mxswapacc.hf\n" ::: "memory");
                        }
                        prev_dst = s_blk + (size_t)tt * 2048u;
                    }
                    if (++col == lt_q) { col = 0u; ++h; }
                }
                if (prev_dst != NULL) {
                    asm volatile("mxswapacc.hf\n" ::: "memory");
                    asm volatile("cvt.hf = acc(%0)\n" :: "r"(2u) : "memory");
                    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_dst), "r"(0u) : "memory");
                }
                if (c->do_prof) c->prof.hmx_qk_txt_cyc += hf_v9s_pcycles() - t0;
            }
            {
                uint64_t t1 = c->do_prof ? hf_v9s_pcycles() : 0ULL;
                asm volatile("mxclracc\n" ::: "memory");
                asm volatile("mxswapacc\n" ::: "memory");
                asm volatile("mxclracc\n" ::: "memory");
                uint32_t g = g_base, h = hf_v9s_div_mul31(g, c->rcp_ltq), col = g - h * lt_q;
                for (uint32_t i = 0u; i < c->br && g < c->N; ++i, ++g) {
                    const uint32_t hb = h & 1u;
                    if (c->use_sparse_e2e && !hf_v9s_all_keys(c,c->qk64_mask[s4][i])) {
                        hf_v9s_hmx_qk_col_sparse(c, hb, c->kb[hb], c->qw[b] + (size_t)i * HF_V9S_COL_Q,
                                                 c->sw[b] + (size_t)i * c->col_w, c->sp[b] + (size_t)i * c->col_s,
                                                 c->qk64_mask[s4][i]);
                    } else {
                        hf_v9s_hmx_qk_col_dense(c, hb, c->kb[hb], c->qw[b] + (size_t)i * HF_V9S_COL_Q,
                                                c->sw[b] + (size_t)i * c->col_w, c->sp[b] + (size_t)i * c->col_s);
                    }
                    if (++col == lt_q) { col = 0u; ++h; }
                }
                if (c->do_prof) c->prof.qk_hmx_cy += hf_v9s_pcycles() - t1;
            }
        }
    }
}

__attribute__((noinline)) static void hf_v9s_end_of_round_scalar(hf_v9s_ctx_t *c, const hf_v9s_round_t *r) {
    c->krs_active.count = 0u;
    if (r->kmh >= 0) {
        hf_v9s_kv_mean_reduce_scalar(c, (uint32_t)r->kmh);
    }
    if (r->kfin_h >= 0) {
        hf_v9s_finalize_k_runs_scalar(c, (uint32_t)r->kfin_h);
        const uint32_t kc = c->krs_next.count;
        if (kc > 0u) {
            c->krs_active.kb_base = c->krs_next.kb_base;
            c->krs_active.count   = kc;
            for (uint32_t i = 0u; i < kc; ++i) {
                c->krs_active.tile_idx[i] = c->krs_next.tile_idx[i];
                c->krs_active.tile_q15[i] = c->krs_next.tile_q15[i];
            }
            c->krs_next.count = 0u;
        }
    }
    if (r->vfin_h >= 0 && c->use_sparse_e2e && !c->use_kv_nf4) {
        hf_v9s_v_max_reduce_scalar(c, (uint32_t)r->vfin_h);
    }
}

static inline void hf_v9s_barrier_sync(hf_v9s_ctx_t *c, const hf_v9s_round_t *r,
                                       uint32_t idx, uint32_t n_part, bool need_syncht) {
    if (need_syncht) hf_v9s_syncht();
    const uint32_t arrived = atomic_fetch_add_explicit(&c->bar_cnt, 1u, memory_order_acq_rel) + 1u;
    if (arrived == n_part) {
        if (__builtin_expect(r->kmh >= 0 || r->kfin_h >= 0 || r->vfin_h >= 0 || c->krs_active.count != 0u, 0)) {
            hf_v9s_end_of_round_scalar(c, r);
        }
        atomic_store_explicit(&c->bar_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&c->bar_gen, idx + 1u, memory_order_release);
    } else {
        while (atomic_load_explicit(&c->bar_gen, memory_order_acquire) <= idx) {
            asm volatile("pause(#16)\n" ::: "memory");
        }
    }
}

static void hf_v9s_persistent_hvx(uint32_t ith, uint32_t nth, void *arg) {
    hf_v9s_ctx_t *c = (hf_v9s_ctx_t *)arg;
    const uint32_t n_part   = nth + 1u;
    const uint32_t n_rounds = c->n_rounds;
    const bool p0 = (c->do_prof && ith == 0u);
    for (uint32_t idx = 0u; idx < n_rounds; ++idx) {
        const hf_v9s_round_t *rd = &hf_v9s_sched_buf[idx];
        const bool wrote_vtcm = (rd->soft >= 0 || rd->packq >= 0 || rd->kmh >= 0 ||
                                 rd->ktxth >= 0 || rd->kah >= 0 || rd->vh >= 0 ||
                                 c->krs_active.count != 0u);
        uint64_t th0 = p0 ? hf_v9s_pcycles() : 0ULL;
        hf_v9s_hvx_round_work(c, rd, ith, nth);
        if (p0) c->prof.hvx_wall_cyc += (hf_v9s_pcycles() - th0);
        hf_v9s_barrier_sync(c, rd, idx, n_part, wrote_vtcm);
    }
}

static void hf_v9s_persistent_hmx(void *arg) {
    hf_v9s_ctx_t *c = (hf_v9s_ctx_t *)arg;
    const uint32_t n_part   = c->env->n_hvx + 1u;
    const uint32_t n_rounds = c->n_rounds;
    for (uint32_t idx = 0u; idx < n_rounds; ++idx) {
        const hf_v9s_round_t *rd = &hf_v9s_sched_buf[idx];
        const bool wrote_vtcm = (rd->pv >= 0 || rd->qk >= 0);
        hf_v9s_hmx_round_work(c, rd);
        hf_v9s_barrier_sync(c, rd, idx, n_part, wrote_vtcm);
    }
}

static uint32_t hf_v9s_build_schedule(hf_v9s_ctx_t *c) {
    const int32_t  NS  = (int32_t)c->NS;
    const int32_t  nkr = (int32_t)c->nk_rounds;
    const uint32_t nth = c->env->n_hvx;
    const uint32_t ng_k = hf_v9s_div_mul31(c->lk_img + nth - 1u, c->rcp_nth);
    const uint32_t ng_v = hf_v9s_div_mul31(c->lt_k + nth - 1u, c->rcp_nth);

    uint32_t hm = 0u, hq = 0u, hv = 0u, count = 0u;

    for (int32_t r = -(nkr + 3); r < NS + 2; ++r) {
        if (count >= HF_V9S_MAX_ROUNDS) return 0u;
        hf_v9s_round_t *t = &hf_v9s_sched_buf[count++];
        t->fin = -1; t->soft = -1; t->packq = -1;
        t->pv  = -1; t->qk   = -1;
        t->kmh = -1; t->ktxth = -1; t->kah = -1;
        t->vh  = -1; t->kfin_h = -1; t->vfin_h = -1; t->v_is_first = 0;
        t->kt0 = 0u; t->kt1 = 0u;
        t->vt0 = 0u; t->vt1 = 0u;

        if (r - 2 >= 0 && r - 2 < NS) t->fin   = (int16_t)(r - 2);
        if (r     >= 0 && r     < NS) t->soft  = (int16_t)r;
        if (r + 2 >= 0 && r + 2 < NS) t->packq = (int16_t)(r + 2);
        if (r - 1 >= 0 && r - 1 < NS) t->pv    = (int16_t)(r - 1);
        if (r + 1 >= 0 && r + 1 < NS) t->qk    = (int16_t)(r + 1);

        while (hm < c->H && r > c->head_f[hm] - 3 - nkr) ++hm;
        for (uint32_t h = hm; h < c->H && h < hm + 2u; ++h) {
            if (r == c->head_f[h] - 3 - nkr) t->kmh = (int8_t)h;
        }

        while (hq < c->H && r > c->head_f[hq] - 3) ++hq;
        for (uint32_t h = hq; h < c->H && h < hq + 2u; ++h) {
            const int32_t j = r - (c->head_f[h] - 2 - nkr);
            if (j >= 0 && j < nkr) {
                const uint32_t uj  = (uint32_t)j;
                const uint32_t g0  = hf_v9s_div_mul31(uj * ng_k, c->rcp_nkr);
                const uint32_t g1  = hf_v9s_div_mul31((uj + 1u) * ng_k, c->rcp_nkr);
                const uint32_t kt0 = HF_MIN(g0 * nth, c->lk_img);
                const uint32_t kt1 = (uj + 1u == (uint32_t)nkr) ? c->lk_img : HF_MIN(g1 * nth, c->lk_img);
                t->kah = (int8_t)h; t->kt0 = (uint16_t)kt0; t->kt1 = (uint16_t)kt1;
                if (c->exact_txt > 0u && uj == 0u) t->ktxth = (int8_t)h;
                if (uj + 1u == (uint32_t)nkr)      t->kfin_h = (int8_t)h;
            }
        }

        while (hv < c->H && r > c->head_f[hv]) ++hv;
        if (hv < c->H) {
            const uint32_t h = hv;
            const int32_t  v_free = (h >= 2u) ? (c->head_e[h - 2u] + 2)
                                              : ((h == 1u) ? (c->head_f[0u] + 1) : -(nkr + 2));
            const int32_t  a_base = c->use_kv_nf4 ? HF_MAX(v_free, c->head_f[h] - 2 - nkr) : v_free;
            const int32_t  b_end  = (c->head_f[h] - 1 >= a_base) ? (c->head_f[h] - 1) : c->head_f[h];
            const int32_t  s      = c->head_f[h] - 2 - nkr;
            const int32_t  before = HF_MAX(s - a_base, 0);
            const bool     avoid  = (b_end >= c->head_f[h] - 2) && (c->head_f[h] - 2 >= a_base);
            const int32_t  after  = avoid ? (b_end - (c->head_f[h] - 2) + 1) : 0;
            const int32_t  n      = avoid ? (before + after) : (b_end - a_base + 1);
            const int32_t  i      = !avoid ? (r - a_base)
                                           : ((r < s) ? (r - a_base)
                                                      : ((r >= c->head_f[h] - 2 && r <= b_end)
                                                             ? (before + r - (c->head_f[h] - 2)) : -1));
            if (r >= a_base && r <= b_end && i >= 0 && n >= 1) {
                const uint32_t rcpn = hf_v9s_compute_rcp31((uint32_t)n);
                const uint32_t ui   = (uint32_t)i;
                const uint32_t g0   = hf_v9s_div_mul31(ui * ng_v, rcpn);
                const uint32_t g1   = hf_v9s_div_mul31((ui + 1u) * ng_v, rcpn);
                const uint32_t vt0  = HF_MIN(g0 * nth, c->lt_k);
                const uint32_t vt1  = (ui + 1u == (uint32_t)n) ? c->lt_k : HF_MIN(g1 * nth, c->lt_k);
                if (vt0 < vt1) {
                    t->vh         = (int8_t)h;
                    t->vt0        = (uint16_t)vt0;
                    t->vt1        = (uint16_t)vt1;
                    t->v_is_first = (ui == 0u) ? 1 : 0;
                }
                if (ui + 1u == (uint32_t)n) t->vfin_h = (int8_t)h;
            }
        }
    }
    return count;
}

typedef struct {
    hf_v9s_ctx_t *c;
    uint32_t      h, r_br, c0, cnt, prev_c0, prev_cnt;
    uint8_t      *unit_f16, *kt_all, *vt_all, *q_buf, *s_buf, *o_buf, *nw_buf;
    HVX_Vector   *tmp;
    float         sq, sk, sv, inv_sqsk, inv_sv;
    float         th_qmax[8], th_kmax[8], th_vmax[8];
} hf_v9s_hmx_redo_t;

static inline void hf_v9s_pow2_scale_and_inv(float mx, int32_t target_exp, float *out_s, float *out_inv) {
    if (mx < 1e-6f) { *out_s = 1.0f; *out_inv = 1.0f; return; }
    uint32_t u = hf_f32_bits(mx);
    int32_t sh = target_exp - ((int32_t)((u >> 23) & 0xFFu) - 127);
    if (sh < -14) sh = -14;
    if (sh > 12)  sh = 12;
    uint32_t su = (uint32_t)(sh + 127) << 23, iu = (uint32_t)(-sh + 127) << 23;
    memcpy(out_s, &su, 4u); memcpy(out_inv, &iu, 4u);
}

static void hf_v9s_redo_max_worker(uint32_t ith, uint32_t nth, void *arg) {
    (void)nth;
    hf_v9s_hmx_redo_t *rd = (hf_v9s_hmx_redo_t *)arg;
    const hf_v9s_ctx_t *c = rd->c;
    const HVX_Vector absm = Q6_Vh_vsplat_R(0x7FFF);
    const uint32_t h = rd->h, rcp_nth = c->rcp_nth;

    const uint32_t qa = hf_v9s_div_mul31(ith * c->L_q, rcp_nth);
    const uint32_t qb = hf_v9s_div_mul31((ith + 1u) * c->L_q, rcp_nth);
    HVX_Vector mq = Q6_V_vzero();
    for (uint32_t m = qa; m < qb; ++m) {
        const HVX_Vector *qr = (const HVX_Vector *)(c->q + ((size_t)h * c->L_q + m) * 256u);
        mq = Q6_Vuh_vmax_VuhVuh(mq, Q6_V_vand_VV(qr[0], absm));
        mq = Q6_Vuh_vmax_VuhVuh(mq, Q6_V_vand_VV(qr[1], absm));
    }
    rd->th_qmax[ith] = hf_v9s_hmax_abs_f16(mq);

    HVX_Vector mk = Q6_V_vzero(), mv = Q6_V_vzero();
    if (c->use_kv_nf4) {
        const uint8_t *kh = c->k + (size_t)h * c->k_nf4_stride;
        const uint8_t *vh = c->v + (size_t)h * c->v_nf4_stride;
        if (ith == 0u) {
            for (uint32_t m = 0u; m < c->exact_txt; ++m) {
                const HVX_Vector *kr = (const HVX_Vector *)(kh + (size_t)m * 256u);
                const HVX_Vector *vr = (const HVX_Vector *)(vh + (size_t)m * 256u);
                mk = Q6_Vuh_vmax_VuhVuh(mk, Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(kr[0], absm), Q6_V_vand_VV(kr[1], absm)));
                mv = Q6_Vuh_vmax_VuhVuh(mv, Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(vr[0], absm), Q6_V_vand_VV(vr[1], absm)));
            }
            const HVX_Vector *km = (const HVX_Vector *)(kh + (size_t)c->exact_txt * 256u);
            const HVX_Vector *vm = (const HVX_Vector *)(vh + (size_t)c->exact_txt * 256u);
            mk = Q6_Vuh_vmax_VuhVuh(mk, Q6_Vhf_vadd_VhfVhf(Q6_V_vand_VV(km[0], absm), Q6_V_vand_VV(km[2], absm)));
            mk = Q6_Vuh_vmax_VuhVuh(mk, Q6_Vhf_vadd_VhfVhf(Q6_V_vand_VV(km[1], absm), Q6_V_vand_VV(km[3], absm)));
            mv = Q6_Vuh_vmax_VuhVuh(mv, Q6_Vhf_vadd_VhfVhf(Q6_V_vand_VV(vm[0], absm), Q6_V_vand_VV(vm[2], absm)));
            mv = Q6_Vuh_vmax_VuhVuh(mv, Q6_Vhf_vadd_VhfVhf(Q6_V_vand_VV(vm[1], absm), Q6_V_vand_VV(vm[3], absm)));
        }
    } else {
        const uint32_t ka = hf_v9s_div_mul31(ith * c->L_k, rcp_nth);
        const uint32_t kb = hf_v9s_div_mul31((ith + 1u) * c->L_k, rcp_nth);
        for (uint32_t m = ka; m < kb; ++m) {
            const HVX_Vector *kr = (const HVX_Vector *)(c->k + ((size_t)h * c->L_k + m) * 256u);
            mk = Q6_Vuh_vmax_VuhVuh(mk, Q6_V_vand_VV(kr[0], absm));
            mk = Q6_Vuh_vmax_VuhVuh(mk, Q6_V_vand_VV(kr[1], absm));
        }
        if (c->prepacked_v) {
            const uint32_t tot_v = 4u * c->lt_k * 16u;
            const uint32_t va = hf_v9s_div_mul31(ith * tot_v, rcp_nth);
            const uint32_t vb = hf_v9s_div_mul31((ith + 1u) * tot_v, rcp_nth);
            const HVX_Vector *vp = (const HVX_Vector *)(c->v + (size_t)h * 4u * c->lt_k * 2048u);
            for (uint32_t i = va; i < vb; ++i) mv = Q6_Vuh_vmax_VuhVuh(mv, Q6_V_vand_VV(vp[i], absm));
        } else {
            for (uint32_t m = ka; m < kb; ++m) {
                const HVX_Vector *vr = (const HVX_Vector *)(c->v + ((size_t)h * c->L_k + m) * 256u);
                mv = Q6_Vuh_vmax_VuhVuh(mv, Q6_V_vand_VV(vr[0], absm));
                mv = Q6_Vuh_vmax_VuhVuh(mv, Q6_V_vand_VV(vr[1], absm));
            }
        }
    }
    rd->th_kmax[ith] = hf_v9s_hmax_abs_f16(mk);
    rd->th_vmax[ith] = hf_v9s_hmax_abs_f16(mv);
}

static void hf_v9s_redo_pack_kv_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v9s_hmx_redo_t *rd = (const hf_v9s_hmx_redo_t *)arg;
    const hf_v9s_ctx_t *c = rd->c;
    const uint32_t h = rd->h, ntxt_t = c->exact_txt >> 5;
    const HVX_Vector v_sk = hf_v9s_splat_f16(rd->sk);
    const HVX_Vector v_sv = hf_v9s_splat_f16(rd->sv);
    const uint32_t ta = hf_v9s_div_mul31(ith * c->lt_k, c->rcp_nth);
    const uint32_t tb = hf_v9s_div_mul31((ith + 1u) * c->lt_k, c->rcp_nth);
    HVX_Vector *tmp = rd->tmp + ith * HF_V9S_TMP_VECS;

    if (c->use_kv_nf4) {
        const uint32_t hb = h & 1u;
        const HVX_Vector ks0  = *(const HVX_Vector *)&c->knf4_s127_u16[hb][0];
        const HVX_Vector ks1  = *(const HVX_Vector *)&c->knf4_s127_u16[hb][64];
        const HVX_Vector kmu0 = *(const HVX_Vector *)&c->kmu_u16[hb][0];
        const HVX_Vector kmu1 = *(const HVX_Vector *)&c->kmu_u16[hb][64];
        const HVX_Vector vs0  = *(const HVX_Vector *)&c->vnf4_s127_u16[hb][0];
        const HVX_Vector vs1  = *(const HVX_Vector *)&c->vnf4_s127_u16[hb][64];
        const HVX_Vector vmu0 = *(const HVX_Vector *)&c->vmu_u16[hb][0];
        const HVX_Vector vmu1 = *(const HVX_Vector *)&c->vmu_u16[hb][64];
        const uint8_t *kh   = c->k + (size_t)h * c->k_nf4_stride;
        const uint8_t *kimg = kh + (size_t)c->exact_txt * 256u + HF_NF4_2L_KV_META_BYTES;
        const uint8_t *vh   = c->v + (size_t)h * c->v_nf4_stride;
        const uint8_t *vimg = vh + (size_t)c->exact_txt * 256u + HF_NF4_2L_KV_META_BYTES;
        HVX_Vector *qbuf = tmp + 32, *f0b = tmp + 64, *f1b = tmp + 96;
        for (uint32_t tt = ta; tt < tb; ++tt) {
            uint8_t *kdst = rd->kt_all + (size_t)tt * HF_V9S_KT_BYTES;
            if (tt < ntxt_t) {
                const uint8_t *tbase = kh + (size_t)tt * 8192u;
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const HVX_Vector *re = (const HVX_Vector *)(tbase + (size_t)(2u * r) * 256u);
                    const HVX_Vector *ro = (const HVX_Vector *)(tbase + (size_t)(2u * r + 1u) * 256u);
                    const HVX_VectorPair p0 = Q6_W_vshuff_VVR(Q6_Vhf_vmpy_VhfVhf(ro[0], v_sk), Q6_Vhf_vmpy_VhfVhf(re[0], v_sk), -2);
                    const HVX_VectorPair p1 = Q6_W_vshuff_VVR(Q6_Vhf_vmpy_VhfVhf(ro[1], v_sk), Q6_Vhf_vmpy_VhfVhf(re[1], v_sk), -2);
                    ((HVX_Vector *)(kdst + 0u * 2048u))[r] = Q6_V_lo_W(p0); ((HVX_Vector *)(kdst + 1u * 2048u))[r] = Q6_V_hi_W(p0);
                    ((HVX_Vector *)(kdst + 2u * 2048u))[r] = Q6_V_lo_W(p1); ((HVX_Vector *)(kdst + 3u * 2048u))[r] = Q6_V_hi_W(p1);
                }
                const HVX_Vector *vin = (const HVX_Vector *)(vh + (size_t)tt * 8192u);
                for (uint32_t f = 0u; f < 2u; ++f) {
                    hf_v9s_transpose_w(vin + f, 2u, f0b, 1u, tmp);
                    HVX_Vector *d0 = (HVX_Vector *)(rd->vt_all + ((size_t)(2u * f) * c->lt_k + tt) * 2048u);
                    HVX_Vector *d1 = (HVX_Vector *)(rd->vt_all + ((size_t)(2u * f + 1u) * c->lt_k + tt) * 2048u);
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        d0[i] = Q6_Vhf_vmpy_VhfVhf(f0b[i], v_sv);
                        d1[i] = Q6_Vhf_vmpy_VhfVhf(f0b[16u + i], v_sv);
                    }
                }
            } else {
                const uint32_t kt = tt - ntxt_t;
                hf_v9s_nf4_decode_tile_i8(kimg + (size_t)kt * HF_NF4_2L_KV_TILE_BYTES, qbuf);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    HVX_Vector e0, e1, o0, o1;
                    hf_v9s_nf4_i8_to_f16_pair(qbuf[2u * r],      ks0, ks1, &e0, &e1);
                    hf_v9s_nf4_i8_to_f16_pair(qbuf[2u * r + 1u], ks0, ks1, &o0, &o1);
                    e0 = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vadd_VhfVhf(e0, kmu0), v_sk);
                    o0 = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vadd_VhfVhf(o0, kmu0), v_sk);
                    e1 = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vadd_VhfVhf(e1, kmu1), v_sk);
                    o1 = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vadd_VhfVhf(o1, kmu1), v_sk);
                    const HVX_VectorPair p0 = Q6_W_vshuff_VVR(o0, e0, -2);
                    const HVX_VectorPair p1 = Q6_W_vshuff_VVR(o1, e1, -2);
                    ((HVX_Vector *)(kdst + 0u * 2048u))[r] = Q6_V_lo_W(p0); ((HVX_Vector *)(kdst + 1u * 2048u))[r] = Q6_V_hi_W(p0);
                    ((HVX_Vector *)(kdst + 2u * 2048u))[r] = Q6_V_lo_W(p1); ((HVX_Vector *)(kdst + 3u * 2048u))[r] = Q6_V_hi_W(p1);
                }
                hf_v9s_nf4_decode_tile_i8(vimg + (size_t)kt * HF_NF4_2L_KV_TILE_BYTES, qbuf);
                for (uint32_t k = 0u; k < 32u; ++k) {
                    HVX_Vector v0, v1;
                    hf_v9s_nf4_i8_to_f16_pair(qbuf[k], vs0, vs1, &v0, &v1);
                    f0b[k] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vadd_VhfVhf(v0, vmu0), v_sv);
                    f1b[k] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vadd_VhfVhf(v1, vmu1), v_sv);
                }
                hf_v9s_transpose_w_split16(f0b, 1u,
                                           (HVX_Vector *)(rd->vt_all + ((size_t)0u * c->lt_k + tt) * 2048u),
                                           (HVX_Vector *)(rd->vt_all + ((size_t)1u * c->lt_k + tt) * 2048u), tmp);
                hf_v9s_transpose_w_split16(f1b, 1u,
                                           (HVX_Vector *)(rd->vt_all + ((size_t)2u * c->lt_k + tt) * 2048u),
                                           (HVX_Vector *)(rd->vt_all + ((size_t)3u * c->lt_k + tt) * 2048u), tmp);
            }
        }
        return;
    }

    const uint8_t *kbase = c->k + (size_t)h * c->L_k * 256u;
    const uint32_t total_r = c->lt_k * 16u;
    for (uint32_t idx = ith; idx < total_r; idx += nth) {
        const uint32_t tt = idx >> 4, r = idx & 15u;
        const uint8_t *tbase = kbase + (size_t)tt * 32u * 256u;
        uint8_t *tdst = rd->kt_all + (size_t)tt * HF_V9S_KT_BYTES;
        const HVX_Vector *re = (const HVX_Vector *)(tbase + (size_t)(2u * r) * 256u);
        const HVX_Vector *ro = (const HVX_Vector *)(tbase + (size_t)(2u * r + 1u) * 256u);
        const HVX_VectorPair p0 = Q6_W_vshuff_VVR(Q6_Vhf_vmpy_VhfVhf(ro[0], v_sk), Q6_Vhf_vmpy_VhfVhf(re[0], v_sk), -2);
        const HVX_VectorPair p1 = Q6_W_vshuff_VVR(Q6_Vhf_vmpy_VhfVhf(ro[1], v_sk), Q6_Vhf_vmpy_VhfVhf(re[1], v_sk), -2);
        ((HVX_Vector *)(tdst + 0u * 2048u))[r] = Q6_V_lo_W(p0); ((HVX_Vector *)(tdst + 1u * 2048u))[r] = Q6_V_hi_W(p0);
        ((HVX_Vector *)(tdst + 2u * 2048u))[r] = Q6_V_lo_W(p1); ((HVX_Vector *)(tdst + 3u * 2048u))[r] = Q6_V_hi_W(p1);
    }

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
        HVX_Vector *buf = tmp + 32;
        for (uint32_t t = ta; t < tb; ++t) {
            const HVX_Vector *in = (const HVX_Vector *)(c->v + ((size_t)h * c->L_k + t * 32u) * 256u);
            for (uint32_t f = 0u; f < 2u; ++f) {
                hf_v9s_transpose_w(in + f, 2u, buf, 1u, tmp);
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

static void hf_v9s_redo_pack_q_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v9s_hmx_redo_t *rd = (const hf_v9s_hmx_redo_t *)arg;
    const hf_v9s_ctx_t *c = rd->c;
    const HVX_Vector v_sq = hf_v9s_splat_f16(rd->sq);
    HVX_Vector *tmp = rd->tmp + ith * HF_V9S_TMP_VECS, *x = tmp + 32;
    for (uint32_t i = ith; i < rd->cnt; i += nth) {
        const uint32_t col = rd->c0 + i;
        const HVX_Vector *in = (const HVX_Vector *)(c->q + ((size_t)rd->h * c->L_q + col * 32u) * 256u);
        hf_v9s_transpose_w(in, 2u, x, 1u, tmp);
        hf_v9s_transpose_w(in + 1, 2u, x + 32, 1u, tmp);
        HVX_Vector *qd = (HVX_Vector *)(rd->q_buf + (size_t)i * HF_V9S_COL_QT);
        for (uint32_t j = 0u; j < 64u; ++j) qd[j] = Q6_Vhf_vmpy_VhfVhf(x[j], v_sq);
    }
}

static void hf_v9s_redo_hmx_qk(void *arg) {
    const hf_v9s_hmx_redo_t *rd = (const hf_v9s_hmx_redo_t *)arg;
    const hf_v9s_ctx_t *c = rd->c;
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)rd->unit_f16) : "memory");
    asm volatile("mxclracc.hf\n" ::: "memory");
    asm volatile("mxswapacc.hf\n" ::: "memory");
    asm volatile("mxclracc.hf\n" ::: "memory");
    for (uint32_t i = 0u; i < rd->cnt; ++i) {
        const uint8_t *q_f16 = rd->q_buf + (size_t)i * HF_V9S_COL_QT;
        uint8_t       *s_blk = rd->s_buf + (size_t)i * c->lt_k * 2048u;
        for (uint32_t tt = 0u; tt < c->lt_k; ++tt) {
            const uint8_t *ap = rd->kt_all + (size_t)tt * HF_V9S_KT_BYTES, *wp = q_f16;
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

static void hf_v9s_redo_soft_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v9s_hmx_redo_t *rd = (const hf_v9s_hmx_redo_t *)arg;
    const hf_v9s_ctx_t *c = rd->c;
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
            HVX_Vector plo, phi;
            hf_v9s_exp2_clamped_f32_x2(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sf), v_inv_sqsk), vmax),
                                       Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sf), v_inv_sqsk), vmax),
                                       v_lo, &plo, &phi);
            sc[r] = hf_v9s_narrow_hi_lo(phi, plo);
            tot = Q6_Vsf_vadd_VsfVsf(tot, Q6_Vsf_vadd_VsfVsf(plo, phi));
        }
        tot = Q6_Vsf_vmax_VsfVsf(tot, hf_vsplat_f32(1e-30f));
        HVX_Vector *nw = (HVX_Vector *)(rd->nw_buf + (size_t)i * HF_V9S_COL_N_F16);
        nw[0] = hf_v9s_narrow_hi_lo(Q6_V_vzero(), hf_v9s_recip_f32(tot));
        nw[1] = Q6_V_vzero();
    }
}

static void hf_v9s_redo_hmx_pv(void *arg) {
    const hf_v9s_hmx_redo_t *rd = (const hf_v9s_hmx_redo_t *)arg;
    const hf_v9s_ctx_t *c = rd->c;
    asm volatile("mxclracc.hf\n" ::: "memory");
    asm volatile("mxswapacc.hf\n" ::: "memory");
    asm volatile("mxclracc.hf\n" ::: "memory");
    for (uint32_t i = 0u; i < rd->cnt; ++i) {
        const uint8_t *p = rd->s_buf + (size_t)i * c->lt_k * 2048u;
        const uint8_t *nw = rd->nw_buf + (size_t)i * HF_V9S_COL_N_F16;
        uint8_t *o = rd->o_buf + (size_t)i * HF_V9S_COL_O_F16;
        asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)nw) : "memory");
        for (uint32_t d = 0u; d < 4u; ++d) {
            const uint8_t *a = rd->vt_all + (size_t)d * c->lt_k * 2048u, *w = p;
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

static void hf_v9s_redo_fin_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v9s_hmx_redo_t *rd = (const hf_v9s_hmx_redo_t *)arg;
    hf_v9s_ctx_t *c = rd->c;
    const HVX_Vector v_inv_sv = hf_vsplat_f32(rd->inv_sv);
    HVX_Vector *tmp = rd->tmp + ith * HF_V9S_TMP_VECS;
    for (uint32_t i = ith; i < rd->cnt; i += nth) {
        HVX_Vector *ob = (HVX_Vector *)(rd->o_buf + (size_t)i * HF_V9S_COL_O_F16);
        for (uint32_t j = 0u; j < 64u; ++j) {
            const HVX_VectorPair fp = hf_hmx_f16_to_f32pair(ob[j]);
            ob[j] = hf_v9s_narrow_hi_lo(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), v_inv_sv),
                                        Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp), v_inv_sv));
        }
        hf_v9s_finish_col_f16(c, rd->h, rd->c0 + i, (const uint8_t *)ob, tmp);
    }
}

static void hf_v9s_redo_fin_and_pack_q_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v9s_hmx_redo_t *rd = (const hf_v9s_hmx_redo_t *)arg;
    hf_v9s_ctx_t *c = rd->c;
    const HVX_Vector v_inv_sv = hf_vsplat_f32(rd->inv_sv);
    HVX_Vector *tmp = rd->tmp + ith * HF_V9S_TMP_VECS;
    for (uint32_t i = ith; i < rd->prev_cnt; i += nth) {
        HVX_Vector *ob = (HVX_Vector *)(rd->o_buf + (size_t)i * HF_V9S_COL_O_F16);
        for (uint32_t j = 0u; j < 64u; ++j) {
            const HVX_VectorPair fp = hf_hmx_f16_to_f32pair(ob[j]);
            ob[j] = hf_v9s_narrow_hi_lo(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), v_inv_sv),
                                        Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp), v_inv_sv));
        }
        hf_v9s_finish_col_f16(c, rd->h, rd->prev_c0 + i, (const uint8_t *)ob, tmp);
    }
    const HVX_Vector v_sq = hf_v9s_splat_f16(rd->sq);
    HVX_Vector *x = tmp + 32;
    for (uint32_t i = ith; i < rd->cnt; i += nth) {
        const uint32_t col = rd->c0 + i;
        const HVX_Vector *in = (const HVX_Vector *)(c->q + ((size_t)rd->h * c->L_q + col * 32u) * 256u);
        hf_v9s_transpose_w(in, 2u, x, 1u, tmp);
        hf_v9s_transpose_w(in + 1, 2u, x + 32, 1u, tmp);
        HVX_Vector *qd = (HVX_Vector *)(rd->q_buf + (size_t)i * HF_V9S_COL_QT);
        for (uint32_t j = 0u; j < 64u; ++j) qd[j] = Q6_Vhf_vmpy_VhfVhf(x[j], v_sq);
    }
}

static bool hf_v9s_redo_hmx_head(hf_v9s_ctx_t *c, uint32_t h) {
    hf_env_t *env = c->env;
    const uint32_t nth = env->n_hvx;
    const size_t kv_b  = HF_ALIGN_UP((size_t)c->lt_k * HF_V9S_KT_BYTES, 8192u);
    const size_t tmp_b = HF_ALIGN_UP((size_t)nth * HF_V9S_TMP_BYTES, 8192u);
    const size_t lim   = env->vtcm_size - 16384u;

    uint32_t r_br = 0u;
    const uint32_t tries[5] = { HF_MIN(nth, 6u), 6u, 4u, 2u, 1u };
    for (int ti = 0; ti < 5; ++ti) {
        const uint32_t tb = HF_MIN(tries[ti], c->lt_q);
        if (tb == 0u) continue;
        const size_t need = 8192u + 2u * kv_b +
                            HF_ALIGN_UP((size_t)tb * HF_V9S_COL_QT, 8192u) +
                            HF_ALIGN_UP((size_t)tb * c->lt_k * 2048u, 8192u) +
                            HF_ALIGN_UP((size_t)tb * HF_V9S_COL_O_F16, 8192u) +
                            HF_ALIGN_UP((size_t)tb * HF_V9S_COL_N_F16, 8192u) + tmp_b;
        if (need <= lim) { r_br = tb; break; }
    }
    if (r_br == 0u) return false;

    hf_v9s_hmx_redo_t rd;
    memset(&rd, 0, sizeof(rd));
    rd.c = c; rd.h = h; rd.r_br = r_br;
    uint8_t *p = (uint8_t *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 8192u);
    rd.unit_f16 = p; p += 8192u;
    hf_v9s_init_scale_f16(rd.unit_f16, 0x3C00u);
    hf_v9s_syncht();
    rd.kt_all = p; p += kv_b;
    rd.vt_all = p; p += kv_b;
    rd.q_buf  = p; p += HF_ALIGN_UP((size_t)r_br * HF_V9S_COL_QT, 8192u);
    rd.s_buf  = p; p += HF_ALIGN_UP((size_t)r_br * c->lt_k * 2048u, 8192u);
    rd.o_buf  = p; p += HF_ALIGN_UP((size_t)r_br * HF_V9S_COL_O_F16, 8192u);
    rd.nw_buf = p; p += HF_ALIGN_UP((size_t)r_br * HF_V9S_COL_N_F16, 8192u);
    rd.tmp    = (HVX_Vector *)p;

    env->run_hvx(env, hf_v9s_redo_max_worker, &rd);
    float qmx = 0.0f, kmx = 0.0f, vmx = 0.0f;
    for (uint32_t i = 0u; i < nth; ++i) {
        if (rd.th_qmax[i] > qmx) qmx = rd.th_qmax[i];
        if (rd.th_kmax[i] > kmx) kmx = rd.th_kmax[i];
        if (rd.th_vmax[i] > vmx) vmx = rd.th_vmax[i];
    }
    float inv_sq = 1.0f, inv_sk = 1.0f;
    hf_v9s_pow2_scale_and_inv(qmx, 2, &rd.sq, &inv_sq);
    hf_v9s_pow2_scale_and_inv(kmx, 2, &rd.sk, &inv_sk);
    hf_v9s_pow2_scale_and_inv(vmx, 3, &rd.sv, &rd.inv_sv);
    rd.inv_sqsk = inv_sq * inv_sk;
    env->run_hvx(env, hf_v9s_redo_pack_kv_worker, &rd);

    if (c->lt_q > 0u) {
        rd.c0 = 0u; rd.cnt = HF_MIN(r_br, c->lt_q);
        env->run_hvx(env, hf_v9s_redo_pack_q_worker, &rd);
        for (uint32_t c0 = 0u; c0 < c->lt_q; c0 += r_br) {
            rd.c0 = c0; rd.cnt = HF_MIN(r_br, c->lt_q - c0);
            env->run_hmx(env, hf_v9s_redo_hmx_qk, &rd);
            env->run_hvx(env, hf_v9s_redo_soft_worker, &rd);
            env->run_hmx(env, hf_v9s_redo_hmx_pv, &rd);
            if (c0 + r_br < c->lt_q) {
                rd.prev_c0 = c0; rd.prev_cnt = rd.cnt;
                rd.c0 = c0 + r_br; rd.cnt = HF_MIN(r_br, c->lt_q - rd.c0);
                env->run_hvx(env, hf_v9s_redo_fin_and_pack_q_worker, &rd);
            } else {
                env->run_hvx(env, hf_v9s_redo_fin_worker, &rd);
            }
        }
    }
    return true;
}

typedef struct {
    const uint16_t *Q, *K, *V;
    uint16_t       *O;
    float          *scr;
    uint32_t        h, L_q, L_k, lt_k, o_row;
    bool            prepacked_v;
} hf_v9s_redo_ctx_t;

static void hf_v9s_redo_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_v9s_redo_ctx_t *r = (const hf_v9s_redo_ctx_t *)arg;
    const uint32_t L_q = r->L_q, L_k = r->L_k;
    float *scores = r->scr + (size_t)ith * HF_ALIGN_UP(L_k, 32u);
    uint16_t v_unpack[128] __attribute__((aligned(128)));
    for (uint32_t q = ith; q < L_q; q += nth) {
        const HVX_Vector *qrow = (const HVX_Vector *)(r->Q + (size_t)q * 128u);
        const HVX_VectorPair qp0 = hf_v9s_seq_f16_to_f32pair(qrow[0]), qp1 = hf_v9s_seq_f16_to_f32pair(qrow[1]);
        const HVX_Vector q0 = Q6_V_lo_W(qp0), q1 = Q6_V_hi_W(qp0), q2 = Q6_V_lo_W(qp1), q3 = Q6_V_hi_W(qp1);
        float smax = -1e30f;
        for (uint32_t k = 0u; k < L_k; ++k) {
            const HVX_Vector *krow = (const HVX_Vector *)(r->K + (size_t)k * 128u);
            const HVX_VectorPair kp0 = hf_v9s_seq_f16_to_f32pair(krow[0]), kp1 = hf_v9s_seq_f16_to_f32pair(krow[1]);
            HVX_Vector acc = Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q0, Q6_V_lo_W(kp0)), Q6_Vsf_vmpy_VsfVsf(q1, Q6_V_hi_W(kp0))),
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q2, Q6_V_lo_W(kp1)), Q6_Vsf_vmpy_VsfVsf(q3, Q6_V_hi_W(kp1))));
            float s = hf_v9s_hsum_f32(acc);
            scores[k] = s;
            if (s > smax) smax = s;
        }
        const HVX_Vector vm = hf_vsplat_f32(smax);
        HVX_Vector vtot = Q6_V_vzero();
        for (uint32_t k = 0u; k < L_k; k += 32u) {
            HVX_Vector d = Q6_Vsf_vsub_VsfVsf(hf_load_u(scores + k), vm);
            HVX_Vector p = Q6_V_vand_QV(Q6_Q_vcmp_gt_VsfVsf(d, hf_vsplat_f32(-125.0f)), hf_v9s_exp2_fast_f32(d));
            hf_store_u(scores + k, p);
            vtot = Q6_Vsf_vadd_VsfVsf(vtot, p);
        }
        const float inv_tot = hf_rcp_pos_f32_exact(HF_MAX(hf_v9s_hsum_f32(vtot), 1e-30f));
        HVX_Vector o0 = Q6_V_vzero(), o1 = o0, o2 = o0, o3 = o0;
        for (uint32_t k = 0u; k < L_k; ++k) {
            const float pk = scores[k];
            if (pk == 0.0f) continue;
            const HVX_Vector vp = hf_vsplat_f32(pk);
            const HVX_Vector *vrow = NULL;
            if (r->prepacked_v) {
                const uint32_t t = k >> 5, kk = k & 31u;
                for (uint32_t d4 = 0u; d4 < 4u; ++d4) {
                    const uint16_t *tile = r->V + ((size_t)d4 * r->lt_k + t) * 1024u;
                    for (uint32_t ri = 0u; ri < 16u; ++ri) {
                        v_unpack[d4 * 32u + 2u * ri]      = tile[ri * 64u + 2u * kk];
                        v_unpack[d4 * 32u + 2u * ri + 1u] = tile[ri * 64u + 2u * kk + 1u];
                    }
                }
                vrow = (const HVX_Vector *)v_unpack;
            } else {
                vrow = (const HVX_Vector *)(r->V + (size_t)k * 128u);
            }
            const HVX_VectorPair vp0 = hf_v9s_seq_f16_to_f32pair(vrow[0]), vp1 = hf_v9s_seq_f16_to_f32pair(vrow[1]);
            o0 = Q6_Vsf_vadd_VsfVsf(o0, Q6_Vsf_vmpy_VsfVsf(vp, Q6_V_lo_W(vp0)));
            o1 = Q6_Vsf_vadd_VsfVsf(o1, Q6_Vsf_vmpy_VsfVsf(vp, Q6_V_hi_W(vp0)));
            o2 = Q6_Vsf_vadd_VsfVsf(o2, Q6_Vsf_vmpy_VsfVsf(vp, Q6_V_lo_W(vp1)));
            o3 = Q6_Vsf_vadd_VsfVsf(o3, Q6_Vsf_vmpy_VsfVsf(vp, Q6_V_hi_W(vp1)));
        }
        const HVX_Vector vi = hf_vsplat_f32(inv_tot);
        const size_t obase = r->o_row ? ((size_t)q * r->o_row + r->h) * 128u : ((size_t)r->h * L_q + q) * 128u;
        HVX_Vector *dst = (HVX_Vector *)(r->O + obase);
        dst[0] = hf_v9s_f32pair_to_seq_f16(Q6_Vsf_vmpy_VsfVsf(o0, vi), Q6_Vsf_vmpy_VsfVsf(o1, vi));
        dst[1] = hf_v9s_f32pair_to_seq_f16(Q6_Vsf_vmpy_VsfVsf(o2, vi), Q6_Vsf_vmpy_VsfVsf(o3, vi));
    }
}

static int hf_op_attn_v9_sparse(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    static hf_v9s_ctx_t ctx;
    hf_v9s_ctx_t *c = &ctx;
    memset(&c->prof, 0, sizeof(c->prof));
    memset(c->bad, 0, sizeof(c->bad));
    memset(c->th_oracle_cy, 0, sizeof(c->th_oracle_cy));
    c->krs_active.count = c->krs_next.count = 0u;
    c->qk_total_tiles = c->qk_kept_tiles = 0ULL;
    c->pv_total_tiles = c->pv_skipped_tiles = 0ULL;

    const uint32_t raw_p3       = d->param[3];
    const uint32_t req_mode     = (raw_p3 >> HF_V9S_MODE_SHIFT) & 0x3u;
    const bool     use_kv_nf4   = ((raw_p3 & HF_V9S_F_KV_NF4) != 0u);
    const bool     want_prof    = (d->va_scale != 0u && d->size_scale >= sizeof(hf_v9s_prof_t));
    const bool     do_prof      = ((raw_p3 & HF_V9S_F_PROF) != 0u) || want_prof;
    const uint32_t L_q          = d->m;
    const uint32_t L_k          = d->n ? d->n : d->m;
    const bool     force_dense  = ((raw_p3 & (HF_V9S_F_NO_ZERO_SKIP | HF_V9S_F_FORCE_V8)) != 0u);

    const bool     use_sparse   = (!force_dense) && (L_k >= 2048u);
    const uint32_t sparse_mode  = use_sparse
        ? ((req_mode == HF_V9S_MODE_AUTO) ? HF_V9S_MODE_BALANCED_72PCT : req_mode) : 0u;
    const bool     prepacked_v  = (!use_kv_nf4) &&
                                  (((raw_p3 & HF_V9S_F_PREPACKED_V) != 0u) ||
                                   ((d->flags & HF_FLAG_EXT_ATTN_PREPACKED_V) != 0u));
    const bool     force_nkc64  = ((raw_p3 & HF_V9S_F_NKC64) != 0u);
    uint64_t t_all0 = do_prof ? hf_v9s_pcycles() : 0ULL;

    const uint32_t H_total  = d->param[0];
    const uint32_t o_row    = d->param[2] & 0xFFFFu;
    const uint32_t p2_txt   = (d->param[2] >> 16) & 0xFFFFu;
    const uint32_t req_txt  = p2_txt ? p2_txt : d->reserved[0];
    const bool     expl_txt = (d->flags & HF_FLAG_EXT_ATTN_EXACT_TXT) != 0u;
    const uint32_t nth      = env->n_hvx;

    if ((L_q & 31u) || (L_k & 31u) || L_q < 32u || L_k < HF_V9S_MIN_L || H_total < 1u || H_total > HF_V9S_MAX_H ||
        nth < 1u || nth > 8u || !env->hmx_start || !env->hmx_wait) return -1;

    uint32_t head_start = 0u, H = H_total;
    const uint32_t hr_packed = d->reserved[4];
    if (hr_packed != 0u) {
        head_start = hr_packed & 0xFFFFu;
        uint32_t hc = (hr_packed >> 16) & 0xFFFFu;
        if (hc == 0u) hc = (head_start < H_total) ? (H_total - head_start) : 0u;
        if (hc < 1u || head_start + hc > H_total || hc > HF_V9S_MAX_H) return -6;
        H = hc;
    }

    uint32_t exact_txt = 0u;
    if (req_txt == HF_ATTN_EXACT_TXT_NONE) exact_txt = 0u;
    else if (expl_txt) exact_txt = req_txt ? (uint32_t)HF_ALIGN_UP(req_txt, 32u) : 0u;
    else if (req_txt != 0u) exact_txt = (uint32_t)HF_ALIGN_UP(req_txt, 32u);
    else exact_txt = (L_k >= 64u) ? 32u : 0u;
    if (exact_txt >= L_k || (exact_txt >> 5) > HF_V9S_MAX_TXT_T) return -4;

    c->env = env; c->H_total = H_total; c->head_start = head_start; c->H = H;
    c->L_q = L_q; c->L_k = L_k; c->lt_q = L_q >> 5; c->lt_k = L_k >> 5;
    c->o_row = o_row; c->v9s_flags = raw_p3;
    c->prepacked_v = prepacked_v; c->use_sparse_e2e = use_sparse;
    c->use_kv_nf4 = use_kv_nf4; c->do_prof = do_prof;
    c->exact_txt = exact_txt; c->L_img = L_k - exact_txt;
    c->lt_img = c->L_img >> 5; c->lk_img = (c->L_img + 63u) >> 6;
    c->q_txt_t = (exact_txt > 0u && L_q == L_k) ? (exact_txt >> 5) : 0u;
    c->n_txt_coarse = use_sparse ? HF_MIN(exact_txt, HF_V9S_MAX_TXT_COARSE) : 0u;
    if (c->lk_img < 1u || c->lk_img > HF_V9S_MAX_KT || c->lt_img > HF_V9S_MAX_IMG_T) return -2;

    c->k_nf4_stride = hf_v9s_nf4_head_stride(exact_txt, c->lt_img);
    c->v_nf4_stride = c->k_nf4_stride;
    c->q = (const uint8_t *)(uintptr_t)d->va_a + (size_t)head_start * L_q * 256u;
    c->k = use_kv_nf4 ? ((const uint8_t *)(uintptr_t)d->va_b + (size_t)head_start * c->k_nf4_stride)
                      : ((const uint8_t *)(uintptr_t)d->va_b + (size_t)head_start * L_k * 256u);
    c->v = use_kv_nf4 ? ((const uint8_t *)(uintptr_t)d->va_b2 + (size_t)head_start * c->v_nf4_stride)
                      : (prepacked_v ? ((const uint8_t *)(uintptr_t)d->va_b2 + (size_t)head_start * 4u * c->lt_k * 2048u)
                                     : ((const uint8_t *)(uintptr_t)d->va_b2 + (size_t)head_start * L_k * 256u));
    c->o = (o_row != 0u) ? ((uint8_t *)(uintptr_t)d->va_c + (size_t)head_start * 256u)
                         : ((uint8_t *)(uintptr_t)d->va_c + (size_t)head_start * L_q * 256u);

    c->sparse_mode = sparse_mode;
    if (sparse_mode == HF_V9S_MODE_STEP0_LOSSLESS) {
        c->sketch_delta = 14 * 2048;
        c->pv_thr_normal = 23;
    } else if (sparse_mode == HF_V9S_MODE_TURBO_82PCT) {
        c->sketch_delta = 10 * 2048;
        c->pv_thr_normal = 21;
    } else {
        c->sketch_delta = 12 * 2048;
        c->pv_thr_normal = 22;
    }
    if ((raw_p3 & HF_V9S_F_THR_12OCT) != 0u && c->pv_thr_normal < 24) c->pv_thr_normal = 24;

    c->rcp_nth = hf_v9s_rcp31_lut[nth];
    c->rcp_ltq = hf_v9s_compute_rcp31(c->lt_q);
    const uint32_t ntxt_t = exact_txt >> 5;

    c->s_img_off = HF_ALIGN_UP((size_t)ntxt_t * 2048u + 8192u, 4096u);
    {
        const size_t cs_raw = c->s_img_off + (size_t)c->lk_img * 4096u;
        c->col_s = ((cs_raw & 2048u) == 0u) ? (cs_raw + 2048u) : cs_raw;
    }
    c->col_o = HF_V9S_COL_O_F16;

    const size_t kt_b   = (size_t)ntxt_t * HF_V9S_KT_BYTES;
    const size_t kbytes = (size_t)c->lk_img * 8192u;
    const size_t vbytes = (size_t)c->lt_k * 8192u;
    const size_t qt_col = ntxt_t ? HF_V9S_COL_QT : 0u;
    const size_t kbar_b = use_sparse ? ((size_t)HF_ALIGN_UP(c->lt_img,32u) * 128u) : 0u;
    const size_t ktxt_b = (c->n_txt_coarse > 0u) ? ((size_t)c->n_txt_coarse * 128u) : 0u;

    c->N = H * c->lt_q;
    bool br_ok = false;
    for (uint32_t try_br = nth; try_br >= 1u;) {
        c->br = try_br;
        const uint32_t rcp_try = hf_v9s_rcp31_lut[try_br];
        int32_t gap = (H == 1u) ? 10 : 1000;
        for (uint32_t h = 2u; h < H; ++h) {
            const int32_t fh = (int32_t)hf_v9s_div_mul31(h * c->lt_q, rcp_try);
            const int32_t e2 = (int32_t)hf_v9s_div_mul31((h - 1u) * c->lt_q - 1u, rcp_try);
            gap = HF_MIN(gap, fh - e2);
        }
        if (H == 2u) {
            const int32_t f1 = (int32_t)hf_v9s_div_mul31(c->lt_q, rcp_try);
            gap = (f1 >= 2) ? HF_MAX(f1, 3) : 0;
        }
        if (gap >= 3) {
            c->nk_rounds = (uint32_t)HF_MIN(4, gap - 2);
            if (c->nk_rounds >= 1u) {
                const uint32_t runs_try[2] = { c->lk_img, force_nkc64 ? c->lk_img : HF_MIN(c->lk_img, HF_V9S_LADDER_RUNS) };
                for (int ri = 0; ri < 2; ++ri) {
                    const uint32_t mkr = runs_try[ri];
                    const size_t cw    = (size_t)mkr * 512u;
                    const size_t need  = 16384u
                        + 2u * (HF_ALIGN_UP(kt_b, 8192u) + HF_ALIGN_UP(kbytes, 8192u) + HF_ALIGN_UP(vbytes, 8192u)
                              + (kbar_b ? HF_ALIGN_UP(kbar_b, 8192u) : 0u)
                              + (ktxt_b ? HF_ALIGN_UP(ktxt_b, 8192u) : 0u)
                              + HF_ALIGN_UP((size_t)c->br * c->col_s, 8192u)
                              + HF_ALIGN_UP((size_t)c->br * HF_V9S_COL_Q, 8192u)
                              + (qt_col ? HF_ALIGN_UP((size_t)c->br * qt_col, 8192u) : 0u)
                              + HF_ALIGN_UP((size_t)c->br * c->col_o, 8192u)
                              + HF_ALIGN_UP((size_t)c->br * cw, 8192u)
                              + HF_ALIGN_UP((size_t)c->br * HF_V9S_COL_N_F16, 8192u))
                        + HF_ALIGN_UP((size_t)nth * HF_V9S_TMP_BYTES, 8192u);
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

    if (nth==6u && c->br!=6u && c->br!=12u) return -3;
    c->rcp_br  = hf_v9s_rcp31_lut[c->br];
    c->rcp_nkr = hf_v9s_rcp31_lut[c->nk_rounds];
    c->NS      = hf_v9s_div_mul31(c->N + c->br - 1u, c->rcp_br);
    for (uint32_t h = 0u; h < H; ++h) {
        c->head_f[h] = (int32_t)hf_v9s_div_mul31(h * c->lt_q, c->rcp_br);
        c->head_e[h] = (int32_t)hf_v9s_div_mul31((h + 1u) * c->lt_q - 1u, c->rcp_br);
    }
    c->n_rounds = hf_v9s_build_schedule(c);
    if (c->n_rounds == 0u) return -5;

    uint8_t *p = (uint8_t *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 8192u);
#define HF_V9S_TAKE(dst, n) do { (dst) = (void *)p; p += HF_ALIGN_UP((n), 8192u); } while (0)
    c->unit_f16 = p; p += 8192u;
    hf_v9s_init_scale_f16(c->unit_f16, 0x3C00u);
    hf_v9s_syncht();

    for (uint32_t b = 0u; b < 2u; ++b) {
        if (kt_b)   HF_V9S_TAKE(c->kt_txt[b], kt_b);
        HF_V9S_TAKE(c->kb[b], kbytes);
        HF_V9S_TAKE(c->vb[b], vbytes);
        if (kbar_b) HF_V9S_TAKE(c->k_bar_i8[b], kbar_b);
        if (ktxt_b) HF_V9S_TAKE(c->k_txt_i8[b], ktxt_b);
        HF_V9S_TAKE(c->sp[b], (size_t)c->br * c->col_s);
        HF_V9S_TAKE(c->qw[b], (size_t)c->br * HF_V9S_COL_Q);
        if (qt_col) HF_V9S_TAKE(c->qtw[b], (size_t)c->br * qt_col);
        HF_V9S_TAKE(c->ob[b], (size_t)c->br * c->col_o);
        HF_V9S_TAKE(c->sw[b], (size_t)c->br * c->col_w);
        HF_V9S_TAKE(c->nw[b], (size_t)c->br * HF_V9S_COL_N_F16);
    }
    HF_V9S_TAKE(c->tmp, (size_t)nth * HF_V9S_TMP_BYTES);
#undef HF_V9S_TAKE

    atomic_store_explicit(&c->bar_cnt, 0u, memory_order_relaxed);
    atomic_store_explicit(&c->bar_gen, 0u, memory_order_release);

    uint64_t t_loop0 = do_prof ? hf_v9s_pcycles() : 0ULL;
    env->hmx_start(env, hf_v9s_persistent_hmx, c);
    env->run_hvx(env, hf_v9s_persistent_hvx, c);
    env->hmx_wait(env);
    if (do_prof) c->prof.loop_cyc = hf_v9s_pcycles() - t_loop0;

    uint32_t nbad = 0u;
    for (uint32_t h = 0u; h < H; ++h) {
        if (!c->bad[h]) continue;
        ++nbad;
        if (hf_v9s_redo_hmx_head(c, h)) continue;
        if (!use_kv_nf4) {
            hf_v9s_redo_ctx_t rc;
            rc.Q = (const uint16_t *)(c->q + (size_t)h * L_q * 256u);
            rc.K = (const uint16_t *)(c->k + (size_t)h * L_k * 256u);
            rc.V = prepacked_v ? (const uint16_t *)(c->v + (size_t)h * 4u * c->lt_k * 2048u)
                               : (const uint16_t *)(c->v + (size_t)h * L_k * 256u);
            rc.O = (uint16_t *)c->o;
            rc.scr = (float *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 128u);
            rc.h = h; rc.L_q = L_q; rc.L_k = L_k; rc.lt_k = c->lt_k; rc.o_row = o_row;
            rc.prepacked_v = prepacked_v;
            env->run_hvx(env, hf_v9s_redo_worker, &rc);
        }
    }

    uint64_t max_oc = 0ULL;
    for (uint32_t i = 0u; i < nth; ++i) if (c->th_oracle_cy[i] > max_oc) max_oc = c->th_oracle_cy[i];
    c->prof.coarse_oracle_cy = max_oc;
    c->prof.qk_total_tiles   = c->qk_total_tiles;
    c->prof.qk_kept_tiles    = c->qk_kept_tiles;
    c->prof.qk_skipped_tiles = c->qk_total_tiles - c->qk_kept_tiles;
    c->prof.pv_total_tiles   = c->pv_total_tiles;
    c->prof.pv_skipped_tiles = c->pv_skipped_tiles;
    c->prof.redo_heads       = (uint64_t)nbad;
    if (do_prof) {
        c->prof.total_cyc  = hf_v9s_pcycles() - t_all0;
        c->prof.meta_br_ns = ((uint64_t)(nbad & 0xFFFFu) << 48)
                           | ((uint64_t)(sparse_mode & 0x3u) << 46)
                           | ((uint64_t)(use_kv_nf4 ? 1u : 0u) << 45)
                           | ((uint64_t)(c->br & 0xFFFu) << 32)
                           | (uint64_t)c->NS;
        if (want_prof) {
            memcpy((void *)(uintptr_t)d->va_scale, &c->prof, sizeof(hf_v9s_prof_t));
#ifdef HF_ON_QURT
            qurt_mem_cache_clean((qurt_addr_t)d->va_scale, (qurt_size_t)sizeof(hf_v9s_prof_t),
                                 QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
#endif
        }
    }

    if (st) {
        st->ops_done    = 4ULL * H * L_q * L_k * 128u;
        st->route_taken = HF_ROUTE_ATTN_V9_SPARSE;
        st->feat_used   = HF_FEAT_ATTN_V9_SPARSE | (use_kv_nf4 ? HF_FEAT_NF4_2L_KV : 0u);
        st->extra[0]    = (uint32_t)c->prof.qk_kept_tiles;
        st->extra[1]    = (uint32_t)c->prof.qk_skipped_tiles;
        st->extra[2]    = nbad;
        st->extra[3]    = ((uint32_t)c->prof.pv_skipped_tiles & 0xffffffu) | (c->br<<24);
    }
    return 0;
}

#endif
