#ifndef HF_SPARSE_W8A8X2_DSP_H
#define HF_SPARSE_W8A8X2_DSP_H

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_hw_primitives.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef HF_SPARSE_MAX_M
#define HF_SPARSE_MAX_M           8192u
#endif
#ifndef HF_SPARSE_MAX_M_STRIP
#define HF_SPARSE_MAX_M_STRIP     1536u
#endif
#define HF_SPARSE_MAX_BM_64       (HF_SPARSE_MAX_M_STRIP / 64u)
#define HF_SPARSE_DEFAULT_SPAN_TH 11.0f

static float    hf_sp_sa_hi[HF_SPARSE_MAX_M_STRIP]       __attribute__((aligned(128)));
static uint32_t hf_sp_zp_hi[HF_SPARSE_MAX_M_STRIP]       __attribute__((aligned(128)));
static float    hf_sp_sa_lo[HF_SPARSE_MAX_M_STRIP]       __attribute__((aligned(128)));
static uint32_t hf_sp_zp_lo[HF_SPARSE_MAX_M_STRIP]       __attribute__((aligned(128)));
static int16_t  hf_sp_row_to_lo[HF_SPARSE_MAX_M_STRIP]   __attribute__((aligned(128)));
static uint16_t hf_sp_lo_src_row[HF_SPARSE_MAX_M_STRIP]  __attribute__((aligned(128)));
static uint8_t  hf_sp_batch_outl[HF_SPARSE_MAX_M_STRIP]  __attribute__((aligned(128)));
static float    hf_sp_batch_sal[HF_SPARSE_MAX_M_STRIP]   __attribute__((aligned(128)));
static uint32_t hf_sp_batch_zpl[HF_SPARSE_MAX_M_STRIP]   __attribute__((aligned(128)));

static const uint32_t hf_sp_rcp31_lut[33] = {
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

static inline uint32_t hf_sp_compute_rcp31(uint32_t d) {
    if (d <= 32u) return hf_sp_rcp31_lut[d];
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

static inline uint32_t hf_sp_div31(uint32_t n, uint32_t m31) {
    return (uint32_t)(((uint64_t)n * (uint64_t)m31) >> 31);
}

static inline uint32_t hf_sp_udiv_scalar(uint32_t n, uint32_t d) {
    if (d == 0u) return 0u;
    if (n <= 131071u && d <= 16384u) return hf_sp_div31(n, hf_sp_compute_rcp31(d));
    uint32_t q = 0u, r = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        r = (r << 1) | ((n >> bit) & 1u);
        if (r >= d) { r -= d; q |= (1u << bit); }
    }
    return q;
}

static inline uint32_t hf_sp_round_u8_inline(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 255.0f) return 255u;
    return (uint32_t)(x + 0.5f);
}

static inline void hf_sp_hvx_zero_aligned(uint8_t *dst, uint32_t n_bytes) {
    const uint32_t nv = n_bytes >> 7;
    HVX_Vector *vp = (HVX_Vector *)dst;
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t i = 0u; i < nv; ++i) vp[i] = z;
}

static inline float hf_sp_hsum_f32(HVX_Vector v) {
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

typedef struct {
    hf_env_t       *env;
    const float    *a_f32;
    const uint16_t *a_f16;
    const float    *row_scale;
    const uint8_t  *b_ptr;
    float          *c_f32;
    uint16_t       *c_f16;
    const float    *col_scale;
    const int32_t  *col_wsum;
    const float    *inv_fold;
    uint8_t        *vs0, *vs1, *vs2, *vs3;
    uint8_t        *vtcm_b, *vtcm_b_pf;
    uint8_t        *vtcm_a;
    uint8_t        *vtcm_lo_tmp;
    uint8_t        *vtcm_c;
    uint32_t        M_orig;
    uint32_t        N, K, mt, nt_blk, kt;
    uint32_t        t_max;
    uint32_t        m0;
    uint32_t        bm_hi;
    uint32_t        bm_lo;
    uint32_t        batch_m0;
    uint32_t        batch_hi0;
    uint32_t        batch_k;
    uint32_t        lo_g_beg;
    uint32_t        lo_g_end;
    uint32_t        lo_n_valid;
    uint32_t        n0, bn;
    uint32_t        pf_n0, pf_bn;
    uint32_t        rcp_bn;
    uint32_t        rcp_bn64;
    float           span2_div_k;
    bool            a_is_f16;
    bool            a_is_bf16_rot;
    bool            a_is_scaled_f16;
    bool            c_is_f16;
    bool            c_is_bf16;
    bool            use_h32;
    bool            has_fold;
    bool            use_dma;
    bool            use_swap;
} hf_sp_ctx_t;

static void hf_sp_dma_b(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_ctx_t *s = (const hf_sp_ctx_t *)arg;
    const uint8_t *src = s->b_ptr + (size_t)s->pf_n0 * s->kt * 1024u;
    const size_t total = (size_t)s->pf_bn * s->kt * 1024u;
    hf_copy_b_1d(s->env, ith, nth, s->vtcm_b_pf, src, total, true, true);
}

static void hf_sp_load_b_sync(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_ctx_t *s = (const hf_sp_ctx_t *)arg;
    const uint8_t *src = s->b_ptr + (size_t)s->n0 * s->kt * 1024u;
    const size_t total = (size_t)s->bn * s->kt * 1024u;
    hf_copy_b_1d(s->env, ith, nth, s->vtcm_b, src, total, s->use_dma, false);
}

static __attribute__((noinline)) void hf_sp_pack_batch_hilo(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_ctx_t *s = (const hf_sp_ctx_t *)arg;
    const uint32_t n_groups  = s->batch_k << 4;
    const uint32_t kt_full4  = (s->K >> 7) << 2;
    const uint32_t n128      = s->K >> 7;
    const uint32_t row_bytes = (s->a_is_f16 || s->a_is_bf16_rot) ? (s->K << 1) : (s->K << 2);
    const float    sp2_k     = s->span2_div_k;
    const bool     fold_aln  = (!s->has_fold) || (((uintptr_t)s->inv_fold & 127u) == 0u);
    const bool     fast_sf16 = s->a_is_f16 && (!s->a_is_bf16_rot) && s->has_fold && s->use_h32 && fold_aln;
    const bool     fast_f32  = (!s->a_is_f16) && (!s->a_is_bf16_rot) && s->has_fold && s->use_h32 && fold_aln;
    float *rf = hf_f32_row[ith];
    const HVX_Vector v_pinf  = hf_vsplat_f32(1e30f);
    const HVX_Vector v_ninf  = hf_vsplat_f32(-1e30f);
    const HVX_Vector vz      = Q6_V_vzero();
    const HVX_Vector v255    = hf_vsplat_f32(255.0f);

    for (uint32_t g = ith; g < n_groups; g += nth) {
        const uint32_t bi_loc = g >> 4;
        const uint32_t rg     = g & 15u;
        const uint32_t m_row0 = (s->batch_m0 + bi_loc) * 64u + (rg << 2);
        const uint32_t s_row0 = (s->batch_hi0 + bi_loc) * 64u + (rg << 2);
        const uint32_t b_row0 = bi_loc * 64u + (rg << 2);

        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r     = m_row0 + q;
            const uint32_t s_idx = s_row0 + q;
            const uint32_t b_idx = b_row0 + q;
            uint8_t *d_hi        = hf_u8_rg[ith][q];

            if (r >= s->M_orig) {
                hf_sp_hvx_zero_aligned(d_hi, s->K);
                hf_sp_sa_hi[s_idx]      = 0.0f;
                hf_sp_zp_hi[s_idx]      = 0u;
                hf_sp_batch_outl[b_idx] = 0u;
                continue;
            }

            if (row_bytes <= 65535u) {
                uint32_t rn = s->M_orig;
                if (q + 1u < 4u) {
                    rn = r + 1u;
                } else if (g + nth < n_groups) {
                    const uint32_t gn = g + nth;
                    rn = (s->batch_m0 + (gn >> 4)) * 64u + ((gn & 15u) << 2);
                }
                if (rn < s->M_orig) {
                    const uint8_t *nxt = (s->a_is_f16 || s->a_is_bf16_rot)
                        ? (const uint8_t *)(s->a_f16 + (size_t)rn * s->K)
                        : (const uint8_t *)(s->a_f32 + (size_t)rn * s->K);
                    hf_l2fetch_1d(nxt, row_bytes);
                }
            }

            const float    *rp   = s->a_f32 + (size_t)r * s->K;
            const uint16_t *rp16 = s->a_f16 + (size_t)r * s->K;
            const bool a_aln     = (s->a_is_f16 || s->a_is_bf16_rot)
                                   ? (((uintptr_t)rp16 & 127u) == 0u)
                                   : (((uintptr_t)rp   & 127u) == 0u);

            HVX_Vector vmin = v_pinf, vmax = v_ninf, vsq0 = vz, vsq1 = vz;
            bool rf_populated = true;

            if (s->a_is_bf16_rot && a_aln) {

                const HVX_Vector *sp = (const HVX_Vector *)rp16;
                for (uint32_t c = 0u; c < n128; ++c) {
                    HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(sp[2u * c + 0u]);
                    HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(sp[2u * c + 1u]);
                    HVX_Vector v0 = Q6_V_lo_W(p01), v1 = Q6_V_hi_W(p01);
                    HVX_Vector v2 = Q6_V_lo_W(p23), v3 = Q6_V_hi_W(p23);
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                    vsq0 = Q6_Vsf_vadd_VsfVsf(vsq0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0, v0), Q6_Vsf_vmpy_VsfVsf(v1, v1)));
                    vsq1 = Q6_Vsf_vadd_VsfVsf(vsq1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v2, v2), Q6_Vsf_vmpy_VsfVsf(v3, v3)));
                }
                rf_populated = false;
            } else if (fast_sf16 && a_aln) {

                const HVX_Vector *sp = (const HVX_Vector *)rp16;
                const HVX_Vector *fp = (const HVX_Vector *)s->inv_fold;
                HVX_Vector       *dp = (HVX_Vector *)rf;
                for (uint32_t c = 0u; c < n128; ++c) {
                    HVX_VectorPair p01 = hf_seq_f16_to_f32pair(sp[2u * c + 0u]);
                    HVX_VectorPair p23 = hf_seq_f16_to_f32pair(sp[2u * c + 1u]);
                    HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), fp[4u * c + 0u]);
                    HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), fp[4u * c + 1u]);
                    HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p23), fp[4u * c + 2u]);
                    HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p23), fp[4u * c + 3u]);
                    hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                    dp[4u * c + 0u] = v0;
                    dp[4u * c + 1u] = v1;
                    dp[4u * c + 2u] = v2;
                    dp[4u * c + 3u] = v3;
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                    vsq0 = Q6_Vsf_vadd_VsfVsf(vsq0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0, v0), Q6_Vsf_vmpy_VsfVsf(v1, v1)));
                    vsq1 = Q6_Vsf_vadd_VsfVsf(vsq1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v2, v2), Q6_Vsf_vmpy_VsfVsf(v3, v3)));
                }
            } else if (fast_f32 && a_aln) {

                const HVX_Vector *sp = (const HVX_Vector *)rp;
                const HVX_Vector *fp = (const HVX_Vector *)s->inv_fold;
                HVX_Vector       *dp = (HVX_Vector *)rf;
                for (uint32_t c = 0u; c < n128; ++c) {
                    HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 0u], fp[4u * c + 0u]);
                    HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 1u], fp[4u * c + 1u]);
                    HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 2u], fp[4u * c + 2u]);
                    HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 3u], fp[4u * c + 3u]);
                    hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                    dp[4u * c + 0u] = v0;
                    dp[4u * c + 1u] = v1;
                    dp[4u * c + 2u] = v2;
                    dp[4u * c + 3u] = v3;
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                    vsq0 = Q6_Vsf_vadd_VsfVsf(vsq0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0, v0), Q6_Vsf_vmpy_VsfVsf(v1, v1)));
                    vsq1 = Q6_Vsf_vadd_VsfVsf(vsq1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v2, v2), Q6_Vsf_vmpy_VsfVsf(v3, v3)));
                }
            } else {
                for (uint32_t k = 0u; k < s->K; k += 128u) {
                    HVX_Vector v0, v1, v2, v3;
                    if (s->a_is_bf16_rot) {
                        HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(rp16 + k + 0u));
                        HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(hf_load_u(rp16 + k + 64u));
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else if (s->a_is_f16) {
                        HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(rp16 + k + 0u));
                        HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(rp16 + k + 64u));
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else {
                        v0 = hf_load_u(rp + k + 0u);  v1 = hf_load_u(rp + k + 32u);
                        v2 = hf_load_u(rp + k + 64u); v3 = hf_load_u(rp + k + 96u);
                    }
                    if (s->has_fold) {
                        v0 = Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(s->inv_fold + k + 0u));
                        v1 = Q6_Vsf_vmpy_VsfVsf(v1, hf_load_u(s->inv_fold + k + 32u));
                        v2 = Q6_Vsf_vmpy_VsfVsf(v2, hf_load_u(s->inv_fold + k + 64u));
                        v3 = Q6_Vsf_vmpy_VsfVsf(v3, hf_load_u(s->inv_fold + k + 96u));
                    }
                    if (s->use_h32) hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                    *(HVX_Vector *)(rf + k + 0u)  = v0;
                    *(HVX_Vector *)(rf + k + 32u) = v1;
                    *(HVX_Vector *)(rf + k + 64u) = v2;
                    *(HVX_Vector *)(rf + k + 96u) = v3;
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                    vsq0 = Q6_Vsf_vadd_VsfVsf(vsq0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0, v0), Q6_Vsf_vmpy_VsfVsf(v1, v1)));
                    vsq1 = Q6_Vsf_vadd_VsfVsf(vsq1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v2, v2), Q6_Vsf_vmpy_VsfVsf(v3, v3)));
                }
            }

            const float row_sc = (s->a_is_scaled_f16 && s->row_scale) ? s->row_scale[r] : 1.0f;
            float xmin = hf_hvx_hmin_f32(vmin), xmax = hf_hvx_hmax_f32(vmax);
            if (xmin > 0.0f) xmin = 0.0f;
            if (xmax < 0.0f) xmax = 0.0f;
            float rng = xmax - xmin;
            if (rng < 1e-8f) rng = 1e-8f;
            const float sum_sq = hf_sp_hsum_f32(Q6_Vsf_vadd_VsfVsf(vsq0, vsq1));
            const bool is_outl = (sum_sq > 1e-12f && (rng * rng) > (sp2_k * sum_sq));

            const float sa    = rng * (1.0f / 255.0f);
            const float inv   = 255.0f * hf_rcp_pos_f32_exact(rng);
            const uint32_t zp = hf_sp_round_u8_inline(-xmin * inv);
            hf_sp_sa_hi[s_idx] = sa * row_sc;
            hf_sp_zp_hi[s_idx] = zp;

            const HVX_Vector v_inv = hf_vsplat_f32(inv);
            const HVX_Vector v_zpp = hf_vsplat_f32((float)zp + 0.5f);

            if (!is_outl) {
                hf_sp_batch_outl[b_idx] = 0u;
                HVX_Vector *dhp = (HVX_Vector *)d_hi;
                if (!rf_populated) {
                    const HVX_Vector *sp = (const HVX_Vector *)rp16;
                    for (uint32_t c = 0u; c < n128; ++c) {
                        HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(sp[2u * c + 0u]);
                        HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(sp[2u * c + 1u]);
                        dhp[c] = hf_quant_4vec_to_u8(
                            Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23),
                            v_inv, v_zpp);
                    }
                } else {
                    const HVX_Vector *xp = (const HVX_Vector *)rf;
                    for (uint32_t c = 0u; c < n128; ++c) {
                        dhp[c] = hf_quant_4vec_to_u8(
                            xp[4u * c + 0u], xp[4u * c + 1u], xp[4u * c + 2u], xp[4u * c + 3u],
                            v_inv, v_zpp);
                    }
                }
            } else {

                const HVX_Vector v_sa  = hf_vsplat_f32(sa);
                const HVX_Vector v_zpf = hf_vsplat_f32((float)zp);
                HVX_Vector rmin = v_pinf, rmax = v_ninf;
                HVX_Vector *dhp = (HVX_Vector *)d_hi;
                HVX_Vector *rp_rf = (HVX_Vector *)rf;
                if (!rf_populated) {
                    const HVX_Vector *sp = (const HVX_Vector *)rp16;
                    for (uint32_t c = 0u; c < n128; ++c) {
                        HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(sp[2u * c + 0u]);
                        HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(sp[2u * c + 1u]);
                        HVX_Vector x0 = Q6_V_lo_W(p01), x1 = Q6_V_hi_W(p01);
                        HVX_Vector x2 = Q6_V_lo_W(p23), x3 = Q6_V_hi_W(p23);
                        HVX_Vector q0 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, v_inv), v_zpp))));
                        HVX_Vector q1 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, v_inv), v_zpp))));
                        HVX_Vector q2 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, v_inv), v_zpp))));
                        HVX_Vector q3 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x3, v_inv), v_zpp))));
                        dhp[c] = Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q3, q2), Q6_Vh_vpack_VwVw_sat(q1, q0));
                        HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q0), v_zpf), v_sa));
                        HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(x1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q1), v_zpf), v_sa));
                        HVX_Vector r2 = Q6_Vsf_vsub_VsfVsf(x2, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q2), v_zpf), v_sa));
                        HVX_Vector r3 = Q6_Vsf_vsub_VsfVsf(x3, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q3), v_zpf), v_sa));
                        rp_rf[4u * c + 0u] = r0;
                        rp_rf[4u * c + 1u] = r1;
                        rp_rf[4u * c + 2u] = r2;
                        rp_rf[4u * c + 3u] = r3;
                        rmin = Q6_Vsf_vmin_VsfVsf(rmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(r0, r1), Q6_Vsf_vmin_VsfVsf(r2, r3)));
                        rmax = Q6_Vsf_vmax_VsfVsf(rmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(r0, r1), Q6_Vsf_vmax_VsfVsf(r2, r3)));
                    }
                } else {
                    for (uint32_t c = 0u; c < n128; ++c) {
                        HVX_Vector x0 = rp_rf[4u * c + 0u];
                        HVX_Vector x1 = rp_rf[4u * c + 1u];
                        HVX_Vector x2 = rp_rf[4u * c + 2u];
                        HVX_Vector x3 = rp_rf[4u * c + 3u];
                        HVX_Vector q0 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, v_inv), v_zpp))));
                        HVX_Vector q1 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, v_inv), v_zpp))));
                        HVX_Vector q2 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, v_inv), v_zpp))));
                        HVX_Vector q3 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x3, v_inv), v_zpp))));
                        dhp[c] = Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q3, q2), Q6_Vh_vpack_VwVw_sat(q1, q0));
                        HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q0), v_zpf), v_sa));
                        HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(x1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q1), v_zpf), v_sa));
                        HVX_Vector r2 = Q6_Vsf_vsub_VsfVsf(x2, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q2), v_zpf), v_sa));
                        HVX_Vector r3 = Q6_Vsf_vsub_VsfVsf(x3, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q3), v_zpf), v_sa));
                        rp_rf[4u * c + 0u] = r0;
                        rp_rf[4u * c + 1u] = r1;
                        rp_rf[4u * c + 2u] = r2;
                        rp_rf[4u * c + 3u] = r3;
                        rmin = Q6_Vsf_vmin_VsfVsf(rmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(r0, r1), Q6_Vsf_vmin_VsfVsf(r2, r3)));
                        rmax = Q6_Vsf_vmax_VsfVsf(rmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(r0, r1), Q6_Vsf_vmax_VsfVsf(r2, r3)));
                    }
                }
                float rmn = hf_hvx_hmin_f32(rmin), rmx = hf_hvx_hmax_f32(rmax);
                if (rmn > 0.0f) rmn = 0.0f;
                if (rmx < 0.0f) rmx = 0.0f;
                float rrng = rmx - rmn;
                if (rrng < 1e-9f) rrng = 1e-9f;
                const float sal    = rrng * (1.0f / 255.0f);
                const float invl   = 255.0f * hf_rcp_pos_f32_exact(rrng);
                const uint32_t zpl = hf_sp_round_u8_inline(-rmn * invl);

                hf_sp_batch_outl[b_idx] = 1u;
                hf_sp_batch_sal[b_idx]  = sal * row_sc;
                hf_sp_batch_zpl[b_idx]  = zpl;

                const HVX_Vector vil = hf_vsplat_f32(invl);
                const HVX_Vector vzl = hf_vsplat_f32((float)zpl + 0.5f);
                HVX_Vector *dlp = (HVX_Vector *)(s->vtcm_lo_tmp + (size_t)b_idx * s->K);
                for (uint32_t c = 0u; c < n128; ++c) {
                    dlp[c] = hf_quant_4vec_to_u8(
                        rp_rf[4u * c + 0u], rp_rf[4u * c + 1u], rp_rf[4u * c + 2u], rp_rf[4u * c + 3u],
                        vil, vzl);
                }
            }
        }

        uint8_t *t_hi = s->vtcm_a + (size_t)(s->batch_hi0 + bi_loc) * s->kt * 2048u;
        for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
            const uint32_t k0 = kt0 << 5;
            hf_hvx_pack_4rows_u8_k128(t_hi + (size_t)kt0 * 2048u, rg,
                *(const HVX_Vector *)(hf_u8_rg[ith][0] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][1] + k0),
                *(const HVX_Vector *)(hf_u8_rg[ith][2] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][3] + k0));
        }
    }
}

static __attribute__((noinline)) void hf_sp_pack_lo_from_vtcm_tmp(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_ctx_t *s = (const hf_sp_ctx_t *)arg;
    const uint32_t kt_full4 = (s->K >> 7) << 2;
    const HVX_Vector vz     = Q6_V_vzero();

    for (uint32_t g_lo = s->lo_g_beg + ith; g_lo < s->lo_g_end; g_lo += nth) {
        const uint32_t lo_bi   = g_lo >> 4;
        const uint32_t lo_rg   = g_lo & 15u;
        const uint32_t lo_row0 = g_lo << 2;
        const uint8_t *src_r[4];
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t lr = lo_row0 + q;
            src_r[q] = (lr < s->lo_n_valid)
                ? (s->vtcm_lo_tmp + (size_t)hf_sp_lo_src_row[lr] * s->K)
                : NULL;
        }
        uint8_t *t_lo = s->vtcm_a + (size_t)(s->t_max - 1u - lo_bi) * s->kt * 2048u;
        for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
            const uint32_t k0 = kt0 << 5;
            HVX_Vector v0 = src_r[0] ? *(const HVX_Vector *)(src_r[0] + k0) : vz;
            HVX_Vector v1 = src_r[1] ? *(const HVX_Vector *)(src_r[1] + k0) : vz;
            HVX_Vector v2 = src_r[2] ? *(const HVX_Vector *)(src_r[2] + k0) : vz;
            HVX_Vector v3 = src_r[3] ? *(const HVX_Vector *)(src_r[3] + k0) : vz;
            hf_hvx_pack_4rows_u8_k128(t_lo + (size_t)kt0 * 2048u, lo_rg, v0, v1, v2, v3);
        }
    }
}

static void hf_sp_hmx_run(void *arg) {
    const hf_sp_ctx_t *s = (const hf_sp_ctx_t *)arg;
    hf_hmx_setup_4bank_int(s->vs0, s->vs1, s->vs2, s->vs3);
    const uint32_t bm_tot = s->bm_hi + s->bm_lo;
    const uint32_t total  = bm_tot * s->bn;
    const size_t   a_step = (size_t)s->kt * 2048u;
    const size_t   b_step = (size_t)s->kt * 1024u;

    if (s->use_swap && total >= 2u) {
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        uint8_t *prev_c = NULL;
        size_t t = 0u;
        for (uint32_t i = 0u; i < bm_tot; ++i) {
            const uint32_t a_tile = (i < s->bm_hi) ? i : (s->t_max - 1u - (i - s->bm_hi));
            const uint8_t *ap = s->vtcm_a + (size_t)a_tile * a_step;
            for (uint32_t j = 0u; j < s->bn; ++j, ++t) {
                const uint8_t *bp = s->vtcm_b + (size_t)j * b_step;
                uint8_t *ct       = s->vtcm_c + t * 8192u;
                hf_hmx_mpy_kloop_int(ap, bp, s->kt, 1024u, false, false);
                asm volatile("mxswapacc\n" ::: "memory");
                if (prev_c) {
                    hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
                    asm volatile("mxswapacc\n" ::: "memory");
                }
                prev_c = ct;
            }
        }
        asm volatile("mxswapacc\n" ::: "memory");
        hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
        return;
    }

    for (uint32_t i = 0u; i < bm_tot; ++i) {
        const uint32_t a_tile = (i < s->bm_hi) ? i : (s->t_max - 1u - (i - s->bm_hi));
        const uint8_t *ap = s->vtcm_a + (size_t)a_tile * a_step;
        for (uint32_t j = 0u; j < s->bn; ++j) {
            const uint8_t *bp = s->vtcm_b + (size_t)j * b_step;
            uint8_t *ct       = s->vtcm_c + ((size_t)i * s->bn + j) * 8192u;
            hf_hmx_mpy_kloop_int(ap, bp, s->kt, 1024u, false, false);
            hf_hmx_drain_4bank_int(ct, ct + 2048u, ct + 4096u, ct + 6144u);
        }
    }
}

static inline HVX_Vector hf_sp_dequant_vec(HVX_Vector vr, HVX_Vector v_sw, HVX_Vector v_ws,
                                           float sa, uint32_t zp) {
    HVX_Vector vc = Q6_Vw_vsub_VwVw(vr, Q6_Vw_vmpyie_VwVuh(v_ws, Q6_V_vsplat_R((int32_t)zp)));
    return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vc), Q6_Vsf_vmpy_VsfVsf(v_sw, hf_vsplat_f32(sa)));
}

static void hf_sp_unpack_c(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_ctx_t *s = (const hf_sp_ctx_t *)arg;
    const uint32_t r_base = s->m0 * 64u;
    const uint32_t bn     = s->bn;
    const uint32_t bm_hi  = s->bm_hi;
    const bool     has_lo = (s->bm_lo > 0u);

    if (s->c_is_f16 && ((bn & 1u) == 0u)) {
        const uint32_t bn64  = bn >> 1;
        const uint32_t tot_p = bm_hi * bn64;
        for (uint32_t p = ith; p < tot_p; p += nth) {
            const uint32_t bi   = hf_sp_div31(p, s->rcp_bn64);
            const uint32_t bj64 = p - bi * bn64;
            const uint32_t bj0  = bj64 << 1, bj1 = bj0 + 1u;
            const uint32_t mb   = (s->m0 + bi) * 64u;
            const uint32_t nb0  = (s->n0 + bj0) * 32u, nb1 = (s->n0 + bj1) * 32u;
            if (nb0 >= s->N) continue;
            const bool has_b = (nb1 < s->N);
            const size_t t0  = (size_t)bi * bn + bj0;
            const size_t t1  = (size_t)bi * bn + bj1;

            const HVX_Vector v_swa = hf_load_u(s->col_scale + nb0);
            const HVX_Vector v_wsa = s->col_wsum ? hf_load_u(s->col_wsum + nb0) : Q6_V_vzero();
            const HVX_Vector v_swb = has_b ? hf_load_u(s->col_scale + nb1) : Q6_V_vzero();
            const HVX_Vector v_wsb = (has_b && s->col_wsum) ? hf_load_u(s->col_wsum + nb1) : Q6_V_vzero();

            const uint8_t *ca = s->vtcm_c + t0 * 8192u;
            const uint8_t *cb = s->vtcm_c + t1 * 8192u;
            uint32_t cached_key = 0xFFFFFFFFu;
            HVX_Vector vla[4], vlb[4];

            for (uint32_t rg = 0u; rg < 16u; ++rg) {
                const uint32_t rm0 = mb + (rg << 2);
                if (rm0 >= s->M_orig) break;
                HVX_Vector vra[4], vrb[4];
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(ca + 0u))[rg],    ((const HVX_Vector *)(ca + 2048u))[rg],
                                       ((const HVX_Vector *)(ca + 4096u))[rg], ((const HVX_Vector *)(ca + 6144u))[rg],
                                       &vra[0], &vra[1], &vra[2], &vra[3]);
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(cb + 0u))[rg],    ((const HVX_Vector *)(cb + 2048u))[rg],
                                       ((const HVX_Vector *)(cb + 4096u))[rg], ((const HVX_Vector *)(cb + 6144u))[rg],
                                       &vrb[0], &vrb[1], &vrb[2], &vrb[3]);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t r = rm0 + q;
                    if (r >= s->M_orig) break;
                    const uint32_t idx = r - r_base;
                    HVX_Vector yoa = hf_sp_dequant_vec(vra[q], v_swa, v_wsa, hf_sp_sa_hi[idx], hf_sp_zp_hi[idx]);
                    HVX_Vector yob = has_b
                        ? hf_sp_dequant_vec(vrb[q], v_swb, v_wsb, hf_sp_sa_hi[idx], hf_sp_zp_hi[idx])
                        : Q6_V_vzero();
                    if (has_lo) {
                        const int16_t ls = hf_sp_row_to_lo[idx];
                        if (ls >= 0) {
                            const uint32_t uls   = (uint32_t)ls;
                            const uint32_t lo_bi = uls >> 6;
                            const uint32_t lo_rg = (uls >> 2) & 15u;
                            const uint32_t lo_q  = uls & 3u;
                            const uint32_t key   = (lo_bi << 4) | lo_rg;
                            if (key != cached_key) {
                                const size_t lt0  = (size_t)(bm_hi + lo_bi) * bn + bj0;
                                const uint8_t *la = s->vtcm_c + lt0 * 8192u;
                                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(la + 0u))[lo_rg],    ((const HVX_Vector *)(la + 2048u))[lo_rg],
                                                       ((const HVX_Vector *)(la + 4096u))[lo_rg], ((const HVX_Vector *)(la + 6144u))[lo_rg],
                                                       &vla[0], &vla[1], &vla[2], &vla[3]);
                                if (has_b) {
                                    const uint8_t *lb = s->vtcm_c + (lt0 + 1u) * 8192u;
                                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(lb + 0u))[lo_rg],    ((const HVX_Vector *)(lb + 2048u))[lo_rg],
                                                           ((const HVX_Vector *)(lb + 4096u))[lo_rg], ((const HVX_Vector *)(lb + 6144u))[lo_rg],
                                                           &vlb[0], &vlb[1], &vlb[2], &vlb[3]);
                                }
                                cached_key = key;
                            }
                            const float sal = hf_sp_sa_lo[uls];
                            const uint32_t zpl = hf_sp_zp_lo[uls];
                            yoa = Q6_Vsf_vadd_VsfVsf(yoa, hf_sp_dequant_vec(vla[lo_q], v_swa, v_wsa, sal, zpl));
                            if (has_b) {
                                yob = Q6_Vsf_vadd_VsfVsf(yob, hf_sp_dequant_vec(vlb[lo_q], v_swb, v_wsb, sal, zpl));
                            }
                        }
                    }
                    if (has_b) {
                        HVX_Vector pk = s->c_is_bf16 ? hf_f32pair_to_seq_bf16_rne(yoa, yob)
                                                     : hf_f32pair_to_seq_f16(yoa, yob);
                        hf_store_u(s->c_f16 + (size_t)r * s->N + nb0, pk);
                    } else {
                        uint8_t tmp[128] __attribute__((aligned(128)));
                        *(HVX_Vector *)tmp = s->c_is_bf16 ? hf_f32pair_to_seq_bf16_rne(yoa, Q6_V_vzero())
                                                          : hf_f32pair_to_seq_f16(yoa, Q6_V_vzero());
                        memcpy(s->c_f16 + (size_t)r * s->N + nb0, tmp, 64u);
                    }
                }
            }
        }
        return;
    }

    const uint32_t tot = bm_hi * bn;
    for (uint32_t t = ith; t < tot; t += nth) {
        const uint32_t bi = hf_sp_div31(t, s->rcp_bn);
        const uint32_t bj = t - bi * bn;
        const uint32_t mb = (s->m0 + bi) * 64u;
        const uint32_t nb = (s->n0 + bj) * 32u;
        if (nb >= s->N) continue;
        const HVX_Vector v_sw = hf_load_u(s->col_scale + nb);
        const HVX_Vector v_ws = s->col_wsum ? hf_load_u(s->col_wsum + nb) : Q6_V_vzero();
        const uint8_t *ct = s->vtcm_c + (size_t)t * 8192u;
        const HVX_Vector *o0 = (const HVX_Vector *)(ct + 0u),    *o1 = (const HVX_Vector *)(ct + 2048u);
        const HVX_Vector *o2 = (const HVX_Vector *)(ct + 4096u), *o3 = (const HVX_Vector *)(ct + 6144u);
        uint32_t cached_key = 0xFFFFFFFFu;
        HVX_Vector vl[4];

        for (uint32_t rg = 0u; rg < 16u; ++rg) {
            const uint32_t rm0 = mb + (rg << 2);
            if (rm0 >= s->M_orig) break;
            HVX_Vector vr[4];
            hf_hvx_unpack_4bank_rg(o0[rg], o1[rg], o2[rg], o3[rg], &vr[0], &vr[1], &vr[2], &vr[3]);
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t r = rm0 + q;
                if (r >= s->M_orig) break;
                const uint32_t idx = r - r_base;
                HVX_Vector vo = hf_sp_dequant_vec(vr[q], v_sw, v_ws, hf_sp_sa_hi[idx], hf_sp_zp_hi[idx]);
                if (has_lo) {
                    const int16_t ls = hf_sp_row_to_lo[idx];
                    if (ls >= 0) {
                        const uint32_t uls   = (uint32_t)ls;
                        const uint32_t lo_bi = uls >> 6;
                        const uint32_t lo_rg = (uls >> 2) & 15u;
                        const uint32_t lo_q  = uls & 3u;
                        const uint32_t key   = (lo_bi << 4) | lo_rg;
                        if (key != cached_key) {
                            const size_t lt  = (size_t)(bm_hi + lo_bi) * bn + bj;
                            const uint8_t *cl = s->vtcm_c + lt * 8192u;
                            hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(cl + 0u))[lo_rg],    ((const HVX_Vector *)(cl + 2048u))[lo_rg],
                                                   ((const HVX_Vector *)(cl + 4096u))[lo_rg], ((const HVX_Vector *)(cl + 6144u))[lo_rg],
                                                   &vl[0], &vl[1], &vl[2], &vl[3]);
                            cached_key = key;
                        }
                        vo = Q6_Vsf_vadd_VsfVsf(vo, hf_sp_dequant_vec(vl[lo_q], v_sw, v_ws, hf_sp_sa_lo[uls], hf_sp_zp_lo[uls]));
                    }
                }
                if (!s->c_is_f16) {
                    hf_store_u(s->c_f32 + (size_t)r * s->N + nb, vo);
                } else {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    *(HVX_Vector *)tmp = s->c_is_bf16
                        ? hf_f32pair_to_seq_bf16_rne(vo, Q6_V_vzero())
                        : hf_f32pair_to_seq_f16(vo, Q6_V_vzero());
                    memcpy(s->c_f16 + (size_t)r * s->N + nb, tmp, 64u);
                }
            }
        }
    }
}

static inline size_t hf_sp_vtcm_bytes(
    uint32_t bm, uint32_t bn, uint32_t kt,
    bool use_db, bool use_pipe, bool use_stagger
) {
    const size_t b_col_b = (size_t)kt * 1024u;
    const size_t sz_b    = HF_ALIGN_UP((size_t)bn * b_col_b, 2048u);
    const size_t sz_a1   = HF_ALIGN_UP((size_t)bm * (size_t)kt * 2048u, 2048u);
    const size_t sz_c1   = HF_ALIGN_UP((size_t)bm * (size_t)bn * 8192u, 2048u);
    const size_t b_tot   = use_db ? (hf_stagger_2k(sz_b, use_stagger) + sz_b) : sz_b;
    const size_t c_tot   = use_pipe ? (hf_stagger_2k(sz_c1, use_stagger) + sz_c1) : sz_c1;
    return 4096u + b_tot + sz_a1 + c_tot;
}

static bool hf_sp_pick_tile(
    size_t vtcm_size, uint32_t mt, uint32_t nt_blk, uint32_t kt,
    bool use_db, bool use_pipe, bool prefer_even_bn,
    uint32_t *out_tmax, uint32_t *out_bn
) {
    const size_t lim      = hf_vtcm_safe_limit(vtcm_size);
    const size_t avail    = (lim > 4096u) ? (lim - 4096u) : 0u;
    const size_t b_col_b  = (size_t)kt * 1024u;

    const uint32_t mt2    = HF_MIN(HF_MAX(mt * 2u + 1u, 3u), HF_SPARSE_MAX_BM_64);
    const uint32_t bm_cap = mt2;
    const uint32_t min_bn = HF_MIN(nt_blk, 2u);

    uint32_t best_bm = 0u, best_bn = 0u;
    uint64_t best_cost = ~0ULL;

    for (uint32_t bm_try = bm_cap; bm_try >= 1u; --bm_try) {
        const size_t sz_a_try = HF_ALIGN_UP((size_t)bm_try * (size_t)kt * 2048u, 2048u);
        if (sz_a_try >= avail) continue;
        const size_t rem_v = avail - sz_a_try;
        const size_t per_n = (use_db ? 2u : 1u) * b_col_b + (use_pipe ? 2u : 1u) * (size_t)bm_try * 8192u;
        uint32_t bn = per_n ? hf_sp_udiv_scalar((uint32_t)(rem_v >> 10), (uint32_t)(per_n >> 10)) : 0u;
        if (bn > nt_blk) bn = nt_blk;
        while (bn > 0u && hf_sp_vtcm_bytes(bm_try, bn, kt, use_db, use_pipe, false) > lim) bn--;
        if (prefer_even_bn && (bn & 1u) != 0u && bn > 2u && bn < nt_blk) bn--;
        if (bn < min_bn && bm_try > 1u) continue;
        if (bn < 1u) continue;

        const uint32_t eff_hi    = (bm_try >= 4u) ? (bm_try - 1u) : bm_try;
        const uint32_t ns        = hf_sp_udiv_scalar(mt + eff_hi - 1u, eff_hi);
        const uint32_t S         = hf_sp_udiv_scalar(nt_blk + bn - 1u, bn);
        const uint64_t pass_cost = (uint64_t)ns * (uint64_t)nt_blk * (uint64_t)b_col_b;
        const uint64_t step_cost = (uint64_t)ns * (uint64_t)S * 65536ULL;
        const uint64_t tot_cost  = pass_cost + step_cost;
        if (tot_cost < best_cost || (tot_cost == best_cost && bm_try > best_bm)) {
            best_cost = tot_cost;
            best_bm   = bm_try;
            best_bn   = bn;
        }
    }
    if (best_bm == 0u || best_bn == 0u) return false;
    *out_tmax = best_bm;
    *out_bn   = best_bn;
    return true;
}

static void hf_sp_pack_elastic_strip(
    hf_sp_ctx_t *s, uint32_t m_start, uint8_t *vb_free,
    uint32_t *out_bm_hi, uint32_t *out_bm_lo, uint32_t *out_n_lo_real
) {
    hf_env_t *env       = s->env;
    const uint32_t mt   = s->mt;
    const uint32_t tmax = s->t_max;
    const size_t t_step = (size_t)s->kt * 2048u;

    uint32_t hi_tiles  = 0u;
    uint32_t n_lo      = 0u;
    uint32_t n_lo_real = 0u;
    uint32_t lo_tiles  = 0u;
    uint32_t m_cur     = m_start;

    s->m0 = m_start;

    while (m_cur < mt) {
        const uint32_t free_t = tmax - hi_tiles - lo_tiles;
        uint32_t k = 0u;
        uint8_t *tmp_ptr = NULL;

        if (free_t >= 3u) {
            const uint32_t k_max = hf_sp_div31(free_t, hf_sp_rcp31_lut[3]);
            k = HF_MIN(mt - m_cur, k_max);
            tmp_ptr = s->vtcm_a + (size_t)(hi_tiles + k) * t_step;
        } else if (free_t == 2u && vb_free != NULL) {
            k = 1u;
            tmp_ptr = vb_free;
        } else {
            break;
        }

        s->batch_m0    = m_cur;
        s->batch_hi0   = hi_tiles;
        s->batch_k     = k;
        s->vtcm_lo_tmp = tmp_ptr;
        env->run_hvx(env, hf_sp_pack_batch_hilo, s);

        const uint32_t n_rows = k << 6;
        const uint32_t s_base = hi_tiles << 6;
        uint32_t n_new = 0u;
        for (uint32_t lr = 0u; lr < n_rows; ++lr) {
            hf_sp_row_to_lo[s_base + lr] = -1;
            if (hf_sp_batch_outl[lr]) ++n_new;
        }
        if (n_new > 0u) {
            const uint32_t lo_start = (n_lo + 3u) & ~3u;
            for (uint32_t p = n_lo; p < lo_start; ++p) {
                hf_sp_sa_lo[p]      = 0.0f;
                hf_sp_zp_lo[p]      = 0u;
                hf_sp_lo_src_row[p] = 0u;
            }
            uint32_t lo_pos = lo_start;
            for (uint32_t lr = 0u; lr < n_rows; ++lr) {
                if (hf_sp_batch_outl[lr]) {
                    hf_sp_row_to_lo[s_base + lr] = (int16_t)lo_pos;
                    hf_sp_sa_lo[lo_pos]          = hf_sp_batch_sal[lr];
                    hf_sp_zp_lo[lo_pos]          = hf_sp_batch_zpl[lr];
                    hf_sp_lo_src_row[lo_pos]     = (uint16_t)lr;
                    ++lo_pos;
                }
            }
            n_lo       = lo_pos;
            n_lo_real += n_new;
            lo_tiles   = (n_lo + 63u) >> 6;

            s->lo_g_beg   = lo_start >> 2;
            s->lo_g_end   = (n_lo + 3u) >> 2;
            s->lo_n_valid = n_lo;
            env->run_hvx(env, hf_sp_pack_lo_from_vtcm_tmp, s);
        }

        hi_tiles += k;
        m_cur    += k;
    }

    *out_bm_hi     = hi_tiles;
    *out_bm_lo     = lo_tiles;
    *out_n_lo_real = n_lo_real;
}

static int hf_run_sparse_w8a8x2(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (!d->m || !d->n || !d->k || (d->k & 127u) != 0u || d->k > HF_MAX_K_SCR || d->m > HF_SPARSE_MAX_M) {
        return -12;
    }

    float span_thresh = HF_SPARSE_DEFAULT_SPAN_TH;
    if (d->param[2] > 1u) {
        float cand = 0.0f;
        memcpy(&cand, &d->param[2], 4);
        if (cand >= 1.0f && cand <= 1000.0f) span_thresh = cand;
    }

    const bool a_is_bf16_rot   = (d->flags & (HF_FLAG_A_IS_BF16_ROT | HF_FLAG_EXT_F23_OUT_BF16_ROT)) != 0u;
    const bool a_is_scaled_f16 = (!a_is_bf16_rot) &&
                                 ((d->flags & (HF_FLAG_A_IS_SCALED_FP16 | HF_FLAG_EXT_F23_OUT_SCALED_FP16)) != 0u);
#ifdef HF_FLAG_EXT_QKV_BF16
    const bool c_is_bf16       = (d->flags & HF_FLAG_EXT_QKV_BF16) != 0u;
#else
    const bool c_is_bf16       = false;
#endif
    const bool c_is_f16        = c_is_bf16 || ((d->flags & HF_FLAG_EXT_C_IS_F16) != 0u);
    const bool use_db          = ((d->flags & HF_FLAG_USE_DMA_B) != 0u) && (env->n_dma > 0u) && (env->dma_start != NULL);
    const bool use_pipe        = use_db && (env->hmx_start != NULL) && (env->hmx_wait != NULL);
    const bool use_swap        = (d->flags & HF_FLAG_USE_SWAPACC) != 0u;
    const uint32_t mt          = (d->m + 63u) >> 6;
    const uint32_t kt          = d->k >> 5;
    const uint32_t nt_blk      = (d->n + 31u) >> 5;
    const uint64_t aux1        = hf_desc_get_aux_va1(d);

    uint32_t t_max = 1u, bn = 1u;
    if (!hf_sp_pick_tile(env->vtcm_size, mt, nt_blk, kt, use_db, use_pipe, c_is_f16, &t_max, &bn)) {
        return -14;
    }
    if (t_max < 2u) return -14;

    const bool weight_res = use_pipe && (nt_blk <= bn);
    const bool alloc_db_b = use_db && !weight_res;
    const size_t lim      = hf_vtcm_safe_limit(env->vtcm_size);
    const bool use_stg    = (hf_sp_vtcm_bytes(t_max, bn, kt, alloc_db_b, use_pipe, true) <= lim);

    uint8_t *vtcm = env->vtcm_base;
    uint8_t *vs0 = vtcm + 0u, *vs1 = vtcm + 256u, *vs2 = vtcm + 512u, *vs3 = vtcm + 768u;
    hf_hmx_init_scale_int_zb(vs0, 0u);  hf_hmx_init_scale_int_zb(vs1, 8u);
    hf_hmx_init_scale_int_zb(vs2, 16u); hf_hmx_init_scale_int_zb(vs3, 24u);

    const size_t sz_b  = HF_ALIGN_UP((size_t)bn * (size_t)kt * 1024u, 2048u);
    const size_t sz_a1 = HF_ALIGN_UP((size_t)t_max * (size_t)kt * 2048u, 2048u);
    const size_t sz_c1 = HF_ALIGN_UP((size_t)t_max * (size_t)bn * 8192u, 2048u);
    const size_t st_b  = hf_stagger_2k(sz_b, alloc_db_b && use_stg);
    const size_t st_c  = hf_stagger_2k(sz_c1, use_pipe && use_stg);

    uint8_t *p   = vtcm + 4096u;
    uint8_t *vb0 = p; p += alloc_db_b ? st_b : sz_b;
    uint8_t *vb1 = alloc_db_b ? p : vb0; if (alloc_db_b) p += sz_b;
    uint8_t *va0 = p; p += sz_a1;
    uint8_t *vc0 = p; p += use_pipe ? st_c : sz_c1;
    uint8_t *vc1 = use_pipe ? p : vc0; if (use_pipe) p += sz_c1;
    const size_t vtcm_used = (size_t)(p - vtcm);
    if (vtcm_used > env->vtcm_size) return -15;

    const bool can_use_vb_tmp = alloc_db_b && (sz_b >= (size_t)kt * 2048u);
    if (t_max < 3u && !can_use_vb_tmp) return -14;

    hf_sp_ctx_t s;
    memset(&s, 0, sizeof(s));
    s.env             = env;
    s.a_f32           = (const float *)(uintptr_t)d->va_a;
    s.a_f16           = (const uint16_t *)(uintptr_t)d->va_a;
    s.row_scale       = (a_is_scaled_f16 && aux1) ? (const float *)(uintptr_t)aux1 : NULL;
    s.b_ptr           = (const uint8_t *)(uintptr_t)d->va_b;
    s.c_f32           = (float *)(uintptr_t)d->va_c;
    s.c_f16           = (uint16_t *)(uintptr_t)d->va_c;
    s.col_scale       = (const float *)(uintptr_t)d->va_scale;
    s.col_wsum        = d->va_wsum ? (const int32_t *)(uintptr_t)d->va_wsum : NULL;
    s.inv_fold        = d->va_fold ? (const float *)(uintptr_t)d->va_fold : NULL;
    s.vs0 = vs0; s.vs1 = vs1; s.vs2 = vs2; s.vs3 = vs3;
    s.vtcm_b = vb0; s.vtcm_b_pf = vb1; s.vtcm_a = va0; s.vtcm_c = vc0;
    s.M_orig          = d->m;
    s.N               = d->n;
    s.K               = d->k;
    s.mt              = mt;
    s.nt_blk          = nt_blk;
    s.kt              = kt;
    s.t_max           = t_max;
    s.bn              = bn;
    s.rcp_bn          = hf_sp_compute_rcp31(bn);
    s.rcp_bn64        = (bn >= 2u) ? hf_sp_compute_rcp31(bn >> 1) : 0x80000000u;
    s.span2_div_k     = (span_thresh * span_thresh) * hf_rcp_pos_f32_exact((float)d->k);
    s.a_is_f16        = a_is_scaled_f16 || ((d->flags & HF_FLAG_A_IS_F32) == 0u);
    s.a_is_bf16_rot   = a_is_bf16_rot;
    s.a_is_scaled_f16 = a_is_scaled_f16;
    s.c_is_f16        = c_is_f16;
    s.c_is_bf16       = c_is_bf16;
    s.use_h32         = (!a_is_bf16_rot) && (d->rot_mode == HF_ROT_FWHT32) && ((d->flags & HF_FLAG_A_PREROTATED) == 0u);
    s.has_fold        = (!a_is_bf16_rot) && ((d->flags & HF_FLAG_HAS_FOLD) != 0u) && (d->va_fold != 0u);
    s.use_dma         = use_db;
    s.use_swap        = use_swap;

    const uint32_t iters = d->iters ? d->iters : 1u;
    const uint32_t S     = hf_sp_udiv_scalar(nt_blk + bn - 1u, bn);
    uint32_t n_sp_total  = 0u;
    uint32_t first_bm_hi = 0u;
    uint32_t total_lo_t  = 0u;

    for (uint32_t it = 0u; it < iters; ++it) {
        n_sp_total = 0u;
        total_lo_t = 0u;
        first_bm_hi = 0u;

        if (weight_res) {
            hf_sp_ctx_t s_dma = s;
            s_dma.pf_n0 = 0u; s_dma.pf_bn = nt_blk; s_dma.vtcm_b_pf = vb0;
            env->dma_start(env, hf_sp_dma_b, &s_dma);

            uint32_t m_cur = 0u;
            uint32_t bm_hi = 0u, bm_lo = 0u, n_lo_r = 0u;
            hf_sp_pack_elastic_strip(&s, 0u, NULL, &bm_hi, &bm_lo, &n_lo_r);
            env->dma_wait(env);
            if (bm_hi == 0u) return -14;
            first_bm_hi = bm_hi;
            n_sp_total += n_lo_r;
            total_lo_t += bm_lo;

            for (;;) {
                hf_sp_ctx_t s_hmx = s;
                s_hmx.m0 = m_cur; s_hmx.bm_hi = bm_hi; s_hmx.bm_lo = bm_lo;
                s_hmx.n0 = 0u; s_hmx.bn = nt_blk;
                s_hmx.rcp_bn = hf_sp_compute_rcp31(nt_blk);
                s_hmx.rcp_bn64 = (nt_blk >= 2u) ? hf_sp_compute_rcp31(nt_blk >> 1) : 0x80000000u;
                s_hmx.vtcm_b = vb0; s_hmx.vtcm_c = vc0;
                env->run_hmx(env, hf_sp_hmx_run, &s_hmx);
                env->run_hvx(env, hf_sp_unpack_c, &s_hmx);
                m_cur += bm_hi;
                if (m_cur >= mt) break;
                hf_sp_pack_elastic_strip(&s, m_cur, NULL, &bm_hi, &bm_lo, &n_lo_r);
                if (bm_hi == 0u) return -14;
                n_sp_total += n_lo_r;
                total_lo_t += bm_lo;
            }
        } else if (use_pipe) {
            uint8_t *vb_arr[2] = { vb0, vb1 };
            uint8_t *vc_arr[2] = { vc0, vc1 };
            hf_sp_ctx_t s_dma, s_hmx, s_unp_c;

            s_dma = s;
            s_dma.pf_n0 = 0u; s_dma.pf_bn = HF_MIN(bn, nt_blk); s_dma.vtcm_b_pf = vb_arr[0];
            env->dma_start(env, hf_sp_dma_b, &s_dma);

            uint32_t m_cur = 0u;
            uint32_t bm_hi = 0u, bm_lo = 0u, n_lo_r = 0u;
            hf_sp_pack_elastic_strip(&s, 0u, can_use_vb_tmp ? vb_arr[1] : NULL, &bm_hi, &bm_lo, &n_lo_r);
            env->dma_wait(env);
            if (bm_hi == 0u) return -14;
            first_bm_hi = bm_hi;
            n_sp_total += n_lo_r;
            total_lo_t += bm_lo;

            uint32_t gstep = 0u;
            while (m_cur < mt) {
                const bool has_next_strip = (m_cur + bm_hi < mt);
                for (uint32_t n_step = 0u; n_step < S; ++n_step, ++gstep) {
                    const uint32_t p_idx  = gstep & 1u;
                    const uint32_t n_idx  = p_idx ^ 1u;
                    const uint32_t n0     = n_step * bn;
                    const uint32_t cur_bn = HF_MIN(bn, nt_blk - n0);

                    s_hmx = s;
                    s_hmx.m0 = m_cur; s_hmx.bm_hi = bm_hi; s_hmx.bm_lo = bm_lo;
                    s_hmx.n0 = n0; s_hmx.bn = cur_bn;
                    if (cur_bn != bn) {
                        s_hmx.rcp_bn   = hf_sp_compute_rcp31(cur_bn);
                        s_hmx.rcp_bn64 = (cur_bn >= 2u) ? hf_sp_compute_rcp31(cur_bn >> 1) : 0x80000000u;
                    }
                    s_hmx.vtcm_b = vb_arr[p_idx];
                    s_hmx.vtcm_c = vc_arr[p_idx];
                    env->hmx_start(env, hf_sp_hmx_run, &s_hmx);

                    const bool is_last_n = (n_step + 1u == S);
                    const bool has_next  = (!is_last_n) || has_next_strip;
                    if (has_next) {
                        const uint32_t n1_step = is_last_n ? 0u : (n_step + 1u);
                        s_dma = s;
                        s_dma.pf_n0 = n1_step * bn;
                        s_dma.pf_bn = HF_MIN(bn, nt_blk - s_dma.pf_n0);
                        s_dma.vtcm_b_pf = vb_arr[n_idx];
                        env->dma_start(env, hf_sp_dma_b, &s_dma);
                    }

                    if (n_step > 0u) {
                        env->run_hvx(env, hf_sp_unpack_c, &s_unp_c);
                    }

                    if (has_next) env->dma_wait(env);
                    env->hmx_wait(env);
                    s_unp_c = s_hmx;

                    if (is_last_n) {
                        env->run_hvx(env, hf_sp_unpack_c, &s_unp_c);
                        m_cur += bm_hi;
                        if (m_cur < mt) {

                            hf_sp_pack_elastic_strip(&s, m_cur, can_use_vb_tmp ? vb_arr[p_idx] : NULL,
                                                     &bm_hi, &bm_lo, &n_lo_r);
                            if (bm_hi == 0u) return -14;
                            n_sp_total += n_lo_r;
                            total_lo_t += bm_lo;
                        }
                    }
                }
            }
        } else {
            uint32_t m_cur = 0u;
            while (m_cur < mt) {
                uint32_t bm_hi = 0u, bm_lo = 0u, n_lo_r = 0u;
                hf_sp_pack_elastic_strip(&s, m_cur, can_use_vb_tmp ? vb1 : NULL, &bm_hi, &bm_lo, &n_lo_r);
                if (bm_hi == 0u) return -14;
                if (first_bm_hi == 0u) first_bm_hi = bm_hi;
                n_sp_total += n_lo_r;
                total_lo_t += bm_lo;
                s.m0 = m_cur; s.bm_hi = bm_hi; s.bm_lo = bm_lo;
                for (uint32_t n0 = 0u; n0 < nt_blk; n0 += bn) {
                    s.n0 = n0; s.bn = HF_MIN(bn, nt_blk - n0);
                    s.rcp_bn   = hf_sp_compute_rcp31(s.bn);
                    s.rcp_bn64 = (s.bn >= 2u) ? hf_sp_compute_rcp31(s.bn >> 1) : 0x80000000u;
                    env->run_hvx(env, hf_sp_load_b_sync, &s);
                    env->run_hmx(env, hf_sp_hmx_run, &s);
                    env->run_hvx(env, hf_sp_unpack_c, &s);
                }
                m_cur += bm_hi;
            }
        }
    }

    if (st) {
        st->route_taken = HF_ROUTE_HMX_DUAL_ACT;
        st->feat_used   = HF_FEAT_HMX_INT8 |
                          (s.use_h32 ? HF_FEAT_HVX_FWHT32_0Q : 0u) |
                          (use_swap ? HF_FEAT_HMX_SWAPACC : 0u);
        st->ops_done    = 2ULL * (uint64_t)(d->m + n_sp_total) * d->n * d->k * iters;
        st->bytes_moved = (uint64_t)nt_blk * kt * 1024ULL * iters;
        st->extra[0]    = first_bm_hi * 64u;
        st->extra[1]    = bn * 32u;
        st->extra[2]    = (n_sp_total & 0xFFFFu) | ((total_lo_t & 0xFFu) << 16) | (use_db ? 0x04000000u : 0x03000000u);
        st->extra[3]    = (uint32_t)vtcm_used;
    }
    return 0;
}

#endif
