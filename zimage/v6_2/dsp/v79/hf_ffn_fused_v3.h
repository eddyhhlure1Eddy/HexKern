#ifndef HF_FFN_FUSED_V3_H
#define HF_FFN_FUSED_V3_H

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_hw_primitives.h"
#include "hextriton_gen_policy.h"
#include "hf_lut_v2_proto.h"
#include "hf_kernels_front_a.h"

static float             hf_f23_tmin[HF_MAX_W][HF_MAX_M_STRIP] __attribute__((aligned(128)));
static float             hf_f23_tmax[HF_MAX_W][HF_MAX_M_STRIP] __attribute__((aligned(128)));
static volatile uint32_t hf_f23_strip_spike = 0u;

static inline void hf_f23_strip_reset(uint32_t n_hvx, uint32_t rows, bool need_minmax) {
    hf_f23_strip_spike = 0u;
    if (!need_minmax) return;
    if (rows > HF_MAX_M_STRIP) rows = HF_MAX_M_STRIP;
    const uint32_t nw = (n_hvx < HF_MAX_W) ? n_hvx : HF_MAX_W;
    for (uint32_t w = 0u; w < nw; ++w) {
        for (uint32_t i = 0u; i < rows; ++i) {
            hf_f23_tmin[w][i] =  1e30f;
            hf_f23_tmax[w][i] = -1e30f;
        }
    }
}

static inline void hf_f23_strip_commit_minmax(uint32_t n_hvx, uint32_t r_base, uint32_t rows, float *row_minmax) {
    if (!row_minmax) return;
    if (rows > HF_MAX_M_STRIP) rows = HF_MAX_M_STRIP;
    const uint32_t nw = (n_hvx < HF_MAX_W) ? n_hvx : HF_MAX_W;
    for (uint32_t i = 0u; i < rows; ++i) {
        float mn = 1e30f, mx = -1e30f;
        for (uint32_t w = 0u; w < nw; ++w) {
            if (hf_f23_tmin[w][i] < mn) mn = hf_f23_tmin[w][i];
            if (hf_f23_tmax[w][i] > mx) mx = hf_f23_tmax[w][i];
        }
        row_minmax[2u * (r_base + i) + 0u] = mn;
        row_minmax[2u * (r_base + i) + 1u] = mx;
    }
}

typedef struct {
    hf_env_t       *env;
    const float    *a_f32;
    const uint16_t *a_f16;
    const uint8_t  *b1_ptr, *b3_ptr;
    float          *c_f32;
    uint16_t       *c_f16;
    const float    *inv_fold_w2;
    float          *row_minmax;
    float          *row_scale;
    const float    *col_scale1, *col_scale3;
    const int32_t  *col_wsum1,  *col_wsum3;
    const float    *inv_fold1,  *inv_fold3;
    uint8_t        *vs0, *vs1, *vs2, *vs3;

    uint8_t        *vtcm_b1, *vtcm_b3;
    uint8_t        *vtcm_b1_pf, *vtcm_b3_pf;
    uint8_t        *vtcm_p1_pf, *vtcm_p3_pf;
    uint8_t        *vtcm_a1, *vtcm_a1_lo;
    uint8_t        *vtcm_a3, *vtcm_a3_lo;
    uint8_t        *vtcm_c1, *vtcm_c1_lo;
    uint8_t        *vtcm_c3, *vtcm_c3_lo;

    const uint8_t  *lut1_128b, *lut3_128b;
    uint32_t        M, N, K, mt, nt_blk, kt;
    uint32_t        m0, bm, n0, bn;
    uint32_t        pf_n0, pf_bn;
    uint32_t        a_slot;
    uint32_t        pack_g0, pack_g1;
    uint32_t        src_btb, hmx_btb, fmt;
    bool            a_is_f16;
    bool            c_is_f16;
    bool            out_bf16_rot;
    bool            out_scaled_f16;
    bool            is_vlut1;
    bool            is_vlut2;
    bool            is_mulscale_m8;
    bool            two_segs_64_w1;
    bool            two_segs_64_w3;
    bool            is_int4_1x;
    bool            is_int4_2x;
    bool            use_h32;
    bool            has_fold1;
    bool            has_fold3;
    bool            shared_act;
    bool            dual_act;
    bool            use_dma;
    bool            use_swap;
} hf_f23_ctx_t;

static void hf_dma_f23_w13(uint32_t ith, uint32_t nth, void *arg) {
    hf_f23_ctx_t *s = (hf_f23_ctx_t *)arg;
    const size_t off   = (size_t)s->pf_n0 * s->kt * s->src_btb;
    const size_t total = (size_t)s->pf_bn * s->kt * s->src_btb;
    uint8_t *d1 = (s->is_vlut1 || s->is_vlut2 || s->is_mulscale_m8) ? s->vtcm_p1_pf : s->vtcm_b1_pf;
    uint8_t *d3 = (s->is_vlut1 || s->is_vlut2 || s->is_mulscale_m8) ? s->vtcm_p3_pf : s->vtcm_b3_pf;

    const hf_dma_seg_t segs[2] = {
        { d1, s->b1_ptr + off, total },
        { d3, s->b3_ptr + off, total }
    };
    hf_copy_b_chain(s->env, ith, nth, segs, 2u, true, true);
}

static inline uint32_t hf_f23_div_nth_exact(uint32_t x, uint32_t nth) {
    if (nth == 8u) return x >> 3;
    if (nth == 6u) return (uint32_t)(((uint64_t)x * 0xAAAAAAABULL) >> 34);
    if (nth == 4u) return x >> 2;
    if (nth == 2u) return x >> 1;
    if (nth == 1u) return x;
    return x / nth;
}

static inline void hf_f23_unpack_nf4_vlut32(
    uint8_t * __restrict dst_hmx_i8,
    const uint8_t * __restrict src_512b,
    size_t n_tiles,
    HVX_Vector v_lut,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const uint32_t total_pvecs = (uint32_t)(n_tiles * 4u);
    const uint32_t base = hf_f23_div_nth_exact(total_pvecs * ith, nth);
    const uint32_t end  = hf_f23_div_nth_exact(total_pvecs * (ith + 1u), nth);
    const HVX_Vector * __restrict p_in  = (const HVX_Vector *)src_512b + base;
    HVX_Vector       * __restrict w_out = (HVX_Vector *)dst_hmx_i8 + (size_t)base * 2u;
    const uint32_t cnt = end - base;
    uint32_t i = 0u;
    for (; i + 1u < cnt; i += 2u) {
        HVX_Vector vp0 = p_in[i + 0u];
        HVX_Vector vp1 = p_in[i + 1u];
        HVX_Vector lo0 = Q6_V_vand_VV(vp0, v_m0f);
        HVX_Vector hi0 = Q6_Vub_vlsr_VubR(vp0, 4);
        HVX_Vector lo1 = Q6_V_vand_VV(vp1, v_m0f);
        HVX_Vector hi1 = Q6_Vub_vlsr_VubR(vp1, 4);
        w_out[2u * i + 0u] = Q6_Vb_vlut32_VbVbI(lo0, v_lut, 0);
        w_out[2u * i + 1u] = Q6_Vb_vlut32_VbVbI(hi0, v_lut, 0);
        w_out[2u * i + 2u] = Q6_Vb_vlut32_VbVbI(lo1, v_lut, 0);
        w_out[2u * i + 3u] = Q6_Vb_vlut32_VbVbI(hi1, v_lut, 0);
    }
    if (i < cnt) {
        HVX_Vector vp  = p_in[i];
        HVX_Vector vlo = Q6_V_vand_VV(vp, v_m0f);
        HVX_Vector vhi = Q6_Vub_vlsr_VubR(vp, 4);
        w_out[2u * i + 0u] = Q6_Vb_vlut32_VbVbI(vlo, v_lut, 0);
        w_out[2u * i + 1u] = Q6_Vb_vlut32_VbVbI(vhi, v_lut, 0);
    }
}

static inline void hf_f23_unpack_one_vlut(
    uint8_t *dst, const uint8_t *src, uint32_t bn_cols, uint32_t kt,
    const uint8_t *lut_128b, bool is_vlut2, bool is_mulscale_m8, bool two_segs_64,
    uint32_t ith, uint32_t nth
) {
    const HVX_Vector v_lut = *(const HVX_Vector *)lut_128b;
    const size_t n_tiles = (size_t)bn_cols * kt;
    if (is_mulscale_m8) {
        const size_t ng4       = (size_t)kt / 4u;
        const size_t src_col_b = (size_t)kt * 544u;
        const size_t nib_col_b = (size_t)kt * 512u;
        const size_t dst_col_b = (size_t)kt * 1024u;
        for (uint32_t j = 0u; j < bn_cols; ++j) {
            const uint8_t *col_src = src + (size_t)j * src_col_b;
            uint8_t       *col_dst = dst + (size_t)j * dst_col_b;
            hf_hw_unpack_vlut4_mulscale_m8_g32_v2(
                col_dst, col_src, col_src + nib_col_b, ng4, v_lut, (ith + j) % nth, nth);
        }
    } else if (is_vlut2) {
        if (two_segs_64) {
            hf_hw_unpack_vlut4_2lvl_64_compat_v2(dst, src, n_tiles / 4u, v_lut, ith, nth);
        } else {
            hf_hw_unpack_vlut4_2lvl_128_compat_v2(dst, src, n_tiles / 4u, v_lut, ith, nth);
        }
    } else {
        hf_f23_unpack_nf4_vlut32(dst, src, n_tiles, v_lut, ith, nth);
    }
}

static void hf_hvx_f23_unpack_b_staged(uint32_t ith, uint32_t nth, void *arg) {
    hf_f23_ctx_t *s = (hf_f23_ctx_t *)arg;
    const uint32_t ith3 = (nth > 1u) ? (nth - 1u - ith) : 0u;
    hf_f23_unpack_one_vlut(s->vtcm_b1_pf, s->vtcm_p1_pf, s->pf_bn, s->kt,
                           s->lut1_128b, s->is_vlut2, s->is_mulscale_m8, s->two_segs_64_w1, ith, nth);
    hf_f23_unpack_one_vlut(s->vtcm_b3_pf, s->vtcm_p3_pf, s->pf_bn, s->kt,
                           s->lut3_128b, s->is_vlut2, s->is_mulscale_m8, s->two_segs_64_w3, ith3, nth);
}

static void hf_hvx_f23_load_b_sync(uint32_t ith, uint32_t nth, void *arg) {
    hf_f23_ctx_t *s = (hf_f23_ctx_t *)arg;
    const size_t off   = (size_t)s->n0 * s->kt * s->src_btb;
    const size_t total = (size_t)s->bn * s->kt * s->src_btb;
    if (s->is_vlut1 || s->is_vlut2 || s->is_mulscale_m8) {
        const uint32_t ith3 = (nth > 1u) ? (nth - 1u - ith) : 0u;
        hf_f23_unpack_one_vlut(s->vtcm_b1, s->b1_ptr + off, s->bn, s->kt,
                               s->lut1_128b, s->is_vlut2, s->is_mulscale_m8, s->two_segs_64_w1, ith, nth);
        hf_f23_unpack_one_vlut(s->vtcm_b3, s->b3_ptr + off, s->bn, s->kt,
                               s->lut3_128b, s->is_vlut2, s->is_mulscale_m8, s->two_segs_64_w3, ith3, nth);
    } else {
        const hf_dma_seg_t segs[2] = {
            { s->vtcm_b1, s->b1_ptr + off, total },
            { s->vtcm_b3, s->b3_ptr + off, total }
        };
        hf_copy_b_chain(s->env, ith, nth, segs, 2u, s->use_dma, false);
    }
}

static inline void hf_f23_quant_one_row_dst(
    const hf_f23_ctx_t *s, uint32_t ith, uint32_t r, uint32_t idx, uint32_t q,
    bool has_fold, const float *inv_fold, uint32_t slot_hi, uint32_t slot_lo,
    uint8_t *dst_hi_override
) {
    const uint32_t as = s->a_slot;
    float *rf = hf_f32_row[ith];
    uint8_t *d_hi = dst_hi_override ? dst_hi_override : hf_u8_rg[ith][q];
    uint8_t *d_lo = hf_u8_rg_lo[ith][q];
    if (r >= s->M) {
        memset(d_hi, 0, s->kt * 32u);
        if (s->dual_act && !dst_hi_override) memset(d_lo, 0, s->kt * 32u);
        return;
    }
    const HVX_Vector v_pinf = hf_vsplat_f32(1e30f), v_ninf = hf_vsplat_f32(-1e30f);
    const float    *rp   = s->a_f32 + (size_t)r * s->K;
    const uint16_t *rp16 = s->a_f16 + (size_t)r * s->K;
    HVX_Vector vmin = v_pinf, vmax = v_ninf;

    for (uint32_t k = 0u; k < s->K; k += 128u) {
        HVX_Vector v0, v1, v2, v3;
        if (s->a_is_f16) {
            HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(rp16 + k + 0u));
            HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(rp16 + k + 64u));
            v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
            v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
        } else {
            v0 = hf_load_u(rp + k + 0u);
            v1 = hf_load_u(rp + k + 32u);
            v2 = hf_load_u(rp + k + 64u);
            v3 = hf_load_u(rp + k + 96u);
        }
        if (has_fold) {
            v0 = Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(inv_fold + k + 0u));
            v1 = Q6_Vsf_vmpy_VsfVsf(v1, hf_load_u(inv_fold + k + 32u));
            v2 = Q6_Vsf_vmpy_VsfVsf(v2, hf_load_u(inv_fold + k + 64u));
            v3 = Q6_Vsf_vmpy_VsfVsf(v3, hf_load_u(inv_fold + k + 96u));
        }
        if (s->use_h32) hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
        *(HVX_Vector *)(rf + k + 0u)  = v0;
        *(HVX_Vector *)(rf + k + 32u) = v1;
        *(HVX_Vector *)(rf + k + 64u) = v2;
        *(HVX_Vector *)(rf + k + 96u) = v3;
        vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
    }
    float xmin = hf_hvx_hmin_f32(vmin), xmax = hf_hvx_hmax_f32(vmax);
    if (xmin > 0.0f) xmin = 0.0f;
    if (xmax < 0.0f) xmax = 0.0f;
    float rng = xmax - xmin;
    if (rng < 1e-8f) rng = 1e-8f;
    float sa = rng * (1.0f / 255.0f), inv = 255.0f * hf_rcp_pos_f32_exact(rng);
    int32_t zp = (int32_t)(-xmin * inv + 0.5f);
    if (zp < 0) zp = 0;
    if (zp > 255) zp = 255;
    hf_strip_sa[as][slot_hi][idx] = sa;
    hf_strip_zp[as][slot_hi][idx] = (uint32_t)zp;

    HVX_Vector v_inv = hf_vsplat_f32(inv), v_zpp = hf_vsplat_f32((float)zp + 0.5f);
    if (!s->dual_act) {
        for (uint32_t k = 0u; k < s->K; k += 128u) {
            *(HVX_Vector *)(d_hi + k) = hf_quant_4vec_to_u8(
                *(const HVX_Vector *)(rf + k),       *(const HVX_Vector *)(rf + k + 32u),
                *(const HVX_Vector *)(rf + k + 64u), *(const HVX_Vector *)(rf + k + 96u),
                v_inv, v_zpp);
        }
    } else {
        HVX_Vector v_sa = hf_vsplat_f32(sa), v_zpf = hf_vsplat_f32((float)zp);
        HVX_Vector vz = Q6_V_vzero(), v255 = hf_vsplat_f32(255.0f);
        HVX_Vector rmin = v_pinf, rmax = v_ninf;
        for (uint32_t k = 0u; k < s->K; k += 128u) {
            HVX_Vector qi[4];
            for (uint32_t j = 0u; j < 4u; ++j) {
                HVX_Vector xv = *(const HVX_Vector *)(rf + k + j * 32u);
                qi[j] = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz,
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xv, v_inv), v_zpp))));
                HVX_Vector res = Q6_Vsf_vsub_VsfVsf(xv, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(qi[j]), v_zpf), v_sa));
                *(HVX_Vector *)(rf + k + j * 32u) = res;
                rmin = Q6_Vsf_vmin_VsfVsf(rmin, res);
                rmax = Q6_Vsf_vmax_VsfVsf(rmax, res);
            }
            *(HVX_Vector *)(d_hi + k) = Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(qi[3], qi[2]), Q6_Vh_vpack_VwVw_sat(qi[1], qi[0]));
        }
        float rmn = hf_hvx_hmin_f32(rmin), rmx = hf_hvx_hmax_f32(rmax);
        if (rmn > 0.0f) rmn = 0.0f;
        if (rmx < 0.0f) rmx = 0.0f;
        float rrng = rmx - rmn;
        if (rrng < 1e-9f) rrng = 1e-9f;
        float sal = rrng * (1.0f / 255.0f), invl = 255.0f * hf_rcp_pos_f32_exact(rrng);
        int32_t zpl = (int32_t)(-rmn * invl + 0.5f);
        if (zpl < 0) zpl = 0;
        if (zpl > 255) zpl = 255;
        hf_strip_sa[as][slot_lo][idx] = sal;
        hf_strip_zp[as][slot_lo][idx] = (uint32_t)zpl;
        HVX_Vector vil = hf_vsplat_f32(invl), vzl = hf_vsplat_f32((float)zpl + 0.5f);
        for (uint32_t k = 0u; k < s->K; k += 128u) {
            *(HVX_Vector *)(d_lo + k) = hf_quant_4vec_to_u8(
                *(const HVX_Vector *)(rf + k),       *(const HVX_Vector *)(rf + k + 32u),
                *(const HVX_Vector *)(rf + k + 64u), *(const HVX_Vector *)(rf + k + 96u),
                vil, vzl);
        }
    }
}

static inline void hf_f23_quant_one_row(
    const hf_f23_ctx_t *s, uint32_t ith, uint32_t r, uint32_t idx, uint32_t q,
    bool has_fold, const float *inv_fold, uint32_t slot_hi, uint32_t slot_lo
) {
    hf_f23_quant_one_row_dst(s, ith, r, idx, q, has_fold, inv_fold, slot_hi, slot_lo, NULL);
}

static inline void hf_f23_pack_rg_to_vtcm_src(
    const hf_f23_ctx_t *s, uint32_t ith, uint32_t bi, uint32_t rg,
    uint8_t *vtcm_a, uint8_t *vtcm_a_lo, bool use_lo_as_src
) {
    const uint32_t kt_full4 = (s->K / 128u) * 4u;
    uint8_t *t_hi = vtcm_a + (size_t)bi * s->kt * 2048u;
    uint8_t (*src_rg)[HF_MAX_K_SCR] = use_lo_as_src ? hf_u8_rg_lo[ith] : hf_u8_rg[ith];
    if (s->is_int4_2x) {
        for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
            const uint32_t k0 = kt0 * 32u;
            hf_hvx_pack_4rows_u8_cm_k128(t_hi + (size_t)kt0 * 2048u, rg,
                *(const HVX_Vector *)(src_rg[0] + k0), *(const HVX_Vector *)(src_rg[1] + k0),
                *(const HVX_Vector *)(src_rg[2] + k0), *(const HVX_Vector *)(src_rg[3] + k0));
        }
    } else {
        for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
            const uint32_t k0 = kt0 * 32u;
            hf_hvx_pack_4rows_u8_k128(t_hi + (size_t)kt0 * 2048u, rg,
                *(const HVX_Vector *)(src_rg[0] + k0), *(const HVX_Vector *)(src_rg[1] + k0),
                *(const HVX_Vector *)(src_rg[2] + k0), *(const HVX_Vector *)(src_rg[3] + k0));
        }
        if (s->dual_act && !use_lo_as_src) {
            uint8_t *t_lo = vtcm_a_lo + (size_t)bi * s->kt * 2048u;
            for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
                const uint32_t k0 = kt0 * 32u;
                hf_hvx_pack_4rows_u8_k128(t_lo + (size_t)kt0 * 2048u, rg,
                    *(const HVX_Vector *)(hf_u8_rg_lo[ith][0] + k0), *(const HVX_Vector *)(hf_u8_rg_lo[ith][1] + k0),
                    *(const HVX_Vector *)(hf_u8_rg_lo[ith][2] + k0), *(const HVX_Vector *)(hf_u8_rg_lo[ith][3] + k0));
            }
        }
    }
}

static void hf_hvx_f23_pack_a(uint32_t ith, uint32_t nth, void *arg) {
    const hf_f23_ctx_t *s = (const hf_f23_ctx_t *)arg;
    const uint32_t r_base    = s->m0 * 64u;
    const uint32_t g_beg     = s->pack_g0;
    const uint32_t g_end     = s->pack_g1;
    const uint32_t row_bytes = s->a_is_f16 ? (s->K * 2u) : (s->K * 4u);
    const bool fused_w13_l1  = (!s->shared_act) && (!s->dual_act);

    for (uint32_t g = g_beg + ith; g < g_end; g += nth) {
        const uint32_t bi = g >> 4, rg = g & 15u;
        const uint32_t m_row0 = (s->m0 + bi) * 64u + rg * 4u;

        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r = m_row0 + q;
            if (row_bytes <= 16384u) {
                if (q + 1u < 4u) {
                    if (r + 1u < s->M) {
                        const uint8_t *nxt = s->a_is_f16
                            ? (const uint8_t *)(s->a_f16 + (size_t)(r + 1u) * s->K)
                            : (const uint8_t *)(s->a_f32 + (size_t)(r + 1u) * s->K);
                        hf_l2fetch_1d(nxt, row_bytes);
                    }
                } else if (g + nth < g_end) {
                    const uint32_t gn = g + nth;
                    const uint32_t rn = (s->m0 + (gn >> 4)) * 64u + (gn & 15u) * 4u;
                    if (rn < s->M) {
                        const uint8_t *nxt = s->a_is_f16
                            ? (const uint8_t *)(s->a_f16 + (size_t)rn * s->K)
                            : (const uint8_t *)(s->a_f32 + (size_t)rn * s->K);
                        hf_l2fetch_1d(nxt, row_bytes);
                    }
                }
            }
            hf_f23_quant_one_row_dst(s, ith, r, r - r_base, q, s->has_fold1, s->inv_fold1, 0u, 1u, NULL);
            if (fused_w13_l1) {
                hf_f23_quant_one_row_dst(s, ith, r, r - r_base, q, s->has_fold3, s->inv_fold3, 2u, 3u, hf_u8_rg_lo[ith][q]);
            }
        }
        hf_f23_pack_rg_to_vtcm_src(s, ith, bi, rg, s->vtcm_a1, s->vtcm_a1_lo, false);

        if (fused_w13_l1) {
            hf_f23_pack_rg_to_vtcm_src(s, ith, bi, rg, s->vtcm_a3, NULL, true);
        } else if (!s->shared_act) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t r = m_row0 + q;
                hf_f23_quant_one_row(s, ith, r, r - r_base, q, s->has_fold3, s->inv_fold3, 2u, 3u);
            }
            hf_f23_pack_rg_to_vtcm_src(s, ith, bi, rg, s->vtcm_a3, s->vtcm_a3_lo, false);
        }
    }
}

static void hf_hmx_f23_run_core(void *arg) {
    hf_f23_ctx_t *s = (hf_f23_ctx_t *)arg;
    hf_hmx_setup_4bank_int(s->vs0, s->vs1, s->vs2, s->vs3);

    if (s->is_int4_2x) {
        for (uint32_t i = 0u; i < s->bm; ++i) {
            const uint8_t *a1 = s->vtcm_a1 + (size_t)i * s->kt * 2048u;
            const uint8_t *a3 = s->vtcm_a3 + (size_t)i * s->kt * 2048u;
            for (uint32_t j = 0u; j < s->bn; ++j) {
                const uint8_t *b1 = s->vtcm_b1 + (size_t)j * s->kt * 1024u;
                const uint8_t *b3 = s->vtcm_b3 + (size_t)j * s->kt * 1024u;
                uint8_t *c1 = s->vtcm_c1 + ((size_t)i * s->bn + j) * 16384u;
                uint8_t *c3 = s->vtcm_c3 + ((size_t)i * s->bn + j) * 16384u;
                hf_hmx_mpy_kloop_int(a1, b1, s->kt, 1024u, false, true);
                hf_hmx_drain_4bank_int_2x(c1, c1 + 8192u);
                hf_hmx_mpy_kloop_int(a3, b3, s->kt, 1024u, false, true);
                hf_hmx_drain_4bank_int_2x(c3, c3 + 8192u);
            }
        }
        return;
    }

    const uint32_t total = s->bm * s->bn;
    if (s->use_swap && s->dual_act && total >= 1u) {

        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        hf_hmx_mpy_kloop_int(s->vtcm_a1, s->vtcm_b1, s->kt, s->hmx_btb, false, false);
        asm volatile("mxswapacc\n" ::: "memory");
        uint8_t *prev_c = s->vtcm_c1;
        const uint32_t total4 = 4u * total;
        for (uint32_t stp = 1u; stp < total4; ++stp) {
            const uint32_t lt    = stp >> 2;
            const uint32_t sub   = stp & 3u;
            const bool is_w3     = (sub >= 2u);
            const bool is_lo     = (sub & 1u) != 0u;
            const uint32_t i     = lt / s->bn, j = lt % s->bn;
            const uint8_t *a_b   = is_w3 ? (is_lo ? s->vtcm_a3_lo : s->vtcm_a3)
                                         : (is_lo ? s->vtcm_a1_lo : s->vtcm_a1);
            const uint8_t *b_b   = is_w3 ? s->vtcm_b3 : s->vtcm_b1;
            uint8_t       *c_b   = is_w3 ? (is_lo ? s->vtcm_c3_lo : s->vtcm_c3)
                                         : (is_lo ? s->vtcm_c1_lo : s->vtcm_c1);
            const uint8_t *ap    = a_b + (size_t)i * s->kt * 2048u;
            const uint8_t *bp    = b_b + (size_t)j * s->kt * s->hmx_btb;
            uint8_t       *ct    = c_b + (size_t)lt * 8192u;
            hf_hmx_mpy_kloop_int(ap, bp, s->kt, s->hmx_btb, false, false);
            asm volatile("mxswapacc\n" ::: "memory");
            hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
            asm volatile("mxswapacc\n" ::: "memory");
            prev_c = ct;
        }
        asm volatile("mxswapacc\n" ::: "memory");
        hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
        return;
    }

    if (s->use_swap && !s->dual_act && total >= 1u) {
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        hf_hmx_mpy_kloop_int(s->vtcm_a1, s->vtcm_b1, s->kt, s->hmx_btb, s->is_int4_1x, false);
        asm volatile("mxswapacc\n" ::: "memory");
        uint8_t *prev_c = s->vtcm_c1;
        const uint32_t total2 = 2u * total;
        for (uint32_t t = 1u; t < total2; ++t) {
            const bool is_w3 = (t >= total);
            const uint32_t lt = is_w3 ? (t - total) : t;
            const uint32_t i  = lt / s->bn, j = lt % s->bn;
            const uint8_t *ap = (is_w3 ? s->vtcm_a3 : s->vtcm_a1) + (size_t)i * s->kt * 2048u;
            const uint8_t *bp = (is_w3 ? s->vtcm_b3 : s->vtcm_b1) + (size_t)j * s->kt * s->hmx_btb;
            uint8_t       *ct = (is_w3 ? s->vtcm_c3 : s->vtcm_c1) + (size_t)lt * 8192u;
            hf_hmx_mpy_kloop_int(ap, bp, s->kt, s->hmx_btb, s->is_int4_1x, false);
            asm volatile("mxswapacc\n" ::: "memory");
            hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
            asm volatile("mxswapacc\n" ::: "memory");
            prev_c = ct;
        }
        asm volatile("mxswapacc\n" ::: "memory");
        hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
        return;
    }

    for (uint32_t i = 0u; i < s->bm; ++i) {
        const uint8_t *a1    = s->vtcm_a1 + (size_t)i * s->kt * 2048u;
        const uint8_t *a3    = s->vtcm_a3 + (size_t)i * s->kt * 2048u;
        const uint8_t *a1_lo = s->dual_act ? (s->vtcm_a1_lo + (size_t)i * s->kt * 2048u) : NULL;
        const uint8_t *a3_lo = s->dual_act ? (s->vtcm_a3_lo + (size_t)i * s->kt * 2048u) : NULL;
        for (uint32_t j = 0u; j < s->bn; ++j) {
            const uint8_t *b1 = s->vtcm_b1 + (size_t)j * s->kt * s->hmx_btb;
            const uint8_t *b3 = s->vtcm_b3 + (size_t)j * s->kt * s->hmx_btb;
            uint8_t *c1 = s->vtcm_c1 + ((size_t)i * s->bn + j) * 8192u;
            uint8_t *c3 = s->vtcm_c3 + ((size_t)i * s->bn + j) * 8192u;
            hf_hmx_mpy_kloop_int(a1, b1, s->kt, s->hmx_btb, s->is_int4_1x, false);
            hf_hmx_drain_4bank_int(c1, c1 + 2048u, c1 + 4096u, c1 + 6144u);
            hf_hmx_mpy_kloop_int(a3, b3, s->kt, s->hmx_btb, s->is_int4_1x, false);
            hf_hmx_drain_4bank_int(c3, c3 + 2048u, c3 + 4096u, c3 + 6144u);
            if (s->dual_act) {
                uint8_t *c1l = s->vtcm_c1_lo + ((size_t)i * s->bn + j) * 8192u;
                uint8_t *c3l = s->vtcm_c3_lo + ((size_t)i * s->bn + j) * 8192u;
                hf_hmx_mpy_kloop_int(a1_lo, b1, s->kt, s->hmx_btb, false, false);
                hf_hmx_drain_4bank_int(c1l, c1l + 2048u, c1l + 4096u, c1l + 6144u);
                hf_hmx_mpy_kloop_int(a3_lo, b3, s->kt, s->hmx_btb, false, false);
                hf_hmx_drain_4bank_int(c3l, c3l + 2048u, c3l + 4096u, c3l + 6144u);
            }
        }
    }
}

static inline HVX_Vector hf_f23_dequant_vec(
    HVX_Vector vr, HVX_Vector vl, HVX_Vector v_sw, HVX_Vector v_ws,
    uint32_t as, uint32_t idx, uint32_t slot_hi, uint32_t slot_lo, bool is_int4_2x, bool dual_act
) {
    HVX_Vector acc = is_int4_2x ? Q6_Vw_vasr_VwR(vr, 4) : vr;
    HVX_Vector vc  = Q6_Vw_vsub_VwVw(acc, Q6_Vw_vmpyie_VwVuh(v_ws, Q6_V_vsplat_R(hf_strip_zp[as][slot_hi][idx])));
    HVX_Vector vo  = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vc), Q6_Vsf_vmpy_VsfVsf(v_sw, hf_vsplat_f32(hf_strip_sa[as][slot_hi][idx])));
    if (dual_act) {
        HVX_Vector vcl = Q6_Vw_vsub_VwVw(vl, Q6_Vw_vmpyie_VwVuh(v_ws, Q6_V_vsplat_R(hf_strip_zp[as][slot_lo][idx])));
        HVX_Vector vol = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vcl), Q6_Vsf_vmpy_VsfVsf(v_sw, hf_vsplat_f32(hf_strip_sa[as][slot_lo][idx])));
        vo = Q6_Vsf_vadd_VsfVsf(vo, vol);
    }
    return vo;
}

static inline void hf_f23_compute_4rows_swiglu(
    const hf_f23_ctx_t *s, size_t t_idx, uint32_t rg, uint32_t rm0, uint32_t r_base,
    uint32_t nb, uint32_t slot3_hi, uint32_t slot3_lo, uint32_t *out_nvalid, HVX_Vector y_out[4]
) {
    const uint32_t as = s->a_slot;
    const HVX_Vector v_sw1 = hf_load_u(s->col_scale1 + nb);
    const HVX_Vector v_ws1 = s->col_wsum1 ? hf_load_u(s->col_wsum1 + nb) : Q6_V_vzero();
    const HVX_Vector v_sw3 = hf_load_u(s->col_scale3 + nb);
    const HVX_Vector v_ws3 = s->col_wsum3 ? hf_load_u(s->col_wsum3 + nb) : Q6_V_vzero();

    const uint8_t *c1 = s->vtcm_c1 + t_idx * 8192u;
    const uint8_t *c3 = s->vtcm_c3 + t_idx * 8192u;
    HVX_Vector vr1[4], vr3[4], vl1[4], vl3[4];
    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c1 + 0u))[rg],    ((const HVX_Vector *)(c1 + 2048u))[rg],
                           ((const HVX_Vector *)(c1 + 4096u))[rg], ((const HVX_Vector *)(c1 + 6144u))[rg],
                           &vr1[0], &vr1[1], &vr1[2], &vr1[3]);
    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c3 + 0u))[rg],    ((const HVX_Vector *)(c3 + 2048u))[rg],
                           ((const HVX_Vector *)(c3 + 4096u))[rg], ((const HVX_Vector *)(c3 + 6144u))[rg],
                           &vr3[0], &vr3[1], &vr3[2], &vr3[3]);
    if (s->dual_act) {
        const uint8_t *l1 = s->vtcm_c1_lo + t_idx * 8192u;
        const uint8_t *l3 = s->vtcm_c3_lo + t_idx * 8192u;
        hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l1 + 0u))[rg],    ((const HVX_Vector *)(l1 + 2048u))[rg],
                               ((const HVX_Vector *)(l1 + 4096u))[rg], ((const HVX_Vector *)(l1 + 6144u))[rg],
                               &vl1[0], &vl1[1], &vl1[2], &vl1[3]);
        hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l3 + 0u))[rg],    ((const HVX_Vector *)(l3 + 2048u))[rg],
                               ((const HVX_Vector *)(l3 + 4096u))[rg], ((const HVX_Vector *)(l3 + 6144u))[rg],
                               &vl3[0], &vl3[1], &vl3[2], &vl3[3]);
    } else {
        for (uint32_t q = 0u; q < 4u; ++q) { vl1[q] = vl3[q] = Q6_V_vzero(); }
    }
    HVX_Vector u1[4], u3[4];
    uint32_t n_valid = 0u;
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = rm0 + q;
        if (r >= s->M) {
            u1[q] = u3[q] = Q6_V_vzero();
        } else {
            const uint32_t idx = r - r_base;
            u1[q] = hf_f23_dequant_vec(vr1[q], vl1[q], v_sw1, v_ws1, as, idx, 0u, 1u, s->is_int4_2x, s->dual_act);
            u3[q] = hf_f23_dequant_vec(vr3[q], vl3[q], v_sw3, v_ws3, as, idx, slot3_hi, slot3_lo, s->is_int4_2x, s->dual_act);
            ++n_valid;
        }
    }
    hf_hvx_silu_f32_x4(&u1[0], &u1[1], &u1[2], &u1[3]);
    for (uint32_t q = 0u; q < 4u; ++q) {
        y_out[q] = Q6_Vsf_vmpy_VsfVsf(u1[q], u3[q]);
    }
    *out_nvalid = n_valid;
}

static void hf_hvx_f23_unpack_c_scaled_f16_exact(uint32_t ith, uint32_t nth, void *arg) {
    const hf_f23_ctx_t *s = (const hf_f23_ctx_t *)arg;
    const uint32_t r_base   = s->m0 * 64u;
    const uint32_t bn32     = s->is_int4_2x ? (s->bn * 2u) : s->bn;
    const uint32_t n0_32    = s->is_int4_2x ? (s->n0 * 2u) : s->n0;
    const uint32_t slot3_hi = s->shared_act ? 0u : 2u;
    const uint32_t slot3_lo = s->shared_act ? 1u : 3u;

    const uint32_t total_rg = s->bm * 16u;
    const HVX_Vector absm   = Q6_V_vsplat_R(0x7FFFFFFFu);
    for (uint32_t g = ith; g < total_rg; g += nth) {
        const uint32_t bi  = g >> 4, rg = g & 15u;
        const uint32_t rm0 = (s->m0 + bi) * 64u + rg * 4u;
        if (rm0 >= s->M) continue;
        uint32_t n_valid = HF_MIN(4u, s->M - rm0);
        float cur_s[4];
        for (uint32_t q = 0u; q < 4u; ++q) {
            cur_s[q] = (q < n_valid && s->n0 > 0u && s->row_scale) ? s->row_scale[rm0 + q] : 1.0f;
        }
        for (uint32_t bj = 0u; bj < bn32; bj += 2u) {
            const uint32_t nb0 = (n0_32 + bj) * 32u;
            if (nb0 >= s->N) break;
            const uint32_t nb1 = nb0 + 32u;
            const bool has_b   = (bj + 1u < bn32) && (nb1 < s->N);
            HVX_Vector ya[4], yb[4];
            uint32_t nv_tmp = 0u;
            hf_f23_compute_4rows_swiglu(s, (size_t)bi * bn32 + bj, rg, rm0, r_base, nb0, slot3_hi, slot3_lo, &nv_tmp, ya);
            if (has_b) {
                hf_f23_compute_4rows_swiglu(s, (size_t)bi * bn32 + bj + 1u, rg, rm0, r_base, nb1, slot3_hi, slot3_lo, &nv_tmp, yb);
            }
            for (uint32_t q = 0u; q < n_valid; ++q) {
                const uint32_t r = rm0 + q;
                HVX_Vector vam = Q6_V_vand_VV(ya[q], absm);
                if (has_b) vam = Q6_Vsf_vmax_VsfVsf(vam, Q6_V_vand_VV(yb[q], absm));
                const float lam = hf_hvx_hmax_f32(vam);
                if (lam > 32768.0f * cur_s[q]) {
                    const float new_s = hf_pow2_scale_ge1(lam, 32768.0f);
                    const float ratio = cur_s[q] / new_s;
                    if (nb0 > 0u) {
                        const HVX_Vector v_rat = Q6_Vh_vsplat_R((int32_t)hf_f32_to_f16_scalar(ratio));
                        uint16_t *row_p = s->c_f16 + (size_t)r * s->N;
                        uint32_t c = 0u;
                        for (; c + 64u <= nb0; c += 64u) {
                            hf_store_u(row_p + c, Q6_Vhf_vmpy_VhfVhf(hf_load_u(row_p + c), v_rat));
                        }
                        if (c < nb0) {
                            uint8_t tmp[128] __attribute__((aligned(128)));
                            memset(tmp, 0, sizeof(tmp));
                            memcpy(tmp, row_p + c, (size_t)(nb0 - c) * 2u);
                            *(HVX_Vector *)tmp = Q6_Vhf_vmpy_VhfVhf(*(const HVX_Vector *)tmp, v_rat);
                            memcpy(row_p + c, tmp, (size_t)(nb0 - c) * 2u);
                        }
                    }
                    cur_s[q] = new_s;
                }
                const HVX_Vector v_invs = hf_vsplat_f32(1.0f / cur_s[q]);
                HVX_Vector sa = Q6_Vsf_vmpy_VsfVsf(ya[q], v_invs);
                if (has_b) {
                    HVX_Vector sb = Q6_Vsf_vmpy_VsfVsf(yb[q], v_invs);
                    hf_store_u(s->c_f16 + (size_t)r * s->N + nb0, hf_f32pair_to_seq_f16(sa, sb));
                } else {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    *(HVX_Vector *)tmp = hf_f32pair_to_seq_f16(sa, Q6_V_vzero());
                    memcpy(s->c_f16 + (size_t)r * s->N + nb0, tmp, 64u);
                }
            }
        }
        if (s->row_scale) {
            for (uint32_t q = 0u; q < n_valid; ++q) {
                s->row_scale[rm0 + q] = cur_s[q];
            }
        }
    }
}

static __attribute__((noinline)) void hf_hvx_f23_fast_bf16_rot_4rg(uint32_t ith, uint32_t nth, const hf_f23_ctx_t *s) {
    const uint32_t r_base    = s->m0 * 64u;
    const uint32_t bn32      = s->is_int4_2x ? (s->bn * 2u) : s->bn;
    const uint32_t n0_32     = s->is_int4_2x ? (s->n0 * 2u) : s->n0;
    const uint32_t as        = s->a_slot;
    const uint32_t slot3_hi  = s->shared_act ? 0u : 2u;
    const uint32_t slot3_lo  = s->shared_act ? 1u : 3u;
    const uint32_t bn_pairs  = (bn32 + 1u) >> 1;
    const uint32_t tot_work  = s->bm * bn_pairs * 4u;
    HVX_Vector tmp_a[16] __attribute__((aligned(128)));

    for (uint32_t w = ith; w < tot_work; w += nth) {
        const uint32_t ch     = w & 3u;
        const uint32_t p      = w >> 2;
        const uint32_t bi     = p / bn_pairs, bj64 = p % bn_pairs;
        const uint32_t bj0    = bj64 * 2u, bj1 = bj0 + 1u;
        const uint32_t mb     = (s->m0 + bi) * 64u;
        const uint32_t rg_beg = ch * 4u;
        const uint32_t rg_end = rg_beg + 4u;
        if (mb + rg_beg * 4u >= s->M) continue;
        const uint32_t nb0    = (n0_32 + bj0) * 32u;
        if (nb0 >= s->N) continue;
        const uint32_t nb1    = nb0 + 32u;
        const bool has_b      = (bj1 < bn32) && (nb1 < s->N);
        const size_t t0       = (size_t)bi * bn32 + bj0;
        const size_t t1       = (size_t)bi * bn32 + bj1;

        {
            const HVX_Vector v_sw1a = hf_load_u(s->col_scale1 + nb0);
            const HVX_Vector v_ws1a = s->col_wsum1 ? hf_load_u(s->col_wsum1 + nb0) : Q6_V_vzero();
            const HVX_Vector v_sw3a = hf_load_u(s->col_scale3 + nb0);
            const HVX_Vector v_ws3a = s->col_wsum3 ? hf_load_u(s->col_wsum3 + nb0) : Q6_V_vzero();
            const HVX_Vector v_fw2a = s->inv_fold_w2 ? hf_load_u(s->inv_fold_w2 + nb0) : Q6_V_vzero();
            const uint8_t *c1a = s->vtcm_c1 + t0 * 8192u, *c3a = s->vtcm_c3 + t0 * 8192u;
            const uint8_t *l1a = s->dual_act ? (s->vtcm_c1_lo + t0 * 8192u) : NULL;
            const uint8_t *l3a = s->dual_act ? (s->vtcm_c3_lo + t0 * 8192u) : NULL;
            for (uint32_t rg = rg_beg; rg < rg_end; ++rg) {
                const uint32_t rm0 = mb + rg * 4u;
                if (rm0 >= s->M) break;
                HVX_Vector r1a[4], r3a[4], d1a[4], d3a[4], u1a[4], u3a[4], ya[4];
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c1a + 0u))[rg],    ((const HVX_Vector *)(c1a + 2048u))[rg],
                                       ((const HVX_Vector *)(c1a + 4096u))[rg], ((const HVX_Vector *)(c1a + 6144u))[rg],
                                       &r1a[0], &r1a[1], &r1a[2], &r1a[3]);
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c3a + 0u))[rg],    ((const HVX_Vector *)(c3a + 2048u))[rg],
                                       ((const HVX_Vector *)(c3a + 4096u))[rg], ((const HVX_Vector *)(c3a + 6144u))[rg],
                                       &r3a[0], &r3a[1], &r3a[2], &r3a[3]);
                if (s->dual_act) {
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l1a + 0u))[rg],    ((const HVX_Vector *)(l1a + 2048u))[rg],
                                           ((const HVX_Vector *)(l1a + 4096u))[rg], ((const HVX_Vector *)(l1a + 6144u))[rg],
                                           &d1a[0], &d1a[1], &d1a[2], &d1a[3]);
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l3a + 0u))[rg],    ((const HVX_Vector *)(l3a + 2048u))[rg],
                                           ((const HVX_Vector *)(l3a + 4096u))[rg], ((const HVX_Vector *)(l3a + 6144u))[rg],
                                           &d3a[0], &d3a[1], &d3a[2], &d3a[3]);
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) { d1a[q] = d3a[q] = Q6_V_vzero(); }
                }
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t r = rm0 + q;
                    if (r >= s->M) {
                        u1a[q] = u3a[q] = Q6_V_vzero();
                    } else {
                        const uint32_t idx = r - r_base;
                        u1a[q] = hf_f23_dequant_vec(r1a[q], d1a[q], v_sw1a, v_ws1a, as, idx, 0u, 1u, s->is_int4_2x, s->dual_act);
                        u3a[q] = hf_f23_dequant_vec(r3a[q], d3a[q], v_sw3a, v_ws3a, as, idx, slot3_hi, slot3_lo, s->is_int4_2x, s->dual_act);
                    }
                }
                hf_hvx_silu_f32_x4_fast16(&u1a[0], &u1a[1], &u1a[2], &u1a[3]);
                if (s->inv_fold_w2) {
                    for (uint32_t q = 0u; q < 4u; ++q) ya[q] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(u1a[q], u3a[q]), v_fw2a);
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) ya[q] = Q6_Vsf_vmpy_VsfVsf(u1a[q], u3a[q]);
                }
                hf_hw_fwht32_quad(&ya[0], &ya[1], &ya[2], &ya[3]);
                if (has_b) {
                    const uint32_t lo = (rg - rg_beg) * 4u;
                    tmp_a[lo + 0u] = ya[0];
                    tmp_a[lo + 1u] = ya[1];
                    tmp_a[lo + 2u] = ya[2];
                    tmp_a[lo + 3u] = ya[3];
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t r = rm0 + q;
                        if (r >= s->M) break;
                        uint8_t tmp[128] __attribute__((aligned(128)));
                        *(HVX_Vector *)tmp = hf_f32pair_to_seq_bf16_rne(ya[q], Q6_V_vzero());
                        memcpy(s->c_f16 + (size_t)r * s->N + nb0, tmp, 64u);
                    }
                }
            }
        }

        if (has_b) {
            const HVX_Vector v_sw1b = hf_load_u(s->col_scale1 + nb1);
            const HVX_Vector v_ws1b = s->col_wsum1 ? hf_load_u(s->col_wsum1 + nb1) : Q6_V_vzero();
            const HVX_Vector v_sw3b = hf_load_u(s->col_scale3 + nb1);
            const HVX_Vector v_ws3b = s->col_wsum3 ? hf_load_u(s->col_wsum3 + nb1) : Q6_V_vzero();
            const HVX_Vector v_fw2b = s->inv_fold_w2 ? hf_load_u(s->inv_fold_w2 + nb1) : Q6_V_vzero();
            const uint8_t *c1b = s->vtcm_c1 + t1 * 8192u, *c3b = s->vtcm_c3 + t1 * 8192u;
            const uint8_t *l1b = s->dual_act ? (s->vtcm_c1_lo + t1 * 8192u) : NULL;
            const uint8_t *l3b = s->dual_act ? (s->vtcm_c3_lo + t1 * 8192u) : NULL;
            for (uint32_t rg = rg_beg; rg < rg_end; ++rg) {
                const uint32_t rm0 = mb + rg * 4u;
                if (rm0 >= s->M) break;
                HVX_Vector r1b[4], r3b[4], d1b[4], d3b[4], u1b[4], u3b[4], yb[4];
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c1b + 0u))[rg],    ((const HVX_Vector *)(c1b + 2048u))[rg],
                                       ((const HVX_Vector *)(c1b + 4096u))[rg], ((const HVX_Vector *)(c1b + 6144u))[rg],
                                       &r1b[0], &r1b[1], &r1b[2], &r1b[3]);
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c3b + 0u))[rg],    ((const HVX_Vector *)(c3b + 2048u))[rg],
                                       ((const HVX_Vector *)(c3b + 4096u))[rg], ((const HVX_Vector *)(c3b + 6144u))[rg],
                                       &r3b[0], &r3b[1], &r3b[2], &r3b[3]);
                if (s->dual_act) {
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l1b + 0u))[rg],    ((const HVX_Vector *)(l1b + 2048u))[rg],
                                           ((const HVX_Vector *)(l1b + 4096u))[rg], ((const HVX_Vector *)(l1b + 6144u))[rg],
                                           &d1b[0], &d1b[1], &d1b[2], &d1b[3]);
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l3b + 0u))[rg],    ((const HVX_Vector *)(l3b + 2048u))[rg],
                                           ((const HVX_Vector *)(l3b + 4096u))[rg], ((const HVX_Vector *)(l3b + 6144u))[rg],
                                           &d3b[0], &d3b[1], &d3b[2], &d3b[3]);
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) { d1b[q] = d3b[q] = Q6_V_vzero(); }
                }
                uint32_t n_valid = 0u;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t r = rm0 + q;
                    if (r >= s->M) {
                        u1b[q] = u3b[q] = Q6_V_vzero();
                    } else {
                        const uint32_t idx = r - r_base;
                        u1b[q] = hf_f23_dequant_vec(r1b[q], d1b[q], v_sw1b, v_ws1b, as, idx, 0u, 1u, s->is_int4_2x, s->dual_act);
                        u3b[q] = hf_f23_dequant_vec(r3b[q], d3b[q], v_sw3b, v_ws3b, as, idx, slot3_hi, slot3_lo, s->is_int4_2x, s->dual_act);
                        ++n_valid;
                    }
                }
                hf_hvx_silu_f32_x4_fast16(&u1b[0], &u1b[1], &u1b[2], &u1b[3]);
                if (s->inv_fold_w2) {
                    for (uint32_t q = 0u; q < 4u; ++q) yb[q] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(u1b[q], u3b[q]), v_fw2b);
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) yb[q] = Q6_Vsf_vmpy_VsfVsf(u1b[q], u3b[q]);
                }
                hf_hw_fwht32_quad(&yb[0], &yb[1], &yb[2], &yb[3]);
                const uint32_t lo = (rg - rg_beg) * 4u;
                for (uint32_t q = 0u; q < n_valid; ++q) {
                    hf_store_u(s->c_f16 + (size_t)(rm0 + q) * s->N + nb0,
                               hf_f32pair_to_seq_bf16_rne(tmp_a[lo + q], yb[q]));
                }
            }
        }
    }
}

static __attribute__((noinline)) void hf_hvx_f23_fast_scaled_f16_4rg(uint32_t ith, uint32_t nth, const hf_f23_ctx_t *s) {
    const uint32_t r_base    = s->m0 * 64u;
    const uint32_t bn32      = s->is_int4_2x ? (s->bn * 2u) : s->bn;
    const uint32_t n0_32     = s->is_int4_2x ? (s->n0 * 2u) : s->n0;
    const uint32_t as        = s->a_slot;
    const uint32_t slot3_hi  = s->shared_act ? 0u : 2u;
    const uint32_t slot3_lo  = s->shared_act ? 1u : 3u;
    const uint32_t bn_pairs  = (bn32 + 1u) >> 1;
    const uint32_t tot_work  = s->bm * bn_pairs * 4u;
    const HVX_Vector absm    = Q6_V_vsplat_R(0x7FFFFFFFu);
    HVX_Vector v_thr_amax    = Q6_V_vzero();
    HVX_Vector tmp_a[16] __attribute__((aligned(128)));

    for (uint32_t w = ith; w < tot_work; w += nth) {
        const uint32_t ch     = w & 3u;
        const uint32_t p      = w >> 2;
        const uint32_t bi     = p / bn_pairs, bj64 = p % bn_pairs;
        const uint32_t bj0    = bj64 * 2u, bj1 = bj0 + 1u;
        const uint32_t mb     = (s->m0 + bi) * 64u;
        const uint32_t rg_beg = ch * 4u;
        const uint32_t rg_end = rg_beg + 4u;
        if (mb + rg_beg * 4u >= s->M) continue;
        const uint32_t nb0    = (n0_32 + bj0) * 32u;
        if (nb0 >= s->N) continue;
        const uint32_t nb1    = nb0 + 32u;
        const bool has_b      = (bj1 < bn32) && (nb1 < s->N);
        const size_t t0       = (size_t)bi * bn32 + bj0;
        const size_t t1       = (size_t)bi * bn32 + bj1;

        {
            const HVX_Vector v_sw1a = hf_load_u(s->col_scale1 + nb0);
            const HVX_Vector v_ws1a = s->col_wsum1 ? hf_load_u(s->col_wsum1 + nb0) : Q6_V_vzero();
            const HVX_Vector v_sw3a = hf_load_u(s->col_scale3 + nb0);
            const HVX_Vector v_ws3a = s->col_wsum3 ? hf_load_u(s->col_wsum3 + nb0) : Q6_V_vzero();
            const uint8_t *c1a = s->vtcm_c1 + t0 * 8192u, *c3a = s->vtcm_c3 + t0 * 8192u;
            const uint8_t *l1a = s->dual_act ? (s->vtcm_c1_lo + t0 * 8192u) : NULL;
            const uint8_t *l3a = s->dual_act ? (s->vtcm_c3_lo + t0 * 8192u) : NULL;
            for (uint32_t rg = rg_beg; rg < rg_end; ++rg) {
                const uint32_t rm0 = mb + rg * 4u;
                if (rm0 >= s->M) break;
                HVX_Vector r1a[4], r3a[4], d1a[4], d3a[4], u1a[4], u3a[4];
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c1a + 0u))[rg],    ((const HVX_Vector *)(c1a + 2048u))[rg],
                                       ((const HVX_Vector *)(c1a + 4096u))[rg], ((const HVX_Vector *)(c1a + 6144u))[rg],
                                       &r1a[0], &r1a[1], &r1a[2], &r1a[3]);
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c3a + 0u))[rg],    ((const HVX_Vector *)(c3a + 2048u))[rg],
                                       ((const HVX_Vector *)(c3a + 4096u))[rg], ((const HVX_Vector *)(c3a + 6144u))[rg],
                                       &r3a[0], &r3a[1], &r3a[2], &r3a[3]);
                if (s->dual_act) {
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l1a + 0u))[rg],    ((const HVX_Vector *)(l1a + 2048u))[rg],
                                           ((const HVX_Vector *)(l1a + 4096u))[rg], ((const HVX_Vector *)(l1a + 6144u))[rg],
                                           &d1a[0], &d1a[1], &d1a[2], &d1a[3]);
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l3a + 0u))[rg],    ((const HVX_Vector *)(l3a + 2048u))[rg],
                                           ((const HVX_Vector *)(l3a + 4096u))[rg], ((const HVX_Vector *)(l3a + 6144u))[rg],
                                           &d3a[0], &d3a[1], &d3a[2], &d3a[3]);
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) { d1a[q] = d3a[q] = Q6_V_vzero(); }
                }
                uint32_t n_valid = 0u;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t r = rm0 + q;
                    if (r >= s->M) {
                        u1a[q] = u3a[q] = Q6_V_vzero();
                    } else {
                        const uint32_t idx = r - r_base;
                        u1a[q] = hf_f23_dequant_vec(r1a[q], d1a[q], v_sw1a, v_ws1a, as, idx, 0u, 1u, s->is_int4_2x, s->dual_act);
                        u3a[q] = hf_f23_dequant_vec(r3a[q], d3a[q], v_sw3a, v_ws3a, as, idx, slot3_hi, slot3_lo, s->is_int4_2x, s->dual_act);
                        ++n_valid;
                    }
                }
                hf_hvx_silu_f32_x4_fast16(&u1a[0], &u1a[1], &u1a[2], &u1a[3]);
                if (has_b) {
                    const uint32_t lo = (rg - rg_beg) * 4u;
                    for (uint32_t q = 0u; q < n_valid; ++q) {
                        HVX_Vector ya = Q6_Vsf_vmpy_VsfVsf(u1a[q], u3a[q]);
                        v_thr_amax = Q6_Vsf_vmax_VsfVsf(v_thr_amax, Q6_V_vand_VV(ya, absm));
                        tmp_a[lo + q] = ya;
                    }
                } else {
                    for (uint32_t q = 0u; q < n_valid; ++q) {
                        HVX_Vector ya = Q6_Vsf_vmpy_VsfVsf(u1a[q], u3a[q]);
                        v_thr_amax = Q6_Vsf_vmax_VsfVsf(v_thr_amax, Q6_V_vand_VV(ya, absm));
                        uint8_t tmp[128] __attribute__((aligned(128)));
                        *(HVX_Vector *)tmp = hf_f32pair_to_seq_f16(ya, Q6_V_vzero());
                        memcpy(s->c_f16 + (size_t)(rm0 + q) * s->N + nb0, tmp, 64u);
                    }
                }
            }
        }

        if (has_b) {
            const HVX_Vector v_sw1b = hf_load_u(s->col_scale1 + nb1);
            const HVX_Vector v_ws1b = s->col_wsum1 ? hf_load_u(s->col_wsum1 + nb1) : Q6_V_vzero();
            const HVX_Vector v_sw3b = hf_load_u(s->col_scale3 + nb1);
            const HVX_Vector v_ws3b = s->col_wsum3 ? hf_load_u(s->col_wsum3 + nb1) : Q6_V_vzero();
            const uint8_t *c1b = s->vtcm_c1 + t1 * 8192u, *c3b = s->vtcm_c3 + t1 * 8192u;
            const uint8_t *l1b = s->dual_act ? (s->vtcm_c1_lo + t1 * 8192u) : NULL;
            const uint8_t *l3b = s->dual_act ? (s->vtcm_c3_lo + t1 * 8192u) : NULL;
            for (uint32_t rg = rg_beg; rg < rg_end; ++rg) {
                const uint32_t rm0 = mb + rg * 4u;
                if (rm0 >= s->M) break;
                HVX_Vector r1b[4], r3b[4], d1b[4], d3b[4], u1b[4], u3b[4];
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c1b + 0u))[rg],    ((const HVX_Vector *)(c1b + 2048u))[rg],
                                       ((const HVX_Vector *)(c1b + 4096u))[rg], ((const HVX_Vector *)(c1b + 6144u))[rg],
                                       &r1b[0], &r1b[1], &r1b[2], &r1b[3]);
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c3b + 0u))[rg],    ((const HVX_Vector *)(c3b + 2048u))[rg],
                                       ((const HVX_Vector *)(c3b + 4096u))[rg], ((const HVX_Vector *)(c3b + 6144u))[rg],
                                       &r3b[0], &r3b[1], &r3b[2], &r3b[3]);
                if (s->dual_act) {
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l1b + 0u))[rg],    ((const HVX_Vector *)(l1b + 2048u))[rg],
                                           ((const HVX_Vector *)(l1b + 4096u))[rg], ((const HVX_Vector *)(l1b + 6144u))[rg],
                                           &d1b[0], &d1b[1], &d1b[2], &d1b[3]);
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l3b + 0u))[rg],    ((const HVX_Vector *)(l3b + 2048u))[rg],
                                           ((const HVX_Vector *)(l3b + 4096u))[rg], ((const HVX_Vector *)(l3b + 6144u))[rg],
                                           &d3b[0], &d3b[1], &d3b[2], &d3b[3]);
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) { d1b[q] = d3b[q] = Q6_V_vzero(); }
                }
                uint32_t n_valid = 0u;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t r = rm0 + q;
                    if (r >= s->M) {
                        u1b[q] = u3b[q] = Q6_V_vzero();
                    } else {
                        const uint32_t idx = r - r_base;
                        u1b[q] = hf_f23_dequant_vec(r1b[q], d1b[q], v_sw1b, v_ws1b, as, idx, 0u, 1u, s->is_int4_2x, s->dual_act);
                        u3b[q] = hf_f23_dequant_vec(r3b[q], d3b[q], v_sw3b, v_ws3b, as, idx, slot3_hi, slot3_lo, s->is_int4_2x, s->dual_act);
                        ++n_valid;
                    }
                }
                hf_hvx_silu_f32_x4_fast16(&u1b[0], &u1b[1], &u1b[2], &u1b[3]);
                const uint32_t lo = (rg - rg_beg) * 4u;
                for (uint32_t q = 0u; q < n_valid; ++q) {
                    HVX_Vector yb = Q6_Vsf_vmpy_VsfVsf(u1b[q], u3b[q]);
                    v_thr_amax = Q6_Vsf_vmax_VsfVsf(v_thr_amax, Q6_V_vand_VV(yb, absm));
                    hf_store_u(s->c_f16 + (size_t)(rm0 + q) * s->N + nb0, hf_f32pair_to_seq_f16(tmp_a[lo + q], yb));
                }
            }
        }
    }
    if (__builtin_expect(hf_hvx_hmax_f32(v_thr_amax) > 32768.0f, 0)) {
        hf_f23_strip_spike = 1u;
    }
}

static void hf_hvx_f23_unpack_c_swiglu(uint32_t ith, uint32_t nth, void *arg) {
    const hf_f23_ctx_t *s = (const hf_f23_ctx_t *)arg;
    const uint32_t r_base   = s->m0 * 64u;
    const uint32_t bn32     = s->is_int4_2x ? (s->bn * 2u) : s->bn;
    const uint32_t n0_32    = s->is_int4_2x ? (s->n0 * 2u) : s->n0;
    const uint32_t as       = s->a_slot;
    const uint32_t slot3_hi = s->shared_act ? 0u : 2u;
    const uint32_t slot3_lo = s->shared_act ? 1u : 3u;

    if (s->out_bf16_rot) {
        hf_hvx_f23_fast_bf16_rot_4rg(ith, nth, s);
        return;
    }
    if (s->out_scaled_f16) {
        if (hf_f23_strip_spike) {
            hf_hvx_f23_unpack_c_scaled_f16_exact(ith, nth, arg);
        } else {
            hf_hvx_f23_fast_scaled_f16_4rg(ith, nth, s);
        }
        return;
    }

    if (s->c_is_f16 && ((bn32 & 1u) == 0u)) {
        const uint32_t bn64 = bn32 >> 1;
        const uint32_t tot_pairs = s->bm * bn64;
        for (uint32_t p = ith; p < tot_pairs; p += nth) {
            const uint32_t bi = p / bn64, bj64 = p % bn64;
            const uint32_t bj0 = bj64 * 2u, bj1 = bj0 + 1u;
            const uint32_t mb = (s->m0 + bi) * 64u;
            const uint32_t nb0 = (n0_32 + bj0) * 32u, nb1 = (n0_32 + bj1) * 32u;
            if (nb0 >= s->N) continue;
            const size_t t0 = (size_t)bi * bn32 + bj0;
            const size_t t1 = (size_t)bi * bn32 + bj1;

            const HVX_Vector v_sw1a = hf_load_u(s->col_scale1 + nb0);
            const HVX_Vector v_ws1a = s->col_wsum1 ? hf_load_u(s->col_wsum1 + nb0) : Q6_V_vzero();
            const HVX_Vector v_sw3a = hf_load_u(s->col_scale3 + nb0);
            const HVX_Vector v_ws3a = s->col_wsum3 ? hf_load_u(s->col_wsum3 + nb0) : Q6_V_vzero();

            const HVX_Vector v_sw1b = (nb1 < s->N) ? hf_load_u(s->col_scale1 + nb1) : Q6_V_vzero();
            const HVX_Vector v_ws1b = (nb1 < s->N && s->col_wsum1) ? hf_load_u(s->col_wsum1 + nb1) : Q6_V_vzero();
            const HVX_Vector v_sw3b = (nb1 < s->N) ? hf_load_u(s->col_scale3 + nb1) : Q6_V_vzero();
            const HVX_Vector v_ws3b = (nb1 < s->N && s->col_wsum3) ? hf_load_u(s->col_wsum3 + nb1) : Q6_V_vzero();

            const uint8_t *c1a = s->vtcm_c1 + t0 * 8192u, *c3a = s->vtcm_c3 + t0 * 8192u;
            const uint8_t *c1b = s->vtcm_c1 + t1 * 8192u, *c3b = s->vtcm_c3 + t1 * 8192u;
            const uint8_t *l1a = s->dual_act ? (s->vtcm_c1_lo + t0 * 8192u) : NULL;
            const uint8_t *l3a = s->dual_act ? (s->vtcm_c3_lo + t0 * 8192u) : NULL;
            const uint8_t *l1b = s->dual_act ? (s->vtcm_c1_lo + t1 * 8192u) : NULL;
            const uint8_t *l3b = s->dual_act ? (s->vtcm_c3_lo + t1 * 8192u) : NULL;

            for (uint32_t rg = 0u; rg < 16u; ++rg) {
                const uint32_t rm0 = mb + rg * 4u;
                if (rm0 >= s->M) break;
                HVX_Vector r1a[4], r3a[4], r1b[4], r3b[4];
                HVX_Vector d1a[4], d3a[4], d1b[4], d3b[4];
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c1a + 0u))[rg],    ((const HVX_Vector *)(c1a + 2048u))[rg],
                                       ((const HVX_Vector *)(c1a + 4096u))[rg], ((const HVX_Vector *)(c1a + 6144u))[rg],
                                       &r1a[0], &r1a[1], &r1a[2], &r1a[3]);
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c3a + 0u))[rg],    ((const HVX_Vector *)(c3a + 2048u))[rg],
                                       ((const HVX_Vector *)(c3a + 4096u))[rg], ((const HVX_Vector *)(c3a + 6144u))[rg],
                                       &r3a[0], &r3a[1], &r3a[2], &r3a[3]);
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c1b + 0u))[rg],    ((const HVX_Vector *)(c1b + 2048u))[rg],
                                       ((const HVX_Vector *)(c1b + 4096u))[rg], ((const HVX_Vector *)(c1b + 6144u))[rg],
                                       &r1b[0], &r1b[1], &r1b[2], &r1b[3]);
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c3b + 0u))[rg],    ((const HVX_Vector *)(c3b + 2048u))[rg],
                                       ((const HVX_Vector *)(c3b + 4096u))[rg], ((const HVX_Vector *)(c3b + 6144u))[rg],
                                       &r3b[0], &r3b[1], &r3b[2], &r3b[3]);
                if (s->dual_act) {
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l1a + 0u))[rg],    ((const HVX_Vector *)(l1a + 2048u))[rg],
                                           ((const HVX_Vector *)(l1a + 4096u))[rg], ((const HVX_Vector *)(l1a + 6144u))[rg],
                                           &d1a[0], &d1a[1], &d1a[2], &d1a[3]);
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l3a + 0u))[rg],    ((const HVX_Vector *)(l3a + 2048u))[rg],
                                           ((const HVX_Vector *)(l3a + 4096u))[rg], ((const HVX_Vector *)(l3a + 6144u))[rg],
                                           &d3a[0], &d3a[1], &d3a[2], &d3a[3]);
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l1b + 0u))[rg],    ((const HVX_Vector *)(l1b + 2048u))[rg],
                                           ((const HVX_Vector *)(l1b + 4096u))[rg], ((const HVX_Vector *)(l1b + 6144u))[rg],
                                           &d1b[0], &d1b[1], &d1b[2], &d1b[3]);
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l3b + 0u))[rg],    ((const HVX_Vector *)(l3b + 2048u))[rg],
                                           ((const HVX_Vector *)(l3b + 4096u))[rg], ((const HVX_Vector *)(l3b + 6144u))[rg],
                                           &d3b[0], &d3b[1], &d3b[2], &d3b[3]);
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        d1a[q] = d3a[q] = d1b[q] = d3b[q] = Q6_V_vzero();
                    }
                }
                HVX_Vector u1a[4], u3a[4], u1b[4], u3b[4];
                uint32_t n_valid = 0u;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t r = rm0 + q;
                    if (r >= s->M) {
                        u1a[q] = u3a[q] = u1b[q] = u3b[q] = Q6_V_vzero();
                    } else {
                        const uint32_t idx = r - r_base;
                        u1a[q] = hf_f23_dequant_vec(r1a[q], d1a[q], v_sw1a, v_ws1a, as, idx, 0u, 1u, s->is_int4_2x, s->dual_act);
                        u3a[q] = hf_f23_dequant_vec(r3a[q], d3a[q], v_sw3a, v_ws3a, as, idx, slot3_hi, slot3_lo, s->is_int4_2x, s->dual_act);
                        u1b[q] = hf_f23_dequant_vec(r1b[q], d1b[q], v_sw1b, v_ws1b, as, idx, 0u, 1u, s->is_int4_2x, s->dual_act);
                        u3b[q] = hf_f23_dequant_vec(r3b[q], d3b[q], v_sw3b, v_ws3b, as, idx, slot3_hi, slot3_lo, s->is_int4_2x, s->dual_act);
                        ++n_valid;
                    }
                }
                hf_hvx_silu_f32_x4(&u1a[0], &u1a[1], &u1a[2], &u1a[3]);
                hf_hvx_silu_f32_x4(&u1b[0], &u1b[1], &u1b[2], &u1b[3]);
                for (uint32_t q = 0u; q < n_valid; ++q) {
                    HVX_Vector ya = Q6_Vsf_vmpy_VsfVsf(u1a[q], u3a[q]);
                    HVX_Vector yb = Q6_Vsf_vmpy_VsfVsf(u1b[q], u3b[q]);
                    hf_store_u(s->c_f16 + (size_t)(rm0 + q) * s->N + nb0, hf_f32pair_to_seq_f16(ya, yb));
                }
            }
        }
        return;
    }

    const uint32_t tot = s->bm * bn32;
    for (uint32_t t = ith; t < tot; t += nth) {
        const uint32_t bi = t / bn32, bj32 = t % bn32;
        const uint32_t mb = (s->m0 + bi) * 64u, nb = (n0_32 + bj32) * 32u;
        if (nb >= s->N) continue;

        const HVX_Vector v_sw1 = hf_load_u(s->col_scale1 + nb);
        const HVX_Vector v_ws1 = s->col_wsum1 ? hf_load_u(s->col_wsum1 + nb) : Q6_V_vzero();
        const HVX_Vector v_sw3 = hf_load_u(s->col_scale3 + nb);
        const HVX_Vector v_ws3 = s->col_wsum3 ? hf_load_u(s->col_wsum3 + nb) : Q6_V_vzero();

        const uint8_t *c1 = s->vtcm_c1 + (size_t)t * 8192u;
        const uint8_t *c3 = s->vtcm_c3 + (size_t)t * 8192u;
        const uint8_t *l1 = s->dual_act ? (s->vtcm_c1_lo + (size_t)t * 8192u) : NULL;
        const uint8_t *l3 = s->dual_act ? (s->vtcm_c3_lo + (size_t)t * 8192u) : NULL;

        for (uint32_t rg = 0u; rg < 16u; ++rg) {
            const uint32_t rm0 = mb + rg * 4u;
            if (rm0 >= s->M) break;
            HVX_Vector vr1[4], vr3[4], vl1[4], vl3[4];
            hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c1 + 0u))[rg],    ((const HVX_Vector *)(c1 + 2048u))[rg],
                                   ((const HVX_Vector *)(c1 + 4096u))[rg], ((const HVX_Vector *)(c1 + 6144u))[rg],
                                   &vr1[0], &vr1[1], &vr1[2], &vr1[3]);
            hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(c3 + 0u))[rg],    ((const HVX_Vector *)(c3 + 2048u))[rg],
                                   ((const HVX_Vector *)(c3 + 4096u))[rg], ((const HVX_Vector *)(c3 + 6144u))[rg],
                                   &vr3[0], &vr3[1], &vr3[2], &vr3[3]);
            if (s->dual_act) {
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l1 + 0u))[rg],    ((const HVX_Vector *)(l1 + 2048u))[rg],
                                       ((const HVX_Vector *)(l1 + 4096u))[rg], ((const HVX_Vector *)(l1 + 6144u))[rg],
                                       &vl1[0], &vl1[1], &vl1[2], &vl1[3]);
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(l3 + 0u))[rg],    ((const HVX_Vector *)(l3 + 2048u))[rg],
                                       ((const HVX_Vector *)(l3 + 4096u))[rg], ((const HVX_Vector *)(l3 + 6144u))[rg],
                                       &vl3[0], &vl3[1], &vl3[2], &vl3[3]);
            } else {
                for (uint32_t q = 0u; q < 4u; ++q) { vl1[q] = vl3[q] = Q6_V_vzero(); }
            }
            HVX_Vector u1[4], u3[4];
            uint32_t n_valid = 0u;
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t r = rm0 + q;
                if (r >= s->M) {
                    u1[q] = u3[q] = Q6_V_vzero();
                } else {
                    const uint32_t idx = r - r_base;
                    u1[q] = hf_f23_dequant_vec(vr1[q], vl1[q], v_sw1, v_ws1, as, idx, 0u, 1u, s->is_int4_2x, s->dual_act);
                    u3[q] = hf_f23_dequant_vec(vr3[q], vl3[q], v_sw3, v_ws3, as, idx, slot3_hi, slot3_lo, s->is_int4_2x, s->dual_act);
                    ++n_valid;
                }
            }
            hf_hvx_silu_f32_x4(&u1[0], &u1[1], &u1[2], &u1[3]);
            for (uint32_t q = 0u; q < n_valid; ++q) {
                const uint32_t r = rm0 + q;
                HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(u1[q], u3[q]);
                if (!s->c_is_f16) {
                    hf_store_u(s->c_f32 + (size_t)r * s->N + nb, y);
                } else {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    *(HVX_Vector *)tmp = hf_f32pair_to_seq_f16(y, Q6_V_vzero());
                    memcpy(s->c_f16 + (size_t)r * s->N + nb, tmp, 64u);
                }
            }
        }
    }
}

typedef struct {
    hf_f23_ctx_t *unp_c;
    hf_f23_ctx_t *unp_b;
    hf_f23_ctx_t *pack_a;
    bool          do_c;
    bool          do_b;
    bool          do_pack_a;
} hf_f23_comb_t;

static void hf_hvx_f23_ring3_combined(uint32_t ith, uint32_t nth, void *arg) {
    hf_f23_comb_t *cb = (hf_f23_comb_t *)arg;
    if (cb->do_b)      hf_hvx_f23_unpack_b_staged(ith, nth, cb->unp_b);
    if (cb->do_c)      hf_hvx_f23_unpack_c_swiglu(ith, nth, cb->unp_c);
    if (cb->do_pack_a) hf_hvx_f23_pack_a(ith, nth, cb->pack_a);
}

static inline size_t hf_f23_vtcm_bytes(
    uint32_t bm, uint32_t bn, uint32_t kt, size_t b_col_b, size_t p_col_b,
    bool is_vlut, bool is_int4_2x, bool shared_act, bool dual_act,
    bool use_db, bool use_pipe, bool use_ring3, bool use_db_a, bool use_stagger
) {
    const size_t sz_b  = HF_ALIGN_UP((size_t)bn * b_col_b, 2048u);
    const size_t sz_p  = is_vlut ? HF_ALIGN_UP((size_t)bn * p_col_b, 2048u) : 0u;
    const size_t sz_a1 = HF_ALIGN_UP((size_t)bm * (size_t)kt * 2048u, 2048u);
    const size_t sz_c1 = HF_ALIGN_UP((size_t)bm * (size_t)bn * (is_int4_2x ? 16384u : 8192u), 2048u);
    const size_t a_cnt = (shared_act ? 1u : 2u) * (dual_act ? 2u : 1u) * (use_db_a ? 2u : 1u);
    const size_t p_cnt = (use_db && is_vlut) ? (use_ring3 ? 2u : 1u) : 0u;
    const size_t b_grp = 2u * sz_b;
    const size_t b_tot = use_db ? (hf_stagger_2k(b_grp, use_stagger) + b_grp) : b_grp;
    const size_t c_grp = 2u * (dual_act ? 2u : 1u) * sz_c1;
    const size_t c_tot = use_pipe ? (hf_stagger_2k(c_grp, use_stagger) + c_grp) : c_grp;
    return 4096u + b_tot + 2u * p_cnt * sz_p + a_cnt * sz_a1 + c_tot;
}

static bool hf_f23_pick_tile_ex(
    size_t vtcm_size, uint32_t mt, uint32_t nt_blk, uint32_t kt,
    size_t b_col_b, size_t p_col_b, size_t c_blk_b,
    bool is_vlut, bool is_int4_2x, bool shared_act, bool dual_act,
    bool use_db, bool use_pipe, bool use_ring3, bool use_db_a, bool prefer_even_bn,
    uint32_t *out_bm, uint32_t *out_bn
) {
    const size_t lim    = hf_vtcm_safe_limit(vtcm_size);
    const size_t avail  = (lim > 4096u) ? (lim - 4096u) : 0u;
    const size_t a_cnt  = (shared_act ? 1u : 2u) * (dual_act ? 2u : 1u) * (use_db_a ? 2u : 1u);
    const size_t p_cnt  = (use_db && is_vlut) ? (use_ring3 ? 2u : 1u) : 0u;
    const uint32_t bm_cap = HF_MIN(mt, HF_MIN(HF_MAX_BM_64, (uint32_t)HTR_OP23_BM));
    const uint32_t min_bn = HF_MIN(nt_blk, 2u);

    const size_t vlut_hvx_ovh = (p_col_b <= (size_t)kt * 512u) ? ((size_t)kt * 64u) : ((size_t)kt * 256u);
    const size_t src_w_b  = 2u * (is_vlut ? (p_col_b + vlut_hvx_ovh) : b_col_b);

    uint32_t best_bm = 0u, best_bn = 0u;
    uint64_t best_cost = ~0ULL;

    for (uint32_t bm_try = bm_cap; bm_try >= 1u; --bm_try) {
        const uint32_t ns     = (mt + bm_try - 1u) / bm_try;
        const uint32_t bm_bal = (mt + ns - 1u) / ns;
        if (bm_bal != bm_try && bm_try > 1u) continue;

        const size_t sz_a_tot = a_cnt * HF_ALIGN_UP((size_t)bm_bal * (size_t)kt * 2048u, 2048u);
        if (sz_a_tot >= avail) continue;
        const size_t rem_v = avail - sz_a_tot;
        const size_t per_n = 2u * (use_db ? 2u : 1u) * b_col_b
                           + 2u * p_cnt * p_col_b
                           + 2u * (use_pipe ? 2u : 1u) * (size_t)bm_bal * c_blk_b;
        uint32_t bn = per_n ? (uint32_t)(rem_v / per_n) : 0u;
        if (bn > nt_blk) bn = nt_blk;
        if ((uint32_t)HTR_OP23_BN > 0u && bn > (uint32_t)HTR_OP23_BN) bn = (uint32_t)HTR_OP23_BN;
        while (bn > 0u && hf_f23_vtcm_bytes(bm_bal, bn, kt, b_col_b, p_col_b, is_vlut, is_int4_2x,
                                            shared_act, dual_act, use_db, use_pipe, use_ring3, use_db_a, false) > lim) {
            bn--;
        }
        if (prefer_even_bn && !is_int4_2x && bn >= 4u && (bn & 1u) != 0u && bn < nt_blk) {
            bn--;
        }
        if (bn < min_bn && bm_bal > 1u) continue;
        if (bn < 1u) continue;

        const uint32_t S = (nt_blk + bn - 1u) / bn;
        const uint64_t pass_cost = (uint64_t)ns * (uint64_t)nt_blk * (uint64_t)src_w_b;
        const uint64_t step_cost = (uint64_t)ns * (uint64_t)S * 98304ULL;
        const uint64_t tail_cost = (uint64_t)(ns * bm_bal - mt) * (uint64_t)nt_blk * 128ULL;
        const uint64_t tot_cost  = pass_cost + step_cost + tail_cost;
        if (tot_cost < best_cost) {
            best_cost = tot_cost;
            best_bm   = bm_bal;
            best_bn   = bn;
        }
    }
    if (best_bm == 0u || best_bn == 0u) return false;
    if (hf_f23_vtcm_bytes(best_bm, best_bn, kt, b_col_b, p_col_b, is_vlut, is_int4_2x,
                          shared_act, dual_act, use_db, use_pipe, use_ring3, use_db_a, false) > lim) {
        return false;
    }
    *out_bm = best_bm;
    *out_bn = best_bn;
    return true;
}

static bool hf_f23_pick_tile(
    size_t vtcm_size, uint32_t mt, uint32_t nt_blk, uint32_t kt,
    size_t b_col_b, size_t p_col_b, size_t c_blk_b,
    bool is_vlut, bool is_int4_2x, bool shared_act, bool dual_act,
    bool use_db, bool use_pipe, bool use_ring3, bool use_db_a,
    uint32_t *out_bm, uint32_t *out_bn
) {
    return hf_f23_pick_tile_ex(vtcm_size, mt, nt_blk, kt, b_col_b, p_col_b, c_blk_b,
                               is_vlut, is_int4_2x, shared_act, dual_act, use_db, use_pipe,
                               use_ring3, use_db_a, false, out_bm, out_bn);
}

static int hf_op_ffn_gate_up_fused(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    const uint32_t H_out = d->n ? d->n : d->h_mid;
    if (!d->m || !H_out || !d->k || (d->k % 128u) != 0u || d->k > HF_MAX_K_SCR) return -230;
    if (!d->va_a || !d->va_b || !d->va_b3 || !d->va_c || !d->va_scale || !d->va_scale3) return -231;

    const bool is_vlut1       = (d->weight_fmt == HF_FMT_VLUT4_SINGLE);
    const bool is_vlut2       = (d->weight_fmt == HF_FMT_VLUT4_TWO_LEVEL);
    const bool is_mulscale_m8 = (d->weight_fmt == HF_FMT_MULSCALE_M8);
    const bool is_vlut        = is_vlut1 || is_vlut2 || is_mulscale_m8;
    const bool is_int4_1x     = (d->weight_fmt == HF_FMT_INT4_1X_HMX);
    const bool is_int4_2x     = (d->weight_fmt == HF_FMT_INT4_2X_HMX);
    const bool is_int8        = (d->weight_fmt == HF_FMT_INT8_HMX);
    if (!is_vlut && !is_int4_1x && !is_int4_2x && !is_int8) return -232;

    const uint32_t kt = d->k / 32u;
    if ((is_vlut2 || is_mulscale_m8) && (kt % 4u) != 0u) return -233;

    const bool dual_act       = (d->act_mode == HF_ACT_U8_DUAL_RES) && is_int8;
    const bool two_segs_64_w1 = (d->flags & HF_FLAG_TWO_LVL_64) != 0u;
    const bool two_segs_64_w3 = (d->param[1] & 1u) ? ((d->param[0] & HF_FLAG_TWO_LVL_64) != 0u) : two_segs_64_w1;
    const bool use_swap       = ((d->flags & HF_FLAG_USE_SWAPACC) != 0u) && !is_int4_2x;
    const bool out_bf16_rot   = (d->flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) != 0u;
    const bool out_scaled_f16 = (!out_bf16_rot) && ((d->flags & HF_FLAG_EXT_F23_OUT_SCALED_FP16) != 0u);

    const bool expl_fold      = (d->param[1] & 2u) != 0u;
    const bool has_fold1_flag = (d->flags & HF_FLAG_HAS_FOLD) != 0u;
    const bool has_fold3_flag = expl_fold ? ((d->param[0] & HF_FLAG_HAS_FOLD) != 0u) : true;
    const float *fold1        = (has_fold1_flag && d->va_fold)  ? (const float *)(uintptr_t)d->va_fold  : NULL;
    const float *fold3        = (has_fold3_flag && d->va_fold2) ? (const float *)(uintptr_t)d->va_fold2 : NULL;
    const bool has_fold1      = (fold1 != NULL);
    const bool has_fold3      = (fold3 != NULL);

    bool shared_act = ((d->flags & HF_FLAG_EXT_F23_SHARED_ACT) != 0u) ||
                      (!has_fold1 && !has_fold3) ||
                      (has_fold1 && has_fold3 && (fold1 == fold3));
    if (!shared_act && has_fold1 && has_fold3 &&
        memcmp(fold1, fold3, (size_t)d->k * sizeof(float)) == 0) {
        shared_act = true;
    }

    const uint32_t src_btb = (is_vlut2 || is_mulscale_m8) ? 544u : ((is_vlut1 || is_int4_1x) ? 512u : 1024u);
    const uint32_t hmx_btb = is_int4_1x ? 512u : 1024u;
    const uint32_t mt      = (d->m + 63u) / 64u;
    const uint32_t nt_blk  = is_int4_2x ? ((H_out + 63u) / 64u) : ((H_out + 31u) / 32u);

    const size_t b_col_b = (size_t)kt * hmx_btb;
    const size_t p_col_b = is_vlut ? ((size_t)kt * src_btb) : 0u;
    const size_t c_blk_b = (is_int4_2x ? 16384u : 8192u) * (dual_act ? 2u : 1u);
    const bool use_db    = ((d->flags & HF_FLAG_USE_DMA_B) != 0u) && (env->n_dma > 0u) && (env->dma_start != NULL);
    const bool use_pipe  = use_db && (env->hmx_start != NULL) && (env->hmx_wait != NULL);

    const bool c_is_16b_out = ((d->flags & HF_FLAG_C_IS_F32) == 0u) || out_bf16_rot || out_scaled_f16;
    bool use_ring3 = use_pipe && is_vlut;
    uint32_t bm = 1u, bn = 1u;
    if (use_ring3) {
        if (!hf_f23_pick_tile_ex(env->vtcm_size, mt, nt_blk, kt, b_col_b, p_col_b, c_blk_b,
                                 is_vlut, is_int4_2x, shared_act, dual_act, use_db, use_pipe,
                                 true, false, c_is_16b_out, &bm, &bn)) {
            use_ring3 = false;
        }
    }
    if (!use_ring3) {
        if (!hf_f23_pick_tile_ex(env->vtcm_size, mt, nt_blk, kt, b_col_b, p_col_b, c_blk_b,
                                 is_vlut, is_int4_2x, shared_act, dual_act, use_db, use_pipe,
                                 false, false, c_is_16b_out, &bm, &bn)) {
            return -234;
        }
    }

    const uint32_t ns_base = (mt + bm - 1u) / bm;
    const uint32_t s_base  = (nt_blk + bn - 1u) / bn;
    bool use_db_a = false;
    if ((HTR_OP23_DB_A != 0u) && use_pipe && (mt > bm)) {
        const bool w_res_try = (nt_blk <= bn);
        const bool db_b_try  = w_res_try ? false : use_db;
        const bool r3_try    = w_res_try ? false : use_ring3;
        uint32_t bm_db = 0u, bn_db = 0u;
        if (hf_f23_pick_tile_ex(env->vtcm_size, mt, nt_blk, kt, b_col_b, p_col_b, c_blk_b,
                                is_vlut, is_int4_2x, shared_act, dual_act, db_b_try, use_pipe,
                                r3_try, true, c_is_16b_out, &bm_db, &bn_db)) {
            const uint32_t ns_db = (mt + bm_db - 1u) / bm_db;
            const uint32_t s_db  = (nt_blk + bn_db - 1u) / bn_db;
            const bool no_bloat  = (ns_db < ns_base) || (ns_db == ns_base && (ns_db * s_db) <= (ns_base * s_base));
            if (no_bloat &&
                ((w_res_try && bn_db >= nt_blk) ||
                 (!w_res_try && bn_db >= HF_MIN(nt_blk, 2u) && s_db >= 2u))) {
                use_db_a = true;
                bm = bm_db;
                bn = bn_db;
            }
        }
    }

    const bool weight_res = use_pipe && (nt_blk <= bn);
    const bool alloc_db_b = use_db && !weight_res;
    const bool alloc_r3   = use_ring3 && !weight_res;
    const size_t lim      = hf_vtcm_safe_limit(env->vtcm_size);

    const bool use_stagger = (hf_f23_vtcm_bytes(bm, bn, kt, b_col_b, p_col_b, is_vlut, is_int4_2x,
                                                shared_act, dual_act, alloc_db_b, use_pipe, alloc_r3, use_db_a, true) <= lim);

    uint8_t *vtcm = env->vtcm_base;
    uint8_t *vs0 = vtcm + 0u, *vs1 = vtcm + 256u, *vs2 = vtcm + 512u, *vs3 = vtcm + 768u;
    hf_hmx_init_scale_int_zb(vs0, 0u);  hf_hmx_init_scale_int_zb(vs1, 8u);
    hf_hmx_init_scale_int_zb(vs2, 16u); hf_hmx_init_scale_int_zb(vs3, 24u);

    const size_t sz_b  = HF_ALIGN_UP((size_t)bn * b_col_b, 2048u);
    const size_t sz_p  = is_vlut ? HF_ALIGN_UP((size_t)bn * p_col_b, 2048u) : 0u;
    const size_t sz_a1 = HF_ALIGN_UP((size_t)bm * kt * 2048u, 2048u);
    const size_t sz_c1 = HF_ALIGN_UP((size_t)bm * bn * (is_int4_2x ? 16384u : 8192u), 2048u);
    const size_t b_grp = 2u * sz_b;
    const size_t st_b  = hf_stagger_2k(b_grp, alloc_db_b && use_stagger);
    const size_t c_grp = 2u * (dual_act ? 2u : 1u) * sz_c1;
    const size_t st_c  = hf_stagger_2k(c_grp, use_pipe && use_stagger);

    uint8_t *p = vtcm + 4096u;
    uint8_t *vb1_0 = p;
    uint8_t *vb3_0 = p + sz_b;
    p += alloc_db_b ? st_b : b_grp;
    uint8_t *vb1_1 = alloc_db_b ? p : vb1_0;
    uint8_t *vb3_1 = alloc_db_b ? (p + sz_b) : vb3_0;
    if (alloc_db_b) p += b_grp;

    uint8_t *vp1_0 = (alloc_db_b && is_vlut) ? p : NULL; if (vp1_0) p += sz_p;
    uint8_t *vp3_0 = (alloc_db_b && is_vlut) ? p : NULL; if (vp3_0) p += sz_p;
    uint8_t *vp1_1 = (alloc_r3 && vp1_0) ? p : vp1_0;    if (alloc_r3 && vp1_0) p += sz_p;
    uint8_t *vp3_1 = (alloc_r3 && vp3_0) ? p : vp3_0;    if (alloc_r3 && vp3_0) p += sz_p;

    uint8_t *va1_0    = p; p += sz_a1;
    uint8_t *va1_1    = use_db_a ? p : va1_0; if (use_db_a) p += sz_a1;
    uint8_t *va1_0_lo = dual_act ? p : NULL;  if (dual_act) p += sz_a1;
    uint8_t *va1_1_lo = (dual_act && use_db_a) ? p : va1_0_lo; if (dual_act && use_db_a) p += sz_a1;

    uint8_t *va3_0    = shared_act ? va1_0 : p; if (!shared_act) p += sz_a1;
    uint8_t *va3_1    = shared_act ? va1_1 : (use_db_a ? p : va3_0); if (!shared_act && use_db_a) p += sz_a1;
    uint8_t *va3_0_lo = dual_act ? (shared_act ? va1_0_lo : p) : NULL; if (dual_act && !shared_act) p += sz_a1;
    uint8_t *va3_1_lo = dual_act ? (shared_act ? va1_1_lo : (use_db_a ? p : va3_0_lo)) : NULL;
    if (dual_act && !shared_act && use_db_a) p += sz_a1;

    uint8_t *vc1_0    = p;
    uint8_t *vc3_0    = vc1_0 + sz_c1;
    uint8_t *vc1_0_lo = dual_act ? (vc3_0 + sz_c1) : NULL;
    uint8_t *vc3_0_lo = dual_act ? (vc1_0_lo + sz_c1) : NULL;
    p += use_pipe ? st_c : c_grp;

    uint8_t *vc1_1    = use_pipe ? p : vc1_0;
    uint8_t *vc3_1    = use_pipe ? (vc1_1 + sz_c1) : vc3_0;
    uint8_t *vc1_1_lo = (use_pipe && dual_act) ? (vc3_1 + sz_c1) : vc1_0_lo;
    uint8_t *vc3_1_lo = (use_pipe && dual_act) ? (vc1_1_lo + sz_c1) : vc3_0_lo;
    if (use_pipe) p += c_grp;

    const size_t vtcm_used = (size_t)(p - vtcm);
    if (vtcm_used > env->vtcm_size) return -235;

    uint8_t lut1_bytes[128] __attribute__((aligned(128)));
    uint8_t lut3_bytes[128] __attribute__((aligned(128)));
    const int8_t *raw_lut1 = d->va_lut    ? (const int8_t *)(uintptr_t)d->va_lut    : NULL;
    const int8_t *raw_lut3 = d->va_scale2 ? (const int8_t *)(uintptr_t)d->va_scale2 : raw_lut1;
    if (is_vlut2) {
        if (raw_lut1 && two_segs_64_w1) hf_lut_v2_prep_cb64(lut1_bytes, raw_lut1);
        else                            hf_prep_vlut32_2lvl_128(lut1_bytes, raw_lut1);
        if (raw_lut3 && two_segs_64_w3) hf_lut_v2_prep_cb64(lut3_bytes, raw_lut3);
        else                            hf_prep_vlut32_2lvl_128(lut3_bytes, raw_lut3);
    } else if (is_vlut1 || is_mulscale_m8) {
        hf_prep_vlut32_1lvl(lut1_bytes, raw_lut1);
        hf_prep_vlut32_1lvl(lut3_bytes, raw_lut3);
    } else {
        memset(lut1_bytes, 0, sizeof(lut1_bytes));
        memset(lut3_bytes, 0, sizeof(lut3_bytes));
    }

    const uint64_t aux0 = hf_desc_get_aux_va0(d);
    const uint64_t aux1 = hf_desc_get_aux_va1(d);

    hf_f23_ctx_t s = {
        .env         = env,
        .a_f32       = (const float *)(uintptr_t)d->va_a,
        .a_f16       = (const uint16_t *)(uintptr_t)d->va_a,
        .b1_ptr      = (const uint8_t *)(uintptr_t)d->va_b,
        .b3_ptr      = (const uint8_t *)(uintptr_t)d->va_b3,
        .c_f32       = (float *)(uintptr_t)d->va_c,
        .c_f16       = (uint16_t *)(uintptr_t)d->va_c,
        .inv_fold_w2 = (out_bf16_rot && aux0) ? (const float *)(uintptr_t)aux0 : NULL,
        .row_minmax  = (out_bf16_rot && aux1) ? (float *)(uintptr_t)aux1 : NULL,
        .row_scale   = (out_scaled_f16 && aux1) ? (float *)(uintptr_t)aux1 : NULL,
        .col_scale1  = (const float *)(uintptr_t)d->va_scale,
        .col_scale3  = (const float *)(uintptr_t)d->va_scale3,
        .col_wsum1   = d->va_wsum ? (const int32_t *)(uintptr_t)d->va_wsum : NULL,
        .col_wsum3   = d->va_b2   ? (const int32_t *)(uintptr_t)d->va_b2   : NULL,
        .inv_fold1   = fold1,
        .inv_fold3   = fold3,
        .vs0 = vs0, .vs1 = vs1, .vs2 = vs2, .vs3 = vs3,
        .vtcm_b1 = vb1_0, .vtcm_b3 = vb3_0,
        .vtcm_b1_pf = vb1_1, .vtcm_b3_pf = vb3_1,
        .vtcm_p1_pf = vp1_0, .vtcm_p3_pf = vp3_0,
        .vtcm_a1 = va1_0, .vtcm_a1_lo = va1_0_lo,
        .vtcm_a3 = va3_0, .vtcm_a3_lo = va3_0_lo,
        .vtcm_c1 = vc1_0, .vtcm_c1_lo = vc1_0_lo,
        .vtcm_c3 = vc3_0, .vtcm_c3_lo = vc3_0_lo,
        .lut1_128b = lut1_bytes, .lut3_128b = lut3_bytes,
        .M = d->m, .N = H_out, .K = d->k, .mt = mt, .nt_blk = nt_blk, .kt = kt,
        .m0 = 0u, .bm = bm, .n0 = 0u, .bn = bn, .pf_n0 = 0u, .pf_bn = 0u,
        .a_slot = 0u, .pack_g0 = 0u, .pack_g1 = bm * 16u,
        .src_btb = src_btb, .hmx_btb = hmx_btb, .fmt = d->weight_fmt,
        .a_is_f16       = ((d->flags & HF_FLAG_A_IS_F32) == 0u),
        .c_is_f16       = c_is_16b_out,
        .out_bf16_rot   = out_bf16_rot,
        .out_scaled_f16 = out_scaled_f16,
        .is_vlut1       = is_vlut1,
        .is_vlut2       = is_vlut2,
        .is_mulscale_m8 = is_mulscale_m8,
        .two_segs_64_w1 = two_segs_64_w1,
        .two_segs_64_w3 = two_segs_64_w3,
        .is_int4_1x     = is_int4_1x,
        .is_int4_2x     = is_int4_2x,
        .use_h32        = (d->rot_mode == HF_ROT_FWHT32) && ((d->flags & HF_FLAG_A_PREROTATED) == 0u),
        .has_fold1      = has_fold1,
        .has_fold3      = has_fold3,
        .shared_act     = shared_act,
        .dual_act       = dual_act,
        .use_dma        = use_db,
        .use_swap       = use_swap,
    };

    const uint32_t iters      = d->iters ? d->iters : 1u;
    const uint32_t n_m_strips = (mt + bm - 1u) / bm;
    const uint32_t S          = (nt_blk + bn - 1u) / bn;

    for (uint32_t it = 0u; it < iters; ++it) {
        if (out_bf16_rot && s.row_minmax) {

            s.row_minmax[0] = 2e30f;
            s.row_minmax = NULL;
        }
        if (out_scaled_f16 && s.row_scale) {
            for (uint32_t r = 0u; r < s.M; ++r) s.row_scale[r] = 1.0f;
        }
        if (weight_res) {
            uint8_t *va1_arr[2]    = { va1_0, va1_1 };
            uint8_t *va3_arr[2]    = { va3_0, va3_1 };
            uint8_t *va1_lo_arr[2] = { va1_0_lo, va1_1_lo };
            uint8_t *va3_lo_arr[2] = { va3_0_lo, va3_1_lo };
            uint8_t *vc1_arr[2]    = { vc1_0, vc1_1 };
            uint8_t *vc3_arr[2]    = { vc3_0, vc3_1 };
            uint8_t *vc1_lo_arr[2] = { vc1_0_lo, vc1_1_lo };
            uint8_t *vc3_lo_arr[2] = { vc3_0_lo, vc3_1_lo };
            hf_f23_ctx_t s_dma, s_hmx, s_unp_c, s_pack;

            s_pack = s; s_pack.m0 = 0u; s_pack.bm = HF_MIN(bm, mt);
            s_pack.a_slot = 0u;
            s_pack.vtcm_a1 = va1_arr[0]; s_pack.vtcm_a1_lo = va1_lo_arr[0];
            s_pack.vtcm_a3 = va3_arr[0]; s_pack.vtcm_a3_lo = va3_lo_arr[0];
            s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;
            if (!is_vlut) {
                s_dma = s; s_dma.pf_n0 = 0u; s_dma.pf_bn = nt_blk;
                s_dma.vtcm_b1_pf = vb1_0; s_dma.vtcm_b3_pf = vb3_0;
                env->dma_start(env, hf_dma_f23_w13, &s_dma);
                env->run_hvx(env, hf_hvx_f23_pack_a, &s_pack);
                env->dma_wait(env);
            } else {
                hf_f23_ctx_t s_ld = s; s_ld.n0 = 0u; s_ld.bn = nt_blk;
                s_ld.vtcm_b1 = vb1_0; s_ld.vtcm_b3 = vb3_0;
                env->run_hvx(env, hf_hvx_f23_load_b_sync, &s_ld);
                env->run_hvx(env, hf_hvx_f23_pack_a, &s_pack);
            }

            if (use_db_a) {
                for (uint32_t m_idx = 0u; m_idx < n_m_strips; ++m_idx) {
                    const uint32_t a_idx = m_idx & 1u;
                    const uint32_t m0    = m_idx * bm;
                    s_hmx = s; s_hmx.m0 = m0; s_hmx.bm = HF_MIN(bm, mt - m0);
                    s_hmx.n0 = 0u; s_hmx.bn = nt_blk; s_hmx.a_slot = a_idx;
                    s_hmx.vtcm_a1 = va1_arr[a_idx]; s_hmx.vtcm_a1_lo = va1_lo_arr[a_idx];
                    s_hmx.vtcm_a3 = va3_arr[a_idx]; s_hmx.vtcm_a3_lo = va3_lo_arr[a_idx];
                    s_hmx.vtcm_b1 = vb1_0; s_hmx.vtcm_b3 = vb3_0;
                    s_hmx.vtcm_c1 = vc1_arr[a_idx]; s_hmx.vtcm_c1_lo = vc1_lo_arr[a_idx];
                    s_hmx.vtcm_c3 = vc3_arr[a_idx]; s_hmx.vtcm_c3_lo = vc3_lo_arr[a_idx];
                    env->hmx_start(env, hf_hmx_f23_run_core, &s_hmx);
                    const bool has_prev = (m_idx > 0u);
                    const bool has_next = (m_idx + 1u < n_m_strips);
                    if (has_next) {
                        const uint32_t nm0 = (m_idx + 1u) * bm;
                        const uint32_t na  = a_idx ^ 1u;
                        s_pack = s; s_pack.m0 = nm0; s_pack.bm = HF_MIN(bm, mt - nm0);
                        s_pack.a_slot = na;
                        s_pack.vtcm_a1 = va1_arr[na]; s_pack.vtcm_a1_lo = va1_lo_arr[na];
                        s_pack.vtcm_a3 = va3_arr[na]; s_pack.vtcm_a3_lo = va3_lo_arr[na];
                        s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;
                    }
                    if (has_prev && out_scaled_f16) hf_f23_strip_spike = 0u;
                    if (has_prev || has_next) {
                        hf_f23_comb_t comb = { &s_unp_c, NULL, &s_pack, has_prev, false, has_next };
                        env->run_hvx(env, hf_hvx_f23_ring3_combined, &comb);
                    }
                    if (__builtin_expect(has_prev && out_scaled_f16 && hf_f23_strip_spike, 0)) {
                        env->run_hvx(env, hf_hvx_f23_unpack_c_scaled_f16_exact, &s_unp_c);
                    }
                    env->hmx_wait(env);
                    s_unp_c = s_hmx;
                }
                if (out_scaled_f16) hf_f23_strip_spike = 0u;
                env->run_hvx(env, hf_hvx_f23_unpack_c_swiglu, &s_unp_c);
                if (__builtin_expect(out_scaled_f16 && hf_f23_strip_spike, 0)) {
                    env->run_hvx(env, hf_hvx_f23_unpack_c_scaled_f16_exact, &s_unp_c);
                }
            } else {
                for (uint32_t m_idx = 0u; m_idx < n_m_strips; ++m_idx) {
                    const uint32_t a_idx = m_idx & 1u;
                    const uint32_t m0    = m_idx * bm;
                    s_hmx = s; s_hmx.m0 = m0; s_hmx.bm = HF_MIN(bm, mt - m0);
                    s_hmx.n0 = 0u; s_hmx.bn = nt_blk; s_hmx.a_slot = a_idx;
                    s_hmx.vtcm_a1 = va1_0; s_hmx.vtcm_a1_lo = va1_0_lo;
                    s_hmx.vtcm_a3 = va3_0; s_hmx.vtcm_a3_lo = va3_0_lo;
                    s_hmx.vtcm_b1 = vb1_0; s_hmx.vtcm_b3 = vb3_0;
                    s_hmx.vtcm_c1 = vc1_0; s_hmx.vtcm_c1_lo = vc1_0_lo;
                    s_hmx.vtcm_c3 = vc3_0; s_hmx.vtcm_c3_lo = vc3_0_lo;
                    env->run_hmx(env, hf_hmx_f23_run_core, &s_hmx);
                    if (out_scaled_f16) hf_f23_strip_spike = 0u;
                    if (m_idx + 1u < n_m_strips) {
                        const uint32_t nm0 = (m_idx + 1u) * bm;
                        s_pack = s; s_pack.m0 = nm0; s_pack.bm = HF_MIN(bm, mt - nm0);
                        s_pack.a_slot = a_idx ^ 1u;
                        s_pack.vtcm_a1 = va1_0; s_pack.vtcm_a1_lo = va1_0_lo;
                        s_pack.vtcm_a3 = va3_0; s_pack.vtcm_a3_lo = va3_0_lo;
                        s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;
                        hf_f23_comb_t comb = { &s_hmx, NULL, &s_pack, true, false, true };
                        env->run_hvx(env, hf_hvx_f23_ring3_combined, &comb);
                    } else {
                        env->run_hvx(env, hf_hvx_f23_unpack_c_swiglu, &s_hmx);
                    }
                    if (__builtin_expect(out_scaled_f16 && hf_f23_strip_spike, 0)) {
                        env->run_hvx(env, hf_hvx_f23_unpack_c_scaled_f16_exact, &s_hmx);
                    }
                }
            }
            continue;
        }

        if (use_pipe) {

            uint8_t *va1_arr[2]    = { va1_0, va1_1 };
            uint8_t *va3_arr[2]    = { va3_0, va3_1 };
            uint8_t *va1_lo_arr[2] = { va1_0_lo, va1_1_lo };
            uint8_t *va3_lo_arr[2] = { va3_0_lo, va3_1_lo };
            uint8_t *vp1_arr[2]    = { vp1_0, vp1_1 }, *vp3_arr[2] = { vp3_0, vp3_1 };
            uint8_t *vb1_arr[2]    = { vb1_0, vb1_1 }, *vb3_arr[2] = { vb3_0, vb3_1 };
            uint8_t *vc1_arr[2]    = { vc1_0, vc1_1 }, *vc3_arr[2] = { vc3_0, vc3_1 };
            uint8_t *vc1_lo_arr[2] = { vc1_0_lo, vc1_1_lo }, *vc3_lo_arr[2] = { vc3_0_lo, vc3_1_lo };
            const uint32_t total_steps = n_m_strips * S;
            hf_f23_ctx_t s_dma, s_hmx, s_unp_b, s_unp_c, s_pack;

            s_pack = s;
            s_pack.m0 = 0u; s_pack.bm = HF_MIN(bm, mt);
            s_pack.a_slot = 0u;
            s_pack.vtcm_a1 = va1_arr[0]; s_pack.vtcm_a1_lo = va1_lo_arr[0];
            s_pack.vtcm_a3 = va3_arr[0]; s_pack.vtcm_a3_lo = va3_lo_arr[0];
            s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;

            s_dma = s;
            s_dma.pf_n0 = 0u; s_dma.pf_bn = HF_MIN(bn, nt_blk);
            s_dma.vtcm_p1_pf = vp1_arr[0]; s_dma.vtcm_p3_pf = vp3_arr[0];
            s_dma.vtcm_b1_pf = vb1_arr[0]; s_dma.vtcm_b3_pf = vb3_arr[0];
            env->dma_start(env, hf_dma_f23_w13, &s_dma);
            env->run_hvx(env, hf_hvx_f23_pack_a, &s_pack);
            env->dma_wait(env);

            if (alloc_r3) {
                s_unp_b = s_dma;
                if (total_steps > 1u) {
                    const uint32_t n1_step = 1u % S;
                    s_dma = s;
                    s_dma.pf_n0 = n1_step * bn; s_dma.pf_bn = HF_MIN(bn, nt_blk - s_dma.pf_n0);
                    s_dma.vtcm_p1_pf = vp1_arr[1]; s_dma.vtcm_p3_pf = vp3_arr[1];
                    s_dma.vtcm_b1_pf = vb1_arr[1]; s_dma.vtcm_b3_pf = vb3_arr[1];
                    env->dma_start(env, hf_dma_f23_w13, &s_dma);
                    env->run_hvx(env, hf_hvx_f23_unpack_b_staged, &s_unp_b);
                    env->dma_wait(env);
                } else {
                    env->run_hvx(env, hf_hvx_f23_unpack_b_staged, &s_unp_b);
                }

                for (uint32_t gstep = 0u; gstep < total_steps; ++gstep) {
                    const uint32_t m_idx  = gstep / S;
                    const uint32_t n_step = gstep % S;
                    const uint32_t a_idx  = m_idx & 1u;
                    const uint32_t va_sel = use_db_a ? a_idx : 0u;
                    const uint32_t p_idx  = gstep & 1u;
                    const uint32_t n_idx  = p_idx ^ 1u;
                    const uint32_t m0     = m_idx * bm;
                    const uint32_t cur_bm = HF_MIN(bm, mt - m0);
                    const uint32_t n0     = n_step * bn;
                    const uint32_t cur_bn = HF_MIN(bn, nt_blk - n0);

                    s_hmx = s;
                    s_hmx.m0 = m0; s_hmx.bm = cur_bm; s_hmx.n0 = n0; s_hmx.bn = cur_bn;
                    s_hmx.a_slot = a_idx;
                    s_hmx.vtcm_a1 = va1_arr[va_sel]; s_hmx.vtcm_a1_lo = va1_lo_arr[va_sel];
                    s_hmx.vtcm_a3 = va3_arr[va_sel]; s_hmx.vtcm_a3_lo = va3_lo_arr[va_sel];
                    s_hmx.vtcm_b1 = vb1_arr[p_idx];  s_hmx.vtcm_b3 = vb3_arr[p_idx];
                    s_hmx.vtcm_c1 = vc1_arr[p_idx];  s_hmx.vtcm_c1_lo = vc1_lo_arr[p_idx];
                    s_hmx.vtcm_c3 = vc3_arr[p_idx];  s_hmx.vtcm_c3_lo = vc3_lo_arr[p_idx];
                    env->hmx_start(env, hf_hmx_f23_run_core, &s_hmx);

                    const bool has_next2 = (gstep + 2u < total_steps);
                    if (has_next2) {
                        const uint32_t n2_step = (gstep + 2u) % S;
                        s_dma = s;
                        s_dma.pf_n0 = n2_step * bn;
                        s_dma.pf_bn = HF_MIN(bn, nt_blk - s_dma.pf_n0);
                        s_dma.vtcm_p1_pf = vp1_arr[p_idx]; s_dma.vtcm_p3_pf = vp3_arr[p_idx];
                        s_dma.vtcm_b1_pf = vb1_arr[p_idx]; s_dma.vtcm_b3_pf = vb3_arr[p_idx];
                        env->dma_start(env, hf_dma_f23_w13, &s_dma);
                    }

                    const bool has_prev  = use_db_a ? (gstep > 0u) : (n_step > 0u);
                    const bool has_next1 = (gstep + 1u < total_steps);
                    if (has_next1) {
                        const uint32_t n1_step = (gstep + 1u) % S;
                        s_unp_b = s;
                        s_unp_b.pf_n0 = n1_step * bn;
                        s_unp_b.pf_bn = HF_MIN(bn, nt_blk - s_unp_b.pf_n0);
                        s_unp_b.vtcm_p1_pf = vp1_arr[n_idx]; s_unp_b.vtcm_p3_pf = vp3_arr[n_idx];
                        s_unp_b.vtcm_b1_pf = vb1_arr[n_idx]; s_unp_b.vtcm_b3_pf = vb3_arr[n_idx];
                    }

                    bool do_pack_a = false;
                    if (use_db_a && (m_idx + 1u < n_m_strips) && (n_step >= 1u)) {
                        const uint32_t next_m0  = (m_idx + 1u) * bm;
                        const uint32_t next_bm  = HF_MIN(bm, mt - next_m0);
                        const uint32_t total_rg = next_bm * 16u;
                        const uint32_t n_avail  = S - 1u;
                        const uint32_t pk       = n_step - 1u;
                        const uint32_t g0       = (pk * total_rg) / n_avail;
                        const uint32_t g1       = ((pk + 1u) * total_rg) / n_avail;
                        if (g1 > g0) {
                            const uint32_t next_a = a_idx ^ 1u;
                            s_pack = s;
                            s_pack.m0 = next_m0; s_pack.bm = next_bm;
                            s_pack.a_slot = next_a;
                            s_pack.vtcm_a1 = va1_arr[next_a]; s_pack.vtcm_a1_lo = va1_lo_arr[next_a];
                            s_pack.vtcm_a3 = va3_arr[next_a]; s_pack.vtcm_a3_lo = va3_lo_arr[next_a];
                            s_pack.pack_g0 = g0; s_pack.pack_g1 = g1;
                            do_pack_a = true;
                        }
                    }

                    if (has_prev && s_unp_c.n0 == 0u && out_scaled_f16) hf_f23_strip_spike = 0u;
                    const uint32_t spk_before = hf_f23_strip_spike;
                    if (has_prev || has_next1 || do_pack_a) {
                        hf_f23_comb_t comb = { &s_unp_c, &s_unp_b, &s_pack, has_prev, has_next1, do_pack_a };
                        env->run_hvx(env, hf_hvx_f23_ring3_combined, &comb);
                    }
                    if (__builtin_expect(has_prev && out_scaled_f16 && !spk_before && hf_f23_strip_spike, 0)) {
                        env->run_hvx(env, hf_hvx_f23_unpack_c_scaled_f16_exact, &s_unp_c);
                    }
                    env->hmx_wait(env);
                    if (has_next2) env->dma_wait(env);
                    s_unp_c = s_hmx;

                    if (!use_db_a && (n_step + 1u == S)) {
                        if (s_unp_c.n0 == 0u && out_scaled_f16) hf_f23_strip_spike = 0u;
                        const uint32_t spk_b2 = hf_f23_strip_spike;
                        if (m_idx + 1u < n_m_strips) {
                            const uint32_t next_m0 = (m_idx + 1u) * bm;
                            const uint32_t next_bm = HF_MIN(bm, mt - next_m0);
                            s_pack = s; s_pack.m0 = next_m0; s_pack.bm = next_bm;
                            s_pack.a_slot = a_idx ^ 1u;
                            s_pack.vtcm_a1 = va1_0; s_pack.vtcm_a1_lo = va1_0_lo;
                            s_pack.vtcm_a3 = va3_0; s_pack.vtcm_a3_lo = va3_0_lo;
                            s_pack.pack_g0 = 0u; s_pack.pack_g1 = next_bm * 16u;
                            hf_f23_comb_t comb = { &s_unp_c, NULL, &s_pack, true, false, true };
                            env->run_hvx(env, hf_hvx_f23_ring3_combined, &comb);
                        } else {
                            env->run_hvx(env, hf_hvx_f23_unpack_c_swiglu, &s_unp_c);
                        }
                        if (__builtin_expect(out_scaled_f16 && !spk_b2 && hf_f23_strip_spike, 0)) {
                            env->run_hvx(env, hf_hvx_f23_unpack_c_scaled_f16_exact, &s_unp_c);
                        }
                    }
                }
                if (use_db_a) {
                    if (s_unp_c.n0 == 0u && out_scaled_f16) hf_f23_strip_spike = 0u;
                    const uint32_t spk_before = hf_f23_strip_spike;
                    env->run_hvx(env, hf_hvx_f23_unpack_c_swiglu, &s_unp_c);
                    if (__builtin_expect(out_scaled_f16 && !spk_before && hf_f23_strip_spike, 0)) {
                        env->run_hvx(env, hf_hvx_f23_unpack_c_scaled_f16_exact, &s_unp_c);
                    }
                }
            } else {
                if (is_vlut) env->run_hvx(env, hf_hvx_f23_unpack_b_staged, &s_dma);
                for (uint32_t gstep = 0u; gstep < total_steps; ++gstep) {
                    const uint32_t m_idx  = gstep / S;
                    const uint32_t n_step = gstep % S;
                    const uint32_t a_idx  = m_idx & 1u;
                    const uint32_t va_sel = use_db_a ? a_idx : 0u;
                    const uint32_t p_idx  = gstep & 1u;
                    const uint32_t n_idx  = p_idx ^ 1u;
                    const uint32_t m0     = m_idx * bm;
                    const uint32_t cur_bm = HF_MIN(bm, mt - m0);
                    const uint32_t n0     = n_step * bn;
                    const uint32_t cur_bn = HF_MIN(bn, nt_blk - n0);

                    s_hmx = s;
                    s_hmx.m0 = m0; s_hmx.bm = cur_bm; s_hmx.n0 = n0; s_hmx.bn = cur_bn;
                    s_hmx.a_slot = a_idx;
                    s_hmx.vtcm_a1 = va1_arr[va_sel]; s_hmx.vtcm_a1_lo = va1_lo_arr[va_sel];
                    s_hmx.vtcm_a3 = va3_arr[va_sel]; s_hmx.vtcm_a3_lo = va3_lo_arr[va_sel];
                    s_hmx.vtcm_b1 = vb1_arr[p_idx];  s_hmx.vtcm_b3 = vb3_arr[p_idx];
                    s_hmx.vtcm_c1 = vc1_arr[p_idx];  s_hmx.vtcm_c1_lo = vc1_lo_arr[p_idx];
                    s_hmx.vtcm_c3 = vc3_arr[p_idx];  s_hmx.vtcm_c3_lo = vc3_lo_arr[p_idx];
                    env->hmx_start(env, hf_hmx_f23_run_core, &s_hmx);

                    const bool has_next = (gstep + 1u < total_steps);
                    if (has_next) {
                        const uint32_t n1_step = (gstep + 1u) % S;
                        s_dma = s;
                        s_dma.pf_n0 = n1_step * bn;
                        s_dma.pf_bn = HF_MIN(bn, nt_blk - s_dma.pf_n0);
                        s_dma.vtcm_b1_pf = vb1_arr[n_idx]; s_dma.vtcm_b3_pf = vb3_arr[n_idx];
                        s_dma.vtcm_p1_pf = vp1_0; s_dma.vtcm_p3_pf = vp3_0;
                        env->dma_start(env, hf_dma_f23_w13, &s_dma);
                    }

                    const bool has_prev = use_db_a ? (gstep > 0u) : (n_step > 0u);
                    bool do_pack_a = false;
                    if (use_db_a && (m_idx + 1u < n_m_strips) && (n_step >= 1u)) {
                        const uint32_t next_m0  = (m_idx + 1u) * bm;
                        const uint32_t next_bm  = HF_MIN(bm, mt - next_m0);
                        const uint32_t total_rg = next_bm * 16u;
                        const uint32_t n_avail  = S - 1u;
                        const uint32_t pk       = n_step - 1u;
                        const uint32_t g0       = (pk * total_rg) / n_avail;
                        const uint32_t g1       = ((pk + 1u) * total_rg) / n_avail;
                        if (g1 > g0) {
                            const uint32_t next_a = a_idx ^ 1u;
                            s_pack = s;
                            s_pack.m0 = next_m0; s_pack.bm = next_bm;
                            s_pack.a_slot = next_a;
                            s_pack.vtcm_a1 = va1_arr[next_a]; s_pack.vtcm_a1_lo = va1_lo_arr[next_a];
                            s_pack.vtcm_a3 = va3_arr[next_a]; s_pack.vtcm_a3_lo = va3_lo_arr[next_a];
                            s_pack.pack_g0 = g0; s_pack.pack_g1 = g1;
                            do_pack_a = true;
                        }
                    }

                    if (has_prev && s_unp_c.n0 == 0u && out_scaled_f16) hf_f23_strip_spike = 0u;
                    const uint32_t spk_before = hf_f23_strip_spike;
                    if (has_prev || do_pack_a) {
                        hf_f23_comb_t comb = { &s_unp_c, NULL, &s_pack, has_prev, false, do_pack_a };
                        env->run_hvx(env, hf_hvx_f23_ring3_combined, &comb);
                    }
                    if (__builtin_expect(has_prev && out_scaled_f16 && !spk_before && hf_f23_strip_spike, 0)) {
                        env->run_hvx(env, hf_hvx_f23_unpack_c_scaled_f16_exact, &s_unp_c);
                    }
                    if (!use_db_a && (n_step + 1u == S)) {
                        env->hmx_wait(env);
                        if (has_next) env->dma_wait(env);
                        s_unp_c = s_hmx;
                        if (s_unp_c.n0 == 0u && out_scaled_f16) hf_f23_strip_spike = 0u;
                        const uint32_t spk_b2 = hf_f23_strip_spike;
                        const bool do_b = has_next && is_vlut;
                        const bool do_p = (m_idx + 1u < n_m_strips);
                        if (do_p) {
                            const uint32_t next_m0 = (m_idx + 1u) * bm;
                            const uint32_t next_bm = HF_MIN(bm, mt - next_m0);
                            s_pack = s; s_pack.m0 = next_m0; s_pack.bm = next_bm;
                            s_pack.a_slot = a_idx ^ 1u;
                            s_pack.vtcm_a1 = va1_0; s_pack.vtcm_a1_lo = va1_0_lo;
                            s_pack.vtcm_a3 = va3_0; s_pack.vtcm_a3_lo = va3_0_lo;
                            s_pack.pack_g0 = 0u; s_pack.pack_g1 = next_bm * 16u;
                        }
                        hf_f23_comb_t comb = { &s_unp_c, &s_dma, &s_pack, true, do_b, do_p };
                        env->run_hvx(env, hf_hvx_f23_ring3_combined, &comb);
                        if (__builtin_expect(out_scaled_f16 && !spk_b2 && hf_f23_strip_spike, 0)) {
                            env->run_hvx(env, hf_hvx_f23_unpack_c_scaled_f16_exact, &s_unp_c);
                        }
                    } else {
                        if (has_next) {
                            env->dma_wait(env);
                            if (is_vlut) env->run_hvx(env, hf_hvx_f23_unpack_b_staged, &s_dma);
                        }
                        env->hmx_wait(env);
                        s_unp_c = s_hmx;
                    }
                }
                if (use_db_a) {
                    if (s_unp_c.n0 == 0u && out_scaled_f16) hf_f23_strip_spike = 0u;
                    const uint32_t spk_before = hf_f23_strip_spike;
                    env->run_hvx(env, hf_hvx_f23_unpack_c_swiglu, &s_unp_c);
                    if (__builtin_expect(out_scaled_f16 && !spk_before && hf_f23_strip_spike, 0)) {
                        env->run_hvx(env, hf_hvx_f23_unpack_c_scaled_f16_exact, &s_unp_c);
                    }
                }
            }
            continue;
        }

        for (uint32_t m0 = 0u; m0 < mt; m0 += bm) {
            s.m0 = m0;
            s.bm = HF_MIN(bm, mt - m0);
            s.a_slot = 0u; s.pack_g0 = 0u; s.pack_g1 = s.bm * 16u;
            if (out_scaled_f16) hf_f23_strip_spike = 0u;
            env->run_hvx(env, hf_hvx_f23_pack_a, &s);
            for (uint32_t n0 = 0u; n0 < nt_blk; n0 += bn) {
                s.n0 = n0; s.bn = HF_MIN(bn, nt_blk - n0);
                env->run_hvx(env, hf_hvx_f23_load_b_sync, &s);
                env->run_hmx(env, hf_hmx_f23_run_core, &s);
                const uint32_t spk_before = hf_f23_strip_spike;
                env->run_hvx(env, hf_hvx_f23_unpack_c_swiglu, &s);
                if (__builtin_expect(out_scaled_f16 && !spk_before && hf_f23_strip_spike, 0)) {
                    env->run_hvx(env, hf_hvx_f23_unpack_c_scaled_f16_exact, &s);
                }
            }
        }
    }

    if (st) {
        st->route_taken = HF_ROUTE_FFN_GATE_UP_FUSED;
        st->feat_used   = (is_int4_2x ? HF_FEAT_HMX_INT4_2X : (is_int4_1x ? HF_FEAT_HMX_INT4_1X : HF_FEAT_HMX_INT8)) |
                          ((is_vlut2 || is_mulscale_m8) ? HF_FEAT_HVX_VLUT32_2LVL : (is_vlut1 ? HF_FEAT_HVX_VLUT32_1LVL : 0u)) |
                          (s.use_h32 ? HF_FEAT_HVX_FWHT32_0Q : 0u) |
                          (use_swap ? HF_FEAT_HMX_SWAPACC : 0u);
        st->ops_done    = (4ULL * d->m * H_out * d->k + 8ULL * d->m * H_out) * iters;
        st->bytes_moved = (2ULL * nt_blk * kt * src_btb) * iters;
        st->extra[0]    = bm * 64u;
        st->extra[1]    = bn * (is_int4_2x ? 64u : 32u);
        st->extra[2]    = (alloc_r3 ? 3u : (use_pipe ? 2u : 1u)) |
                          (shared_act ? 0x100u : 0u) |
                          (use_db_a ? 0x200u : 0u) |
                          (weight_res ? 0x400u : 0u);
        st->extra[3]    = (uint32_t)vtcm_used;
    }
    return 0;
}

#endif
