#ifndef HTR2_KERNELS_U3_U4_U5_V81_H
#define HTR2_KERNELS_U3_U4_U5_V81_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "htr2_kernels_u1_u2_v81.h"

#define HTR2_V81_U34_MAX_BM 16u

static float    htr2_v81_u34_sa[HTR2_V81_U34_MAX_BM * 64u] __attribute__((aligned(128)));
static uint32_t htr2_v81_u34_zp[HTR2_V81_U34_MAX_BM * 64u] __attribute__((aligned(128)));
static uint8_t  htr2_v81_u3_lut_buf[128] __attribute__((aligned(128)));
static float    htr2_v81_u5_wmax[8] __attribute__((aligned(128)));

typedef struct {
    hf_env_t       *env;
    const void     *a_ptr;
    const uint8_t  *w_packed;
    const float    *col_scale;
    const int32_t  *col_wsum;
    const float    *inv_fold;
    const float    *row_minmax;
    void           *c_ptr;
    const uint8_t  *lut_128b;
    uint8_t        *vs[4];
    uint8_t        *vtcm_a;
    uint8_t        *vtcm_p_cur;
    uint8_t        *vtcm_p_pf;
    uint8_t        *vtcm_b_cur;
    uint8_t        *vtcm_c_cur;
    uint8_t        *vtcm_c_prv;
    uint32_t        M, N, K, mt, nt, kt;
    uint32_t        m0, bm, n0, bn, pf_n0, pf_bn, prv_n0, prv_bn;
    bool            a_is_f32, a_is_bf16_rot, c_is_f16, has_fold, use_h32;
    bool            two_segs_64, use_swap, use_dma;
} htr2_v81_u3_ctx_t;

__attribute__((noinline))
static void htr2_hvx_v81_u3_unpack_free128(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u3_ctx_t *s = (const htr2_v81_u3_ctx_t *)arg;
    const HVX_Vector v_lut    = *(const HVX_Vector *)s->lut_128b;
    const HVX_Vector v_mask0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_masksf = Q6_Vb_vsplat_R(s->two_segs_64 ? 0x30 : 0x70);
    const size_t n_groups4    = ((size_t)s->bn * s->kt) >> 2;
    const HVX_Vector * __restrict p_base = (const HVX_Vector *)s->vtcm_p_cur;
    HVX_Vector       * __restrict w_base = (HVX_Vector *)s->vtcm_b_cur;

    for (size_t g = ith; g < n_groups4; g += nth) {
        const HVX_Vector * __restrict sg = p_base + g * 17u;
        HVX_Vector       * __restrict wg = w_base + g * 32u;

        HVX_Vector v_sf_raw = sg[16];
        HVX_VectorPair p2   = Q6_W_vshuff_VVR(v_sf_raw, v_sf_raw, -1);
        HVX_VectorPair p4a  = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        HVX_VectorPair p4b  = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p2), -2);
        HVX_Vector v_sf_tile[4] = {
            Q6_V_lo_W(p4a), Q6_V_hi_W(p4a), Q6_V_lo_W(p4b), Q6_V_hi_W(p4b)
        };
        for (uint32_t t = 0u; t < 4u; ++t) {
            HVX_Vector vs_both = v_sf_tile[t];
            HVX_Vector v_sf1   = Q6_V_vand_VV(vs_both, v_masksf);
            HVX_Vector v_sf0   = Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs_both, 4), v_masksf);
            const HVX_Vector * __restrict pt = sg + t * 4u;
            HVX_Vector       * __restrict wt = wg + t * 8u;
            for (uint32_t p = 0u; p < 4u; ++p) {
                HVX_Vector vs  = (p < 2u) ? v_sf0 : v_sf1;
                HVX_Vector vp  = pt[p];
                HVX_Vector vlo = Q6_V_vor_VV(Q6_V_vand_VV(vp, v_mask0f), vs);
                HVX_Vector vhi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vp, 4),    vs);
                HVX_Vector w0  = Q6_Vb_vlut32_VbVbI(vlo, v_lut, 0);
                w0             = Q6_Vb_vlut32or_VbVbVbI(w0, vlo, v_lut, 1);
                HVX_Vector w1  = Q6_Vb_vlut32_VbVbI(vhi, v_lut, 0);
                w1             = Q6_Vb_vlut32or_VbVbVbI(w1, vhi, v_lut, 1);
                if (!s->two_segs_64) {
                    w0 = Q6_Vb_vlut32or_VbVbVbI(w0, vlo, v_lut, 2);
                    w0 = Q6_Vb_vlut32or_VbVbVbI(w0, vlo, v_lut, 3);
                    w1 = Q6_Vb_vlut32or_VbVbVbI(w1, vhi, v_lut, 2);
                    w1 = Q6_Vb_vlut32or_VbVbVbI(w1, vhi, v_lut, 3);
                }
                wt[2u * p + 0u] = w0;
                wt[2u * p + 1u] = w1;
            }
        }
    }
}

__attribute__((noinline))
static void htr2_dma_v81_u3_load_p(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u3_ctx_t *s = (const htr2_v81_u3_ctx_t *)arg;
    const size_t col_b = (size_t)s->kt * 544u;
    const size_t off   = (size_t)s->pf_n0 * col_b;
    const size_t total = (size_t)s->pf_bn * col_b;
    hf_copy_b_1d(s->env, ith, nth, s->vtcm_p_pf, s->w_packed + off, total, s->use_dma, true);
}

__attribute__((noinline))
static void htr2_hvx_v81_u3_pack_a(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u3_ctx_t *s = (const htr2_v81_u3_ctx_t *)arg;
    const uint32_t r_base = s->m0 * 64u;
    const uint32_t tot_g  = s->bm * 16u;
    const HVX_Vector v_pinf = hf_vsplat_f32(1e30f), v_ninf = hf_vsplat_f32(-1e30f);

    for (uint32_t g = ith; g < tot_g; g += nth) {
        const uint32_t bi = g >> 4, rg = g & 15u;
        const uint32_t row0 = (s->m0 + bi) * 64u + rg * 4u;
        float inv_arr[4], zpp_arr[4];
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r = row0 + q;
            if (r >= s->M) { inv_arr[q] = 1.0f; zpp_arr[q] = 0.5f; continue; }
            float xmin = 0.0f, xmax = 0.0f;
            if (s->a_is_bf16_rot && s->row_minmax) {
                xmin = s->row_minmax[2u * r + 0u];
                xmax = s->row_minmax[2u * r + 1u];
            } else {
                HVX_Vector vmin = v_pinf, vmax = v_ninf;
                const uint16_t *p16 = (const uint16_t *)s->a_ptr + (size_t)r * s->K;
                const float    *p32 = (const float *)s->a_ptr    + (size_t)r * s->K;
                for (uint32_t k = 0u; k < s->K; k += 128u) {
                    HVX_Vector v0, v1, v2, v3;
                    if (s->a_is_bf16_rot) {
                        HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(p16 + k));
                        HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(hf_load_u(p16 + k + 64u));
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else if (!s->a_is_f32) {
                        HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(p16 + k));
                        HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(p16 + k + 64u));
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else {
                        v0 = hf_load_u(p32 + k);       v1 = hf_load_u(p32 + k + 32u);
                        v2 = hf_load_u(p32 + k + 64u); v3 = hf_load_u(p32 + k + 96u);
                    }
                    if (!s->a_is_bf16_rot && s->has_fold && s->inv_fold) {
                        v0 = Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(s->inv_fold + k));
                        v1 = Q6_Vsf_vmpy_VsfVsf(v1, hf_load_u(s->inv_fold + k + 32u));
                        v2 = Q6_Vsf_vmpy_VsfVsf(v2, hf_load_u(s->inv_fold + k + 64u));
                        v3 = Q6_Vsf_vmpy_VsfVsf(v3, hf_load_u(s->inv_fold + k + 96u));
                    }
                    if (!s->a_is_bf16_rot && s->use_h32) hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                }
                xmin = hf_hvx_hmin_f32(vmin);
                xmax = hf_hvx_hmax_f32(vmax);
            }
            if (xmin > 0.0f) xmin = 0.0f;
            if (xmax < 0.0f) xmax = 0.0f;
            float rng = xmax - xmin; if (rng < 1e-8f) rng = 1e-8f;
            const float sa = rng * (1.0f / 255.0f);
            const float inv = 255.0f * hf_rcp_pos_f32_exact(rng);
            const uint32_t zp = htr2_v81_round_u8(-xmin * inv);
            htr2_v81_u34_sa[r - r_base] = sa;
            htr2_v81_u34_zp[r - r_base] = zp;
            inv_arr[q] = inv;
            zpp_arr[q] = (float)zp + 0.5f;
        }
        uint8_t *dst_row = s->vtcm_a + (size_t)bi * s->kt * 2048u;
        for (uint32_t k = 0u; k < s->K; k += 128u) {
            HVX_Vector qv[4];
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t r = row0 + q;
                if (r >= s->M) { qv[q] = Q6_V_vzero(); continue; }
                const uint16_t *p16 = (const uint16_t *)s->a_ptr + (size_t)r * s->K + k;
                const float    *p32 = (const float *)s->a_ptr    + (size_t)r * s->K + k;
                HVX_Vector v0, v1, v2, v3;
                if (s->a_is_bf16_rot) {
                    HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(p16));
                    HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(hf_load_u(p16 + 64u));
                    v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                    v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                } else if (!s->a_is_f32) {
                    HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(p16));
                    HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(p16 + 64u));
                    v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                    v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                } else {
                    v0 = hf_load_u(p32);       v1 = hf_load_u(p32 + 32u);
                    v2 = hf_load_u(p32 + 64u); v3 = hf_load_u(p32 + 96u);
                }
                if (!s->a_is_bf16_rot && s->has_fold && s->inv_fold) {
                    v0 = Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(s->inv_fold + k));
                    v1 = Q6_Vsf_vmpy_VsfVsf(v1, hf_load_u(s->inv_fold + k + 32u));
                    v2 = Q6_Vsf_vmpy_VsfVsf(v2, hf_load_u(s->inv_fold + k + 64u));
                    v3 = Q6_Vsf_vmpy_VsfVsf(v3, hf_load_u(s->inv_fold + k + 96u));
                }
                if (!s->a_is_bf16_rot && s->use_h32) hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                qv[q] = hf_quant_4vec_to_u8(v0, v1, v2, v3,
                            hf_vsplat_f32(inv_arr[q]), hf_vsplat_f32(zpp_arr[q]));
            }
            hf_hvx_pack_4rows_u8_k128(dst_row + (size_t)(k >> 5) * 2048u, rg,
                                      qv[0], qv[1], qv[2], qv[3]);
        }
    }
}
__attribute__((noinline))
static void htr2_hmx_v81_u3_gemm_core(void *arg) {
    const htr2_v81_u3_ctx_t *s = (const htr2_v81_u3_ctx_t *)arg;
    hf_hmx_setup_4bank_int(s->vs[0], s->vs[1], s->vs[2], s->vs[3]);
    const uint32_t bm = s->bm, bn = s->bn, kt = s->kt;
    const uint32_t total = bm * bn;

    if (s->use_swap && total >= 2u) {
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        hf_hmx_mpy_kloop_int(s->vtcm_a, s->vtcm_b_cur, kt, 1024u, false, false);
        asm volatile("mxswapacc\n" ::: "memory");
        uint8_t *prev_c = s->vtcm_c_cur;
        uint32_t i = 0u, j = 1u;
        if (j >= bn) { j = 0u; i = 1u; }
        for (uint32_t t = 1u; t < total; ++t) {
            const uint8_t *ap = s->vtcm_a     + (size_t)i * kt * 2048u;
            const uint8_t *bp = s->vtcm_b_cur + (size_t)j * kt * 1024u;
            uint8_t       *ct = s->vtcm_c_cur + (size_t)t * 8192u;
            hf_hmx_mpy_kloop_int(ap, bp, kt, 1024u, false, false);
            asm volatile("mxswapacc\n" ::: "memory");
            hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
            asm volatile("mxswapacc\n" ::: "memory");
            prev_c = ct;
            if (++j == bn) { j = 0u; ++i; }
        }
        asm volatile("mxswapacc\n" ::: "memory");
        hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
        asm volatile("mxclracc\n" ::: "memory");
        return;
    }

    for (uint32_t i = 0u; i < bm; ++i) {
        const uint8_t *ap = s->vtcm_a + (size_t)i * kt * 2048u;
        for (uint32_t j = 0u; j < bn; ++j) {
            const uint8_t *bp = s->vtcm_b_cur + (size_t)j * kt * 1024u;
            uint8_t       *ct = s->vtcm_c_cur + ((size_t)i * bn + j) * 8192u;
            hf_hmx_mpy_kloop_int(ap, bp, kt, 1024u, false, false);
            hf_hmx_drain_4bank_int(ct, ct + 2048u, ct + 4096u, ct + 6144u);
        }
    }
}

__attribute__((noinline))
static void htr2_hvx_v81_u3_dequant_c(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u3_ctx_t *s = (const htr2_v81_u3_ctx_t *)arg;
    const uint32_t r_base = s->m0 * 64u;
    uint32_t t = 0u, next_t = ith;
    for (uint32_t bi = 0u; bi < s->bm; ++bi) {
        for (uint32_t bj = 0u; bj < s->prv_bn; ++bj, ++t) {
            if (t != next_t) continue;
            next_t += nth;
            const uint32_t col0 = (s->prv_n0 + bj) * 32u;
            const uint8_t *ct   = s->vtcm_c_prv + (size_t)t * 8192u;
            const HVX_Vector v_cs   = hf_load_u(s->col_scale + col0);
            const HVX_Vector v_wsum = s->col_wsum ? hf_load_u(s->col_wsum + col0) : Q6_V_vzero();
            for (uint32_t rg = 0u; rg < 16u; ++rg) {
                HVX_Vector rv[4];
                hf_hvx_unpack_4bank_rg(
                    *(const HVX_Vector *)(ct + 0u    + rg * 128u),
                    *(const HVX_Vector *)(ct + 2048u + rg * 128u),
                    *(const HVX_Vector *)(ct + 4096u + rg * 128u),
                    *(const HVX_Vector *)(ct + 6144u + rg * 128u),
                    &rv[0], &rv[1], &rv[2], &rv[3]);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t r = r_base + bi * 64u + rg * 4u + q;
                    if (r >= s->M) continue;
                    const uint32_t idx = r - r_base;
                    HVX_Vector v_net = Q6_Vw_vsub_VwVw(rv[q],
                        Q6_Vw_vmpyie_VwVuh(v_wsum, Q6_V_vsplat_R((int32_t)htr2_v81_u34_zp[idx])));
                    HVX_Vector v_out = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_net),
                        Q6_Vsf_vmpy_VsfVsf(hf_vsplat_f32(htr2_v81_u34_sa[idx]), v_cs));
                    if (s->c_is_f16) {
                        uint16_t tmp[64] __attribute__((aligned(128)));
                        *(HVX_Vector *)tmp = hf_f32pair_to_seq_f16(v_out, Q6_V_vzero());
                        memcpy((uint16_t *)s->c_ptr + (size_t)r * s->N + col0, tmp, 64u);
                    } else {
                        hf_store_u((float *)s->c_ptr + (size_t)r * s->N + col0, v_out);
                    }
                }
            }
        }
    }
}

static int htr2_kern_v81_u3_vlut4_2l_free128(hf_env_t *env, const hf_op_desc_t *op) {
    if (!env || !op) return -221;
    if (op->op_id == HF_OP_FFN_GATE_UP_FUSED) {
        return hf_op_ffn_gate_up_fused(env, op, NULL);
    }
    if (op->op_id != HF_OP_GEMM_HETERO || op->weight_fmt != HF_FMT_VLUT4_TWO_LEVEL) {
        return HTR2_DISPATCH_MISS;
    }
    const uint32_t M = op->m, N = op->n, K = op->k;
    if ((N & 31u) != 0u || (K & 127u) != 0u || !env->vtcm_base) return hf_run_hmx_int(env, op, NULL);

    const uint32_t mt = (M + 63u) >> 6;
    const uint32_t nt = N >> 5;
    const uint32_t kt = K >> 5;
    const uint32_t sched = htr2_v81_decode_sched_id(op);

    uint32_t bn = HF_MIN(8u, nt);
    uint32_t bm = HF_MIN(HTR2_V81_U34_MAX_BM, mt);
    while (bm > 1u) {
        size_t need = 2048u + (size_t)bm * kt * 2048u
            + 2u * (size_t)bn * kt * 544u + (size_t)bn * kt * 1024u
            + 2u * (size_t)bm * bn * 8192u + 8192u;
        if (need <= env->vtcm_size) break;
        if (bn > 2u) bn >>= 1; else --bm;
    }
    size_t chk = 2048u + (size_t)bm * kt * 2048u
        + 2u * (size_t)bn * kt * 544u + (size_t)bn * kt * 1024u
        + 2u * (size_t)bm * bn * 8192u + 8192u;
    if (chk > env->vtcm_size) return hf_run_hmx_int(env, op, NULL);

    hf_prep_vlut32_2lvl_128(htr2_v81_u3_lut_buf,
        (op->va_lut != 0u) ? (const int8_t *)(uintptr_t)op->va_lut : NULL);

    uint8_t *vp = (uint8_t *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 2048u);
    htr2_v81_u3_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.env           = env;
    ctx.a_ptr         = (const void *)(uintptr_t)op->va_a;
    ctx.w_packed      = (const uint8_t *)(uintptr_t)op->va_b;
    ctx.col_scale     = (const float *)(uintptr_t)op->va_scale;
    ctx.col_wsum      = op->va_wsum ? (const int32_t *)(uintptr_t)op->va_wsum : NULL;
    ctx.inv_fold      = ((op->flags & HF_FLAG_HAS_FOLD) != 0u && op->va_fold) ? (const float *)(uintptr_t)op->va_fold : NULL;
    ctx.row_minmax    = (hf_desc_get_aux_va1(op) != 0u) ? (const float *)(uintptr_t)hf_desc_get_aux_va1(op) : NULL;
    ctx.c_ptr         = (void *)(uintptr_t)op->va_c;
    ctx.lut_128b      = htr2_v81_u3_lut_buf;
    ctx.M = M; ctx.N = N; ctx.K = K; ctx.mt = mt; ctx.nt = nt; ctx.kt = kt;
    ctx.a_is_f32      = ((op->flags & HF_FLAG_A_IS_F32) != 0u);
    ctx.a_is_bf16_rot = ((op->flags & HF_FLAG_A_IS_BF16_ROT) != 0u);
    ctx.c_is_f16      = ((op->flags & HF_FLAG_EXT_C_IS_F16) != 0u);
    ctx.has_fold      = ((op->flags & HF_FLAG_HAS_FOLD) != 0u);
    ctx.use_h32       = (op->rot_mode == HF_ROT_FWHT32) && ((op->flags & HF_FLAG_A_PREROTATED) == 0u);
    ctx.two_segs_64   = ((op->flags & HF_FLAG_TWO_LVL_64) != 0u) || (sched == HTR2_SCHED_U3_FREE64_G16);
    ctx.use_swap      = ((op->flags & HF_FLAG_USE_SWAPACC) != 0u);
    ctx.use_dma       = ((op->flags & HF_FLAG_USE_DMA_B) != 0u);

    for (uint32_t b = 0u; b < 4u; ++b) {
        ctx.vs[b] = vp + b * 256u;
        hf_hmx_init_scale_int_zb(ctx.vs[b], b * 8u);
    }
    vp += 2048u;
    ctx.vtcm_a = vp;
    vp += HF_ALIGN_UP((size_t)bm * kt * 2048u, 2048u);
    uint8_t *vp_pair[2] = { vp, vp + HF_ALIGN_UP((size_t)bn * kt * 544u, 2048u) };
    vp = vp_pair[1] + HF_ALIGN_UP((size_t)bn * kt * 544u, 2048u);
    ctx.vtcm_b_cur = vp;
    vp += HF_ALIGN_UP((size_t)bn * kt * 1024u, 2048u);
    uint8_t *vc_pair[2] = { vp, vp + HF_ALIGN_UP((size_t)bm * bn * 8192u, 2048u) };

    for (uint32_t m0 = 0u; m0 < mt; m0 += bm) {
        ctx.m0 = m0; ctx.bm = HF_MIN(bm, mt - m0);
        ctx.pf_n0 = 0u; ctx.pf_bn = HF_MIN(bn, nt);
        ctx.vtcm_p_pf = vp_pair[0];
        if (ctx.use_dma && env->dma_start) {
            env->dma_start(env, htr2_dma_v81_u3_load_p, &ctx);
            env->run_hvx(env, htr2_hvx_v81_u3_pack_a, &ctx);
            env->dma_wait(env);
        } else {
            env->run_hvx(env, htr2_hvx_v81_u3_pack_a, &ctx);
            env->run_hvx(env, htr2_dma_v81_u3_load_p, &ctx);
        }
        uint32_t cur_pi = 0u, cur_ci = 0u;
        bool has_prv = false;
        for (uint32_t n0 = 0u; n0 < nt; n0 += bn) {
            const uint32_t cur_bn = HF_MIN(bn, nt - n0);
            const uint32_t nxt_n0 = n0 + cur_bn;
            const bool has_nxt = (nxt_n0 < nt);
            ctx.n0 = n0; ctx.bn = cur_bn;
            ctx.vtcm_p_cur = vp_pair[cur_pi];
            ctx.vtcm_c_cur = vc_pair[cur_ci];
            if (has_nxt) {
                ctx.pf_n0 = nxt_n0;
                ctx.pf_bn = HF_MIN(bn, nt - nxt_n0);
                ctx.vtcm_p_pf = vp_pair[cur_pi ^ 1u];
            }

            if (has_nxt && ctx.use_dma && env->dma_start) {
                env->dma_start(env, htr2_dma_v81_u3_load_p, &ctx);
            }
            env->run_hvx(env, htr2_hvx_v81_u3_unpack_free128, &ctx);
            env->hmx_start(env, htr2_hmx_v81_u3_gemm_core, &ctx);
            if (has_prv) env->run_hvx(env, htr2_hvx_v81_u3_dequant_c, &ctx);
            env->hmx_wait(env);
            if (has_nxt) {
                if (ctx.use_dma && env->dma_wait) env->dma_wait(env);
                else env->run_hvx(env, htr2_dma_v81_u3_load_p, &ctx);
            }
            ctx.prv_n0 = n0; ctx.prv_bn = cur_bn;
            ctx.vtcm_c_prv = vc_pair[cur_ci];
            has_prv = true;
            cur_pi ^= 1u;
            cur_ci ^= 1u;
        }
        if (has_prv) env->run_hvx(env, htr2_hvx_v81_u3_dequant_c, &ctx);
    }
    return 0;
}

typedef struct {
    hf_env_t       *env;
    const void     *a_ptr;
    const uint8_t  *w_n2x;
    const float    *col_scale;
    const int32_t  *col_wsum;
    const float    *inv_fold;
    const float    *row_minmax;
    void           *c_ptr;
    uint8_t        *vs[4];
    uint8_t        *vtcm_a;
    uint8_t        *vtcm_b_cur;
    uint8_t        *vtcm_b_pf;
    uint8_t        *vtcm_c_cur;
    uint8_t        *vtcm_c_prv;
    uint32_t        M, N, K, mt, nt64, kt;
    uint32_t        m0, bm, n0, bn, pf_n0, pf_bn, prv_n0, prv_bn;
    bool            a_is_f32, a_is_bf16_rot, c_is_f16, has_fold, use_h32, use_dma;
} htr2_v81_u4_ctx_t;

__attribute__((noinline))
static void htr2_hvx_v81_u4_pack_a_cm(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u4_ctx_t *s = (const htr2_v81_u4_ctx_t *)arg;
    const uint32_t r_base = s->m0 * 64u;
    const uint32_t tot_g  = s->bm * 16u;
    const HVX_Vector v_pinf = hf_vsplat_f32(1e30f), v_ninf = hf_vsplat_f32(-1e30f);

    for (uint32_t g = ith; g < tot_g; g += nth) {
        const uint32_t bi = g >> 4, rg = g & 15u;
        const uint32_t row0 = (s->m0 + bi) * 64u + rg * 4u;
        float inv_arr[4], zpp_arr[4];
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r = row0 + q;
            if (r >= s->M) { inv_arr[q] = 1.0f; zpp_arr[q] = 0.5f; continue; }
            float xmin = 0.0f, xmax = 0.0f;
            if (s->a_is_bf16_rot && s->row_minmax) {
                xmin = s->row_minmax[2u * r + 0u];
                xmax = s->row_minmax[2u * r + 1u];
            } else {
                HVX_Vector vmin = v_pinf, vmax = v_ninf;
                const uint16_t *p16 = (const uint16_t *)s->a_ptr + (size_t)r * s->K;
                const float    *p32 = (const float *)s->a_ptr    + (size_t)r * s->K;
                for (uint32_t k = 0u; k < s->K; k += 128u) {
                    HVX_Vector v0, v1, v2, v3;
                    if (s->a_is_bf16_rot) {
                        HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(p16 + k));
                        HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(hf_load_u(p16 + k + 64u));
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else if (!s->a_is_f32) {
                        HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(p16 + k));
                        HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(p16 + k + 64u));
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else {
                        v0 = hf_load_u(p32 + k);       v1 = hf_load_u(p32 + k + 32u);
                        v2 = hf_load_u(p32 + k + 64u); v3 = hf_load_u(p32 + k + 96u);
                    }
                    if (!s->a_is_bf16_rot && s->has_fold && s->inv_fold) {
                        v0 = Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(s->inv_fold + k));
                        v1 = Q6_Vsf_vmpy_VsfVsf(v1, hf_load_u(s->inv_fold + k + 32u));
                        v2 = Q6_Vsf_vmpy_VsfVsf(v2, hf_load_u(s->inv_fold + k + 64u));
                        v3 = Q6_Vsf_vmpy_VsfVsf(v3, hf_load_u(s->inv_fold + k + 96u));
                    }
                    if (!s->a_is_bf16_rot && s->use_h32) hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                }
                xmin = hf_hvx_hmin_f32(vmin);
                xmax = hf_hvx_hmax_f32(vmax);
            }
            if (xmin > 0.0f) xmin = 0.0f;
            if (xmax < 0.0f) xmax = 0.0f;
            float rng = xmax - xmin; if (rng < 1e-8f) rng = 1e-8f;
            const float sa  = rng * (1.0f / 255.0f);
            const float inv = 255.0f * hf_rcp_pos_f32_exact(rng);
            const uint32_t zp = htr2_v81_round_u8(-xmin * inv);
            htr2_v81_u34_sa[r - r_base] = sa;
            htr2_v81_u34_zp[r - r_base] = zp;
            inv_arr[q] = inv;
            zpp_arr[q] = (float)zp + 0.5f;
        }
        uint8_t *dst_row = s->vtcm_a + (size_t)bi * s->kt * 2048u;
        for (uint32_t k = 0u; k < s->K; k += 128u) {
            HVX_Vector qv[4];
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t r = row0 + q;
                if (r >= s->M) { qv[q] = Q6_V_vzero(); continue; }
                const uint16_t *p16 = (const uint16_t *)s->a_ptr + (size_t)r * s->K + k;
                const float    *p32 = (const float *)s->a_ptr    + (size_t)r * s->K + k;
                HVX_Vector v0, v1, v2, v3;
                if (s->a_is_bf16_rot) {
                    HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(p16));
                    HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(hf_load_u(p16 + 64u));
                    v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                    v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                } else if (!s->a_is_f32) {
                    HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(p16));
                    HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(p16 + 64u));
                    v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                    v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                } else {
                    v0 = hf_load_u(p32);       v1 = hf_load_u(p32 + 32u);
                    v2 = hf_load_u(p32 + 64u); v3 = hf_load_u(p32 + 96u);
                }
                if (!s->a_is_bf16_rot && s->has_fold && s->inv_fold) {
                    v0 = Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(s->inv_fold + k));
                    v1 = Q6_Vsf_vmpy_VsfVsf(v1, hf_load_u(s->inv_fold + k + 32u));
                    v2 = Q6_Vsf_vmpy_VsfVsf(v2, hf_load_u(s->inv_fold + k + 64u));
                    v3 = Q6_Vsf_vmpy_VsfVsf(v3, hf_load_u(s->inv_fold + k + 96u));
                }
                if (!s->a_is_bf16_rot && s->use_h32) hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                qv[q] = hf_quant_4vec_to_u8(v0, v1, v2, v3,
                            hf_vsplat_f32(inv_arr[q]), hf_vsplat_f32(zpp_arr[q]));
            }

            hf_hvx_pack_4rows_u8_cm_k128(dst_row + (size_t)(k >> 5) * 2048u, rg,
                                         qv[0], qv[1], qv[2], qv[3]);
        }
    }
}

__attribute__((noinline))
static void htr2_dma_v81_u4_load_b(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u4_ctx_t *s = (const htr2_v81_u4_ctx_t *)arg;
    const size_t col_b = (size_t)s->kt * 1024u;
    hf_copy_b_1d(s->env, ith, nth, s->vtcm_b_pf,
                 s->w_n2x + (size_t)s->pf_n0 * col_b,
                 (size_t)s->pf_bn * col_b, s->use_dma, true);
}

__attribute__((noinline))
static void htr2_hmx_v81_u4_dualrate_core(void *arg) {
    const htr2_v81_u4_ctx_t *s = (const htr2_v81_u4_ctx_t *)arg;
    hf_hmx_setup_4bank_int(s->vs[0], s->vs[1], s->vs[2], s->vs[3]);
    for (uint32_t i = 0u; i < s->bm; ++i) {
        const uint8_t *ap = s->vtcm_a + (size_t)i * s->kt * 2048u;
        for (uint32_t j = 0u; j < s->bn; ++j) {
            const uint8_t *bp = s->vtcm_b_cur + (size_t)j * s->kt * 1024u;
            uint8_t *ct0 = s->vtcm_c_cur + ((size_t)i * s->bn + j) * 16384u;
            uint8_t *ct1 = ct0 + 8192u;
            hf_hmx_mpy_kloop_int(ap, bp, s->kt, 1024u, false, true);
            hf_hmx_drain_4bank_int_2x(ct0, ct1);
        }
    }
}

__attribute__((noinline))
static void htr2_hvx_v81_u4_epilogue_sc01(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u4_ctx_t *s = (const htr2_v81_u4_ctx_t *)arg;
    const uint32_t r_base = s->m0 * 64u;
    uint32_t t = 0u, next_t = ith;
    for (uint32_t bi = 0u; bi < s->bm; ++bi) {
        for (uint32_t bj = 0u; bj < s->prv_bn; ++bj, ++t) {
            if (t != next_t) continue;
            next_t += nth;
            const uint32_t col_base = (s->prv_n0 + bj) * 64u;
            const uint8_t *c_pair   = s->vtcm_c_prv + (size_t)t * 16384u;
            const HVX_Vector v_cs0  = hf_load_u(s->col_scale + col_base + 0u);
            const HVX_Vector v_cs1  = hf_load_u(s->col_scale + col_base + 32u);
            const HVX_Vector v_ws0  = s->col_wsum ? hf_load_u(s->col_wsum + col_base + 0u)  : Q6_V_vzero();
            const HVX_Vector v_ws1  = s->col_wsum ? hf_load_u(s->col_wsum + col_base + 32u) : Q6_V_vzero();
            for (uint32_t rg = 0u; rg < 16u; ++rg) {
                HVX_Vector a0[4], a1[4];
                hf_hvx_unpack_4bank_rg(
                    *(const HVX_Vector *)(c_pair + 0u    + rg * 128u),
                    *(const HVX_Vector *)(c_pair + 2048u + rg * 128u),
                    *(const HVX_Vector *)(c_pair + 4096u + rg * 128u),
                    *(const HVX_Vector *)(c_pair + 6144u + rg * 128u),
                    &a0[0], &a0[1], &a0[2], &a0[3]);
                const uint8_t *c1 = c_pair + 8192u;
                hf_hvx_unpack_4bank_rg(
                    *(const HVX_Vector *)(c1 + 0u    + rg * 128u),
                    *(const HVX_Vector *)(c1 + 2048u + rg * 128u),
                    *(const HVX_Vector *)(c1 + 4096u + rg * 128u),
                    *(const HVX_Vector *)(c1 + 6144u + rg * 128u),
                    &a1[0], &a1[1], &a1[2], &a1[3]);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t r = r_base + bi * 64u + rg * 4u + q;
                    if (r >= s->M) continue;
                    const uint32_t idx = r - r_base;
                    const HVX_Vector v_zp = Q6_V_vsplat_R((int32_t)htr2_v81_u34_zp[idx]);
                    const HVX_Vector v_sa = hf_vsplat_f32(htr2_v81_u34_sa[idx]);

                    HVX_Vector n0 = Q6_Vw_vsub_VwVw(Q6_Vw_vasr_VwR(a0[q], 4), Q6_Vw_vmpyie_VwVuh(v_ws0, v_zp));
                    HVX_Vector n1 = Q6_Vw_vsub_VwVw(Q6_Vw_vasr_VwR(a1[q], 4), Q6_Vw_vmpyie_VwVuh(v_ws1, v_zp));
                    HVX_Vector o0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(n0), Q6_Vsf_vmpy_VsfVsf(v_sa, v_cs0));
                    HVX_Vector o1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(n1), Q6_Vsf_vmpy_VsfVsf(v_sa, v_cs1));
                    if (s->c_is_f16) {
                        hf_store_u((uint16_t *)s->c_ptr + (size_t)r * s->N + col_base,
                                   hf_f32pair_to_seq_f16(o0, o1));
                    } else {
                        hf_store_u((float *)s->c_ptr + (size_t)r * s->N + col_base + 0u,  o0);
                        hf_store_u((float *)s->c_ptr + (size_t)r * s->N + col_base + 32u, o1);
                    }
                }
            }
        }
    }
}

static int htr2_kern_v81_u4_int4_2x_dualrate(hf_env_t *env, const hf_op_desc_t *op) {
    if (!env || !op) return -222;
    if (op->op_id == HF_OP_FFN_GATE_UP_FUSED) {
        return hf_op_ffn_gate_up_fused(env, op, NULL);
    }
    if (op->op_id != HF_OP_GEMM_HETERO || op->weight_fmt != HF_FMT_INT4_2X_HMX) {
        return HTR2_DISPATCH_MISS;
    }
    const uint32_t M = op->m, N = op->n, K = op->k;
    if ((N & 63u) != 0u || (K & 127u) != 0u || !env->vtcm_base) return hf_run_hmx_int(env, op, NULL);

    const uint32_t mt = (M + 63u) >> 6;
    const uint32_t nt64 = N >> 6;
    const uint32_t kt = K >> 5;
    uint32_t bn = HF_MIN(4u, nt64);
    uint32_t bm = HF_MIN(HTR2_V81_U34_MAX_BM, mt);
    while (bm > 1u) {
        size_t need = 2048u + (size_t)bm * kt * 2048u
            + 2u * (size_t)bn * kt * 1024u + 2u * (size_t)bm * bn * 16384u + 8192u;
        if (need <= env->vtcm_size) break;
        if (bn > 1u) bn >>= 1; else --bm;
    }
    size_t chk = 2048u + (size_t)bm * kt * 2048u
        + 2u * (size_t)bn * kt * 1024u + 2u * (size_t)bm * bn * 16384u + 8192u;
    if (chk > env->vtcm_size) return hf_run_hmx_int(env, op, NULL);

    uint8_t *vp = (uint8_t *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 2048u);
    htr2_v81_u4_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.env           = env;
    ctx.a_ptr         = (const void *)(uintptr_t)op->va_a;
    ctx.w_n2x         = (const uint8_t *)(uintptr_t)op->va_b;
    ctx.col_scale     = (const float *)(uintptr_t)op->va_scale;
    ctx.col_wsum      = op->va_wsum ? (const int32_t *)(uintptr_t)op->va_wsum : NULL;
    ctx.inv_fold      = ((op->flags & HF_FLAG_HAS_FOLD) != 0u && op->va_fold) ? (const float *)(uintptr_t)op->va_fold : NULL;
    ctx.row_minmax    = (hf_desc_get_aux_va1(op) != 0u) ? (const float *)(uintptr_t)hf_desc_get_aux_va1(op) : NULL;
    ctx.c_ptr         = (void *)(uintptr_t)op->va_c;
    ctx.M = M; ctx.N = N; ctx.K = K; ctx.mt = mt; ctx.nt64 = nt64; ctx.kt = kt;
    ctx.a_is_f32      = ((op->flags & HF_FLAG_A_IS_F32) != 0u);
    ctx.a_is_bf16_rot = ((op->flags & HF_FLAG_A_IS_BF16_ROT) != 0u);
    ctx.c_is_f16      = ((op->flags & HF_FLAG_EXT_C_IS_F16) != 0u);
    ctx.has_fold      = ((op->flags & HF_FLAG_HAS_FOLD) != 0u);
    ctx.use_h32       = (op->rot_mode == HF_ROT_FWHT32) && ((op->flags & HF_FLAG_A_PREROTATED) == 0u);
    ctx.use_dma       = ((op->flags & HF_FLAG_USE_DMA_B) != 0u);

    for (uint32_t b = 0u; b < 4u; ++b) {
        ctx.vs[b] = vp + b * 256u;
        hf_hmx_init_scale_int_zb(ctx.vs[b], b * 8u);
    }
    vp += 2048u;
    ctx.vtcm_a = vp;
    vp += HF_ALIGN_UP((size_t)bm * kt * 2048u, 2048u);
    uint8_t *vb_pair[2] = { vp, vp + HF_ALIGN_UP((size_t)bn * kt * 1024u, 2048u) };
    vp = vb_pair[1] + HF_ALIGN_UP((size_t)bn * kt * 1024u, 2048u);
    uint8_t *vc_pair[2] = { vp, vp + HF_ALIGN_UP((size_t)bm * bn * 16384u, 2048u) };

    for (uint32_t m0 = 0u; m0 < mt; m0 += bm) {
        ctx.m0 = m0; ctx.bm = HF_MIN(bm, mt - m0);
        ctx.pf_n0 = 0u; ctx.pf_bn = HF_MIN(bn, nt64);
        ctx.vtcm_b_pf = vb_pair[0];
        if (ctx.use_dma && env->dma_start) {
            env->dma_start(env, htr2_dma_v81_u4_load_b, &ctx);
            env->run_hvx(env, htr2_hvx_v81_u4_pack_a_cm, &ctx);
            env->dma_wait(env);
        } else {
            env->run_hvx(env, htr2_hvx_v81_u4_pack_a_cm, &ctx);
            env->run_hvx(env, htr2_dma_v81_u4_load_b, &ctx);
        }
        uint32_t cur_bi = 0u, cur_ci = 0u;
        bool has_prv = false;
        for (uint32_t n0 = 0u; n0 < nt64; n0 += bn) {
            const uint32_t cur_bn = HF_MIN(bn, nt64 - n0);
            const uint32_t nxt_n0 = n0 + cur_bn;
            const bool has_nxt = (nxt_n0 < nt64);
            ctx.n0 = n0; ctx.bn = cur_bn;
            ctx.vtcm_b_cur = vb_pair[cur_bi];
            ctx.vtcm_c_cur = vc_pair[cur_ci];
            if (has_nxt) {
                ctx.pf_n0 = nxt_n0; ctx.pf_bn = HF_MIN(bn, nt64 - nxt_n0);
                ctx.vtcm_b_pf = vb_pair[cur_bi ^ 1u];
            }
            if (has_nxt && ctx.use_dma && env->dma_start) {
                env->dma_start(env, htr2_dma_v81_u4_load_b, &ctx);
            }
            env->hmx_start(env, htr2_hmx_v81_u4_dualrate_core, &ctx);
            if (has_prv) env->run_hvx(env, htr2_hvx_v81_u4_epilogue_sc01, &ctx);
            env->hmx_wait(env);
            if (has_nxt) {
                if (ctx.use_dma && env->dma_wait) env->dma_wait(env);
                else env->run_hvx(env, htr2_dma_v81_u4_load_b, &ctx);
            }
            ctx.prv_n0 = n0; ctx.prv_bn = cur_bn;
            ctx.vtcm_c_prv = vc_pair[cur_ci];
            has_prv = true;
            cur_bi ^= 1u; cur_ci ^= 1u;
        }
        if (has_prv) env->run_hvx(env, htr2_hvx_v81_u4_epilogue_sc01, &ctx);
    }
    return 0;
}

typedef struct {
    hf_env_t      *env;
    const float   *a_f32;
    const uint8_t *w1_f8, *w3_f8, *w2_f8;
    const float   *sw1, *sw3, *sw2, *inv_fold2;
    float         *c_f32;
    uint8_t       *vtcm_s1, *vtcm_s3, *vtcm_s2;
    uint8_t       *vtcm_mid;
    uint8_t       *vtcm_a;
    uint8_t       *vtcm_w1_c, *vtcm_w3_c, *vtcm_w2_c;
    uint8_t       *vtcm_u1_c, *vtcm_u3_c, *vtcm_o_c;
    uint32_t       M, K, H, N, mt, kt, ht, nt;
    uint32_t       m0, bm, h0, bh, n0, bn2;
    float          sa_strip, inv_sa_strip, s_u1, s_u3, sh, inv_sh, out_post_scale;
    bool           use_f8_mid, use_swap, has_fold2, use_dma;
} htr2_v81_u5_ctx_t;

__attribute__((noinline))
static void htr2_hvx_v81_u5_strip_amax(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u5_ctx_t *s = (const htr2_v81_u5_ctx_t *)arg;
    const uint32_t r0 = s->m0 * 32u, r1 = HF_MIN(s->M, r0 + s->bm * 32u);
    const HVX_Vector v_amask = Q6_V_vsplat_R(0x7FFFFFFFu);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t r = r0 + ith; r < r1; r += nth) {
        const float *rp = s->a_f32 + (size_t)r * s->K;
        for (uint32_t k = 0u; k < s->K; k += 32u) {
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(hf_load_u(rp + k), v_amask));
        }
    }
    htr2_v81_u5_wmax[ith] = hf_hvx_hmax_f32(vmax);
}

__attribute__((noinline))
static void htr2_hvx_v81_u5_pack_a_f8(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u5_ctx_t *s = (const htr2_v81_u5_ctx_t *)arg;
    const HVX_Vector v_inv   = hf_vsplat_f32(s->inv_sa_strip);
    const HVX_Vector v_bmask = Q6_Vh_vsplat_R(0x00FF);
    const HVX_Vector v_neg0  = Q6_Vh_vsplat_R(0x0080);
    const uint32_t tot = s->bm * 16u;
    for (uint32_t g = ith; g < tot; g += nth) {
        const uint32_t bi = g >> 4, r = g & 15u;
        const uint32_t re = (s->m0 + bi) * 32u + 2u * r, ro = re + 1u;
        const float *p0 = (re < s->M) ? (s->a_f32 + (size_t)re * s->K) : NULL;
        const float *p1 = (ro < s->M) ? (s->a_f32 + (size_t)ro * s->K) : NULL;
        for (uint32_t k = 0u; k < s->kt; ++k) {
            HVX_Vector f0 = p0 ? Q6_Vsf_vmpy_VsfVsf(hf_load_u(p0 + k * 32u), v_inv) : Q6_V_vzero();
            HVX_Vector f1 = p1 ? Q6_Vsf_vmpy_VsfVsf(hf_load_u(p1 + k * 32u), v_inv) : Q6_V_vzero();
            HVX_Vector hf = hf_f32pair_to_hmx_f16(f0, f1);
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 81)
            HVX_Vector f8 = Q6_V_vand_VV(Q6_V_equals_Vqf16(Q6_Vqf16_equals_Vhf(hf)), v_bmask);
            f8 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(f8, v_neg0), Q6_V_vzero(), f8);
#else
            (void)v_bmask; (void)v_neg0;
            HVX_Vector f8 = hf_f16_to_fp8_even(hf);
#endif
            HVX_Vector *tile = (HVX_Vector *)(s->vtcm_a + ((size_t)bi * s->kt + k) * 2048u);
            tile[r] = f8;
        }
    }
}

__attribute__((noinline))
static void htr2_hvx_v81_u5_zero_u13(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u5_ctx_t *s = (const htr2_v81_u5_ctx_t *)arg;
    const size_t nvecs = ((size_t)s->bm * s->bh * 2048u) >> 7;
    HVX_Vector *u1 = (HVX_Vector *)s->vtcm_u1_c;
    HVX_Vector *u3 = (HVX_Vector *)s->vtcm_u3_c;
    const HVX_Vector vz = Q6_V_vzero();
    for (size_t i = ith; i < nvecs; i += nth) { u1[i] = vz; u3[i] = vz; }
}

static inline void htr2_hmx_v81_u5_fp8_core(
    const uint8_t *vtcm_a, const uint8_t *vtcm_w, uint8_t *vtcm_out,
    const uint8_t *vtcm_s_base, uint32_t bm, uint32_t bn, uint32_t kt,
    bool emit_f8, bool use_swap
) {
    const uint32_t rs_clr = 2u, z = 0u;
    const uint32_t total = bm * bn;
    if (use_swap && total >= 2u) {
        asm volatile("mxclracc.hf\n" ::: "memory");
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("mxclracc.hf\n" ::: "memory");
        {
            const uint8_t *ap = vtcm_a, *bp = vtcm_w;
            uint32_t rem = kt;
            while (rem > 0u) {
                uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp, 1024u, rem);
                uint32_t ra = 2048u * ch - 1u, rb = 1024u * ch - 1u;
                asm volatile("{\n activation.f8 = mxmem(%2, %0):deep\n weight.f8 = mxmem(%3, %1)\n}\n"
                             :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
                ap += (size_t)ch * 2048u; bp += (size_t)ch * 1024u; rem -= ch;
            }
            asm volatile("mxswapacc.hf\n" ::: "memory");
        }
        uint8_t *prev_out = vtcm_out;
        const uint8_t *prev_s = vtcm_s_base;
        uint32_t i = 0u, j = 1u;
        if (j >= bn) { j = 0u; i = 1u; }
        for (uint32_t t = 1u; t < total; ++t) {
            const uint8_t *ap = vtcm_a + (size_t)i * kt * 2048u;
            const uint8_t *bp = vtcm_w + (size_t)j * kt * 1024u;
            uint8_t *out_t    = vtcm_out + (size_t)t * 2048u;
            const uint8_t *sc = vtcm_s_base + (size_t)j * 256u;
            uint32_t rem = kt;
            while (rem > 0u) {
                uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp, 1024u, rem);
                uint32_t ra = 2048u * ch - 1u, rb = 1024u * ch - 1u;
                asm volatile("{\n activation.f8 = mxmem(%2, %0):deep\n weight.f8 = mxmem(%3, %1)\n}\n"
                             :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
                ap += (size_t)ch * 2048u; bp += (size_t)ch * 1024u; rem -= ch;
            }
            asm volatile("mxswapacc.hf\n" ::: "memory");
            asm volatile("bias = mxmem2(%0)\n" :: "r"(prev_s) : "memory");
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
            if (emit_f8) {
                asm volatile("cvt.f8 = acc(%0)\n" :: "r"(rs_clr) : "memory");
                asm volatile("mxmem(%0, %1).f8 = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
            } else {
                asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
                asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
            }
#else
            (void)emit_f8;
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
#endif
            asm volatile("mxswapacc.hf\n" ::: "memory");
            prev_out = out_t; prev_s = sc;
            if (++j == bn) { j = 0u; ++i; }
        }
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("bias = mxmem2(%0)\n" :: "r"(prev_s) : "memory");
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
        if (emit_f8) {
            asm volatile("cvt.f8 = acc(%0)\n" :: "r"(rs_clr) : "memory");
            asm volatile("mxmem(%0, %1).f8 = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
        } else {
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
        }
#else
        asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
#endif
        asm volatile("mxclracc.hf\n" ::: "memory");
        return;
    }
    asm volatile("mxclracc.hf\n" ::: "memory");
    for (uint32_t j = 0u; j < bn; ++j) {
        asm volatile("bias = mxmem2(%0)\n" :: "r"(vtcm_s_base + (size_t)j * 256u) : "memory");
        const uint8_t *b_col = vtcm_w + (size_t)j * kt * 1024u;
        for (uint32_t i = 0u; i < bm; ++i) {
            const uint8_t *ap = vtcm_a + (size_t)i * kt * 2048u, *bp = b_col;
            uint8_t *out_t = vtcm_out + ((size_t)i * bn + j) * 2048u;
            uint32_t rem = kt;
            while (rem > 0u) {
                uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp, 1024u, rem);
                uint32_t ra = 2048u * ch - 1u, rb = 1024u * ch - 1u;
                asm volatile("{\n activation.f8 = mxmem(%2, %0):deep\n weight.f8 = mxmem(%3, %1)\n}\n"
                             :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
                ap += (size_t)ch * 2048u; bp += (size_t)ch * 1024u; rem -= ch;
            }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
            if (emit_f8) {
                asm volatile("cvt.f8 = acc(%0)\n" :: "r"(rs_clr) : "memory");
                asm volatile("mxmem(%0, %1).f8 = cvt\n" :: "r"(out_t), "r"(z) : "memory");
            } else {
                asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
                asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(out_t), "r"(z) : "memory");
            }
#else
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(out_t), "r"(z) : "memory");
#endif
        }
    }
}

__attribute__((noinline))
static void htr2_hmx_v81_u5_w13(void *arg) {
    const htr2_v81_u5_ctx_t *s = (const htr2_v81_u5_ctx_t *)arg;
    htr2_hmx_v81_u5_fp8_core(s->vtcm_a, s->vtcm_w1_c, s->vtcm_u1_c,
                             s->vtcm_s1 + (size_t)s->h0 * 256u,
                             s->bm, s->bh, s->kt, s->use_f8_mid, s->use_swap);
    htr2_hmx_v81_u5_fp8_core(s->vtcm_a, s->vtcm_w3_c, s->vtcm_u3_c,
                             s->vtcm_s3 + (size_t)s->h0 * 256u,
                             s->bm, s->bh, s->kt, s->use_f8_mid, s->use_swap);
}

__attribute__((noinline))
static void htr2_hmx_v81_u5_w2(void *arg) {
    const htr2_v81_u5_ctx_t *s = (const htr2_v81_u5_ctx_t *)arg;
    htr2_hmx_v81_u5_fp8_core(s->vtcm_mid, s->vtcm_w2_c, s->vtcm_o_c,
                             s->vtcm_s2 + (size_t)s->n0 * 256u,
                             s->bm, s->bn2, s->ht, false, s->use_swap);
}
__attribute__((noinline))
static void htr2_hvx_v81_u5_build_s13(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u5_ctx_t *s = (const htr2_v81_u5_ctx_t *)arg;
    const float m1 = s->sa_strip * 65536.0f * hf_rcp_pos_f32_exact(s->s_u1);
    const float m3 = s->sa_strip * 65536.0f * hf_rcp_pos_f32_exact(s->s_u3);
    for (uint32_t h = ith; h < s->ht; h += nth) {
        uint32_t hb = h * 32u;
        uint32_t nv = (hb + 32u <= s->H) ? 32u : (s->H > hb ? (s->H - hb) : 0u);
        hf_hmx_init_scale_f16_percol(s->vtcm_s1 + (size_t)h * 256u, s->sw1 + hb, nv, m1);
        hf_hmx_init_scale_f16_percol(s->vtcm_s3 + (size_t)h * 256u, s->sw3 + hb, nv, m3);
    }
}

__attribute__((noinline))
static void htr2_hvx_v81_u5_build_s2(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u5_ctx_t *s = (const htr2_v81_u5_ctx_t *)arg;
    const float m2 = s->sh * 65536.0f * hf_rcp_pos_f32_exact(s->out_post_scale);
    for (uint32_t n = ith; n < s->nt; n += nth) {
        uint32_t nb = n * 32u;
        uint32_t nv = (nb + 32u <= s->N) ? 32u : (s->N > nb ? (s->N - nb) : 0u);
        hf_hmx_init_scale_f16_percol(s->vtcm_s2 + (size_t)n * 256u, s->sw2 + nb, nv, m2);
    }
}

__attribute__((noinline))
static void htr2_dma_v81_u5_w13(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u5_ctx_t *s = (const htr2_v81_u5_ctx_t *)arg;
    const size_t off   = (size_t)s->h0 * s->kt * 1024u;
    const size_t total = (size_t)s->bh * s->kt * 1024u;
    const hf_dma_seg_t segs[2] = {
        { s->vtcm_w1_c, s->w1_f8 + off, total },
        { s->vtcm_w3_c, s->w3_f8 + off, total }
    };
    hf_copy_b_chain(s->env, ith, nth, segs, 2u, s->use_dma, true);
}

__attribute__((noinline))
static void htr2_dma_v81_u5_w2(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u5_ctx_t *s = (const htr2_v81_u5_ctx_t *)arg;
    const size_t off   = (size_t)s->n0 * s->ht * 1024u;
    const size_t total = (size_t)s->bn2 * s->ht * 1024u;
    hf_copy_b_1d(s->env, ith, nth, s->vtcm_w2_c, s->w2_f8 + off, total, s->use_dma, true);
}

__attribute__((noinline))
static void htr2_hvx_v81_u5_silu_to_vtcm_mid(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u5_ctx_t *s = (const htr2_v81_u5_ctx_t *)arg;
    const HVX_Vector v_su1   = hf_vsplat_f32(s->s_u1);
    const HVX_Vector v_su3   = hf_vsplat_f32(s->s_u3);
    const HVX_Vector v_invs  = hf_vsplat_f32(s->inv_sh);
    const HVX_Vector v_bmask = Q6_Vh_vsplat_R(0x00FF);
    const HVX_Vector v_neg0  = Q6_Vh_vsplat_R(0x0080);

    uint32_t t = 0u, next_t = ith;
    for (uint32_t bi = 0u; bi < s->bm; ++bi) {
        for (uint32_t j = 0u; j < s->bh; ++j, ++t) {
            if (t != next_t) continue;
            next_t += nth;
            const HVX_Vector *u1_t = (const HVX_Vector *)(s->vtcm_u1_c + (size_t)t * 2048u);
            const HVX_Vector *u3_t = (const HVX_Vector *)(s->vtcm_u3_c + (size_t)t * 2048u);
            HVX_Vector       *mt_t = (HVX_Vector *)(s->vtcm_mid + ((size_t)bi * s->ht + (s->h0 + j)) * 2048u);
            const HVX_Vector v_fld = (s->has_fold2 && s->inv_fold2)
                ? hf_load_u(s->inv_fold2 + (size_t)(s->h0 + j) * 32u)
                : hf_vsplat_f32(1.0f);
            const HVX_Vector v_comb = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v_su3, v_fld), v_invs);

            for (uint32_t r = 0u; r < 16u; r += 2u) {
                HVX_VectorPair g0 = s->use_f8_mid ? hf_fp8_even_to_f32pair(u1_t[r])      : hf_hmx_f16_to_f32pair(u1_t[r]);
                HVX_VectorPair g1 = s->use_f8_mid ? hf_fp8_even_to_f32pair(u1_t[r + 1u]) : hf_hmx_f16_to_f32pair(u1_t[r + 1u]);
                HVX_VectorPair u0 = s->use_f8_mid ? hf_fp8_even_to_f32pair(u3_t[r])      : hf_hmx_f16_to_f32pair(u3_t[r]);
                HVX_VectorPair u1 = s->use_f8_mid ? hf_fp8_even_to_f32pair(u3_t[r + 1u]) : hf_hmx_f16_to_f32pair(u3_t[r + 1u]);

                HVX_Vector x0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(g0), v_su1);
                HVX_Vector x1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(g0), v_su1);
                HVX_Vector x2 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(g1), v_su1);
                HVX_Vector x3 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(g1), v_su1);
                hf_hvx_silu_f32_x4(&x0, &x1, &x2, &x3);

                HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, Q6_V_lo_W(u0)), v_comb);
                HVX_Vector y1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, Q6_V_hi_W(u0)), v_comb);
                HVX_Vector y2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, Q6_V_lo_W(u1)), v_comb);
                HVX_Vector y3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x3, Q6_V_hi_W(u1)), v_comb);

                HVX_Vector hf0 = hf_f32pair_to_hmx_f16(y0, y1);
                HVX_Vector hf1 = hf_f32pair_to_hmx_f16(y2, y3);
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 81)
                HVX_Vector f0 = Q6_V_vand_VV(Q6_V_equals_Vqf16(Q6_Vqf16_equals_Vhf(hf0)), v_bmask);
                f0 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(f0, v_neg0), Q6_V_vzero(), f0);
                HVX_Vector f1 = Q6_V_vand_VV(Q6_V_equals_Vqf16(Q6_Vqf16_equals_Vhf(hf1)), v_bmask);
                f1 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(f1, v_neg0), Q6_V_vzero(), f1);
#else
                (void)v_bmask; (void)v_neg0;
                HVX_Vector f0 = hf_f16_to_fp8_even(hf0);
                HVX_Vector f1 = hf_f16_to_fp8_even(hf1);
#endif
                mt_t[r + 0u] = f0;
                mt_t[r + 1u] = f1;
            }
        }
    }
}

__attribute__((noinline))
static void htr2_hvx_v81_u5_unpack_out(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_u5_ctx_t *s = (const htr2_v81_u5_ctx_t *)arg;
    const HVX_Vector v_ps = hf_vsplat_f32(s->out_post_scale);
    uint32_t t = 0u, next_t = ith;
    for (uint32_t bi = 0u; bi < s->bm; ++bi) {
        for (uint32_t j = 0u; j < s->bn2; ++j, ++t) {
            if (t != next_t) continue;
            next_t += nth;
            const HVX_Vector *ot = (const HVX_Vector *)(s->vtcm_o_c + (size_t)t * 2048u);
            const uint32_t r0 = (s->m0 + bi) * 32u;
            const uint32_t c0 = (s->n0 + j) * 32u;
            for (uint32_t r = 0u; r < 16u; ++r) {
                HVX_VectorPair p = hf_hmx_f16_to_f32pair(ot[r]);
                const uint32_t re = r0 + 2u * r, ro = re + 1u;
                if (re < s->M) hf_store_u(s->c_f32 + (size_t)re * s->N + c0, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p), v_ps));
                if (ro < s->M) hf_store_u(s->c_f32 + (size_t)ro * s->N + c0, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p), v_ps));
            }
        }
    }
}

static int htr2_kern_v81_u5_vtcm_ffn_cascade(hf_env_t *env, const hf_op_desc_t *op) {
    if (!env || !op) return -223;
    if (op->op_id != HF_OP_FFN_FP8_CASCADE) return HTR2_DISPATCH_MISS;

    return hf_op_ffn_fp8_cascade(env, op, NULL);
}

static int htr2_kern_v81_u5_vtcm_ffn_cascade_legacy_ref(hf_env_t *env, const hf_op_desc_t *op) {
    if (!env || !op) return -223;
    if (op->op_id != HF_OP_FFN_FP8_CASCADE) return HTR2_DISPATCH_MISS;
    const uint32_t M = op->m, K = op->k, H = op->h_mid, N = op->n;
    if (!env->vtcm_base || (K & 31u) != 0u || (H & 31u) != 0u || (N & 31u) != 0u ||
        op->va_a == 0u || op->va_b == 0u || op->va_b2 == 0u || op->va_b3 == 0u || op->va_c == 0u ||
        op->va_scale == 0u || op->va_scale2 == 0u || op->va_scale3 == 0u) {
        return hf_op_ffn_fp8_cascade(env, op, NULL);
    }

    const uint32_t mt = (M + 31u) >> 5;
    const uint32_t kt = K >> 5;
    const uint32_t ht = H >> 5;
    const uint32_t nt = N >> 5;
    const uint32_t bh = HF_MIN(8u, ht);
    const uint32_t bn2 = HF_MIN(4u, nt);
    const size_t s_bytes = HF_ALIGN_UP((size_t)(ht * 2u + nt) * 256u, 2048u);
    const size_t w_work  = HF_MAX(2u * (size_t)bh * kt * 1024u, (size_t)bn2 * ht * 1024u) + 8192u;
    if (s_bytes + w_work + 8192u >= env->vtcm_size) return hf_op_ffn_fp8_cascade(env, op, NULL);

    const size_t per_bm = (size_t)ht * 2048u + (size_t)kt * 2048u
                        + HF_MAX(2u * (size_t)bh * 2048u, (size_t)bn2 * 2048u);
    const size_t avail  = env->vtcm_size - s_bytes - w_work - 8192u;
    uint32_t bm = 0u;
    while (bm < 8u && bm < mt && (size_t)(bm + 1u) * per_bm <= avail) ++bm;
    if (bm == 0u) return hf_op_ffn_fp8_cascade(env, op, NULL);

    uint8_t *vp = (uint8_t *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 2048u);
    htr2_v81_u5_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.env            = env;
    ctx.a_f32          = (const float *)(uintptr_t)op->va_a;
    ctx.w1_f8          = (const uint8_t *)(uintptr_t)op->va_b;
    ctx.w3_f8          = (const uint8_t *)(uintptr_t)op->va_b3;
    ctx.w2_f8          = (const uint8_t *)(uintptr_t)op->va_b2;
    ctx.sw1            = (const float *)(uintptr_t)op->va_scale;
    ctx.sw3            = (const float *)(uintptr_t)op->va_scale3;
    ctx.sw2            = (const float *)(uintptr_t)op->va_scale2;
    ctx.inv_fold2      = ((op->flags & HF_FLAG_FFN_HAS_FOLD2) != 0u && op->va_fold2)
                       ? (const float *)(uintptr_t)op->va_fold2 : NULL;
    ctx.c_f32          = (float *)(uintptr_t)op->va_c;
    ctx.M = M; ctx.K = K; ctx.H = H; ctx.N = N;
    ctx.mt = mt; ctx.kt = kt; ctx.ht = ht; ctx.nt = nt;
    float s_u1 = 1.0f, s_u3 = 1.0f, sh = 0.5f, out_sc = 1.0f;
    if (op->param[0] != 0u) memcpy(&s_u1,   &op->param[0], 4u);
    if (op->param[1] != 0u) memcpy(&s_u3,   &op->param[1], 4u);
    if (op->param[2] != 0u) memcpy(&sh,     &op->param[2], 4u);
    if (op->param[3] != 0u) memcpy(&out_sc, &op->param[3], 4u);
    if (s_u1 < 1e-8f) s_u1 = 1e-8f;
    if (s_u3 < 1e-8f) s_u3 = 1e-8f;
    if (sh   < 1e-8f) sh   = 1e-8f;
    ctx.s_u1           = s_u1;
    ctx.s_u3           = s_u3;
    ctx.sh             = sh;
    ctx.inv_sh         = hf_rcp_pos_f32_exact(sh);
    ctx.out_post_scale = out_sc;
    ctx.use_f8_mid     = ((op->flags & HF_FLAG_FFN_FORCE_F16_MID) == 0u);
    ctx.use_swap       = ((op->flags & HF_FLAG_USE_SWAPACC) != 0u);
    ctx.has_fold2      = ((op->flags & HF_FLAG_FFN_HAS_FOLD2) != 0u);
    ctx.use_dma        = ((op->flags & HF_FLAG_USE_DMA_B) != 0u);

    ctx.vtcm_s1  = vp; vp += HF_ALIGN_UP((size_t)ht * 256u, 256u);
    ctx.vtcm_s3  = vp; vp += HF_ALIGN_UP((size_t)ht * 256u, 256u);
    ctx.vtcm_s2  = vp; vp = (uint8_t *)HF_ALIGN_UP((uintptr_t)(vp + (size_t)nt * 256u), 2048u);
    ctx.vtcm_mid = vp; vp += HF_ALIGN_UP((size_t)bm * ht * 2048u, 2048u);
    uint8_t *scratch = vp;
    ctx.vtcm_a    = scratch;
    ctx.vtcm_w1_c = scratch + HF_ALIGN_UP((size_t)bm * kt * 2048u, 2048u);
    ctx.vtcm_w3_c = ctx.vtcm_w1_c + HF_ALIGN_UP((size_t)bh * kt * 1024u, 2048u);
    ctx.vtcm_u1_c = ctx.vtcm_w3_c + HF_ALIGN_UP((size_t)bh * kt * 1024u, 2048u);
    ctx.vtcm_u3_c = ctx.vtcm_u1_c + HF_ALIGN_UP((size_t)bm * bh * 2048u, 2048u);
    ctx.vtcm_w2_c = scratch;
    ctx.vtcm_o_c  = scratch + HF_ALIGN_UP((size_t)bn2 * ht * 1024u, 2048u);

    env->run_hvx(env, htr2_hvx_v81_u5_build_s2, &ctx);

    for (uint32_t m0 = 0u; m0 < mt; m0 += bm) {
        ctx.m0 = m0; ctx.bm = HF_MIN(bm, mt - m0);
        for (uint32_t w = 0u; w < 8u; ++w) htr2_v81_u5_wmax[w] = 0.0f;
        env->run_hvx(env, htr2_hvx_v81_u5_strip_amax, &ctx);
        float amax = 1e-6f;
        for (uint32_t w = 0u; w < env->n_hvx && w < 8u; ++w) {
            if (htr2_v81_u5_wmax[w] > amax) amax = htr2_v81_u5_wmax[w];
        }
        ctx.sa_strip     = amax * (1.0f / 448.0f);
        ctx.inv_sa_strip = 448.0f * hf_rcp_pos_f32_exact(amax);
        env->run_hvx(env, htr2_hvx_v81_u5_build_s13, &ctx);
        env->run_hvx(env, htr2_hvx_v81_u5_pack_a_f8, &ctx);

        for (uint32_t h0 = 0u; h0 < ht; h0 += bh) {
            ctx.h0 = h0; ctx.bh = HF_MIN(bh, ht - h0);
            env->run_hvx(env, htr2_dma_v81_u5_w13, &ctx);
            if (ctx.use_f8_mid) env->run_hvx(env, htr2_hvx_v81_u5_zero_u13, &ctx);
            env->run_hmx(env, htr2_hmx_v81_u5_w13, &ctx);
            env->run_hvx(env, htr2_hvx_v81_u5_silu_to_vtcm_mid, &ctx);
        }

        for (uint32_t n0 = 0u; n0 < nt; n0 += bn2) {
            ctx.n0 = n0; ctx.bn2 = HF_MIN(bn2, nt - n0);
            env->run_hvx(env, htr2_dma_v81_u5_w2, &ctx);
            env->run_hmx(env, htr2_hmx_v81_u5_w2, &ctx);
            env->run_hvx(env, htr2_hvx_v81_u5_unpack_out, &ctx);
        }
    }
    return 0;
}

#endif
