#ifndef HF_VAE_DSP_H
#define HF_VAE_DSP_H

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_hw_primitives.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define HF_VAE_MAX_W 8u
#ifndef HF_FLAG_EXT_GN_STATS_ONLY
#define HF_FLAG_EXT_GN_STATS_ONLY (1u << 20)
#endif
#ifndef HF_FLAG_EXT_GN_USE_STATS
#define HF_FLAG_EXT_GN_USE_STATS  (1u << 21)
#endif

static float hf_vae_wmax[HF_VAE_MAX_W] __attribute__((aligned(128)));

static inline HVX_Vector hf_vae_f32_to_seq_f16(HVX_Vector v0, HVX_Vector v1) {

    return Q6_Vh_vdeal_Vh(hf_f32pair_to_hmx_f16(v0, v1));
}

static inline HVX_VectorPair hf_vae_seq_f16_to_f32pair(HVX_Vector v_seq) {

    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_seq), Q6_Vh_vsplat_R(0x3C00));
}

static inline float hf_vae_hsum_f32(HVX_Vector v) {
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

static inline void hf_vae_store_64b(void *dst, HVX_Vector v) {
    uint64_t tmp[16] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = v;
    memcpy(dst, tmp, 64u);
}

typedef struct {
    const uint16_t *src;
    uint16_t       *dst;
    uint32_t        HW;
    uint32_t        C;
    uint32_t        dir;
} hf_tr_ctx_t;

static void hf_hvx_tr_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_tr_ctx_t *t = (const hf_tr_ctx_t *)arg;
    const uint32_t HW = t->HW, C = t->C;
    if (t->dir == 0u) {

        const uint32_t n_ct = (C + 15u) / 16u;
        for (uint32_t ct = ith; ct < n_ct; ct += nth) {
            const uint32_t c0 = ct * 16u;
            const uint32_t c1 = HF_MIN(c0 + 16u, C);
            for (uint32_t p0 = 0u; p0 < HW; p0 += 16u) {
                const uint32_t p1 = HF_MIN(p0 + 16u, HW);
                for (uint32_t c = c0; c < c1; ++c) {
                    const uint16_t *sr = t->src + (size_t)c * HW;
                    for (uint32_t p = p0; p < p1; ++p) {
                        t->dst[(size_t)p * C + c] = sr[p];
                    }
                }
            }
        }
    } else {
        const uint32_t n_ct = (C + 15u) / 16u;
        for (uint32_t ct = ith; ct < n_ct; ct += nth) {
            const uint32_t c0 = ct * 16u;
            const uint32_t c1 = HF_MIN(c0 + 16u, C);
            for (uint32_t p0 = 0u; p0 < HW; p0 += 16u) {
                const uint32_t p1 = HF_MIN(p0 + 16u, HW);
                for (uint32_t c = c0; c < c1; ++c) {
                    uint16_t *dr = t->dst + (size_t)c * HW;
                    for (uint32_t p = p0; p < p1; ++p) {
                        dr[p] = t->src[(size_t)p * C + c];
                    }
                }
            }
        }
    }
}

static int hf_op_elem_nchw_transpose(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (!d->m || !d->k || !d->va_a || !d->va_c) return -69;
    hf_tr_ctx_t ctx = {
        .src = (const uint16_t *)(uintptr_t)d->va_a,
        .dst = (uint16_t *)(uintptr_t)d->va_c,
        .HW  = d->m,
        .C   = d->k,
        .dir = d->param[0],
    };
    env->run_hvx(env, hf_hvx_tr_worker, &ctx);
    if (st) {
        st->route_taken = HF_ROUTE_VAE_DSP;
        st->ops_done    = (uint64_t)d->m * d->k;
        st->bytes_moved = (uint64_t)d->m * d->k * 4ULL;
    }
    return 0;
}

typedef struct {
    const __fp16 *in;
    const uint8_t *in_end;
    __fp16       *out;
    const float  *gamma;
    const float  *beta;
    float        *ext_stats;
    uint32_t      C;
    uint32_t      HW;
    uint32_t      pix0;
    uint32_t      core_hw;
    uint32_t      G;
    float         eps;
    bool          silu;
    bool          stats_only;
    bool          use_stats;
} hf_gn_ctx_t;

static void hf_hvx_gn_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_gn_ctx_t *g = (const hf_gn_ctx_t *)arg;
    const uint32_t cpg = g->C / g->G;
    const uint32_t HW  = g->HW;
    const uint32_t n64 = HW & ~63u;

    for (uint32_t grp = ith; grp < g->G; grp += nth) {
        const uint32_t c0 = grp * cpg;
        float mean = 0.0f;
        float inv_std = 1.0f;

        if (g->use_stats) {
            mean    = g->ext_stats[grp];
            inv_std = g->ext_stats[g->G + grp];
        } else {
            const uint32_t p0 = g->pix0;
            const uint32_t ch_hw = g->core_hw;
            const uint32_t cn64 = ch_hw & ~63u;
            const double inv_n = 1.0 / (double)((size_t)cpg * ch_hw);

            double sum_all = 0.0;
            for (uint32_t ci = 0u; ci < cpg; ++ci) {
                const __fp16 *src = g->in + (size_t)(c0 + ci) * HW + p0;
                HVX_Vector va0 = Q6_V_vzero(), va1 = Q6_V_vzero();
                for (uint32_t i = 0u; i < cn64; i += 64u) {
                    HVX_VectorPair fp = hf_vae_seq_f16_to_f32pair(hf_load_u_bounded(src + i, 128u, g->in, g->in_end));
                    va0 = Q6_Vsf_vadd_VsfVsf(va0, Q6_V_lo_W(fp));
                    va1 = Q6_Vsf_vadd_VsfVsf(va1, Q6_V_hi_W(fp));
                }
                double ch_sum = (double)hf_vae_hsum_f32(Q6_Vsf_vadd_VsfVsf(va0, va1));
                for (uint32_t i = cn64; i < ch_hw; ++i) ch_sum += (double)(float)src[i];
                sum_all += ch_sum;
            }
            mean = (float)(sum_all * inv_n);
            const HVX_Vector v_mean = hf_vsplat_f32(mean);

            double sq_all = 0.0;
            for (uint32_t ci = 0u; ci < cpg; ++ci) {
                const __fp16 *src = g->in + (size_t)(c0 + ci) * HW + p0;
                HVX_Vector vs0 = Q6_V_vzero(), vs1 = Q6_V_vzero();
                for (uint32_t i = 0u; i < cn64; i += 64u) {
                    HVX_VectorPair fp = hf_vae_seq_f16_to_f32pair(hf_load_u_bounded(src + i, 128u, g->in, g->in_end));
                    HVX_Vector d0 = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(fp), v_mean);
                    HVX_Vector d1 = Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(fp), v_mean);
                    vs0 = Q6_Vsf_vadd_VsfVsf(vs0, Q6_Vsf_vmpy_VsfVsf(d0, d0));
                    vs1 = Q6_Vsf_vadd_VsfVsf(vs1, Q6_Vsf_vmpy_VsfVsf(d1, d1));
                }
                double ch_sq = (double)hf_vae_hsum_f32(Q6_Vsf_vadd_VsfVsf(vs0, vs1));
                for (uint32_t i = cn64; i < ch_hw; ++i) {
                    double d = (double)(float)src[i] - (double)mean;
                    ch_sq += d * d;
                }
                sq_all += ch_sq;
            }
            const float var = (float)(sq_all * inv_n);
            if (g->stats_only) {
                g->ext_stats[grp]        = mean;
                g->ext_stats[g->G + grp] = (var > 0.0f) ? var : 0.0f;
                continue;
            }
            inv_std = 1.0f / sqrtf((var > 0.0f ? var : 0.0f) + g->eps);
        }

        for (uint32_t ci = 0u; ci < cpg; ++ci) {
            const uint32_t ch = c0 + ci;
            const float w = (g->gamma ? g->gamma[ch] : 1.0f) * inv_std;
            const float b = (g->beta  ? g->beta[ch]  : 0.0f) - mean * w;
            const HVX_Vector vw = hf_vsplat_f32(w);
            const HVX_Vector vb = hf_vsplat_f32(b);
            const __fp16 *src = g->in  + (size_t)ch * HW;
            __fp16       *dst = g->out + (size_t)ch * HW;

            for (uint32_t i = 0u; i < n64; i += 64u) {
                HVX_VectorPair fp = hf_vae_seq_f16_to_f32pair(hf_load_u_bounded(src + i, 128u, g->in, g->in_end));
                HVX_Vector y0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp), vw), vb);
                HVX_Vector y1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), vw), vb);
                if (g->silu) {
                    y0 = hf_hvx_silu_f32(y0);
                    y1 = hf_hvx_silu_f32(y1);
                }
                hf_store_u(dst + i, hf_vae_f32_to_seq_f16(y0, y1));
            }
            for (uint32_t i = n64; i < HW; ++i) {
                float y = (float)src[i] * w + b;
                if (g->silu) y = y / (1.0f + expf(-y));
                dst[i] = (__fp16)y;
            }
        }
    }
}

static int hf_op_elem_groupnorm_silu(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    const uint32_t H = d->m, C = d->k, W = d->param[0];
    const uint32_t G = d->param[1] ? d->param[1] : 32u;
    const bool stats_only = (d->flags & HF_FLAG_EXT_GN_STATS_ONLY) != 0u;
    const bool use_stats  = (d->flags & HF_FLAG_EXT_GN_USE_STATS)  != 0u;
    if (!H || !W || !C || !G || (C % G) != 0u || !d->va_a) return -68;
    if (!stats_only && !d->va_c) return -68;
    if ((stats_only || use_stats) && !d->va_b2) return -68;
    uint32_t row0 = (d->param[3] >> 16) & 0xFFFFu;
    uint32_t row1 = d->param[3] & 0xFFFFu;
    if (!stats_only || row1 == 0u || row1 > H || row0 >= row1) { row0 = 0u; row1 = H; }
    float eps = 1e-6f;
    if (d->param[2]) memcpy(&eps, &d->param[2], 4);
    hf_gn_ctx_t ctx = {
        .in         = (const __fp16 *)(uintptr_t)d->va_a,
        .in_end     = (const uint8_t *)(uintptr_t)d->va_a + (size_t)C * H * W * 2u,
        .out        = (__fp16 *)(uintptr_t)d->va_c,
        .gamma      = d->va_b ? (const float *)(uintptr_t)d->va_b : NULL,
        .beta       = d->va_scale ? (const float *)(uintptr_t)d->va_scale : NULL,
        .ext_stats  = d->va_b2 ? (float *)(uintptr_t)d->va_b2 : NULL,
        .C          = C,
        .HW         = H * W,
        .pix0       = row0 * W,
        .core_hw    = (row1 - row0) * W,
        .G          = G,
        .eps        = eps,
        .silu       = (d->flags & HF_FLAG_EXT_ACT_SILU) != 0u,
        .stats_only = stats_only,
        .use_stats  = use_stats,
    };
    env->run_hvx(env, hf_hvx_gn_worker, &ctx);
    if (st) {
        st->route_taken = HF_ROUTE_VAE_DSP;
        st->ops_done    = (uint64_t)C * H * W * (stats_only ? 4ULL : (use_stats ? 4ULL : 8ULL));
        st->bytes_moved = (uint64_t)C * H * W * 6ULL;
    }
    return 0;
}

#define HF_EXACT_ATTN_MAX_D 512u

typedef struct {
    const uint8_t *q;
    const uint8_t *q_end;
    const uint8_t *k;
    const uint8_t *k_end;
    const uint8_t *v;
    const uint8_t *v_end;
    uint8_t       *o;
    uint32_t       H;
    uint32_t       L_q;
    uint32_t       L_k;
    uint32_t       D;
    uint32_t       o_row;
    float          scale;
    bool           a_f32;
    bool           c_f32;
} hf_exact_attn_ctx_t;

static void hf_hvx_exact_attn_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_exact_attn_ctx_t *a = (const hf_exact_attn_ctx_t *)arg;
    const uint32_t H = a->H, L_q = a->L_q, L_k = a->L_k, D = a->D;
    const uint32_t nv = D / 32u;
    const uint32_t total_rows = H * L_q;

    HVX_Vector qv[HF_EXACT_ATTN_MAX_D / 32u];
    HVX_Vector av[HF_EXACT_ATTN_MAX_D / 32u];
    float s_blk[32] __attribute__((aligned(128)));

    for (uint32_t idx = ith; idx < total_rows; idx += nth) {
        const uint32_t h = idx / L_q;
        const uint32_t q = idx - h * L_q;
        const size_t q_elem_off = ((size_t)h * L_q + q) * D;

        if (a->a_f32) {
            const float *qp = (const float *)a->q + q_elem_off;
            for (uint32_t j = 0u; j < nv; ++j) qv[j] = hf_load_u_bounded(qp + j * 32u, 128u, a->q, a->q_end);
        } else {
            const __fp16 *qp = (const __fp16 *)a->q + q_elem_off;
            for (uint32_t j = 0u; j < nv; j += 2u) {
                HVX_VectorPair fp = hf_vae_seq_f16_to_f32pair(hf_load_u_bounded(qp + j * 32u, 128u, a->q, a->q_end));
                qv[j]      = Q6_V_lo_W(fp);
                qv[j + 1u] = Q6_V_hi_W(fp);
            }
        }
        for (uint32_t j = 0u; j < nv; ++j) av[j] = Q6_V_vzero();

        float m_run = -1e30f;
        float l_run = 0.0f;

        for (uint32_t k0 = 0u; k0 < L_k; k0 += 32u) {
            const uint32_t kb = HF_MIN(32u, L_k - k0);
            float blk_max = -1e30f;

            for (uint32_t t = 0u; t < kb; ++t) {
                const size_t k_off = ((size_t)h * L_k + k0 + t) * D;
                HVX_Vector acc = Q6_V_vzero();
                if (a->a_f32) {
                    const float *kp = (const float *)a->k + k_off;
                    for (uint32_t j = 0u; j < nv; ++j) {
                        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(qv[j], hf_load_u_bounded(kp + j * 32u, 128u, a->k, a->k_end)));
                    }
                } else {
                    const __fp16 *kp = (const __fp16 *)a->k + k_off;
                    for (uint32_t j = 0u; j < nv; j += 2u) {
                        HVX_VectorPair fp = hf_vae_seq_f16_to_f32pair(hf_load_u_bounded(kp + j * 32u, 128u, a->k, a->k_end));
                        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(qv[j],      Q6_V_lo_W(fp)));
                        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(qv[j + 1u], Q6_V_hi_W(fp)));
                    }
                }
                float sc = hf_vae_hsum_f32(acc) * a->scale;
                s_blk[t] = sc;
                if (sc > blk_max) blk_max = sc;
            }
            for (uint32_t t = kb; t < 32u; ++t) s_blk[t] = -1e30f;

            const float m_new = (blk_max > m_run) ? blk_max : m_run;
            if (l_run > 0.0f && m_new > m_run) {
                const float alpha = expf(m_run - m_new);
                const HVX_Vector va = hf_vsplat_f32(alpha);
                for (uint32_t j = 0u; j < nv; ++j) av[j] = Q6_Vsf_vmpy_VsfVsf(av[j], va);
                l_run *= alpha;
            }
            m_run = m_new;

            HVX_Vector vs = hf_load_u(s_blk);
            HVX_Vector vd = Q6_Vsf_vsub_VsfVsf(vs, hf_vsplat_f32(m_new));
            HVX_Vector vp = hf_hvx_exp_f32(vd);
            vp = Q6_V_vand_QV(Q6_Q_vcmp_gt_VsfVsf(vd, hf_vsplat_f32(-39.0f)), vp);
            hf_store_u(s_blk, vp);

            for (uint32_t t = 0u; t < kb; ++t) {
                const float pt = s_blk[t];
                if (pt <= 0.0f) continue;
                l_run += pt;
                const HVX_Vector vpt = hf_vsplat_f32(pt);
                const size_t v_off = ((size_t)h * L_k + k0 + t) * D;
                if (a->a_f32) {
                    const float *vp_row = (const float *)a->v + v_off;
                    for (uint32_t j = 0u; j < nv; ++j) {
                        av[j] = Q6_Vsf_vadd_VsfVsf(av[j], Q6_Vsf_vmpy_VsfVsf(vpt, hf_load_u_bounded(vp_row + j * 32u, 128u, a->v, a->v_end)));
                    }
                } else {
                    const __fp16 *vp_row = (const __fp16 *)a->v + v_off;
                    for (uint32_t j = 0u; j < nv; j += 2u) {
                        HVX_VectorPair fp = hf_vae_seq_f16_to_f32pair(hf_load_u_bounded(vp_row + j * 32u, 128u, a->v, a->v_end));
                        av[j]      = Q6_Vsf_vadd_VsfVsf(av[j],      Q6_Vsf_vmpy_VsfVsf(vpt, Q6_V_lo_W(fp)));
                        av[j + 1u] = Q6_Vsf_vadd_VsfVsf(av[j + 1u], Q6_Vsf_vmpy_VsfVsf(vpt, Q6_V_hi_W(fp)));
                    }
                }
            }
        }

        const float inv_l = (l_run > 1e-30f) ? (1.0f / l_run) : 0.0f;
        const HVX_Vector vil = hf_vsplat_f32(inv_l);
        for (uint32_t j = 0u; j < nv; ++j) av[j] = Q6_Vsf_vmpy_VsfVsf(av[j], vil);

        const size_t o_elem_off = a->o_row
            ? ((size_t)q * a->o_row + h) * D
            : ((size_t)h * L_q + q) * D;
        if (a->c_f32) {
            float *op = (float *)a->o + o_elem_off;
            for (uint32_t j = 0u; j < nv; ++j) hf_store_u(op + j * 32u, av[j]);
        } else {
            __fp16 *op = (__fp16 *)a->o + o_elem_off;
            for (uint32_t j = 0u; j < nv; j += 2u) {
                hf_store_u(op + j * 32u, hf_vae_f32_to_seq_f16(av[j], av[j + 1u]));
            }
        }
    }
}

static int hf_op_attn_fp16_exact(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    const uint32_t L_q = d->m;
    const uint32_t L_k = d->n ? d->n : d->m;
    const uint32_t H   = d->param[0];
    const uint32_t D   = d->param[1] ? d->param[1] : 128u;
    const uint32_t o_row = d->param[2];
    if (!L_q || !L_k || !H || !D || D > HF_EXACT_ATTN_MAX_D || (D & 63u) != 0u ||
        !d->va_a || !d->va_b || !d->va_b2 || !d->va_c) {
        return -65;
    }
    float sc = 1.0f / sqrtf((float)D);
    if (d->param[3]) memcpy(&sc, &d->param[3], 4);
    const bool a_f32 = (d->flags & HF_FLAG_A_IS_F32) != 0u;
    const size_t el_b = a_f32 ? 4u : 2u;
    hf_exact_attn_ctx_t ctx = {
        .q     = (const uint8_t *)(uintptr_t)d->va_a,
        .q_end = (const uint8_t *)(uintptr_t)d->va_a + (size_t)H * L_q * D * el_b,
        .k     = (const uint8_t *)(uintptr_t)d->va_b,
        .k_end = (const uint8_t *)(uintptr_t)d->va_b + (size_t)H * L_k * D * el_b,
        .v     = (const uint8_t *)(uintptr_t)d->va_b2,
        .v_end = (const uint8_t *)(uintptr_t)d->va_b2 + (size_t)H * L_k * D * el_b,
        .o     = (uint8_t *)(uintptr_t)d->va_c,
        .H     = H,
        .L_q   = L_q,
        .L_k   = L_k,
        .D     = D,
        .o_row = o_row,
        .scale = sc,
        .a_f32 = a_f32,
        .c_f32 = (d->flags & HF_FLAG_C_IS_F32) != 0u,
    };
    env->run_hvx(env, hf_hvx_exact_attn_worker, &ctx);
    if (st) {
        st->route_taken = HF_ROUTE_ATTN_FP16_DSP;
        st->ops_done    = 4ULL * H * L_q * L_k * D;
    }
    return 0;
}

typedef struct {
    const uint8_t *in_ptr;
    const uint8_t *in_end;
    const float   *w_f32;
    const uint8_t *w_end;
    const float   *bias_f32;
    uint8_t       *out_ptr;
    const uint8_t *res_ptr;
    const uint8_t *res_end;

    uint8_t       *vtcm_s;
    __fp16        *vtcm_w;
    __fp16        *vtcm_x;
    __fp16        *vtcm_y;

    uint32_t       H, W, Hin, Win, Cout, Cin, KH, KW, pad, up2x;
    uint32_t       K, kt, nt, n_wt, n_pt;
    uint32_t       n0, bn;
    uint32_t       p0, bp;

    float          inv_w;
    float          inv_a;
    float          out_scale;
    bool           a_f32;
    bool           c_f32;
    bool           res_add;
    bool           use_swap;
} hf_conv_ctx_t;

static void hf_hvx_conv_amax_a(uint32_t ith, uint32_t nth, void *arg) {
    const hf_conv_ctx_t *c = (const hf_conv_ctx_t *)arg;
    const size_t total = (size_t)c->Cin * c->Hin * c->Win;
    const HVX_Vector absm32 = Q6_V_vsplat_R(0x7FFFFFFFu);
    HVX_Vector vm = Q6_V_vzero();
    if (c->a_f32) {
        const float *p = (const float *)c->in_ptr;
        const size_t nv = total / 32u;
        for (size_t v = ith; v < nv; v += nth) {
            HVX_Vector x = Q6_V_vand_VV(hf_load_u_bounded(p + v * 32u, 128u, c->in_ptr, c->in_end), absm32);
            vm = Q6_Vsf_vmax_VsfVsf(vm, x);
        }
        float mx = hf_hvx_hmax_f32(vm);
        if (ith == 0u) {
            for (size_t i = nv * 32u; i < total; ++i) {
                float a = fabsf(p[i]);
                if (a > mx) mx = a;
            }
        }
        hf_vae_wmax[ith] = mx;
    } else {
        const __fp16 *p = (const __fp16 *)c->in_ptr;
        const size_t nv = total / 64u;
        const HVX_Vector absm16 = Q6_Vh_vsplat_R(0x7FFF);
        HVX_Vector vm16 = Q6_V_vzero();
        for (size_t v = ith; v < nv; v += nth) {
            vm16 = Q6_Vhf_vmax_VhfVhf(vm16, Q6_V_vand_VV(hf_load_u_bounded(p + v * 64u, 128u, c->in_ptr, c->in_end), absm16));
        }
        HVX_VectorPair fp = hf_vae_seq_f16_to_f32pair(vm16);
        float mx = hf_hvx_hmax_f32(Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(fp), Q6_V_hi_W(fp)));
        if (ith == 0u) {
            for (size_t i = nv * 64u; i < total; ++i) {
                float a = fabsf((float)p[i]);
                if (a > mx) mx = a;
            }
        }
        hf_vae_wmax[ith] = mx;
    }
}

static void hf_hvx_conv_amax_w(uint32_t ith, uint32_t nth, void *arg) {
    const hf_conv_ctx_t *c = (const hf_conv_ctx_t *)arg;
    const size_t total = (size_t)c->Cout * c->K;
    const size_t nv = total / 32u;
    const HVX_Vector absm = Q6_V_vsplat_R(0x7FFFFFFFu);
    HVX_Vector vm = Q6_V_vzero();
    for (size_t v = ith; v < nv; v += nth) {
        vm = Q6_Vsf_vmax_VsfVsf(vm, Q6_V_vand_VV(hf_load_u_bounded(c->w_f32 + v * 32u, 128u, c->w_f32, c->w_end), absm));
    }
    float mx = hf_hvx_hmax_f32(vm);
    if (ith == 0u) {
        for (size_t i = nv * 32u; i < total; ++i) {
            float a = fabsf(c->w_f32[i]);
            if (a > mx) mx = a;
        }
    }
    hf_vae_wmax[ith] = mx;
}

static void hf_hvx_conv_pack_w(uint32_t ith, uint32_t nth, void *arg) {
    const hf_conv_ctx_t *c = (const hf_conv_ctx_t *)arg;
    const HVX_Vector v_inv = hf_vsplat_f32(c->inv_w);
    const uint32_t K = c->K, kt = c->kt;
    const uint32_t tot_jobs = c->bn * 16u;
    float pad0[32] __attribute__((aligned(128)));
    float pad1[32] __attribute__((aligned(128)));

    for (uint32_t job = ith; job < tot_jobs; job += nth) {
        const uint32_t bi = job >> 4;
        const uint32_t r  = job & 15u;
        const uint32_t oc0 = (c->n0 + bi) * 32u + 2u * r;
        const uint32_t oc1 = oc0 + 1u;
        const float *w0 = (oc0 < c->Cout) ? (c->w_f32 + (size_t)oc0 * K) : NULL;
        const float *w1 = (oc1 < c->Cout) ? (c->w_f32 + (size_t)oc1 * K) : NULL;

        for (uint32_t kb = 0u; kb < kt; ++kb) {
            const uint32_t k0 = kb * 32u;
            HVX_Vector f0, f1;
            if (k0 + 32u <= K) {
                f0 = w0 ? Q6_Vsf_vmpy_VsfVsf(hf_load_u_bounded(w0 + k0, 128u, c->w_f32, c->w_end), v_inv) : Q6_V_vzero();
                f1 = w1 ? Q6_Vsf_vmpy_VsfVsf(hf_load_u_bounded(w1 + k0, 128u, c->w_f32, c->w_end), v_inv) : Q6_V_vzero();
            } else {
                memset(pad0, 0, sizeof(pad0));
                memset(pad1, 0, sizeof(pad1));
                const uint32_t rem = (k0 < K) ? (K - k0) : 0u;
                if (w0 && rem) memcpy(pad0, w0 + k0, rem * sizeof(float));
                if (w1 && rem) memcpy(pad1, w1 + k0, rem * sizeof(float));
                f0 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)pad0, v_inv);
                f1 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)pad1, v_inv);
            }
            HVX_Vector *tile = (HVX_Vector *)(c->vtcm_w + ((size_t)bi * kt + kb) * 1024u);
            tile[r] = hf_f32pair_to_hmx_f16(f0, f1);
        }
    }
}

static inline HVX_Vector hf_conv_load_32px_f16(
    const hf_conv_ctx_t *c, uint32_t ic, int32_t iy, uint32_t ox0, int32_t dx,
    HVX_Vector v_inva_f32, HVX_Vector v_inva_f16
) {
    if (iy < 0 || iy >= (int32_t)c->H) return Q6_V_vzero();
    const uint32_t W = c->W, Hin = c->Hin, Win = c->Win;

    if (!c->a_f32 && c->up2x != 2u && ox0 + 32u <= W) {
        const __fp16 *rp = (const __fp16 *)c->in_ptr + ((size_t)ic * Hin + (uint32_t)iy) * Win + ox0;
        const HVX_Vector zero = Q6_V_vzero();
        HVX_Vector v;
        if (dx == 0) {
            v = hf_load_u_bounded(rp, 64u, c->in_ptr, c->in_end);
        } else if (dx == -1) {
            if (ox0 == 0u) {
                v = Q6_V_vlalign_VVR(hf_load_u_bounded(rp, 64u, c->in_ptr, c->in_end), zero, 2);
            } else {
                v = hf_load_u_bounded(rp - 1, 64u, c->in_ptr, c->in_end);
            }
        } else if (dx == 1) {
            if (ox0 + 32u >= W) {
                const HVX_VectorPred q62 = Q6_Q_vsetq_R(62);
                v = Q6_V_vand_QV(q62, Q6_V_valign_VVR(zero, hf_load_u_bounded(rp, 64u, c->in_ptr, c->in_end), 2));
            } else {
                v = hf_load_u_bounded(rp + 1, 64u, c->in_ptr, c->in_end);
            }
        } else {
            goto slow_scalar;
        }
        return (c->inv_a == 1.0f) ? v : Q6_Vhf_vmpy_VhfVhf(v, v_inva_f16);
    }

    if (!c->a_f32 && c->up2x == 2u && ((ox0 & 1u) == 0u) && ox0 + 32u <= W) {
        const uint32_t sy = (uint32_t)iy >> 1;
        const uint32_t sx0 = ox0 >> 1;
        const __fp16 *rp = (const __fp16 *)c->in_ptr + ((size_t)ic * Hin + sy) * Win + sx0;

        const HVX_Vector vs = hf_load_u_bounded(rp, 32u, c->in_ptr, c->in_end);
        HVX_Vector vd = Q6_V_lo_W(Q6_W_vshuff_VVR(vs, vs, -2));
        HVX_Vector v;
        if (dx == 0) {
            v = vd;
        } else if (dx == -1) {
            if (ox0 == 0u) {
                v = Q6_V_vlalign_VVR(vd, Q6_V_vzero(), 2);
            } else {
                uint16_t lp;
                memcpy(&lp, rp - 1, 2);
                v = Q6_V_vlalign_VVR(vd, Q6_Vh_vsplat_R((int32_t)lp), 2);
            }
        } else if (dx == 1) {
            if (ox0 + 32u >= W) {
                const HVX_VectorPred q62 = Q6_Q_vsetq_R(62);
                v = Q6_V_vand_QV(q62, Q6_V_valign_VVR(Q6_V_vzero(), vd, 2));
            } else {
                uint16_t rp_next;
                memcpy(&rp_next, rp + 16, 2);

                const HVX_VectorPred q62 = Q6_Q_vsetq_R(62);
                HVX_Vector shifted = Q6_V_valign_VVR(Q6_V_vzero(), vd, 2);
                v = Q6_V_vmux_QVV(q62, shifted, Q6_Vh_vsplat_R((int32_t)rp_next));
            }
        } else {
            goto slow_scalar;
        }
        return (c->inv_a == 1.0f) ? v : Q6_Vhf_vmpy_VhfVhf(v, v_inva_f16);
    }

slow_scalar:;
    float tmp32[32] __attribute__((aligned(128)));
    const uint32_t sy = (c->up2x == 2u) ? ((uint32_t)iy >> 1) : (uint32_t)iy;
    for (uint32_t p = 0u; p < 32u; ++p) {
        const int32_t ix = (int32_t)(ox0 + p) + dx;
        if (ix < 0 || ix >= (int32_t)W) {
            tmp32[p] = 0.0f;
        } else {
            const uint32_t sx = (c->up2x == 2u) ? ((uint32_t)ix >> 1) : (uint32_t)ix;
            const size_t sidx = ((size_t)ic * Hin + sy) * Win + sx;
            tmp32[p] = c->a_f32
                ? ((const float *)c->in_ptr)[sidx]
                : (float)((const __fp16 *)c->in_ptr)[sidx];
        }
    }
    HVX_Vector vf = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)tmp32, v_inva_f32);
    return hf_vae_f32_to_seq_f16(vf, Q6_V_vzero());
}

static void hf_hvx_conv_pack_x(uint32_t ith, uint32_t nth, void *arg) {
    const hf_conv_ctx_t *c = (const hf_conv_ctx_t *)arg;
    const HVX_Vector zero       = Q6_V_vzero();
    const HVX_Vector v_inva_f32 = hf_vsplat_f32(c->inv_a);
    const HVX_Vector v_inva_f16 = Q6_Vh_vsplat_R((int32_t)hf_f32_to_f16_scalar(c->inv_a));
    const uint32_t n_vec = c->kt * 16u;

    for (uint32_t pi = ith; pi < c->bp; pi += nth) {
        const uint32_t pt  = c->p0 + pi;
        const uint32_t oh  = pt / c->n_wt;
        const uint32_t owt = pt - oh * c->n_wt;
        const uint32_t ox0 = owt * 32u;
        HVX_Vector *out_v  = (HVX_Vector *)(c->vtcm_x + (size_t)pi * c->kt * 1024u);

        HVX_Vector v_even = zero;
        uint32_t parity = 0u;
        uint32_t written = 0u;

        if (c->KH == 1u && c->KW == 1u && c->pad == 0u) {
            for (uint32_t ic = 0u; ic < c->Cin; ++ic) {
                HVX_Vector vx = hf_conv_load_32px_f16(c, ic, (int32_t)oh, ox0, 0, v_inva_f32, v_inva_f16);
                if (parity == 0u) {
                    v_even = vx;
                    parity = 1u;
                } else {
                    *out_v++ = Q6_V_lo_W(Q6_W_vshuff_VVR(vx, v_even, -2));
                    ++written;
                    parity = 0u;
                }
            }
        } else {
            for (uint32_t ic = 0u; ic < c->Cin; ++ic) {
                for (uint32_t ky = 0u; ky < c->KH; ++ky) {
                    const int32_t iy = (int32_t)(oh + ky) - (int32_t)c->pad;
                    for (uint32_t kx = 0u; kx < c->KW; ++kx) {
                        const int32_t dx = (int32_t)kx - (int32_t)c->pad;
                        HVX_Vector vx = hf_conv_load_32px_f16(c, ic, iy, ox0, dx, v_inva_f32, v_inva_f16);
                        if (parity == 0u) {
                            v_even = vx;
                            parity = 1u;
                        } else {
                            *out_v++ = Q6_V_lo_W(Q6_W_vshuff_VVR(vx, v_even, -2));
                            ++written;
                            parity = 0u;
                        }
                    }
                }
            }
        }
        if (parity) {
            *out_v++ = Q6_V_lo_W(Q6_W_vshuff_VVR(zero, v_even, -2));
            ++written;
        }
        for (uint32_t i = written; i < n_vec; ++i) *out_v++ = zero;
    }
}

static void hf_hmx_conv_run(void *arg) {
    const hf_conv_ctx_t *c = (const hf_conv_ctx_t *)arg;
    const uint32_t rs_clr = 2u, z = 0u;
    const uint32_t total = c->bn * c->bp;
    asm volatile("bias = mxmem2(%0)\n" :: "r"(c->vtcm_s) : "memory");

    if (c->use_swap && total >= 2u) {
        asm volatile("mxclracc.hf\n" ::: "memory");
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("mxclracc.hf\n" ::: "memory");
        {
            const __fp16 *ap = c->vtcm_w, *bp_p = c->vtcm_x;
            uint32_t rem = c->kt;
            while (rem > 0u) {
                uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp_p, 2048u, rem);
                uint32_t rng = 2048u * ch - 1u;
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(rng), "r"(ap), "r"(bp_p) : "memory");
                ap += (size_t)ch * 1024u; bp_p += (size_t)ch * 1024u; rem -= ch;
            }
            asm volatile("mxswapacc.hf\n" ::: "memory");
        }
        __fp16 *prev_out = c->vtcm_y;
        for (uint32_t t = 1u; t < total; ++t) {
            const uint32_t bi = t / c->bp, pi = t % c->bp;
            const __fp16 *ap   = c->vtcm_w + (size_t)bi * c->kt * 1024u;
            const __fp16 *bp_p = c->vtcm_x + (size_t)pi * c->kt * 1024u;
            __fp16 *out_t      = c->vtcm_y + (size_t)t * 1024u;
            uint32_t rem = c->kt;
            while (rem > 0u) {
                uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp_p, 2048u, rem);
                uint32_t rng = 2048u * ch - 1u;
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(rng), "r"(ap), "r"(bp_p) : "memory");
                ap += (size_t)ch * 1024u; bp_p += (size_t)ch * 1024u; rem -= ch;
            }
            asm volatile("mxswapacc.hf\n" ::: "memory");
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
            asm volatile("mxswapacc.hf\n" ::: "memory");
            prev_out = out_t;
        }
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
        return;
    }

    asm volatile("mxclracc.hf\n" ::: "memory");
    for (uint32_t bi = 0u; bi < c->bn; ++bi) {
        const __fp16 *a_row = c->vtcm_w + (size_t)bi * c->kt * 1024u;
        for (uint32_t pi = 0u; pi < c->bp; ++pi) {
            const __fp16 *ap = a_row, *bp_p = c->vtcm_x + (size_t)pi * c->kt * 1024u;
            __fp16 *out_t = c->vtcm_y + ((size_t)bi * c->bp + pi) * 1024u;
            uint32_t rem = c->kt;
            while (rem > 0u) {
                uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp_p, 2048u, rem);
                uint32_t rng = 2048u * ch - 1u;
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(rng), "r"(ap), "r"(bp_p) : "memory");
                ap += (size_t)ch * 1024u; bp_p += (size_t)ch * 1024u; rem -= ch;
            }
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(out_t), "r"(z) : "memory");
        }
    }
}

static void hf_hvx_conv_unpack_y(uint32_t ith, uint32_t nth, void *arg) {
    const hf_conv_ctx_t *c = (const hf_conv_ctx_t *)arg;
    const HVX_Vector v_os = hf_vsplat_f32(c->out_scale);
    const size_t HW = (size_t)c->H * c->W;
    const uint32_t tot = c->bn * c->bp;

    for (uint32_t t = ith; t < tot; t += nth) {
        const uint32_t bi  = t / c->bp;
        const uint32_t pi  = t % c->bp;
        const uint32_t pt  = c->p0 + pi;
        const uint32_t oh  = pt / c->n_wt;
        const uint32_t ox0 = (pt - oh * c->n_wt) * 32u;
        const uint32_t valid_px = (ox0 + 32u <= c->W) ? 32u : (c->W - ox0);
        const size_t pix_off = (size_t)oh * c->W + ox0;
        const uint32_t oc_base = (c->n0 + bi) * 32u;
        const HVX_Vector *tile = (const HVX_Vector *)(c->vtcm_y + (size_t)t * 1024u);

        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t oc0 = oc_base + 2u * r;
            const uint32_t oc1 = oc0 + 1u;
            if (oc0 >= c->Cout) break;
            HVX_VectorPair fp = hf_hmx_f16_to_f32pair(tile[r]);
            HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp), v_os);
            HVX_Vector y1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), v_os);
            if (c->bias_f32) {
                y0 = Q6_Vsf_vadd_VsfVsf(y0, hf_vsplat_f32(c->bias_f32[oc0]));
                if (oc1 < c->Cout) y1 = Q6_Vsf_vadd_VsfVsf(y1, hf_vsplat_f32(c->bias_f32[oc1]));
            }
            if (c->c_f32) {
                float *d0 = (float *)c->out_ptr + (size_t)oc0 * HW + pix_off;
                if (c->res_add) {
                    const float *r0 = (const float *)c->res_ptr + (size_t)oc0 * HW + pix_off;
                    y0 = Q6_Vsf_vadd_VsfVsf(y0, hf_load_u_bounded(r0, (size_t)valid_px * sizeof(float), c->res_ptr, c->res_end));
                }
                if (valid_px == 32u) {
                    hf_store_u(d0, y0);
                } else {
                    float tmp[32] __attribute__((aligned(128)));
                    *(HVX_Vector *)tmp = y0;
                    memcpy(d0, tmp, valid_px * sizeof(float));
                }
                if (oc1 < c->Cout) {
                    float *d1 = (float *)c->out_ptr + (size_t)oc1 * HW + pix_off;
                    if (c->res_add) {
                        const float *r1 = (const float *)c->res_ptr + (size_t)oc1 * HW + pix_off;
                        y1 = Q6_Vsf_vadd_VsfVsf(y1, hf_load_u_bounded(r1, (size_t)valid_px * sizeof(float), c->res_ptr, c->res_end));
                    }
                    if (valid_px == 32u) {
                        hf_store_u(d1, y1);
                    } else {
                        float tmp[32] __attribute__((aligned(128)));
                        *(HVX_Vector *)tmp = y1;
                        memcpy(d1, tmp, valid_px * sizeof(float));
                    }
                }
            } else {
                __fp16 *d0 = (__fp16 *)c->out_ptr + (size_t)oc0 * HW + pix_off;
                if (c->res_add) {
                    const __fp16 *r0 = (const __fp16 *)c->res_ptr + (size_t)oc0 * HW + pix_off;
                    HVX_Vector rv0 = Q6_V_lo_W(hf_vae_seq_f16_to_f32pair(
                        hf_load_u_bounded(r0, (size_t)valid_px * sizeof(uint16_t), c->res_ptr, c->res_end)));
                    y0 = Q6_Vsf_vadd_VsfVsf(y0, rv0);
                }
                HVX_Vector h0 = hf_vae_f32_to_seq_f16(y0, Q6_V_vzero());
                if (valid_px == 32u) {
                    hf_vae_store_64b(d0, h0);
                } else {
                    uint16_t tmp[64] __attribute__((aligned(128)));
                    *(HVX_Vector *)tmp = h0;
                    memcpy(d0, tmp, valid_px * sizeof(uint16_t));
                }
                if (oc1 < c->Cout) {
                    __fp16 *d1 = (__fp16 *)c->out_ptr + (size_t)oc1 * HW + pix_off;
                    if (c->res_add) {
                        const __fp16 *r1 = (const __fp16 *)c->res_ptr + (size_t)oc1 * HW + pix_off;
                        HVX_Vector rv1 = Q6_V_lo_W(hf_vae_seq_f16_to_f32pair(
                            hf_load_u_bounded(r1, (size_t)valid_px * sizeof(uint16_t), c->res_ptr, c->res_end)));
                        y1 = Q6_Vsf_vadd_VsfVsf(y1, rv1);
                    }
                    HVX_Vector h1 = hf_vae_f32_to_seq_f16(y1, Q6_V_vzero());
                    if (valid_px == 32u) {
                        hf_vae_store_64b(d1, h1);
                    } else {
                        uint16_t tmp[64] __attribute__((aligned(128)));
                        *(HVX_Vector *)tmp = h1;
                        memcpy(d1, tmp, valid_px * sizeof(uint16_t));
                    }
                }
            }
        }
    }
}

typedef struct {
    uint8_t       *dst;
    const uint8_t *src;
    size_t         n_bytes;
} hf_memcpy_ctx_t;

static void hf_hvx_memcpy_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_memcpy_ctx_t *m = (const hf_memcpy_ctx_t *)arg;
    const uint8_t *src_end = m->src + m->n_bytes;
    const size_t nv = m->n_bytes >> 7;
    for (size_t v = ith; v < nv; v += nth) {
        hf_store_u(m->dst + (v << 7), hf_load_u_bounded(m->src + (v << 7), 128u, m->src, src_end));
    }
    if (ith == 0u) {
        const size_t done = nv << 7;
        if (done < m->n_bytes) memcpy(m->dst + done, m->src + done, m->n_bytes - done);
    }
}

static int hf_op_vae_conv2d_fp16(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    const uint32_t H = d->m, Cout = d->n, Cin = d->k;
    const uint32_t W = d->param[0], KH = d->param[1], KW = d->param[2], pad = d->param[3];
    const uint32_t up2x = d->group_size;
    if (!H || !W || !Cout || !Cin || !KH || !KW || !d->va_a || !d->va_b || !d->va_c) return -67;
    if (up2x == 2u && ((H & 1u) != 0u || (W & 1u) != 0u)) return -67;

    const bool a_f32   = (d->flags & HF_FLAG_A_IS_F32) != 0u;
    const bool c_f32   = (d->flags & HF_FLAG_C_IS_F32) != 0u;
    const bool res_add = (d->flags & HF_FLAG_EXT_RESIDUAL_ADD) != 0u;
    const bool in_place = (d->va_a == d->va_c);
    if (in_place && !d->va_b2) return -671;

    const uint32_t Hin = (up2x == 2u) ? (H / 2u) : H;
    const uint32_t Win = (up2x == 2u) ? (W / 2u) : W;
    const uint32_t K   = Cin * KH * KW;
    const uint32_t kt  = (K + 31u) / 32u;
    const uint32_t nt  = (Cout + 31u) / 32u;
    const uint32_t n_wt = (W + 31u) / 32u;
    const uint32_t n_pt = H * n_wt;

    const size_t avail = (env->vtcm_size > 131072u) ? (env->vtcm_size - 65536u) : 0u;
    const size_t row_b = (size_t)kt * 2048u;
    uint32_t bn = HF_MIN(nt, 8u);
    uint32_t bp = 1u;
    for (;;) {
        const size_t sz_w = HF_ALIGN_UP((size_t)bn * row_b, 2048u);
        if (sz_w < avail) {
            const size_t rem = avail - sz_w;
            const size_t per_p = row_b + (size_t)bn * 2048u;
            bp = (uint32_t)(rem / per_p);
            if (bp >= HF_MIN(n_pt, 4u)) break;
        }
        if (bn <= 1u) {
            const size_t sz_w1 = HF_ALIGN_UP(row_b, 2048u);
            if (sz_w1 >= avail) return -672;
            bp = (uint32_t)((avail - sz_w1) / (row_b + 2048u));
            break;
        }
        bn--;
    }
    if (bp < 1u) return -673;
    if (bp > n_pt) bp = n_pt;
    if (bp > 64u)  bp = 64u;

    uint8_t *vtcm = env->vtcm_base;
    hf_hmx_init_scale_f16_uniform(vtcm, 0x3C00u);
    uint8_t *p = vtcm + 4096u;
    const size_t sz_w = HF_ALIGN_UP((size_t)bn * row_b, 2048u);
    const size_t sz_x = HF_ALIGN_UP((size_t)bp * row_b, 2048u);
    const size_t sz_y = HF_ALIGN_UP((size_t)bn * bp * 2048u, 2048u);
    __fp16 *vw = (__fp16 *)p; p += sz_w;
    __fp16 *vx = (__fp16 *)p; p += sz_x;
    __fp16 *vy = (__fp16 *)p; p += sz_y;
    if ((size_t)(p - vtcm) > env->vtcm_size) return -674;

    hf_conv_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.in_ptr   = (const uint8_t *)(uintptr_t)d->va_a;
    ctx.in_end   = ctx.in_ptr + (size_t)Cin * Hin * Win * (a_f32 ? 4u : 2u);
    ctx.w_f32    = (const float *)(uintptr_t)d->va_b;
    ctx.w_end    = (const uint8_t *)ctx.w_f32 + (size_t)Cout * K * sizeof(float);
    ctx.bias_f32 = d->va_scale ? (const float *)(uintptr_t)d->va_scale : NULL;
    ctx.out_ptr  = (uint8_t *)(uintptr_t)(in_place ? d->va_b2 : d->va_c);
    ctx.res_ptr  = (const uint8_t *)(uintptr_t)d->va_c;
    ctx.res_end  = ctx.res_ptr + (size_t)Cout * H * W * (c_f32 ? 4u : 2u);
    ctx.vtcm_s   = vtcm;
    ctx.vtcm_w   = vw;
    ctx.vtcm_x   = vx;
    ctx.vtcm_y   = vy;
    ctx.H = H; ctx.W = W; ctx.Hin = Hin; ctx.Win = Win;
    ctx.Cout = Cout; ctx.Cin = Cin; ctx.KH = KH; ctx.KW = KW; ctx.pad = pad; ctx.up2x = up2x;
    ctx.K = K; ctx.kt = kt; ctx.nt = nt; ctx.n_wt = n_wt; ctx.n_pt = n_pt;
    ctx.a_f32   = a_f32;
    ctx.c_f32   = c_f32;
    ctx.res_add = res_add;
    ctx.use_swap = (d->flags & HF_FLAG_USE_SWAPACC) != 0u;

    for (uint32_t i = 0u; i < HF_VAE_MAX_W; ++i) hf_vae_wmax[i] = 0.0f;
    env->run_hvx(env, hf_hvx_conv_amax_a, &ctx);
    float amax_a = 0.0f;
    for (uint32_t i = 0u; i < env->n_hvx; ++i) if (hf_vae_wmax[i] > amax_a) amax_a = hf_vae_wmax[i];

    for (uint32_t i = 0u; i < HF_VAE_MAX_W; ++i) hf_vae_wmax[i] = 0.0f;
    env->run_hvx(env, hf_hvx_conv_amax_w, &ctx);
    float amax_w = 0.0f;
    for (uint32_t i = 0u; i < env->n_hvx; ++i) if (hf_vae_wmax[i] > amax_w) amax_w = hf_vae_wmax[i];

    const float a_scale = (amax_a > 4.0f) ? (amax_a * 0.25f) : 1.0f;
    const float w_scale = (amax_w > 1.0f) ? amax_w : 1.0f;
    ctx.inv_a     = 1.0f / a_scale;
    ctx.inv_w     = 1.0f / w_scale;
    ctx.out_scale = a_scale * w_scale;

    for (uint32_t n0 = 0u; n0 < nt; n0 += bn) {
        ctx.n0 = n0;
        ctx.bn = HF_MIN(bn, nt - n0);
        env->run_hvx(env, hf_hvx_conv_pack_w, &ctx);
        for (uint32_t p0 = 0u; p0 < n_pt; p0 += bp) {
            ctx.p0 = p0;
            ctx.bp = HF_MIN(bp, n_pt - p0);
            env->run_hvx(env, hf_hvx_conv_pack_x, &ctx);
            env->run_hmx(env, hf_hmx_conv_run, &ctx);
            env->run_hvx(env, hf_hvx_conv_unpack_y, &ctx);
        }
    }

    if (in_place) {
        hf_memcpy_ctx_t mc = {
            .dst     = (uint8_t *)(uintptr_t)d->va_c,
            .src     = (const uint8_t *)(uintptr_t)d->va_b2,
            .n_bytes = (size_t)Cout * H * W * (c_f32 ? 4u : 2u),
        };
        env->run_hvx(env, hf_hvx_memcpy_worker, &mc);
    }

    if (st) {
        st->route_taken = HF_ROUTE_VAE_DSP;
        st->feat_used   = HF_FEAT_HMX_FP16 | (ctx.use_swap ? HF_FEAT_HMX_SWAPACC : 0u);
        st->ops_done    = 2ULL * Cout * Cin * KH * KW * H * W;
        st->extra[0]    = bn * 32u;
        st->extra[1]    = bp * 32u;
    }
    return 0;
}

#endif
