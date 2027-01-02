#ifndef HF_KERNELS_FRONT_B_H
#define HF_KERNELS_FRONT_B_H

#include "hf_hetero_abi.h"
#include "hf_hw_primitives.h"
#include "hf_kernels_front_a.h"
#include "hf_ffn_fused_v3.h"

static float hf_ffn_wmax[HF_MAX_W] __attribute__((aligned(128)));

typedef struct {
    const float *u1;
    const float *u3;
    float       *out;
    size_t       n_vecs;
} hf_swiglu_ctx_t;

static void hf_hvx_swiglu_worker(uint32_t ith, uint32_t nth, void *arg) {
    hf_swiglu_ctx_t *s = (hf_swiglu_ctx_t *)arg;
    for (size_t v = ith; v < s->n_vecs; v += nth) {
        size_t off = v * 32u;
        HVX_Vector a = hf_load_u(s->u1 + off);
        HVX_Vector b = hf_load_u(s->u3 + off);
        HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(hf_hvx_silu_f32(a), b);
        hf_store_u(s->out + off, y);
    }
}

static int hf_op_swiglu_f32(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    const uint32_t cols = d->n ? d->n : d->h_mid;
    size_t total_el = (size_t)d->m * (size_t)cols;
    if (!total_el || (total_el % 32u) != 0u) return -22;
    hf_swiglu_ctx_t ctx = {
        .u1 = (const float *)(uintptr_t)d->va_a,
        .u3 = (const float *)(uintptr_t)d->va_b,
        .out = (float *)(uintptr_t)d->va_c,
        .n_vecs = total_el / 32u,
    };
    const uint32_t iters = d->iters ? d->iters : 1u;
    for (uint32_t it = 0; it < iters; ++it) {
        env->run_hvx(env, hf_hvx_swiglu_worker, &ctx);
    }
    if (st) {
        st->route_taken = HF_ROUTE_HVX_SWIGLU_F32;
        st->feat_used   = 0u;
        st->ops_done    = (uint64_t)total_el * 8ULL * iters;
        st->bytes_moved = (uint64_t)total_el * 12ULL * iters;
    }
    return 0;
}

typedef struct {
    hf_env_t      *env;
    const float   *a_f32;
    const uint8_t *w1_f8;
    const uint8_t *w3_f8;
    const uint8_t *w2_f8;
    const float   *sw1;
    const float   *sw3;
    const float   *sw2;
    const float   *inv_fold2;
    float         *c_f32;

    uint8_t       *vtcm_s1;
    uint8_t       *vtcm_s3;
    uint8_t       *vtcm_s2;
    uint8_t       *vtcm_mid;
    uint8_t       *vtcm_a;
    uint8_t       *vtcm_w1_c;
    uint8_t       *vtcm_w3_c;
    uint8_t       *vtcm_u1_c;
    uint8_t       *vtcm_u3_c;
    uint8_t       *vtcm_w2_c;
    uint8_t       *vtcm_o_c;

    uint32_t       M, K, H, N;
    uint32_t       mt, kt, ht, nt;
    uint32_t       m0, bm;
    uint32_t       h0, bh;
    uint32_t       n0, bn2;

    float          sa_strip;
    float          inv_sa_strip;
    float          s_u1;
    float          s_u3;
    float          sh;
    float          inv_sh;
    float          out_post_scale;

    bool           use_f8_mid;
    bool           use_swap;
    bool           has_fold2;
    bool           use_dma;
} hf_ffn_ctx_t;

static void hf_hvx_ffn_strip_amax(uint32_t ith, uint32_t nth, void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    const uint32_t r0 = s->m0 * 32u;
    const uint32_t r1 = HF_MIN(s->M, r0 + s->bm * 32u);
    const HVX_Vector v_amask = Q6_V_vsplat_R(0x7FFFFFFFu);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t r = r0 + ith; r < r1; r += nth) {
        const float *rp = s->a_f32 + (size_t)r * s->K;
        for (uint32_t k = 0; k < s->K; k += 32u) {
            HVX_Vector v = Q6_V_vand_VV(hf_load_u(rp + k), v_amask);
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, v);
        }
    }
    hf_ffn_wmax[ith] = hf_hvx_hmax_f32(vmax);
}

static void hf_hvx_ffn_pack_a(uint32_t ith, uint32_t nth, void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    const HVX_Vector v_inv = hf_vsplat_f32(s->inv_sa_strip);
    const uint32_t tot = s->bm * 16u;
    for (uint32_t g = ith; g < tot; g += nth) {
        const uint32_t bi = g >> 4, r = g & 15u;
        const uint32_t re = (s->m0 + bi) * 32u + 2u * r, ro = re + 1u;
        const float *p0 = (re < s->M) ? (s->a_f32 + (size_t)re * s->K) : NULL;
        const float *p1 = (ro < s->M) ? (s->a_f32 + (size_t)ro * s->K) : NULL;
        for (uint32_t k = 0; k < s->kt; ++k) {
            HVX_Vector f0 = p0 ? Q6_Vsf_vmpy_VsfVsf(hf_load_u(p0 + k * 32u), v_inv) : Q6_V_vzero();
            HVX_Vector f1 = p1 ? Q6_Vsf_vmpy_VsfVsf(hf_load_u(p1 + k * 32u), v_inv) : Q6_V_vzero();
            HVX_Vector hmx_hf = hf_f32pair_to_hmx_f16(f0, f1);
            HVX_Vector *tile = (HVX_Vector *)(s->vtcm_a + ((size_t)bi * s->kt + k) * 2048u);
            tile[r] = hf_f16_to_fp8_even(hmx_hf);
        }
    }
}

static void hf_hvx_ffn_build_s13(uint32_t ith, uint32_t nth, void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    const float m1 = s->sa_strip * 65536.0f / s->s_u1;
    const float m3 = s->sa_strip * 65536.0f / s->s_u3;
    for (uint32_t h = ith; h < s->ht; h += nth) {
        uint32_t hb = h * 32u;
        uint32_t nv = (hb + 32u <= s->H) ? 32u : (s->H > hb ? (s->H - hb) : 0u);
        hf_hmx_init_scale_f16_percol(s->vtcm_s1 + (size_t)h * 256u, s->sw1 + hb, nv, m1);
        hf_hmx_init_scale_f16_percol(s->vtcm_s3 + (size_t)h * 256u, s->sw3 + hb, nv, m3);
    }
}

static void hf_hvx_ffn_build_s2(uint32_t ith, uint32_t nth, void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    const float m2 = s->sh * 65536.0f / s->out_post_scale;
    for (uint32_t n = ith; n < s->nt; n += nth) {
        uint32_t nb = n * 32u;
        uint32_t nv = (nb + 32u <= s->N) ? 32u : (s->N > nb ? (s->N - nb) : 0u);
        hf_hmx_init_scale_f16_percol(s->vtcm_s2 + (size_t)n * 256u, s->sw2 + nb, nv, m2);
    }
}

static void hf_dma_ffn_w13(uint32_t ith, uint32_t nth, void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    const size_t off   = (size_t)s->h0 * s->kt * 1024u;
    const size_t total = (size_t)s->bh * s->kt * 1024u;
    hf_copy_b_1d(s->env, ith, nth, s->vtcm_w1_c, s->w1_f8 + off, total, true, true);
    hf_copy_b_1d(s->env, ith, nth, s->vtcm_w3_c, s->w3_f8 + off, total, true, true);
}

static void hf_hvx_load_ffn_w13_sync(uint32_t ith, uint32_t nth, void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    const size_t off   = (size_t)s->h0 * s->kt * 1024u;
    const size_t total = (size_t)s->bh * s->kt * 1024u;
    hf_copy_b_1d(s->env, ith, nth, s->vtcm_w1_c, s->w1_f8 + off, total, s->use_dma, false);
    hf_copy_b_1d(s->env, ith, nth, s->vtcm_w3_c, s->w3_f8 + off, total, s->use_dma, false);
}

static void hf_dma_ffn_w2(uint32_t ith, uint32_t nth, void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    const size_t off   = (size_t)s->n0 * s->ht * 1024u;
    const size_t total = (size_t)s->bn2 * s->ht * 1024u;
    hf_copy_b_1d(s->env, ith, nth, s->vtcm_w2_c, s->w2_f8 + off, total, true, true);
}

static void hf_hvx_load_ffn_w2_sync(uint32_t ith, uint32_t nth, void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    const size_t off   = (size_t)s->n0 * s->ht * 1024u;
    const size_t total = (size_t)s->bn2 * s->ht * 1024u;
    hf_copy_b_1d(s->env, ith, nth, s->vtcm_w2_c, s->w2_f8 + off, total, s->use_dma, false);
}

static inline void hf_hmx_fp8_block_core(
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
        for (uint32_t t = 1u; t < total; ++t) {
            const uint32_t i = t / bn, j = t % bn;
            const uint8_t *ap = vtcm_a + (size_t)i * kt * 2048u;
            const uint8_t *bp = vtcm_w + (size_t)j * kt * 1024u;
            uint8_t *out_t = vtcm_out + (size_t)t * 2048u;
            const uint8_t *sc_t = vtcm_s_base + (size_t)j * 256u;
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
#if (__HEXAGON_ARCH__ >= 81)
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
            prev_out = out_t;
            prev_s = sc_t;
        }
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("bias = mxmem2(%0)\n" :: "r"(prev_s) : "memory");
#if (__HEXAGON_ARCH__ >= 81)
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
        return;
    }

    asm volatile("mxclracc.hf\n" ::: "memory");
    for (uint32_t j = 0; j < bn; ++j) {
        asm volatile("bias = mxmem2(%0)\n" :: "r"(vtcm_s_base + (size_t)j * 256u) : "memory");
        const uint8_t *b_col = vtcm_w + (size_t)j * kt * 1024u;
        for (uint32_t i = 0; i < bm; ++i) {
            const uint8_t *ap = vtcm_a + (size_t)i * kt * 2048u;
            const uint8_t *bp = b_col;
            uint8_t *out_t = vtcm_out + ((size_t)i * bn + j) * 2048u;
            uint32_t rem = kt;
            while (rem > 0u) {
                uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp, 1024u, rem);
                uint32_t ra = 2048u * ch - 1u, rb = 1024u * ch - 1u;
                asm volatile("{\n activation.f8 = mxmem(%2, %0):deep\n weight.f8 = mxmem(%3, %1)\n}\n"
                             :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
                ap += (size_t)ch * 2048u; bp += (size_t)ch * 1024u; rem -= ch;
            }
#if (__HEXAGON_ARCH__ >= 81)
            if (emit_f8) {
                asm volatile("cvt.f8 = acc(%0)\n" :: "r"(rs_clr) : "memory");
                asm volatile("mxmem(%0, %1).f8 = cvt\n" :: "r"(out_t), "r"(z) : "memory");
            } else {
                asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
                asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(out_t), "r"(z) : "memory");
            }
#else
            (void)emit_f8;
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(out_t), "r"(z) : "memory");
#endif
        }
    }
}

static void hf_hmx_ffn_phase1_w13(void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    hf_hmx_fp8_block_core(s->vtcm_a, s->vtcm_w1_c, s->vtcm_u1_c,
                          s->vtcm_s1 + (size_t)s->h0 * 256u, s->bm, s->bh, s->kt,
                          s->use_f8_mid, s->use_swap);
    hf_hmx_fp8_block_core(s->vtcm_a, s->vtcm_w3_c, s->vtcm_u3_c,
                          s->vtcm_s3 + (size_t)s->h0 * 256u, s->bm, s->bh, s->kt,
                          s->use_f8_mid, s->use_swap);
}

static void hf_hmx_ffn_phase2_w2(void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    hf_hmx_fp8_block_core(s->vtcm_mid, s->vtcm_w2_c, s->vtcm_o_c,
                          s->vtcm_s2 + (size_t)s->n0 * 256u, s->bm, s->bn2, s->ht,
                          false, s->use_swap);
}

static void hf_hvx_ffn_intile_silu_gate(uint32_t ith, uint32_t nth, void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    const HVX_Vector v_su1   = hf_vsplat_f32(s->s_u1);
    const HVX_Vector v_su3   = hf_vsplat_f32(s->s_u3);
    const HVX_Vector v_invsh = hf_vsplat_f32(s->inv_sh);
    const uint32_t tot = s->bm * s->bh;

    for (uint32_t t = ith; t < tot; t += nth) {
        const uint32_t bi = t / s->bh, bj = t % s->bh;
        const uint32_t h_tile = s->h0 + bj;
        const HVX_Vector *tu1 = (const HVX_Vector *)(s->vtcm_u1_c + (size_t)t * 2048u);
        const HVX_Vector *tu3 = (const HVX_Vector *)(s->vtcm_u3_c + (size_t)t * 2048u);
        HVX_Vector *tmid      = (HVX_Vector *)(s->vtcm_mid + ((size_t)bi * s->ht + h_tile) * 2048u);
        HVX_Vector v_post = s->has_fold2
            ? Q6_Vsf_vmpy_VsfVsf(hf_load_u(s->inv_fold2 + (size_t)h_tile * 32u), v_invsh)
            : v_invsh;

        for (uint32_t r = 0; r < 16u; ++r) {
            HVX_VectorPair p1 = s->use_f8_mid ? hf_fp8_even_to_f32pair(tu1[r]) : hf_hmx_f16_to_f32pair(tu1[r]);
            HVX_VectorPair p3 = s->use_f8_mid ? hf_fp8_even_to_f32pair(tu3[r]) : hf_hmx_f16_to_f32pair(tu3[r]);

            HVX_Vector u1_e = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p1), v_su1);
            HVX_Vector u1_o = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p1), v_su1);
            HVX_Vector u3_e = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p3), v_su3);
            HVX_Vector u3_o = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p3), v_su3);

            HVX_Vector h_e = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_hvx_silu_f32(u1_e), u3_e), v_post);
            HVX_Vector h_o = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_hvx_silu_f32(u1_o), u3_o), v_post);

            HVX_Vector hmx_hf = hf_f32pair_to_hmx_f16(h_e, h_o);
            tmid[r] = hf_f16_to_fp8_even(hmx_hf);
        }
    }
}

static void hf_hvx_ffn_unpack_out(uint32_t ith, uint32_t nth, void *arg) {
    hf_ffn_ctx_t *s = (hf_ffn_ctx_t *)arg;
    const HVX_Vector v_out = hf_vsplat_f32(s->out_post_scale);
    const uint32_t tot = s->bm * s->bn2;
    for (uint32_t t = ith; t < tot; t += nth) {
        const uint32_t bi = t / s->bn2, bj = t % s->bn2;
        const uint32_t mb = (s->m0 + bi) * 32u, nb = (s->n0 + bj) * 32u;
        if (nb >= s->N) continue;
        const HVX_Vector *tile = (const HVX_Vector *)(s->vtcm_o_c + (size_t)t * 2048u);
        for (uint32_t r = 0; r < 16u; ++r) {
            const uint32_t re = mb + 2u * r, ro = re + 1u;
            if (re >= s->M) break;
            HVX_VectorPair fp = hf_hmx_f16_to_f32pair(tile[r]);
            hf_store_u(s->c_f32 + (size_t)re * s->N + nb, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp), v_out));
            if (ro < s->M) hf_store_u(s->c_f32 + (size_t)ro * s->N + nb, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), v_out));
        }
    }
}

static int hf_op_ffn_fp8_cascade(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (!d->m || !d->k || !d->h_mid || !d->n) return -31;
    if ((d->k % 32u) || (d->h_mid % 32u) || (d->n % 32u)) return -32;

    const uint32_t mt = (d->m + 31u) / 32u;
    const uint32_t kt = d->k / 32u;
    const uint32_t ht = d->h_mid / 32u;
    const uint32_t nt = d->n / 32u;

    const bool use_db   = ((d->flags & HF_FLAG_USE_DMA_B) != 0) && (env->n_dma > 0) && (env->dma_start != NULL);
    const bool use_pipe = use_db && (env->hmx_start != NULL) && (env->hmx_wait != NULL);
    const bool use_swap = (d->flags & HF_FLAG_USE_SWAPACC) != 0;
    const bool has_fold2 = ((d->flags & HF_FLAG_FFN_HAS_FOLD2) != 0) && (d->va_fold2 != 0);
#if (__HEXAGON_ARCH__ >= 81)
    const bool use_f8_mid = ((d->flags & HF_FLAG_FFN_FORCE_F16_MID) == 0);
#else
    const bool use_f8_mid = false;
#endif

    const size_t avail = (env->vtcm_size > 196608u) ? (env->vtcm_size - 131072u) : 0u;
    const size_t sz_s1 = HF_ALIGN_UP((size_t)ht * 256u, 2048u);
    const size_t sz_s3 = HF_ALIGN_UP((size_t)ht * 256u, 2048u);
    const size_t sz_s2 = HF_ALIGN_UP((size_t)nt * 256u, 2048u);
    const size_t sz_scales = 4096u + sz_s1 + sz_s3 + sz_s2;
    if (sz_scales >= avail) return -33;
    const size_t body_avail = avail - sz_scales;

    uint32_t bm = HF_MIN(mt, 6u);
    uint32_t bh = 1u, bn2 = 1u;
    for (;;) {
        size_t sz_mid = HF_ALIGN_UP((size_t)bm * ht * 2048u, 2048u);
        size_t sz_a   = HF_ALIGN_UP((size_t)bm * kt * 2048u, 2048u);
        if (sz_mid + sz_a < body_avail) {
            size_t rem_p1 = body_avail - sz_mid - sz_a;
            size_t per_bh = (use_db ? 2u : 1u) * (2u * (size_t)kt * 1024u) +
                            (use_pipe ? 2u : 1u) * (2u * (size_t)bm * 2048u);
            bh = (uint32_t)(rem_p1 / per_bh);

            size_t rem_p2 = body_avail - sz_mid;
            size_t per_bn2 = (use_db ? 2u : 1u) * ((size_t)ht * 1024u) +
                             (use_pipe ? 2u : 1u) * ((size_t)bm * 2048u);
            bn2 = (uint32_t)(rem_p2 / per_bn2);

            if (bh >= HF_MIN(ht, 4u) && bn2 >= HF_MIN(nt, 4u)) break;
            if (bm <= 2u && bh >= HF_MIN(ht, 2u) && bn2 >= HF_MIN(nt, 2u)) break;
        }
        if (bm <= 1u) break;
        bm--;
    }
    if (bh < 1u || bn2 < 1u) return -34;
    if (bh > ht) bh = ht;
    if (bn2 > nt) bn2 = nt;

    float s_u1 = 1.0f, s_u3 = 1.0f, sh = 1.0f, out_sc = 1.0f;
    if (d->param[0]) memcpy(&s_u1, &d->param[0], 4);
    if (d->param[1]) memcpy(&s_u3, &d->param[1], 4);
    if (d->param[2]) memcpy(&sh, &d->param[2], 4);
    if (d->param[3]) memcpy(&out_sc, &d->param[3], 4);
    if (s_u1 < 1e-8f) s_u1 = 1e-8f;
    if (s_u3 < 1e-8f) s_u3 = 1e-8f;
    if (sh < 1e-8f) sh = 1e-8f;

    uint8_t *vtcm = env->vtcm_base;
    uint8_t *vs1  = vtcm + 4096u;
    uint8_t *vs3  = vs1 + sz_s1;
    uint8_t *vs2  = vs3 + sz_s3;
    uint8_t *vmid = vs2 + sz_s2;
    const size_t sz_mid = HF_ALIGN_UP((size_t)bm * ht * 2048u, 2048u);
    uint8_t *arena = vmid + sz_mid;

    const size_t sz_a   = HF_ALIGN_UP((size_t)bm * kt * 2048u, 2048u);
    const size_t sz_w1  = HF_ALIGN_UP((size_t)bh * kt * 1024u, 2048u);
    const size_t sz_u1  = HF_ALIGN_UP((size_t)bm * bh * 2048u, 2048u);
    uint8_t *p1 = arena;
    uint8_t *va = p1; p1 += sz_a;
    uint8_t *vw1_0 = p1; p1 += sz_w1;
    uint8_t *vw3_0 = p1; p1 += sz_w1;
    uint8_t *vw1_1 = use_db ? p1 : vw1_0; if (use_db) p1 += sz_w1;
    uint8_t *vw3_1 = use_db ? p1 : vw3_0; if (use_db) p1 += sz_w1;
    uint8_t *vu1_0 = p1; p1 += sz_u1;
    uint8_t *vu3_0 = p1; p1 += sz_u1;
    uint8_t *vu1_1 = use_pipe ? p1 : vu1_0; if (use_pipe) p1 += sz_u1;
    uint8_t *vu3_1 = use_pipe ? p1 : vu3_0; if (use_pipe) p1 += sz_u1;
    if ((size_t)(p1 - vtcm) > env->vtcm_size) return -35;

    const size_t sz_w2 = HF_ALIGN_UP((size_t)bn2 * ht * 1024u, 2048u);
    const size_t sz_o  = HF_ALIGN_UP((size_t)bm * bn2 * 2048u, 2048u);
    uint8_t *p2 = arena;
    uint8_t *vw2_0 = p2; p2 += sz_w2;
    uint8_t *vw2_1 = use_db ? p2 : vw2_0; if (use_db) p2 += sz_w2;
    uint8_t *vo_0  = p2; p2 += sz_o;
    uint8_t *vo_1  = use_pipe ? p2 : vo_0; if (use_pipe) p2 += sz_o;
    if ((size_t)(p2 - vtcm) > env->vtcm_size) return -36;

    hf_ffn_ctx_t s = {
        .env = env,
        .a_f32 = (const float *)(uintptr_t)d->va_a,
        .w1_f8 = (const uint8_t *)(uintptr_t)d->va_b,
        .w3_f8 = (const uint8_t *)(uintptr_t)d->va_b3,
        .w2_f8 = (const uint8_t *)(uintptr_t)d->va_b2,
        .sw1 = (const float *)(uintptr_t)d->va_scale,
        .sw3 = (const float *)(uintptr_t)d->va_scale3,
        .sw2 = (const float *)(uintptr_t)d->va_scale2,
        .inv_fold2 = has_fold2 ? (const float *)(uintptr_t)d->va_fold2 : NULL,
        .c_f32 = (float *)(uintptr_t)d->va_c,
        .vtcm_s1 = vs1, .vtcm_s3 = vs3, .vtcm_s2 = vs2,
        .vtcm_mid = vmid, .vtcm_a = va,
        .vtcm_w1_c = vw1_0, .vtcm_w3_c = vw3_0, .vtcm_u1_c = vu1_0, .vtcm_u3_c = vu3_0,
        .vtcm_w2_c = vw2_0, .vtcm_o_c = vo_0,
        .M = d->m, .K = d->k, .H = d->h_mid, .N = d->n,
        .mt = mt, .kt = kt, .ht = ht, .nt = nt,
        .m0 = 0, .bm = bm, .h0 = 0, .bh = bh, .n0 = 0, .bn2 = bn2,
        .sa_strip = 1.0f, .inv_sa_strip = 1.0f,
        .s_u1 = s_u1, .s_u3 = s_u3, .sh = sh, .inv_sh = 1.0f / sh, .out_post_scale = out_sc,
        .use_f8_mid = use_f8_mid, .use_swap = use_swap, .has_fold2 = has_fold2, .use_dma = use_db,
    };

    env->run_hvx(env, hf_hvx_ffn_build_s2, &s);

    const uint32_t iters = d->iters ? d->iters : 1u;
    for (uint32_t it = 0; it < iters; ++it) {
        for (uint32_t m0 = 0; m0 < mt; m0 += bm) {
            s.m0 = m0; s.bm = HF_MIN(bm, mt - m0);

            if (use_f8_mid) {
                memset(vu1_0, 0, sz_u1); memset(vu3_0, 0, sz_u1);
                if (use_pipe) { memset(vu1_1, 0, sz_u1); memset(vu3_1, 0, sz_u1); }
            }

            if (use_pipe) {
                hf_ffn_ctx_t s_dma = s, s_hmx, s_silu;
                s_dma.h0 = 0; s_dma.bh = HF_MIN(bh, ht);
                s_dma.vtcm_w1_c = vw1_0; s_dma.vtcm_w3_c = vw3_0;

                env->dma_start(env, hf_dma_ffn_w13, &s_dma);
                env->run_hvx(env, hf_hvx_ffn_strip_amax, &s);
                float amax = 1e-8f;
                for (uint32_t w = 0; w < env->n_hvx; ++w) if (hf_ffn_wmax[w] > amax) amax = hf_ffn_wmax[w];
                s.sa_strip = amax * (1.0f / 448.0f);
                s.inv_sa_strip = 448.0f / amax;
                env->run_hvx(env, hf_hvx_ffn_pack_a, &s);
                env->run_hvx(env, hf_hvx_ffn_build_s13, &s);
                env->dma_wait(env);

                uint32_t cb = 0, cu = 0; bool has_prev = false;
                for (uint32_t h0 = 0; h0 < ht; h0 += bh) {
                    uint32_t cur_bh = HF_MIN(bh, ht - h0);
                    bool has_next = (h0 + bh < ht);
                    s_hmx = s; s_hmx.h0 = h0; s_hmx.bh = cur_bh;
                    s_hmx.vtcm_w1_c = cb ? vw1_1 : vw1_0;
                    s_hmx.vtcm_w3_c = cb ? vw3_1 : vw3_0;
                    s_hmx.vtcm_u1_c = cu ? vu1_1 : vu1_0;
                    s_hmx.vtcm_u3_c = cu ? vu3_1 : vu3_0;

                    env->hmx_start(env, hf_hmx_ffn_phase1_w13, &s_hmx);
                    if (has_next) {
                        s_dma = s; s_dma.h0 = h0 + bh; s_dma.bh = HF_MIN(bh, ht - s_dma.h0);
                        s_dma.vtcm_w1_c = cb ? vw1_0 : vw1_1;
                        s_dma.vtcm_w3_c = cb ? vw3_0 : vw3_1;
                        env->dma_start(env, hf_dma_ffn_w13, &s_dma);
                    }
                    if (has_prev) env->run_hvx(env, hf_hvx_ffn_intile_silu_gate, &s_silu);
                    env->hmx_wait(env);
                    if (has_next) env->dma_wait(env);
                    s_silu = s_hmx; has_prev = true; cb ^= 1u; cu ^= 1u;
                }
                if (has_prev) env->run_hvx(env, hf_hvx_ffn_intile_silu_gate, &s_silu);

                s_dma = s; s_dma.n0 = 0; s_dma.bn2 = HF_MIN(bn2, nt); s_dma.vtcm_w2_c = vw2_0;
                env->dma_start(env, hf_dma_ffn_w2, &s_dma);
                env->dma_wait(env);

                cb = 0; uint32_t co = 0; has_prev = false;
                hf_ffn_ctx_t s_unp;
                for (uint32_t n0 = 0; n0 < nt; n0 += bn2) {
                    uint32_t cur_bn = HF_MIN(bn2, nt - n0);
                    bool has_next = (n0 + bn2 < nt);
                    s_hmx = s; s_hmx.n0 = n0; s_hmx.bn2 = cur_bn;
                    s_hmx.vtcm_w2_c = cb ? vw2_1 : vw2_0;
                    s_hmx.vtcm_o_c  = co ? vo_1 : vo_0;
                    env->hmx_start(env, hf_hmx_ffn_phase2_w2, &s_hmx);
                    if (has_next) {
                        s_dma = s; s_dma.n0 = n0 + bn2; s_dma.bn2 = HF_MIN(bn2, nt - s_dma.n0);
                        s_dma.vtcm_w2_c = cb ? vw2_0 : vw2_1;
                        env->dma_start(env, hf_dma_ffn_w2, &s_dma);
                    }
                    if (has_prev) env->run_hvx(env, hf_hvx_ffn_unpack_out, &s_unp);
                    env->hmx_wait(env);
                    if (has_next) env->dma_wait(env);
                    s_unp = s_hmx; has_prev = true; cb ^= 1u; co ^= 1u;
                }
                if (has_prev) env->run_hvx(env, hf_hvx_ffn_unpack_out, &s_unp);
            } else {

                env->run_hvx(env, hf_hvx_ffn_strip_amax, &s);
                float amax = hf_ffn_wmax[0]; if (amax < 1e-8f) amax = 1e-8f;
                s.sa_strip = amax * (1.0f / 448.0f);
                s.inv_sa_strip = 448.0f / amax;
                env->run_hvx(env, hf_hvx_ffn_pack_a, &s);
                env->run_hvx(env, hf_hvx_ffn_build_s13, &s);
                for (uint32_t h0 = 0; h0 < ht; h0 += bh) {
                    s.h0 = h0; s.bh = HF_MIN(bh, ht - h0);
                    s.vtcm_w1_c = vw1_0; s.vtcm_w3_c = vw3_0;
                    s.vtcm_u1_c = vu1_0; s.vtcm_u3_c = vu3_0;
                    env->run_hvx(env, hf_hvx_load_ffn_w13_sync, &s);
                    env->run_hmx(env, hf_hmx_ffn_phase1_w13, &s);
                    env->run_hvx(env, hf_hvx_ffn_intile_silu_gate, &s);
                }
                for (uint32_t n0 = 0; n0 < nt; n0 += bn2) {
                    s.n0 = n0; s.bn2 = HF_MIN(bn2, nt - n0);
                    s.vtcm_w2_c = vw2_0; s.vtcm_o_c = vo_0;
                    env->run_hvx(env, hf_hvx_load_ffn_w2_sync, &s);
                    env->run_hmx(env, hf_hmx_ffn_phase2_w2, &s);
                    env->run_hvx(env, hf_hvx_ffn_unpack_out, &s);
                }
            }
        }
    }

    if (st) {
#if (__HEXAGON_ARCH__ >= 81)
        st->route_taken = use_f8_mid ? HF_ROUTE_V81_FFN_FP8_DIRECT : HF_ROUTE_V81_FFN_F16MID_AB;
        st->feat_used   = HF_FEAT_HMX_FP8_IN | HF_FEAT_HVX_V81_F8_ENC |
                          (use_f8_mid ? HF_FEAT_HMX_FP8_OUT_V81 : 0u) |
                          (use_swap ? HF_FEAT_HMX_SWAPACC : 0u);
#else
        st->route_taken = HF_ROUTE_V79_FFN_FP8_BRIDGE;
        st->feat_used   = HF_FEAT_HMX_FP8_IN | (use_swap ? HF_FEAT_HMX_SWAPACC : 0u);
#endif

        st->ops_done    = 2ULL * d->m * (2ULL * d->h_mid * d->k + (uint64_t)d->n * d->h_mid) * iters;
        st->bytes_moved = (2ULL * ht * kt + (uint64_t)nt * ht) * 1024ULL * iters;
        st->extra[0]    = bm * 32u;
        st->extra[1]    = bh * 32u;
        st->extra[2]    = bn2 * 32u;
    }
    return 0;
}

static int hf_hetero_dispatch(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (d->magic != HF_ABI_MAGIC) return -100;
    switch (d->op_id) {
    case HF_OP_NOP:
        return 0;
    case HF_OP_GEMM_HETERO:
        if (d->weight_fmt == HF_FMT_SAFE_FP16) return hf_run_safe_fp16(env, d, st);
        return hf_run_hmx_int(env, d, st);
    case HF_OP_FFN_FP8_CASCADE:
        return hf_op_ffn_fp8_cascade(env, d, st);
    case HF_OP_SWIGLU_F32:
        return hf_op_swiglu_f32(env, d, st);
    case HF_OP_FFN_GATE_UP_FUSED:
        return hf_op_ffn_gate_up_fused(env, d, st);
    default:
        return -99;
    }
}

#endif
