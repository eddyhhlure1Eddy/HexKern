#ifndef HTR2_KERNELS_U1_U2_V81_H
#define HTR2_KERNELS_U1_U2_V81_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define HTR2_V81_NHVX                8u
#define HTR2_V81_NDMA                2u
#define HTR2_V81_OS_RESERVE          0u
#define HTR2_V81_DMA_CHUNK_KB        128u
#define HTR2_V81_MAX_THREADS         12u
#define HTR2_DIT_DIM_DEFAULT         3840u
#define HTR2_DIT_FFN_MID_DEFAULT     10240u

#ifndef HTR2_SCHED_IDS_DEFINED
#define HTR2_SCHED_IDS_DEFINED
#define HTR2_SCHED_AUTO                 0u
#define HTR2_SCHED_U1_W2_KSPLIT2_BN4    1u
#define HTR2_SCHED_U1_PAIRED_HOLD_BN2   2u
#define HTR2_SCHED_U1_WS1PASS_BN8       3u
#define HTR2_SCHED_U2_PROTOB_KHOT64     4u
#define HTR2_SCHED_U2_PROTOB_KHOT128    5u
#define HTR2_SCHED_U3_FREE128_G16       6u
#define HTR2_SCHED_U3_FREE64_G16        7u
#define HTR2_SCHED_U4_INT4_2X_CM        8u
#define HTR2_SCHED_U5_VTCM_FP8_CASC     9u
#define HTR2_SCHED_U5_VTCM_U8_RG_CASC   10u
#endif

static inline uint32_t htr2_v81_decode_sched_id(const hf_op_desc_t *d) {
    if (!d) return HTR2_SCHED_AUTO;
    if (((d->target_hint >> 24) & 0xFFu) != HTR2_TARGET_HINT_MAGIC) return HTR2_SCHED_AUTO;
    return d->target_hint & 0xFFu;
}

static inline float htr2_v81_rsqrt_pos_f32(float x) {
    uint32_t i = 0u;
    memcpy(&i, &x, 4u);
    i = 0x5F3759DFu - (i >> 1);
    float y = 0.0f;
    memcpy(&y, &i, 4u);
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

static inline uint32_t htr2_v81_round_u8(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 255.0f) return 255u;
    return (uint32_t)(x + 0.5f);
}

typedef struct {
    const void  *y_ptr;
    const void  *x_res_ptr;
    void        *x_out_ptr;
    const float *eff_w;
    uint32_t     M;
    uint32_t     N;
    float        eps;
    float        inv_n;
    bool         y_is_f16;
    bool         x_is_f32;
    bool         gate_res_only;
} htr2_v81_postnorm_ctx_t;

__attribute__((noinline))
static void htr2_hvx_v81_4way_postnorm_res(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_postnorm_ctx_t *s = (const htr2_v81_postnorm_ctx_t *)arg;
    const uint32_t M = s->M;
    const uint32_t N = s->N;
    const uint32_t n_vec4 = N & ~127u;
    const uint32_t y_row_b = s->y_is_f16 ? (N * 2u) : (N * 4u);
    const uint32_t x_row_b = s->x_is_f32 ? (N * 4u) : (N * 2u);

    for (uint32_t r = ith; r < M; r += nth) {
        if (r + nth < M) {
            const uint8_t *yn = (const uint8_t *)s->y_ptr + (size_t)(r + nth) * y_row_b;
            const uint8_t *xn = (const uint8_t *)s->x_res_ptr + (size_t)(r + nth) * x_row_b;
            hf_l2fetch_1d(yn, y_row_b);
            hf_l2fetch_1d(xn, x_row_b);
        }
        const uint16_t *y16 = (const uint16_t *)s->y_ptr + (size_t)r * N;
        const float    *y32 = (const float *)s->y_ptr    + (size_t)r * N;
        const uint16_t *x16 = (const uint16_t *)s->x_res_ptr + (size_t)r * N;
        const float    *x32 = (const float *)s->x_res_ptr    + (size_t)r * N;
        uint16_t       *o16 = (uint16_t *)s->x_out_ptr + (size_t)r * N;
        float          *o32 = (float *)s->x_out_ptr    + (size_t)r * N;

        HVX_Vector v_irms = hf_vsplat_f32(1.0f);
        if (!s->gate_res_only) {
            HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
            HVX_Vector s2 = Q6_V_vzero(), s3 = Q6_V_vzero();
            for (uint32_t c = 0u; c < n_vec4; c += 128u) {
                HVX_Vector v0, v1, v2, v3;
                if (s->y_is_f16) {
                    HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(y16 + c));
                    HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(y16 + c + 64u));
                    v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                    v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                } else {
                    v0 = hf_load_u(y32 + c + 0u);  v1 = hf_load_u(y32 + c + 32u);
                    v2 = hf_load_u(y32 + c + 64u); v3 = hf_load_u(y32 + c + 96u);
                }
                s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(v0, v0));
                s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(v1, v1));
                s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(v2, v2));
                s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vmpy_VsfVsf(v3, v3));
            }
            for (uint32_t c = n_vec4; c < N; c += 32u) {
                HVX_Vector v = s->y_is_f16
                    ? Q6_V_lo_W(hf_seq_f16_to_f32pair(hf_load_u(y16 + c)))
                    : hf_load_u(y32 + c);
                s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(v, v));
            }
            HVX_Vector st = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(s0, s1), Q6_Vsf_vadd_VsfVsf(s2, s3));
            const float mean_sq = hf_hvx_hsum_f32(st) * s->inv_n;
            v_irms = hf_vsplat_f32(htr2_v81_rsqrt_pos_f32(mean_sq + s->eps));
        }

        for (uint32_t c = 0u; c < n_vec4; c += 128u) {
            HVX_Vector v0, v1, v2, v3;
            if (s->y_is_f16) {
                HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(y16 + c));
                HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(y16 + c + 64u));
                v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
            } else {
                v0 = hf_load_u(y32 + c + 0u);  v1 = hf_load_u(y32 + c + 32u);
                v2 = hf_load_u(y32 + c + 64u); v3 = hf_load_u(y32 + c + 96u);
            }
            HVX_Vector w0 = s->eff_w ? hf_load_u(s->eff_w + c + 0u)  : hf_vsplat_f32(1.0f);
            HVX_Vector w1 = s->eff_w ? hf_load_u(s->eff_w + c + 32u) : hf_vsplat_f32(1.0f);
            HVX_Vector w2 = s->eff_w ? hf_load_u(s->eff_w + c + 64u) : hf_vsplat_f32(1.0f);
            HVX_Vector w3 = s->eff_w ? hf_load_u(s->eff_w + c + 96u) : hf_vsplat_f32(1.0f);
            v0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0, v_irms), w0);
            v1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v1, v_irms), w1);
            v2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v2, v_irms), w2);
            v3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v3, v_irms), w3);
            if (s->x_is_f32) {
                hf_store_u(o32 + c + 0u,  Q6_Vsf_vadd_VsfVsf(hf_load_u(x32 + c + 0u),  v0));
                hf_store_u(o32 + c + 32u, Q6_Vsf_vadd_VsfVsf(hf_load_u(x32 + c + 32u), v1));
                hf_store_u(o32 + c + 64u, Q6_Vsf_vadd_VsfVsf(hf_load_u(x32 + c + 64u), v2));
                hf_store_u(o32 + c + 96u, Q6_Vsf_vadd_VsfVsf(hf_load_u(x32 + c + 96u), v3));
            } else {
                HVX_VectorPair x01 = hf_seq_f16_to_f32pair(hf_load_u(x16 + c));
                HVX_VectorPair x23 = hf_seq_f16_to_f32pair(hf_load_u(x16 + c + 64u));
                hf_store_u(o16 + c + 0u,  hf_f32pair_to_seq_f16(
                    Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(x01), v0), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(x01), v1)));
                hf_store_u(o16 + c + 64u, hf_f32pair_to_seq_f16(
                    Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(x23), v2), Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(x23), v3)));
            }
        }
        for (uint32_t c = n_vec4; c < N; c += 32u) {
            HVX_Vector v = s->y_is_f16
                ? Q6_V_lo_W(hf_seq_f16_to_f32pair(hf_load_u(y16 + c)))
                : hf_load_u(y32 + c);
            HVX_Vector w = s->eff_w ? hf_load_u(s->eff_w + c) : hf_vsplat_f32(1.0f);
            v = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v, v_irms), w);
            if (s->x_is_f32) {
                hf_store_u(o32 + c, Q6_Vsf_vadd_VsfVsf(hf_load_u(x32 + c), v));
            } else {
                HVX_Vector xr = Q6_V_lo_W(hf_seq_f16_to_f32pair(hf_load_u(x16 + c)));
                HVX_Vector oq = hf_f32pair_to_seq_f16(Q6_Vsf_vadd_VsfVsf(xr, v), Q6_V_vzero());
                uint16_t tmp[64] __attribute__((aligned(128)));
                *(HVX_Vector *)tmp = oq;
                memcpy(o16 + c, tmp, 64u);
            }
        }
    }
}

#define HTR2_V81_KS2_MAX_BM 14u
#define HTR2_V81_KS2_MAX_BN 4u

static float    htr2_v81_ks2_sa[HTR2_V81_KS2_MAX_BM * 64u] __attribute__((aligned(128)));
static uint32_t htr2_v81_ks2_zp[HTR2_V81_KS2_MAX_BM * 64u] __attribute__((aligned(128)));
static uint8_t  htr2_v81_ks2_u8[8][4][128] __attribute__((aligned(128)));

typedef struct {
    hf_env_t       *env;
    const void     *a_ptr;
    const uint8_t  *w_ptr;
    const float    *col_scale;
    const int32_t  *col_wsum;
    const float    *inv_fold;
    const float    *row_minmax;
    void           *y_stage;
    uint8_t        *vs[4];
    uint8_t        *vtcm_a;
    uint8_t        *vtcm_b_cur;
    uint8_t        *vtcm_b_pf;
    uint8_t        *vtcm_c_cur;
    uint8_t        *vtcm_c_prv;
    uint32_t        M, N, K, mt, nt, kt, kt_half;
    uint32_t        m0, bm, n0, bn, pf_n0, pf_bn, prv_n0, prv_bn;
    uint32_t        kh;
    bool            a_is_f32, a_is_bf16_rot, has_fold, use_h32, use_swap, use_dma;
} htr2_v81_ks2_ctx_t;

__attribute__((noinline))
static void htr2_hvx_v81_ks2_row_stats(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_ks2_ctx_t *s = (const htr2_v81_ks2_ctx_t *)arg;
    const uint32_t r0 = s->m0 * 64u;
    const uint32_t r1 = HF_MIN(s->M, r0 + s->bm * 64u);
    const HVX_Vector v_pinf = hf_vsplat_f32(1e30f);
    const HVX_Vector v_ninf = hf_vsplat_f32(-1e30f);

    for (uint32_t r = r0 + ith; r < r1; r += nth) {
        const uint32_t idx = r - r0;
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
                    v0 = hf_load_u(p32 + k + 0u);  v1 = hf_load_u(p32 + k + 32u);
                    v2 = hf_load_u(p32 + k + 64u); v3 = hf_load_u(p32 + k + 96u);
                }
                if (!s->a_is_bf16_rot && s->has_fold && s->inv_fold) {
                    v0 = Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(s->inv_fold + k + 0u));
                    v1 = Q6_Vsf_vmpy_VsfVsf(v1, hf_load_u(s->inv_fold + k + 32u));
                    v2 = Q6_Vsf_vmpy_VsfVsf(v2, hf_load_u(s->inv_fold + k + 64u));
                    v3 = Q6_Vsf_vmpy_VsfVsf(v3, hf_load_u(s->inv_fold + k + 96u));
                }
                if (!s->a_is_bf16_rot && s->use_h32) {
                    hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                }
                vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
            }
            xmin = hf_hvx_hmin_f32(vmin);
            xmax = hf_hvx_hmax_f32(vmax);
        }
        if (xmin > 0.0f) xmin = 0.0f;
        if (xmax < 0.0f) xmax = 0.0f;
        float rng = xmax - xmin;
        if (rng < 1e-8f) rng = 1e-8f;
        const float sa  = rng * (1.0f / 255.0f);
        const float inv = 255.0f * hf_rcp_pos_f32_exact(rng);
        htr2_v81_ks2_sa[idx] = sa;
        htr2_v81_ks2_zp[idx] = htr2_v81_round_u8(-xmin * inv);
    }
}

__attribute__((noinline))
static void htr2_hvx_v81_ks2_pack_half(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_ks2_ctx_t *s = (const htr2_v81_ks2_ctx_t *)arg;
    const uint32_t r_base  = s->m0 * 64u;
    const uint32_t k_off   = s->kh * s->kt_half * 32u;
    const uint32_t k_half  = s->kt_half * 32u;
    const uint32_t tot_g   = s->bm * 16u;

    for (uint32_t g = ith; g < tot_g; g += nth) {
        const uint32_t bi = g >> 4;
        const uint32_t rg = g & 15u;
        const uint32_t row0 = (s->m0 + bi) * 64u + rg * 4u;
        uint8_t *dst_row = s->vtcm_a + (size_t)bi * s->kt_half * 2048u;

        for (uint32_t k = 0u; k < k_half; k += 128u) {
            const uint32_t kg = k_off + k;
            HVX_Vector qv[4];
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t r = row0 + q;
                if (r >= s->M) {
                    qv[q] = Q6_V_vzero();
                    continue;
                }
                const uint32_t idx = r - r_base;
                const float sa = htr2_v81_ks2_sa[idx];
                const float inv = hf_rcp_pos_f32_exact(sa);
                const float zp  = (float)htr2_v81_ks2_zp[idx];
                const HVX_Vector v_inv = hf_vsplat_f32(inv);
                const HVX_Vector v_zpp = hf_vsplat_f32(zp + 0.5f);
                const uint16_t *p16 = (const uint16_t *)s->a_ptr + (size_t)r * s->K + kg;
                const float    *p32 = (const float *)s->a_ptr    + (size_t)r * s->K + kg;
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
                    v0 = hf_load_u(p32 + 0u);  v1 = hf_load_u(p32 + 32u);
                    v2 = hf_load_u(p32 + 64u); v3 = hf_load_u(p32 + 96u);
                }
                if (!s->a_is_bf16_rot && s->has_fold && s->inv_fold) {
                    v0 = Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(s->inv_fold + kg + 0u));
                    v1 = Q6_Vsf_vmpy_VsfVsf(v1, hf_load_u(s->inv_fold + kg + 32u));
                    v2 = Q6_Vsf_vmpy_VsfVsf(v2, hf_load_u(s->inv_fold + kg + 64u));
                    v3 = Q6_Vsf_vmpy_VsfVsf(v3, hf_load_u(s->inv_fold + kg + 96u));
                }
                if (!s->a_is_bf16_rot && s->use_h32) {
                    hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                }
                qv[q] = hf_quant_4vec_to_u8(v0, v1, v2, v3, v_inv, v_zpp);
            }
            hf_hvx_pack_4rows_u8_k128(dst_row + (size_t)(k >> 5) * 2048u, rg,
                                      qv[0], qv[1], qv[2], qv[3]);
        }
    }
    (void)htr2_v81_ks2_u8;
}

__attribute__((noinline))
static void htr2_dma_v81_ks2_load_b(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_ks2_ctx_t *s = (const htr2_v81_ks2_ctx_t *)arg;
    hf_dma_seg_t segs[HTR2_V81_KS2_MAX_BN];
    const size_t half_bytes = (size_t)s->kt_half * 1024u;
    const size_t k_byte_off = (size_t)(s->kh * s->kt_half) * 1024u;
    for (uint32_t j = 0u; j < s->pf_bn; ++j) {
        segs[j].dst   = s->vtcm_b_pf + (size_t)j * half_bytes;
        segs[j].src   = s->w_ptr + (size_t)(s->pf_n0 + j) * s->kt * 1024u + k_byte_off;
        segs[j].bytes = half_bytes;
    }
    hf_copy_b_chain(s->env, ith, nth, segs, s->pf_bn, s->use_dma, true);
}
__attribute__((noinline))
static void htr2_hmx_v81_ks2_core(void *arg) {
    const htr2_v81_ks2_ctx_t *s = (const htr2_v81_ks2_ctx_t *)arg;
    hf_hmx_setup_4bank_int(s->vs[0], s->vs[1], s->vs[2], s->vs[3]);
    const uint32_t bm = s->bm;
    const uint32_t bn = s->bn;
    const uint32_t kth = s->kt_half;
    const uint32_t total = bm * bn;

    if (s->use_swap && total >= 2u) {
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        hf_hmx_mpy_kloop_int(s->vtcm_a, s->vtcm_b_cur, kth, 1024u, false, false);
        asm volatile("mxswapacc\n" ::: "memory");
        uint8_t *prev_c = s->vtcm_c_cur;
        uint32_t i = 0u, j = 1u;
        if (j >= bn) { j = 0u; i = 1u; }
        for (uint32_t t = 1u; t < total; ++t) {
            const uint8_t *ap = s->vtcm_a     + (size_t)i * kth * 2048u;
            const uint8_t *bp = s->vtcm_b_cur + (size_t)j * kth * 1024u;
            uint8_t       *ct = s->vtcm_c_cur + (size_t)t * 8192u;
            hf_hmx_mpy_kloop_int(ap, bp, kth, 1024u, false, false);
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
        const uint8_t *ap = s->vtcm_a + (size_t)i * kth * 2048u;
        for (uint32_t j = 0u; j < bn; ++j) {
            const uint8_t *bp = s->vtcm_b_cur + (size_t)j * kth * 1024u;
            uint8_t       *ct = s->vtcm_c_cur + ((size_t)i * bn + j) * 8192u;
            hf_hmx_mpy_kloop_int(ap, bp, kth, 1024u, false, false);
            hf_hmx_drain_4bank_int(ct, ct + 2048u, ct + 4096u, ct + 6144u);
        }
    }
}

__attribute__((noinline))
static void htr2_hvx_v81_ks2_accum_out(uint32_t ith, uint32_t nth, void *arg) {
    const htr2_v81_ks2_ctx_t *s = (const htr2_v81_ks2_ctx_t *)arg;
    const uint32_t bm = s->bm;
    const uint32_t bn = s->prv_bn;
    const uint32_t n0 = s->prv_n0;
    const uint32_t r_base = s->m0 * 64u;
    const uint32_t total_tiles = bm * bn;

    for (uint32_t t = ith; t < total_tiles; t += nth) {

        uint32_t bi = 0u, bj = 0u;
        if (bn == 4u)      { bi = t >> 2; bj = t & 3u; }
        else if (bn == 2u) { bi = t >> 1; bj = t & 1u; }
        else if (bn == 1u) { bi = t;      bj = 0u; }
        else               { bi = (uint32_t)(((uint64_t)t * 0x55555556ULL) >> 32); bj = t - bi * 3u; }

        const uint32_t col0 = (n0 + bj) * 32u;
        const uint8_t *ct   = s->vtcm_c_prv + (size_t)t * 8192u;
        const HVX_Vector v_cs   = hf_load_u(s->col_scale + col0);
        const HVX_Vector v_wsum = s->col_wsum ? hf_load_u(s->col_wsum + col0) : Q6_V_vzero();

        for (uint32_t rg = 0u; rg < 16u; ++rg) {
            const HVX_Vector vb0 = *(const HVX_Vector *)(ct + 0u    + rg * 128u);
            const HVX_Vector vb1 = *(const HVX_Vector *)(ct + 2048u + rg * 128u);
            const HVX_Vector vb2 = *(const HVX_Vector *)(ct + 4096u + rg * 128u);
            const HVX_Vector vb3 = *(const HVX_Vector *)(ct + 6144u + rg * 128u);
            HVX_Vector rv[4];
            hf_hvx_unpack_4bank_rg(vb3, vb2, vb1, vb0, &rv[0], &rv[1], &rv[2], &rv[3]);
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t r = r_base + bi * 64u + rg * 4u + q;
                if (r >= s->M) continue;
                int32_t *dst_i32 = (int32_t *)s->y_stage + (size_t)r * s->N + col0;
                if (s->kh == 0u) {
                    hf_store_u(dst_i32, rv[q]);
                } else {
                    const uint32_t idx = r - r_base;
                    HVX_Vector v_acc0 = hf_load_u(dst_i32);
                    HVX_Vector v_sum  = Q6_Vw_vadd_VwVw(v_acc0, rv[q]);
                    HVX_Vector v_zpw  = Q6_Vw_vmpyie_VwVuh(v_wsum, Q6_V_vsplat_R((int32_t)htr2_v81_ks2_zp[idx]));
                    HVX_Vector v_net  = Q6_Vw_vsub_VwVw(v_sum, v_zpw);
                    HVX_Vector v_f32  = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_net),
                                            Q6_Vsf_vmpy_VsfVsf(hf_vsplat_f32(htr2_v81_ks2_sa[idx]), v_cs));
                    hf_store_u((float *)dst_i32, v_f32);
                }
            }
        }
    }
}

static int htr2_v81_u1_w2_ksplit2_bn4(hf_env_t *env, const hf_op_desc_t *op, uint32_t target_bm) {
    if (!env || !op || !env->vtcm_base) return -210;
    const uint32_t M = op->m, N = op->n, K = op->k;
    if ((N & 31u) != 0u || (K & 255u) != 0u || K < 256u) return HTR2_DISPATCH_MISS;
    const uint32_t y_bytes = M * N * 4u;
    if (op->va_b2 == 0u || op->size_b2 < y_bytes) return HTR2_DISPATCH_MISS;

    const uint32_t mt = (M + 63u) >> 6;
    const uint32_t nt = N >> 5;
    const uint32_t kt = K >> 5;
    const uint32_t kt_half = kt >> 1;

    uint32_t bn = HTR2_V81_KS2_MAX_BN;
    if (bn > nt) bn = nt;
    uint32_t bm = (target_bm > 0u && target_bm <= HTR2_V81_KS2_MAX_BM) ? target_bm : 12u;
    if (bm > mt) bm = mt;
    while (bm > 1u) {
        size_t need = 2048u
            + (size_t)bm * kt_half * 2048u
            + 2u * (size_t)bn * kt_half * 1024u
            + 2u * (size_t)bm * bn * 8192u + 4096u;
        if (need <= env->vtcm_size) break;
        --bm;
    }
    size_t min_need = 2048u + (size_t)bm * kt_half * 2048u
                    + 2u * (size_t)bn * kt_half * 1024u
                    + 2u * (size_t)bm * bn * 8192u + 4096u;
    if (min_need > env->vtcm_size) return HTR2_DISPATCH_MISS;

    uint8_t *vp = (uint8_t *)HF_ALIGN_UP((uintptr_t)env->vtcm_base, 2048u);
    htr2_v81_ks2_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.env           = env;
    ctx.a_ptr         = (const void *)(uintptr_t)op->va_a;
    ctx.w_ptr         = (const uint8_t *)(uintptr_t)op->va_b;
    ctx.col_scale     = (const float *)(uintptr_t)op->va_scale;
    ctx.col_wsum      = op->va_wsum ? (const int32_t *)(uintptr_t)op->va_wsum : NULL;
    ctx.inv_fold      = ((op->flags & HF_FLAG_HAS_FOLD) != 0u && op->va_fold) ? (const float *)(uintptr_t)op->va_fold : NULL;
    ctx.row_minmax    = (hf_desc_get_aux_va1(op) != 0u) ? (const float *)(uintptr_t)hf_desc_get_aux_va1(op) : NULL;
    ctx.y_stage       = (void *)(uintptr_t)op->va_b2;
    ctx.M = M; ctx.N = N; ctx.K = K; ctx.mt = mt; ctx.nt = nt; ctx.kt = kt; ctx.kt_half = kt_half;
    ctx.a_is_f32      = ((op->flags & HF_FLAG_A_IS_F32) != 0u);
    ctx.a_is_bf16_rot = (!ctx.a_is_f32 && ((op->flags & HF_FLAG_A_IS_F16_EXPLICIT) == 0u));
    ctx.has_fold      = ((op->flags & HF_FLAG_HAS_FOLD) != 0u);
    ctx.use_h32       = (op->rot_mode == HF_ROT_FWHT32);
    ctx.use_swap      = ((op->flags & HF_FLAG_USE_SWAPACC) != 0u);
    ctx.use_dma       = ((op->flags & HF_FLAG_USE_DMA_B) != 0u);

    for (uint32_t b = 0u; b < 4u; ++b) {
        ctx.vs[b] = vp + b * 256u;
        hf_hmx_init_scale_int_zb(ctx.vs[b], b * 8u);
    }
    vp += 2048u;
    ctx.vtcm_a = vp;
    vp += HF_ALIGN_UP((size_t)bm * kt_half * 2048u, 2048u);
    uint8_t *vb_pair[2] = { vp, vp + HF_ALIGN_UP((size_t)bn * kt_half * 1024u, 2048u) };
    vp = vb_pair[1] + HF_ALIGN_UP((size_t)bn * kt_half * 1024u, 2048u);
    uint8_t *vc_pair[2] = { vp, vp + HF_ALIGN_UP((size_t)bm * bn * 8192u, 2048u) };

    for (uint32_t m0 = 0u; m0 < mt; m0 += bm) {
        ctx.m0 = m0;
        ctx.bm = HF_MIN(bm, mt - m0);
        env->run_hvx(env, htr2_hvx_v81_ks2_row_stats, &ctx);

        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            ctx.kh = kh;
            ctx.pf_n0 = 0u;
            ctx.pf_bn = HF_MIN(bn, nt);
            ctx.vtcm_b_pf = vb_pair[0];
            if (ctx.use_dma && env->dma_start) {
                env->dma_start(env, htr2_dma_v81_ks2_load_b, &ctx);
                env->run_hvx(env, htr2_hvx_v81_ks2_pack_half, &ctx);
                env->dma_wait(env);
            } else {
                env->run_hvx(env, htr2_hvx_v81_ks2_pack_half, &ctx);
                env->run_hvx(env, htr2_dma_v81_ks2_load_b, &ctx);
            }
            uint32_t cur_bi = 0u, cur_ci = 0u;
            bool has_prv = false;
            for (uint32_t n0 = 0u; n0 < nt; n0 += bn) {
                const uint32_t cur_bn = HF_MIN(bn, nt - n0);
                const uint32_t nxt_n0 = n0 + cur_bn;
                const bool has_nxt = (nxt_n0 < nt);
                ctx.n0 = n0; ctx.bn = cur_bn;
                ctx.vtcm_b_cur = vb_pair[cur_bi];
                ctx.vtcm_c_cur = vc_pair[cur_ci];
                if (has_nxt) {
                    ctx.pf_n0 = nxt_n0;
                    ctx.pf_bn = HF_MIN(bn, nt - nxt_n0);
                    ctx.vtcm_b_pf = vb_pair[cur_bi ^ 1u];
                }
                if (has_nxt && ctx.use_dma && env->dma_start) {
                    env->dma_start(env, htr2_dma_v81_ks2_load_b, &ctx);
                }
                env->hmx_start(env, htr2_hmx_v81_ks2_core, &ctx);
                if (has_prv) env->run_hvx(env, htr2_hvx_v81_ks2_accum_out, &ctx);
                env->hmx_wait(env);
                if (has_nxt) {
                    if (ctx.use_dma && env->dma_wait) env->dma_wait(env);
                    else env->run_hvx(env, htr2_dma_v81_ks2_load_b, &ctx);
                }
                ctx.prv_n0 = n0; ctx.prv_bn = cur_bn;
                ctx.vtcm_c_prv = vc_pair[cur_ci];
                has_prv = true;
                cur_bi ^= 1u;
                cur_ci ^= 1u;
            }
            if (has_prv) env->run_hvx(env, htr2_hvx_v81_ks2_accum_out, &ctx);
        }
    }

    htr2_v81_postnorm_ctx_t pctx;
    memset(&pctx, 0, sizeof(pctx));
    pctx.y_ptr         = (const void *)(uintptr_t)op->va_b2;
    pctx.x_res_ptr     = (const void *)(uintptr_t)op->va_b3;
    pctx.x_out_ptr     = (void *)(uintptr_t)op->va_c;
    pctx.eff_w         = (const float *)(uintptr_t)hf_desc_get_aux_va0(op);
    pctx.M             = M;
    pctx.N             = N;
    pctx.eps           = (op->param[0] != 0u) ? hf_v6x_u32_to_f32(op->param[0]) : 1e-5f;
    pctx.inv_n         = (N == HTR2_DIT_DIM_DEFAULT) ? 0.00026041666666666666f : hf_rcp_pos_f32_exact((float)N);
    pctx.y_is_f16      = false;
    pctx.x_is_f32      = ((op->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
    pctx.gate_res_only = ((op->flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u);
    env->run_hvx(env, htr2_hvx_v81_4way_postnorm_res, &pctx);
    return 0;
}

static int htr2_v81_u1_run_shaped(hf_env_t *env, const hf_op_desc_t *op,
                                  uint32_t qkv_slots, uint32_t out_slots,
                                  uint32_t ffn_slots, uint32_t w2_slots,
                                  uint32_t ks2_bm) {
    if (!env || !op) return -211;
    const uint32_t sched = htr2_v81_decode_sched_id(op);

    if (op->op_id == HF_OP_V6X_W2_POSTNORM_FUSED &&
        sched == HTR2_SCHED_U1_W2_KSPLIT2_BN4 &&
        op->weight_fmt == HF_FMT_INT8_HMX) {
        int rc = htr2_v81_u1_w2_ksplit2_bn4(env, op, ks2_bm);
        if (rc != HTR2_DISPATCH_MISS) return rc;
    }

    hf_op_desc_t ld = *op;
    if (ld.reserved[7] == 0u) {
        uint32_t f_slots = 0u, f_bn = 0u, pflags = 0u;
        switch (ld.op_id) {
        case HF_OP_V6X_QKV_FUSED:
            f_slots = qkv_slots;
            f_bn    = (sched == HTR2_SCHED_U1_PAIRED_HOLD_BN2) ? 4u : 8u;
            break;
        case HF_OP_V6X_OUT_RES_FUSED:
            f_slots = out_slots;
            f_bn    = 8u;
            if (ld.va_b2 == 0u) pflags |= HF_V6X_PLAN_FORCE_VY_VTCM;
            break;
        case HF_OP_V6X_FFN_SWIGLU_FUSED:
            f_slots = 0u;
            f_bn    = 0u;
            break;
        case HF_OP_V6X_W2_POSTNORM_FUSED:
            f_slots = 0u;
            f_bn    = 0u;
            break;
        default:
            break;
        }
        hf_v6x_set_plan_override(&ld, f_slots, f_bn, pflags);
    }
    return hf_op_v6x_dispatch(env, &ld, NULL);
}

static int htr2_kern_v81_u1_hmx_i8_2bank_m1536(hf_env_t *env, const hf_op_desc_t *op) {

    return htr2_v81_u1_run_shaped(env, op, 24u, 24u, 24u, 12u, 12u);
}

static int htr2_kern_v81_u1_hmx_i8_2bank_m3104(hf_env_t *env, const hf_op_desc_t *op) {

    return htr2_v81_u1_run_shaped(env, op, 25u, 25u, 25u, 13u, 13u);
}

static int htr2_kern_v81_u1_hmx_i8_2bank_m4128(hf_env_t *env, const hf_op_desc_t *op) {

    return htr2_v81_u1_run_shaped(env, op, 22u, 22u, 22u, 11u, 14u);
}

static int htr2_kern_v81_u1_hmx_i8_2bank_general(hf_env_t *env, const hf_op_desc_t *op) {
    return htr2_v81_u1_run_shaped(env, op, 0u, 0u, 0u, 0u, 10u);
}

static int htr2_v81_u2_protob_5op_core(hf_env_t *env, const hf_op_desc_t *op,
                                       uint32_t expected_m) {
    (void)expected_m;
    if (!env || !op) return -220;
    if (op->op_id == HF_OP_GEMM_HETERO) {
        return hf_run_hmx_int(env, op, NULL);
    }
    if (op->op_id != HF_OP_V6X_W2_POSTNORM_FUSED) return HTR2_DISPATCH_MISS;

    const uint32_t khot    = op->h_mid;
    const uint64_t va_hhot = op->va_scale2;
    const uint64_t va_whot = op->va_scale3;
    const uint64_t va_hrsc = op->va_fold2;
    if (khot < 64u || (khot & 63u) != 0u || khot > 256u ||
        va_hhot == 0u || va_whot == 0u || op->va_b2 == 0u) {
        return htr2_kern_v81_u1_hmx_i8_2bank_general(env, op);
    }

    const uint32_t M = op->m;
    const uint32_t N = op->n;
    const uint32_t K = op->k;
    const bool x_is_f32 = ((op->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
    const uint32_t y_f32_bytes = M * N * 4u;
    const uint32_t y_f16_bytes = M * N * 2u;
    if (!x_is_f32 || op->size_b2 < y_f16_bytes) {
        return -224;
    }
    const bool y_use_f16 = (op->size_b2 < y_f32_bytes);
    const uint32_t y_bytes = y_use_f16 ? y_f16_bytes : y_f32_bytes;

    if (op->param[1] != 0u) {
        const bool mid_is_f32  = ((op->flags & HF_FLAG_A_IS_F32) != 0u);
        const bool mid_is_sf16 = ((op->flags & HF_FLAG_A_IS_SCALED_FP16) != 0u);
        hf_op_desc_t dsp1;
        memset(&dsp1, 0, sizeof(dsp1));
        dsp1.magic       = HF_ABI_MAGIC;
        dsp1.abi_version = HF_ABI_VERSION;
        dsp1.op_id       = HF_OP_SPNORM_SPLIT_GATHER;
        dsp1.m           = M;
        dsp1.n           = khot;
        dsp1.k           = K;
        dsp1.h_mid       = khot;
        dsp1.va_a        = op->va_a;  dsp1.size_a  = op->size_a;
        dsp1.va_c        = op->va_a;  dsp1.size_c  = op->size_a;
        dsp1.va_b2       = va_hhot;   dsp1.size_b2 = op->size_scale2;
        dsp1.va_b3       = va_hrsc;   dsp1.size_b3 = op->size_fold2;
        dsp1.param[0]    = (op->va_lut != 0u) ? 0u : 2u;
        dsp1.va_lut      = op->va_lut;
        dsp1.size_lut    = op->size_lut;
        dsp1.flags       = (mid_is_f32 ? (HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32) : 0u) |
                           (mid_is_sf16 ? HF_FLAG_A_IS_SCALED_FP16 : 0u) |
                           HF_FLAG_B_STATIC | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
        if (mid_is_sf16) {
            hf_desc_set_aux_va1(&dsp1, hf_desc_get_aux_va1(op), hf_desc_get_aux_sz1(op));
        }
        int rc0 = hf_op_spnorm_dispatch(env, &dsp1, NULL);
        if (rc0 != 0) return rc0;
    }

    hf_op_desc_t dw2;
    memset(&dw2, 0, sizeof(dw2));
    dw2.magic       = HF_ABI_MAGIC;
    dw2.abi_version = HF_ABI_VERSION;
    dw2.op_id       = HF_OP_GEMM_HETERO;
    dw2.weight_fmt  = op->weight_fmt;
    dw2.rot_mode    = op->rot_mode;
    dw2.act_mode    = HF_ACT_U8_SINGLE;
    dw2.m           = M;
    dw2.n           = N;
    dw2.k           = K;
    dw2.h_mid       = khot;
    dw2.va_a        = op->va_a;        dw2.size_a      = op->size_a;
    dw2.va_b        = op->va_b;        dw2.size_b      = op->size_b;
    dw2.va_c        = op->va_b2;       dw2.size_c      = y_bytes;
    dw2.va_scale    = op->va_scale;    dw2.size_scale  = op->size_scale;
    dw2.va_wsum     = op->va_wsum;     dw2.size_wsum   = op->size_wsum;
    dw2.va_fold     = op->va_fold;     dw2.size_fold   = op->size_fold;
    dw2.va_b2       = va_hhot;         dw2.size_b2     = op->size_scale2;
    dw2.va_b3       = va_whot;         dw2.size_b3     = op->size_scale3;
    dw2.va_scale2   = va_hrsc;         dw2.size_scale2 = op->size_fold2;
    dw2.flags       = (op->flags & (HF_FLAG_A_IS_F32 | HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
                                    HF_FLAG_HAS_FOLD | HF_FLAG_USE_SWAPACC | HF_FLAG_A_PREROTATED |
                                    HF_FLAG_A_IS_BF16_ROT | HF_FLAG_A_IS_SCALED_FP16)) |
                      (y_use_f16 ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                      HF_FLAG_OP20_INLINE_HOT_FP16 | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
    hf_desc_set_aux_va1(&dw2, hf_desc_get_aux_va1(op), hf_desc_get_aux_sz1(op));
    int rc1 = hf_run_hmx_int(env, &dw2, NULL);
    if (rc1 != 0) return rc1;

    htr2_v81_postnorm_ctx_t pctx;
    memset(&pctx, 0, sizeof(pctx));
    pctx.y_ptr         = (const void *)(uintptr_t)op->va_b2;
    pctx.x_res_ptr     = (const void *)(uintptr_t)op->va_b3;
    pctx.x_out_ptr     = (void *)(uintptr_t)op->va_c;
    pctx.eff_w         = (const float *)(uintptr_t)hf_desc_get_aux_va0(op);
    pctx.M             = M;
    pctx.N             = N;
    pctx.eps           = (op->param[0] != 0u) ? hf_v6x_u32_to_f32(op->param[0]) : 1e-5f;
    pctx.inv_n         = (N == HTR2_DIT_DIM_DEFAULT) ? 0.00026041666666666666f : hf_rcp_pos_f32_exact((float)N);
    pctx.y_is_f16      = y_use_f16;
    pctx.x_is_f32      = true;
    pctx.gate_res_only = ((op->flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u);
    env->run_hvx(env, htr2_hvx_v81_4way_postnorm_res, &pctx);
    return 0;
}

static int htr2_kern_v81_u2_protob_5op_m1536(hf_env_t *env, const hf_op_desc_t *op) {
    return htr2_v81_u2_protob_5op_core(env, op, 1536u);
}
static int htr2_kern_v81_u2_protob_5op_m3104(hf_env_t *env, const hf_op_desc_t *op) {
    return htr2_v81_u2_protob_5op_core(env, op, 3104u);
}
static int htr2_kern_v81_u2_protob_5op_m4128(hf_env_t *env, const hf_op_desc_t *op) {
    return htr2_v81_u2_protob_5op_core(env, op, 4128u);
}
static int htr2_kern_v81_u2_protob_5op_general(hf_env_t *env, const hf_op_desc_t *op) {
    return htr2_v81_u2_protob_5op_core(env, op, 0u);
}

#endif
