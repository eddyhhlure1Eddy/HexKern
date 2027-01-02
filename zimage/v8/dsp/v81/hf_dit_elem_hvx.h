#ifndef HF_DIT_ELEM_HVX_H
#define HF_DIT_ELEM_HVX_H

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_hw_primitives.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline float hf_fast_rsqrtf(float x) {
    if (!(x > 0.0f)) return 0.0f;
    uint32_t i;
    memcpy(&i, &x, 4u);
    i = 0x5F375A86u - (i >> 1);
    float y;
    memcpy(&y, &i, 4u);
    const float xh = 0.5f * x;
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    return y;
}

static inline uint32_t hf_elem_compute_rcp31(uint32_t d) {
    if (d <= 1u) return 0x80000000u;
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

static inline uint32_t hf_elem_div_mul31(uint32_t n, uint32_t m31) {
    return (uint32_t)(((uint64_t)n * (uint64_t)m31) >> 31);
}

static inline float hf_elem_hsum_dd2_mean_f32(HVX_Vector s0, HVX_Vector c0,
                                              HVX_Vector s1, HVX_Vector c1,
                                              float inv_denom) {
    return hf_hvx_hsum_dd_f32(Q6_Vsf_vadd_VsfVsf(s0, s1), Q6_Vsf_vadd_VsfVsf(c0, c1)) * inv_denom;
}

static inline HVX_Vector hf_elem_evenodd_to_seq_f16(HVX_Vector v_even, HVX_Vector v_odd) {
    const HVX_Vector v_max = hf_vsplat_f32(65504.0f);
    const HVX_Vector v_min = hf_vsplat_f32(-65504.0f);
    v_even = Q6_Vsf_vmax_VsfVsf(v_min, Q6_Vsf_vmin_VsfVsf(v_max, v_even));
    v_odd  = Q6_Vsf_vmax_VsfVsf(v_min, Q6_Vsf_vmin_VsfVsf(v_max, v_odd));
    return hf_f32pair_to_hmx_f16(v_even, v_odd);
}

static inline HVX_Vector hf_elem_f32pair_to_seq_f16_clamped(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector v_max = hf_vsplat_f32(65504.0f);
    const HVX_Vector v_min = hf_vsplat_f32(-65504.0f);
    v0 = Q6_Vsf_vmax_VsfVsf(v_min, Q6_Vsf_vmin_VsfVsf(v_max, v0));
    v1 = Q6_Vsf_vmax_VsfVsf(v_min, Q6_Vsf_vmin_VsfVsf(v_max, v1));
    return hf_f32pair_to_seq_f16(v0, v1);
}

typedef struct {
    const float    *x;
    const uint16_t *x_f16;
    const float    *eff_w;
    float          *out;
    uint16_t       *out_f16;
    uint32_t        M;
    uint32_t        D;
    uint32_t        rcp_nth;
    float           inv_D;
    float           eps;
    bool            a_is_f16;
} hf_op70_ctx_t;

static __attribute__((noinline)) void hf_hvx_op70_worker_f32(uint32_t ith, uint32_t nth, void *arg) {
    (void)nth;
    const hf_op70_ctx_t *s = (const hf_op70_ctx_t *)arg;
    const uint32_t r0 = (ith == 0u) ? 0u : hf_elem_div_mul31(s->M * ith, s->rcp_nth);
    const uint32_t r1 = (ith + 1u >= nth) ? s->M : hf_elem_div_mul31(s->M * (ith + 1u), s->rcp_nth);
    const uint32_t D  = s->D;
    const uint32_t D4 = D & ~127u;
    const uint32_t row_bytes = D * 4u;
    const float    inv_D = s->inv_D;

    if (r0 < r1) {
        hf_l2fetch_1d(s->x + (size_t)r0 * D, row_bytes);
    }
    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = s->x + (size_t)r * D;
        if (r + 1u < r1) {
            hf_l2fetch_1d(xr + D, row_bytes);
        }
        HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero(), s2 = Q6_V_vzero(), s3 = Q6_V_vzero();
        uint32_t c = 0u;
        for (; c < D4; c += 128u) {
            HVX_Vector x0 = hf_load_u(xr + c + 0u);
            HVX_Vector x1 = hf_load_u(xr + c + 32u);
            HVX_Vector x2 = hf_load_u(xr + c + 64u);
            HVX_Vector x3 = hf_load_u(xr + c + 96u);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
            s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(x1, x1));
            s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(x2, x2));
            s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vmpy_VsfVsf(x3, x3));
        }
        for (; c < D; c += 32u) {
            HVX_Vector x0 = hf_load_u(xr + c);
            s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
        }
        const float sq = hf_hvx_hsum_f32(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(s0, s1), Q6_Vsf_vadd_VsfVsf(s2, s3)));
        const HVX_Vector v_inv = hf_vsplat_f32(hf_fast_rsqrtf(sq * inv_D + s->eps));

        float *dr = s->out + (size_t)r * D;
        const float *w = s->eff_w;
        c = 0u;
        for (; c < D4; c += 128u) {
            HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c + 0u),  v_inv);
            HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c + 32u), v_inv);
            HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c + 64u), v_inv);
            HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c + 96u), v_inv);
            hf_store_u(dr + c + 0u,  Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(w + c + 0u)));
            hf_store_u(dr + c + 32u, Q6_Vsf_vmpy_VsfVsf(v1, hf_load_u(w + c + 32u)));
            hf_store_u(dr + c + 64u, Q6_Vsf_vmpy_VsfVsf(v2, hf_load_u(w + c + 64u)));
            hf_store_u(dr + c + 96u, Q6_Vsf_vmpy_VsfVsf(v3, hf_load_u(w + c + 96u)));
        }
        for (; c < D; c += 32u) {
            HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c), v_inv);
            hf_store_u(dr + c, Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(w + c)));
        }
    }
}

static __attribute__((noinline)) void hf_hvx_op70_worker_f16(uint32_t ith, uint32_t nth, void *arg) {
    const hf_op70_ctx_t *s = (const hf_op70_ctx_t *)arg;
    const uint32_t r0 = (ith == 0u) ? 0u : hf_elem_div_mul31(s->M * ith, s->rcp_nth);
    const uint32_t r1 = (ith + 1u >= nth) ? s->M : hf_elem_div_mul31(s->M * (ith + 1u), s->rcp_nth);
    const uint32_t D  = s->D;
    const uint32_t D4 = D & ~127u;
    const uint32_t row_bytes = s->a_is_f16 ? (D * 2u) : (D * 4u);
    const float    inv_D = s->inv_D;

    if (r0 < r1) {
        if (s->a_is_f16) hf_l2fetch_1d(s->x_f16 + (size_t)r0 * D, row_bytes);
        else             hf_l2fetch_1d(s->x     + (size_t)r0 * D, row_bytes);
    }
    for (uint32_t r = r0; r < r1; ++r) {
        const float    *xr   = s->x     + (size_t)r * D;
        const uint16_t *xr16 = s->x_f16 + (size_t)r * D;
        if (r + 1u < r1) {
            if (s->a_is_f16) hf_l2fetch_1d(xr16 + D, row_bytes);
            else             hf_l2fetch_1d(xr   + D, row_bytes);
        }
        HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero(), s2 = Q6_V_vzero(), s3 = Q6_V_vzero();
        uint32_t c = 0u;
        if (s->a_is_f16) {
            for (; c < D4; c += 128u) {
                HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(xr16 + c + 0u));
                HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(xr16 + c + 64u));
                s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), Q6_V_lo_W(p01)));
                s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), Q6_V_hi_W(p01)));
                s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p23), Q6_V_lo_W(p23)));
                s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p23), Q6_V_hi_W(p23)));
            }
            for (; c + 64u <= D; c += 64u) {
                HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(xr16 + c));
                s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), Q6_V_lo_W(p01)));
                s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), Q6_V_hi_W(p01)));
            }
            if (c < D) {
                uint8_t tmp[128] __attribute__((aligned(128)));
                memset(tmp, 0, sizeof(tmp));
                memcpy(tmp, xr16 + c, 64u);
                HVX_Vector x0 = Q6_V_lo_W(hf_seq_f16_to_f32pair(*(const HVX_Vector *)tmp));
                s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
            }
        } else {
            for (; c < D4; c += 128u) {
                HVX_Vector x0 = hf_load_u(xr + c + 0u),  x1 = hf_load_u(xr + c + 32u);
                HVX_Vector x2 = hf_load_u(xr + c + 64u), x3 = hf_load_u(xr + c + 96u);
                s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
                s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vmpy_VsfVsf(x1, x1));
                s2 = Q6_Vsf_vadd_VsfVsf(s2, Q6_Vsf_vmpy_VsfVsf(x2, x2));
                s3 = Q6_Vsf_vadd_VsfVsf(s3, Q6_Vsf_vmpy_VsfVsf(x3, x3));
            }
            for (; c < D; c += 32u) {
                HVX_Vector x0 = hf_load_u(xr + c);
                s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
            }
        }
        const float sq = hf_hvx_hsum_f32(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(s0, s1), Q6_Vsf_vadd_VsfVsf(s2, s3)));
        const HVX_Vector v_inv = hf_vsplat_f32(hf_fast_rsqrtf(sq * inv_D + s->eps));

        uint16_t *dr16 = s->out_f16 + (size_t)r * D;
        const float *w = s->eff_w;
        c = 0u;
        if (s->a_is_f16) {
            for (; c < D4; c += 128u) {
                HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(xr16 + c + 0u));
                HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(xr16 + c + 64u));
                HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), v_inv), hf_load_u(w + c + 0u));
                HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), v_inv), hf_load_u(w + c + 32u));
                HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p23), v_inv), hf_load_u(w + c + 64u));
                HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p23), v_inv), hf_load_u(w + c + 96u));
                hf_store_u(dr16 + c + 0u,  hf_elem_f32pair_to_seq_f16_clamped(v0, v1));
                hf_store_u(dr16 + c + 64u, hf_elem_f32pair_to_seq_f16_clamped(v2, v3));
            }
            for (; c + 64u <= D; c += 64u) {
                HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(xr16 + c));
                HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), v_inv), hf_load_u(w + c + 0u));
                HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), v_inv), hf_load_u(w + c + 32u));
                hf_store_u(dr16 + c, hf_elem_f32pair_to_seq_f16_clamped(v0, v1));
            }
            if (c < D) {
                uint8_t tmp[128] __attribute__((aligned(128)));
                memset(tmp, 0, sizeof(tmp));
                memcpy(tmp, xr16 + c, 64u);
                HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(hf_seq_f16_to_f32pair(*(const HVX_Vector *)tmp)), v_inv), hf_load_u(w + c));
                *(HVX_Vector *)tmp = hf_elem_f32pair_to_seq_f16_clamped(v0, Q6_V_vzero());
                memcpy(dr16 + c, tmp, 64u);
            }
        } else {
            for (; c < D4; c += 128u) {
                HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c + 0u),  v_inv), hf_load_u(w + c + 0u));
                HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c + 32u), v_inv), hf_load_u(w + c + 32u));
                HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c + 64u), v_inv), hf_load_u(w + c + 64u));
                HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c + 96u), v_inv), hf_load_u(w + c + 96u));
                hf_store_u(dr16 + c + 0u,  hf_elem_f32pair_to_seq_f16_clamped(v0, v1));
                hf_store_u(dr16 + c + 64u, hf_elem_f32pair_to_seq_f16_clamped(v2, v3));
            }
            for (; c + 64u <= D; c += 64u) {
                HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c + 0u),  v_inv), hf_load_u(w + c + 0u));
                HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c + 32u), v_inv), hf_load_u(w + c + 32u));
                hf_store_u(dr16 + c, hf_elem_f32pair_to_seq_f16_clamped(v0, v1));
            }
            if (c < D) {
                HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(xr + c), v_inv), hf_load_u(w + c));
                uint8_t tmp[128] __attribute__((aligned(128)));
                *(HVX_Vector *)tmp = hf_elem_f32pair_to_seq_f16_clamped(v0, Q6_V_vzero());
                memcpy(dr16 + c, tmp, 64u);
            }
        }
    }
}

static int hf_op_dit_rmsnorm_mod(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    const uint32_t M = d->m, D = d->k;
    if (!M || !D || (D & 31u) != 0u || !d->va_a || !d->va_b || !d->va_c) return -70;
    float eps = 1e-5f;
    if (d->param[0]) memcpy(&eps, &d->param[0], 4u);
    if (!(eps > 0.0f)) eps = 1e-5f;
    const bool a_is_f16 = (d->flags & HF_FLAG_A_IS_F16_EXPLICIT) != 0u;
    const bool c_is_f16 = (d->flags & HF_FLAG_EXT_C_IS_F16) != 0u;
    hf_op70_ctx_t ctx = {
        .x        = (const float *)(uintptr_t)d->va_a,
        .x_f16    = (const uint16_t *)(uintptr_t)d->va_a,
        .eff_w    = (const float *)(uintptr_t)d->va_b,
        .out      = (float *)(uintptr_t)d->va_c,
        .out_f16  = (uint16_t *)(uintptr_t)d->va_c,
        .M        = M,
        .D        = D,
        .rcp_nth  = hf_elem_compute_rcp31(env->n_hvx),
        .inv_D    = hf_rcp_pos_f32_exact((float)D),
        .eps      = eps,
        .a_is_f16 = a_is_f16,
    };
    hf_hvx_fn fn = (c_is_f16 || a_is_f16) ? hf_hvx_op70_worker_f16 : hf_hvx_op70_worker_f32;
    const uint32_t iters = d->iters ? d->iters : 1u;
    for (uint32_t it = 0u; it < iters; ++it) {
        env->run_hvx(env, fn, &ctx);
    }
    if (st) {
        st->route_taken = HF_ROUTE_DIT_ELEM_HVX;
        st->ops_done    = (uint64_t)M * (uint64_t)D * 4ULL * iters;
        st->bytes_moved = (uint64_t)M * (uint64_t)D * ((a_is_f16 ? 2ULL : 4ULL) + (c_is_f16 ? 2ULL : 4ULL)) * iters;
    }
    return 0;
}

typedef struct {
    const float    *qkv;
    const uint16_t *qkv_f16;
    const float    *qn_w;
    const float    *kn_w;
    const float    *pe_cs;
    uint16_t       *Q_f16;
    uint16_t       *K_f16;
    uint16_t       *V_f16;
    uint32_t        M;
    uint32_t        H;
    uint32_t        D;
    uint32_t        m_chunk;
    uint32_t        n_mc;
    uint32_t        rcp_H;
    float           inv_D;
    float           q_mul;
    float           eps;
    bool            prepacked_v;
    bool            a_is_f16;
    bool            a_is_bf16;
} hf_op71_ctx_t;

static inline void hf_op71_transpose_w_split16(const HVX_Vector *__restrict__ in, uint32_t si,
                                               uint8_t *__restrict__ d0, uint8_t *__restrict__ d1,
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
        uint8_t *db = (j < 2u) ? (d0 + j * 1024u) : (d1 + (j - 2u) * 1024u);
        hf_store_u(db + 0u * 128u, Q6_V_lo_W(r0)); hf_store_u(db + 1u * 128u, Q6_V_hi_W(r0));
        hf_store_u(db + 2u * 128u, Q6_V_lo_W(r1)); hf_store_u(db + 3u * 128u, Q6_V_hi_W(r1));
        hf_store_u(db + 4u * 128u, Q6_V_lo_W(r2)); hf_store_u(db + 5u * 128u, Q6_V_hi_W(r2));
        hf_store_u(db + 6u * 128u, Q6_V_lo_W(r3)); hf_store_u(db + 7u * 128u, Q6_V_hi_W(r3));
    }
}

static __attribute__((noinline)) void hf_hvx_op71_worker_d128_unified(uint32_t ith, uint32_t nth, void *arg) {
    const hf_op71_ctx_t *s = (const hf_op71_ctx_t *)arg;
    const uint32_t M = s->M, H = s->H, lt_k = M >> 5;
    const size_t row_stride = (size_t)3u * H * 128u;
    const size_t k_off_base = (size_t)H * 128u;
    const size_t v_off_base = (size_t)2u * H * 128u;
    const size_t head_stride_f16 = (size_t)M * 128u;
    const float  inv_Df = 1.0f / 128.0f;
    const HVX_Vector v_qmul = hf_vsplat_f32(s->q_mul);
    const bool prepack = s->prepacked_v;
    const bool is_bf16 = s->a_is_bf16;
    const bool is_f16  = s->a_is_f16;

    const HVX_VectorPair qnp0 = Q6_W_vdeal_VVR(
        Q6_Vsf_vmpy_VsfVsf(hf_load_u(s->qn_w + 32u), v_qmul),
        Q6_Vsf_vmpy_VsfVsf(hf_load_u(s->qn_w + 0u),  v_qmul), -4);
    const HVX_VectorPair qnp1 = Q6_W_vdeal_VVR(
        Q6_Vsf_vmpy_VsfVsf(hf_load_u(s->qn_w + 96u), v_qmul),
        Q6_Vsf_vmpy_VsfVsf(hf_load_u(s->qn_w + 64u), v_qmul), -4);
    const HVX_Vector qne0 = Q6_V_lo_W(qnp0), qno0 = Q6_V_hi_W(qnp0);
    const HVX_Vector qne1 = Q6_V_lo_W(qnp1), qno1 = Q6_V_hi_W(qnp1);

    const HVX_VectorPair knp0 = Q6_W_vdeal_VVR(hf_load_u(s->kn_w + 32u), hf_load_u(s->kn_w + 0u),  -4);
    const HVX_VectorPair knp1 = Q6_W_vdeal_VVR(hf_load_u(s->kn_w + 96u), hf_load_u(s->kn_w + 64u), -4);
    const HVX_Vector kne0 = Q6_V_lo_W(knp0), kno0 = Q6_V_hi_W(knp0);
    const HVX_Vector kne1 = Q6_V_lo_W(knp1), kno1 = Q6_V_hi_W(knp1);

    HVX_Vector v_tile[64] __attribute__((aligned(128)));
    HVX_Vector v_tmp[32]  __attribute__((aligned(128)));

    const uint32_t total_tasks = s->n_mc * H;
    const uint32_t qkv_elem_b  = (is_f16 || is_bf16) ? 2u : 4u;
    const uint32_t qkv_w_b     = 128u * qkv_elem_b;
    const uint32_t qkv_str_b   = (uint32_t)(k_off_base * qkv_elem_b);

    for (uint32_t task = ith; task < total_tasks; task += nth) {
        const uint32_t mc = hf_elem_div_mul31(task, s->rcp_H);
        const uint32_t h  = task - mc * H;
        const uint32_t m0 = mc * s->m_chunk;
        const uint32_t m1 = HF_MIN(M, m0 + s->m_chunk);

        const size_t h_off = (size_t)h * 128u;
        uint16_t *dq_base = s->Q_f16 + (size_t)h * head_stride_f16;
        uint16_t *dk_base = s->K_f16 + (size_t)h * head_stride_f16;
        uint16_t *dv_base = s->V_f16 + (size_t)h * head_stride_f16;
        uint8_t  *dv_pack = ((uint8_t *)s->V_f16) + (size_t)h * 4u * lt_k * 2048u;

        if (m0 < m1 && qkv_str_b <= 65535u) {
            const uint8_t *pf0 = (is_f16 || is_bf16)
                ? (const uint8_t *)(s->qkv_f16 + (size_t)m0 * row_stride + h_off)
                : (const uint8_t *)(s->qkv     + (size_t)m0 * row_stride + h_off);
            hf_l2fetch_2d(pf0, qkv_w_b, qkv_str_b, 3u);
        }

        for (uint32_t m = m0; m < m1; ++m) {
            const float *pe = s->pe_cs + (size_t)m * 128u;
            if (m + 2u < m1 && qkv_str_b <= 65535u) {
                const uint8_t *pfn = (is_f16 || is_bf16)
                    ? (const uint8_t *)(s->qkv_f16 + (size_t)(m + 2u) * row_stride + h_off)
                    : (const uint8_t *)(s->qkv     + (size_t)(m + 2u) * row_stride + h_off);
                hf_l2fetch_2d(pfn, qkv_w_b, qkv_str_b, 3u);
            }

            HVX_Vector q0, q1, q2, q3, k0, k1, k2, k3;
            HVX_Vector vh0, vh1;
            if (is_bf16) {
                const uint16_t *row16 = s->qkv_f16 + (size_t)m * row_stride + h_off;
                HVX_VectorPair vp_a = hf_seq_bf16_to_f32pair(hf_load_u(row16 + v_off_base + 0u));
                HVX_VectorPair vp_b = hf_seq_bf16_to_f32pair(hf_load_u(row16 + v_off_base + 64u));
                vh0 = hf_elem_f32pair_to_seq_f16_clamped(Q6_V_lo_W(vp_a), Q6_V_hi_W(vp_a));
                vh1 = hf_elem_f32pair_to_seq_f16_clamped(Q6_V_lo_W(vp_b), Q6_V_hi_W(vp_b));
                HVX_VectorPair qp_a = hf_seq_bf16_to_f32pair(hf_load_u(row16 + 0u));
                HVX_VectorPair qp_b = hf_seq_bf16_to_f32pair(hf_load_u(row16 + 64u));
                HVX_VectorPair kp_a = hf_seq_bf16_to_f32pair(hf_load_u(row16 + k_off_base + 0u));
                HVX_VectorPair kp_b = hf_seq_bf16_to_f32pair(hf_load_u(row16 + k_off_base + 64u));
                q0 = Q6_V_lo_W(qp_a); q1 = Q6_V_hi_W(qp_a); q2 = Q6_V_lo_W(qp_b); q3 = Q6_V_hi_W(qp_b);
                k0 = Q6_V_lo_W(kp_a); k1 = Q6_V_hi_W(kp_a); k2 = Q6_V_lo_W(kp_b); k3 = Q6_V_hi_W(kp_b);
            } else if (is_f16) {
                const uint16_t *row16 = s->qkv_f16 + (size_t)m * row_stride + h_off;
                vh0 = hf_load_u(row16 + v_off_base + 0u);
                vh1 = hf_load_u(row16 + v_off_base + 64u);
                HVX_VectorPair qp_a = hf_seq_f16_to_f32pair(hf_load_u(row16 + 0u));
                HVX_VectorPair qp_b = hf_seq_f16_to_f32pair(hf_load_u(row16 + 64u));
                HVX_VectorPair kp_a = hf_seq_f16_to_f32pair(hf_load_u(row16 + k_off_base + 0u));
                HVX_VectorPair kp_b = hf_seq_f16_to_f32pair(hf_load_u(row16 + k_off_base + 64u));
                q0 = Q6_V_lo_W(qp_a); q1 = Q6_V_hi_W(qp_a); q2 = Q6_V_lo_W(qp_b); q3 = Q6_V_hi_W(qp_b);
                k0 = Q6_V_lo_W(kp_a); k1 = Q6_V_hi_W(kp_a); k2 = Q6_V_lo_W(kp_b); k3 = Q6_V_hi_W(kp_b);
            } else {
                const float *row = s->qkv + (size_t)m * row_stride + h_off;
                vh0 = hf_elem_f32pair_to_seq_f16_clamped(hf_load_u(row + v_off_base + 0u),  hf_load_u(row + v_off_base + 32u));
                vh1 = hf_elem_f32pair_to_seq_f16_clamped(hf_load_u(row + v_off_base + 64u), hf_load_u(row + v_off_base + 96u));
                q0 = hf_load_u(row + 0u);  q1 = hf_load_u(row + 32u);
                q2 = hf_load_u(row + 64u); q3 = hf_load_u(row + 96u);
                k0 = hf_load_u(row + k_off_base + 0u);  k1 = hf_load_u(row + k_off_base + 32u);
                k2 = hf_load_u(row + k_off_base + 64u); k3 = hf_load_u(row + k_off_base + 96u);
            }

            if (prepack) {
                const uint32_t kk = m & 31u;
                v_tile[2u * kk + 0u] = vh0;
                v_tile[2u * kk + 1u] = vh1;
                if (kk == 31u) {
                    const uint32_t t = m >> 5;
                    hf_op71_transpose_w_split16(v_tile + 0u, 2u,
                                                dv_pack + ((size_t)0u * lt_k + t) * 2048u,
                                                dv_pack + ((size_t)1u * lt_k + t) * 2048u, v_tmp);
                    hf_op71_transpose_w_split16(v_tile + 1u, 2u,
                                                dv_pack + ((size_t)2u * lt_k + t) * 2048u,
                                                dv_pack + ((size_t)3u * lt_k + t) * 2048u, v_tmp);
                }
            } else {
                uint16_t *dv = dv_base + (size_t)m * 128u;
                hf_store_u(dv + 0u,  vh0);
                hf_store_u(dv + 64u, vh1);
            }

            HVX_Vector qp01 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q0, q0), Q6_Vsf_vmpy_VsfVsf(q1, q1));
            HVX_Vector qp23 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q2, q2), Q6_Vsf_vmpy_VsfVsf(q3, q3));
            HVX_Vector kp01 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(k0, k0), Q6_Vsf_vmpy_VsfVsf(k1, k1));
            HVX_Vector kp23 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(k2, k2), Q6_Vsf_vmpy_VsfVsf(k3, k3));

            const HVX_Vector v_iq = hf_vsplat_f32(hf_fast_rsqrtf(hf_hvx_hsum_f32(Q6_Vsf_vadd_VsfVsf(qp01, qp23)) * inv_Df + s->eps));
            const HVX_Vector v_ik = hf_vsplat_f32(hf_fast_rsqrtf(hf_hvx_hsum_f32(Q6_Vsf_vadd_VsfVsf(kp01, kp23)) * inv_Df + s->eps));

            const HVX_VectorPair pep0 = Q6_W_vdeal_VVR(hf_load_u(pe + 32u), hf_load_u(pe + 0u),  -4);
            const HVX_VectorPair pep1 = Q6_W_vdeal_VVR(hf_load_u(pe + 96u), hf_load_u(pe + 64u), -4);
            const HVX_Vector vc0 = Q6_V_lo_W(pep0), vs0 = Q6_V_hi_W(pep0);
            const HVX_Vector vc1 = Q6_V_lo_W(pep1), vs1 = Q6_V_hi_W(pep1);

            const HVX_VectorPair qp0 = Q6_W_vdeal_VVR(q1, q0, -4), qp1 = Q6_W_vdeal_VVR(q3, q2, -4);
            const HVX_VectorPair kp0 = Q6_W_vdeal_VVR(k1, k0, -4), kp1 = Q6_W_vdeal_VVR(k3, k2, -4);

            HVX_Vector qa0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(qp0), v_iq), qne0);
            HVX_Vector qb0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(qp0), v_iq), qno0);
            HVX_Vector ka0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(kp0), v_ik), kne0);
            HVX_Vector kb0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(kp0), v_ik), kno0);

            HVX_Vector qa1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(qp1), v_iq), qne1);
            HVX_Vector qb1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(qp1), v_iq), qno1);
            HVX_Vector ka1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(kp1), v_ik), kne1);
            HVX_Vector kb1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(kp1), v_ik), kno1);

            HVX_Vector qoe0 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qa0, vc0), Q6_Vsf_vmpy_VsfVsf(qb0, vs0));
            HVX_Vector qoo0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qa0, vs0), Q6_Vsf_vmpy_VsfVsf(qb0, vc0));
            HVX_Vector koe0 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ka0, vc0), Q6_Vsf_vmpy_VsfVsf(kb0, vs0));
            HVX_Vector koo0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ka0, vs0), Q6_Vsf_vmpy_VsfVsf(kb0, vc0));

            HVX_Vector qoe1 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qa1, vc1), Q6_Vsf_vmpy_VsfVsf(qb1, vs1));
            HVX_Vector qoo1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qa1, vs1), Q6_Vsf_vmpy_VsfVsf(qb1, vc1));
            HVX_Vector koe1 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ka1, vc1), Q6_Vsf_vmpy_VsfVsf(kb1, vs1));
            HVX_Vector koo1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ka1, vs1), Q6_Vsf_vmpy_VsfVsf(kb1, vc1));

            uint16_t *dq = dq_base + (size_t)m * 128u;
            uint16_t *dk = dk_base + (size_t)m * 128u;
            hf_store_u(dq + 0u,  hf_elem_evenodd_to_seq_f16(qoe0, qoo0));
            hf_store_u(dq + 64u, hf_elem_evenodd_to_seq_f16(qoe1, qoo1));
            hf_store_u(dk + 0u,  hf_elem_evenodd_to_seq_f16(koe0, koo0));
            hf_store_u(dk + 64u, hf_elem_evenodd_to_seq_f16(koe1, koo1));
        }
    }
}

static __attribute__((noinline)) void hf_hvx_op71_worker_gen(uint32_t ith, uint32_t nth, void *arg) {
    const hf_op71_ctx_t *s = (const hf_op71_ctx_t *)arg;
    const uint32_t M = s->M, H = s->H, D = s->D;
    const size_t row_stride = (size_t)3u * H * D;
    const size_t k_off_base = (size_t)H * D;
    const size_t v_off_base = (size_t)2u * H * D;
    const size_t head_stride_f16 = (size_t)M * D;
    const float  inv_Df = s->inv_D;
    const HVX_Vector v_qmul = hf_vsplat_f32(s->q_mul);
    const uint32_t total_tasks = s->n_mc * H;

    for (uint32_t task = ith; task < total_tasks; task += nth) {
        const uint32_t mc = hf_elem_div_mul31(task, s->rcp_H);
        const uint32_t h  = task - mc * H;
        const uint32_t m0 = mc * s->m_chunk;
        const uint32_t m1 = HF_MIN(M, m0 + s->m_chunk);
        const size_t h_off = (size_t)h * D;
        uint16_t *dq_base = s->Q_f16 + (size_t)h * head_stride_f16;
        uint16_t *dk_base = s->K_f16 + (size_t)h * head_stride_f16;
        uint16_t *dv_base = s->V_f16 + (size_t)h * head_stride_f16;

        for (uint32_t m = m0; m < m1; ++m) {
            const float *pe = s->pe_cs + (size_t)m * D;
            const float    *rq = s->qkv + (size_t)m * row_stride + h_off;
            const float    *rk = rq + k_off_base;
            const float    *rv = rq + v_off_base;
            const uint16_t *rq16 = s->qkv_f16 + (size_t)m * row_stride + h_off;
            const uint16_t *rk16 = rq16 + k_off_base;
            const uint16_t *rv16 = rq16 + v_off_base;

            HVX_Vector sq_v = Q6_V_vzero(), sk_v = Q6_V_vzero();
            for (uint32_t d = 0u; d < D; d += 64u) {
                if (s->a_is_bf16) {
                    HVX_VectorPair q01 = hf_seq_bf16_to_f32pair(hf_load_u(rq16 + d));
                    HVX_VectorPair k01 = hf_seq_bf16_to_f32pair(hf_load_u(rk16 + d));
                    HVX_VectorPair v01 = hf_seq_bf16_to_f32pair(hf_load_u(rv16 + d));
                    sq_v = Q6_Vsf_vadd_VsfVsf(sq_v, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(q01), Q6_V_lo_W(q01)),
                                                                       Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(q01), Q6_V_hi_W(q01))));
                    sk_v = Q6_Vsf_vadd_VsfVsf(sk_v, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(k01), Q6_V_lo_W(k01)),
                                                                       Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(k01), Q6_V_hi_W(k01))));
                    hf_store_u(dv_base + (size_t)m * D + d, hf_elem_f32pair_to_seq_f16_clamped(Q6_V_lo_W(v01), Q6_V_hi_W(v01)));
                } else if (s->a_is_f16) {
                    HVX_VectorPair q01 = hf_seq_f16_to_f32pair(hf_load_u(rq16 + d));
                    HVX_VectorPair k01 = hf_seq_f16_to_f32pair(hf_load_u(rk16 + d));
                    sq_v = Q6_Vsf_vadd_VsfVsf(sq_v, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(q01), Q6_V_lo_W(q01)),
                                                                       Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(q01), Q6_V_hi_W(q01))));
                    sk_v = Q6_Vsf_vadd_VsfVsf(sk_v, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(k01), Q6_V_lo_W(k01)),
                                                                       Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(k01), Q6_V_hi_W(k01))));
                    hf_store_u(dv_base + (size_t)m * D + d, hf_load_u(rv16 + d));
                } else {
                    HVX_Vector q0 = hf_load_u(rq + d), q1 = hf_load_u(rq + d + 32u);
                    HVX_Vector k0 = hf_load_u(rk + d), k1 = hf_load_u(rk + d + 32u);
                    sq_v = Q6_Vsf_vadd_VsfVsf(sq_v, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(q0, q0), Q6_Vsf_vmpy_VsfVsf(q1, q1)));
                    sk_v = Q6_Vsf_vadd_VsfVsf(sk_v, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(k0, k0), Q6_Vsf_vmpy_VsfVsf(k1, k1)));
                    hf_store_u(dv_base + (size_t)m * D + d, hf_elem_f32pair_to_seq_f16_clamped(hf_load_u(rv + d), hf_load_u(rv + d + 32u)));
                }
            }
            const HVX_Vector v_iq = Q6_Vsf_vmpy_VsfVsf(hf_vsplat_f32(hf_fast_rsqrtf(hf_hvx_hsum_f32(sq_v) * inv_Df + s->eps)), v_qmul);
            const HVX_Vector v_ik = hf_vsplat_f32(hf_fast_rsqrtf(hf_hvx_hsum_f32(sk_v) * inv_Df + s->eps));

            for (uint32_t d = 0u; d < D; d += 64u) {
                const HVX_VectorPair pep = Q6_W_vdeal_VVR(hf_load_u(pe + d + 32u), hf_load_u(pe + d), -4);
                const HVX_Vector vc = Q6_V_lo_W(pep), vs = Q6_V_hi_W(pep);
                const HVX_VectorPair qnp = Q6_W_vdeal_VVR(hf_load_u(s->qn_w + d + 32u), hf_load_u(s->qn_w + d), -4);
                const HVX_VectorPair knp = Q6_W_vdeal_VVR(hf_load_u(s->kn_w + d + 32u), hf_load_u(s->kn_w + d), -4);
                HVX_Vector qv0, qv1, kv0, kv1;
                if (s->a_is_bf16) {
                    HVX_VectorPair q01 = hf_seq_bf16_to_f32pair(hf_load_u(rq16 + d));
                    HVX_VectorPair k01 = hf_seq_bf16_to_f32pair(hf_load_u(rk16 + d));
                    qv0 = Q6_V_lo_W(q01); qv1 = Q6_V_hi_W(q01);
                    kv0 = Q6_V_lo_W(k01); kv1 = Q6_V_hi_W(k01);
                } else if (s->a_is_f16) {
                    HVX_VectorPair q01 = hf_seq_f16_to_f32pair(hf_load_u(rq16 + d));
                    HVX_VectorPair k01 = hf_seq_f16_to_f32pair(hf_load_u(rk16 + d));
                    qv0 = Q6_V_lo_W(q01); qv1 = Q6_V_hi_W(q01);
                    kv0 = Q6_V_lo_W(k01); kv1 = Q6_V_hi_W(k01);
                } else {
                    qv0 = hf_load_u(rq + d); qv1 = hf_load_u(rq + d + 32u);
                    kv0 = hf_load_u(rk + d); kv1 = hf_load_u(rk + d + 32u);
                }
                const HVX_VectorPair qp = Q6_W_vdeal_VVR(qv1, qv0, -4);
                HVX_Vector qa  = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(qp), v_iq), Q6_V_lo_W(qnp));
                HVX_Vector qb  = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(qp), v_iq), Q6_V_hi_W(qnp));
                HVX_Vector qoe = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qa, vc), Q6_Vsf_vmpy_VsfVsf(qb, vs));
                HVX_Vector qoo = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qa, vs), Q6_Vsf_vmpy_VsfVsf(qb, vc));
                hf_store_u(dq_base + (size_t)m * D + d, hf_elem_evenodd_to_seq_f16(qoe, qoo));

                const HVX_VectorPair kp = Q6_W_vdeal_VVR(kv1, kv0, -4);
                HVX_Vector ka  = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(kp), v_ik), Q6_V_lo_W(knp));
                HVX_Vector kb  = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(kp), v_ik), Q6_V_hi_W(knp));
                HVX_Vector koe = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ka, vc), Q6_Vsf_vmpy_VsfVsf(kb, vs));
                HVX_Vector koo = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ka, vs), Q6_Vsf_vmpy_VsfVsf(kb, vc));
                hf_store_u(dk_base + (size_t)m * D + d, hf_elem_evenodd_to_seq_f16(koe, koo));
            }
        }
    }
}

static int hf_op_dit_qkv_norm_rope_f16(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    const uint32_t M = d->m, H = d->param[0], D = d->param[1];
    if (!M || !H || !D || (D & 63u) != 0u || !d->va_a || !d->va_b || !d->va_scale || !d->va_fold ||
        !d->va_c || !d->va_b2 || !d->va_b3) {
        return -71;
    }
    float q_mul = 1.0f, eps = 1e-6f;
    if (d->param[2]) memcpy(&q_mul, &d->param[2], 4u);
    if (d->param[3]) memcpy(&eps,   &d->param[3], 4u);
    if (!(eps > 0.0f)) eps = 1e-6f;

    const bool prepacked_v = (d->flags & HF_FLAG_EXT_ATTN_PREPACKED_V) != 0u;
    const bool a_is_bf16   = (d->flags & HF_FLAG_EXT_QKV_BF16) != 0u;
    const bool a_is_f16    = (!a_is_bf16) && ((d->flags & HF_FLAG_A_IS_F16_EXPLICIT) != 0u);
    if (prepacked_v && (D != 128u || (M & 31u) != 0u)) {
        return -711;
    }

    uint32_t m_chunk = 128u;
    if (M <= 128u) {
        m_chunk = (M >= 64u && !prepacked_v) ? 64u : M;
    }

    uint32_t n_mc;
    if (m_chunk == 128u)     n_mc = (M + 127u) >> 7;
    else if (m_chunk == 64u) n_mc = (M + 63u) >> 6;
    else                     n_mc = 1u;

    hf_op71_ctx_t ctx = {
        .qkv         = (const float *)(uintptr_t)d->va_a,
        .qkv_f16     = (const uint16_t *)(uintptr_t)d->va_a,
        .qn_w        = (const float *)(uintptr_t)d->va_b,
        .kn_w        = (const float *)(uintptr_t)d->va_scale,
        .pe_cs       = (const float *)(uintptr_t)d->va_fold,
        .Q_f16       = (uint16_t *)(uintptr_t)d->va_c,
        .K_f16       = (uint16_t *)(uintptr_t)d->va_b2,
        .V_f16       = (uint16_t *)(uintptr_t)d->va_b3,
        .M           = M,
        .H           = H,
        .D           = D,
        .m_chunk     = m_chunk,
        .n_mc        = n_mc,
        .rcp_H       = hf_elem_compute_rcp31(H),
        .inv_D       = hf_rcp_pos_f32_exact((float)D),
        .q_mul       = q_mul,
        .eps         = eps,
        .prepacked_v = prepacked_v,
        .a_is_f16    = a_is_f16,
        .a_is_bf16   = a_is_bf16,
    };
    hf_hvx_fn fn = (D == 128u) ? hf_hvx_op71_worker_d128_unified : hf_hvx_op71_worker_gen;
    const uint32_t iters = d->iters ? d->iters : 1u;
    for (uint32_t it = 0u; it < iters; ++it) {
        env->run_hvx(env, fn, &ctx);
    }
    if (st) {
        st->route_taken = HF_ROUTE_DIT_ELEM_HVX;
        st->ops_done    = (uint64_t)M * (uint64_t)H * (uint64_t)D * 14ULL * iters;
        st->bytes_moved = (uint64_t)M * (uint64_t)H * (uint64_t)D * ((a_is_f16 || a_is_bf16) ? 12ULL : 18ULL) * iters;
        st->extra[0]    = m_chunk;
        st->extra[1]    = n_mc;
    }
    return 0;
}

#ifndef HF_FLAG_V6X_X_IS_BF16
#define HF_FLAG_V6X_X_IS_BF16 (1u << 17)
#endif

static inline HVX_Vector hf_elem_postnorm_res_vec_ieee(
    HVX_Vector y, HVX_Vector v_invy, HVX_Vector w, HVX_Vector res, bool gate_only
) {
    HVX_Vector ys = gate_only ? y : Q6_Vsf_vmpy_VsfVsf(y, v_invy);
    return Q6_Vsf_vadd_VsfVsf(res, Q6_Vsf_vmpy_VsfVsf(ys, w));
}

typedef struct {
    const float    *branch;
    const uint16_t *branch_f16;
    const float    *x_res;
    const uint16_t *x_res_bf16;
    const float    *eff_w;
    float          *x_out;
    uint16_t       *x_out_bf16;
    const float    *eff_w2;
    float          *next_out;
    uint16_t       *next_out_f16;
    uint32_t        M;
    uint32_t        D;
    uint32_t        rcp_nth;
    uint32_t        trim_start;
    uint32_t        trim_end;
    float           inv_D;
    float           eps;
    float           eps2;
    bool            fuse_next;
    bool            a_is_f16;
    bool            next_is_f16;
    bool            gate_only;
    bool            x_is_bf16;
} hf_op72_ctx_t;

static __attribute__((noinline)) void hf_hvx_op72_worker_f32(uint32_t ith, uint32_t nth, void *arg) {
    const hf_op72_ctx_t *s = (const hf_op72_ctx_t *)arg;
    const uint32_t r0 = (ith == 0u) ? 0u : hf_elem_div_mul31(s->M * ith, s->rcp_nth);
    const uint32_t r1 = (ith + 1u >= nth) ? s->M : hf_elem_div_mul31(s->M * (ith + 1u), s->rcp_nth);
    const uint32_t D  = s->D;
    const uint32_t D4 = D & ~127u;
    const uint32_t row_bytes = D * 4u;
    const float    inv_D = s->inv_D;

    if (r0 < r1) {
        hf_l2fetch_1d(s->branch + (size_t)r0 * D, row_bytes);
    }
    for (uint32_t r = r0; r < r1; ++r) {
        const float *yr = s->branch + (size_t)r * D;
        const float *rr = s->x_res  + (size_t)r * D;
        float       *dr = s->x_out  + (size_t)r * D;
        hf_l2fetch_1d(rr, row_bytes);

        float inv_y = 1.0f;
        if (!s->gate_only) {
            HVX_Vector s0 = Q6_V_vzero(), c0 = Q6_V_vzero();
            HVX_Vector s1 = Q6_V_vzero(), c1 = Q6_V_vzero();
            uint32_t c = 0u;
            for (; c < D4; c += 128u) {
                HVX_Vector y0 = hf_load_u(yr + c + 0u),  y1 = hf_load_u(yr + c + 32u);
                HVX_Vector y2 = hf_load_u(yr + c + 64u), y3 = hf_load_u(yr + c + 96u);
                hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, y0), Q6_Vsf_vmpy_VsfVsf(y1, y1)), &s0, &c0);
                hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y2, y2), Q6_Vsf_vmpy_VsfVsf(y3, y3)), &s1, &c1);
            }
            for (; c < D; c += 32u) {
                HVX_Vector y0 = hf_load_u(yr + c);
                hf_hvx_twosum_acc(Q6_Vsf_vmpy_VsfVsf(y0, y0), &s0, &c0);
            }
            const float mean_y = hf_elem_hsum_dd2_mean_f32(s0, c0, s1, c1, inv_D);
            inv_y = hf_fast_rsqrtf(mean_y + s->eps);
        }
        const HVX_Vector v_invy = hf_vsplat_f32(inv_y);

        if (r + 1u < r1) {
            hf_l2fetch_1d(yr + D, row_bytes);
        }

        const bool do_next = s->fuse_next && (r >= s->trim_start) && (r < s->trim_end);
        const float *w = s->eff_w;
        uint32_t c = 0u;

        if (!do_next) {
            for (; c < D4; c += 128u) {
                HVX_Vector m0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 0u),  v_invy), hf_load_u(w + c + 0u));
                HVX_Vector m1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 32u), v_invy), hf_load_u(w + c + 32u));
                HVX_Vector m2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 64u), v_invy), hf_load_u(w + c + 64u));
                HVX_Vector m3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 96u), v_invy), hf_load_u(w + c + 96u));
                hf_store_u(dr + c + 0u,  Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 0u),  m0));
                hf_store_u(dr + c + 32u, Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 32u), m1));
                hf_store_u(dr + c + 64u, Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 64u), m2));
                hf_store_u(dr + c + 96u, Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 96u), m3));
            }
            for (; c < D; c += 32u) {
                HVX_Vector m0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c), v_invy), hf_load_u(w + c));
                hf_store_u(dr + c, Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c), m0));
            }
        } else {
            HVX_Vector bs0 = Q6_V_vzero(), bs1 = Q6_V_vzero(), bs2 = Q6_V_vzero(), bs3 = Q6_V_vzero();
            for (; c < D4; c += 128u) {
                HVX_Vector m0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 0u),  v_invy), hf_load_u(w + c + 0u));
                HVX_Vector m1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 32u), v_invy), hf_load_u(w + c + 32u));
                HVX_Vector m2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 64u), v_invy), hf_load_u(w + c + 64u));
                HVX_Vector m3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 96u), v_invy), hf_load_u(w + c + 96u));
                HVX_Vector x0 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 0u),  m0);
                HVX_Vector x1 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 32u), m1);
                HVX_Vector x2 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 64u), m2);
                HVX_Vector x3 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 96u), m3);
                hf_store_u(dr + c + 0u,  x0); hf_store_u(dr + c + 32u, x1);
                hf_store_u(dr + c + 64u, x2); hf_store_u(dr + c + 96u, x3);
                bs0 = Q6_Vsf_vadd_VsfVsf(bs0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
                bs1 = Q6_Vsf_vadd_VsfVsf(bs1, Q6_Vsf_vmpy_VsfVsf(x1, x1));
                bs2 = Q6_Vsf_vadd_VsfVsf(bs2, Q6_Vsf_vmpy_VsfVsf(x2, x2));
                bs3 = Q6_Vsf_vadd_VsfVsf(bs3, Q6_Vsf_vmpy_VsfVsf(x3, x3));
            }
            for (; c < D; c += 32u) {
                HVX_Vector m0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c), v_invy), hf_load_u(w + c));
                HVX_Vector x0 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c), m0);
                hf_store_u(dr + c, x0);
                bs0 = Q6_Vsf_vadd_VsfVsf(bs0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
            }
            const float sq_x = hf_hvx_hsum_f32(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(bs0, bs1), Q6_Vsf_vadd_VsfVsf(bs2, bs3)));
            const HVX_Vector v_invx = hf_vsplat_f32(hf_fast_rsqrtf(sq_x * inv_D + s->eps2));
            float *nr = s->next_out + (size_t)(r - s->trim_start) * D;
            const float *w2 = s->eff_w2;
            c = 0u;
            for (; c < D4; c += 128u) {
                hf_store_u(nr + c + 0u,  Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 0u),  v_invx), hf_load_u(w2 + c + 0u)));
                hf_store_u(nr + c + 32u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 32u), v_invx), hf_load_u(w2 + c + 32u)));
                hf_store_u(nr + c + 64u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 64u), v_invx), hf_load_u(w2 + c + 64u)));
                hf_store_u(nr + c + 96u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 96u), v_invx), hf_load_u(w2 + c + 96u)));
            }
            for (; c < D; c += 32u) {
                hf_store_u(nr + c, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c), v_invx), hf_load_u(w2 + c)));
            }
        }
    }
}

static __attribute__((noinline)) void hf_hvx_op72_worker_f16(uint32_t ith, uint32_t nth, void *arg) {
    const hf_op72_ctx_t *s = (const hf_op72_ctx_t *)arg;
    const uint32_t r0 = (ith == 0u) ? 0u : hf_elem_div_mul31(s->M * ith, s->rcp_nth);
    const uint32_t r1 = (ith + 1u >= nth) ? s->M : hf_elem_div_mul31(s->M * (ith + 1u), s->rcp_nth);
    const uint32_t D  = s->D;
    const uint32_t D4 = D & ~127u;
    const uint32_t row_bytes    = D * 4u;
    const uint32_t branch_bytes = s->a_is_f16 ? (D * 2u) : row_bytes;
    const float    inv_D = s->inv_D;

    if (r0 < r1) {
        if (s->a_is_f16) hf_l2fetch_1d(s->branch_f16 + (size_t)r0 * D, branch_bytes);
        else             hf_l2fetch_1d(s->branch     + (size_t)r0 * D, branch_bytes);
    }
    for (uint32_t r = r0; r < r1; ++r) {
        const float    *yr   = s->branch     + (size_t)r * D;
        const uint16_t *yr16 = s->branch_f16 + (size_t)r * D;
        const float    *rr   = s->x_res      + (size_t)r * D;
        float          *dr   = s->x_out      + (size_t)r * D;
        hf_l2fetch_1d(rr, row_bytes);

        float inv_y = 1.0f;
        if (!s->gate_only) {
            HVX_Vector s0 = Q6_V_vzero(), c0 = Q6_V_vzero();
            HVX_Vector s1 = Q6_V_vzero(), c1 = Q6_V_vzero();
            uint32_t c = 0u;
            if (s->a_is_f16) {
                for (; c < D4; c += 128u) {
                    HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c + 0u));
                    HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c + 64u));
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), Q6_V_lo_W(p01)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), Q6_V_hi_W(p01))), &s0, &c0);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p23), Q6_V_lo_W(p23)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p23), Q6_V_hi_W(p23))), &s1, &c1);
                }
                for (; c + 64u <= D; c += 64u) {
                    HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c));
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), Q6_V_lo_W(p01)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), Q6_V_hi_W(p01))), &s0, &c0);
                }
                if (c < D) {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    memset(tmp, 0, sizeof(tmp));
                    memcpy(tmp, yr16 + c, 64u);
                    HVX_Vector y0 = Q6_V_lo_W(hf_seq_f16_to_f32pair(*(const HVX_Vector *)tmp));
                    hf_hvx_twosum_acc(Q6_Vsf_vmpy_VsfVsf(y0, y0), &s0, &c0);
                }
            } else {
                for (; c < D4; c += 128u) {
                    HVX_Vector y0 = hf_load_u(yr + c + 0u),  y1 = hf_load_u(yr + c + 32u);
                    HVX_Vector y2 = hf_load_u(yr + c + 64u), y3 = hf_load_u(yr + c + 96u);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, y0), Q6_Vsf_vmpy_VsfVsf(y1, y1)), &s0, &c0);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y2, y2), Q6_Vsf_vmpy_VsfVsf(y3, y3)), &s1, &c1);
                }
                for (; c < D; c += 32u) {
                    HVX_Vector y0 = hf_load_u(yr + c);
                    hf_hvx_twosum_acc(Q6_Vsf_vmpy_VsfVsf(y0, y0), &s0, &c0);
                }
            }
            const float mean_y = hf_elem_hsum_dd2_mean_f32(s0, c0, s1, c1, inv_D);
            inv_y = hf_fast_rsqrtf(mean_y + s->eps);
        }
        const HVX_Vector v_invy = hf_vsplat_f32(inv_y);

        if (r + 1u < r1) {
            if (s->a_is_f16) hf_l2fetch_1d(yr16 + D, branch_bytes);
            else             hf_l2fetch_1d(yr   + D, branch_bytes);
        }

        const bool do_next = s->fuse_next && (r >= s->trim_start) && (r < s->trim_end);
        const float *w = s->eff_w;
        HVX_Vector bs0 = Q6_V_vzero(), bs1 = Q6_V_vzero(), bs2 = Q6_V_vzero(), bs3 = Q6_V_vzero();
        uint32_t c = 0u;

        if (s->a_is_f16) {
            for (; c < D4; c += 128u) {
                HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c + 0u));
                HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c + 64u));
                HVX_Vector x0 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 0u),  Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), v_invy), hf_load_u(w + c + 0u)));
                HVX_Vector x1 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 32u), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), v_invy), hf_load_u(w + c + 32u)));
                HVX_Vector x2 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 64u), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p23), v_invy), hf_load_u(w + c + 64u)));
                HVX_Vector x3 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 96u), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p23), v_invy), hf_load_u(w + c + 96u)));
                hf_store_u(dr + c + 0u,  x0); hf_store_u(dr + c + 32u, x1);
                hf_store_u(dr + c + 64u, x2); hf_store_u(dr + c + 96u, x3);
                if (do_next) {
                    bs0 = Q6_Vsf_vadd_VsfVsf(bs0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
                    bs1 = Q6_Vsf_vadd_VsfVsf(bs1, Q6_Vsf_vmpy_VsfVsf(x1, x1));
                    bs2 = Q6_Vsf_vadd_VsfVsf(bs2, Q6_Vsf_vmpy_VsfVsf(x2, x2));
                    bs3 = Q6_Vsf_vadd_VsfVsf(bs3, Q6_Vsf_vmpy_VsfVsf(x3, x3));
                }
            }
            for (; c + 64u <= D; c += 64u) {
                HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c));
                HVX_Vector x0 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 0u),  Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), v_invy), hf_load_u(w + c + 0u)));
                HVX_Vector x1 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 32u), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), v_invy), hf_load_u(w + c + 32u)));
                hf_store_u(dr + c + 0u,  x0); hf_store_u(dr + c + 32u, x1);
                if (do_next) {
                    bs0 = Q6_Vsf_vadd_VsfVsf(bs0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
                    bs1 = Q6_Vsf_vadd_VsfVsf(bs1, Q6_Vsf_vmpy_VsfVsf(x1, x1));
                }
            }
            if (c < D) {
                uint8_t tmp[128] __attribute__((aligned(128)));
                memset(tmp, 0, sizeof(tmp));
                memcpy(tmp, yr16 + c, 64u);
                HVX_Vector y0 = Q6_V_lo_W(hf_seq_f16_to_f32pair(*(const HVX_Vector *)tmp));
                HVX_Vector x0 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, v_invy), hf_load_u(w + c)));
                hf_store_u(dr + c, x0);
                if (do_next) bs0 = Q6_Vsf_vadd_VsfVsf(bs0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
            }
        } else {
            for (; c < D4; c += 128u) {
                HVX_Vector x0 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 0u),  Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 0u),  v_invy), hf_load_u(w + c + 0u)));
                HVX_Vector x1 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 32u), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 32u), v_invy), hf_load_u(w + c + 32u)));
                HVX_Vector x2 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 64u), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 64u), v_invy), hf_load_u(w + c + 64u)));
                HVX_Vector x3 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c + 96u), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c + 96u), v_invy), hf_load_u(w + c + 96u)));
                hf_store_u(dr + c + 0u,  x0); hf_store_u(dr + c + 32u, x1);
                hf_store_u(dr + c + 64u, x2); hf_store_u(dr + c + 96u, x3);
                if (do_next) {
                    bs0 = Q6_Vsf_vadd_VsfVsf(bs0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
                    bs1 = Q6_Vsf_vadd_VsfVsf(bs1, Q6_Vsf_vmpy_VsfVsf(x1, x1));
                    bs2 = Q6_Vsf_vadd_VsfVsf(bs2, Q6_Vsf_vmpy_VsfVsf(x2, x2));
                    bs3 = Q6_Vsf_vadd_VsfVsf(bs3, Q6_Vsf_vmpy_VsfVsf(x3, x3));
                }
            }
            for (; c < D; c += 32u) {
                HVX_Vector x0 = Q6_Vsf_vadd_VsfVsf(hf_load_u(rr + c), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(yr + c), v_invy), hf_load_u(w + c)));
                hf_store_u(dr + c, x0);
                if (do_next) bs0 = Q6_Vsf_vadd_VsfVsf(bs0, Q6_Vsf_vmpy_VsfVsf(x0, x0));
            }
        }

        if (do_next) {
            const float sq_x = hf_hvx_hsum_f32(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(bs0, bs1), Q6_Vsf_vadd_VsfVsf(bs2, bs3)));
            const HVX_Vector v_invx = hf_vsplat_f32(hf_fast_rsqrtf(sq_x * inv_D + s->eps2));
            const float *w2 = s->eff_w2;
            c = 0u;
            if (s->next_is_f16) {
                uint16_t *nr16 = s->next_out_f16 + (size_t)(r - s->trim_start) * D;
                for (; c < D4; c += 128u) {
                    HVX_Vector x0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 0u),  v_invx), hf_load_u(w2 + c + 0u));
                    HVX_Vector x1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 32u), v_invx), hf_load_u(w2 + c + 32u));
                    HVX_Vector x2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 64u), v_invx), hf_load_u(w2 + c + 64u));
                    HVX_Vector x3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 96u), v_invx), hf_load_u(w2 + c + 96u));
                    hf_store_u(nr16 + c + 0u,  hf_elem_f32pair_to_seq_f16_clamped(x0, x1));
                    hf_store_u(nr16 + c + 64u, hf_elem_f32pair_to_seq_f16_clamped(x2, x3));
                }
                for (; c + 64u <= D; c += 64u) {
                    HVX_Vector x0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 0u),  v_invx), hf_load_u(w2 + c + 0u));
                    HVX_Vector x1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 32u), v_invx), hf_load_u(w2 + c + 32u));
                    hf_store_u(nr16 + c, hf_elem_f32pair_to_seq_f16_clamped(x0, x1));
                }
                if (c < D) {
                    HVX_Vector x0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c), v_invx), hf_load_u(w2 + c));
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    *(HVX_Vector *)tmp = hf_elem_f32pair_to_seq_f16_clamped(x0, Q6_V_vzero());
                    memcpy(nr16 + c, tmp, 64u);
                }
            } else {
                float *nr = s->next_out + (size_t)(r - s->trim_start) * D;
                for (; c < D4; c += 128u) {
                    hf_store_u(nr + c + 0u,  Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 0u),  v_invx), hf_load_u(w2 + c + 0u)));
                    hf_store_u(nr + c + 32u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 32u), v_invx), hf_load_u(w2 + c + 32u)));
                    hf_store_u(nr + c + 64u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 64u), v_invx), hf_load_u(w2 + c + 64u)));
                    hf_store_u(nr + c + 96u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c + 96u), v_invx), hf_load_u(w2 + c + 96u)));
                }
                for (; c < D; c += 32u) {
                    hf_store_u(nr + c, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hf_load_u(dr + c), v_invx), hf_load_u(w2 + c)));
                }
            }
        }
    }
}

static __attribute__((noinline)) void hf_hvx_op72_worker_bf16(uint32_t ith, uint32_t nth, void *arg) {
    const hf_op72_ctx_t *s = (const hf_op72_ctx_t *)arg;
    const uint32_t r0 = (ith == 0u) ? 0u : hf_elem_div_mul31(s->M * ith, s->rcp_nth);
    const uint32_t r1 = (ith + 1u >= nth) ? s->M : hf_elem_div_mul31(s->M * (ith + 1u), s->rcp_nth);
    const uint32_t D  = s->D;
    const uint32_t D4 = D & ~127u;
    const uint32_t x_row_bytes  = D * 2u;
    const uint32_t branch_bytes = s->a_is_f16 ? (D * 2u) : (D * 4u);
    const float    inv_D = s->inv_D;
    const bool     gate_only = s->gate_only;

    if (r0 < r1) {
        if (s->a_is_f16) hf_l2fetch_1d(s->branch_f16 + (size_t)r0 * D, branch_bytes);
        else             hf_l2fetch_1d(s->branch     + (size_t)r0 * D, branch_bytes);
        if (gate_only)   hf_l2fetch_1d(s->x_res_bf16 + (size_t)r0 * D, x_row_bytes);
    }
    for (uint32_t r = r0; r < r1; ++r) {
        const float    *yr   = s->branch     + (size_t)r * D;
        const uint16_t *yr16 = s->branch_f16 + (size_t)r * D;
        const uint16_t *rr16 = s->x_res_bf16 + (size_t)r * D;
        uint16_t       *dr16 = s->x_out_bf16 + (size_t)r * D;
        if (!gate_only) {
            hf_l2fetch_1d(rr16, x_row_bytes);
        }

        float inv_y = 1.0f;
        if (!gate_only) {
            HVX_Vector s0 = Q6_V_vzero(), c0 = Q6_V_vzero();
            HVX_Vector s1 = Q6_V_vzero(), c1 = Q6_V_vzero();
            uint32_t c = 0u;
            if (s->a_is_f16) {
                for (; c < D4; c += 128u) {
                    HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c + 0u));
                    HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c + 64u));
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), Q6_V_lo_W(p01)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), Q6_V_hi_W(p01))), &s0, &c0);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p23), Q6_V_lo_W(p23)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p23), Q6_V_hi_W(p23))), &s1, &c1);
                }
                for (; c + 64u <= D; c += 64u) {
                    HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c));
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), Q6_V_lo_W(p01)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), Q6_V_hi_W(p01))), &s0, &c0);
                }
                if (c < D) {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    memset(tmp, 0, sizeof(tmp));
                    memcpy(tmp, yr16 + c, 64u);
                    HVX_Vector y0 = Q6_V_lo_W(hf_seq_f16_to_f32pair(*(const HVX_Vector *)tmp));
                    hf_hvx_twosum_acc(Q6_Vsf_vmpy_VsfVsf(y0, y0), &s0, &c0);
                }
            } else {
                for (; c < D4; c += 128u) {
                    HVX_Vector y0 = hf_load_u(yr + c + 0u),  y1 = hf_load_u(yr + c + 32u);
                    HVX_Vector y2 = hf_load_u(yr + c + 64u), y3 = hf_load_u(yr + c + 96u);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, y0), Q6_Vsf_vmpy_VsfVsf(y1, y1)), &s0, &c0);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y2, y2), Q6_Vsf_vmpy_VsfVsf(y3, y3)), &s1, &c1);
                }
                for (; c < D; c += 32u) {
                    HVX_Vector y0 = hf_load_u(yr + c);
                    hf_hvx_twosum_acc(Q6_Vsf_vmpy_VsfVsf(y0, y0), &s0, &c0);
                }
            }
            const float mean_y = hf_elem_hsum_dd2_mean_f32(s0, c0, s1, c1, inv_D);
            inv_y = hf_fast_rsqrtf(mean_y + s->eps);
        }
        const HVX_Vector v_invy = hf_vsplat_f32(inv_y);

        if (r + 1u < r1) {
            if (s->a_is_f16) hf_l2fetch_1d(yr16 + D, branch_bytes);
            else             hf_l2fetch_1d(yr   + D, branch_bytes);
            if (gate_only)   hf_l2fetch_1d(rr16 + D, x_row_bytes);
        }

        const bool do_next = s->fuse_next && (r >= s->trim_start) && (r < s->trim_end);
        const float *w = s->eff_w;
        HVX_Vector bs0 = Q6_V_vzero(), bc0 = Q6_V_vzero();
        HVX_Vector bs1 = Q6_V_vzero(), bc1 = Q6_V_vzero();
        uint32_t c = 0u;

        if (s->a_is_f16) {
            for (; c < D4; c += 128u) {

                HVX_VectorPair rp01 = hf_seq_bf16_to_f32pair(hf_load_u(rr16 + c + 0u));
                HVX_VectorPair rp23 = hf_seq_bf16_to_f32pair(hf_load_u(rr16 + c + 64u));
                HVX_VectorPair yp01 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c + 0u));
                HVX_VectorPair yp23 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c + 64u));
                HVX_Vector x0 = hf_elem_postnorm_res_vec_ieee(Q6_V_lo_W(yp01), v_invy, hf_load_u(w + c + 0u),  Q6_V_lo_W(rp01), gate_only);
                HVX_Vector x1 = hf_elem_postnorm_res_vec_ieee(Q6_V_hi_W(yp01), v_invy, hf_load_u(w + c + 32u), Q6_V_hi_W(rp01), gate_only);
                HVX_Vector x2 = hf_elem_postnorm_res_vec_ieee(Q6_V_lo_W(yp23), v_invy, hf_load_u(w + c + 64u), Q6_V_lo_W(rp23), gate_only);
                HVX_Vector x3 = hf_elem_postnorm_res_vec_ieee(Q6_V_hi_W(yp23), v_invy, hf_load_u(w + c + 96u), Q6_V_hi_W(rp23), gate_only);
                HVX_Vector ob01 = hf_f32pair_to_seq_bf16_rne(x0, x1);
                HVX_Vector ob23 = hf_f32pair_to_seq_bf16_rne(x2, x3);
                hf_store_u(dr16 + c + 0u,  ob01);
                hf_store_u(dr16 + c + 64u, ob23);
                if (do_next) {
                    HVX_VectorPair bp01 = hf_seq_bf16_to_f32pair(ob01);
                    HVX_VectorPair bp23 = hf_seq_bf16_to_f32pair(ob23);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(bp01), Q6_V_lo_W(bp01)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(bp01), Q6_V_hi_W(bp01))), &bs0, &bc0);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(bp23), Q6_V_lo_W(bp23)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(bp23), Q6_V_hi_W(bp23))), &bs1, &bc1);
                }
            }
            for (; c + 64u <= D; c += 64u) {
                HVX_VectorPair rp01 = hf_seq_bf16_to_f32pair(hf_load_u(rr16 + c));
                HVX_VectorPair yp01 = hf_seq_f16_to_f32pair(hf_load_u(yr16 + c));
                HVX_Vector x0 = hf_elem_postnorm_res_vec_ieee(Q6_V_lo_W(yp01), v_invy, hf_load_u(w + c + 0u),  Q6_V_lo_W(rp01), gate_only);
                HVX_Vector x1 = hf_elem_postnorm_res_vec_ieee(Q6_V_hi_W(yp01), v_invy, hf_load_u(w + c + 32u), Q6_V_hi_W(rp01), gate_only);
                HVX_Vector ob01 = hf_f32pair_to_seq_bf16_rne(x0, x1);
                hf_store_u(dr16 + c, ob01);
                if (do_next) {
                    HVX_VectorPair bp01 = hf_seq_bf16_to_f32pair(ob01);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(bp01), Q6_V_lo_W(bp01)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(bp01), Q6_V_hi_W(bp01))), &bs0, &bc0);
                }
            }
            if (c < D) {
                uint8_t tmp[128] __attribute__((aligned(128)));
                memset(tmp, 0, sizeof(tmp));
                memcpy(tmp, rr16 + c, 64u);
                HVX_Vector rx0 = Q6_V_lo_W(hf_seq_bf16_to_f32pair(*(const HVX_Vector *)tmp));
                memset(tmp, 0, sizeof(tmp));
                memcpy(tmp, yr16 + c, 64u);
                HVX_Vector y0 = Q6_V_lo_W(hf_seq_f16_to_f32pair(*(const HVX_Vector *)tmp));
                HVX_Vector x0 = hf_elem_postnorm_res_vec_ieee(y0, v_invy, hf_load_u(w + c), rx0, gate_only);
                HVX_Vector ob0 = hf_f32pair_to_seq_bf16_rne(x0, Q6_V_vzero());
                *(HVX_Vector *)tmp = ob0;
                memcpy(dr16 + c, tmp, 64u);
                if (do_next) {
                    HVX_Vector bx0 = Q6_V_lo_W(hf_seq_bf16_to_f32pair(ob0));
                    hf_hvx_twosum_acc(Q6_Vsf_vmpy_VsfVsf(bx0, bx0), &bs0, &bc0);
                }
            }
        } else {
            for (; c < D4; c += 128u) {
                HVX_VectorPair rp01 = hf_seq_bf16_to_f32pair(hf_load_u(rr16 + c + 0u));
                HVX_VectorPair rp23 = hf_seq_bf16_to_f32pair(hf_load_u(rr16 + c + 64u));
                HVX_Vector x0 = hf_elem_postnorm_res_vec_ieee(hf_load_u(yr + c + 0u),  v_invy, hf_load_u(w + c + 0u),  Q6_V_lo_W(rp01), gate_only);
                HVX_Vector x1 = hf_elem_postnorm_res_vec_ieee(hf_load_u(yr + c + 32u), v_invy, hf_load_u(w + c + 32u), Q6_V_hi_W(rp01), gate_only);
                HVX_Vector x2 = hf_elem_postnorm_res_vec_ieee(hf_load_u(yr + c + 64u), v_invy, hf_load_u(w + c + 64u), Q6_V_lo_W(rp23), gate_only);
                HVX_Vector x3 = hf_elem_postnorm_res_vec_ieee(hf_load_u(yr + c + 96u), v_invy, hf_load_u(w + c + 96u), Q6_V_hi_W(rp23), gate_only);
                HVX_Vector ob01 = hf_f32pair_to_seq_bf16_rne(x0, x1);
                HVX_Vector ob23 = hf_f32pair_to_seq_bf16_rne(x2, x3);
                hf_store_u(dr16 + c + 0u,  ob01);
                hf_store_u(dr16 + c + 64u, ob23);
                if (do_next) {
                    HVX_VectorPair bp01 = hf_seq_bf16_to_f32pair(ob01);
                    HVX_VectorPair bp23 = hf_seq_bf16_to_f32pair(ob23);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(bp01), Q6_V_lo_W(bp01)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(bp01), Q6_V_hi_W(bp01))), &bs0, &bc0);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(bp23), Q6_V_lo_W(bp23)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(bp23), Q6_V_hi_W(bp23))), &bs1, &bc1);
                }
            }
            for (; c + 64u <= D; c += 64u) {
                HVX_VectorPair rp01 = hf_seq_bf16_to_f32pair(hf_load_u(rr16 + c));
                HVX_Vector x0 = hf_elem_postnorm_res_vec_ieee(hf_load_u(yr + c + 0u),  v_invy, hf_load_u(w + c + 0u),  Q6_V_lo_W(rp01), gate_only);
                HVX_Vector x1 = hf_elem_postnorm_res_vec_ieee(hf_load_u(yr + c + 32u), v_invy, hf_load_u(w + c + 32u), Q6_V_hi_W(rp01), gate_only);
                HVX_Vector ob01 = hf_f32pair_to_seq_bf16_rne(x0, x1);
                hf_store_u(dr16 + c, ob01);
                if (do_next) {
                    HVX_VectorPair bp01 = hf_seq_bf16_to_f32pair(ob01);
                    hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(bp01), Q6_V_lo_W(bp01)),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(bp01), Q6_V_hi_W(bp01))), &bs0, &bc0);
                }
            }
            if (c < D) {
                uint8_t tmp[128] __attribute__((aligned(128)));
                memset(tmp, 0, sizeof(tmp));
                memcpy(tmp, rr16 + c, 64u);
                HVX_Vector rx0 = Q6_V_lo_W(hf_seq_bf16_to_f32pair(*(const HVX_Vector *)tmp));
                HVX_Vector x0 = hf_elem_postnorm_res_vec_ieee(hf_load_u(yr + c), v_invy, hf_load_u(w + c), rx0, gate_only);
                HVX_Vector ob0 = hf_f32pair_to_seq_bf16_rne(x0, Q6_V_vzero());
                *(HVX_Vector *)tmp = ob0;
                memcpy(dr16 + c, tmp, 64u);
                if (do_next) {
                    HVX_Vector bx0 = Q6_V_lo_W(hf_seq_bf16_to_f32pair(ob0));
                    hf_hvx_twosum_acc(Q6_Vsf_vmpy_VsfVsf(bx0, bx0), &bs0, &bc0);
                }
            }
        }

        if (do_next) {
            const float mean_x = hf_elem_hsum_dd2_mean_f32(bs0, bc0, bs1, bc1, inv_D);
            const HVX_Vector v_invx = hf_vsplat_f32(hf_fast_rsqrtf(mean_x + s->eps2));
            const float *w2 = s->eff_w2;
            c = 0u;
            if (s->next_is_f16) {
                uint16_t *nr16 = s->next_out_f16 + (size_t)(r - s->trim_start) * D;
                for (; c < D4; c += 128u) {
                    HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(dr16 + c + 0u));
                    HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(hf_load_u(dr16 + c + 64u));
                    HVX_Vector x0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), v_invx), hf_load_u(w2 + c + 0u));
                    HVX_Vector x1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), v_invx), hf_load_u(w2 + c + 32u));
                    HVX_Vector x2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p23), v_invx), hf_load_u(w2 + c + 64u));
                    HVX_Vector x3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p23), v_invx), hf_load_u(w2 + c + 96u));
                    hf_store_u(nr16 + c + 0u,  hf_elem_f32pair_to_seq_f16_clamped(x0, x1));
                    hf_store_u(nr16 + c + 64u, hf_elem_f32pair_to_seq_f16_clamped(x2, x3));
                }
                for (; c + 64u <= D; c += 64u) {
                    HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(dr16 + c));
                    HVX_Vector x0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), v_invx), hf_load_u(w2 + c + 0u));
                    HVX_Vector x1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), v_invx), hf_load_u(w2 + c + 32u));
                    hf_store_u(nr16 + c, hf_elem_f32pair_to_seq_f16_clamped(x0, x1));
                }
                if (c < D) {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    memset(tmp, 0, sizeof(tmp));
                    memcpy(tmp, dr16 + c, 64u);
                    HVX_Vector d0 = Q6_V_lo_W(hf_seq_bf16_to_f32pair(*(const HVX_Vector *)tmp));
                    HVX_Vector x0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, v_invx), hf_load_u(w2 + c));
                    *(HVX_Vector *)tmp = hf_elem_f32pair_to_seq_f16_clamped(x0, Q6_V_vzero());
                    memcpy(nr16 + c, tmp, 64u);
                }
            } else {
                float *nr = s->next_out + (size_t)(r - s->trim_start) * D;
                for (; c < D4; c += 128u) {
                    HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(dr16 + c + 0u));
                    HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(hf_load_u(dr16 + c + 64u));
                    hf_store_u(nr + c + 0u,  Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), v_invx), hf_load_u(w2 + c + 0u)));
                    hf_store_u(nr + c + 32u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), v_invx), hf_load_u(w2 + c + 32u)));
                    hf_store_u(nr + c + 64u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p23), v_invx), hf_load_u(w2 + c + 64u)));
                    hf_store_u(nr + c + 96u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p23), v_invx), hf_load_u(w2 + c + 96u)));
                }
                for (; c + 64u <= D; c += 64u) {
                    HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(dr16 + c));
                    hf_store_u(nr + c + 0u,  Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), v_invx), hf_load_u(w2 + c + 0u)));
                    hf_store_u(nr + c + 32u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), v_invx), hf_load_u(w2 + c + 32u)));
                }
                if (c < D) {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    memset(tmp, 0, sizeof(tmp));
                    memcpy(tmp, dr16 + c, 64u);
                    HVX_Vector d0 = Q6_V_lo_W(hf_seq_bf16_to_f32pair(*(const HVX_Vector *)tmp));
                    hf_store_u(nr + c, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, v_invx), hf_load_u(w2 + c)));
                }
            }
        }
    }
}

static int hf_op_dit_postnorm_res_add(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    const uint32_t M = d->m, D = d->k;
    if (!M || !D || (D & 31u) != 0u || !d->va_a || !d->va_b || !d->va_scale || !d->va_c) return -72;
    const bool fuse_next   = (d->flags & HF_FLAG_EXT_FUSE_NEXT_NORM) != 0u;
    const bool a_is_f16    = (d->flags & HF_FLAG_A_IS_F16_EXPLICIT) != 0u;
    const bool next_is_f16 = (d->flags & HF_FLAG_EXT_C_IS_F16) != 0u;
    const bool gate_only   = (d->flags & (1u << 15)) != 0u;
    const bool x_is_bf16   = (d->flags & HF_FLAG_V6X_X_IS_BF16) != 0u;
    if (fuse_next && (!d->va_scale2 || !d->va_b3)) return -721;

    float eps = 1e-5f;
    if (d->param[0]) memcpy(&eps, &d->param[0], 4u);
    if (!(eps > 0.0f)) eps = 1e-5f;
    uint32_t trim_start = fuse_next ? d->param[1] : 0u;
    uint32_t trim_end   = (fuse_next && d->param[2] > 0u) ? d->param[2] : M;
    if (trim_end > M) trim_end = M;
    if (trim_start > trim_end) return -722;
    float eps2 = eps;
    if (fuse_next && d->param[3]) memcpy(&eps2, &d->param[3], 4u);
    if (!(eps2 > 0.0f)) eps2 = 1e-5f;

    hf_op72_ctx_t ctx = {
        .branch       = (const float *)(uintptr_t)d->va_a,
        .branch_f16   = (const uint16_t *)(uintptr_t)d->va_a,
        .x_res        = (const float *)(uintptr_t)d->va_b,
        .x_res_bf16   = (const uint16_t *)(uintptr_t)d->va_b,
        .eff_w        = (const float *)(uintptr_t)d->va_scale,
        .x_out        = (float *)(uintptr_t)d->va_c,
        .x_out_bf16   = (uint16_t *)(uintptr_t)d->va_c,
        .eff_w2       = fuse_next ? (const float *)(uintptr_t)d->va_scale2 : NULL,
        .next_out     = fuse_next ? (float *)(uintptr_t)d->va_b3 : NULL,
        .next_out_f16 = fuse_next ? (uint16_t *)(uintptr_t)d->va_b3 : NULL,
        .M            = M,
        .D            = D,
        .rcp_nth      = hf_elem_compute_rcp31(env->n_hvx),
        .trim_start   = trim_start,
        .trim_end     = trim_end,
        .inv_D        = hf_rcp_pos_f32_exact((float)D),
        .eps          = eps,
        .eps2         = eps2,
        .fuse_next    = fuse_next,
        .a_is_f16     = a_is_f16,
        .next_is_f16  = next_is_f16,
        .gate_only    = gate_only,
        .x_is_bf16    = x_is_bf16,
    };
    hf_hvx_fn fn = x_is_bf16 ? hf_hvx_op72_worker_bf16
                 : ((a_is_f16 || next_is_f16) ? hf_hvx_op72_worker_f16 : hf_hvx_op72_worker_f32);
    const uint32_t iters = d->iters ? d->iters : 1u;
    for (uint32_t it = 0u; it < iters; ++it) {
        env->run_hvx(env, fn, &ctx);
    }
    if (st) {
        const uint64_t b_branch = a_is_f16 ? 2ULL : 4ULL;
        const uint64_t b_res    = x_is_bf16 ? 2ULL : 4ULL;
        const uint64_t b_next   = fuse_next ? (next_is_f16 ? 2ULL : 4ULL) : 0ULL;
        st->route_taken = HF_ROUTE_DIT_ELEM_HVX;
        st->ops_done    = (uint64_t)M * (uint64_t)D * (fuse_next ? 9ULL : 5ULL) * iters;
        st->bytes_moved = (uint64_t)M * (uint64_t)D * (b_branch + 2ULL * b_res + b_next) * iters;
    }
    return 0;
}

#endif
