#ifndef HF_KERNELS_FRONT_B_H
#define HF_KERNELS_FRONT_B_H

#include "hf_hetero_abi.h"
#include "hf_hw_primitives.h"
#include "hf_kernels_front_a.h"
#include "hf_ffn_fused_v3.h"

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
    float       *x;
    const float *delta;
    const float *ln_w;
    float       *out;
    uint32_t     S;
    uint32_t     M_exec;
    uint32_t     H;
    float        inv_H;
    float        eps;
} hf_te_res_rmsnorm_ctx_t;

static inline float hf_te_rsqrtf(float x) {
    if (!(x > 0.0f)) return 0.0f;
    uint32_t i = 0u;
    memcpy(&i, &x, 4u);
    i = 0x5F375A86u - (i >> 1);
    float y = 0.0f;
    memcpy(&y, &i, 4u);
    const float xh = 0.5f * x;
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    y = y * (1.5f - xh * y * y);
    return y;
}

static __attribute__((noinline)) void hf_hvx_te_res_rmsnorm_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_te_res_rmsnorm_ctx_t *ctx = (const hf_te_res_rmsnorm_ctx_t *)arg;
    const uint32_t S      = ctx->S;
    const uint32_t M_exec = ctx->M_exec;
    const uint32_t H      = ctx->H;
    const uint32_t H4     = H & ~127u;
    const float    inv_H  = ctx->inv_H;
    const float    eps    = ctx->eps;
    const float   *ln_w   = ctx->ln_w;
    float         *out    = ctx->out;
    const bool     do_norm = (out != NULL && ln_w != NULL);

    for (uint32_t s = ith; s < S; s += nth) {
        float       *xr = ctx->x     + (size_t)s * H;
        const float *dr = ctx->delta + (size_t)s * H;

        HVX_Vector q0 = Q6_V_vzero();
        HVX_Vector q1 = Q6_V_vzero();
        HVX_Vector q2 = Q6_V_vzero();
        HVX_Vector q3 = Q6_V_vzero();

        uint32_t c = 0u;
        for (; c < H4; c += 128u) {
            HVX_Vector x0 = Q6_Vsf_vadd_VsfVsf(hf_load_u(xr + c +  0u), hf_load_u(dr + c +  0u));
            HVX_Vector x1 = Q6_Vsf_vadd_VsfVsf(hf_load_u(xr + c + 32u), hf_load_u(dr + c + 32u));
            HVX_Vector x2 = Q6_Vsf_vadd_VsfVsf(hf_load_u(xr + c + 64u), hf_load_u(dr + c + 64u));
            HVX_Vector x3 = Q6_Vsf_vadd_VsfVsf(hf_load_u(xr + c + 96u), hf_load_u(dr + c + 96u));
            hf_store_u(xr + c +  0u, x0);
            hf_store_u(xr + c + 32u, x1);
            hf_store_u(xr + c + 64u, x2);
            hf_store_u(xr + c + 96u, x3);
            q0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0, Q6_Vqf32_vmpy_VsfVsf(x0, x0));
            q1 = Q6_Vqf32_vadd_Vqf32Vqf32(q1, Q6_Vqf32_vmpy_VsfVsf(x1, x1));
            q2 = Q6_Vqf32_vadd_Vqf32Vqf32(q2, Q6_Vqf32_vmpy_VsfVsf(x2, x2));
            q3 = Q6_Vqf32_vadd_Vqf32Vqf32(q3, Q6_Vqf32_vmpy_VsfVsf(x3, x3));
        }
        for (; c < H; c += 32u) {
            HVX_Vector x0 = Q6_Vsf_vadd_VsfVsf(hf_load_u(xr + c), hf_load_u(dr + c));
            hf_store_u(xr + c, x0);
            q0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0, Q6_Vqf32_vmpy_VsfVsf(x0, x0));
        }

        if (do_norm) {
            HVX_Vector q01   = Q6_Vqf32_vadd_Vqf32Vqf32(q0, q1);
            HVX_Vector q23   = Q6_Vqf32_vadd_Vqf32Vqf32(q2, q3);
            HVX_Vector v_sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q01, q23));
            const float ss      = hf_hvx_hsum_f32(v_sum);
            const float inv_rms = hf_te_rsqrtf(ss * inv_H + eps);
            const HVX_Vector v_inv = hf_vsplat_f32(inv_rms);

            float *yr = out + (size_t)s * H;
            c = 0u;
            for (; c < H4; c += 128u) {
                HVX_Vector t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hf_load_u(xr + c +  0u), v_inv));
                HVX_Vector t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hf_load_u(xr + c + 32u), v_inv));
                HVX_Vector t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hf_load_u(xr + c + 64u), v_inv));
                HVX_Vector t3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hf_load_u(xr + c + 96u), v_inv));
                HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t0, hf_load_u(ln_w + c +  0u)));
                HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t1, hf_load_u(ln_w + c + 32u)));
                HVX_Vector y2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t2, hf_load_u(ln_w + c + 64u)));
                HVX_Vector y3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t3, hf_load_u(ln_w + c + 96u)));
                hf_store_u(yr + c +  0u, y0);
                hf_store_u(yr + c + 32u, y1);
                hf_store_u(yr + c + 64u, y2);
                hf_store_u(yr + c + 96u, y3);
            }
            for (; c < H; c += 32u) {
                HVX_Vector t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hf_load_u(xr + c), v_inv));
                HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t0, hf_load_u(ln_w + c)));
                hf_store_u(yr + c, y0);
            }
        }
    }

    if (out != NULL && M_exec > S) {
        const HVX_Vector vz = Q6_V_vzero();
        for (uint32_t s = S + ith; s < M_exec; s += nth) {
            float *yr = out + (size_t)s * H;
            uint32_t c = 0u;
            for (; c < H4; c += 128u) {
                hf_store_u(yr + c +  0u, vz);
                hf_store_u(yr + c + 32u, vz);
                hf_store_u(yr + c + 64u, vz);
                hf_store_u(yr + c + 96u, vz);
            }
            for (; c < H; c += 32u) {
                hf_store_u(yr + c, vz);
            }
        }
    }
}

static int hf_op_te_res_rmsnorm_f32(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    const uint32_t S      = d->m;
    const uint32_t M_exec = (d->h_mid >= S) ? d->h_mid : S;
    const uint32_t H      = d->n;
    if (!S || !H || (H % 32u) != 0u || !d->va_a || !d->va_b) return -24;

    float eps = 1e-6f;
    if (d->param[0] != 0u) {
        memcpy(&eps, &d->param[0], 4u);
    }

    hf_te_res_rmsnorm_ctx_t ctx = {
        .x      = (float *)(uintptr_t)d->va_a,
        .delta  = (const float *)(uintptr_t)d->va_b,
        .ln_w   = (d->va_scale != 0u) ? (const float *)(uintptr_t)d->va_scale : NULL,
        .out    = (d->va_c     != 0u) ? (float *)(uintptr_t)d->va_c           : NULL,
        .S      = S,
        .M_exec = M_exec,
        .H      = H,
        .inv_H  = 1.0f / (float)H,
        .eps    = eps,
    };

    const uint32_t iters = d->iters ? d->iters : 1u;
    for (uint32_t it = 0u; it < iters; ++it) {
        env->run_hvx(env, hf_hvx_te_res_rmsnorm_worker, &ctx);
    }

    if (st) {
        const uint64_t sh = (uint64_t)S * (uint64_t)H;
        const bool do_norm = (ctx.out != NULL && ctx.ln_w != NULL);
        st->route_taken = HF_ROUTE_TE_RES_RMSNORM_F32;
        st->feat_used   = 0u;
        st->ops_done    = sh * (do_norm ? 5ULL : 1ULL) * (uint64_t)iters;
        st->bytes_moved = (sh * 12ULL + (do_norm ? (sh * 8ULL + (uint64_t)H * 4ULL) : 0ULL)) * (uint64_t)iters;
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
        if (d->weight_fmt == HF_FMT_INT8_HMX)  return hf_run_hmx_int(env, d, st);
        return -99;
    case HF_OP_SWIGLU_F32:
        return hf_op_swiglu_f32(env, d, st);
    case HF_OP_FFN_GATE_UP_FUSED:
        return hf_op_ffn_gate_up_fused(env, d, st);
    case HF_OP_TE_RES_RMSNORM_F32:
        return hf_op_te_res_rmsnorm_f32(env, d, st);
    default:
        return -99;
    }
}

#endif
