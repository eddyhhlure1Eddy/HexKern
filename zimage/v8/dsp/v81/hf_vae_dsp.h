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

#define HF_VAE_MAX_W        8u
#define HF_VAE_MAX_CH       1024u
#define HF_VAE_W8_MAX_BM    16u
#define HF_VAE_W8_MAX_PIX   (HF_VAE_W8_MAX_BM * 64u)

#ifndef HF_FLAG_EXT_GN_STATS_ONLY
#define HF_FLAG_EXT_GN_STATS_ONLY (1u << 20)
#endif
#ifndef HF_FLAG_EXT_GN_USE_STATS
#define HF_FLAG_EXT_GN_USE_STATS  (1u << 21)
#endif
#ifndef HF_FLAG_EXT_VAE_OUT_U8
#define HF_FLAG_EXT_VAE_OUT_U8    (1u << 14)
#endif
#ifndef HF_FLAG_EXT_VAE_U8_HWC
#define HF_FLAG_EXT_VAE_U8_HWC    (1u << 15)
#endif

static float    hf_vae_wmax[HF_VAE_MAX_W]                 __attribute__((aligned(128)));
static uint32_t hf_vae_nan_part[HF_VAE_MAX_W]             __attribute__((aligned(128)));
static float    hf_vae_gn_ref[64]                         __attribute__((aligned(128)));
static double   hf_vae_gn_ch_sum[HF_VAE_MAX_CH]           __attribute__((aligned(128)));
static double   hf_vae_gn_ch_sq[HF_VAE_MAX_CH]            __attribute__((aligned(128)));
static float    hf_vae_gn_ew[HF_VAE_MAX_CH]               __attribute__((aligned(128)));
static float    hf_vae_gn_eb[HF_VAE_MAX_CH]               __attribute__((aligned(128)));

static float    hf_vae_w8_sa[2u][HF_VAE_W8_MAX_PIX]       __attribute__((aligned(128)));
static uint32_t hf_vae_w8_zp[2u][HF_VAE_W8_MAX_PIX]       __attribute__((aligned(128)));
static float    hf_vae_w8_dyn_sc[HF_VAE_MAX_CH]           __attribute__((aligned(128)));
static int32_t  hf_vae_w8_dyn_ws[HF_VAE_MAX_CH]           __attribute__((aligned(128)));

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

static __attribute__((noinline)) HVX_Vector hf_vae_load_u_slow(
    const void *ptr, size_t want_bytes, const void *start_ptr, const void *end_ptr
) {
    uint8_t tmp[128] __attribute__((aligned(128)));
    memset(tmp, 0, sizeof(tmp));
    const uintptr_t addr = (uintptr_t)ptr;
    const uintptr_t lo   = (uintptr_t)start_ptr;
    const uintptr_t hi   = (uintptr_t)end_ptr;
    if (addr >= lo && addr < hi) {
        size_t avail = (size_t)(hi - addr);
        if (avail > want_bytes) avail = want_bytes;
        if (avail > 128u) avail = 128u;
        memcpy(tmp, ptr, avail);
    }
    return *(const HVX_Vector *)tmp;
}

static inline HVX_Vector hf_vae_load_u_safe(
    const void *ptr, size_t want_bytes, const void *start_ptr, const void *end_ptr
) {
    if (__builtin_expect(hf_load_u_in_bounds(ptr, start_ptr, end_ptr), 1)) {
        return hf_load_u(ptr);
    }
    return hf_vae_load_u_slow(ptr, want_bytes, start_ptr, end_ptr);
}

static inline bool hf_vae_span_in_bounds(
    const void *first_ptr, size_t last_off_bytes, const void *start_ptr, const void *end_ptr
) {
    return hf_load_u_in_bounds(first_ptr, start_ptr, end_ptr) &&
           hf_load_u_in_bounds((const uint8_t *)first_ptr + last_off_bytes, start_ptr, end_ptr);
}

static __attribute__((noinline)) void hf_vae_store_partial(void *dst, HVX_Vector v, size_t n_bytes) {
    uint8_t tmp[128] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = v;
    if (n_bytes > 128u) n_bytes = 128u;
    memcpy(dst, tmp, n_bytes);
}

static inline float hf_vae_fast_silu_scalar(float x) {
    float e = -x;
    if (e < -40.0f) e = -40.0f;
    if (e >  40.0f) e =  40.0f;
    float z = e * 1.4426950408889634f;
    int32_t ni = (int32_t)((z >= 0.0f) ? (z + 0.5f) : (z - 0.5f));
    float r = e - (float)ni * 0.6931471805599453f;
    float p = 0.1666666667f + 0.0416666667f * r;
    p = 0.5f + p * r;
    p = 1.0f + p * r;
    p = 1.0f + p * r;
    uint32_t pu = (uint32_t)(ni + 127) << 23;
    float pow2n;
    memcpy(&pow2n, &pu, 4u);
    float denom = 1.0f + p * pow2n;
    return x * hf_rcp_pos_f32_exact(denom);
}

static inline void hf_vae_silu_f32_x2_fast16(HVX_Vector *px0, HVX_Vector *px1) {
    const HVX_Vector v_sign  = Q6_V_vsplat_R(0x80000000u);
    const HVX_Vector v_lo    = hf_vsplat_f32(-40.0f);
    const HVX_Vector v_hi    = hf_vsplat_f32(40.0f);
    const HVX_Vector v_log2e = hf_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_ln2   = hf_vsplat_f32(0.6931471805599453f);
    const HVX_Vector v_half  = hf_vsplat_f32(0.5f);
    const HVX_Vector v_one   = hf_vsplat_f32(1.0f);
    const HVX_Vector v_two   = hf_vsplat_f32(2.0f);
    const HVX_Vector v_127   = Q6_V_vsplat_R(127);
    const HVX_Vector v_rcpm  = Q6_V_vsplat_R(0x7EF127EAu);
    const HVX_Vector c4      = hf_vsplat_f32(0.0416666667f);
    const HVX_Vector c3      = hf_vsplat_f32(0.1666666667f);

    HVX_Vector x0 = *px0, x1 = *px1;
    HVX_Vector e0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_V_vxor_VV(x0, v_sign)));
    HVX_Vector e1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_V_vxor_VV(x1, v_sign)));
    HVX_Vector z0 = Q6_Vsf_vmpy_VsfVsf(e0, v_log2e);
    HVX_Vector z1 = Q6_Vsf_vmpy_VsfVsf(e1, v_log2e);
    HVX_Vector n0 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(z0, Q6_V_vor_VV(Q6_V_vand_VV(z0, v_sign), v_half)));
    HVX_Vector n1 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(z1, Q6_V_vor_VV(Q6_V_vand_VV(z1, v_sign), v_half)));
    HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(e0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(n0), v_ln2));
    HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(e1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(n1), v_ln2));

    HVX_Vector p0 = Q6_Vsf_vadd_VsfVsf(c3,     Q6_Vsf_vmpy_VsfVsf(c4, r0));
    HVX_Vector p1 = Q6_Vsf_vadd_VsfVsf(c3,     Q6_Vsf_vmpy_VsfVsf(c4, r1));
    p0 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p0 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p0 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p1, r1));

    HVX_Vector d0 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p0, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n0, v_127), 23)));
    HVX_Vector d1 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p1, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n1, v_127), 23)));

    HVX_Vector y0 = Q6_Vw_vsub_VwVw(v_rcpm, d0);
    HVX_Vector y1 = Q6_Vw_vsub_VwVw(v_rcpm, d1);
    for (int it = 0; it < 2; ++it) {
        y0 = Q6_Vsf_vmpy_VsfVsf(y0, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d0, y0)));
        y1 = Q6_Vsf_vmpy_VsfVsf(y1, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d1, y1)));
    }
    *px0 = Q6_Vsf_vmpy_VsfVsf(x0, y0);
    *px1 = Q6_Vsf_vmpy_VsfVsf(x1, y1);
}

static inline void hf_vae_transpose_w32(const HVX_Vector *__restrict__ in,
                                        HVX_Vector *__restrict__ out,
                                        HVX_Vector *__restrict__ tmp) {
    for (uint32_t j = 0u; j < 8u; ++j) {
        const HVX_VectorPair a  = Q6_W_vshuff_VVR(in[j + 16u], in[j], -4);
        const HVX_VectorPair b  = Q6_W_vshuff_VVR(in[j + 24u], in[j + 8u], -4);
        const HVX_VectorPair c0 = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -4);
        const HVX_VectorPair c1 = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -4);
        tmp[4u * j + 0u] = Q6_V_lo_W(c0);
        tmp[4u * j + 1u] = Q6_V_hi_W(c0);
        tmp[4u * j + 2u] = Q6_V_lo_W(c1);
        tmp[4u * j + 3u] = Q6_V_hi_W(c1);
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        const HVX_VectorPair p0 = Q6_W_vshuff_VVR(tmp[j + 16u], tmp[j], -4);
        const HVX_VectorPair p1 = Q6_W_vshuff_VVR(tmp[j + 20u], tmp[j + 4u], -4);
        const HVX_VectorPair p2 = Q6_W_vshuff_VVR(tmp[j + 24u], tmp[j + 8u], -4);
        const HVX_VectorPair p3 = Q6_W_vshuff_VVR(tmp[j + 28u], tmp[j + 12u], -4);
        const HVX_VectorPair q0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p0), -4);
        const HVX_VectorPair q1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p0), -4);
        const HVX_VectorPair q2 = Q6_W_vshuff_VVR(Q6_V_lo_W(p3), Q6_V_lo_W(p1), -4);
        const HVX_VectorPair q3 = Q6_W_vshuff_VVR(Q6_V_hi_W(p3), Q6_V_hi_W(p1), -4);
        const HVX_VectorPair r0 = Q6_W_vshuff_VVR(Q6_V_lo_W(q2), Q6_V_lo_W(q0), -4);
        const HVX_VectorPair r1 = Q6_W_vshuff_VVR(Q6_V_hi_W(q2), Q6_V_hi_W(q0), -4);
        const HVX_VectorPair r2 = Q6_W_vshuff_VVR(Q6_V_lo_W(q3), Q6_V_lo_W(q1), -4);
        const HVX_VectorPair r3 = Q6_W_vshuff_VVR(Q6_V_hi_W(q3), Q6_V_hi_W(q1), -4);
        HVX_Vector *d = out + j * 8u;
        d[0] = Q6_V_lo_W(r0); d[1] = Q6_V_hi_W(r0);
        d[2] = Q6_V_lo_W(r1); d[3] = Q6_V_hi_W(r1);
        d[4] = Q6_V_lo_W(r2); d[5] = Q6_V_hi_W(r2);
        d[6] = Q6_V_lo_W(r3); d[7] = Q6_V_hi_W(r3);
    }
}

static inline void hf_vae_transpose_w32_split16(const HVX_Vector *__restrict__ in,
                                                HVX_Vector *__restrict__ d0,
                                                HVX_Vector *__restrict__ d1,
                                                HVX_Vector *__restrict__ tmp) {
    for (uint32_t j = 0u; j < 8u; ++j) {
        const HVX_VectorPair a  = Q6_W_vshuff_VVR(in[j + 16u], in[j], -4);
        const HVX_VectorPair b  = Q6_W_vshuff_VVR(in[j + 24u], in[j + 8u], -4);
        const HVX_VectorPair c0 = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -4);
        const HVX_VectorPair c1 = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -4);
        tmp[4u * j + 0u] = Q6_V_lo_W(c0);
        tmp[4u * j + 1u] = Q6_V_hi_W(c0);
        tmp[4u * j + 2u] = Q6_V_lo_W(c1);
        tmp[4u * j + 3u] = Q6_V_hi_W(c1);
    }
    for (uint32_t j = 0u; j < 4u; ++j) {
        const HVX_VectorPair p0 = Q6_W_vshuff_VVR(tmp[j + 16u], tmp[j], -4);
        const HVX_VectorPair p1 = Q6_W_vshuff_VVR(tmp[j + 20u], tmp[j + 4u], -4);
        const HVX_VectorPair p2 = Q6_W_vshuff_VVR(tmp[j + 24u], tmp[j + 8u], -4);
        const HVX_VectorPair p3 = Q6_W_vshuff_VVR(tmp[j + 28u], tmp[j + 12u], -4);
        const HVX_VectorPair q0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p0), -4);
        const HVX_VectorPair q1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p0), -4);
        const HVX_VectorPair q2 = Q6_W_vshuff_VVR(Q6_V_lo_W(p3), Q6_V_lo_W(p1), -4);
        const HVX_VectorPair q3 = Q6_W_vshuff_VVR(Q6_V_hi_W(p3), Q6_V_hi_W(p1), -4);
        const HVX_VectorPair r0 = Q6_W_vshuff_VVR(Q6_V_lo_W(q2), Q6_V_lo_W(q0), -4);
        const HVX_VectorPair r1 = Q6_W_vshuff_VVR(Q6_V_hi_W(q2), Q6_V_hi_W(q0), -4);
        const HVX_VectorPair r2 = Q6_W_vshuff_VVR(Q6_V_lo_W(q3), Q6_V_lo_W(q1), -4);
        const HVX_VectorPair r3 = Q6_W_vshuff_VVR(Q6_V_hi_W(q3), Q6_V_hi_W(q1), -4);
        HVX_Vector *d = (j < 2u) ? (d0 + j * 8u) : (d1 + (j - 2u) * 8u);
        d[0] = Q6_V_lo_W(r0); d[1] = Q6_V_hi_W(r0);
        d[2] = Q6_V_lo_W(r1); d[3] = Q6_V_hi_W(r1);
        d[4] = Q6_V_lo_W(r2); d[5] = Q6_V_hi_W(r2);
        d[6] = Q6_V_lo_W(r3); d[7] = Q6_V_hi_W(r3);
    }
}

static inline HVX_Vector hf_vae_f32pair_to_u8_64(HVX_Vector f0, HVX_Vector f1) {
    const HVX_Vector vn1   = hf_vsplat_f32(-1.0f);
    const HVX_Vector vp1   = hf_vsplat_f32(1.0f);
    const HVX_Vector v1275 = hf_vsplat_f32(127.5f);
    const HVX_Vector v0p5  = hf_vsplat_f32(0.5f);
    HVX_Vector c0 = Q6_Vsf_vmax_VsfVsf(vn1, Q6_Vsf_vmin_VsfVsf(vp1, f0));
    HVX_Vector c1 = Q6_Vsf_vmax_VsfVsf(vn1, Q6_Vsf_vmin_VsfVsf(vp1, f1));
    HVX_Vector s0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(c0, vp1), v1275), v0p5);
    HVX_Vector s1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(c1, vp1), v1275), v0p5);
    HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(Q6_Vw_equals_Vsf(s1), Q6_Vw_equals_Vsf(s0));
    return Q6_Vub_vpack_VhVh_sat(Q6_V_vzero(), h01);
}

static inline void hf_vae_emit_rgb_u8_64(
    uint8_t *out_u8, bool hwc, size_t plane, size_t base_px, uint32_t valid_px,
    HVX_Vector vr64, HVX_Vector vg64, HVX_Vector vb64
) {
    uint8_t tr[128] __attribute__((aligned(128)));
    uint8_t tg[128] __attribute__((aligned(128)));
    uint8_t tb[128] __attribute__((aligned(128)));
    *(HVX_Vector *)tr = vr64;
    *(HVX_Vector *)tg = vg64;
    *(HVX_Vector *)tb = vb64;
    if (!hwc) {
        memcpy(out_u8 + 0u * plane + base_px, tr, valid_px);
        memcpy(out_u8 + 1u * plane + base_px, tg, valid_px);
        memcpy(out_u8 + 2u * plane + base_px, tb, valid_px);
    } else {
        uint8_t *dst = out_u8 + base_px * 3u;
        for (uint32_t i = 0u; i < valid_px; ++i) {
            dst[3u * i + 0u] = tr[i];
            dst[3u * i + 1u] = tg[i];
            dst[3u * i + 2u] = tb[i];
        }
    }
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
    const uint32_t n_ct = (C + 63u) >> 6;
    const uint8_t *src_b = (const uint8_t *)t->src;
    const uint8_t *src_e = src_b + (size_t)HW * C * 2u;

    HVX_Vector ta[32]  __attribute__((aligned(128)));
    HVX_Vector tb[32]  __attribute__((aligned(128)));
    HVX_Vector tmp[32] __attribute__((aligned(128)));

    if (t->dir == 0u) {
        for (uint32_t ct = ith; ct < n_ct; ct += nth) {
            const uint32_t c0 = ct << 6;
            const uint32_t c1 = HF_MIN(c0 + 64u, C);
            const bool full_c = (c1 - c0 == 64u);
            for (uint32_t p0 = 0u; p0 < HW; p0 += 64u) {
                const uint32_t p1 = HF_MIN(p0 + 64u, HW);
                if (p0 + 64u < HW) {
                    const uint32_t pf_w = HF_MIN(64u, HW - (p0 + 64u)) * 2u;
                    hf_l2fetch_2d(t->src + (size_t)c0 * HW + p0 + 64u, pf_w, HW * 2u, c1 - c0);
                }
                if (full_c && (p1 - p0 == 64u) &&
                    hf_vae_span_in_bounds(t->src + (size_t)c0 * HW + p0,
                                          (size_t)63u * HW * 2u, src_b, src_e)) {
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        ta[r] = hf_load_u(t->src + (size_t)(c0 + r) * HW + p0);
                    }
                    hf_vae_transpose_w32(ta, ta, tmp);
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        tb[r] = hf_load_u(t->src + (size_t)(c0 + 32u + r) * HW + p0);
                    }
                    hf_vae_transpose_w32(tb, tb, tmp);
                    for (uint32_t k = 0u; k < 32u; ++k) {
                        HVX_Vector da = Q6_Vh_vdeal_Vh(ta[k]);
                        HVX_Vector db = Q6_Vh_vdeal_Vh(tb[k]);
                        HVX_VectorPair outp = Q6_W_vshuff_VVR(db, da, -64);
                        hf_store_u(t->dst + (size_t)(p0 + 2u * k + 0u) * C + c0, Q6_V_lo_W(outp));
                        hf_store_u(t->dst + (size_t)(p0 + 2u * k + 1u) * C + c0, Q6_V_hi_W(outp));
                    }
                } else {
                    for (uint32_t c = c0; c < c1; ++c) {
                        const uint16_t *sr = t->src + (size_t)c * HW;
                        for (uint32_t p = p0; p < p1; ++p) {
                            t->dst[(size_t)p * C + c] = sr[p];
                        }
                    }
                }
            }
        }
    } else {
        for (uint32_t ct = ith; ct < n_ct; ct += nth) {
            const uint32_t c0 = ct << 6;
            const uint32_t c1 = HF_MIN(c0 + 64u, C);
            const bool full_c = (c1 - c0 == 64u);
            for (uint32_t p0 = 0u; p0 < HW; p0 += 64u) {
                const uint32_t p1 = HF_MIN(p0 + 64u, HW);
                if (p0 + 64u < HW) {
                    hf_l2fetch_2d(t->src + (size_t)(p0 + 64u) * C + c0,
                                  (c1 - c0) * 2u, C * 2u, HF_MIN(64u, HW - (p0 + 64u)));
                }
                if (full_c && (p1 - p0 == 64u) &&
                    hf_vae_span_in_bounds(t->src + (size_t)p0 * C + c0,
                                          (size_t)63u * C * 2u, src_b, src_e)) {
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        ta[r] = hf_load_u(t->src + (size_t)(p0 + r) * C + c0);
                    }
                    hf_vae_transpose_w32(ta, ta, tmp);
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        tb[r] = hf_load_u(t->src + (size_t)(p0 + 32u + r) * C + c0);
                    }
                    hf_vae_transpose_w32(tb, tb, tmp);
                    for (uint32_t k = 0u; k < 32u; ++k) {
                        HVX_Vector da = Q6_Vh_vdeal_Vh(ta[k]);
                        HVX_Vector db = Q6_Vh_vdeal_Vh(tb[k]);
                        HVX_VectorPair outp = Q6_W_vshuff_VVR(db, da, -64);
                        hf_store_u(t->dst + (size_t)(c0 + 2u * k + 0u) * HW + p0, Q6_V_lo_W(outp));
                        hf_store_u(t->dst + (size_t)(c0 + 2u * k + 1u) * HW + p0, Q6_V_hi_W(outp));
                    }
                } else {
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
}

static __attribute__((noinline)) int hf_op_elem_nchw_transpose(
    hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st
) {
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
    const __fp16  *in;
    const float   *in_f32;
    const uint8_t *in_end;
    __fp16        *out;
    uint8_t       *out_u8;
    float         *out_f32_opt;
    const float   *gamma;
    const float   *beta;
    float         *ext_stats;
    const float   *conv_out_w;
    const float   *conv_out_b;
    uint32_t       H;
    uint32_t       W;
    uint32_t       C;
    uint32_t       HW;
    uint32_t       row0;
    uint32_t       row1;
    uint32_t       pix0;
    uint32_t       core_hw;
    uint32_t       G;
    uint32_t       cpg;
    float          eps;
    bool           a_f32;
    bool           silu;
    bool           stats_only;
    bool           use_stats;
    bool           out_rgb_u8;
    bool           u8_hwc;
} hf_gn_ctx_t;

static void hf_hvx_gn_ch_stats_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_gn_ctx_t *g = (const hf_gn_ctx_t *)arg;
    const uint32_t HW    = g->HW;
    const uint32_t p0    = g->pix0;
    const uint32_t ch_hw = g->core_hw;
    const uint32_t cn128 = ch_hw & ~127u;
    const uint32_t cn64  = ch_hw & ~63u;
    const uint32_t cpg   = g->cpg;

    uint32_t grp_cur = 0u;
    uint32_t grp_rem = 0u;
    if (ith < g->C) {
        grp_cur = ith / cpg;
        grp_rem = ith - grp_cur * cpg;
    }

    for (uint32_t ch = ith; ch < g->C; ) {
        const float c_sh = hf_vae_gn_ref[grp_cur];
        const HVX_Vector v_sh = hf_vsplat_f32(c_sh);
        const __fp16 *src = g->in + (size_t)ch * HW + p0;
        if (ch + nth < g->C) {
            hf_l2fetch_1d(g->in + (size_t)(ch + nth) * HW + p0,
                          (uint32_t)HF_MIN((size_t)ch_hw * 2u, 65535u));
        }

        HVX_Vector s0 = Q6_V_vzero(), c0 = Q6_V_vzero();
        HVX_Vector q0 = Q6_V_vzero(), qc0 = Q6_V_vzero();
        HVX_Vector s1 = Q6_V_vzero(), c1 = Q6_V_vzero();
        HVX_Vector q1 = Q6_V_vzero(), qc1 = Q6_V_vzero();

        uint32_t i = 0u;
        if (cn128 > 0u && hf_vae_span_in_bounds(src, (size_t)(cn128 - 64u) * 2u, g->in, g->in_end)) {
            for (; i < cn128; i += 128u) {
                if (i + 256u < cn128) hf_l2fetch_1d(src + i + 256u, 256u);
                HVX_VectorPair fp0 = hf_vae_seq_f16_to_f32pair(hf_load_u(src + i + 0u));
                HVX_VectorPair fp1 = hf_vae_seq_f16_to_f32pair(hf_load_u(src + i + 64u));
                HVX_Vector d0 = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(fp0), v_sh);
                HVX_Vector d1 = Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(fp0), v_sh);
                HVX_Vector d2 = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(fp1), v_sh);
                HVX_Vector d3 = Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(fp1), v_sh);
                hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(d0, d1), &s0, &c0);
                hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(d2, d3), &s1, &c1);
                hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, d0),
                                                     Q6_Vsf_vmpy_VsfVsf(d1, d1)), &q0, &qc0);
                hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2, d2),
                                                     Q6_Vsf_vmpy_VsfVsf(d3, d3)), &q1, &qc1);
            }
        }
        for (; i < cn64; i += 64u) {
            HVX_VectorPair fp = hf_vae_seq_f16_to_f32pair(
                hf_vae_load_u_safe(src + i, 128u, g->in, g->in_end));
            HVX_Vector d0 = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(fp), v_sh);
            HVX_Vector d1 = Q6_Vsf_vsub_VsfVsf(Q6_V_hi_W(fp), v_sh);
            hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(d0, d1), &s0, &c0);
            hf_hvx_twosum_acc(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, d0),
                                                 Q6_Vsf_vmpy_VsfVsf(d1, d1)), &q0, &qc0);
        }
        HVX_Vector st, et, qt, eqt;
        hf_hvx_twosum_vv(s0, s1, &st, &et);
        HVX_Vector ct = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c0, c1), et);
        hf_hvx_twosum_vv(q0, q1, &qt, &eqt);
        HVX_Vector qct = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(qc0, qc1), eqt);
        double d_sum = (double)hf_hvx_hsum_dd_f32(st, ct);
        double d_sq  = (double)hf_hvx_hsum_dd_f32(qt, qct);
        for (uint32_t j = cn64; j < ch_hw; ++j) {
            double dv = (double)(float)src[j] - (double)c_sh;
            d_sum += dv;
            d_sq  += dv * dv;
        }
        hf_vae_gn_ch_sum[ch] = d_sum;
        hf_vae_gn_ch_sq[ch]  = d_sq;

        ch += nth;
        grp_rem += nth;
        while (grp_rem >= cpg) {
            grp_rem -= cpg;
            grp_cur++;
        }
    }
}

static void hf_hvx_gn_finalize_stats_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_gn_ctx_t *g = (const hf_gn_ctx_t *)arg;
    const uint32_t cpg = g->cpg;
    const double inv_n = 1.0 / (double)((size_t)cpg * g->core_hw);

    for (uint32_t grp = ith; grp < g->G; grp += nth) {
        const uint32_t c0 = grp * cpg;
        float mean = 0.0f;
        float inv_std = 1.0f;

        if (g->use_stats) {
            mean    = g->ext_stats[grp];
            inv_std = g->ext_stats[g->G + grp];
        } else {
            double sum_dv = 0.0, sq_dv = 0.0;
            for (uint32_t ci = 0u; ci < cpg; ++ci) {
                sum_dv += hf_vae_gn_ch_sum[c0 + ci];
                sq_dv  += hf_vae_gn_ch_sq[c0 + ci];
            }
            const double m_sh  = sum_dv * inv_n;
            const double mean_d = (double)hf_vae_gn_ref[grp] + m_sh;
            double var_d = sq_dv * inv_n - m_sh * m_sh;
            if (var_d < 0.0) var_d = 0.0;
            mean = (float)mean_d;
            if (g->stats_only) {
                g->ext_stats[grp]        = mean;
                g->ext_stats[g->G + grp] = (float)var_d;
                continue;
            }
            inv_std = 1.0f / sqrtf((float)var_d + g->eps);
        }

        for (uint32_t ci = 0u; ci < cpg; ++ci) {
            const uint32_t ch = c0 + ci;
            const float w = (g->gamma ? g->gamma[ch] : 1.0f) * inv_std;
            const float b = (g->beta  ? g->beta[ch]  : 0.0f) - mean * w;
            hf_vae_gn_ew[ch] = w;
            hf_vae_gn_eb[ch] = b;
        }
    }
}

static void hf_hvx_gn_apply_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_gn_ctx_t *g = (const hf_gn_ctx_t *)arg;
    const uint32_t HW   = g->HW;
    const uint32_t n128 = HW & ~127u;
    const uint32_t n64  = HW & ~63u;
    const bool do_silu  = g->silu;

    for (uint32_t ch = ith; ch < g->C; ch += nth) {
        const float w = hf_vae_gn_ew[ch];
        const float b = hf_vae_gn_eb[ch];
        const HVX_Vector vw = hf_vsplat_f32(w);
        const HVX_Vector vb = hf_vsplat_f32(b);
        const __fp16 *src = g->in  + (size_t)ch * HW;
        __fp16       *dst = g->out + (size_t)ch * HW;
        if (ch + nth < g->C) {
            hf_l2fetch_1d(g->in + (size_t)(ch + nth) * HW, (uint32_t)HF_MIN((size_t)HW * 2u, 65535u));
        }

        uint32_t i = 0u;
        const bool fast_span = (n128 > 0u) &&
            hf_vae_span_in_bounds(src, (size_t)(n128 - 64u) * 2u, g->in, g->in_end);
        if (fast_span) {
            if (do_silu) {
                for (; i < n128; i += 128u) {
                    if (i + 256u < n128) hf_l2fetch_1d(src + i + 256u, 256u);
                    HVX_VectorPair fp0 = hf_vae_seq_f16_to_f32pair(hf_load_u(src + i + 0u));
                    HVX_VectorPair fp1 = hf_vae_seq_f16_to_f32pair(hf_load_u(src + i + 64u));
                    HVX_Vector y0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp0), vw), vb);
                    HVX_Vector y1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp0), vw), vb);
                    HVX_Vector y2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp1), vw), vb);
                    HVX_Vector y3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp1), vw), vb);
                    hf_hvx_silu_f32_x4_fast16(&y0, &y1, &y2, &y3);
                    hf_store_u(dst + i + 0u,  hf_vae_f32_to_seq_f16(y0, y1));
                    hf_store_u(dst + i + 64u, hf_vae_f32_to_seq_f16(y2, y3));
                }
            } else {
                for (; i < n128; i += 128u) {
                    if (i + 256u < n128) hf_l2fetch_1d(src + i + 256u, 256u);
                    HVX_VectorPair fp0 = hf_vae_seq_f16_to_f32pair(hf_load_u(src + i + 0u));
                    HVX_VectorPair fp1 = hf_vae_seq_f16_to_f32pair(hf_load_u(src + i + 64u));
                    HVX_Vector y0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp0), vw), vb);
                    HVX_Vector y1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp0), vw), vb);
                    HVX_Vector y2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp1), vw), vb);
                    HVX_Vector y3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp1), vw), vb);
                    hf_store_u(dst + i + 0u,  hf_vae_f32_to_seq_f16(y0, y1));
                    hf_store_u(dst + i + 64u, hf_vae_f32_to_seq_f16(y2, y3));
                }
            }
        }
        for (; i < n64; i += 64u) {
            HVX_VectorPair fp = hf_vae_seq_f16_to_f32pair(
                hf_vae_load_u_safe(src + i, 128u, g->in, g->in_end));
            HVX_Vector y0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp), vw), vb);
            HVX_Vector y1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), vw), vb);
            if (do_silu) {
                hf_vae_silu_f32_x2_fast16(&y0, &y1);
            }
            hf_store_u(dst + i, hf_vae_f32_to_seq_f16(y0, y1));
        }
        for (; i < HW; ++i) {
            float y = (float)src[i] * w + b;
            if (do_silu) y = hf_vae_fast_silu_scalar(y);
            dst[i] = (__fp16)y;
        }
    }
}

static void hf_hvx_gn_rgb_crop_u8_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_gn_ctx_t *g = (const hf_gn_ctx_t *)arg;
    const uint32_t W  = g->W;
    const uint32_t Hc = g->row1 - g->row0;
    const size_t plane_in  = (size_t)g->H * W;
    const size_t plane_out = (size_t)Hc * W;

    if (g->a_f32) {
        for (uint32_t r = ith; r < Hc; r += nth) {
            const uint32_t y = g->row0 + r;
            const size_t in_off  = (size_t)y * W;
            const size_t out_off = (size_t)r * W;
            for (uint32_t x0 = 0u; x0 < W; x0 += 64u) {
                const uint32_t valid = HF_MIN(64u, W - x0);
                const float *pr = g->in_f32 + 0u * plane_in + in_off + x0;
                const float *pg = g->in_f32 + 1u * plane_in + in_off + x0;
                const float *pb = g->in_f32 + 2u * plane_in + in_off + x0;
                const size_t b0 = (size_t)HF_MIN(32u, valid) * 4u;
                const size_t b1 = (valid > 32u) ? ((size_t)(valid - 32u) * 4u) : 0u;
                HVX_Vector rf0 = hf_vae_load_u_safe(pr, b0, g->in_f32, g->in_end);
                HVX_Vector gf0 = hf_vae_load_u_safe(pg, b0, g->in_f32, g->in_end);
                HVX_Vector bf0 = hf_vae_load_u_safe(pb, b0, g->in_f32, g->in_end);
                HVX_Vector rf1 = b1 ? hf_vae_load_u_safe(pr + 32u, b1, g->in_f32, g->in_end) : Q6_V_vzero();
                HVX_Vector gf1 = b1 ? hf_vae_load_u_safe(pg + 32u, b1, g->in_f32, g->in_end) : Q6_V_vzero();
                HVX_Vector bf1 = b1 ? hf_vae_load_u_safe(pb + 32u, b1, g->in_f32, g->in_end) : Q6_V_vzero();
                hf_vae_emit_rgb_u8_64(
                    g->out_u8, g->u8_hwc, plane_out, out_off + x0, valid,
                    hf_vae_f32pair_to_u8_64(rf0, rf1),
                    hf_vae_f32pair_to_u8_64(gf0, gf1),
                    hf_vae_f32pair_to_u8_64(bf0, bf1));
            }
        }
    } else {
        for (uint32_t r = ith; r < Hc; r += nth) {
            const uint32_t y = g->row0 + r;
            const size_t in_off  = (size_t)y * W;
            const size_t out_off = (size_t)r * W;
            for (uint32_t x0 = 0u; x0 < W; x0 += 64u) {
                const uint32_t valid = HF_MIN(64u, W - x0);
                const __fp16 *pr = g->in + 0u * plane_in + in_off + x0;
                const __fp16 *pg = g->in + 1u * plane_in + in_off + x0;
                const __fp16 *pb = g->in + 2u * plane_in + in_off + x0;
                const size_t b_f16 = (size_t)valid * 2u;
                HVX_VectorPair prp = hf_vae_seq_f16_to_f32pair(hf_vae_load_u_safe(pr, b_f16, g->in, g->in_end));
                HVX_VectorPair pgp = hf_vae_seq_f16_to_f32pair(hf_vae_load_u_safe(pg, b_f16, g->in, g->in_end));
                HVX_VectorPair pbp = hf_vae_seq_f16_to_f32pair(hf_vae_load_u_safe(pb, b_f16, g->in, g->in_end));
                hf_vae_emit_rgb_u8_64(
                    g->out_u8, g->u8_hwc, plane_out, out_off + x0, valid,
                    hf_vae_f32pair_to_u8_64(Q6_V_lo_W(prp), Q6_V_hi_W(prp)),
                    hf_vae_f32pair_to_u8_64(Q6_V_lo_W(pgp), Q6_V_hi_W(pgp)),
                    hf_vae_f32pair_to_u8_64(Q6_V_lo_W(pbp), Q6_V_hi_W(pbp)));
            }
        }
    }
}

static inline void hf_vae_load64_gn_silu_f32(
    const __fp16 *in_base, const uint8_t *in_end,
    uint32_t H, uint32_t W, uint32_t ch, int32_t iy, uint32_t x0,
    HVX_Vector vw, HVX_Vector vb, bool do_silu,
    HVX_Vector *m_lo, HVX_Vector *m_hi,
    float *out_left_px, float *out_right_px
) {
    if (iy < 0 || iy >= (int32_t)H) {
        *m_lo = Q6_V_vzero();
        *m_hi = Q6_V_vzero();
        *out_left_px  = 0.0f;
        *out_right_px = 0.0f;
        return;
    }
    const size_t row_off = ((size_t)ch * H + (uint32_t)iy) * W;
    const __fp16 *rp = in_base + row_off + x0;
    const uint32_t valid = HF_MIN(64u, W - x0);
    HVX_VectorPair fp = hf_vae_seq_f16_to_f32pair(
        hf_vae_load_u_safe(rp, (size_t)valid * 2u, in_base, in_end));
    HVX_Vector y0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp), vw), vb);
    HVX_Vector y1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), vw), vb);
    if (do_silu) {
        hf_vae_silu_f32_x2_fast16(&y0, &y1);
    }
    if (__builtin_expect(valid < 64u, 0)) {
        if (valid <= 32u) {
            y0 = Q6_V_vand_QV(Q6_Q_vsetq_R(valid * 4u), y0);
            y1 = Q6_V_vzero();
        } else {
            y1 = Q6_V_vand_QV(Q6_Q_vsetq_R((valid - 32u) * 4u), y1);
        }
    }
    *m_lo = y0;
    *m_hi = y1;

    if (x0 > 0u) {
        float lv = (float)rp[-1] * hf_vae_gn_ew[ch] + hf_vae_gn_eb[ch];
        if (do_silu) lv = hf_vae_fast_silu_scalar(lv);
        *out_left_px = lv;
    } else {
        *out_left_px = 0.0f;
    }
    if (x0 + 64u < W) {
        float rv = (float)rp[64] * hf_vae_gn_ew[ch] + hf_vae_gn_eb[ch];
        if (do_silu) rv = hf_vae_fast_silu_scalar(rv);
        *out_right_px = rv;
    } else {
        *out_right_px = 0.0f;
    }
}

static void hf_hvx_fused_norm_conv_out_u8_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_gn_ctx_t *g = (const hf_gn_ctx_t *)arg;
    const uint32_t H = g->H, W = g->W, C = g->C;
    const uint32_t Hc = g->row1 - g->row0;
    const size_t plane_out = (size_t)Hc * W;
    const float br = g->conv_out_b ? g->conv_out_b[0] : 0.0f;
    const float bg = g->conv_out_b ? g->conv_out_b[1] : 0.0f;
    const float bb = g->conv_out_b ? g->conv_out_b[2] : 0.0f;
    const HVX_VectorPred q124 = Q6_Q_vsetq_R(124);

    for (uint32_t r = ith; r < Hc; r += nth) {
        const int32_t y = (int32_t)(g->row0 + r);
        const size_t out_row_base = (size_t)r * W;

        for (uint32_t x0 = 0u; x0 < W; x0 += 64u) {
            const uint32_t valid = HF_MIN(64u, W - x0);
            HVX_Vector ar0 = hf_vsplat_f32(br), ar1 = ar0;
            HVX_Vector ag0 = hf_vsplat_f32(bg), ag1 = ag0;
            HVX_Vector ab0 = hf_vsplat_f32(bb), ab1 = ab0;

            for (uint32_t ch = 0u; ch < C; ++ch) {
                const HVX_Vector vw = hf_vsplat_f32(hf_vae_gn_ew[ch]);
                const HVX_Vector vb = hf_vsplat_f32(hf_vae_gn_eb[ch]);
                const float *wr = g->conv_out_w + ((size_t)0u * C + ch) * 9u;
                const float *wg = g->conv_out_w + ((size_t)1u * C + ch) * 9u;
                const float *wb = g->conv_out_w + ((size_t)2u * C + ch) * 9u;

                for (int32_t ky = 0; ky < 3; ++ky) {
                    const int32_t iy = y + ky - 1;
                    if (iy < 0 || iy >= (int32_t)H) continue;
                    HVX_Vector c_lo, c_hi;
                    float l_px, r_px;
                    hf_vae_load64_gn_silu_f32(g->in, g->in_end, H, W, ch, iy, x0,
                                              vw, vb, g->silu, &c_lo, &c_hi, &l_px, &r_px);

                    HVX_Vector m1_lo = Q6_V_vlalign_VVR(c_lo, hf_vsplat_f32(l_px), 4);
                    HVX_Vector m1_hi = Q6_V_vlalign_VVR(c_hi, c_lo, 4);

                    HVX_Vector p1_lo = Q6_V_valign_VVR(c_hi, c_lo, 4);
                    HVX_Vector p1_hi = Q6_V_vmux_QVV(q124, Q6_V_valign_VVR(Q6_V_vzero(), c_hi, 4),
                                                     hf_vsplat_f32(r_px));

                    const uint32_t tb = (uint32_t)ky * 3u;
                    const HVX_Vector wr0 = hf_vsplat_f32(wr[tb + 0u]);
                    const HVX_Vector wr1 = hf_vsplat_f32(wr[tb + 1u]);
                    const HVX_Vector wr2 = hf_vsplat_f32(wr[tb + 2u]);
                    ar0 = Q6_Vsf_vadd_VsfVsf(ar0, Q6_Vsf_vmpy_VsfVsf(m1_lo, wr0));
                    ar1 = Q6_Vsf_vadd_VsfVsf(ar1, Q6_Vsf_vmpy_VsfVsf(m1_hi, wr0));
                    ar0 = Q6_Vsf_vadd_VsfVsf(ar0, Q6_Vsf_vmpy_VsfVsf(c_lo,  wr1));
                    ar1 = Q6_Vsf_vadd_VsfVsf(ar1, Q6_Vsf_vmpy_VsfVsf(c_hi,  wr1));
                    ar0 = Q6_Vsf_vadd_VsfVsf(ar0, Q6_Vsf_vmpy_VsfVsf(p1_lo, wr2));
                    ar1 = Q6_Vsf_vadd_VsfVsf(ar1, Q6_Vsf_vmpy_VsfVsf(p1_hi, wr2));

                    const HVX_Vector wg0 = hf_vsplat_f32(wg[tb + 0u]);
                    const HVX_Vector wg1 = hf_vsplat_f32(wg[tb + 1u]);
                    const HVX_Vector wg2 = hf_vsplat_f32(wg[tb + 2u]);
                    ag0 = Q6_Vsf_vadd_VsfVsf(ag0, Q6_Vsf_vmpy_VsfVsf(m1_lo, wg0));
                    ag1 = Q6_Vsf_vadd_VsfVsf(ag1, Q6_Vsf_vmpy_VsfVsf(m1_hi, wg0));
                    ag0 = Q6_Vsf_vadd_VsfVsf(ag0, Q6_Vsf_vmpy_VsfVsf(c_lo,  wg1));
                    ag1 = Q6_Vsf_vadd_VsfVsf(ag1, Q6_Vsf_vmpy_VsfVsf(c_hi,  wg1));
                    ag0 = Q6_Vsf_vadd_VsfVsf(ag0, Q6_Vsf_vmpy_VsfVsf(p1_lo, wg2));
                    ag1 = Q6_Vsf_vadd_VsfVsf(ag1, Q6_Vsf_vmpy_VsfVsf(p1_hi, wg2));

                    const HVX_Vector wb0 = hf_vsplat_f32(wb[tb + 0u]);
                    const HVX_Vector wb1 = hf_vsplat_f32(wb[tb + 1u]);
                    const HVX_Vector wb2 = hf_vsplat_f32(wb[tb + 2u]);
                    ab0 = Q6_Vsf_vadd_VsfVsf(ab0, Q6_Vsf_vmpy_VsfVsf(m1_lo, wb0));
                    ab1 = Q6_Vsf_vadd_VsfVsf(ab1, Q6_Vsf_vmpy_VsfVsf(m1_hi, wb0));
                    ab0 = Q6_Vsf_vadd_VsfVsf(ab0, Q6_Vsf_vmpy_VsfVsf(c_lo,  wb1));
                    ab1 = Q6_Vsf_vadd_VsfVsf(ab1, Q6_Vsf_vmpy_VsfVsf(c_hi,  wb1));
                    ab0 = Q6_Vsf_vadd_VsfVsf(ab0, Q6_Vsf_vmpy_VsfVsf(p1_lo, wb2));
                    ab1 = Q6_Vsf_vadd_VsfVsf(ab1, Q6_Vsf_vmpy_VsfVsf(p1_hi, wb2));
                }
            }

            if (g->out_f32_opt) {
                float tr[64] __attribute__((aligned(128)));
                float tg[64] __attribute__((aligned(128)));
                float tb[64] __attribute__((aligned(128)));
                *(HVX_Vector *)(tr + 0u) = ar0; *(HVX_Vector *)(tr + 32u) = ar1;
                *(HVX_Vector *)(tg + 0u) = ag0; *(HVX_Vector *)(tg + 32u) = ag1;
                *(HVX_Vector *)(tb + 0u) = ab0; *(HVX_Vector *)(tb + 32u) = ab1;
                memcpy(g->out_f32_opt + 0u * plane_out + out_row_base + x0, tr, (size_t)valid * 4u);
                memcpy(g->out_f32_opt + 1u * plane_out + out_row_base + x0, tg, (size_t)valid * 4u);
                memcpy(g->out_f32_opt + 2u * plane_out + out_row_base + x0, tb, (size_t)valid * 4u);
            }

            hf_vae_emit_rgb_u8_64(
                g->out_u8, g->u8_hwc, plane_out, out_row_base + x0, valid,
                hf_vae_f32pair_to_u8_64(ar0, ar1),
                hf_vae_f32pair_to_u8_64(ag0, ag1),
                hf_vae_f32pair_to_u8_64(ab0, ab1));
        }
    }
}

static __attribute__((noinline)) int hf_op_elem_groupnorm_silu(
    hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st
) {
    const uint32_t H = d->m, C = d->k, W = d->param[0];
    const bool out_rgb_u8 = (d->flags & HF_FLAG_EXT_VAE_OUT_U8) != 0u;
    const bool u8_hwc     = (d->flags & HF_FLAG_EXT_VAE_U8_HWC) != 0u;
    const bool stats_only = (d->flags & HF_FLAG_EXT_GN_STATS_ONLY) != 0u;
    const bool use_stats  = (d->flags & HF_FLAG_EXT_GN_USE_STATS)  != 0u;

    if (!H || !W || !C || C > HF_VAE_MAX_CH || !d->va_a) return -68;
    if (!stats_only && !d->va_c) return -68;

    uint32_t row0 = (d->param[3] >> 16) & 0xFFFFu;
    uint32_t row1 = d->param[3] & 0xFFFFu;
    if (d->param[3] == 0u && d->h_mid != 0u) {
        row0 = (d->h_mid >> 16) & 0xFFFFu;
        row1 = d->h_mid & 0xFFFFu;
    }
    const bool use_row_win = stats_only || out_rgb_u8;
    if (!use_row_win || row1 == 0u || row1 > H || row0 >= row1) {
        row0 = 0u;
        row1 = H;
    }

    if (out_rgb_u8 && C == 3u) {
        const bool a_f32 = (d->flags & HF_FLAG_A_IS_F32) != 0u;
        hf_gn_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.in         = (const __fp16 *)(uintptr_t)d->va_a;
        ctx.in_f32     = (const float *)(uintptr_t)d->va_a;
        ctx.in_end     = (const uint8_t *)(uintptr_t)d->va_a + (size_t)3u * H * W * (a_f32 ? 4u : 2u);
        ctx.out_u8     = (uint8_t *)(uintptr_t)d->va_c;
        ctx.H          = H;
        ctx.W          = W;
        ctx.C          = 3u;
        ctx.HW         = H * W;
        ctx.row0       = row0;
        ctx.row1       = row1;
        ctx.a_f32      = a_f32;
        ctx.out_rgb_u8 = true;
        ctx.u8_hwc     = u8_hwc;
        env->run_hvx(env, hf_hvx_gn_rgb_crop_u8_worker, &ctx);
        if (st) {
            const uint64_t core_px = (uint64_t)(row1 - row0) * W;
            st->route_taken = HF_ROUTE_VAE_DSP;
            st->ops_done    = core_px * 12ULL;
            st->bytes_moved = core_px * 3ULL * ((a_f32 ? 4ULL : 2ULL) + 1ULL);
        }
        return 0;
    }

    const uint32_t G = d->param[1] ? d->param[1] : 32u;
    if (!G || G > 64u || (C % G) != 0u) return -68;
    if ((stats_only || use_stats) && !d->va_b2) return -68;
    const uint64_t aux0 = hf_desc_get_aux_va0(d);
    const uint64_t aux1 = hf_desc_get_aux_va1(d);
    if (out_rgb_u8 && !aux0) return -681;

    float eps = 1e-6f;
    if (d->param[2]) memcpy(&eps, &d->param[2], 4);

    const uint32_t cpg  = C / G;
    const uint32_t HW   = H * W;
    const uint32_t pix0 = row0 * W;

    hf_gn_ctx_t ctx = {
        .in          = (const __fp16 *)(uintptr_t)d->va_a,
        .in_f32      = NULL,
        .in_end      = (const uint8_t *)(uintptr_t)d->va_a + (size_t)C * HW * 2u,
        .out         = (__fp16 *)(uintptr_t)d->va_c,
        .out_u8      = (uint8_t *)(uintptr_t)d->va_c,
        .out_f32_opt = (((d->flags & HF_FLAG_C_IS_F32) != 0u) && d->va_b3)
                           ? (float *)(uintptr_t)d->va_b3 : NULL,
        .gamma       = d->va_b ? (const float *)(uintptr_t)d->va_b : NULL,
        .beta        = d->va_scale ? (const float *)(uintptr_t)d->va_scale : NULL,
        .ext_stats   = d->va_b2 ? (float *)(uintptr_t)d->va_b2 : NULL,
        .conv_out_w  = aux0 ? (const float *)(uintptr_t)aux0 : NULL,
        .conv_out_b  = aux1 ? (const float *)(uintptr_t)aux1 : NULL,
        .H           = H,
        .W           = W,
        .C           = C,
        .HW          = HW,
        .row0        = row0,
        .row1        = row1,
        .pix0        = pix0,
        .core_hw     = (row1 - row0) * W,
        .G           = G,
        .cpg         = cpg,
        .eps         = eps,
        .a_f32       = false,
        .silu        = (d->flags & HF_FLAG_EXT_ACT_SILU) != 0u,
        .stats_only  = stats_only,
        .use_stats   = use_stats,
        .out_rgb_u8  = out_rgb_u8,
        .u8_hwc      = u8_hwc,
    };

    if (!use_stats) {

        for (uint32_t grp = 0u; grp < G; ++grp) {
            hf_vae_gn_ref[grp] = (float)ctx.in[(size_t)(grp * cpg) * HW + pix0];
        }
        env->run_hvx(env, hf_hvx_gn_ch_stats_worker, &ctx);
    }
    env->run_hvx(env, hf_hvx_gn_finalize_stats_worker, &ctx);
    if (stats_only) {
        if (st) {
            st->route_taken = HF_ROUTE_VAE_DSP;
            st->ops_done    = (uint64_t)C * ctx.core_hw * 4ULL;
            st->bytes_moved = (uint64_t)C * ctx.core_hw * 2ULL;
        }
        return 0;
    }

    if (out_rgb_u8) {

        env->run_hvx(env, hf_hvx_fused_norm_conv_out_u8_worker, &ctx);
        if (st) {
            const uint64_t core_px = (uint64_t)(row1 - row0) * W;
            st->route_taken = HF_ROUTE_VAE_DSP;
            st->ops_done    = 2ULL * 3ULL * C * 9ULL * core_px + (uint64_t)C * core_px * 6ULL;
            st->bytes_moved = (uint64_t)C * ((uint64_t)(row1 - row0 + 2u) * W) * 2ULL + core_px * 3ULL;
        }
        return 0;
    }

    env->run_hvx(env, hf_hvx_gn_apply_worker, &ctx);
    if (st) {
        st->route_taken = HF_ROUTE_VAE_DSP;
        st->ops_done    = (uint64_t)C * HW * (use_stats ? 6ULL : 10ULL);
        st->bytes_moved = (uint64_t)C * HW * (use_stats ? 4ULL : 6ULL);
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

static __attribute__((noinline)) int hf_op_attn_fp16_exact(
    hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st
) {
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
    uint32_t       H;
    uint32_t       W;
    uint32_t       Hin;
    uint32_t       Win;
    uint32_t       Hin_full;
    uint32_t       keep_y0;
    uint32_t       up2x;
    bool           a_f32;
} hf_vae_in_view_t;

static inline HVX_Vector hf_vae_load_32px_f32(
    const hf_vae_in_view_t *v, uint32_t ic, int32_t iy, uint32_t ox0, int32_t dx
) {
    if (iy < 0 || iy >= (int32_t)v->H) return Q6_V_vzero();
    const uint32_t W = v->W, Hin_full = v->Hin_full, Win = v->Win;

    if (!v->a_f32 && v->up2x != 2u && ox0 + 32u <= W) {
        const uint32_t sy = v->keep_y0 + (uint32_t)iy;
        const __fp16 *rp = (const __fp16 *)v->in_ptr + ((size_t)ic * Hin_full + sy) * Win + ox0;
        const HVX_Vector zero = Q6_V_vzero();
        HVX_Vector vh;
        if (dx == 0) {
            vh = hf_load_u_bounded(rp, 64u, v->in_ptr, v->in_end);
        } else if (dx == -1) {
            if (ox0 == 0u) {
                vh = Q6_V_vlalign_VVR(hf_load_u_bounded(rp, 64u, v->in_ptr, v->in_end), zero, 2);
            } else {
                vh = hf_load_u_bounded(rp - 1, 64u, v->in_ptr, v->in_end);
            }
        } else if (dx == 1) {
            if (ox0 + 32u >= W) {
                const HVX_VectorPred q62 = Q6_Q_vsetq_R(62);
                vh = Q6_V_vand_QV(q62, Q6_V_valign_VVR(zero, hf_load_u_bounded(rp, 64u, v->in_ptr, v->in_end), 2));
            } else {
                vh = hf_load_u_bounded(rp + 1, 64u, v->in_ptr, v->in_end);
            }
        } else {
            goto slow_scalar_f32;
        }
        return Q6_V_lo_W(hf_vae_seq_f16_to_f32pair(vh));
    }

    if (!v->a_f32 && v->up2x == 2u && ((ox0 & 1u) == 0u) && ox0 + 32u <= W) {
        const uint32_t sy  = v->keep_y0 + ((uint32_t)iy >> 1);
        const uint32_t sx0 = ox0 >> 1;
        const __fp16 *rp   = (const __fp16 *)v->in_ptr + ((size_t)ic * Hin_full + sy) * Win + sx0;
        const HVX_Vector vs = hf_load_u_bounded(rp, 32u, v->in_ptr, v->in_end);
        const HVX_Vector vd = Q6_V_lo_W(Q6_W_vshuff_VVR(vs, vs, -2));
        HVX_Vector vh;
        if (dx == 0) {
            vh = vd;
        } else if (dx == -1) {
            if (ox0 == 0u) {
                vh = Q6_V_vlalign_VVR(vd, Q6_V_vzero(), 2);
            } else {
                uint16_t lp;
                memcpy(&lp, rp - 1, 2);
                vh = Q6_V_vlalign_VVR(vd, Q6_Vh_vsplat_R((int32_t)lp), 2);
            }
        } else if (dx == 1) {
            if (ox0 + 32u >= W) {
                const HVX_VectorPred q62 = Q6_Q_vsetq_R(62);
                vh = Q6_V_vand_QV(q62, Q6_V_valign_VVR(Q6_V_vzero(), vd, 2));
            } else {
                uint16_t rp_next;
                memcpy(&rp_next, rp + 16, 2);
                const HVX_VectorPred q62 = Q6_Q_vsetq_R(62);
                HVX_Vector shifted = Q6_V_valign_VVR(Q6_V_vzero(), vd, 2);
                vh = Q6_V_vmux_QVV(q62, shifted, Q6_Vh_vsplat_R((int32_t)rp_next));
            }
        } else {
            goto slow_scalar_f32;
        }
        return Q6_V_lo_W(hf_vae_seq_f16_to_f32pair(vh));
    }

    if (v->a_f32 && v->up2x != 2u && ox0 + 32u <= W) {
        const uint32_t sy = v->keep_y0 + (uint32_t)iy;
        const float *rp = (const float *)v->in_ptr + ((size_t)ic * Hin_full + sy) * Win + ox0;
        const HVX_Vector zero = Q6_V_vzero();
        if (dx == 0) {
            return hf_load_u_bounded(rp, 128u, v->in_ptr, v->in_end);
        } else if (dx == -1) {
            if (ox0 == 0u) {
                return Q6_V_vlalign_VVR(hf_load_u_bounded(rp, 128u, v->in_ptr, v->in_end), zero, 4);
            }
            return hf_load_u_bounded(rp - 1, 128u, v->in_ptr, v->in_end);
        } else if (dx == 1) {
            if (ox0 + 32u >= W) {
                const HVX_VectorPred q124 = Q6_Q_vsetq_R(124);
                return Q6_V_vand_QV(q124, Q6_V_valign_VVR(zero, hf_load_u_bounded(rp, 128u, v->in_ptr, v->in_end), 4));
            }
            return hf_load_u_bounded(rp + 1, 128u, v->in_ptr, v->in_end);
        }
    }

slow_scalar_f32:;
    float tmp32[32] __attribute__((aligned(128)));
    const uint32_t sy = v->keep_y0 + ((v->up2x == 2u) ? ((uint32_t)iy >> 1) : (uint32_t)iy);
    for (uint32_t p = 0u; p < 32u; ++p) {
        const int32_t ix = (int32_t)(ox0 + p) + dx;
        if (ix < 0 || ix >= (int32_t)W) {
            tmp32[p] = 0.0f;
        } else {
            const uint32_t sx = (v->up2x == 2u) ? ((uint32_t)ix >> 1) : (uint32_t)ix;
            const size_t sidx = ((size_t)ic * Hin_full + sy) * Win + sx;
            tmp32[p] = v->a_f32
                ? ((const float *)v->in_ptr)[sidx]
                : (float)((const __fp16 *)v->in_ptr)[sidx];
        }
    }
    return *(const HVX_Vector *)tmp32;
}

typedef struct {
    hf_env_t         *env;
    hf_vae_in_view_t  vin;

    const uint8_t    *w_i8_hmx;
    const float      *w_f32;
    const uint8_t    *w_end;
    const float      *col_scale;
    const int32_t    *col_wsum;
    const float      *bias_f32;

    uint8_t          *out_ptr;
    const uint8_t    *res_ptr;
    const uint8_t    *res_end;

    uint8_t          *vs0, *vs1, *vs2, *vs3;
    uint8_t          *vtcm_b;
    uint8_t          *vtcm_b_pf;
    uint8_t          *vtcm_a;
    uint8_t          *vtcm_c;

    uint32_t          Cout, Cin, KH, KW, pad;
    uint32_t          K, kt, nt, n_wt32, n_pt32, mt;
    uint32_t          m0, bm;
    uint32_t          n0, bn;
    uint32_t          pf_n0, pf_bn;
    uint32_t          a_slot;
    uint32_t          pack_b0, pack_b1;

    bool              prequant_i8;
    bool              c_f32;
    bool              res_add;
    bool              use_dma;
    bool              use_swap;
} hf_vae_w8_ctx_t;

static void hf_vae_w8_dma_b(uint32_t ith, uint32_t nth, void *arg) {
    const hf_vae_w8_ctx_t *c = (const hf_vae_w8_ctx_t *)arg;
    const uint8_t *src = c->w_i8_hmx + (size_t)c->pf_n0 * c->kt * 1024u;
    const size_t total = (size_t)c->pf_bn * c->kt * 1024u;
    if (c->env->dma_copy_1d) {
        (void)c->env->dma_copy_1d(c->env, ith, nth, c->vtcm_b_pf, src, total, true);
        return;
    }
    const size_t nv = total >> 7;
    const HVX_Vector *s = (const HVX_Vector *)src;
    HVX_Vector *d = (HVX_Vector *)c->vtcm_b_pf;
    for (size_t i = ith; i < nv; i += nth) d[i] = s[i];
}

static void hf_vae_w8_load_b_sync(uint32_t ith, uint32_t nth, void *arg) {
    const hf_vae_w8_ctx_t *c = (const hf_vae_w8_ctx_t *)arg;
    const uint8_t *src = c->w_i8_hmx + (size_t)c->n0 * c->kt * 1024u;
    const size_t total = (size_t)c->bn * c->kt * 1024u;
    if (c->use_dma && c->env->dma_copy_1d) {
        (void)c->env->dma_copy_1d(c->env, ith, nth, c->vtcm_b, src, total, false);
        return;
    }
    const size_t nv = total >> 7;
    const HVX_Vector *s = (const HVX_Vector *)src;
    HVX_Vector *d = (HVX_Vector *)c->vtcm_b;
    for (size_t i = ith; i < nv; i += nth) d[i] = s[i];
}

static void hf_vae_w8_quant_pack_w_f32(uint32_t ith, uint32_t nth, void *arg) {
    const hf_vae_w8_ctx_t *c = (const hf_vae_w8_ctx_t *)arg;
    const uint32_t K = c->K, kt = c->kt;
    const HVX_Vector absm = Q6_V_vsplat_R(0x7FFFFFFFu);
    int8_t q_row[32][32] __attribute__((aligned(128)));

    for (uint32_t bi = ith; bi < c->bn; bi += nth) {
        const uint32_t oc_base = (c->n0 + bi) * 32u;
        float   inv_sw_arr[32];
        int32_t wsum_arr[32];

        for (uint32_t nn = 0u; nn < 32u; ++nn) {
            const uint32_t oc = oc_base + nn;
            wsum_arr[nn] = 0;
            if (oc >= c->Cout) {
                hf_vae_w8_dyn_sc[oc] = 0.0f;
                hf_vae_w8_dyn_ws[oc] = 0;
                inv_sw_arr[nn] = 0.0f;
                continue;
            }
            const float *wr = c->w_f32 + (size_t)oc * K;
            HVX_Vector vm = Q6_V_vzero();
            const uint32_t k32 = K & ~31u;
            for (uint32_t k = 0u; k < k32; k += 32u) {
                vm = Q6_Vsf_vmax_VsfVsf(vm, Q6_V_vand_VV(hf_load_u_bounded(wr + k, 128u, c->w_f32, c->w_end), absm));
            }
            float amax = hf_hvx_hmax_f32(vm);
            for (uint32_t k = k32; k < K; ++k) {
                float a = fabsf(wr[k]);
                if (a > amax) amax = a;
            }
            const float sw     = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : (1.0f / 127.0f);
            const float inv_sw = (amax > 1e-12f) ? (127.0f * hf_rcp_pos_f32_exact(amax)) : 0.0f;
            hf_vae_w8_dyn_sc[oc] = sw;
            inv_sw_arr[nn] = inv_sw;
        }

        for (uint32_t kb = 0u; kb < kt; ++kb) {
            const uint32_t k0 = kb * 32u;
            const uint32_t krem = (k0 < K) ? HF_MIN(32u, K - k0) : 0u;
            for (uint32_t nn = 0u; nn < 32u; ++nn) {
                const uint32_t oc = oc_base + nn;
                if (oc >= c->Cout || krem == 0u) {
                    memset(q_row[nn], 0, 32u);
                    continue;
                }
                const float *wr = c->w_f32 + (size_t)oc * K + k0;
                const float inv_s = inv_sw_arr[nn];
                if (krem == 32u) {
                    const HVX_Vector v_sign = Q6_V_vsplat_R(0x80000000u);
                    const HVX_Vector v_half = hf_vsplat_f32(0.5f);
                    const HVX_Vector v_p127 = hf_vsplat_f32(127.0f);
                    const HVX_Vector v_n127 = hf_vsplat_f32(-127.0f);
                    HVX_Vector vf = Q6_Vsf_vmpy_VsfVsf(hf_load_u_bounded(wr, 128u, c->w_f32, c->w_end), hf_vsplat_f32(inv_s));
                    vf = Q6_Vsf_vmax_VsfVsf(v_n127, Q6_Vsf_vmin_VsfVsf(v_p127, vf));
                    HVX_Vector vr = Q6_Vsf_vadd_VsfVsf(vf, Q6_V_vor_VV(Q6_V_vand_VV(vf, v_sign), v_half));
                    int32_t qi[32] __attribute__((aligned(128)));
                    *(HVX_Vector *)qi = Q6_Vw_equals_Vsf(vr);
                    int32_t acc_ws = wsum_arr[nn];
                    for (uint32_t kk = 0u; kk < 32u; ++kk) {
                        int32_t qv = qi[kk];
                        q_row[nn][kk] = (int8_t)qv;
                        acc_ws += qv;
                    }
                    wsum_arr[nn] = acc_ws;
                } else {
                    int32_t acc_ws = wsum_arr[nn];
                    for (uint32_t kk = 0u; kk < krem; ++kk) {
                        float fv = wr[kk] * inv_s;
                        int32_t qv = (int32_t)((fv >= 0.0f) ? (fv + 0.5f) : (fv - 0.5f));
                        if (qv > 127)  qv = 127;
                        if (qv < -127) qv = -127;
                        q_row[nn][kk] = (int8_t)qv;
                        acc_ws += qv;
                    }
                    for (uint32_t kk = krem; kk < 32u; ++kk) q_row[nn][kk] = 0;
                    wsum_arr[nn] = acc_ws;
                }
            }

            int8_t *tile_b = (int8_t *)(c->vtcm_b + ((size_t)bi * kt + kb) * 1024u);
            for (uint32_t g = 0u; g < 8u; ++g) {
                uint32_t *dst_w = (uint32_t *)(tile_b + g * 128u);
                for (uint32_t nn = 0u; nn < 32u; ++nn) {
                    uint32_t w4;
                    memcpy(&w4, &q_row[nn][g * 4u], 4u);
                    dst_w[nn] = w4;
                }
            }
        }

        for (uint32_t nn = 0u; nn < 32u; ++nn) {
            hf_vae_w8_dyn_ws[oc_base + nn] = wsum_arr[nn];
        }
    }
}

static inline HVX_Vector hf_vae_quant_64px_to_uh(
    HVX_Vector x0, HVX_Vector x1,
    HVX_Vector v_inv0, HVX_Vector v_zpp0,
    HVX_Vector v_inv1, HVX_Vector v_zpp1
) {
    const HVX_Vector vz   = Q6_V_vzero();
    const HVX_Vector v255 = hf_vsplat_f32(255.0f);
    HVX_Vector f0 = Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, v_inv0), v_zpp0)));
    HVX_Vector f1 = Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, v_inv1), v_zpp1)));
    return Q6_Vh_vpack_VwVw_sat(Q6_Vw_equals_Vsf(f1), Q6_Vw_equals_Vsf(f0));
}

static void hf_vae_w8_pack_x(uint32_t ith, uint32_t nth, void *arg) {
    const hf_vae_w8_ctx_t *c = (const hf_vae_w8_ctx_t *)arg;
    const uint32_t Cin = c->Cin, KH = c->KH, KW = c->KW, pad = c->pad;
    const uint32_t K = c->K, kt = c->kt, KHW = KH * KW;
    const uint32_t n_wt32 = c->n_wt32, n_pt32 = c->n_pt32;
    const uint32_t as = c->a_slot;
    const HVX_Vector vz     = Q6_V_vzero();
    const HVX_Vector v_eps  = hf_vsplat_f32(1e-8f);
    const HVX_Vector v_i255 = hf_vsplat_f32(1.0f / 255.0f);
    const HVX_Vector v_255  = hf_vsplat_f32(255.0f);
    const HVX_Vector v_0p5  = hf_vsplat_f32(0.5f);

    HVX_Vector in_u8[32]    __attribute__((aligned(128)));
    HVX_Vector tmp_tr[32]   __attribute__((aligned(128)));
    HVX_Vector dummy_d1[16] __attribute__((aligned(128)));

    for (uint32_t bi = c->pack_b0 + ith; bi < c->pack_b1; bi += nth) {
        const uint32_t pt0  = (c->m0 + bi) * 2u;
        const uint32_t pt1  = pt0 + 1u;
        const bool has_pt1  = (pt1 < n_pt32);
        const uint32_t oh0  = pt0 / n_wt32;
        const uint32_t ox0  = (pt0 - oh0 * n_wt32) * 32u;
        const uint32_t oh1  = has_pt1 ? (pt1 / n_wt32) : 0u;
        const uint32_t ox1  = has_pt1 ? ((pt1 - oh1 * n_wt32) * 32u) : 0u;

        HVX_Vector vmin0 = vz, vmax0 = vz;
        HVX_Vector vmin1 = vz, vmax1 = vz;

        if (KH == 1u && KW == 1u && pad == 0u) {
            for (uint32_t ic = 0u; ic < Cin; ++ic) {
                HVX_Vector v0 = hf_vae_load_32px_f32(&c->vin, ic, (int32_t)oh0, ox0, 0);
                vmin0 = Q6_Vsf_vmin_VsfVsf(vmin0, v0);
                vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, v0);
                if (has_pt1) {
                    HVX_Vector v1 = hf_vae_load_32px_f32(&c->vin, ic, (int32_t)oh1, ox1, 0);
                    vmin1 = Q6_Vsf_vmin_VsfVsf(vmin1, v1);
                    vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, v1);
                }
            }
        } else {
            for (uint32_t ic = 0u; ic < Cin; ++ic) {
                for (uint32_t ky = 0u; ky < KH; ++ky) {
                    const int32_t iy0 = (int32_t)(oh0 + ky) - (int32_t)pad;
                    const int32_t iy1 = (int32_t)(oh1 + ky) - (int32_t)pad;
                    for (uint32_t kx = 0u; kx < KW; ++kx) {
                        const int32_t dx = (int32_t)kx - (int32_t)pad;
                        HVX_Vector v0 = hf_vae_load_32px_f32(&c->vin, ic, iy0, ox0, dx);
                        vmin0 = Q6_Vsf_vmin_VsfVsf(vmin0, v0);
                        vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, v0);
                        if (has_pt1) {
                            HVX_Vector v1 = hf_vae_load_32px_f32(&c->vin, ic, iy1, ox1, dx);
                            vmin1 = Q6_Vsf_vmin_VsfVsf(vmin1, v1);
                            vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, v1);
                        }
                    }
                }
            }
        }

        HVX_Vector rng0   = Q6_Vsf_vmax_VsfVsf(v_eps, Q6_Vsf_vsub_VsfVsf(vmax0, vmin0));
        HVX_Vector rng1   = Q6_Vsf_vmax_VsfVsf(v_eps, Q6_Vsf_vsub_VsfVsf(vmax1, vmin1));
        HVX_Vector v_sa0  = Q6_Vsf_vmpy_VsfVsf(rng0, v_i255);
        HVX_Vector v_sa1  = Q6_Vsf_vmpy_VsfVsf(rng1, v_i255);
        HVX_Vector v_inv0 = Q6_Vsf_vmpy_VsfVsf(v_255, hf_hvx_rcp_pos_f32(rng0));
        HVX_Vector v_inv1 = Q6_Vsf_vmpy_VsfVsf(v_255, hf_hvx_rcp_pos_f32(rng1));

        HVX_Vector zpf0 = Q6_Vsf_vmin_VsfVsf(v_255, Q6_Vsf_vmax_VsfVsf(vz,
                              Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(vz, vmin0), v_inv0), v_0p5)));
        HVX_Vector zpf1 = Q6_Vsf_vmin_VsfVsf(v_255, Q6_Vsf_vmax_VsfVsf(vz,
                              Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(vz, vmin1), v_inv1), v_0p5)));
        HVX_Vector zpi0 = Q6_Vw_equals_Vsf(zpf0);
        HVX_Vector zpi1 = Q6_Vw_equals_Vsf(zpf1);
        HVX_Vector v_zpp0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(zpi0), v_0p5);
        HVX_Vector v_zpp1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(zpi1), v_0p5);

        *(HVX_Vector *)(hf_vae_w8_sa[as] + bi * 64u + 0u)  = v_sa0;
        *(HVX_Vector *)(hf_vae_w8_sa[as] + bi * 64u + 32u) = v_sa1;
        *(HVX_Vector *)(hf_vae_w8_zp[as] + bi * 64u + 0u)  = zpi0;
        *(HVX_Vector *)(hf_vae_w8_zp[as] + bi * 64u + 32u) = zpi1;

        uint8_t *tile_base = c->vtcm_a + (size_t)bi * kt * 2048u;
        for (uint32_t kb = 0u; kb < kt; kb += 2u) {
            const uint32_t ka_base = kb * 32u;
            const uint32_t kb_base = (kb + 1u) * 32u;
            const bool has_kb1 = (kb + 1u < kt);

            uint32_t ic_a = ka_base / KHW;
            uint32_t rem_a = ka_base - ic_a * KHW;
            uint32_t ky_a = rem_a / KW;
            uint32_t kx_a = rem_a - ky_a * KW;

            uint32_t ic_b = kb_base / KHW;
            uint32_t rem_b = kb_base - ic_b * KHW;
            uint32_t ky_b = rem_b / KW;
            uint32_t kx_b = rem_b - ky_b * KW;

            for (uint32_t s = 0u; s < 32u; ++s) {
                HVX_Vector ha = vz;
                if (ka_base + s < K) {
                    const int32_t iy0 = (int32_t)(oh0 + ky_a) - (int32_t)pad;
                    const int32_t dx  = (int32_t)kx_a - (int32_t)pad;
                    HVX_Vector x0 = hf_vae_load_32px_f32(&c->vin, ic_a, iy0, ox0, dx);
                    HVX_Vector x1 = has_pt1
                        ? hf_vae_load_32px_f32(&c->vin, ic_a, (int32_t)(oh1 + ky_a) - (int32_t)pad, ox1, dx)
                        : vz;
                    ha = hf_vae_quant_64px_to_uh(x0, x1, v_inv0, v_zpp0, v_inv1, v_zpp1);
                    if (++kx_a >= KW) { kx_a = 0u; if (++ky_a >= KH) { ky_a = 0u; ++ic_a; } }
                }

                HVX_Vector hb = vz;
                if (has_kb1 && (kb_base + s < K)) {
                    const int32_t iy0 = (int32_t)(oh0 + ky_b) - (int32_t)pad;
                    const int32_t dx  = (int32_t)kx_b - (int32_t)pad;
                    HVX_Vector x0 = hf_vae_load_32px_f32(&c->vin, ic_b, iy0, ox0, dx);
                    HVX_Vector x1 = has_pt1
                        ? hf_vae_load_32px_f32(&c->vin, ic_b, (int32_t)(oh1 + ky_b) - (int32_t)pad, ox1, dx)
                        : vz;
                    hb = hf_vae_quant_64px_to_uh(x0, x1, v_inv0, v_zpp0, v_inv1, v_zpp1);
                    if (++kx_b >= KW) { kx_b = 0u; if (++ky_b >= KH) { ky_b = 0u; ++ic_b; } }
                }

                in_u8[s] = Q6_Vub_vpack_VhVh_sat(hb, ha);
            }

            HVX_Vector *d0 = (HVX_Vector *)(tile_base + (size_t)kb * 2048u);
            HVX_Vector *d1 = has_kb1 ? (HVX_Vector *)(tile_base + (size_t)(kb + 1u) * 2048u) : dummy_d1;
            hf_vae_transpose_w32_split16(in_u8, d0, d1, tmp_tr);
        }
    }
}

static inline void hf_vae_hmx_kloop_i8(const uint8_t *ap, const uint8_t *bp, uint32_t kt) {
    uint32_t rem = kt;
    while (rem > 0u) {
        uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp, 1024u, rem);
        uint32_t ra = 2048u * ch - 1u;
        uint32_t rb = 1024u * ch - 1u;
        asm volatile("{\n activation.ub = mxmem(%2, %0):deep\n weight.b = mxmem(%3, %1)\n}\n"
                     :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
        ap += (size_t)ch * 2048u;
        bp += (size_t)ch * 1024u;
        rem -= ch;
    }
}

static void hf_vae_w8_hmx_run(void *arg) {
    const hf_vae_w8_ctx_t *c = (const hf_vae_w8_ctx_t *)arg;
    hf_hmx_setup_4bank_int(c->vs0, c->vs1, c->vs2, c->vs3);

    const uint32_t total = c->bm * c->bn;
    if (c->use_swap && total >= 2u) {
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        hf_vae_hmx_kloop_i8(c->vtcm_a, c->vtcm_b, c->kt);
        asm volatile("mxswapacc\n" ::: "memory");
        uint8_t *prev_c = c->vtcm_c;
        for (uint32_t t = 1u; t < total; ++t) {
            const uint32_t bi = t / c->bn;
            const uint32_t bj = t - bi * c->bn;
            const uint8_t *ap = c->vtcm_a + (size_t)bi * c->kt * 2048u;
            const uint8_t *bp = c->vtcm_b + (size_t)bj * c->kt * 1024u;
            uint8_t *ct       = c->vtcm_c + (size_t)t * 8192u;
            hf_vae_hmx_kloop_i8(ap, bp, c->kt);
            asm volatile("mxswapacc\n" ::: "memory");
            hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
            asm volatile("mxswapacc\n" ::: "memory");
            prev_c = ct;
        }
        asm volatile("mxswapacc\n" ::: "memory");
        hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
        return;
    }

    for (uint32_t bi = 0u; bi < c->bm; ++bi) {
        const uint8_t *a_row = c->vtcm_a + (size_t)bi * c->kt * 2048u;
        for (uint32_t bj = 0u; bj < c->bn; ++bj) {
            const uint8_t *bp = c->vtcm_b + (size_t)bj * c->kt * 1024u;
            uint8_t *ct = c->vtcm_c + ((size_t)bi * c->bn + bj) * 8192u;
            hf_vae_hmx_kloop_i8(a_row, bp, c->kt);
            hf_hmx_drain_4bank_int(ct, ct + 2048u, ct + 4096u, ct + 6144u);
        }
    }
}

static void hf_vae_w8_unpack_y(uint32_t ith, uint32_t nth, void *arg) {
    const hf_vae_w8_ctx_t *c = (const hf_vae_w8_ctx_t *)arg;
    const uint32_t W = c->vin.W;
    const size_t   HW = (size_t)c->vin.H * W;
    const uint32_t n_wt32 = c->n_wt32, n_pt32 = c->n_pt32;
    const uint32_t as = c->a_slot;
    const uint32_t tot = c->bm * c->bn;

    HVX_Vector y0[32] __attribute__((aligned(128)));
    HVX_Vector y1[32] __attribute__((aligned(128)));
    HVX_Vector tr_tmp[32] __attribute__((aligned(128)));

    for (uint32_t t = ith; t < tot; t += nth) {
        const uint32_t bi = t / c->bn;
        const uint32_t bj = t - bi * c->bn;
        const uint32_t nb = (c->n0 + bj) * 32u;
        if (nb >= c->Cout) continue;

        const uint32_t pt0 = (c->m0 + bi) * 2u;
        const uint32_t pt1 = pt0 + 1u;
        const bool has_pt1 = (pt1 < n_pt32);
        const uint32_t oh0 = pt0 / n_wt32;
        const uint32_t ox0 = (pt0 - oh0 * n_wt32) * 32u;
        const uint32_t valid0 = (ox0 + 32u <= W) ? 32u : (W - ox0);
        const size_t pix_off0 = (size_t)oh0 * W + ox0;

        const uint32_t oh1 = has_pt1 ? (pt1 / n_wt32) : 0u;
        const uint32_t ox1 = has_pt1 ? ((pt1 - oh1 * n_wt32) * 32u) : 0u;
        const uint32_t valid1 = has_pt1 ? ((ox1 + 32u <= W) ? 32u : (W - ox1)) : 0u;
        const size_t pix_off1 = (size_t)oh1 * W + ox1;
        const bool contig64 = has_pt1 && (oh0 == oh1) && (ox1 == ox0 + 32u) && (valid0 == 32u) && (valid1 == 32u);

        const uint32_t n_oc_valid = HF_MIN(32u, c->Cout - nb);
        const HVX_Vector v_sw = hf_load_u(c->col_scale + nb);
        const HVX_Vector v_ws = hf_load_u(c->col_wsum  + nb);
        HVX_Vector v_bias = Q6_V_vzero();
        if (c->bias_f32) {
            if (n_oc_valid == 32u) {
                v_bias = hf_load_u(c->bias_f32 + nb);
            } else {
                float btmp[32] __attribute__((aligned(128)));
                memset(btmp, 0, sizeof(btmp));
                memcpy(btmp, c->bias_f32 + nb, (size_t)n_oc_valid * sizeof(float));
                v_bias = *(const HVX_Vector *)btmp;
            }
        }

        const uint8_t *ct = c->vtcm_c + (size_t)t * 8192u;
        const HVX_Vector *o0 = (const HVX_Vector *)(ct + 0u);
        const HVX_Vector *o1 = (const HVX_Vector *)(ct + 2048u);
        const HVX_Vector *o2 = (const HVX_Vector *)(ct + 4096u);
        const HVX_Vector *o3 = (const HVX_Vector *)(ct + 6144u);
        const float    *sa_base = hf_vae_w8_sa[as] + bi * 64u;
        const uint32_t *zp_base = hf_vae_w8_zp[as] + bi * 64u;

        for (uint32_t rg = 0u; rg < 8u; ++rg) {
            HVX_Vector vr[4];
            hf_hvx_unpack_4bank_rg(o0[rg], o1[rg], o2[rg], o3[rg], &vr[0], &vr[1], &vr[2], &vr[3]);
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t p = rg * 4u + q;
                HVX_Vector vc = Q6_Vw_vsub_VwVw(vr[q], Q6_Vw_vmpyie_VwVuh(v_ws, Q6_V_vsplat_R(zp_base[p])));
                HVX_Vector vo = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vc), Q6_Vsf_vmpy_VsfVsf(v_sw, hf_vsplat_f32(sa_base[p])));
                y0[p] = Q6_Vsf_vadd_VsfVsf(vo, v_bias);
            }
        }
        hf_vae_transpose_w32(y0, y0, tr_tmp);

        if (has_pt1) {
            for (uint32_t rg = 8u; rg < 16u; ++rg) {
                HVX_Vector vr[4];
                hf_hvx_unpack_4bank_rg(o0[rg], o1[rg], o2[rg], o3[rg], &vr[0], &vr[1], &vr[2], &vr[3]);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t p = (rg - 8u) * 4u + q;
                    const uint32_t p64 = 32u + p;
                    HVX_Vector vc = Q6_Vw_vsub_VwVw(vr[q], Q6_Vw_vmpyie_VwVuh(v_ws, Q6_V_vsplat_R(zp_base[p64])));
                    HVX_Vector vo = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vc), Q6_Vsf_vmpy_VsfVsf(v_sw, hf_vsplat_f32(sa_base[p64])));
                    y1[p] = Q6_Vsf_vadd_VsfVsf(vo, v_bias);
                }
            }
            hf_vae_transpose_w32(y1, y1, tr_tmp);
        }

        if (!c->c_f32 && contig64) {

            for (uint32_t j = 0u; j < n_oc_valid; ++j) {
                const size_t ch_off = (size_t)(nb + j) * HW + pix_off0;
                HVX_Vector v0 = y0[j], v1 = y1[j];
                if (c->res_add) {
                    const __fp16 *rp = (const __fp16 *)c->res_ptr + ch_off;
                    HVX_VectorPair rfp = hf_vae_seq_f16_to_f32pair(
                        hf_load_u_bounded(rp, 128u, c->res_ptr, c->res_end));
                    v0 = Q6_Vsf_vadd_VsfVsf(v0, Q6_V_lo_W(rfp));
                    v1 = Q6_Vsf_vadd_VsfVsf(v1, Q6_V_hi_W(rfp));
                }
                hf_store_u((__fp16 *)c->out_ptr + ch_off, hf_vae_f32_to_seq_f16(v0, v1));
            }
            continue;
        }

        for (uint32_t j = 0u; j < n_oc_valid; ++j) {
            const uint32_t oc = nb + j;
            if (c->c_f32) {
                float *d0 = (float *)c->out_ptr + (size_t)oc * HW + pix_off0;
                HVX_Vector v0 = y0[j];
                if (c->res_add) {
                    const float *r0 = (const float *)c->res_ptr + (size_t)oc * HW + pix_off0;
                    v0 = Q6_Vsf_vadd_VsfVsf(v0, hf_load_u_bounded(r0, (size_t)valid0 * 4u, c->res_ptr, c->res_end));
                }
                if (valid0 == 32u) {
                    hf_store_u(d0, v0);
                } else {
                    float tmp[32] __attribute__((aligned(128)));
                    *(HVX_Vector *)tmp = v0;
                    memcpy(d0, tmp, (size_t)valid0 * 4u);
                }
                if (has_pt1) {
                    float *d1 = (float *)c->out_ptr + (size_t)oc * HW + pix_off1;
                    HVX_Vector v1 = y1[j];
                    if (c->res_add) {
                        const float *r1 = (const float *)c->res_ptr + (size_t)oc * HW + pix_off1;
                        v1 = Q6_Vsf_vadd_VsfVsf(v1, hf_load_u_bounded(r1, (size_t)valid1 * 4u, c->res_ptr, c->res_end));
                    }
                    if (valid1 == 32u) {
                        hf_store_u(d1, v1);
                    } else {
                        float tmp[32] __attribute__((aligned(128)));
                        *(HVX_Vector *)tmp = v1;
                        memcpy(d1, tmp, (size_t)valid1 * 4u);
                    }
                }
            } else {
                __fp16 *d0 = (__fp16 *)c->out_ptr + (size_t)oc * HW + pix_off0;
                HVX_Vector v0 = y0[j];
                if (c->res_add) {
                    const __fp16 *r0 = (const __fp16 *)c->res_ptr + (size_t)oc * HW + pix_off0;
                    HVX_Vector rv0 = Q6_V_lo_W(hf_vae_seq_f16_to_f32pair(
                        hf_load_u_bounded(r0, (size_t)valid0 * 2u, c->res_ptr, c->res_end)));
                    v0 = Q6_Vsf_vadd_VsfVsf(v0, rv0);
                }
                HVX_Vector h0 = hf_vae_f32_to_seq_f16(v0, Q6_V_vzero());
                if (valid0 == 32u) {
                    hf_vae_store_64b(d0, h0);
                } else {
                    uint16_t tmp[64] __attribute__((aligned(128)));
                    *(HVX_Vector *)tmp = h0;
                    memcpy(d0, tmp, (size_t)valid0 * 2u);
                }
                if (has_pt1) {
                    __fp16 *d1 = (__fp16 *)c->out_ptr + (size_t)oc * HW + pix_off1;
                    HVX_Vector v1 = y1[j];
                    if (c->res_add) {
                        const __fp16 *r1 = (const __fp16 *)c->res_ptr + (size_t)oc * HW + pix_off1;
                        HVX_Vector rv1 = Q6_V_lo_W(hf_vae_seq_f16_to_f32pair(
                            hf_load_u_bounded(r1, (size_t)valid1 * 2u, c->res_ptr, c->res_end)));
                        v1 = Q6_Vsf_vadd_VsfVsf(v1, rv1);
                    }
                    HVX_Vector h1 = hf_vae_f32_to_seq_f16(v1, Q6_V_vzero());
                    if (valid1 == 32u) {
                        hf_vae_store_64b(d1, h1);
                    } else {
                        uint16_t tmp[64] __attribute__((aligned(128)));
                        *(HVX_Vector *)tmp = h1;
                        memcpy(d1, tmp, (size_t)valid1 * 2u);
                    }
                }
            }
        }
    }
}

typedef struct {
    hf_vae_w8_ctx_t *unp_y;
    hf_vae_w8_ctx_t *pack_x;
    bool             do_unp;
    bool             do_pack;
} hf_vae_w8_comb_t;

static void hf_vae_w8_combined_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_vae_w8_comb_t *cb = (const hf_vae_w8_comb_t *)arg;
    if (cb->do_unp)  hf_vae_w8_unpack_y(ith, nth, cb->unp_y);
    if (cb->do_pack) hf_vae_w8_pack_x(ith, nth, cb->pack_x);
}

static inline size_t hf_vae_w8_stagger_2k(size_t sz, bool enable) {
    if (!enable || sz == 0u) return sz;
    return ((sz & 2048u) == 0u) ? (sz + 2048u) : sz;
}

static inline size_t hf_vae_w8_vtcm_bytes(
    uint32_t bm, uint32_t bn, uint32_t kt,
    bool use_db_b, bool use_pipe, bool use_db_a, bool stagger
) {
    const size_t sz_b = HF_ALIGN_UP((size_t)bn * kt * 1024u, 2048u);
    const size_t sz_a = HF_ALIGN_UP((size_t)bm * kt * 2048u, 2048u);
    const size_t sz_c = HF_ALIGN_UP((size_t)bm * bn * 8192u, 2048u);
    const size_t b_tot = use_db_b ? (hf_vae_w8_stagger_2k(sz_b, stagger) + sz_b) : sz_b;
    const size_t c_tot = use_pipe ? (hf_vae_w8_stagger_2k(sz_c, stagger) + sz_c) : sz_c;
    return 4096u + b_tot + (use_db_a ? 2u : 1u) * sz_a + c_tot;
}

static bool hf_vae_w8_pick_tile(
    size_t vtcm_size, uint32_t mt, uint32_t nt, uint32_t kt,
    bool use_db_b, bool use_pipe, bool use_db_a,
    uint32_t *out_bm, uint32_t *out_bn
) {
    const size_t lim = (vtcm_size >= (8192u * 1024u)) ? (vtcm_size - 16384u)
                     : ((vtcm_size > 65536u) ? (vtcm_size - 16384u) : 0u);
    if (lim <= 4096u) return false;
    const size_t avail = lim - 4096u;
    const size_t b_col_b = (size_t)kt * 1024u;
    const uint32_t bm_cap = HF_MIN(mt, HF_VAE_W8_MAX_BM);
    const uint32_t min_bn = HF_MIN(nt, 2u);

    uint32_t best_bm = 0u, best_bn = 0u;
    uint64_t best_cost = ~0ULL;

    for (uint32_t bm_try = bm_cap; bm_try >= 1u; --bm_try) {
        const uint32_t ns     = (mt + bm_try - 1u) / bm_try;
        const uint32_t bm_bal = (mt + ns - 1u) / ns;
        if (bm_bal != bm_try && bm_try > 1u) continue;

        const size_t sz_a_tot = (use_db_a ? 2u : 1u) * HF_ALIGN_UP((size_t)bm_bal * kt * 2048u, 2048u);
        if (sz_a_tot >= avail) continue;

        uint32_t bn = 0u;
        if (hf_vae_w8_vtcm_bytes(bm_bal, nt, kt, false, use_pipe, use_db_a, false) <= lim) {
            bn = nt;
        } else {
            const size_t rem_v = avail - sz_a_tot;
            const size_t per_n = (use_db_b ? 2u : 1u) * b_col_b + (use_pipe ? 2u : 1u) * (size_t)bm_bal * 8192u;
            bn = per_n ? (uint32_t)(rem_v / per_n) : 0u;
            if (bn > nt) bn = nt;
            while (bn > 0u && hf_vae_w8_vtcm_bytes(bm_bal, bn, kt, use_db_b && (bn < nt), use_pipe, use_db_a, false) > lim) {
                bn--;
            }
        }
        if (bn < min_bn && bm_bal > 1u) continue;
        if (bn < 1u) continue;

        const uint32_t S = (nt + bn - 1u) / bn;
        const uint64_t w_passes  = (bn >= nt) ? 1ULL : (uint64_t)ns;
        const uint64_t pass_cost = w_passes * (uint64_t)nt * b_col_b;
        const uint64_t step_cost = (uint64_t)ns * (uint64_t)S * 32768ULL;
        const uint64_t tot_cost  = pass_cost + step_cost;
        if (tot_cost < best_cost) {
            best_cost = tot_cost;
            best_bm   = bm_bal;
            best_bn   = bn;
        }
    }
    if (!best_bm || !best_bn) return false;
    *out_bm = best_bm;
    *out_bn = best_bn;
    return true;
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

static __attribute__((noinline)) int hf_op_vae_conv2d_w8a8(
    hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st
) {
    const uint32_t H = d->m, Cout = d->n, Cin = d->k;
    const uint32_t W = d->param[0], KH = d->param[1], KW = d->param[2], pad = d->param[3];
    const uint32_t up2x = d->group_size;
    if (!H || !W || !Cout || Cout > HF_VAE_MAX_CH || !Cin || !KH || !KW ||
        !d->va_a || !d->va_b || !d->va_c) {
        return -66;
    }
    if (up2x == 2u && ((H & 1u) != 0u || (W & 1u) != 0u)) return -66;

    const bool prequant_i8 = (d->weight_fmt == HF_FMT_INT8_HMX);
    if (!prequant_i8 && d->weight_fmt != HF_FMT_FP32) return -660;
    if (prequant_i8 && (!d->va_scale || !d->va_wsum)) return -661;

    const bool a_f32    = (d->flags & HF_FLAG_A_IS_F32) != 0u;
    const bool c_f32    = (d->flags & HF_FLAG_C_IS_F32) != 0u;
    const bool res_add  = (d->flags & HF_FLAG_EXT_RESIDUAL_ADD) != 0u;
    const bool in_place = (d->va_a == d->va_c);
    if (in_place && !d->va_b2) return -662;

    const uint32_t Hin = (up2x == 2u) ? (H / 2u) : H;
    const uint32_t Win = (up2x == 2u) ? (W / 2u) : W;
    uint32_t Hin_full = Hin, keep_y0 = 0u;
    if (d->reserved[6] != 0u) {
        Hin_full = (d->reserved[6] >> 16) & 0xFFFFu;
        keep_y0  = d->reserved[6] & 0xFFFFu;
        if (keep_y0 + Hin > Hin_full) return -663;
    }

    const uint32_t K      = Cin * KH * KW;
    const uint32_t kt     = (K + 31u) / 32u;
    const uint32_t nt     = (Cout + 31u) / 32u;
    const uint32_t n_wt32 = (W + 31u) / 32u;
    const uint32_t n_pt32 = H * n_wt32;
    const uint32_t mt     = (n_pt32 + 1u) / 2u;

    const bool use_dma  = prequant_i8 && ((d->flags & HF_FLAG_USE_DMA_B) != 0u) &&
                          (env->n_dma > 0u) && (env->dma_start != NULL);
    const bool use_pipe = use_dma && (env->hmx_start != NULL) && (env->hmx_wait != NULL);
    const bool use_swap = (d->flags & HF_FLAG_USE_SWAPACC) != 0u;

    uint32_t bm = 1u, bn = 1u;
    if (!hf_vae_w8_pick_tile(env->vtcm_size, mt, nt, kt, use_dma, use_pipe, false, &bm, &bn)) {
        return -664;
    }

    const uint32_t ns_base = (mt + bm - 1u) / bm;
    bool use_db_a = false;
    if (use_pipe && (mt > bm)) {
        uint32_t bm_db = 0u, bn_db = 0u;
        if (hf_vae_w8_pick_tile(env->vtcm_size, mt, nt, kt, use_dma, use_pipe, true, &bm_db, &bn_db)) {
            const uint32_t ns_db = (mt + bm_db - 1u) / bm_db;
            const uint32_t min_bn_db = (bn >= 4u) ? ((bn + 1u) / 2u) : bn;
            if (ns_db <= ns_base && ((bn >= nt && bn_db >= nt) || (bn < nt && bn_db >= min_bn_db))) {
                use_db_a = true;
                bm = bm_db;
                bn = bn_db;
            }
        }
    }

    const bool weight_res = (bn >= nt);
    const bool alloc_db_b = use_dma && !weight_res;
    const size_t lim = (env->vtcm_size >= (8192u * 1024u)) ? (env->vtcm_size - 16384u)
                     : ((env->vtcm_size > 65536u) ? (env->vtcm_size - 16384u) : env->vtcm_size);
    const bool stagger = (hf_vae_w8_vtcm_bytes(bm, bn, kt, alloc_db_b, use_pipe, use_db_a, true) <= lim);

    uint8_t *vtcm = env->vtcm_base;
    uint8_t *vs0 = vtcm + 0u, *vs1 = vtcm + 256u, *vs2 = vtcm + 512u, *vs3 = vtcm + 768u;
    hf_hmx_init_scale_int_zb(vs0, 0u);
    hf_hmx_init_scale_int_zb(vs1, 8u);
    hf_hmx_init_scale_int_zb(vs2, 16u);
    hf_hmx_init_scale_int_zb(vs3, 24u);

    const size_t sz_b = HF_ALIGN_UP((size_t)bn * kt * 1024u, 2048u);
    const size_t sz_a = HF_ALIGN_UP((size_t)bm * kt * 2048u, 2048u);
    const size_t sz_c = HF_ALIGN_UP((size_t)bm * bn * 8192u, 2048u);
    const size_t st_b = hf_vae_w8_stagger_2k(sz_b, alloc_db_b && stagger);
    const size_t st_c = hf_vae_w8_stagger_2k(sz_c, use_pipe && stagger);

    uint8_t *p = vtcm + 4096u;
    uint8_t *vb0 = p; p += alloc_db_b ? st_b : sz_b;
    uint8_t *vb1 = alloc_db_b ? p : vb0; if (alloc_db_b) p += sz_b;
    uint8_t *va0 = p; p += sz_a;
    uint8_t *va1 = use_db_a ? p : va0; if (use_db_a) p += sz_a;
    uint8_t *vc0 = p; p += use_pipe ? st_c : sz_c;
    uint8_t *vc1 = use_pipe ? p : vc0; if (use_pipe) p += sz_c;
    if ((size_t)(p - vtcm) > env->vtcm_size) return -665;

    const uint64_t aux0 = hf_desc_get_aux_va0(d);
    const float *bias_ptr = NULL;
    if (prequant_i8) {
        if (aux0)            bias_ptr = (const float *)(uintptr_t)aux0;
        else if (d->va_fold) bias_ptr = (const float *)(uintptr_t)d->va_fold;
    } else {
        if (d->va_scale)     bias_ptr = (const float *)(uintptr_t)d->va_scale;
        else if (aux0)       bias_ptr = (const float *)(uintptr_t)aux0;
    }
    const uint64_t res_va = (res_add && d->va_b3) ? d->va_b3 : d->va_c;

    hf_vae_w8_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.env          = env;
    ctx.vin.in_ptr   = (const uint8_t *)(uintptr_t)d->va_a;
    ctx.vin.in_end   = ctx.vin.in_ptr + (size_t)Cin * Hin_full * Win * (a_f32 ? 4u : 2u);
    ctx.vin.H        = H;
    ctx.vin.W        = W;
    ctx.vin.Hin      = Hin;
    ctx.vin.Win      = Win;
    ctx.vin.Hin_full = Hin_full;
    ctx.vin.keep_y0  = keep_y0;
    ctx.vin.up2x     = up2x;
    ctx.vin.a_f32    = a_f32;

    ctx.w_i8_hmx     = prequant_i8 ? (const uint8_t *)(uintptr_t)d->va_b : NULL;
    ctx.w_f32        = prequant_i8 ? NULL : (const float *)(uintptr_t)d->va_b;
    ctx.w_end        = prequant_i8 ? NULL : ((const uint8_t *)(uintptr_t)d->va_b + (size_t)Cout * K * sizeof(float));
    ctx.col_scale    = prequant_i8 ? (const float *)(uintptr_t)d->va_scale : hf_vae_w8_dyn_sc;
    ctx.col_wsum     = prequant_i8 ? (const int32_t *)(uintptr_t)d->va_wsum : hf_vae_w8_dyn_ws;
    ctx.bias_f32     = bias_ptr;
    ctx.out_ptr      = (uint8_t *)(uintptr_t)(in_place ? d->va_b2 : d->va_c);
    ctx.res_ptr      = (const uint8_t *)(uintptr_t)res_va;
    ctx.res_end      = ctx.res_ptr + (size_t)Cout * H * W * (c_f32 ? 4u : 2u);

    ctx.vs0 = vs0; ctx.vs1 = vs1; ctx.vs2 = vs2; ctx.vs3 = vs3;
    ctx.vtcm_b       = vb0;
    ctx.vtcm_b_pf    = vb1;
    ctx.vtcm_a       = va0;
    ctx.vtcm_c       = vc0;

    ctx.Cout = Cout; ctx.Cin = Cin; ctx.KH = KH; ctx.KW = KW; ctx.pad = pad;
    ctx.K = K; ctx.kt = kt; ctx.nt = nt; ctx.n_wt32 = n_wt32; ctx.n_pt32 = n_pt32; ctx.mt = mt;
    ctx.bm = bm; ctx.bn = bn;
    ctx.prequant_i8  = prequant_i8;
    ctx.c_f32        = c_f32;
    ctx.res_add      = res_add;
    ctx.use_dma      = use_dma;
    ctx.use_swap     = use_swap;

    const uint32_t n_m_strips = (mt + bm - 1u) / bm;
    const uint32_t S          = (nt + bn - 1u) / bn;

    if (use_pipe && weight_res) {

        uint8_t *va_arr[2] = { va0, va1 };
        uint8_t *vc_arr[2] = { vc0, vc1 };
        hf_vae_w8_ctx_t s_dma = ctx, s_hmx, s_unp, s_pack = ctx;
        s_dma.pf_n0 = 0u; s_dma.pf_bn = nt; s_dma.vtcm_b_pf = vb0;
        s_pack.m0 = 0u; s_pack.bm = HF_MIN(bm, mt); s_pack.vtcm_a = va_arr[0];
        s_pack.a_slot = 0u; s_pack.pack_b0 = 0u; s_pack.pack_b1 = s_pack.bm;

        env->dma_start(env, hf_vae_w8_dma_b, &s_dma);
        env->run_hvx(env, hf_vae_w8_pack_x, &s_pack);
        env->dma_wait(env);

        if (use_db_a) {
            for (uint32_t m_idx = 0u; m_idx < n_m_strips; ++m_idx) {
                const uint32_t cur = m_idx & 1u;
                const uint32_t m0  = m_idx * bm;
                s_hmx = ctx; s_hmx.m0 = m0; s_hmx.bm = HF_MIN(bm, mt - m0);
                s_hmx.n0 = 0u; s_hmx.bn = nt; s_hmx.a_slot = cur;
                s_hmx.vtcm_a = va_arr[cur]; s_hmx.vtcm_b = vb0; s_hmx.vtcm_c = vc_arr[cur];
                env->hmx_start(env, hf_vae_w8_hmx_run, &s_hmx);

                const bool has_prev = (m_idx > 0u);
                const bool has_next = (m_idx + 1u < n_m_strips);
                if (has_next) {
                    const uint32_t nm0 = (m_idx + 1u) * bm;
                    s_pack = ctx; s_pack.m0 = nm0; s_pack.bm = HF_MIN(bm, mt - nm0);
                    s_pack.a_slot = cur ^ 1u; s_pack.vtcm_a = va_arr[cur ^ 1u];
                    s_pack.pack_b0 = 0u; s_pack.pack_b1 = s_pack.bm;
                }
                if (has_prev || has_next) {
                    hf_vae_w8_comb_t cb = { &s_unp, &s_pack, has_prev, has_next };
                    env->run_hvx(env, hf_vae_w8_combined_worker, &cb);
                }
                env->hmx_wait(env);
                s_unp = s_hmx;
            }
            env->run_hvx(env, hf_vae_w8_unpack_y, &s_unp);
        } else {
            for (uint32_t m_idx = 0u; m_idx < n_m_strips; ++m_idx) {
                const uint32_t m0 = m_idx * bm;
                s_hmx = ctx; s_hmx.m0 = m0; s_hmx.bm = HF_MIN(bm, mt - m0);
                s_hmx.n0 = 0u; s_hmx.bn = nt; s_hmx.a_slot = 0u;
                s_hmx.vtcm_a = va0; s_hmx.vtcm_b = vb0; s_hmx.vtcm_c = vc0;
                env->run_hmx(env, hf_vae_w8_hmx_run, &s_hmx);
                env->run_hvx(env, hf_vae_w8_unpack_y, &s_hmx);
                if (m_idx + 1u < n_m_strips) {
                    const uint32_t nm0 = (m_idx + 1u) * bm;
                    s_pack = ctx; s_pack.m0 = nm0; s_pack.bm = HF_MIN(bm, mt - nm0);
                    s_pack.a_slot = 0u; s_pack.vtcm_a = va0;
                    s_pack.pack_b0 = 0u; s_pack.pack_b1 = s_pack.bm;
                    env->run_hvx(env, hf_vae_w8_pack_x, &s_pack);
                }
            }
        }
    } else if (use_pipe) {

        uint8_t *va_arr[2] = { va0, va1 };
        uint8_t *vb_arr[2] = { vb0, vb1 };
        uint8_t *vc_arr[2] = { vc0, vc1 };
        const uint32_t total_steps = n_m_strips * S;
        hf_vae_w8_ctx_t s_dma, s_hmx, s_unp, s_pack;

        s_pack = ctx; s_pack.m0 = 0u; s_pack.bm = HF_MIN(bm, mt);
        s_pack.a_slot = 0u; s_pack.vtcm_a = va_arr[0];
        s_pack.pack_b0 = 0u; s_pack.pack_b1 = s_pack.bm;

        s_dma = ctx; s_dma.pf_n0 = 0u; s_dma.pf_bn = HF_MIN(bn, nt); s_dma.vtcm_b_pf = vb_arr[0];
        env->dma_start(env, hf_vae_w8_dma_b, &s_dma);
        env->run_hvx(env, hf_vae_w8_pack_x, &s_pack);
        env->dma_wait(env);

        for (uint32_t gstep = 0u; gstep < total_steps; ++gstep) {
            const uint32_t m_idx  = gstep / S;
            const uint32_t n_step = gstep - m_idx * S;
            const uint32_t a_idx  = use_db_a ? (m_idx & 1u) : 0u;
            const uint32_t p_idx  = gstep & 1u;
            const uint32_t n_idx  = p_idx ^ 1u;
            const uint32_t m0     = m_idx * bm;
            const uint32_t cur_bm = HF_MIN(bm, mt - m0);
            const uint32_t n0     = n_step * bn;
            const uint32_t cur_bn = HF_MIN(bn, nt - n0);

            s_hmx = ctx; s_hmx.m0 = m0; s_hmx.bm = cur_bm; s_hmx.n0 = n0; s_hmx.bn = cur_bn;
            s_hmx.a_slot = a_idx;
            s_hmx.vtcm_a = va_arr[a_idx]; s_hmx.vtcm_b = vb_arr[p_idx]; s_hmx.vtcm_c = vc_arr[p_idx];
            env->hmx_start(env, hf_vae_w8_hmx_run, &s_hmx);

            const bool has_next = (gstep + 1u < total_steps);
            if (has_next) {
                const uint32_t n1_step = (gstep + 1u) % S;
                s_dma = ctx; s_dma.pf_n0 = n1_step * bn;
                s_dma.pf_bn = HF_MIN(bn, nt - s_dma.pf_n0);
                s_dma.vtcm_b_pf = vb_arr[n_idx];
                env->dma_start(env, hf_vae_w8_dma_b, &s_dma);
            }

            const bool has_prev = use_db_a ? (gstep > 0u) : (n_step > 0u);
            bool do_pack = false;
            if (use_db_a && (m_idx + 1u < n_m_strips) && (n_step >= 1u)) {
                const uint32_t nm0     = (m_idx + 1u) * bm;
                const uint32_t nbm     = HF_MIN(bm, mt - nm0);
                const uint32_t n_avail = S - 1u;
                const uint32_t pk      = n_step - 1u;
                const uint32_t b0      = (pk * nbm) / n_avail;
                const uint32_t b1      = ((pk + 1u) * nbm) / n_avail;
                if (b1 > b0) {
                    s_pack = ctx; s_pack.m0 = nm0; s_pack.bm = nbm;
                    s_pack.a_slot = a_idx ^ 1u; s_pack.vtcm_a = va_arr[a_idx ^ 1u];
                    s_pack.pack_b0 = b0; s_pack.pack_b1 = b1;
                    do_pack = true;
                }
            }
            if (has_prev || do_pack) {
                hf_vae_w8_comb_t cb = { &s_unp, &s_pack, has_prev, do_pack };
                env->run_hvx(env, hf_vae_w8_combined_worker, &cb);
            }
            env->hmx_wait(env);
            if (has_next) env->dma_wait(env);
            s_unp = s_hmx;

            if (!use_db_a && (n_step + 1u == S)) {
                env->run_hvx(env, hf_vae_w8_unpack_y, &s_unp);
                if (m_idx + 1u < n_m_strips) {
                    const uint32_t nm0 = (m_idx + 1u) * bm;
                    s_pack = ctx; s_pack.m0 = nm0; s_pack.bm = HF_MIN(bm, mt - nm0);
                    s_pack.a_slot = 0u; s_pack.vtcm_a = va0;
                    s_pack.pack_b0 = 0u; s_pack.pack_b1 = s_pack.bm;
                    env->run_hvx(env, hf_vae_w8_pack_x, &s_pack);
                }
            }
        }
        if (use_db_a) env->run_hvx(env, hf_vae_w8_unpack_y, &s_unp);
    } else if (weight_res) {

        ctx.n0 = 0u; ctx.bn = nt;
        if (prequant_i8) env->run_hvx(env, hf_vae_w8_load_b_sync, &ctx);
        else             env->run_hvx(env, hf_vae_w8_quant_pack_w_f32, &ctx);

        for (uint32_t m0 = 0u; m0 < mt; m0 += bm) {
            ctx.m0 = m0; ctx.bm = HF_MIN(bm, mt - m0);
            ctx.a_slot = 0u; ctx.pack_b0 = 0u; ctx.pack_b1 = ctx.bm;
            env->run_hvx(env, hf_vae_w8_pack_x, &ctx);
            env->run_hmx(env, hf_vae_w8_hmx_run, &ctx);
            env->run_hvx(env, hf_vae_w8_unpack_y, &ctx);
        }
    } else {
        for (uint32_t m0 = 0u; m0 < mt; m0 += bm) {
            ctx.m0 = m0; ctx.bm = HF_MIN(bm, mt - m0);
            ctx.a_slot = 0u; ctx.pack_b0 = 0u; ctx.pack_b1 = ctx.bm;
            env->run_hvx(env, hf_vae_w8_pack_x, &ctx);
            for (uint32_t n0 = 0u; n0 < nt; n0 += bn) {
                ctx.n0 = n0; ctx.bn = HF_MIN(bn, nt - n0);
                if (prequant_i8) env->run_hvx(env, hf_vae_w8_load_b_sync, &ctx);
                else             env->run_hvx(env, hf_vae_w8_quant_pack_w_f32, &ctx);
                env->run_hmx(env, hf_vae_w8_hmx_run, &ctx);
                env->run_hvx(env, hf_vae_w8_unpack_y, &ctx);
            }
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
        const uint64_t w_b = prequant_i8 ? ((uint64_t)nt * kt * 1024ULL) : ((uint64_t)Cout * K * 4ULL);
        st->route_taken = HF_ROUTE_VAE_W8A8_HMX;
        st->feat_used   = HF_FEAT_HMX_INT8 |
                          (use_swap ? HF_FEAT_HMX_SWAPACC : 0u) |
                          (use_dma  ? HF_FEAT_DMA_ASYNC_DB : 0u);
        st->ops_done    = 2ULL * Cout * Cin * KH * KW * H * W;
        st->bytes_moved = (weight_res ? 1ULL : (uint64_t)n_m_strips) * w_b;
        st->extra[0]    = bm * 64u;
        st->extra[1]    = bn * 32u;
        st->extra[2]    = (use_pipe ? 2u : 1u) | (use_db_a ? 0x200u : 0u) | (weight_res ? 0x400u : 0u);
        st->extra[3]    = (uint32_t)(p - vtcm);
    }
    return 0;
}

typedef struct {
    hf_vae_in_view_t vin;
    const float     *w_f32;
    const uint8_t   *w_end;
    const float     *bias_f32;
    uint8_t         *out_ptr;
    const uint8_t   *res_ptr;
    const uint8_t   *res_end;
    uint32_t        *nan_out;

    uint8_t         *vtcm_s;
    __fp16          *vtcm_w;
    __fp16          *vtcm_x;
    __fp16          *vtcm_y;

    uint32_t         H, W, Hin, Win, Cout, Cin, KH, KW, pad, up2x;
    uint32_t         core_y0, core_y1;
    uint32_t         K, kt, nt, n_wt, n_pt;
    uint32_t         n0, bn;
    uint32_t         p0, bp;

    float            inv_w;
    float            inv_a;
    float            out_scale;
    bool             a_f32;
    bool             c_f32;
    bool             res_add;
    bool             use_swap;
    bool             out_rgb_u8;
    bool             u8_hwc;
} hf_conv_ctx_t;

static void hf_hvx_conv_out_c3_exact_f32_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_conv_ctx_t *c = (const hf_conv_ctx_t *)arg;
    const uint32_t W = c->W, Cin = c->Cin, KH = c->KH, KW = c->KW, pad = c->pad;
    const uint32_t K = c->K, KHW = KH * KW;
    const uint32_t Hc = c->core_y1 - c->core_y0;
    const size_t plane = (size_t)Hc * W;
    const float br = c->bias_f32 ? c->bias_f32[0] : 0.0f;
    const float bg = c->bias_f32 ? c->bias_f32[1] : 0.0f;
    const float bb = c->bias_f32 ? c->bias_f32[2] : 0.0f;
    uint32_t local_nans = 0u;

    for (uint32_t r = ith; r < Hc; r += nth) {
        const uint32_t oh = c->core_y0 + r;
        const size_t out_row_off = (size_t)r * W;

        for (uint32_t ox0 = 0u; ox0 < W; ox0 += 64u) {
            const uint32_t valid = HF_MIN(64u, W - ox0);
            const bool has_hi = (valid > 32u);
            HVX_Vector ar0 = hf_vsplat_f32(br), ar1 = ar0;
            HVX_Vector ag0 = hf_vsplat_f32(bg), ag1 = ag0;
            HVX_Vector ab0 = hf_vsplat_f32(bb), ab1 = ab0;

            for (uint32_t ic = 0u; ic < Cin; ++ic) {
                const float *wr = c->w_f32 + 0u * K + (size_t)ic * KHW;
                const float *wg = c->w_f32 + 1u * K + (size_t)ic * KHW;
                const float *wb = c->w_f32 + 2u * K + (size_t)ic * KHW;

                for (uint32_t ky = 0u; ky < KH; ++ky) {
                    const int32_t iy = (int32_t)(oh + ky) - (int32_t)pad;
                    if (iy < 0 || iy >= (int32_t)c->H) continue;
                    for (uint32_t kx = 0u; kx < KW; ++kx) {
                        const int32_t dx = (int32_t)kx - (int32_t)pad;
                        const uint32_t tap = ky * KW + kx;
                        const HVX_Vector vwr = hf_vsplat_f32(wr[tap]);
                        const HVX_Vector vwg = hf_vsplat_f32(wg[tap]);
                        const HVX_Vector vwb = hf_vsplat_f32(wb[tap]);

                        HVX_Vector x0 = hf_vae_load_32px_f32(&c->vin, ic, iy, ox0, dx);
                        ar0 = Q6_Vsf_vadd_VsfVsf(ar0, Q6_Vsf_vmpy_VsfVsf(x0, vwr));
                        ag0 = Q6_Vsf_vadd_VsfVsf(ag0, Q6_Vsf_vmpy_VsfVsf(x0, vwg));
                        ab0 = Q6_Vsf_vadd_VsfVsf(ab0, Q6_Vsf_vmpy_VsfVsf(x0, vwb));
                        if (has_hi) {
                            HVX_Vector x1 = hf_vae_load_32px_f32(&c->vin, ic, iy, ox0 + 32u, dx);
                            ar1 = Q6_Vsf_vadd_VsfVsf(ar1, Q6_Vsf_vmpy_VsfVsf(x1, vwr));
                            ag1 = Q6_Vsf_vadd_VsfVsf(ag1, Q6_Vsf_vmpy_VsfVsf(x1, vwg));
                            ab1 = Q6_Vsf_vadd_VsfVsf(ab1, Q6_Vsf_vmpy_VsfVsf(x1, vwb));
                        }
                    }
                }
            }

            if (c->out_rgb_u8) {
                if (c->nan_out) {
                    uint32_t ur[64] __attribute__((aligned(128)));
                    uint32_t ug[64] __attribute__((aligned(128)));
                    uint32_t ub[64] __attribute__((aligned(128)));
                    *(HVX_Vector *)(ur + 0u) = ar0; *(HVX_Vector *)(ur + 32u) = ar1;
                    *(HVX_Vector *)(ug + 0u) = ag0; *(HVX_Vector *)(ug + 32u) = ag1;
                    *(HVX_Vector *)(ub + 0u) = ab0; *(HVX_Vector *)(ub + 32u) = ab1;
                    for (uint32_t i = 0u; i < valid; ++i) {
                        if (((ur[i] & 0x7F800000u) == 0x7F800000u) ||
                            ((ug[i] & 0x7F800000u) == 0x7F800000u) ||
                            ((ub[i] & 0x7F800000u) == 0x7F800000u)) {
                            local_nans++;
                        }
                    }
                }
                hf_vae_emit_rgb_u8_64(
                    c->out_ptr, c->u8_hwc, plane, out_row_off + ox0, valid,
                    hf_vae_f32pair_to_u8_64(ar0, ar1),
                    hf_vae_f32pair_to_u8_64(ag0, ag1),
                    hf_vae_f32pair_to_u8_64(ab0, ab1));
                continue;
            }

            HVX_Vector c_lo[3] = { ar0, ag0, ab0 };
            HVX_Vector c_hi[3] = { ar1, ag1, ab1 };
            const uint32_t v0 = HF_MIN(32u, valid);
            const uint32_t v1 = has_hi ? (valid - 32u) : 0u;
            for (uint32_t oc = 0u; oc < 3u; ++oc) {
                const size_t base = (size_t)oc * plane + out_row_off + ox0;
                if (c->c_f32) {
                    float *dst = (float *)c->out_ptr + base;
                    HVX_Vector y0 = c_lo[oc], y1 = c_hi[oc];
                    if (c->res_add) {
                        const float *rp = (const float *)c->res_ptr + base;
                        y0 = Q6_Vsf_vadd_VsfVsf(y0, hf_load_u_bounded(rp, (size_t)v0 * 4u, c->res_ptr, c->res_end));
                        if (has_hi) y1 = Q6_Vsf_vadd_VsfVsf(y1, hf_load_u_bounded(rp + 32u, (size_t)v1 * 4u, c->res_ptr, c->res_end));
                    }
                    if (v0 == 32u) hf_store_u(dst, y0);
                    else { float t[32] __attribute__((aligned(128))); *(HVX_Vector *)t = y0; memcpy(dst, t, (size_t)v0 * 4u); }
                    if (has_hi) {
                        if (v1 == 32u) hf_store_u(dst + 32u, y1);
                        else { float t[32] __attribute__((aligned(128))); *(HVX_Vector *)t = y1; memcpy(dst + 32u, t, (size_t)v1 * 4u); }
                    }
                } else {
                    __fp16 *dst = (__fp16 *)c->out_ptr + base;
                    HVX_Vector y0 = c_lo[oc], y1 = c_hi[oc];
                    if (c->res_add) {
                        const __fp16 *rp = (const __fp16 *)c->res_ptr + base;
                        HVX_VectorPair rfp = hf_vae_seq_f16_to_f32pair(hf_load_u_bounded(rp, (size_t)valid * 2u, c->res_ptr, c->res_end));
                        y0 = Q6_Vsf_vadd_VsfVsf(y0, Q6_V_lo_W(rfp));
                        y1 = Q6_Vsf_vadd_VsfVsf(y1, Q6_V_hi_W(rfp));
                    }
                    HVX_Vector h64 = hf_vae_f32_to_seq_f16(y0, y1);
                    if (valid == 64u) {
                        hf_store_u(dst, h64);
                    } else {
                        uint16_t t[64] __attribute__((aligned(128)));
                        *(HVX_Vector *)t = h64;
                        memcpy(dst, t, (size_t)valid * 2u);
                    }
                }
            }
        }
    }
    hf_vae_nan_part[ith] = local_nans;
}

static void hf_hvx_conv_amax_a(uint32_t ith, uint32_t nth, void *arg) {
    const hf_conv_ctx_t *c = (const hf_conv_ctx_t *)arg;
    const size_t total = (size_t)c->Cin * c->vin.Hin_full * c->Win;
    const HVX_Vector absm32 = Q6_V_vsplat_R(0x7FFFFFFFu);
    HVX_Vector vm = Q6_V_vzero();
    if (c->a_f32) {
        const float *p = (const float *)c->vin.in_ptr;
        const size_t nv = total / 32u;
        for (size_t v = ith; v < nv; v += nth) {
            HVX_Vector x = Q6_V_vand_VV(hf_load_u_bounded(p + v * 32u, 128u, c->vin.in_ptr, c->vin.in_end), absm32);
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
        const __fp16 *p = (const __fp16 *)c->vin.in_ptr;
        const size_t nv = total / 64u;
        const HVX_Vector absm16 = Q6_Vh_vsplat_R(0x7FFF);
        HVX_Vector vm16 = Q6_V_vzero();
        for (size_t v = ith; v < nv; v += nth) {
            vm16 = Q6_Vhf_vmax_VhfVhf(vm16, Q6_V_vand_VV(hf_load_u_bounded(p + v * 64u, 128u, c->vin.in_ptr, c->vin.in_end), absm16));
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
    HVX_Vector v_inva_f32
) {
    HVX_Vector vf = Q6_Vsf_vmpy_VsfVsf(hf_vae_load_32px_f32(&c->vin, ic, iy, ox0, dx), v_inva_f32);
    return hf_vae_f32_to_seq_f16(vf, Q6_V_vzero());
}

static void hf_hvx_conv_pack_x(uint32_t ith, uint32_t nth, void *arg) {
    const hf_conv_ctx_t *c = (const hf_conv_ctx_t *)arg;
    const HVX_Vector zero       = Q6_V_vzero();
    const HVX_Vector v_inva_f32 = hf_vsplat_f32(c->inv_a);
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
                HVX_Vector vx = hf_conv_load_32px_f16(c, ic, (int32_t)oh, ox0, 0, v_inva_f32);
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
                        HVX_Vector vx = hf_conv_load_32px_f16(c, ic, iy, ox0, dx, v_inva_f32);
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
            const uint32_t bi = t / c->bp, pi = t - bi * c->bp;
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
        const uint32_t pi  = t - bi * c->bp;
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

static __attribute__((noinline)) int hf_op_vae_conv2d_fp16(
    hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st
) {
    const uint32_t H = d->m, Cout = d->n, Cin = d->k;
    const uint32_t W = d->param[0], KH = d->param[1], KW = d->param[2], pad = d->param[3];
    const uint32_t up2x = d->group_size;
    if (!H || !W || !Cout || !Cin || !KH || !KW || !d->va_a || !d->va_b || !d->va_c) return -67;
    if (up2x == 2u && ((H & 1u) != 0u || (W & 1u) != 0u)) return -67;

    const bool a_f32      = (d->flags & HF_FLAG_A_IS_F32) != 0u;
    const bool c_f32      = (d->flags & HF_FLAG_C_IS_F32) != 0u;
    const bool res_add    = (d->flags & HF_FLAG_EXT_RESIDUAL_ADD) != 0u;
    const bool out_rgb_u8 = (d->flags & HF_FLAG_EXT_VAE_OUT_U8) != 0u;
    const bool u8_hwc     = (d->flags & HF_FLAG_EXT_VAE_U8_HWC) != 0u;
    if (out_rgb_u8 && Cout != 3u) return -670;

    const bool in_place = (!out_rgb_u8) && (d->va_a == d->va_c);
    if (in_place && !d->va_b2) return -671;

    const uint32_t Hin = (up2x == 2u) ? (H / 2u) : H;
    const uint32_t Win = (up2x == 2u) ? (W / 2u) : W;
    uint32_t Hin_full = Hin, keep_y0 = 0u;
    if (d->reserved[6] != 0u) {
        Hin_full = (d->reserved[6] >> 16) & 0xFFFFu;
        keep_y0  = d->reserved[6] & 0xFFFFu;
        if (keep_y0 + Hin > Hin_full) return -675;
    }

    uint32_t core_y0 = 0u, core_y1 = H;
    if (d->h_mid != 0u) {
        core_y0 = (d->h_mid >> 16) & 0xFFFFu;
        core_y1 = d->h_mid & 0xFFFFu;
        if (core_y1 == 0u || core_y1 > H || core_y0 >= core_y1) {
            core_y0 = 0u;
            core_y1 = H;
        }
    }

    const uint32_t K = Cin * KH * KW;
    const uint64_t res_va = (res_add && d->va_b3) ? d->va_b3 : d->va_c;
    const uint64_t aux1   = hf_desc_get_aux_va1(d);

    hf_conv_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vin.in_ptr   = (const uint8_t *)(uintptr_t)d->va_a;
    ctx.vin.in_end   = ctx.vin.in_ptr + (size_t)Cin * Hin_full * Win * (a_f32 ? 4u : 2u);
    ctx.vin.H        = H;
    ctx.vin.W        = W;
    ctx.vin.Hin      = Hin;
    ctx.vin.Win      = Win;
    ctx.vin.Hin_full = Hin_full;
    ctx.vin.keep_y0  = keep_y0;
    ctx.vin.up2x     = up2x;
    ctx.vin.a_f32    = a_f32;

    ctx.w_f32      = (const float *)(uintptr_t)d->va_b;
    ctx.w_end      = (const uint8_t *)ctx.w_f32 + (size_t)Cout * K * sizeof(float);
    ctx.bias_f32   = d->va_scale ? (const float *)(uintptr_t)d->va_scale : NULL;
    ctx.out_ptr    = (uint8_t *)(uintptr_t)(in_place ? d->va_b2 : d->va_c);
    ctx.res_ptr    = (const uint8_t *)(uintptr_t)res_va;
    ctx.res_end    = ctx.res_ptr + (size_t)Cout * (core_y1 - core_y0) * W * (c_f32 ? 4u : 2u);
    ctx.nan_out    = (out_rgb_u8 && aux1) ? (uint32_t *)(uintptr_t)aux1 : NULL;
    ctx.H = H; ctx.W = W; ctx.Hin = Hin; ctx.Win = Win;
    ctx.Cout = Cout; ctx.Cin = Cin; ctx.KH = KH; ctx.KW = KW; ctx.pad = pad; ctx.up2x = up2x;
    ctx.core_y0 = core_y0; ctx.core_y1 = core_y1;
    ctx.K = K;
    ctx.a_f32      = a_f32;
    ctx.c_f32      = c_f32;
    ctx.res_add    = res_add;
    ctx.use_swap   = (d->flags & HF_FLAG_USE_SWAPACC) != 0u;
    ctx.out_rgb_u8 = out_rgb_u8;
    ctx.u8_hwc     = u8_hwc;

    if (Cout == 3u) {
        for (uint32_t i = 0u; i < HF_VAE_MAX_W; ++i) hf_vae_nan_part[i] = 0u;
        env->run_hvx(env, hf_hvx_conv_out_c3_exact_f32_worker, &ctx);
        if (ctx.nan_out) {
            uint32_t tot_nan = 0u;
            for (uint32_t i = 0u; i < env->n_hvx; ++i) tot_nan += hf_vae_nan_part[i];
            *ctx.nan_out = tot_nan;
        }
        if (in_place) {
            hf_memcpy_ctx_t mc = {
                .dst     = (uint8_t *)(uintptr_t)d->va_c,
                .src     = (const uint8_t *)(uintptr_t)d->va_b2,
                .n_bytes = (size_t)3u * (core_y1 - core_y0) * W * (c_f32 ? 4u : 2u),
            };
            env->run_hvx(env, hf_hvx_memcpy_worker, &mc);
        }
        if (st) {
            const uint64_t core_px = (uint64_t)(core_y1 - core_y0) * W;
            st->route_taken = HF_ROUTE_VAE_DSP;
            st->feat_used   = 0u;
            st->ops_done    = 2ULL * 3ULL * Cin * KH * KW * core_px;
            st->bytes_moved = (uint64_t)Cin * ((uint64_t)(core_y1 - core_y0 + 2u) * W) * (a_f32 ? 4ULL : 2ULL)
                            + core_px * 3ULL * (out_rgb_u8 ? 1ULL : (c_f32 ? 4ULL : 2ULL));
            st->extra[0]    = core_y0;
            st->extra[1]    = core_y1;
        }
        return 0;
    }

    const uint32_t kt   = (K + 31u) / 32u;
    const uint32_t nt   = (Cout + 31u) / 32u;
    const uint32_t n_wt = (W + 31u) / 32u;
    const uint32_t n_pt = H * n_wt;
    ctx.kt = kt; ctx.nt = nt; ctx.n_wt = n_wt; ctx.n_pt = n_pt;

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

    ctx.vtcm_s = vtcm;
    ctx.vtcm_w = vw;
    ctx.vtcm_x = vx;
    ctx.vtcm_y = vy;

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
