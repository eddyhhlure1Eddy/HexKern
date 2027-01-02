#ifndef HF_SPARSE_NORM_HVX_H
#define HF_SPARSE_NORM_HVX_H

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define HF_OP_SPNORM_VLUT32          100u
#define HF_OP_SPNORM_SPLIT_GATHER    101u
#define HF_OP_SPNORM_HOT_FP16_ACC    102u
#define HF_OP_SPNORM_TILE32_EXP      103u
#define HF_OP_SPNORM_LINEAR_Q8       104u

#define HF_ROUTE_SPNORM_VLUT32_128   100u
#define HF_ROUTE_SPNORM_VLUT32_32    101u
#define HF_ROUTE_SPNORM_SPLIT_STATIC 102u
#define HF_ROUTE_SPNORM_SPLIT_DYN    103u
#define HF_ROUTE_SPNORM_HOT_FP16_ACC 104u
#define HF_ROUTE_SPNORM_TILE32_IEEE  105u
#define HF_ROUTE_SPNORM_TILE32_CL0   106u
#define HF_ROUTE_SPNORM_LINEAR_Q8    107u

#define HF_SPN_MAX_WORKERS           8u
#define HF_SPN_MAX_HOT_K             256u
#define HF_SPN_MAX_M                 8192u

#define HF_SPN_INLINE_OP20_INV_A     (1.0f / 16.0f)
#define HF_SPN_INLINE_OP20_OUT_S     (16.0f)

#if defined(__hexagon__)

#include "hf_hw_primitives.h"

static uint64_t hf_sp_worker_cnt0[HF_SPN_MAX_WORKERS] __attribute__((aligned(128)));
static uint64_t hf_sp_worker_cnt1[HF_SPN_MAX_WORKERS] __attribute__((aligned(128)));

static inline uint32_t hf_sp_f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4u);
    return u;
}

static inline float hf_sp_u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline void hf_spnorm_pack_vlut32_128(uint8_t lut_bytes[128], const uint8_t tbl[128]) {
    memset(lut_bytes, 0, 128u);
    for (uint32_t idx = 0u; idx < 128u; ++idx) {
        const uint32_t bank = idx >> 5;
        const uint32_t pos  = idx & 31u;
        lut_bytes[((bank & 1u) << 6) + (pos << 1) + (bank >> 1)] = tbl[idx];
    }
}

static inline void hf_spnorm_pack_vlut32_32(uint8_t lut_bytes[128], const uint8_t tbl[32]) {
    memset(lut_bytes, 0, 128u);
    for (uint32_t pos = 0u; pos < 32u; ++pos) {
        lut_bytes[pos << 1] = tbl[pos];
    }
}

static inline void hf_spnorm_prep_vlut32_128_tables(
    uint8_t enc_lut[128],
    uint8_t dec_hi_lut[128],
    uint8_t dec_lo_lut[128],
    uint32_t dead_idx
) {
    uint8_t enc_raw[128];
    uint8_t hi_raw[128];
    uint8_t lo_raw[128];

    if (dead_idx < 1u) dead_idx = 1u;
    if (dead_idx > 63u) dead_idx = 63u;

    for (uint32_t i = 0u; i < 128u; ++i) {
        enc_raw[i] = (i < dead_idx) ? 0u : (uint8_t)i;
    }

    hi_raw[0] = 0u;
    lo_raw[0] = 0u;
    for (uint32_t i = 1u; i < 64u; ++i) {

        const uint32_t exp8 = 123u + (i >> 3);
        const uint32_t sub  = i & 7u;

        const uint16_t bf16 = (uint16_t)((exp8 << 7) | ((sub << 4) + 8u));
        hi_raw[i] = (uint8_t)(bf16 >> 8);
        lo_raw[i] = (uint8_t)(bf16 & 0xFFu);
    }
    for (uint32_t i = 64u; i < 128u; ++i) {

        const uint32_t j    = i - 64u;
        const uint32_t exp8 = 131u + (j >> 2);
        const uint32_t sub  = j & 3u;
        const uint16_t bf16 = (uint16_t)((exp8 << 7) | ((sub << 5) + 16u));
        hi_raw[i] = (uint8_t)(bf16 >> 8);
        lo_raw[i] = (uint8_t)(bf16 & 0xFFu);
    }

    hf_spnorm_pack_vlut32_128(enc_lut, enc_raw);
    hf_spnorm_pack_vlut32_128(dec_hi_lut, hi_raw);
    hf_spnorm_pack_vlut32_128(dec_lo_lut, lo_raw);
}

static inline void hf_spnorm_prep_vlut32_32_tables(
    uint8_t enc_lut[128],
    uint8_t dec_hi_lut[128],
    uint8_t dec_lo_lut[128],
    uint32_t dead_idx
) {
    uint8_t enc_raw[32];
    uint8_t hi_raw[32];
    uint8_t lo_raw[32];

    if (dead_idx < 1u) dead_idx = 1u;
    if (dead_idx > 30u) dead_idx = 30u;

    for (uint32_t i = 0u; i < 32u; ++i) {
        enc_raw[i] = (i < dead_idx) ? 0u : (uint8_t)i;
    }
    hi_raw[0] = 0u;
    lo_raw[0] = 0u;
    for (uint32_t i = 1u; i < 32u; ++i) {

        const uint32_t exp8 = 123u + (i - 1u);
        const uint16_t bf16 = (uint16_t)((exp8 << 7) | 53u);
        hi_raw[i] = (uint8_t)(bf16 >> 8);
        lo_raw[i] = (uint8_t)(bf16 & 0xFFu);
    }

    hf_spnorm_pack_vlut32_32(enc_lut, enc_raw);
    hf_spnorm_pack_vlut32_32(dec_hi_lut, hi_raw);
    hf_spnorm_pack_vlut32_32(dec_lo_lut, lo_raw);
}

typedef struct {
    const float   *x_in;
    uint8_t       *code_out;
    float         *recon_out;
    const uint8_t *enc_lut;
    const uint8_t *dec_hi_lut;
    const uint8_t *dec_lo_lut;
    uint32_t       M;
    uint32_t       K;
    uint32_t       mode;
    bool           do_decode;
} hf_sp_vlut_ctx_t;

static inline HVX_Vector hf_sp_vlut32_lookup_4op(HVX_Vector v_idx, HVX_Vector v_lut) {
    HVX_Vector r = Q6_Vb_vlut32_VbVbI(v_idx, v_lut, 0);
    r = Q6_Vb_vlut32or_VbVbVbI(r, v_idx, v_lut, 1);
    r = Q6_Vb_vlut32or_VbVbVbI(r, v_idx, v_lut, 2);
    r = Q6_Vb_vlut32or_VbVbVbI(r, v_idx, v_lut, 3);
    return r;
}

static inline HVX_Vector hf_sp_f32x4_to_idx128(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector *out_sgn
) {
    const HVX_Vector v_abs_m   = Q6_V_vsplat_R(0x7FFFFFFFu);
    const HVX_Vector v_base_lo = Q6_V_vsplat_R(123u << 23);
    const HVX_Vector v_base_hi = Q6_V_vsplat_R(131u << 23);
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_63      = Q6_V_vsplat_R(63);
    const HVX_Vector v_64      = Q6_V_vsplat_R(64);
    const HVX_Vector v_127     = Q6_V_vsplat_R(127);
    const HVX_Vector v_s80     = Q6_Vb_vsplat_R((int8_t)0x80);

    HVX_Vector a0 = Q6_V_vand_VV(x0, v_abs_m);
    HVX_Vector a1 = Q6_V_vand_VV(x1, v_abs_m);
    HVX_Vector a2 = Q6_V_vand_VV(x2, v_abs_m);
    HVX_Vector a3 = Q6_V_vand_VV(x3, v_abs_m);

    HVX_Vector l0 = Q6_Vw_vmin_VwVw(v_63, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a0, v_base_lo)), 20));
    HVX_Vector l1 = Q6_Vw_vmin_VwVw(v_63, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a1, v_base_lo)), 20));
    HVX_Vector l2 = Q6_Vw_vmin_VwVw(v_63, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a2, v_base_lo)), 20));
    HVX_Vector l3 = Q6_Vw_vmin_VwVw(v_63, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a3, v_base_lo)), 20));

    HVX_Vector h0 = Q6_Vw_vmin_VwVw(v_127, Q6_Vw_vadd_VwVw(v_64, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a0, v_base_hi)), 21)));
    HVX_Vector h1 = Q6_Vw_vmin_VwVw(v_127, Q6_Vw_vadd_VwVw(v_64, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a1, v_base_hi)), 21)));
    HVX_Vector h2 = Q6_Vw_vmin_VwVw(v_127, Q6_Vw_vadd_VwVw(v_64, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a2, v_base_hi)), 21)));
    HVX_Vector h3 = Q6_Vw_vmin_VwVw(v_127, Q6_Vw_vadd_VwVw(v_64, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a3, v_base_hi)), 21)));

    HVX_Vector i0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(v_base_hi, a0), l0, h0);
    HVX_Vector i1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(v_base_hi, a1), l1, h1);
    HVX_Vector i2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(v_base_hi, a2), l2, h2);
    HVX_Vector i3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(v_base_hi, a3), l3, h3);

    HVX_Vector s0 = Q6_Vuw_vlsr_VuwR(x0, 24);
    HVX_Vector s1 = Q6_Vuw_vlsr_VuwR(x1, 24);
    HVX_Vector s2 = Q6_Vuw_vlsr_VuwR(x2, 24);
    HVX_Vector s3 = Q6_Vuw_vlsr_VuwR(x3, 24);
    *out_sgn = Q6_V_vand_VV(
        Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(s3, s2), Q6_Vh_vpack_VwVw_sat(s1, s0)),
        v_s80);

    return Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(i3, i2), Q6_Vh_vpack_VwVw_sat(i1, i0));
}

static inline HVX_Vector hf_sp_f32x4_to_idx32(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector *out_sgn
) {
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFFu);
    const HVX_Vector v_base  = Q6_V_vsplat_R(122u << 23);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_31    = Q6_V_vsplat_R(31);
    const HVX_Vector v_s80   = Q6_Vb_vsplat_R((int8_t)0x80);

    HVX_Vector a0 = Q6_V_vand_VV(x0, v_abs_m);
    HVX_Vector a1 = Q6_V_vand_VV(x1, v_abs_m);
    HVX_Vector a2 = Q6_V_vand_VV(x2, v_abs_m);
    HVX_Vector a3 = Q6_V_vand_VV(x3, v_abs_m);

    HVX_Vector i0 = Q6_Vw_vmin_VwVw(v_31, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a0, v_base)), 23));
    HVX_Vector i1 = Q6_Vw_vmin_VwVw(v_31, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a1, v_base)), 23));
    HVX_Vector i2 = Q6_Vw_vmin_VwVw(v_31, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a2, v_base)), 23));
    HVX_Vector i3 = Q6_Vw_vmin_VwVw(v_31, Q6_Vuw_vlsr_VuwR(Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vsub_VwVw(a3, v_base)), 23));

    HVX_Vector s0 = Q6_Vuw_vlsr_VuwR(x0, 24);
    HVX_Vector s1 = Q6_Vuw_vlsr_VuwR(x1, 24);
    HVX_Vector s2 = Q6_Vuw_vlsr_VuwR(x2, 24);
    HVX_Vector s3 = Q6_Vuw_vlsr_VuwR(x3, 24);
    *out_sgn = Q6_V_vand_VV(
        Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(s3, s2), Q6_Vh_vpack_VwVw_sat(s1, s0)),
        v_s80);

    return Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(i3, i2), Q6_Vh_vpack_VwVw_sat(i1, i0));
}

static inline void hf_sp_vlut32_decode_vec(
    HVX_Vector v_code,
    HVX_Vector v_lut_hi,
    HVX_Vector v_lut_lo,
    bool is_32_mode,
    float *dst_f32
) {
    const HVX_Vector v_m7f  = Q6_Vb_vsplat_R(0x7F);
    const HVX_Vector v_s80  = Q6_Vb_vsplat_R((int8_t)0x80);
    const HVX_Vector v_zero = Q6_V_vzero();

    HVX_Vector v_mag = Q6_V_vand_VV(v_code, v_m7f);
    HVX_Vector v_sgn = Q6_V_vand_VV(v_code, v_s80);
    HVX_Vector v_hi, v_lo;
    if (is_32_mode) {
        v_hi = Q6_Vb_vlut32_VbVbI(v_mag, v_lut_hi, 0);
        v_lo = Q6_Vb_vlut32_VbVbI(v_mag, v_lut_lo, 0);
    } else {
        v_hi = hf_sp_vlut32_lookup_4op(v_mag, v_lut_hi);
        v_lo = hf_sp_vlut32_lookup_4op(v_mag, v_lut_lo);
    }
    HVX_VectorPred q_z = Q6_Q_vcmp_eq_VbVb(v_mag, v_zero);
    v_hi = Q6_V_vmux_QVV(q_z, v_zero, Q6_V_vor_VV(v_hi, v_sgn));
    v_lo = Q6_V_vmux_QVV(q_z, v_zero, v_lo);

    HVX_VectorPair bf16 = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
    HVX_VectorPair p01  = hf_seq_bf16_to_f32pair(Q6_V_lo_W(bf16));
    HVX_VectorPair p23  = hf_seq_bf16_to_f32pair(Q6_V_hi_W(bf16));
    hf_store_u(dst_f32 + 0u,  Q6_V_lo_W(p01));
    hf_store_u(dst_f32 + 32u, Q6_V_hi_W(p01));
    hf_store_u(dst_f32 + 64u, Q6_V_lo_W(p23));
    hf_store_u(dst_f32 + 96u, Q6_V_hi_W(p23));
}

static __attribute__((noinline)) void hf_sp_hvx_vlut32_128_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_vlut_ctx_t *s = (const hf_sp_vlut_ctx_t *)arg;
    const HVX_Vector v_enc_lut = *(const HVX_Vector *)s->enc_lut;
    const HVX_Vector v_dec_hi  = *(const HVX_Vector *)s->dec_hi_lut;
    const HVX_Vector v_dec_lo  = *(const HVX_Vector *)s->dec_lo_lut;
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_one_b   = Q6_Vb_vsplat_R(1);
    const uint32_t K = s->K;
    const uint32_t row_f32_b = K * 4u;
    const bool is_dec_only = (s->mode == 2u);
    uint64_t zero_acc = 0ULL;

    for (uint32_t r = ith; r < s->M; r += nth) {
        if (is_dec_only) {
            const uint8_t *cr = ((const uint8_t *)s->x_in) + (size_t)r * K;
            float         *dr = ((float *)s->code_out) + (size_t)r * K;
            if (r + nth < s->M) hf_l2fetch_1d(((const uint8_t *)s->x_in) + (size_t)(r + nth) * K, K);
            for (uint32_t k = 0u; k < K; k += 128u) {
                hf_sp_vlut32_decode_vec(hf_load_u(cr + k), v_dec_hi, v_dec_lo, false, dr + k);
            }
            continue;
        }
        const float *xr = s->x_in + (size_t)r * K;
        uint8_t     *cr = s->code_out + (size_t)r * K;
        float       *dr = s->recon_out ? (s->recon_out + (size_t)r * K) : NULL;
        if (r + nth < s->M) hf_l2fetch_1d(s->x_in + (size_t)(r + nth) * K, row_f32_b);

        HVX_Vector v_zcnt_w = Q6_V_vzero();
        for (uint32_t k = 0u; k < K; k += 128u) {
            HVX_Vector v_sgn;
            HVX_Vector v_idx = hf_sp_f32x4_to_idx128(
                hf_load_u(xr + k + 0u),  hf_load_u(xr + k + 32u),
                hf_load_u(xr + k + 64u), hf_load_u(xr + k + 96u), &v_sgn);
            HVX_Vector v_mag   = hf_sp_vlut32_lookup_4op(v_idx, v_enc_lut);
            HVX_VectorPred q_z = Q6_Q_vcmp_eq_VbVb(v_mag, v_zero);
            HVX_Vector v_code  = Q6_V_vmux_QVV(q_z, v_zero, Q6_V_vor_VV(v_sgn, v_mag));
            hf_store_u(cr + k, v_code);
            v_zcnt_w = Q6_Vuw_vrmpyacc_VuwVubVub(v_zcnt_w, Q6_V_vmux_QVV(q_z, v_one_b, v_zero), v_one_b);
            if (s->do_decode && dr) {
                hf_sp_vlut32_decode_vec(v_code, v_dec_hi, v_dec_lo, false, dr + k);
            }
        }
        v_zcnt_w = Q6_Vw_vadd_VwVw(v_zcnt_w, Q6_V_vror_VR(v_zcnt_w, 64));
        v_zcnt_w = Q6_Vw_vadd_VwVw(v_zcnt_w, Q6_V_vror_VR(v_zcnt_w, 32));
        v_zcnt_w = Q6_Vw_vadd_VwVw(v_zcnt_w, Q6_V_vror_VR(v_zcnt_w, 16));
        v_zcnt_w = Q6_Vw_vadd_VwVw(v_zcnt_w, Q6_V_vror_VR(v_zcnt_w, 8));
        v_zcnt_w = Q6_Vw_vadd_VwVw(v_zcnt_w, Q6_V_vror_VR(v_zcnt_w, 4));
        zero_acc += (uint64_t)(uint32_t)Q6_R_vextract_VR(v_zcnt_w, 0);
    }
    hf_sp_worker_cnt0[ith] = zero_acc;
}

static __attribute__((noinline)) void hf_sp_hvx_vlut32_32_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_vlut_ctx_t *s = (const hf_sp_vlut_ctx_t *)arg;
    const HVX_Vector v_enc_lut = *(const HVX_Vector *)s->enc_lut;
    const HVX_Vector v_dec_hi  = *(const HVX_Vector *)s->dec_hi_lut;
    const HVX_Vector v_dec_lo  = *(const HVX_Vector *)s->dec_lo_lut;
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_one_b   = Q6_Vb_vsplat_R(1);
    const uint32_t K = s->K;
    const uint32_t row_f32_b = K * 4u;
    const bool is_dec_only = (s->mode == 3u);
    uint64_t zero_acc = 0ULL;

    for (uint32_t r = ith; r < s->M; r += nth) {
        if (is_dec_only) {
            const uint8_t *cr = ((const uint8_t *)s->x_in) + (size_t)r * K;
            float         *dr = ((float *)s->code_out) + (size_t)r * K;
            if (r + nth < s->M) hf_l2fetch_1d(((const uint8_t *)s->x_in) + (size_t)(r + nth) * K, K);
            for (uint32_t k = 0u; k < K; k += 128u) {
                hf_sp_vlut32_decode_vec(hf_load_u(cr + k), v_dec_hi, v_dec_lo, true, dr + k);
            }
            continue;
        }
        const float *xr = s->x_in + (size_t)r * K;
        uint8_t     *cr = s->code_out + (size_t)r * K;
        float       *dr = s->recon_out ? (s->recon_out + (size_t)r * K) : NULL;
        if (r + nth < s->M) hf_l2fetch_1d(s->x_in + (size_t)(r + nth) * K, row_f32_b);

        HVX_Vector v_zcnt_w = Q6_V_vzero();
        for (uint32_t k = 0u; k < K; k += 128u) {
            HVX_Vector v_sgn;
            HVX_Vector v_idx = hf_sp_f32x4_to_idx32(
                hf_load_u(xr + k + 0u),  hf_load_u(xr + k + 32u),
                hf_load_u(xr + k + 64u), hf_load_u(xr + k + 96u), &v_sgn);
            HVX_Vector v_mag   = Q6_Vb_vlut32_VbVbI(v_idx, v_enc_lut, 0);
            HVX_VectorPred q_z = Q6_Q_vcmp_eq_VbVb(v_mag, v_zero);
            HVX_Vector v_code  = Q6_V_vmux_QVV(q_z, v_zero, Q6_V_vor_VV(v_sgn, v_mag));
            hf_store_u(cr + k, v_code);
            v_zcnt_w = Q6_Vuw_vrmpyacc_VuwVubVub(v_zcnt_w, Q6_V_vmux_QVV(q_z, v_one_b, v_zero), v_one_b);
            if (s->do_decode && dr) {
                hf_sp_vlut32_decode_vec(v_code, v_dec_hi, v_dec_lo, true, dr + k);
            }
        }
        v_zcnt_w = Q6_Vw_vadd_VwVw(v_zcnt_w, Q6_V_vror_VR(v_zcnt_w, 64));
        v_zcnt_w = Q6_Vw_vadd_VwVw(v_zcnt_w, Q6_V_vror_VR(v_zcnt_w, 32));
        v_zcnt_w = Q6_Vw_vadd_VwVw(v_zcnt_w, Q6_V_vror_VR(v_zcnt_w, 16));
        v_zcnt_w = Q6_Vw_vadd_VwVw(v_zcnt_w, Q6_V_vror_VR(v_zcnt_w, 8));
        v_zcnt_w = Q6_Vw_vadd_VwVw(v_zcnt_w, Q6_V_vror_VR(v_zcnt_w, 4));
        zero_acc += (uint64_t)(uint32_t)Q6_R_vextract_VR(v_zcnt_w, 0);
    }
    hf_sp_worker_cnt0[ith] = zero_acc;
}

static int hf_op_spnorm_vlut32(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (!env || !d || !d->m || !d->k || (d->k & 127u) != 0u) return -100;
    const uint32_t mode = d->param[0];
    const bool do_dec   = (d->param[1] != 0u) && (d->va_b3 != 0u);
    const uint32_t dead_idx = d->param[2] ? d->param[2] : ((mode == 1u || mode == 3u) ? 2u : 8u);
    const uint32_t iters = d->iters ? d->iters : 1u;

    uint8_t enc_lut[128]    __attribute__((aligned(128)));
    uint8_t dec_hi_lut[128] __attribute__((aligned(128)));
    uint8_t dec_lo_lut[128] __attribute__((aligned(128)));
    if (mode == 1u || mode == 3u) {
        hf_spnorm_prep_vlut32_32_tables(enc_lut, dec_hi_lut, dec_lo_lut, dead_idx);
    } else {
        hf_spnorm_prep_vlut32_128_tables(enc_lut, dec_hi_lut, dec_lo_lut, dead_idx);
    }

    hf_sp_vlut_ctx_t ctx = {
        .x_in       = (const float *)(uintptr_t)d->va_a,
        .code_out   = (uint8_t *)(uintptr_t)d->va_c,
        .recon_out  = (float *)(uintptr_t)d->va_b3,
        .enc_lut    = enc_lut,
        .dec_hi_lut = dec_hi_lut,
        .dec_lo_lut = dec_lo_lut,
        .M          = d->m,
        .K          = d->k,
        .mode       = mode,
        .do_decode  = do_dec,
    };
    hf_hvx_fn wfn = (mode == 1u || mode == 3u) ? hf_sp_hvx_vlut32_32_worker : hf_sp_hvx_vlut32_128_worker;
    uint64_t total_zeros = 0ULL;
    for (uint32_t it = 0u; it < iters; ++it) {
        memset(hf_sp_worker_cnt0, 0, sizeof(hf_sp_worker_cnt0));
        env->run_hvx(env, wfn, &ctx);
        if (it + 1u == iters) {
            for (uint32_t w = 0u; w < env->n_hvx && w < HF_SPN_MAX_WORKERS; ++w) {
                total_zeros += hf_sp_worker_cnt0[w];
            }
        }
    }
    if (st) {
        st->route_taken = (mode == 1u || mode == 3u) ? HF_ROUTE_SPNORM_VLUT32_32 : HF_ROUTE_SPNORM_VLUT32_128;
        st->feat_used   = (mode == 1u || mode == 3u) ? HF_FEAT_HVX_VLUT32_1LVL : HF_FEAT_HVX_VLUT32_2LVL;
        st->ops_done    = (uint64_t)d->m * (uint64_t)d->k * iters;
        st->bytes_moved = (uint64_t)d->m * (uint64_t)d->k * ((mode >= 2u) ? 5ULL : (do_dec ? 9ULL : 5ULL)) * iters;
        st->extra[0]    = (uint32_t)(total_zeros & 0xFFFFFFFFULL);
        st->extra[1]    = (uint32_t)(total_zeros >> 32);
        st->extra[2]    = dead_idx;
        st->extra[3]    = mode;
    }
    return 0;
}

typedef struct {
    const float    *x_in;
    float          *x_body_out;
    const uint16_t *x_in_f16;
    uint16_t       *x_body_out_f16;
    const float    *in_row_scale;
    uint16_t       *h_hot_f16;
    float          *hot_row_scale;
    const uint16_t *hot_cols;
    uint32_t        M;
    uint32_t        K;
    uint32_t        K_hot;
    uint32_t        mode;
    uint32_t        thresh_u32;
    bool            in_place;
    bool            a_is_f16;
} hf_sp_split_ctx_t;

static inline float hf_sp_exact_pow2_from_max_u(uint32_t max_u) {

    const uint32_t exp8 = (max_u >> 23) & 0xFFu;
    if (exp8 < 141u) return 1.0f;
    uint32_t sh = exp8 - 140u;
    if (sh > 60u) sh = 60u;
    return hf_sp_u32_to_f32((127u + sh) << 23);
}

static inline float hf_sp_exact_inv_pow2_from_max_u(uint32_t max_u) {
    const uint32_t exp8 = (max_u >> 23) & 0xFFu;
    if (exp8 < 141u) return 1.0f;
    uint32_t sh = exp8 - 140u;
    if (sh > 60u) sh = 60u;
    return hf_sp_u32_to_f32((127u - sh) << 23);
}

static inline uint32_t hf_sp_hmax_u32_fast(HVX_Vector v) {
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 4));
    return (uint32_t)Q6_R_vextract_VR(v, 0);
}

static __attribute__((noinline)) void hf_sp_hvx_split_contig_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_split_ctx_t *s = (const hf_sp_split_ctx_t *)arg;
    const uint32_t K       = s->K;
    const uint32_t K_hot   = s->K_hot;
    const uint32_t K_body  = K - K_hot;
    const bool body_to_f16 = (s->mode == 3u);
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFFu);
    const HVX_Vector v_zero  = Q6_V_vzero();

    for (uint32_t r = ith; r < s->M; r += nth) {
        const float *xr = s->x_in + (size_t)r * K;
        const float *ht = xr + K_body;
        if (r + nth < s->M) {
            if (body_to_f16 || !s->in_place) {
                hf_l2fetch_1d(s->x_in + (size_t)(r + nth) * K, K * 4u);
            } else {
                hf_l2fetch_1d(s->x_in + (size_t)(r + nth) * K + K_body, K_hot * 4u);
            }
        }

        HVX_Vector vmax_u = v_zero;
        HVX_Vector vh[8];
        const uint32_t n_vec = K_hot >> 5;
        for (uint32_t v = 0u; v < n_vec; ++v) {
            vh[v] = hf_load_u(ht + v * 32u);
            vmax_u = Q6_Vw_vmax_VwVw(vmax_u, Q6_V_vand_VV(vh[v], v_abs_m));
        }
        const uint32_t hot_max_u = hf_sp_hmax_u32_fast(vmax_u);
        const float r_sc  = hf_sp_exact_pow2_from_max_u(hot_max_u);
        const float r_inv = hf_sp_exact_inv_pow2_from_max_u(hot_max_u);
        s->hot_row_scale[r] = r_sc;

        const HVX_Vector v_inv = hf_vsplat_f32(r_inv);
        uint16_t *hdst = s->h_hot_f16 + (size_t)r * K_hot;
        for (uint32_t v = 0u; v < n_vec; v += 2u) {
            HVX_Vector h0 = Q6_Vsf_vmpy_VsfVsf(vh[v + 0u], v_inv);
            HVX_Vector h1 = Q6_Vsf_vmpy_VsfVsf(vh[v + 1u], v_inv);
            hf_store_u(hdst + v * 32u, hf_f32pair_to_seq_f16(h0, h1));
        }

        if (body_to_f16) {

            uint16_t *bf16 = ((uint16_t *)s->x_body_out) + (size_t)r * K;
            for (uint32_t k = 0u; k < K_body; k += 64u) {
                hf_store_u(bf16 + k, hf_f32pair_to_seq_f16(hf_load_u(xr + k), hf_load_u(xr + k + 32u)));
            }
            for (uint32_t k = K_body; k < K; k += 64u) {
                hf_store_u(bf16 + k, v_zero);
            }
        } else if (s->in_place) {

            float *br = s->x_body_out + (size_t)r * K + K_body;
            for (uint32_t v = 0u; v < n_vec; ++v) {
                hf_store_u(br + v * 32u, v_zero);
            }
        } else {
            float *br = s->x_body_out + (size_t)r * K;
            for (uint32_t k = 0u; k < K_body; k += 128u) {
                hf_store_u(br + k + 0u,  hf_load_u(xr + k + 0u));
                hf_store_u(br + k + 32u, hf_load_u(xr + k + 32u));
                if (k + 64u < K_body) {
                    hf_store_u(br + k + 64u, hf_load_u(xr + k + 64u));
                    hf_store_u(br + k + 96u, hf_load_u(xr + k + 96u));
                }
            }
            for (uint32_t v = 0u; v < n_vec; ++v) {
                hf_store_u(br + K_body + v * 32u, v_zero);
            }
        }
    }
}

static __attribute__((noinline)) void hf_sp_hvx_split_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_split_ctx_t *s = (const hf_sp_split_ctx_t *)arg;
    const uint32_t K     = s->K;
    const uint32_t K_hot = s->K_hot;
    const uint32_t row_b = K * 4u;
    const uint16_t *cols = s->hot_cols;
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFFu);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_th_u  = Q6_V_vsplat_R(s->thresh_u32);
    const HVX_Vector v_one_w = Q6_V_vsplat_R(1);

    float hot_tmp[HF_SPN_MAX_HOT_K] __attribute__((aligned(128)));
    uint64_t dyn_masked_cnt = 0ULL;
    uint64_t hot_nz_cnt     = 0ULL;

    for (uint32_t r = ith; r < s->M; r += nth) {
        const float *xr = s->x_in + (size_t)r * K;
        float       *br = s->x_body_out + (size_t)r * K;

        uint32_t hot_max_u = 0u;
        for (uint32_t j = 0u; j < K_hot; ++j) {
            const float v = xr[cols[j]];
            hot_tmp[j] = v;
            const uint32_t au = hf_sp_f32_to_u32(v) & 0x7FFFFFFFu;
            if (au > hot_max_u) hot_max_u = au;
            if (au > 0u) hot_nz_cnt++;
        }

        if (s->mode == 1u) {

            if (r + nth < s->M) hf_l2fetch_1d(s->x_in + (size_t)(r + nth) * K, row_b);
            HVX_Vector v_mcnt = Q6_V_vzero();
            for (uint32_t k = 0u; k < K; k += 128u) {
                HVX_Vector x0 = hf_load_u(xr + k + 0u);
                HVX_Vector x1 = hf_load_u(xr + k + 32u);
                HVX_Vector x2 = hf_load_u(xr + k + 64u);
                HVX_Vector x3 = hf_load_u(xr + k + 96u);
                HVX_VectorPred q0 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(x0, v_abs_m), v_th_u);
                HVX_VectorPred q1 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(x1, v_abs_m), v_th_u);
                HVX_VectorPred q2 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(x2, v_abs_m), v_th_u);
                HVX_VectorPred q3 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(x3, v_abs_m), v_th_u);
                hf_store_u(br + k + 0u,  Q6_V_vmux_QVV(q0, v_zero, x0));
                hf_store_u(br + k + 32u, Q6_V_vmux_QVV(q1, v_zero, x1));
                hf_store_u(br + k + 64u, Q6_V_vmux_QVV(q2, v_zero, x2));
                hf_store_u(br + k + 96u, Q6_V_vmux_QVV(q3, v_zero, x3));
                v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vmux_QVV(q0, v_one_w, v_zero));
                v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vmux_QVV(q1, v_one_w, v_zero));
                v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vmux_QVV(q2, v_one_w, v_zero));
                v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vmux_QVV(q3, v_one_w, v_zero));
            }

            for (uint32_t j = 0u; j < K_hot; ++j) {
                br[cols[j]] = 0.0f;
            }
            v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vror_VR(v_mcnt, 64));
            v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vror_VR(v_mcnt, 32));
            v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vror_VR(v_mcnt, 16));
            v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vror_VR(v_mcnt, 8));
            v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vror_VR(v_mcnt, 4));
            dyn_masked_cnt += (uint64_t)(uint32_t)Q6_R_vextract_VR(v_mcnt, 0);
        } else {

            if (!s->in_place) {
                if (r + nth < s->M) hf_l2fetch_1d(s->x_in + (size_t)(r + nth) * K, row_b);
                for (uint32_t k = 0u; k < K; k += 128u) {
                    hf_store_u(br + k + 0u,  hf_load_u(xr + k + 0u));
                    hf_store_u(br + k + 32u, hf_load_u(xr + k + 32u));
                    hf_store_u(br + k + 64u, hf_load_u(xr + k + 64u));
                    hf_store_u(br + k + 96u, hf_load_u(xr + k + 96u));
                }
            }
            for (uint32_t j = 0u; j < K_hot; ++j) {
                br[cols[j]] = 0.0f;
            }
        }

        const float r_sc  = hf_sp_exact_pow2_from_max_u(hot_max_u);
        const float r_inv = hf_sp_exact_inv_pow2_from_max_u(hot_max_u);
        s->hot_row_scale[r] = r_sc;
        const HVX_Vector v_inv = hf_vsplat_f32(r_inv);
        uint16_t *hdst = s->h_hot_f16 + (size_t)r * K_hot;
        for (uint32_t j = 0u; j < K_hot; j += 64u) {
            HVX_Vector h0 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(hot_tmp + j + 0u),  v_inv);
            HVX_Vector h1 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(hot_tmp + j + 32u), v_inv);
            hf_store_u(hdst + j, hf_f32pair_to_seq_f16(h0, h1));
        }
    }
    hf_sp_worker_cnt0[ith] = dyn_masked_cnt;
    hf_sp_worker_cnt1[ith] = hot_nz_cnt;
}

static __attribute__((noinline)) void hf_sp_hvx_split_contig_f16_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_split_ctx_t *s = (const hf_sp_split_ctx_t *)arg;
    const uint32_t K       = s->K;
    const uint32_t K_hot   = s->K_hot;
    const uint32_t K_body  = K - K_hot;
    const uint32_t n_vec16 = K_hot >> 6;
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFFu);
    const HVX_Vector v_zero  = Q6_V_vzero();

    for (uint32_t r = ith; r < s->M; r += nth) {
        const uint16_t *xr16 = s->x_in_f16 + (size_t)r * K;
        const uint16_t *ht16 = xr16 + K_body;
        if (r + nth < s->M) {
            if (!s->in_place) {
                hf_l2fetch_1d(s->x_in_f16 + (size_t)(r + nth) * K, K * 2u);
            } else {
                hf_l2fetch_1d(s->x_in_f16 + (size_t)(r + nth) * K + K_body, K_hot * 2u);
            }
        }

        HVX_Vector vf16[4];
        HVX_Vector vh[8];
        HVX_Vector vmax_u = v_zero;
        for (uint32_t v = 0u; v < n_vec16; ++v) {
            vf16[v] = hf_load_u(ht16 + v * 64u);
            HVX_VectorPair p = hf_seq_f16_to_f32pair(vf16[v]);
            HVX_Vector h0 = Q6_V_lo_W(p);
            HVX_Vector h1 = Q6_V_hi_W(p);
            vh[2u * v + 0u] = h0;
            vh[2u * v + 1u] = h1;
            vmax_u = Q6_Vw_vmax_VwVw(vmax_u, Q6_V_vand_VV(h0, v_abs_m));
            vmax_u = Q6_Vw_vmax_VwVw(vmax_u, Q6_V_vand_VV(h1, v_abs_m));
        }

        const uint32_t hot_max_u = hf_sp_hmax_u32_fast(vmax_u);
        const float r_sc  = hf_sp_exact_pow2_from_max_u(hot_max_u);
        const float r_inv = hf_sp_exact_inv_pow2_from_max_u(hot_max_u);
        const float in_sc = s->in_row_scale ? s->in_row_scale[r] : 1.0f;
        s->hot_row_scale[r] = r_sc * in_sc;

        uint16_t *hdst = s->h_hot_f16 + (size_t)r * K_hot;
        if (r_sc == 1.0f) {
            for (uint32_t v = 0u; v < n_vec16; ++v) {
                hf_store_u(hdst + v * 64u, vf16[v]);
            }
        } else {
            const HVX_Vector v_inv = hf_vsplat_f32(r_inv);
            for (uint32_t v = 0u; v < n_vec16; ++v) {
                HVX_Vector h0 = Q6_Vsf_vmpy_VsfVsf(vh[2u * v + 0u], v_inv);
                HVX_Vector h1 = Q6_Vsf_vmpy_VsfVsf(vh[2u * v + 1u], v_inv);
                hf_store_u(hdst + v * 64u, hf_f32pair_to_seq_f16(h0, h1));
            }
        }

        if (s->in_place) {
            uint16_t *br16 = s->x_body_out_f16 + (size_t)r * K + K_body;
            for (uint32_t v = 0u; v < n_vec16; ++v) {
                hf_store_u(br16 + v * 64u, v_zero);
            }
        } else {
            uint16_t *br16 = s->x_body_out_f16 + (size_t)r * K;
            for (uint32_t k = 0u; k < K_body; k += 64u) {
                hf_store_u(br16 + k, hf_load_u(xr16 + k));
            }
            for (uint32_t v = 0u; v < n_vec16; ++v) {
                hf_store_u(br16 + K_body + v * 64u, v_zero);
            }
        }
    }
}

static __attribute__((noinline)) void hf_sp_hvx_split_f16_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_split_ctx_t *s = (const hf_sp_split_ctx_t *)arg;
    const uint32_t K     = s->K;
    const uint32_t K_hot = s->K_hot;
    const uint32_t row_b = K * 2u;
    const uint16_t *cols = s->hot_cols;
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7FFFFFFFu);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_th_u  = Q6_V_vsplat_R(s->thresh_u32);
    const HVX_Vector v_one_w = Q6_V_vsplat_R(1);

    uint16_t hot_u16[HF_SPN_MAX_HOT_K] __attribute__((aligned(128)));
    uint64_t dyn_masked_cnt = 0ULL;
    uint64_t hot_nz_cnt     = 0ULL;

    for (uint32_t r = ith; r < s->M; r += nth) {
        const uint16_t *xr16 = s->x_in_f16 + (size_t)r * K;
        uint16_t       *br16 = s->x_body_out_f16 + (size_t)r * K;
        const float     in_sc = s->in_row_scale ? s->in_row_scale[r] : 1.0f;

        uint16_t max_h16 = 0u;
        for (uint32_t j = 0u; j < K_hot; ++j) {
            const uint16_t h = xr16[cols[j]];
            hot_u16[j] = h;
            const uint16_t ah = (uint16_t)(h & 0x7FFFu);
            if (ah > max_h16) max_h16 = ah;
            if (ah > 0u) hot_nz_cnt++;
        }

        if (s->mode == 1u) {
            if (r + nth < s->M) hf_l2fetch_1d(s->x_in_f16 + (size_t)(r + nth) * K, row_b);
            const HVX_Vector v_insc = hf_vsplat_f32(in_sc);
            HVX_Vector v_mcnt = v_zero;
            for (uint32_t k = 0u; k < K; k += 128u) {
                HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(xr16 + k + 0u));
                HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(xr16 + k + 64u));
                HVX_Vector x0 = Q6_V_lo_W(p01), x1 = Q6_V_hi_W(p01);
                HVX_Vector x2 = Q6_V_lo_W(p23), x3 = Q6_V_hi_W(p23);
                HVX_VectorPred q0 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(x0, v_insc), v_abs_m), v_th_u);
                HVX_VectorPred q1 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(x1, v_insc), v_abs_m), v_th_u);
                HVX_VectorPred q2 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(x2, v_insc), v_abs_m), v_th_u);
                HVX_VectorPred q3 = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(x3, v_insc), v_abs_m), v_th_u);
                HVX_Vector y0 = Q6_V_vmux_QVV(q0, v_zero, x0);
                HVX_Vector y1 = Q6_V_vmux_QVV(q1, v_zero, x1);
                HVX_Vector y2 = Q6_V_vmux_QVV(q2, v_zero, x2);
                HVX_Vector y3 = Q6_V_vmux_QVV(q3, v_zero, x3);
                hf_store_u(br16 + k + 0u,  hf_f32pair_to_seq_f16(y0, y1));
                hf_store_u(br16 + k + 64u, hf_f32pair_to_seq_f16(y2, y3));
                v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vmux_QVV(q0, v_one_w, v_zero));
                v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vmux_QVV(q1, v_one_w, v_zero));
                v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vmux_QVV(q2, v_one_w, v_zero));
                v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vmux_QVV(q3, v_one_w, v_zero));
            }
            for (uint32_t j = 0u; j < K_hot; ++j) br16[cols[j]] = 0u;
            v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vror_VR(v_mcnt, 64));
            v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vror_VR(v_mcnt, 32));
            v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vror_VR(v_mcnt, 16));
            v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vror_VR(v_mcnt, 8));
            v_mcnt = Q6_Vw_vadd_VwVw(v_mcnt, Q6_V_vror_VR(v_mcnt, 4));
            dyn_masked_cnt += (uint64_t)(uint32_t)Q6_R_vextract_VR(v_mcnt, 0);
        } else {
            if (!s->in_place) {
                if (r + nth < s->M) hf_l2fetch_1d(s->x_in_f16 + (size_t)(r + nth) * K, row_b);
                for (uint32_t k = 0u; k < K; k += 128u) {
                    hf_store_u(br16 + k + 0u,  hf_load_u(xr16 + k + 0u));
                    hf_store_u(br16 + k + 64u, hf_load_u(xr16 + k + 64u));
                }
            }
            for (uint32_t j = 0u; j < K_hot; ++j) br16[cols[j]] = 0u;
        }

        uint16_t *hdst = s->h_hot_f16 + (size_t)r * K_hot;
        if (max_h16 < 0x7400u) {

            s->hot_row_scale[r] = in_sc;
            for (uint32_t j = 0u; j < K_hot; j += 64u) {
                hf_store_u(hdst + j, *(const HVX_Vector *)(hot_u16 + j));
            }
        } else {
            const uint32_t exp5 = (max_h16 >> 10) & 0x1Fu;
            const float r_sc  = (exp5 <= 29u) ? 2.0f : 4.0f;
            const float r_inv = (exp5 <= 29u) ? 0.5f : 0.25f;
            s->hot_row_scale[r] = r_sc * in_sc;
            const HVX_Vector v_inv = hf_vsplat_f32(r_inv);
            for (uint32_t j = 0u; j < K_hot; j += 64u) {
                HVX_VectorPair p = hf_seq_f16_to_f32pair(*(const HVX_Vector *)(hot_u16 + j));
                HVX_Vector h0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p), v_inv);
                HVX_Vector h1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p), v_inv);
                hf_store_u(hdst + j, hf_f32pair_to_seq_f16(h0, h1));
            }
        }
    }
    hf_sp_worker_cnt0[ith] = dyn_masked_cnt;
    hf_sp_worker_cnt1[ith] = hot_nz_cnt;
}

static int hf_op_spnorm_split_gather(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (!env || !d || !d->m || !d->k || (d->k & 127u) != 0u) return -101;
    const uint32_t k_hot = d->h_mid;
    if (k_hot == 0u || (k_hot & 63u) != 0u || k_hot > HF_SPN_MAX_HOT_K) return -102;
    if (!d->va_a || !d->va_c || !d->va_b2 || !d->va_b3) return -103;
    const uint32_t mode = d->param[0];
    if (mode < 2u && !d->va_lut) return -103;
    const bool a_is_f16 = ((d->flags & HF_FLAG_A_IS_F32) == 0u);
    const uint64_t aux1 = hf_desc_get_aux_va1(d);
    const bool has_in_rsc = a_is_f16 &&
        ((d->flags & (HF_FLAG_A_IS_SCALED_FP16 | HF_FLAG_EXT_F23_OUT_SCALED_FP16)) != 0u) &&
        (aux1 != 0u);
    const uint32_t thresh_u = d->param[1] ? d->param[1] : hf_sp_f32_to_u32(64.0f);
    const bool in_place = (d->va_c == d->va_a) && (a_is_f16 || (mode != 3u));
    const uint32_t iters = d->iters ? d->iters : 1u;

    hf_sp_split_ctx_t ctx = {
        .x_in           = (const float *)(uintptr_t)d->va_a,
        .x_body_out     = (float *)(uintptr_t)d->va_c,
        .x_in_f16       = (const uint16_t *)(uintptr_t)d->va_a,
        .x_body_out_f16 = (uint16_t *)(uintptr_t)d->va_c,
        .in_row_scale   = has_in_rsc ? (const float *)(uintptr_t)aux1 : NULL,
        .h_hot_f16      = (uint16_t *)(uintptr_t)d->va_b2,
        .hot_row_scale  = (float *)(uintptr_t)d->va_b3,
        .hot_cols       = (const uint16_t *)(uintptr_t)d->va_lut,
        .M              = d->m,
        .K              = d->k,
        .K_hot          = k_hot,
        .mode           = mode,
        .thresh_u32     = thresh_u,
        .in_place       = in_place,
        .a_is_f16       = a_is_f16,
    };

    hf_hvx_fn sfn = a_is_f16
        ? ((mode >= 2u) ? hf_sp_hvx_split_contig_f16_worker : hf_sp_hvx_split_f16_worker)
        : ((mode >= 2u) ? hf_sp_hvx_split_contig_worker     : hf_sp_hvx_split_worker);
    uint64_t c0 = 0ULL, c1 = 0ULL;
    for (uint32_t it = 0u; it < iters; ++it) {
        memset(hf_sp_worker_cnt0, 0, sizeof(hf_sp_worker_cnt0));
        memset(hf_sp_worker_cnt1, 0, sizeof(hf_sp_worker_cnt1));
        env->run_hvx(env, sfn, &ctx);
        if (it + 1u == iters) {
            for (uint32_t w = 0u; w < env->n_hvx && w < HF_SPN_MAX_WORKERS; ++w) {
                c0 += hf_sp_worker_cnt0[w];
                c1 += hf_sp_worker_cnt1[w];
            }
        }
    }
    if (st) {
        const uint64_t elem_b = a_is_f16 ? 2ULL : 4ULL;
        const bool sparse_ip  = in_place && (mode == 0u || mode == 2u);
        st->route_taken = (mode == 1u) ? HF_ROUTE_SPNORM_SPLIT_DYN : HF_ROUTE_SPNORM_SPLIT_STATIC;
        st->feat_used   = 0u;
        st->ops_done    = (uint64_t)d->m * (sparse_ip ? (uint64_t)k_hot : (uint64_t)d->k) * iters;
        st->bytes_moved = sparse_ip
            ? ((uint64_t)d->m * (uint64_t)k_hot * (2ULL * elem_b + 2ULL) * iters)
            : ((uint64_t)d->m * (uint64_t)d->k * (2ULL * elem_b) * iters);
        st->extra[0]    = (uint32_t)(c0 & 0xFFFFFFFFULL);
        st->extra[1]    = (uint32_t)(c1 & 0xFFFFFFFFULL);
        st->extra[2]    = (in_place ? 1u : 0u) | (a_is_f16 ? 0x10u : 0u) | (has_in_rsc ? 0x20u : 0u);
        st->extra[3]    = k_hot;
    }
    return 0;
}

typedef struct {
    hf_env_t       *env;
    const uint16_t *h_hot_f16;
    const float    *hot_row_scale;
    const uint8_t  *w_hot_hmx;
    float          *c_f32;
    uint16_t       *c_f16;
    uint8_t        *vtcm_s;
    __fp16         *vtcm_b;
    __fp16         *vtcm_a;
    __fp16         *vtcm_c;
    uint32_t        M, N, K_hot, mt, nt, kt;
    uint32_t        m0, bm;
    float           inv_a_scale;
    float           out_scale;
    bool            c_is_f16;
    bool            res_add;
    bool            use_swap;
} hf_sp_hot_ctx_t;

static __attribute__((noinline)) void hf_sp_dma_w_hot(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_hot_ctx_t *s = (const hf_sp_hot_ctx_t *)arg;
    const size_t total = (size_t)s->nt * (size_t)s->kt * 2048u;
    if (s->env->dma_copy_1d) {
        (void)s->env->dma_copy_1d(s->env, ith, nth, (uint8_t *)s->vtcm_b, s->w_hot_hmx, total, true);
    } else {
        const size_t nv = total >> 7;
        const HVX_Vector *src = (const HVX_Vector *)s->w_hot_hmx;
        HVX_Vector       *dst = (HVX_Vector *)s->vtcm_b;
        for (size_t i = ith; i < nv; i += nth) dst[i] = src[i];
    }
}

static __attribute__((noinline)) void hf_sp_hvx_load_w_hot(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_hot_ctx_t *s = (const hf_sp_hot_ctx_t *)arg;
    const size_t total = (size_t)s->nt * (size_t)s->kt * 2048u;
    const size_t nv = total >> 7;
    const HVX_Vector *src = (const HVX_Vector *)s->w_hot_hmx;
    HVX_Vector       *dst = (HVX_Vector *)s->vtcm_b;
    for (size_t i = ith; i < nv; i += nth) dst[i] = src[i];
}

static __attribute__((noinline)) void hf_sp_hvx_pack_a_hot(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_hot_ctx_t *s = (const hf_sp_hot_ctx_t *)arg;
    const HVX_Vector v_inv = hf_vsplat_f32(s->inv_a_scale);
    const uint8_t *a_lo = (const uint8_t *)s->h_hot_f16;
    const uint8_t *a_hi = a_lo + (size_t)s->M * (size_t)s->K_hot * 2u;
    const uint32_t total_g = s->bm * 16u;

    for (uint32_t g = ith; g < total_g; g += nth) {
        const uint32_t bi = g >> 4;
        const uint32_t r  = g & 15u;
        const uint32_t r0 = (s->m0 + bi) * 32u;
        const uint32_t re = r0 + 2u * r;
        const uint32_t ro = re + 1u;
        const uint16_t *p0 = (re < s->M) ? (s->h_hot_f16 + (size_t)re * s->K_hot) : NULL;
        const uint16_t *p1 = (ro < s->M) ? (s->h_hot_f16 + (size_t)ro * s->K_hot) : NULL;

        for (uint32_t k = 0u; k < s->kt; k += 2u) {
            HVX_VectorPair e01 = p0 ? hf_seq_f16_to_f32pair(hf_load_u_bounded(p0 + k * 32u, 128u, a_lo, a_hi))
                                    : Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
            HVX_VectorPair o01 = p1 ? hf_seq_f16_to_f32pair(hf_load_u_bounded(p1 + k * 32u, 128u, a_lo, a_hi))
                                    : Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
            HVX_Vector *tile0 = (HVX_Vector *)(s->vtcm_a + ((size_t)bi * s->kt + k) * 1024u);
            HVX_Vector *tile1 = (HVX_Vector *)(s->vtcm_a + ((size_t)bi * s->kt + k + 1u) * 1024u);
            tile0[r] = hf_f32pair_to_hmx_f16(
                Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(e01), v_inv),
                Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(o01), v_inv));
            tile1[r] = hf_f32pair_to_hmx_f16(
                Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(e01), v_inv),
                Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(o01), v_inv));
        }
    }
}

static __attribute__((noinline)) void hf_sp_hmx_run_hot_f16(void *arg) {
    const hf_sp_hot_ctx_t *s = (const hf_sp_hot_ctx_t *)arg;
    const uint32_t rs_clr = 2u;
    const uint32_t z = 0u;
    const uint32_t rng = 2048u * s->kt - 1u;

    asm volatile("bias = mxmem2(%0)\n" :: "r"(s->vtcm_s) : "memory");

    if (s->use_swap && (s->bm * s->nt >= 2u)) {
        asm volatile("mxclracc.hf\n" ::: "memory");
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("mxclracc.hf\n" ::: "memory");

        asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                     :: "r"(rng), "r"(s->vtcm_a), "r"(s->vtcm_b) : "memory");
        asm volatile("mxswapacc.hf\n" ::: "memory");
        __fp16 *prev_out = s->vtcm_c;

        for (uint32_t i = 0u; i < s->bm; ++i) {
            const __fp16 *a_row = s->vtcm_a + (size_t)i * s->kt * 1024u;
            const uint32_t j_start = (i == 0u) ? 1u : 0u;
            for (uint32_t j = j_start; j < s->nt; ++j) {
                const __fp16 *bp = s->vtcm_b + (size_t)j * s->kt * 1024u;
                __fp16 *out_t    = s->vtcm_c + ((size_t)i * s->nt + j) * 1024u;
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(rng), "r"(a_row), "r"(bp) : "memory");
                asm volatile("mxswapacc.hf\n" ::: "memory");
                asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
                asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
                asm volatile("mxswapacc.hf\n" ::: "memory");
                prev_out = out_t;
            }
        }
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
        return;
    }

    asm volatile("mxclracc.hf\n" ::: "memory");
    for (uint32_t i = 0u; i < s->bm; ++i) {
        const __fp16 *a_row = s->vtcm_a + (size_t)i * s->kt * 1024u;
        for (uint32_t j = 0u; j < s->nt; ++j) {
            const __fp16 *bp = s->vtcm_b + (size_t)j * s->kt * 1024u;
            __fp16 *out_t    = s->vtcm_c + ((size_t)i * s->nt + j) * 1024u;
            asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                         :: "r"(rng), "r"(a_row), "r"(bp) : "memory");
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(out_t), "r"(z) : "memory");
        }
    }
}

static __attribute__((noinline)) void hf_sp_hvx_unpack_acc_hot_f16(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_hot_ctx_t *s = (const hf_sp_hot_ctx_t *)arg;
    const float out_s = s->out_scale;
    const HVX_Vector v_out_base = hf_vsplat_f32(out_s);

    for (uint32_t bi = 0u; bi < s->bm; ++bi) {
        const uint32_t mb = (s->m0 + bi) * 32u;
        if (mb >= s->M) break;
        for (uint32_t bj = ith; bj < s->nt; bj += nth) {
            const uint32_t nb = bj * 32u;
            if (nb >= s->N) continue;
            const HVX_Vector *tile = (const HVX_Vector *)(s->vtcm_c + ((size_t)bi * s->nt + bj) * 1024u);
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t re = mb + 2u * r;
                const uint32_t ro = re + 1u;
                if (re >= s->M) break;
                const HVX_Vector v_se = s->hot_row_scale
                    ? hf_vsplat_f32(out_s * s->hot_row_scale[re]) : v_out_base;
                HVX_VectorPair fp = hf_hmx_f16_to_f32pair(tile[r]);
                HVX_Vector ye = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp), v_se);
                if (!s->c_is_f16) {
                    float *ce = s->c_f32 + (size_t)re * s->N + nb;
                    if (s->res_add) ye = Q6_Vsf_vadd_VsfVsf(hf_load_u(ce), ye);
                    hf_store_u(ce, ye);
                    if (ro < s->M) {
                        const HVX_Vector v_so = s->hot_row_scale
                            ? hf_vsplat_f32(out_s * s->hot_row_scale[ro]) : v_out_base;
                        HVX_Vector yo = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), v_so);
                        float *co = s->c_f32 + (size_t)ro * s->N + nb;
                        if (s->res_add) yo = Q6_Vsf_vadd_VsfVsf(hf_load_u(co), yo);
                        hf_store_u(co, yo);
                    }
                } else {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    uint16_t *ce16 = s->c_f16 + (size_t)re * s->N + nb;
                    if (s->res_add) {
                        memcpy(tmp, ce16, 64u);
                        memset(tmp + 64u, 0, 64u);
                        HVX_Vector old_e = Q6_V_lo_W(hf_seq_f16_to_f32pair(*(const HVX_Vector *)tmp));
                        ye = Q6_Vsf_vadd_VsfVsf(old_e, ye);
                    }
                    *(HVX_Vector *)tmp = hf_f32pair_to_seq_f16(ye, Q6_V_vzero());
                    memcpy(ce16, tmp, 64u);
                    if (ro < s->M) {
                        const HVX_Vector v_so = s->hot_row_scale
                            ? hf_vsplat_f32(out_s * s->hot_row_scale[ro]) : v_out_base;
                        HVX_Vector yo = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), v_so);
                        uint16_t *co16 = s->c_f16 + (size_t)ro * s->N + nb;
                        if (s->res_add) {
                            memcpy(tmp, co16, 64u);
                            memset(tmp + 64u, 0, 64u);
                            HVX_Vector old_o = Q6_V_lo_W(hf_seq_f16_to_f32pair(*(const HVX_Vector *)tmp));
                            yo = Q6_Vsf_vadd_VsfVsf(old_o, yo);
                        }
                        *(HVX_Vector *)tmp = hf_f32pair_to_seq_f16(yo, Q6_V_vzero());
                        memcpy(co16, tmp, 64u);
                    }
                }
            }
        }
    }
}

typedef struct {
    const hf_sp_hot_ctx_t *unp;
    const hf_sp_hot_ctx_t *pack;
    bool                   do_unp;
    bool                   do_pack;
} hf_sp_hot_comb_t;

static __attribute__((noinline)) void hf_sp_hvx_hot_combined(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_hot_comb_t *cb = (const hf_sp_hot_comb_t *)arg;
    if (cb->do_unp)  hf_sp_hvx_unpack_acc_hot_f16(ith, nth, (void *)cb->unp);
    if (cb->do_pack) hf_sp_hvx_pack_a_hot(ith, nth, (void *)cb->pack);
}

static int hf_op_spnorm_hot_fp16_acc(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (!env || !d || !d->m || !d->n || !d->k) return -104;
    if ((d->k & 63u) != 0u || d->k > HF_SPN_MAX_HOT_K) return -105;
    if (!d->va_a || !d->va_b || !d->va_c) return -106;

    const uint32_t mt = (d->m + 31u) >> 5;
    const uint32_t nt = (d->n + 31u) >> 5;
    const uint32_t kt = d->k >> 5;
    const size_t sz_b = HF_ALIGN_UP((size_t)nt * (size_t)kt * 2048u, 2048u);
    const size_t lim  = (env->vtcm_size >= (8192u * 1024u)) ? (env->vtcm_size - 16384u) : env->vtcm_size;

    const size_t per_bm_db = 2u * ((size_t)kt * 2048u + (size_t)nt * 2048u);
    if (4096u + sz_b + per_bm_db > lim) return -107;
    uint32_t bm = 1u;
    while (bm < mt && bm < 24u) {
        const size_t next_a = HF_ALIGN_UP((size_t)(bm + 1u) * kt * 2048u, 2048u);
        const size_t next_c = HF_ALIGN_UP((size_t)(bm + 1u) * nt * 2048u, 2048u);
        if (4096u + sz_b + 2u * next_a + 2u * next_c > lim) break;
        bm++;
    }

    uint8_t *vtcm = env->vtcm_base;
    hf_hmx_init_scale_f16_uniform(vtcm, 0x3C00u);
    const size_t sz_a = HF_ALIGN_UP((size_t)bm * kt * 2048u, 2048u);
    const size_t sz_c = HF_ALIGN_UP((size_t)bm * nt * 2048u, 2048u);
    uint8_t *p = vtcm + 4096u;
    __fp16 *vb  = (__fp16 *)p; p += sz_b;
    __fp16 *va0 = (__fp16 *)p; p += sz_a;
    __fp16 *va1 = (__fp16 *)p; p += sz_a;
    __fp16 *vc0 = (__fp16 *)p; p += sz_c;
    __fp16 *vc1 = (__fp16 *)p; p += sz_c;
    if ((size_t)(p - vtcm) > env->vtcm_size) return -108;

    float inv_a = 1.0f / 16.0f, out_s = 16.0f;
    if (d->param[0]) {
        inv_a = hf_sp_u32_to_f32(d->param[0]);
        out_s = hf_rcp_pos_f32_exact(inv_a);
    }
    if (d->param[1]) {
        out_s = hf_sp_u32_to_f32(d->param[1]);
    }

    const bool use_dma  = ((d->flags & HF_FLAG_USE_DMA_B) != 0u) && (env->n_dma > 0u) && (env->dma_start != NULL);
    const bool use_pipe = (env->hmx_start != NULL) && (env->hmx_wait != NULL);
    const bool use_swap = (d->flags & HF_FLAG_USE_SWAPACC) != 0u;
    const bool c_is_f16 = (d->flags & HF_FLAG_EXT_C_IS_F16) != 0u;
    const bool res_add  = (d->flags & HF_FLAG_EXT_RESIDUAL_ADD) != 0u;
    const uint32_t iters = d->iters ? d->iters : 1u;

    hf_sp_hot_ctx_t base = {
        .env           = env,
        .h_hot_f16     = (const uint16_t *)(uintptr_t)d->va_a,
        .hot_row_scale = d->va_scale ? (const float *)(uintptr_t)d->va_scale : NULL,
        .w_hot_hmx     = (const uint8_t *)(uintptr_t)d->va_b,
        .c_f32         = (float *)(uintptr_t)d->va_c,
        .c_f16         = (uint16_t *)(uintptr_t)d->va_c,
        .vtcm_s        = vtcm,
        .vtcm_b        = vb,
        .vtcm_a        = va0,
        .vtcm_c        = vc0,
        .M             = d->m,
        .N             = d->n,
        .K_hot         = d->k,
        .mt            = mt,
        .nt            = nt,
        .kt            = kt,
        .m0            = 0u,
        .bm            = bm,
        .inv_a_scale   = inv_a,
        .out_scale     = out_s,
        .c_is_f16      = c_is_f16,
        .res_add       = res_add,
        .use_swap      = use_swap,
    };

    __fp16 *va_arr[2] = { va0, va1 };
    __fp16 *vc_arr[2] = { vc0, vc1 };

    for (uint32_t it = 0u; it < iters; ++it) {
        hf_sp_hot_ctx_t s_pack = base, s_hmx = base, s_unp = base;
        s_pack.m0 = 0u;
        s_pack.bm = HF_MIN(bm, mt);
        s_pack.vtcm_a = va_arr[0];

        if (use_dma) {
            env->dma_start(env, hf_sp_dma_w_hot, &base);
            env->run_hvx(env, hf_sp_hvx_pack_a_hot, &s_pack);
            env->dma_wait(env);
        } else {
            env->run_hvx(env, hf_sp_hvx_load_w_hot, &base);
            env->run_hvx(env, hf_sp_hvx_pack_a_hot, &s_pack);
        }

        uint32_t strip_idx = 0u;
        for (uint32_t m0 = 0u; m0 < mt; m0 += bm, ++strip_idx) {
            const uint32_t cur_slot = strip_idx & 1u;
            const uint32_t cur_bm   = HF_MIN(bm, mt - m0);
            s_hmx = base;
            s_hmx.m0     = m0;
            s_hmx.bm     = cur_bm;
            s_hmx.vtcm_a = va_arr[cur_slot];
            s_hmx.vtcm_c = vc_arr[cur_slot];

            const bool has_prev = (strip_idx > 0u);
            const bool has_next = (m0 + bm < mt);
            if (has_next) {
                s_pack = base;
                s_pack.m0     = m0 + bm;
                s_pack.bm     = HF_MIN(bm, mt - (m0 + bm));
                s_pack.vtcm_a = va_arr[cur_slot ^ 1u];
            }

            if (use_pipe) {
                env->hmx_start(env, hf_sp_hmx_run_hot_f16, &s_hmx);
                if (has_prev || has_next) {
                    hf_sp_hot_comb_t cb = { &s_unp, &s_pack, has_prev, has_next };
                    env->run_hvx(env, hf_sp_hvx_hot_combined, &cb);
                }
                env->hmx_wait(env);
            } else {
                env->run_hmx(env, hf_sp_hmx_run_hot_f16, &s_hmx);
                if (has_prev || has_next) {
                    hf_sp_hot_comb_t cb = { &s_unp, &s_pack, has_prev, has_next };
                    env->run_hvx(env, hf_sp_hvx_hot_combined, &cb);
                }
            }
            s_unp = s_hmx;
        }
        env->run_hvx(env, hf_sp_hvx_unpack_acc_hot_f16, &s_unp);
    }

    if (st) {
        st->route_taken = HF_ROUTE_SPNORM_HOT_FP16_ACC;
        st->feat_used   = HF_FEAT_HMX_FP16 | (use_swap ? HF_FEAT_HMX_SWAPACC : 0u);
        st->ops_done    = 2ULL * (uint64_t)d->m * (uint64_t)d->n * (uint64_t)d->k * iters;
        st->bytes_moved = (uint64_t)(sz_b + (size_t)d->m * d->n * (c_is_f16 ? 4u : 8u)) * iters;
        st->extra[0]    = bm * 32u;
        st->extra[1]    = (uint32_t)sz_b;
        st->extra[2]    = (uint32_t)(p - vtcm);
        st->extra[3]    = res_add ? 1u : 0u;
    }
    return 0;
}

typedef struct {
    const float *x_in;
    int8_t      *q_out;
    uint8_t     *tile_exp_out;
    float       *recon_out;
    uint32_t     M;
    uint32_t     K;
    uint32_t     kt;
    uint32_t     mode;
    uint32_t     dead_thresh_u;
    int32_t      dead_q8_i32;
    bool         do_recon;
} hf_sp_tile32_ctx_t;

static inline uint32_t hf_sp_hmax_u32_nonneg(HVX_Vector v) {
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 4));
    return (uint32_t)Q6_R_vextract_VR(v, 0);
}

static __attribute__((noinline)) void hf_sp_hvx_tile32_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_tile32_ctx_t *s = (const hf_sp_tile32_ctx_t *)arg;
    const uint32_t K = s->K;
    const uint32_t kt = s->kt;
    const uint32_t row_b = K * 4u;
    const HVX_Vector v_abs_m   = Q6_V_vsplat_R(0x7FFFFFFFu);
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_p127    = Q6_V_vsplat_R(127);
    const HVX_Vector v_n127    = Q6_V_vsplat_R(-127);
    const HVX_Vector v_256f    = hf_vsplat_f32(256.0f);
    const HVX_Vector v_half_p  = hf_vsplat_f32(0.5f);
    const HVX_Vector v_sgn_m   = Q6_V_vsplat_R(0x80000000u);

    uint64_t dead_tiles   = 0ULL;
    uint64_t active_tiles = 0ULL;

    for (uint32_t r = ith; r < s->M; r += nth) {
        const float *xr = s->x_in + (size_t)r * K;
        int8_t      *qr = s->q_out + (size_t)r * K;
        uint8_t     *er = s->tile_exp_out + (size_t)r * kt;
        float       *rr = s->recon_out ? (s->recon_out + (size_t)r * K) : NULL;
        if (r + nth < s->M) hf_l2fetch_1d(s->x_in + (size_t)(r + nth) * K, row_b);

        for (uint32_t t = 0u; t < kt; t += 4u) {

            HVX_Vector vx0 = hf_load_u(xr + (size_t)(t + 0u) * 32u);
            HVX_Vector vx1 = hf_load_u(xr + (size_t)(t + 1u) * 32u);
            HVX_Vector vx2 = hf_load_u(xr + (size_t)(t + 2u) * 32u);
            HVX_Vector vx3 = hf_load_u(xr + (size_t)(t + 3u) * 32u);
            HVX_Vector vx_arr[4] = { vx0, vx1, vx2, vx3 };
            HVX_Vector qv[4];

            if (s->mode == 0u) {
                HVX_Vector m0 = Q6_V_vand_VV(vx0, v_abs_m);
                HVX_Vector m1 = Q6_V_vand_VV(vx1, v_abs_m);
                HVX_Vector m2 = Q6_V_vand_VV(vx2, v_abs_m);
                HVX_Vector m3 = Q6_V_vand_VV(vx3, v_abs_m);
                m0 = Q6_Vw_vmax_VwVw(m0, Q6_V_vror_VR(m0, 64)); m1 = Q6_Vw_vmax_VwVw(m1, Q6_V_vror_VR(m1, 64));
                m2 = Q6_Vw_vmax_VwVw(m2, Q6_V_vror_VR(m2, 64)); m3 = Q6_Vw_vmax_VwVw(m3, Q6_V_vror_VR(m3, 64));
                m0 = Q6_Vw_vmax_VwVw(m0, Q6_V_vror_VR(m0, 32)); m1 = Q6_Vw_vmax_VwVw(m1, Q6_V_vror_VR(m1, 32));
                m2 = Q6_Vw_vmax_VwVw(m2, Q6_V_vror_VR(m2, 32)); m3 = Q6_Vw_vmax_VwVw(m3, Q6_V_vror_VR(m3, 32));
                m0 = Q6_Vw_vmax_VwVw(m0, Q6_V_vror_VR(m0, 16)); m1 = Q6_Vw_vmax_VwVw(m1, Q6_V_vror_VR(m1, 16));
                m2 = Q6_Vw_vmax_VwVw(m2, Q6_V_vror_VR(m2, 16)); m3 = Q6_Vw_vmax_VwVw(m3, Q6_V_vror_VR(m3, 16));
                m0 = Q6_Vw_vmax_VwVw(m0, Q6_V_vror_VR(m0,  8)); m1 = Q6_Vw_vmax_VwVw(m1, Q6_V_vror_VR(m1,  8));
                m2 = Q6_Vw_vmax_VwVw(m2, Q6_V_vror_VR(m2,  8)); m3 = Q6_Vw_vmax_VwVw(m3, Q6_V_vror_VR(m3,  8));
                m0 = Q6_Vw_vmax_VwVw(m0, Q6_V_vror_VR(m0,  4)); m1 = Q6_Vw_vmax_VwVw(m1, Q6_V_vror_VR(m1,  4));
                m2 = Q6_Vw_vmax_VwVw(m2, Q6_V_vror_VR(m2,  4)); m3 = Q6_Vw_vmax_VwVw(m3, Q6_V_vror_VR(m3,  4));
                uint32_t mu[4] = {
                    (uint32_t)Q6_R_vextract_VR(m0, 0), (uint32_t)Q6_R_vextract_VR(m1, 0),
                    (uint32_t)Q6_R_vextract_VR(m2, 0), (uint32_t)Q6_R_vextract_VR(m3, 0)
                };
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t tt = t + sub;
                    if (mu[sub] <= s->dead_thresh_u) {
                        er[tt] = 0u;
                        qv[sub] = v_zero;
                        dead_tiles++;
                        if (s->do_recon && rr) hf_store_u(rr + (size_t)tt * 32u, v_zero);
                    } else {
                        uint32_t exp8 = (mu[sub] >> 23) & 0xFFu;
                        if (exp8 < 10u)  exp8 = 10u;
                        if (exp8 > 245u) exp8 = 245u;
                        const uint32_t enc_bits = (260u - exp8) << 23;
                        HVX_Vector vs = Q6_Vsf_vmpy_VsfVsf(vx_arr[sub], Q6_V_vsplat_R(enc_bits));
                        HVX_Vector vr = Q6_Vsf_vadd_VsfVsf(vs, Q6_V_vor_VV(Q6_V_vand_VV(vs, v_sgn_m), v_half_p));
                        HVX_Vector qi = Q6_Vw_vmax_VwVw(v_n127, Q6_Vw_vmin_VwVw(v_p127, Q6_Vw_equals_Vsf(vr)));
                        qv[sub] = qi;
                        er[tt]  = (uint8_t)exp8;
                        active_tiles++;
                        if (s->do_recon && rr) {
                            const uint32_t dec_bits = (exp8 - 6u) << 23;
                            hf_store_u(rr + (size_t)tt * 32u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(qi), Q6_V_vsplat_R(dec_bits)));
                        }
                    }
                }
            } else {
                HVX_Vector vi[4];
                vi[0] = Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(vx0, v_256f));
                vi[1] = Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(vx1, v_256f));
                vi[2] = Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(vx2, v_256f));
                vi[3] = Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(vx3, v_256f));
                HVX_Vector m0 = Q6_Vw_vmax_VwVw(vi[0], Q6_Vw_vsub_VwVw(v_zero, vi[0]));
                HVX_Vector m1 = Q6_Vw_vmax_VwVw(vi[1], Q6_Vw_vsub_VwVw(v_zero, vi[1]));
                HVX_Vector m2 = Q6_Vw_vmax_VwVw(vi[2], Q6_Vw_vsub_VwVw(v_zero, vi[2]));
                HVX_Vector m3 = Q6_Vw_vmax_VwVw(vi[3], Q6_Vw_vsub_VwVw(v_zero, vi[3]));
                m0 = Q6_Vw_vmax_VwVw(m0, Q6_V_vror_VR(m0, 64)); m1 = Q6_Vw_vmax_VwVw(m1, Q6_V_vror_VR(m1, 64));
                m2 = Q6_Vw_vmax_VwVw(m2, Q6_V_vror_VR(m2, 64)); m3 = Q6_Vw_vmax_VwVw(m3, Q6_V_vror_VR(m3, 64));
                m0 = Q6_Vw_vmax_VwVw(m0, Q6_V_vror_VR(m0, 32)); m1 = Q6_Vw_vmax_VwVw(m1, Q6_V_vror_VR(m1, 32));
                m2 = Q6_Vw_vmax_VwVw(m2, Q6_V_vror_VR(m2, 32)); m3 = Q6_Vw_vmax_VwVw(m3, Q6_V_vror_VR(m3, 32));
                m0 = Q6_Vw_vmax_VwVw(m0, Q6_V_vror_VR(m0, 16)); m1 = Q6_Vw_vmax_VwVw(m1, Q6_V_vror_VR(m1, 16));
                m2 = Q6_Vw_vmax_VwVw(m2, Q6_V_vror_VR(m2, 16)); m3 = Q6_Vw_vmax_VwVw(m3, Q6_V_vror_VR(m3, 16));
                m0 = Q6_Vw_vmax_VwVw(m0, Q6_V_vror_VR(m0,  8)); m1 = Q6_Vw_vmax_VwVw(m1, Q6_V_vror_VR(m1,  8));
                m2 = Q6_Vw_vmax_VwVw(m2, Q6_V_vror_VR(m2,  8)); m3 = Q6_Vw_vmax_VwVw(m3, Q6_V_vror_VR(m3,  8));
                m0 = Q6_Vw_vmax_VwVw(m0, Q6_V_vror_VR(m0,  4)); m1 = Q6_Vw_vmax_VwVw(m1, Q6_V_vror_VR(m1,  4));
                m2 = Q6_Vw_vmax_VwVw(m2, Q6_V_vror_VR(m2,  4)); m3 = Q6_Vw_vmax_VwVw(m3, Q6_V_vror_VR(m3,  4));
                int32_t mi[4] = {
                    (int32_t)Q6_R_vextract_VR(m0, 0), (int32_t)Q6_R_vextract_VR(m1, 0),
                    (int32_t)Q6_R_vextract_VR(m2, 0), (int32_t)Q6_R_vextract_VR(m3, 0)
                };
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t tt = t + sub;
                    if (mi[sub] <= s->dead_q8_i32) {
                        er[tt] = 0u;
                        qv[sub] = v_zero;
                        dead_tiles++;
                        if (s->do_recon && rr) hf_store_u(rr + (size_t)tt * 32u, v_zero);
                    } else {
                        const uint32_t lz = (uint32_t)Q6_R_cl0_R((uint32_t)mi[sub]);
                        HVX_Vector q_sh;
                        uint32_t exp_code;
                        if (lz < 25u) {
                            const int32_t rsh = (int32_t)(25u - lz);
                            const int32_t rnd = (rsh > 0) ? (1 << (rsh - 1)) : 0;
                            q_sh = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(vi[sub], Q6_V_vsplat_R(rnd)), rsh);
                            exp_code = (uint32_t)(127 + rsh - 8);
                        } else {
                            const int32_t lsh = (int32_t)(lz - 25u);
                            q_sh = Q6_Vw_vasl_VwR(vi[sub], lsh);
                            exp_code = (uint32_t)(127 - lsh - 8);
                        }
                        HVX_Vector qi = Q6_Vw_vmax_VwVw(v_n127, Q6_Vw_vmin_VwVw(v_p127, q_sh));
                        qv[sub] = qi;
                        er[tt]  = (uint8_t)exp_code;
                        active_tiles++;
                        if (s->do_recon && rr) {
                            const uint32_t dec_bits = exp_code << 23;
                            hf_store_u(rr + (size_t)tt * 32u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(qi), Q6_V_vsplat_R(dec_bits)));
                        }
                    }
                }
            }

            HVX_Vector q128 = Q6_Vb_vpack_VhVh_sat(
                Q6_Vh_vpack_VwVw_sat(qv[3], qv[2]),
                Q6_Vh_vpack_VwVw_sat(qv[1], qv[0]));
            hf_store_u(qr + (size_t)t * 32u, q128);
        }
    }
    hf_sp_worker_cnt0[ith] = dead_tiles;
    hf_sp_worker_cnt1[ith] = active_tiles;
}

static int hf_op_spnorm_tile32_exp(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (!env || !d || !d->m || !d->k || (d->k & 127u) != 0u) return -109;
    if (!d->va_a || !d->va_c || !d->va_b2) return -110;

    const uint32_t mode   = d->param[0];
    const bool do_recon   = (d->param[1] != 0u) && (d->va_b3 != 0u);
    const float dead_f    = d->param[2] ? hf_sp_u32_to_f32(d->param[2]) : 0.25f;
    const uint32_t dead_u = hf_sp_f32_to_u32(dead_f) & 0x7FFFFFFFu;
    int32_t dead_q8       = (int32_t)(dead_f * 256.0f);
    if (dead_q8 < 1) dead_q8 = 1;
    const uint32_t iters  = d->iters ? d->iters : 1u;

    hf_sp_tile32_ctx_t ctx = {
        .x_in          = (const float *)(uintptr_t)d->va_a,
        .q_out         = (int8_t *)(uintptr_t)d->va_c,
        .tile_exp_out  = (uint8_t *)(uintptr_t)d->va_b2,
        .recon_out     = (float *)(uintptr_t)d->va_b3,
        .M             = d->m,
        .K             = d->k,
        .kt            = d->k >> 5,
        .mode          = mode,
        .dead_thresh_u = dead_u,
        .dead_q8_i32   = dead_q8,
        .do_recon      = do_recon,
    };

    uint64_t dead_t = 0ULL, act_t = 0ULL;
    for (uint32_t it = 0u; it < iters; ++it) {
        memset(hf_sp_worker_cnt0, 0, sizeof(hf_sp_worker_cnt0));
        memset(hf_sp_worker_cnt1, 0, sizeof(hf_sp_worker_cnt1));
        env->run_hvx(env, hf_sp_hvx_tile32_worker, &ctx);
        if (it + 1u == iters) {
            for (uint32_t w = 0u; w < env->n_hvx && w < HF_SPN_MAX_WORKERS; ++w) {
                dead_t += hf_sp_worker_cnt0[w];
                act_t  += hf_sp_worker_cnt1[w];
            }
        }
    }
    if (st) {
        st->route_taken = (mode == 1u) ? HF_ROUTE_SPNORM_TILE32_CL0 : HF_ROUTE_SPNORM_TILE32_IEEE;
        st->feat_used   = 0u;
        st->ops_done    = (uint64_t)d->m * (uint64_t)d->k * iters;
        st->bytes_moved = (uint64_t)d->m * (uint64_t)d->k * (do_recon ? 9ULL : 5ULL) * iters;
        st->extra[0]    = (uint32_t)(dead_t & 0xFFFFFFFFULL);
        st->extra[1]    = (uint32_t)(act_t & 0xFFFFFFFFULL);
        st->extra[2]    = mode;
        st->extra[3]    = dead_u;
    }
    return 0;
}

typedef struct {
    const float *x_in;
    uint8_t     *q_out;
    float       *recon_out;
    uint32_t     M;
    uint32_t     K;
    bool         do_recon;
} hf_sp_linq8_ctx_t;

static __attribute__((noinline)) void hf_sp_hvx_linear_q8_worker(uint32_t ith, uint32_t nth, void *arg) {
    const hf_sp_linq8_ctx_t *s = (const hf_sp_linq8_ctx_t *)arg;
    const uint32_t K = s->K;
    const uint32_t row_b = K * 4u;
    const HVX_Vector v_pinf = hf_vsplat_f32(1e30f);
    const HVX_Vector v_ninf = hf_vsplat_f32(-1e30f);
    const HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t r = ith; r < s->M; r += nth) {
        const float *xr = s->x_in + (size_t)r * K;
        uint8_t     *qr = s->q_out + (size_t)r * K;
        float       *rr = s->recon_out ? (s->recon_out + (size_t)r * K) : NULL;
        if (r + nth < s->M) hf_l2fetch_1d(s->x_in + (size_t)(r + nth) * K, row_b);

        HVX_Vector vmin = v_pinf, vmax = v_ninf;
        for (uint32_t k = 0u; k < K; k += 128u) {
            HVX_Vector x0 = hf_load_u(xr + k + 0u);
            HVX_Vector x1 = hf_load_u(xr + k + 32u);
            HVX_Vector x2 = hf_load_u(xr + k + 64u);
            HVX_Vector x3 = hf_load_u(xr + k + 96u);
            vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(x0, x1), Q6_Vsf_vmin_VsfVsf(x2, x3)));
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, x1), Q6_Vsf_vmax_VsfVsf(x2, x3)));
        }
        float xmin = hf_hvx_hmin_f32(vmin);
        float xmax = hf_hvx_hmax_f32(vmax);
        if (xmin > 0.0f) xmin = 0.0f;
        if (xmax < 0.0f) xmax = 0.0f;
        float rng = xmax - xmin;
        if (rng < 1e-8f) rng = 1e-8f;
        const float sa  = rng * (1.0f / 255.0f);
        const float inv = 255.0f * hf_rcp_pos_f32_exact(rng);
        int32_t zp = (int32_t)(-xmin * inv + 0.5f);
        if (zp < 0) zp = 0;
        if (zp > 255) zp = 255;

        const HVX_Vector v_inv = hf_vsplat_f32(inv);
        const HVX_Vector v_zpp = hf_vsplat_f32((float)zp + 0.5f);
        const HVX_Vector v_sa  = hf_vsplat_f32(sa);
        const HVX_Vector v_zpf = hf_vsplat_f32((float)zp);
        const HVX_Vector v_255 = Q6_V_vsplat_R(255);

        for (uint32_t k = 0u; k < K; k += 128u) {
            HVX_Vector x0 = hf_load_u(xr + k + 0u);
            HVX_Vector x1 = hf_load_u(xr + k + 32u);
            HVX_Vector x2 = hf_load_u(xr + k + 64u);
            HVX_Vector x3 = hf_load_u(xr + k + 96u);
            HVX_Vector q0 = Q6_Vw_vmin_VwVw(v_255, Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(v_zero, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, v_inv), v_zpp))));
            HVX_Vector q1 = Q6_Vw_vmin_VwVw(v_255, Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(v_zero, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, v_inv), v_zpp))));
            HVX_Vector q2 = Q6_Vw_vmin_VwVw(v_255, Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(v_zero, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, v_inv), v_zpp))));
            HVX_Vector q3 = Q6_Vw_vmin_VwVw(v_255, Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(v_zero, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x3, v_inv), v_zpp))));
            hf_store_u(qr + k, Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q3, q2), Q6_Vh_vpack_VwVw_sat(q1, q0)));
            if (s->do_recon && rr) {
                hf_store_u(rr + k + 0u,  Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q0), v_zpf), v_sa));
                hf_store_u(rr + k + 32u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q1), v_zpf), v_sa));
                hf_store_u(rr + k + 64u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q2), v_zpf), v_sa));
                hf_store_u(rr + k + 96u, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q3), v_zpf), v_sa));
            }
        }
    }
}

static int hf_op_spnorm_linear_q8(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (!env || !d || !d->m || !d->k || (d->k & 127u) != 0u) return -111;
    if (!d->va_a || !d->va_c) return -112;
    const bool do_recon  = (d->param[1] != 0u) && (d->va_b3 != 0u);
    const uint32_t iters = d->iters ? d->iters : 1u;

    hf_sp_linq8_ctx_t ctx = {
        .x_in      = (const float *)(uintptr_t)d->va_a,
        .q_out     = (uint8_t *)(uintptr_t)d->va_c,
        .recon_out = (float *)(uintptr_t)d->va_b3,
        .M         = d->m,
        .K         = d->k,
        .do_recon  = do_recon,
    };
    for (uint32_t it = 0u; it < iters; ++it) {
        env->run_hvx(env, hf_sp_hvx_linear_q8_worker, &ctx);
    }
    if (st) {
        st->route_taken = HF_ROUTE_SPNORM_LINEAR_Q8;
        st->feat_used   = 0u;
        st->ops_done    = (uint64_t)d->m * (uint64_t)d->k * iters;
        st->bytes_moved = (uint64_t)d->m * (uint64_t)d->k * (do_recon ? 9ULL : 5ULL) * iters;
    }
    return 0;
}

static inline bool hf_op_is_spnorm(uint32_t op_id) {
    return (op_id >= HF_OP_SPNORM_VLUT32 && op_id <= HF_OP_SPNORM_LINEAR_Q8);
}

static int hf_op_spnorm_dispatch(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    switch (d->op_id) {
    case HF_OP_SPNORM_VLUT32:       return hf_op_spnorm_vlut32(env, d, st);
    case HF_OP_SPNORM_SPLIT_GATHER: return hf_op_spnorm_split_gather(env, d, st);
    case HF_OP_SPNORM_HOT_FP16_ACC: return hf_op_spnorm_hot_fp16_acc(env, d, st);
    case HF_OP_SPNORM_TILE32_EXP:   return hf_op_spnorm_tile32_exp(env, d, st);
    case HF_OP_SPNORM_LINEAR_Q8:    return hf_op_spnorm_linear_q8(env, d, st);
    default:                        return -99;
    }
}

#endif

#endif
