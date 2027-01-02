#ifndef HF_V6X_ABI_EXT_H
#define HF_V6X_ABI_EXT_H

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
static_assert(sizeof(hf_arch_profile_t) == 80u, "hf_arch_profile_t must remain 80 bytes");
static_assert(sizeof(hf_op_desc_t) == 248u, "hf_op_desc_t must remain 248 bytes");
#else
_Static_assert(sizeof(hf_arch_profile_t) == 80u, "hf_arch_profile_t must remain 80 bytes");
_Static_assert(sizeof(hf_op_desc_t) == 248u, "hf_op_desc_t must remain 248 bytes");
#endif

#define HF_OP_V6X_QKV_FUSED             90u
#define HF_OP_V6X_OUT_RES_FUSED         91u
#define HF_OP_V6X_FFN_SWIGLU_FUSED      92u
#define HF_OP_V6X_W2_POSTNORM_FUSED     93u

#define HF_ROUTE_V6X_QKV_FUSED          90u
#define HF_ROUTE_V6X_OUT_RES_FUSED      91u
#define HF_ROUTE_V6X_FFN_SWIGLU_FUSED   92u
#define HF_ROUTE_V6X_W2_POSTNORM_FUSED  93u

static inline bool hf_op_is_v6x(uint32_t op_id) {
    return (op_id >= HF_OP_V6X_QKV_FUSED && op_id <= HF_OP_V6X_W2_POSTNORM_FUSED);
}

#ifndef HF_FEAT_V6X_MEGATILE
#define HF_FEAT_V6X_MEGATILE            (1u << 13)
#endif
#ifndef HF_FEAT_V6X_F32_RES
#define HF_FEAT_V6X_F32_RES             (1u << 14)
#endif
#ifndef HF_FEAT_V6X_HMX_HW_BIAS
#define HF_FEAT_V6X_HMX_HW_BIAS         (1u << 15)
#endif
#ifndef HF_FEAT_V6X_NF4_VLUT32
#define HF_FEAT_V6X_NF4_VLUT32          (1u << 18)
#endif
#ifndef HF_FEAT_SPARSE_NORM_HVX
#define HF_FEAT_SPARSE_NORM_HVX         (1u << 19)
#endif
#ifndef HF_FEAT_OP20_INLINE_SPNORM_HOT
#define HF_FEAT_OP20_INLINE_SPNORM_HOT  (1u << 20)
#endif
#ifndef HF_FEAT_V6X_QKV_STRIP_OFFSET
#define HF_FEAT_V6X_QKV_STRIP_OFFSET    (1u << 21)
#endif

#ifndef HF_FEAT2_V6X_BF16_RES
#define HF_FEAT2_V6X_BF16_RES           (1u << 0)
#endif
#ifndef HF_FEAT2_V6X_PROTOB_HOT64
#define HF_FEAT2_V6X_PROTOB_HOT64       (1u << 1)
#endif

#define HF_FLAG_V6X_FP32_H32            (1u << 14)
#define HF_FLAG_V6X_GATE_RES_ONLY       (1u << 15)
#define HF_FLAG_V6X_X_IS_F32            (1u << 16)
#define HF_FLAG_V6X_X_IS_BF16           (1u << 17)
#define HF_FLAG_V6X_PROTOB_HOT64        (1u << 19)
#ifndef HF_FLAG_OP20_INLINE_HOT_FP16
#define HF_FLAG_OP20_INLINE_HOT_FP16    (1u << 15)
#endif

#define HF_V6X_PLAN_FORCE_VY_VTCM       (1u << 24)
#define HF_V6X_PLAN_NO_STAGGER          (1u << 25)
#define HF_V6X_PLAN_FORCE_COOP          (1u << 26)
#define HF_V6X_PLAN_FORCE_4BANK         (1u << 27)

static inline uint32_t hf_v6x_f32_to_u32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    return u;
}

static inline float hf_v6x_u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline void hf_v6x_set_plan_override(hf_op_desc_t *d, uint32_t force_slots,
                                            uint32_t force_bn, uint32_t plan_flags) {
    d->reserved[7] = (force_slots & 0xFFFu)
                   | ((force_bn & 0xFFFu) << 12)
                   | (plan_flags & 0xFF000000u);
}

static inline uint32_t hf_v6x_get_force_slots(const hf_op_desc_t *d) {
    return d->reserved[7] & 0xFFFu;
}

static inline uint32_t hf_v6x_get_force_bn(const hf_op_desc_t *d) {
    return (d->reserved[7] >> 12) & 0xFFFu;
}

static inline uint32_t hf_v6x_get_plan_flags(const hf_op_desc_t *d) {
    return d->reserved[7] & 0xFF000000u;
}

static inline void hf_v6x_init_desc_qkv_fused(
    hf_op_desc_t *d,
    uint32_t M, uint32_t n_heads, uint32_t head_dim, uint32_t K,
    uint32_t weight_fmt, uint32_t flags,
    uint64_t va_x, uint32_t sz_x,
    uint64_t va_op70_eff_w, uint32_t sz_op70_eff_w, float op70_eps,
    uint64_t va_w_qkv, uint32_t sz_w_qkv,
    uint64_t va_scale, uint32_t sz_scale,
    uint64_t va_wsum, uint32_t sz_wsum,
    uint64_t va_fold, uint32_t sz_fold,
    uint64_t va_qn_w, uint32_t sz_qn_w,
    uint64_t va_kn_w, uint32_t sz_kn_w,
    uint64_t va_pe_cs, uint32_t sz_pe_cs,
    float q_mul, float qk_eps,
    uint64_t va_q_out, uint64_t va_k_out, uint64_t va_v_out, uint32_t sz_each_qkv
) {
    memset(d, 0, sizeof(*d));
    d->magic       = HF_ABI_MAGIC;
    d->abi_version = HF_ABI_VERSION;
    d->op_id       = HF_OP_V6X_QKV_FUSED;
    d->flags       = flags;
    d->weight_fmt  = weight_fmt;
    d->rot_mode    = HF_ROT_FWHT32;
    d->act_mode    = HF_ACT_U8_SINGLE;
    d->m           = M;
    d->n           = 3u * n_heads * head_dim;
    d->k           = K;
    d->va_a        = va_x;       d->size_a      = sz_x;
    d->va_b        = va_w_qkv;   d->size_b      = sz_w_qkv;
    d->va_c        = va_q_out;   d->size_c      = sz_each_qkv;
    d->va_scale    = va_scale;   d->size_scale  = sz_scale;
    d->va_wsum     = va_wsum;    d->size_wsum   = sz_wsum;
    d->va_fold     = va_fold;    d->size_fold   = sz_fold;
    d->va_b2       = va_k_out;   d->size_b2     = sz_each_qkv;
    d->va_b3       = va_v_out;   d->size_b3     = sz_each_qkv;
    d->va_scale2   = va_qn_w;    d->size_scale2 = sz_qn_w;
    d->va_scale3   = va_kn_w;    d->size_scale3 = sz_kn_w;
    d->va_fold2    = va_pe_cs;   d->size_fold2  = sz_pe_cs;
    d->param[0]    = n_heads;
    d->param[1]    = head_dim;
    d->param[2]    = hf_v6x_f32_to_u32(q_mul);
    d->param[3]    = hf_v6x_f32_to_u32(qk_eps);
    d->reserved[6] = hf_v6x_f32_to_u32(op70_eps);
    hf_desc_set_aux_va0(d, va_op70_eff_w, sz_op70_eff_w);
}

static inline void hf_v6x_init_desc_out_res_fused(
    hf_op_desc_t *d,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t weight_fmt, uint32_t flags,
    uint64_t va_o_in, uint32_t sz_o_in,
    uint64_t va_w_out, uint32_t sz_w_out,
    uint64_t va_scale, uint32_t sz_scale,
    uint64_t va_wsum, uint32_t sz_wsum,
    uint64_t va_fold, uint32_t sz_fold,
    uint64_t va_x_res, uint64_t va_x_out, uint32_t sz_x,
    uint64_t va_post_eff_w, uint32_t sz_post_eff_w, float post_eps,
    uint64_t va_y_stage, uint32_t sz_y_stage
) {
    memset(d, 0, sizeof(*d));
    d->magic       = HF_ABI_MAGIC;
    d->abi_version = HF_ABI_VERSION;
    d->op_id       = HF_OP_V6X_OUT_RES_FUSED;
    d->flags       = flags;
    d->weight_fmt  = weight_fmt;
    d->rot_mode    = HF_ROT_FWHT32;
    d->act_mode    = HF_ACT_U8_SINGLE;
    d->m           = M;
    d->n           = N;
    d->k           = K;
    d->va_a        = va_o_in;    d->size_a      = sz_o_in;
    d->va_b        = va_w_out;   d->size_b      = sz_w_out;
    d->va_c        = va_x_out;   d->size_c      = sz_x;
    d->va_scale    = va_scale;   d->size_scale  = sz_scale;
    d->va_wsum     = va_wsum;    d->size_wsum   = sz_wsum;
    d->va_fold     = va_fold;    d->size_fold   = sz_fold;
    d->va_b2       = va_y_stage; d->size_b2     = sz_y_stage;
    d->va_b3       = va_x_res;   d->size_b3     = sz_x;
    d->param[0]    = hf_v6x_f32_to_u32(post_eps);
    hf_desc_set_aux_va0(d, va_post_eff_w, sz_post_eff_w);
}

static inline void hf_v6x_init_desc_ffn_swiglu_fused(
    hf_op_desc_t *d,
    uint32_t M, uint32_t H_mid, uint32_t K,
    uint32_t weight_fmt, uint32_t flags,
    uint64_t va_x, uint32_t sz_x,
    uint64_t va_op70_eff_w, uint32_t sz_op70_eff_w, float op70_eps,
    uint64_t va_w1, uint32_t sz_w1, uint64_t va_sc1, uint64_t va_ws1,
    uint64_t va_w3, uint32_t sz_w3, uint64_t va_sc3, uint64_t va_ws3,
    uint32_t sz_sc_each, uint32_t sz_ws_each,
    uint64_t va_fold_w13, uint32_t sz_fold_w13,
    uint64_t va_inv_fold_w2, uint32_t sz_inv_fold_w2,
    uint64_t va_mid_out, uint32_t sz_mid_out,
    uint64_t va_out_row_minmax, uint32_t sz_out_row_minmax
) {
    memset(d, 0, sizeof(*d));
    d->magic       = HF_ABI_MAGIC;
    d->abi_version = HF_ABI_VERSION;
    d->op_id       = HF_OP_V6X_FFN_SWIGLU_FUSED;
    d->flags       = flags;
    d->weight_fmt  = weight_fmt;
    d->rot_mode    = HF_ROT_FWHT32;
    d->act_mode    = HF_ACT_U8_SINGLE;
    d->m           = M;
    d->n           = H_mid;
    d->k           = K;
    d->h_mid       = H_mid;
    d->va_a        = va_x;           d->size_a      = sz_x;
    d->va_b        = va_w1;          d->size_b      = sz_w1;
    d->va_c        = va_mid_out;     d->size_c      = sz_mid_out;
    d->va_scale    = va_sc1;         d->size_scale  = sz_sc_each;
    d->va_wsum     = va_ws1;         d->size_wsum   = sz_ws_each;
    d->va_fold     = va_fold_w13;    d->size_fold   = sz_fold_w13;
    d->va_b2       = va_ws3;         d->size_b2     = sz_ws_each;
    d->va_b3       = va_w3;          d->size_b3     = sz_w3;
    d->va_scale3   = va_sc3;         d->size_scale3 = sz_sc_each;
    d->va_fold2    = va_inv_fold_w2; d->size_fold2  = sz_inv_fold_w2;
    d->param[0]    = hf_v6x_f32_to_u32(op70_eps);
    hf_desc_set_aux_va0(d, va_op70_eff_w, sz_op70_eff_w);
    hf_desc_set_aux_va1(d, va_out_row_minmax, sz_out_row_minmax);
}

static inline void hf_v6x_init_desc_w2_postnorm_fused(
    hf_op_desc_t *d,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t weight_fmt, uint32_t flags,
    uint64_t va_mid_bf16, uint32_t sz_mid_bf16,
    uint64_t va_a_row_minmax, uint32_t sz_a_row_minmax,
    uint64_t va_w2, uint32_t sz_w2,
    uint64_t va_scale, uint32_t sz_scale,
    uint64_t va_wsum, uint32_t sz_wsum,
    uint64_t va_x_res, uint64_t va_x_out, uint32_t sz_x,
    uint64_t va_post_eff_w, uint32_t sz_post_eff_w, float post_eps,
    uint64_t va_y_stage, uint32_t sz_y_stage
) {
    memset(d, 0, sizeof(*d));
    d->magic       = HF_ABI_MAGIC;
    d->abi_version = HF_ABI_VERSION;
    d->op_id       = HF_OP_V6X_W2_POSTNORM_FUSED;
    d->flags       = flags;
    d->weight_fmt  = weight_fmt;
    d->rot_mode    = HF_ROT_NONE;
    d->act_mode    = HF_ACT_U8_SINGLE;
    d->m           = M;
    d->n           = N;
    d->k           = K;
    d->va_a        = va_mid_bf16;  d->size_a     = sz_mid_bf16;
    d->va_b        = va_w2;        d->size_b     = sz_w2;
    d->va_c        = va_x_out;     d->size_c     = sz_x;
    d->va_scale    = va_scale;     d->size_scale = sz_scale;
    d->va_wsum     = va_wsum;      d->size_wsum  = sz_wsum;
    d->va_b2       = va_y_stage;   d->size_b2    = sz_y_stage;
    d->va_b3       = va_x_res;     d->size_b3    = sz_x;
    d->param[0]    = hf_v6x_f32_to_u32(post_eps);
    hf_desc_set_aux_va0(d, va_post_eff_w, sz_post_eff_w);
    hf_desc_set_aux_va1(d, va_a_row_minmax, sz_a_row_minmax);
}

#ifdef __cplusplus
}
#endif

#endif
