#ifndef HF_HWDEC_FP4_KERNELS_H
#define HF_HWDEC_FP4_KERNELS_H

#if defined(__has_include)
#  if __has_include("hf_ext_plugin_abi.h")
#    include "hf_ext_plugin_abi.h"
#  endif
#endif

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
#  define HF_HWDEC_FP4_TWO_LEVEL 1
#  define HF_HWDEC_FP4_PLUGIN_FEAT_MASK (HF_FEAT_NF4_2L_KH32 | HF_FEAT_NF4_2L_PROTOB | HF_FEAT_NF4_2L_KV | HF_FEAT_HWDEC_FP4_A1A2A3)
#  include "hf_nf4_2l_tensor_format.h"
#  define HF_A2_LF_PROVIDE_LEGACY_ALIASES 1
#  include "hf_nf4_megatile_lockfree.h"
#  include "hf_hwdec_a1_zerobarrier.h"
#else
#  define HF_HWDEC_FP4_TWO_LEVEL 0
#  define HF_HWDEC_FP4_PLUGIN_FEAT_MASK (HF_FEAT_HWDEC_FP4_A1A2A3)
#endif
#include "hf_hwdec_a3_dualu8_fast.h"

#ifndef HTR2_DISPATCH_MISS
#define HTR2_DISPATCH_MISS 1
#endif

static inline int hf_hwdec_fp4_try_dispatch_stats(hf_env_t *env, const hf_op_desc_t *op,
                                                  hf_op_stats_t *st, uint32_t *feat_used_out) {
    if (!env || !op) return HTR2_DISPATCH_MISS;
    hf_op_stats_t loc_st;
    memset(&loc_st, 0, sizeof(loc_st));
    hf_op_stats_t * const pst = (st != NULL) ? st : &loc_st;
    int rc;
    if (op->weight_fmt == HF_FMT_HWDEC_DUALU8_CVT2X1) {
        rc = hf_a3_dualu8_fast_run(env, op, pst);
        if (rc == HF_A3F_DISPATCH_PASSTHROUGH) return HTR2_DISPATCH_MISS;
        if (feat_used_out) *feat_used_out = pst->feat_used | HF_FEAT_HWDEC_FP4_A1A2A3;
        return rc;
    }
#if HF_HWDEC_FP4_TWO_LEVEL
    if (op->weight_fmt == HF_FMT_HWDEC_WEIGHTN_1X_2L || op->weight_fmt == HF_FMT_HWDEC_WEIGHTN_2X_2L) {
        rc = hf_hwdec_try_a1_zerobarrier_dispatch(env, op, pst);
        if (rc == HF_A1ZB_DISPATCH_PASSTHROUGH) return HTR2_DISPATCH_MISS;
        if (feat_used_out) *feat_used_out = pst->feat_used | HF_FEAT_HWDEC_FP4_A1A2A3;
        return rc;
    }
    if (hf_nf4_is_any_fmt(op->weight_fmt)) {
        if (op->weight_fmt == HF_FMT_HWDEC_MULSCALE4_G8 &&
            (op->op_id == HF_OP_V6X_QKV_FUSED ||
             op->op_id == HF_OP_V6X_OUT_RES_FUSED ||
             op->op_id == HF_OP_V6X_W2_POSTNORM_FUSED)) {
            rc = hf_op_v6x_dispatch(env, op, pst);
            if (rc != MT_V6X_RC_PASS) {
                if (feat_used_out) *feat_used_out = pst->feat_used | HF_FEAT_HWDEC_FP4_A1A2A3;
                return rc;
            }
        }
        rc = hf_a2_lf_try_v6x_dispatch_stats(env, op, pst);
        if (rc == HF_A2_LF_DISPATCH_PASSTHROUGH) return HTR2_DISPATCH_MISS;
        if (feat_used_out) *feat_used_out = pst->feat_used | HF_FEAT_HWDEC_FP4_A1A2A3;
        return rc;
    }
#endif
    return HTR2_DISPATCH_MISS;
}

static inline int hf_hwdec_fp4_try_dispatch(hf_env_t *env, const hf_op_desc_t *op,
                                            uint32_t *feat_used_out) {
    return hf_hwdec_fp4_try_dispatch_stats(env, op, NULL, feat_used_out);
}

#endif
