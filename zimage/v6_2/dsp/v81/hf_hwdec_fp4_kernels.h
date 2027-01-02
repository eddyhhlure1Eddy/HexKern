#ifndef HF_HWDEC_FP4_KERNELS_H
#define HF_HWDEC_FP4_KERNELS_H

#if defined(__has_include)
#  if __has_include("hf_ext_plugin_abi.h")
#    include "hf_ext_plugin_abi.h"
#  endif
#endif

#include "hf_nf4_2l_tensor_format.h"
#define HF_A2_LF_PROVIDE_LEGACY_ALIASES 1
#include "hf_nf4_megatile_lockfree.h"
#include "hf_hwdec_a1_zerobarrier.h"
#include "hf_hwdec_a3_dualu8_fast.h"

#ifndef HTR2_DISPATCH_MISS
#define HTR2_DISPATCH_MISS 1
#endif

static inline int hf_hwdec_fp4_try_dispatch(hf_env_t *env, const hf_op_desc_t *op,
                                            uint32_t *feat_used_out) {
    if (!env || !op) return HTR2_DISPATCH_MISS;
    hf_op_stats_t loc_st;
    memset(&loc_st, 0, sizeof(loc_st));
    int rc = 1;
    if (op->weight_fmt == HF_FMT_HWDEC_WEIGHTN_1X_2L || op->weight_fmt == HF_FMT_HWDEC_WEIGHTN_2X_2L) {
        rc = hf_hwdec_try_a1_zerobarrier_dispatch(env, op, &loc_st);
        if (rc == HF_A1ZB_DISPATCH_PASSTHROUGH) return HTR2_DISPATCH_MISS;
        if (feat_used_out) *feat_used_out = loc_st.feat_used | HF_FEAT_HWDEC_FP4_A1A2A3;
        return rc;
    }
    if (op->weight_fmt == HF_FMT_HWDEC_DUALU8_CVT2X1) {
        rc = hf_a3_dualu8_fast_run(env, op, &loc_st);
        if (rc == HF_A3F_DISPATCH_PASSTHROUGH) return HTR2_DISPATCH_MISS;
        if (feat_used_out) *feat_used_out = loc_st.feat_used | HF_FEAT_HWDEC_FP4_A1A2A3;
        return rc;
    }
    if (hf_nf4_is_any_fmt(op->weight_fmt)) {
        rc = hf_a2_lf_try_v6x_dispatch_stats(env, op, &loc_st);
        if (rc == HF_A2_LF_DISPATCH_PASSTHROUGH) return HTR2_DISPATCH_MISS;
        if (feat_used_out) *feat_used_out = loc_st.feat_used | HF_FEAT_HWDEC_FP4_A1A2A3;
        return rc;
    }
    (void)rc;
    return HTR2_DISPATCH_MISS;
}

#endif
