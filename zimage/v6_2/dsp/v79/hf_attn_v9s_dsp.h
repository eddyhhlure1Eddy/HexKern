#ifndef HF_ATTN_V9S_DSP_PLUGIN_H
#define HF_ATTN_V9S_DSP_PLUGIN_H

#if defined(__has_include)
#  if __has_include("hf_ext_plugin_abi.h")
#    include "hf_ext_plugin_abi.h"
#  endif
#endif

#include "hf_nf4_2l_tensor_format.h"
#include "hf_attn_v9_sparse_v2_dsp.h"

#ifndef HTR2_DISPATCH_MISS
#define HTR2_DISPATCH_MISS 1
#endif

static inline int hf_attn_v9s_try_dispatch(hf_env_t *env, const hf_op_desc_t *op,
                                           uint32_t *feat_used_out) {
    if (!env || !op || op->op_id != HF_OP_ATTN_V9_SPARSE) return HTR2_DISPATCH_MISS;
    hf_op_stats_t loc_st;
    memset(&loc_st, 0, sizeof(loc_st));
    int rc = hf_op_attn_v9_sparse(env, op, &loc_st);
    if (feat_used_out) {
        *feat_used_out = loc_st.feat_used | HF_FEAT_ATTN_V9_SPARSE
                       | (((op->param[3] & HF_V9S_F_KV_NF4) != 0u) ? HF_FEAT_NF4_2L_KV : 0u);
    }
    return rc;
}

#endif
