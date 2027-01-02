#ifndef HF_PLUGIN_DISPATCH_H
#define HF_PLUGIN_DISPATCH_H

#include "hf_ext_plugin_abi.h"

#if !defined(HF_HW_PRIMITIVES_H) && !defined(HF_ENV_T_DEFINED)
struct hf_env_s;
typedef struct hf_env_s hf_env_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifdef HF_ENABLE_HWDEC_FP4_PLUGIN
#  ifdef HF_HWDEC_FP4_PLUGIN_HEADER
#    include HF_HWDEC_FP4_PLUGIN_HEADER
#  elif defined(__has_include)
#    if __has_include("hf_hwdec_fp4_kernels.h")
#      include "hf_hwdec_fp4_kernels.h"
#    endif
#  endif

static inline int hf_hwdec_try_dispatch_plugin_stats(hf_env_t *env, const hf_op_desc_t *op,
                                                     hf_op_stats_t *st, uint32_t *feat_used_out) {
    if (!env || !op || !hf_ext_is_hwdec_dispatch_fmt(op->weight_fmt)) {
        return HTR2_DISPATCH_MISS;
    }
    return hf_hwdec_fp4_try_dispatch_stats(env, op, st, feat_used_out);
}
#else
static inline int hf_hwdec_try_dispatch_plugin_stats(hf_env_t *env, const hf_op_desc_t *op,
                                                     hf_op_stats_t *st, uint32_t *feat_used_out) {
    (void)env;
    (void)op;
    (void)st;
    (void)feat_used_out;
    return HTR2_DISPATCH_MISS;
}
#endif

static inline uint32_t hf_plugin_extra_feat_mask(void) {
    uint32_t mask = 0u;
#ifdef HF_ENABLE_HWDEC_FP4_PLUGIN
#  ifdef HF_HWDEC_FP4_PLUGIN_FEAT_MASK
    mask |= (uint32_t)(HF_HWDEC_FP4_PLUGIN_FEAT_MASK);
#  else
    mask |= (HF_FEAT_NF4_2L_KH32 | HF_FEAT_NF4_2L_PROTOB | HF_FEAT_NF4_2L_KV |
             HF_FEAT_HWDEC_FP4_A1A2A3);
#  endif
#endif
    return mask;
}

static inline int hf_plugin_dispatch_chain(hf_env_t *env, const hf_op_desc_t *d,
                                           hf_op_stats_t *st) {
    if (!env || !d || d->op_id == HF_OP_NOP) return HTR2_DISPATCH_MISS;
    if (!hf_ext_is_hwdec_dispatch_fmt(d->weight_fmt)) return HTR2_DISPATCH_MISS;

    uint32_t pfeat = 0u;
    const int rc = hf_hwdec_try_dispatch_plugin_stats(env, d, st, &pfeat);
    if (rc != HTR2_DISPATCH_MISS && st) {
        st->feat_used |= pfeat;
        if (st->route_taken == 0u) st->route_taken = d->op_id;
    }
    return rc;
}

#ifdef __cplusplus
}
#endif

#endif
