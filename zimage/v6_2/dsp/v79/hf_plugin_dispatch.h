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

#ifdef HF_ENABLE_HTR2_PLUGIN
#  ifdef HF_HTR2_PLUGIN_HEADER
#    include HF_HTR2_PLUGIN_HEADER
#  elif defined(__has_include)
#    if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
#      if __has_include("htr2_generated_kernels_v81.h")
#        include "htr2_generated_kernels_v81.h"
#      endif
#    else
#      if __has_include("htr2_generated_kernels_v79.h")
#        include "htr2_generated_kernels_v79.h"
#      endif
#    endif
#  endif

static inline int htr2_try_dispatch_plugin(hf_env_t *env, const hf_op_desc_t *op,
                                           uint32_t block_id, uint32_t *feat_used_out) {
    if (!env || !op) return HTR2_DISPATCH_MISS;
    const bool has_v_magic = htr2_has_target_hint(op);
    const bool is_proto_b  = (op->op_id == HF_OP_V6X_W2_POSTNORM_FUSED) &&
                             ((op->flags & HF_FLAG_HTR2_PROTO_B_FUSED) != 0u);
    if (!has_v_magic && !is_proto_b) return HTR2_DISPATCH_MISS;
    return htr2_try_dispatch(env, op, block_id, feat_used_out);
}
#else
static inline int htr2_try_dispatch_plugin(hf_env_t *env, const hf_op_desc_t *op,
                                           uint32_t block_id, uint32_t *feat_used_out) {
    (void)env;
    (void)op;
    (void)block_id;
    (void)feat_used_out;
    return HTR2_DISPATCH_MISS;
}
#endif

#ifdef HF_ENABLE_HWDEC_FP4_PLUGIN
#  ifdef HF_HWDEC_FP4_PLUGIN_HEADER
#    include HF_HWDEC_FP4_PLUGIN_HEADER
#  elif defined(__has_include)
#    if __has_include("hf_hwdec_fp4_kernels.h")
#      include "hf_hwdec_fp4_kernels.h"
#    endif
#  endif

static inline int hf_hwdec_try_dispatch_plugin(hf_env_t *env, const hf_op_desc_t *op,
                                               uint32_t *feat_used_out) {
    if (!env || !op || !hf_ext_is_hwdec_dispatch_fmt(op->weight_fmt)) {
        return HTR2_DISPATCH_MISS;
    }
    return hf_hwdec_fp4_try_dispatch(env, op, feat_used_out);
}
#else
static inline int hf_hwdec_try_dispatch_plugin(hf_env_t *env, const hf_op_desc_t *op,
                                               uint32_t *feat_used_out) {
    (void)env;
    (void)op;
    (void)feat_used_out;
    return HTR2_DISPATCH_MISS;
}
#endif

#ifdef HF_ENABLE_ATTN_V9S_PLUGIN
#  ifdef HF_ATTN_V9S_PLUGIN_HEADER
#    include HF_ATTN_V9S_PLUGIN_HEADER
#  elif defined(__has_include)
#    if __has_include("hf_attn_v9s_dsp.h")
#      include "hf_attn_v9s_dsp.h"
#    endif
#  endif

static inline int hf_attn_v9s_try_dispatch_plugin(hf_env_t *env, const hf_op_desc_t *op,
                                                  uint32_t *feat_used_out) {
    if (!env || !op || op->op_id != HF_OP_ATTN_V9_SPARSE) {
        return HTR2_DISPATCH_MISS;
    }
    return hf_attn_v9s_try_dispatch(env, op, feat_used_out);
}
#else
static inline int hf_attn_v9s_try_dispatch_plugin(hf_env_t *env, const hf_op_desc_t *op,
                                                  uint32_t *feat_used_out) {
    (void)env;
    (void)op;
    (void)feat_used_out;
    return HTR2_DISPATCH_MISS;
}
#endif

static inline uint32_t hf_plugin_extra_feat_mask(void) {
    uint32_t mask = 0u;
#ifdef HF_ENABLE_HTR2_PLUGIN
#  ifdef HF_HTR2_PLUGIN_FEAT_MASK
    mask |= (uint32_t)(HF_HTR2_PLUGIN_FEAT_MASK);
#  else
    mask |= HF_FEAT_MASK_HTR2_ALL;
#  endif
#endif
#ifdef HF_ENABLE_HWDEC_FP4_PLUGIN
#  ifdef HF_HWDEC_FP4_PLUGIN_FEAT_MASK
    mask |= (uint32_t)(HF_HWDEC_FP4_PLUGIN_FEAT_MASK);
#  else
    mask |= (HF_FEAT_NF4_2L_KH32 | HF_FEAT_NF4_2L_PROTOB | HF_FEAT_NF4_2L_KV |
             HF_FEAT_HWDEC_FP4_A1A2A3);
#  endif
#endif
#ifdef HF_ENABLE_ATTN_V9S_PLUGIN
    mask |= HF_FEAT_ATTN_V9_SPARSE;
#endif
    return mask;
}

static inline int hf_plugin_dispatch_chain(hf_env_t *env, const hf_op_desc_t *d,
                                           hf_op_stats_t *st) {
    if (!env || !d || d->op_id == HF_OP_NOP) return HTR2_DISPATCH_MISS;

    if (htr2_has_target_hint(d) ||
        (d->op_id == HF_OP_V6X_W2_POSTNORM_FUSED && (d->flags & HF_FLAG_HTR2_PROTO_B_FUSED) != 0u)) {
        uint32_t pfeat = 0u;
        const int rc = htr2_try_dispatch_plugin(env, d, htr2_decode_block_id(d), &pfeat);
        if (rc != HTR2_DISPATCH_MISS) {
            if (st) {
                st->feat_used |= pfeat | HF_FEAT_HTR2_DISPATCH;
                if (st->route_taken == 0u) st->route_taken = d->op_id;
            }
            return rc;
        }
    }

    if (hf_ext_is_hwdec_dispatch_fmt(d->weight_fmt)) {
        uint32_t pfeat = 0u;
        const int rc = hf_hwdec_try_dispatch_plugin(env, d, &pfeat);
        if (rc != HTR2_DISPATCH_MISS) {
            if (st) {
                st->feat_used |= pfeat;
                if (st->route_taken == 0u) st->route_taken = d->op_id;
            }
            return rc;
        }
    }

    if (d->op_id == HF_OP_ATTN_V9_SPARSE) {
        uint32_t pfeat = 0u;
        const int rc = hf_attn_v9s_try_dispatch_plugin(env, d, &pfeat);
        if (rc != HTR2_DISPATCH_MISS) {
            if (st) {
                st->feat_used |= pfeat | HF_FEAT_ATTN_V9_SPARSE;
                if (st->route_taken == 0u) st->route_taken = HF_ROUTE_ATTN_V9_SPARSE;
            }
            return rc;
        }
    }

    return HTR2_DISPATCH_MISS;
}

#ifdef __cplusplus
}
#endif

#endif
