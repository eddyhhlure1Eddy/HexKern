#ifndef HF_CACHE_POLICY_H
#define HF_CACHE_POLICY_H

#include <stdbool.h>
#include <stdint.h>

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_v6x_abi_ext.h"

#ifndef HF_FLAG_EXT_GN_STATS_ONLY
#define HF_FLAG_EXT_GN_STATS_ONLY (1u << 20)
#endif
#ifndef HF_FLAG_EXT_GN_USE_STATS
#define HF_FLAG_EXT_GN_USE_STATS  (1u << 21)
#endif

typedef struct {
    bool inv_a;
    bool inv_b;
    bool inv_b2;
    bool inv_b3;
    bool inv_static_meta;
    bool fls_a;
    bool fls_c;
    bool fls_b2;
    bool fls_b3;
    bool inv_aux0;
    bool inv_aux1;
    bool fls_aux1;
} hf_cache_plan_t;

static inline bool hf_cache_fmt_has_cpu_read_in_b(uint32_t fmt) {

    return (fmt == 0x1Au) || (fmt >= 0x21u && fmt <= 0x28u);
}

static inline void hf_plan_cache_ops(const hf_op_desc_t *d, hf_cache_plan_t *p) {
    const bool skip_io      = (d->flags & HF_FLAG_EXT_SKIP_CACHE_IO) != 0u;
    const bool b_stat       = (d->flags & HF_FLAG_B_STATIC) != 0u;
    const bool a_on_dsp     = (d->flags & HF_FLAG_EXT_A_ON_DSP) != 0u;
    const bool c_on_dsp     = (d->flags & HF_FLAG_EXT_C_ON_DSP) != 0u;
    const bool is_vae_conv  = (d->op_id == HF_OP_VAE_CONV2D_W8A8 ||
                               d->op_id == HF_OP_VAE_CONV2D_FP16);
    const bool is_gn        = (d->op_id == HF_OP_ELEM_GROUPNORM_SILU);
    const bool is_gn_stats  = is_gn && ((d->flags & HF_FLAG_EXT_GN_STATS_ONLY) != 0u);
    const bool is_gn_use    = is_gn && ((d->flags & HF_FLAG_EXT_GN_USE_STATS)  != 0u);
    const bool is_vae_u8    = (is_vae_conv || is_gn) && ((d->flags & HF_FLAG_EXT_VAE_OUT_U8) != 0u);
    const bool a_from_cpu   = (!a_on_dsp) && ((!skip_io) || ((d->flags & HF_FLAG_A_IS_F32) != 0u));
    const bool c_to_cpu     = (!c_on_dsp) && ((!skip_io) || ((d->flags & HF_FLAG_C_IS_F32) != 0u) || is_vae_u8);

    const bool dyn_b_is_act = (d->op_id == HF_OP_ATTN_V6_LOSSLESS ||
                               d->op_id == HF_OP_ATTN_V7_LOSSLESS ||
                               d->op_id == 89u  ||
                               d->op_id == HF_OP_ATTN_FP16_EXACT  ||
                               d->op_id == HF_OP_SWIGLU_F32);

    p->inv_a           = a_from_cpu;
    p->inv_b           = false;
    p->inv_b2          = false;
    p->inv_b3          = false;
    p->inv_static_meta = false;
    p->fls_a           = false;
    p->fls_c           = (!is_gn_stats) && c_to_cpu;
    p->fls_b2          = is_gn_stats;
    p->fls_b3          = false;
    p->inv_aux0        = false;
    p->inv_aux1        = false;
    p->fls_aux1        = false;

    if (d->op_id >= 100u && d->op_id <= 104u) {
        p->inv_a = a_from_cpu;
        p->fls_c = c_to_cpu;
        if (d->op_id == 100u) {
            p->fls_b3 = (d->param[0] < 2u && d->param[1] != 0u && d->va_b3 != 0u) && c_to_cpu;
        } else if (d->op_id == 101u) {
            p->inv_static_meta = !b_stat;
            p->inv_aux1        = (hf_desc_get_aux_va1(d) != 0u) && a_from_cpu;
            p->fls_b2 = c_to_cpu;
            p->fls_b3 = c_to_cpu;
        } else if (d->op_id == 102u) {
            const bool dma_b_stream = ((d->flags & HF_FLAG_USE_DMA_B) != 0u);
            p->inv_b           = (!b_stat) && (!dma_b_stream);
            p->inv_static_meta = a_from_cpu;
        } else if (d->op_id == 103u) {
            p->fls_b2 = c_to_cpu;
            p->fls_b3 = (d->param[1] != 0u && d->va_b3 != 0u) && c_to_cpu;
        } else if (d->op_id == 104u) {
            p->fls_b3 = (d->param[1] != 0u && d->va_b3 != 0u) && c_to_cpu;
        }
        return;
    }

    if (d->op_id == HF_OP_TE_RES_RMSNORM_F32) {

        p->inv_a           = !a_on_dsp;
        p->inv_b           = !a_on_dsp;
        p->inv_b2          = false;
        p->inv_b3          = false;
        p->inv_static_meta = !a_on_dsp;
        p->fls_a           = !c_on_dsp;
        p->fls_c           = !c_on_dsp;
        p->fls_b2          = false;
        p->fls_b3          = false;
        return;
    }

    if (d->op_id == HF_OP_DIT_RMSNORM_MOD) {

        p->inv_b           = !b_stat;
        p->inv_b2          = false;
        p->inv_b3          = false;
        p->inv_static_meta = false;
        return;
    }

    if (d->op_id == HF_OP_DIT_QKV_NORM_ROPE_F16) {

        p->inv_b           = !b_stat;
        p->inv_b2          = false;
        p->inv_b3          = false;
        p->inv_static_meta = !b_stat;
        p->fls_c           = c_to_cpu;
        p->fls_b2          = c_to_cpu;
        p->fls_b3          = c_to_cpu;
        return;
    }

    if (d->op_id == HF_OP_DIT_POSTNORM_RES_ADD) {

        const bool fuse_next = (d->flags & HF_FLAG_EXT_FUSE_NEXT_NORM) != 0u;
        p->inv_b           = a_from_cpu;
        p->inv_b2          = false;
        p->inv_b3          = false;
        p->inv_static_meta = !b_stat;
        p->fls_c           = c_to_cpu;
        p->fls_b2          = false;
        p->fls_b3          = fuse_next && c_to_cpu;
        return;
    }

    if (hf_op_is_v6x(d->op_id)) {
        const bool dma_b_stream   = ((d->flags & HF_FLAG_USE_DMA_B) != 0u);
        const bool b_has_cpu_meta = hf_cache_fmt_has_cpu_read_in_b(d->weight_fmt);
        const bool x_is_f32       = (d->op_id == HF_OP_V6X_OUT_RES_FUSED ||
                                     d->op_id == HF_OP_V6X_W2_POSTNORM_FUSED) &&
                                    ((d->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
        const bool v6x_c_to_cpu   = (!c_on_dsp) && ((!skip_io) || ((d->flags & HF_FLAG_C_IS_F32) != 0u) || x_is_f32);
        const bool v6x_x_from_cpu = (!a_on_dsp) && ((!skip_io) || ((d->flags & HF_FLAG_A_IS_F32) != 0u) || x_is_f32);
        const bool dyn_b_is_act = (d->op_id == HF_OP_ATTN_V6_LOSSLESS ||
                               d->op_id == HF_OP_ATTN_V7_LOSSLESS ||
                               d->op_id == 89u  ||
                               d->op_id == HF_OP_ATTN_FP16_EXACT  ||
                               d->op_id == HF_OP_SWIGLU_F32);

    p->inv_a           = a_from_cpu;
        p->inv_b           = (!b_stat) && ((!dma_b_stream) || b_has_cpu_meta);
        p->inv_static_meta = !b_stat;
        p->inv_aux0        = (hf_desc_get_aux_va0(d) != 0u);
        p->fls_c           = v6x_c_to_cpu;
        if (d->op_id == HF_OP_V6X_QKV_FUSED) {

            p->inv_b2 = false;
            p->inv_b3 = false;
            p->fls_b2 = v6x_c_to_cpu;
            p->fls_b3 = v6x_c_to_cpu;
        } else if (d->op_id == HF_OP_V6X_FFN_SWIGLU_FUSED) {

            p->inv_b2   = !b_stat;
            p->inv_b3   = (!b_stat) && ((!dma_b_stream) || b_has_cpu_meta);
            p->fls_aux1 = (hf_desc_get_aux_va1(d) != 0u) && v6x_c_to_cpu;
        } else {

            p->inv_b2   = false;
            p->inv_b3   = v6x_x_from_cpu;
            p->inv_aux1 = (d->op_id == HF_OP_V6X_W2_POSTNORM_FUSED) &&
                          (hf_desc_get_aux_va1(d) != 0u) && a_from_cpu;
        }
        return;
    }

    if (dyn_b_is_act) {
        p->inv_b           = a_from_cpu;
        p->inv_b2          = a_from_cpu;
        p->inv_b3          = false;
        p->inv_static_meta = false;
    } else {

        const bool dma_b_stream   = ((d->flags & HF_FLAG_USE_DMA_B) != 0u) &&
                                    (d->weight_fmt != HF_FMT_FP32) &&
                                    (d->op_id == HF_OP_GEMM_HETERO ||
                                     d->op_id == HF_OP_FFN_GATE_UP_FUSED ||
                                     d->op_id == HF_OP_VAE_CONV2D_W8A8);
        const bool b_has_cpu_meta = hf_cache_fmt_has_cpu_read_in_b(d->weight_fmt);
        p->inv_b           = (!b_stat) && ((!dma_b_stream) || b_has_cpu_meta);
        p->inv_b3          = (!b_stat) && ((!dma_b_stream) || b_has_cpu_meta);
        p->inv_static_meta = !b_stat;
        if (is_gn_use) {
            p->inv_b2 = true;
        } else if (is_gn_stats || is_vae_conv) {
            p->inv_b2 = false;
        } else {
            p->inv_b2 = !b_stat;
        }
        if (is_vae_conv) {
            p->inv_b3   = ((d->flags & HF_FLAG_EXT_RESIDUAL_ADD) != 0u) && (d->va_b3 != 0u) && a_from_cpu;
            p->inv_aux0 = (hf_desc_get_aux_va0(d) != 0u) && (!b_stat);
            if (is_vae_u8 && (hf_desc_get_aux_va1(d) != 0u)) p->fls_aux1 = c_to_cpu;
        } else if (is_gn && is_vae_u8) {
            p->inv_b3   = false;
            p->inv_aux0 = (hf_desc_get_aux_va0(d) != 0u) && (!b_stat);
            p->inv_aux1 = (hf_desc_get_aux_va1(d) != 0u) && (!b_stat);
            if (((d->flags & HF_FLAG_C_IS_F32) != 0u) && (d->va_b3 != 0u)) p->fls_b3 = c_to_cpu;
        }
        if (d->op_id == HF_OP_FFN_GATE_UP_FUSED) {
            const bool f23_bf16 = (d->flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) != 0u;
            const bool f23_sf16 = (d->flags & HF_FLAG_EXT_F23_OUT_SCALED_FP16) != 0u;
            p->inv_aux0 = f23_bf16 && (!b_stat);
            p->fls_aux1 = (f23_bf16 || f23_sf16) && c_to_cpu;
        } else if (d->op_id == HF_OP_GEMM_HETERO) {
            const bool a_has_aux1 = (d->flags & (HF_FLAG_A_IS_BF16_ROT | HF_FLAG_EXT_F23_OUT_BF16_ROT |
                                                 HF_FLAG_A_IS_SCALED_FP16 | HF_FLAG_EXT_F23_OUT_SCALED_FP16)) != 0u;
            p->inv_aux1 = a_has_aux1 && a_from_cpu;
            if (((d->flags & HF_FLAG_OP20_INLINE_HOT_FP16) != 0u) && (d->h_mid != 0u)) {

                p->inv_b2 = a_from_cpu;
                p->inv_b3 = !b_stat;
                if (a_from_cpu && d->va_scale2 != 0u) {
                    p->inv_static_meta = true;
                }
            }
        }
    }
}

#endif
