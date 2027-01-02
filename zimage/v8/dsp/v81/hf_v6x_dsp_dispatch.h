#ifndef HF_V6X_DSP_DISPATCH_H
#define HF_V6X_DSP_DISPATCH_H

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_v6x_abi_ext.h"
#include "hf_ext_plugin_abi.h"
#include "hf_hw_primitives.h"
#include "hf_kh32_megatile_v6x.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static void hf_v6x_trampoline_hvx(mt_v6x_env_t *me, mt_v6x_hvx_fn fn, void *arg) {
    hf_env_t *he = (hf_env_t *)me->opaque;
    he->run_hvx(he, (hf_hvx_fn)fn, arg);
}

static void hf_v6x_trampoline_hmx_start(mt_v6x_env_t *me, mt_v6x_hmx_fn fn, void *arg) {
    hf_env_t *he = (hf_env_t *)me->opaque;
    he->hmx_start(he, (hf_hmx_fn)fn, arg);
}

static void hf_v6x_trampoline_hmx_wait(mt_v6x_env_t *me) {
    hf_env_t *he = (hf_env_t *)me->opaque;
    he->hmx_wait(he);
}

static void hf_v6x_trampoline_dma_copy(mt_v6x_env_t *me, uint8_t *dst, const uint8_t *src, size_t bytes) {
    if (bytes == 0u) return;
#ifdef HF_ON_QURT
    (void)me;
    memcpy(dst, src, bytes);
#else
    hf_env_t *he = (hf_env_t *)me->opaque;
    if (he && he->dma_copy_1d) {
        (void)he->dma_copy_1d(he, 0u, 1u, dst, src, bytes, false);
    } else {
        memcpy(dst, src, bytes);
    }
#endif
}

static int hf_op_v6x_dispatch(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (!env || !d || !hf_op_is_v6x(d->op_id)) return -200;

    mt_v6x_wfmt_t wfmt;
    const bool dual = d->weight_fmt == HF_FMT_HWDEC_DUALU8_CVT2X1 && d->op_id == HF_OP_V6X_OUT_RES_FUSED;
    bool a2_0x26 = false;
    if (d->weight_fmt == HF_FMT_INT8_HMX || dual) {
        wfmt = MT_V6X_WFMT_INT8;
    } else if (d->weight_fmt == HF_FMT_INT4_1X_HMX) {
        wfmt = MT_V6X_WFMT_INT4_1X;
    } else if (d->weight_fmt == HF_FMT_VLUT4_SINGLE) {
        wfmt = MT_V6X_WFMT_NF4_VLUT32;
    } else if (d->weight_fmt == HF_FMT_HWDEC_MULSCALE4_G8) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
        if (d->op_id == HF_OP_V6X_QKV_FUSED ||
            d->op_id == HF_OP_V6X_OUT_RES_FUSED ||
            d->op_id == HF_OP_V6X_W2_POSTNORM_FUSED) {
            wfmt = MT_V6X_WFMT_A2_0X26;
            a2_0x26 = true;
        } else {
            return MT_V6X_RC_PASS;
        }
#else
        return MT_V6X_RC_PASS;
#endif
    } else {
        return -201;
    }

    mt_v6x_env_t menv;
    memset(&menv, 0, sizeof(menv));
    menv.vtcm_base      = env->vtcm_base;
    menv.vtcm_size      = env->vtcm_size;
    menv.n_hvx          = env->n_hvx;
    menv.max_hw_threads = (__HEXAGON_ARCH__ >= 81) ? 12u : 8u;
    menv.opaque         = env;
    menv.run_hvx        = hf_v6x_trampoline_hvx;
    menv.hmx_start      = env->hmx_start ? hf_v6x_trampoline_hmx_start : NULL;
    menv.hmx_wait       = env->hmx_wait  ? hf_v6x_trampoline_hmx_wait  : NULL;
#ifdef HF_ON_QURT
    menv.is_sim_single_thread = false;
    menv.dma_copy             = ((d->flags & HF_FLAG_USE_DMA_B) != 0u) ? NULL : hf_v6x_trampoline_dma_copy;
#else
    menv.is_sim_single_thread = true;
    menv.dma_copy             = hf_v6x_trampoline_dma_copy;
#endif

    mt_v6x_desc_t d6;
    memset(&d6, 0, sizeof(d6));
    d6.M     = d->m;
    d6.N     = d->n;
    d6.K     = d->k;
    d6.w_fmt = wfmt;

    if (d->rot_mode == HF_ROT_FWHT32)         d6.flags |= MT_V6X_FLAG_USE_H32;
    if ((d->flags & HF_FLAG_USE_SWAPACC) != 0u) d6.flags |= MT_V6X_FLAG_USE_SWAPACC;
    if ((d->flags & HF_FLAG_V6X_FP32_H32) != 0u) d6.flags |= MT_V6X_FLAG_FP32_H32;
    if ((d->flags & HF_FLAG_B_STATIC) != 0u)    d6.flags |= MT_V6X_FLAG_B_STATIC;
#ifdef HF_ON_QURT
    if ((d->flags & HF_FLAG_USE_DMA_B) != 0u) d6.flags |= MT_V6X_FLAG_HW_DMA_CHAIN;
#endif

    const uint32_t pflags = hf_v6x_get_plan_flags(d);
    if ((pflags & HF_V6X_PLAN_FORCE_VY_VTCM) != 0u) d6.flags |= MT_V6X_FLAG_FORCE_VY_VTCM;
    if ((pflags & HF_V6X_PLAN_NO_STAGGER) != 0u)    d6.flags |= MT_V6X_FLAG_NO_STAGGER;
    if ((pflags & HF_V6X_PLAN_FORCE_COOP) != 0u)    d6.flags |= MT_V6X_FLAG_COOP_SIM;
    if ((pflags & HF_V6X_PLAN_FORCE_4BANK) != 0u)   d6.flags |= MT_V6X_FLAG_FORCE_4BANK;
    if (dual) d6.flags |= MT_V6X_FLAG_DUAL_U8;
    d6.stream_tune   = (!a2_0x26 && d->va_lut == 0u) ? d->size_lut : 0u;
    d6.y_stage_bytes = (d->op_id == HF_OP_V6X_OUT_RES_FUSED || d->op_id == HF_OP_V6X_W2_POSTNORM_FUSED) ? d->size_b2 : 0u;
    d6.force_slots = hf_v6x_get_force_slots(d);
    d6.force_bn    = hf_v6x_get_force_bn(d);

    d6.a_ptr      = (const void *)(uintptr_t)d->va_a;
    d6.w0         = (const uint8_t *)(uintptr_t)d->va_b;
    d6.col_scale0 = (const float *)(uintptr_t)d->va_scale;
    d6.col_wsum0  = (d->va_wsum != 0u) ? (const int32_t *)(uintptr_t)d->va_wsum : NULL;
    d6.lut16      = (d->va_lut != 0u)  ? (const int8_t *)(uintptr_t)d->va_lut  : NULL;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    static uint8_t hf_v6x_a2_tmp_lut256[256] __attribute__((aligned(128)));
    if (a2_0x26) {
        d6.w0_size_bytes = d->size_b;
        if (d->va_lut == 0u) {
            d6.a2_lut256 = NULL;
        } else if (d->size_lut == 0u || d->size_lut >= 256u) {
            d6.a2_lut256 = (const uint8_t *)(uintptr_t)d->va_lut;
        } else if (d->size_lut == 16u || d->size_lut == 32u) {
            const uint8_t *raw_lut = (const uint8_t *)(uintptr_t)d->va_lut;
            memset(hf_v6x_a2_tmp_lut256, 0, sizeof(hf_v6x_a2_tmp_lut256));
            for (uint32_t i = 0u; i < 16u; ++i) {
                hf_v6x_a2_tmp_lut256[2u * i] = raw_lut[i];
                hf_v6x_a2_tmp_lut256[128u + 2u * i] = (d->size_lut == 32u)
                                                    ? raw_lut[16u + i]
                                                    : HF_HWDEC_CANONICAL_SCALELUT16[i];
            }
            d6.a2_lut256 = hf_v6x_a2_tmp_lut256;
        } else {
            return MT_V6X_RC_PASS;
        }
    }
#endif
    d6.inv_fold   = (((d->flags & HF_FLAG_HAS_FOLD) != 0u) && (d->va_fold != 0u))
                  ? (const float *)(uintptr_t)d->va_fold : NULL;
    d6.c_ptr      = (void *)(uintptr_t)d->va_c;

    const uint64_t aux0      = hf_desc_get_aux_va0(d);
    const uint64_t aux1      = hf_desc_get_aux_va1(d);
    const bool     a_is_f32  = ((d->flags & HF_FLAG_A_IS_F32) != 0u);
    const bool     x_is_bf16 = ((d->flags & HF_FLAG_V6X_X_IS_BF16) != 0u);
    const bool     pb_hot64  = ((d->flags & HF_FLAG_V6X_PROTOB_HOT64) != 0u);
    uint32_t route_id = HF_ROUTE_V6X_QKV_FUSED;
    uint32_t nw_ops   = 1u;

    switch (d->op_id) {
    case HF_OP_V6X_QKV_FUSED: {
        route_id = HF_ROUTE_V6X_QKV_FUSED;
        if (x_is_bf16 && !a_is_f32) d6.flags |= MT_V6X_FLAG_X_IS_BF16;
        if (aux0 != 0u) {
            d6.pro_mode   = a_is_f32 ? MT_V6X_PRO_FUSED_OP70_F32
                                     : (x_is_bf16 ? MT_V6X_PRO_FUSED_OP70_BF16 : MT_V6X_PRO_FUSED_OP70_F16);
            d6.op70_eff_w = (const float *)(uintptr_t)aux0;
            d6.op70_eps   = (d->reserved[6] != 0u) ? hf_v6x_u32_to_f32(d->reserved[6]) : 1e-5f;
        } else {
            d6.pro_mode   = a_is_f32 ? MT_V6X_PRO_RAW_F32
                                     : (x_is_bf16 ? MT_V6X_PRO_RAW_BF16 : MT_V6X_PRO_RAW_F16);
        }
        d6.epi_mode  = MT_V6X_EPI_QKV_NORM_ROPE_F16;
        d6.n_heads   = d->param[0];
        d6.head_dim  = d->param[1];
        d6.q_mul     = (d->param[2] != 0u) ? hf_v6x_u32_to_f32(d->param[2]) : 1.0f;
        d6.qk_eps    = (d->param[3] != 0u) ? hf_v6x_u32_to_f32(d->param[3]) : 1e-6f;
        d6.qn_w      = (const float *)(uintptr_t)d->va_scale2;
        d6.kn_w      = (const float *)(uintptr_t)d->va_scale3;
        d6.pe_cs     = (const float *)(uintptr_t)d->va_fold2;
        d6.k_out_f16      = (uint16_t *)(uintptr_t)d->va_b2;
        d6.v_out_f16      = (uint16_t *)(uintptr_t)d->va_b3;
        d6.qkv_m_stride   = (d->h_mid != 0u) ? d->h_mid : d->m;
        d6.qkv_row_offset = hf_desc_get_aux_sz1(d);
        break;
    }

    case HF_OP_V6X_OUT_RES_FUSED: {
        route_id = HF_ROUTE_V6X_OUT_RES_FUSED;
        d6.pro_mode   = a_is_f32 ? MT_V6X_PRO_RAW_F32 : MT_V6X_PRO_RAW_F16;
        const bool gate_only = ((d->flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u);
        const bool x_is_f32  = ((d->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
        if (x_is_f32)       d6.flags |= MT_V6X_FLAG_X_IS_F32;
        else if (x_is_bf16) d6.flags |= MT_V6X_FLAG_X_IS_BF16;
        d6.epi_mode   = gate_only ? MT_V6X_EPI_GATE_RES_F16 : MT_V6X_EPI_POSTNORM_RES_F16;
        d6.x_res_f16  = (const uint16_t *)(uintptr_t)d->va_b3;
        d6.x_res_f32  = (const float *)(uintptr_t)d->va_b3;
        d6.post_eff_w = (const float *)(uintptr_t)aux0;
        d6.post_eps   = (d->param[0] != 0u) ? hf_v6x_u32_to_f32(d->param[0]) : 1e-5f;
        d6.y_stage_f16 = (d->va_b2 != 0u) ? (uint16_t *)(uintptr_t)d->va_b2 : NULL;
        if (!gate_only && d6.y_stage_f16 == NULL) {
            d6.flags |= MT_V6X_FLAG_FORCE_VY_VTCM;
        }
        break;
    }

    case HF_OP_V6X_FFN_SWIGLU_FUSED: {
        route_id = HF_ROUTE_V6X_FFN_SWIGLU_FUSED;
        nw_ops   = 2u;
        if (x_is_bf16 && !a_is_f32) d6.flags |= MT_V6X_FLAG_X_IS_BF16;
        if (aux0 != 0u) {
            d6.pro_mode   = a_is_f32 ? MT_V6X_PRO_FUSED_OP70_F32
                                     : (x_is_bf16 ? MT_V6X_PRO_FUSED_OP70_BF16 : MT_V6X_PRO_FUSED_OP70_F16);
            d6.op70_eff_w = (const float *)(uintptr_t)aux0;
            d6.op70_eps   = (d->param[0] != 0u) ? hf_v6x_u32_to_f32(d->param[0]) : 1e-5f;
        } else {
            d6.pro_mode   = a_is_f32 ? MT_V6X_PRO_RAW_F32
                                     : (x_is_bf16 ? MT_V6X_PRO_RAW_BF16 : MT_V6X_PRO_RAW_F16);
        }
        const bool plain_f16 = ((d->flags & HF_FLAG_EXT_C_IS_F16) != 0u) &&
                               ((d->flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) == 0u);
        d6.epi_mode       = plain_f16 ? MT_V6X_EPI_FFN_SWIGLU_F16 : MT_V6X_EPI_FFN_SWIGLU_BF16ROT;
        d6.w1             = (const uint8_t *)(uintptr_t)d->va_b3;
        d6.col_scale1     = (const float *)(uintptr_t)d->va_scale3;
        d6.col_wsum1      = (d->va_b2 != 0u) ? (const int32_t *)(uintptr_t)d->va_b2 : NULL;
        d6.inv_fold_w2    = (d->va_fold2 != 0u) ? (const float *)(uintptr_t)d->va_fold2 : NULL;
        d6.out_row_minmax = (aux1 != 0u) ? (float *)(uintptr_t)aux1 : NULL;
        d6.ffn_legacy     = d->param[2] & 63u;
        if (pb_hot64 && d->va_scale2 != 0u) {
            d6.flags      |= MT_V6X_FLAG_PROTOB_HOT64;
            d6.hot_act_f32 = (float *)(uintptr_t)d->va_scale2;
            d6.k_hot       = (d->param[1] != 0u) ? d->param[1] : 64u;
        }
        break;
    }

    case HF_OP_V6X_W2_POSTNORM_FUSED: {
        route_id = HF_ROUTE_V6X_W2_POSTNORM_FUSED;
        if (a_is_f32) {
            d6.pro_mode = MT_V6X_PRO_RAW_F32;
        } else if ((d->flags & HF_FLAG_A_IS_F16_EXPLICIT) != 0u) {
            d6.pro_mode = MT_V6X_PRO_RAW_F16;
        } else {
            d6.pro_mode     = MT_V6X_PRO_BF16_ROT;
            d6.a_row_minmax = (aux1 != 0u) ? (const float *)(uintptr_t)aux1 : NULL;
        }
        const bool gate_only = ((d->flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u);
        const bool x_is_f32  = ((d->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
        if (x_is_f32)       d6.flags |= MT_V6X_FLAG_X_IS_F32;
        else if (x_is_bf16) d6.flags |= MT_V6X_FLAG_X_IS_BF16;
        d6.epi_mode    = gate_only ? MT_V6X_EPI_GATE_RES_F16 : MT_V6X_EPI_POSTNORM_RES_F16;
        d6.x_res_f16   = (const uint16_t *)(uintptr_t)d->va_b3;
        d6.x_res_f32   = (const float *)(uintptr_t)d->va_b3;
        d6.post_eff_w  = (const float *)(uintptr_t)aux0;
        d6.post_eps    = (d->param[0] != 0u) ? hf_v6x_u32_to_f32(d->param[0]) : 1e-5f;
        d6.y_stage_f16 = (d->va_b2 != 0u) ? (uint16_t *)(uintptr_t)d->va_b2 : NULL;
        if (pb_hot64 && d->va_scale2 != 0u && d->va_scale3 != 0u) {
            d6.flags      |= MT_V6X_FLAG_PROTOB_HOT64;
            d6.hot_act_f32 = (float *)(uintptr_t)d->va_scale2;
            d6.w_hot_fp16  = (const uint8_t *)(uintptr_t)d->va_scale3;
            d6.k_hot       = (d->param[1] != 0u) ? d->param[1] : 64u;
        }
        if (!gate_only && d6.y_stage_f16 == NULL) {
            d6.flags |= MT_V6X_FLAG_FORCE_VY_VTCM;
        }
        break;
    }

    default:
        return -202;
    }

    mt_v6x_stats_t vst;
    memset(&vst, 0, sizeof(vst));
    int rc = mt_v6x_run(&menv, &d6, &vst);
    if (st && rc != MT_V6X_RC_PASS) {
        st->route_taken = route_id;
        st->feat_used   = HF_FEAT_V6X_MEGATILE
                        | ((wfmt == MT_V6X_WFMT_A2_0X26)
                              ? (HF_FEAT_HWDEC_FP4_A1A2A3 | HF_FEAT_HMX_INT8)
                              : ((wfmt == MT_V6X_WFMT_NF4_VLUT32)
                                    ? (HF_FEAT_V6X_NF4_VLUT32 | HF_FEAT_HVX_VLUT32_1LVL | HF_FEAT_HMX_INT8)
                                    : ((wfmt == MT_V6X_WFMT_INT4_1X) ? HF_FEAT_HMX_INT4_1X : HF_FEAT_HMX_INT8)))
                        | (((d6.flags & MT_V6X_FLAG_USE_H32) != 0u) ? HF_FEAT_HVX_FWHT32_0Q : 0u)
                        | (((d6.flags & MT_V6X_FLAG_USE_SWAPACC) != 0u) ? HF_FEAT_HMX_SWAPACC : 0u)
                        | (((d6.flags & MT_V6X_FLAG_X_IS_F32) != 0u) ? HF_FEAT_V6X_F32_RES : 0u)
                        | (vst.use_2bank ? HF_FEAT_V6X_HMX_HW_BIAS : 0u);
        st->ops_done    = 2ULL * (uint64_t)d->m * (uint64_t)d->n * (uint64_t)d->k * (uint64_t)nw_ops;
        st->bytes_moved = vst.weight_ddr_bytes;
        st->extra[0]    = (vst.bm_rows & 0xFFFFu) | ((vst.bn_tiles & 0xFFFFu) << 16);
        st->extra[1]    = (vst.weight_passes & 0xFFFFu) | ((vst.n_waves & 0xFFFFu) << 16);
        st->extra[2]    = (vst.use_vy_vtcm ? 1u : 0u)
                        | ((vst.vc_depth & 0xFu) << 4)
                        | ((vst.vc_m & 0xFu) << 8)
                        | (vst.use_2bank ? (1u << 12) : 0u)
                        | (vst.f16_info << 16);
        st->extra[3]    = vst.vtcm_used_bytes;
#ifdef A2_PROF
        memcpy(st->extra, vst.prof_us, sizeof(vst.prof_us));
#endif
    }
    return rc;
}

#endif
