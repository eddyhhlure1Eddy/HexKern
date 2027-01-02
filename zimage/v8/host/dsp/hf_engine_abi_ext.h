#ifndef HF_ENGINE_ABI_EXT_H
#define HF_ENGINE_ABI_EXT_H

#include "hf_hetero_abi.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
static_assert(sizeof(hf_arch_profile_t) == 80u, "hf_arch_profile_t must remain 80 bytes");
static_assert(sizeof(hf_op_desc_t) == 248u, "hf_op_desc_t must remain 248 bytes (exact packed layout of ACP-1 v4.1)");
#else
_Static_assert(sizeof(hf_arch_profile_t) == 80u, "hf_arch_profile_t must remain 80 bytes");
_Static_assert(sizeof(hf_op_desc_t) == 248u, "hf_op_desc_t must remain 248 bytes (exact packed layout of ACP-1 v4.1)");
#endif

#ifndef HF_MAX_BATCH_OPS
#define HF_MAX_BATCH_OPS            128u
#endif

#define HF_OP_ATTN_V6_LOSSLESS      64u
#define HF_OP_ATTN_FP16_EXACT       65u
#define HF_OP_VAE_CONV2D_W8A8       66u
#define HF_OP_VAE_CONV2D_FP16       67u
#define HF_OP_ELEM_GROUPNORM_SILU   68u
#define HF_OP_ELEM_NCHW_TRANSPOSE   69u
#define HF_OP_DIT_RMSNORM_MOD       70u
#define HF_OP_DIT_QKV_NORM_ROPE_F16 71u
#define HF_OP_DIT_POSTNORM_RES_ADD  72u
#define HF_OP_ATTN_V7_LOSSLESS      81u

#define HF_ROUTE_ATTN_V6_DSP        64u
#define HF_ROUTE_ATTN_FP16_DSP      65u
#define HF_ROUTE_VAE_DSP            66u
#define HF_ROUTE_ADRENO_GPU_ASYNC   67u
#define HF_ROUTE_HOST_REF_FP32      68u
#define HF_ROUTE_DIT_ELEM_HVX       70u
#define HF_ROUTE_VAE_W8A8_HMX       76u
#define HF_ROUTE_ATTN_V7_DSP        81u

#define HF_FLAG_EXT_RESIDUAL_ADD    (1u << 16)
#define HF_FLAG_EXT_ACT_SILU        (1u << 17)
#define HF_FLAG_EXT_SKIP_CACHE_IO   (1u << 18)
#define HF_FLAG_EXT_GPU_PREFER      (1u << 19)
#define HF_FLAG_EXT_GN_STATS_ONLY   (1u << 20)
#define HF_FLAG_EXT_GN_USE_STATS    (1u << 21)
#define HF_FLAG_EXT_ATTN_EXACT_TXT  (1u << 22)
#define HF_FLAG_EXT_A_ON_DSP        (1u << 23)
#define HF_FLAG_EXT_C_ON_DSP        (1u << 24)
#define HF_FLAG_EXT_FUSE_NEXT_NORM   (1u << 25)
#define HF_FLAG_EXT_ATTN_PREPACKED_V    (1u << 26)
#define HF_FLAG_EXT_ATTN_FORCE_V6       (1u << 27)
#define HF_FLAG_EXT_F23_OUT_BF16_ROT    (1u << 28)
#define HF_FLAG_EXT_F23_OUT_SCALED_FP16 (1u << 29)
#define HF_FLAG_EXT_F23_SHARED_ACT      (1u << 30)
#define HF_FLAG_EXT_C_IS_F16            (1u << 31)
#ifndef HF_FLAG_EXT_QKV_BF16
#define HF_FLAG_EXT_QKV_BF16            (1u << 13)
#endif

#ifndef HF_FLAG_EXT_VAE_OUT_U8
#define HF_FLAG_EXT_VAE_OUT_U8          (1u << 14)
#endif
#ifndef HF_FLAG_EXT_VAE_U8_HWC
#define HF_FLAG_EXT_VAE_U8_HWC          (1u << 15)
#endif
#ifndef HF_FEAT2_VAE_HTP_W8A8_U8
#define HF_FEAT2_VAE_HTP_W8A8_U8        (1u << 2)
#endif
#define HF_VAE_PACK_ROWS(hi16, lo16)            ((((uint32_t)(hi16) & 0xFFFFu) << 16) | ((uint32_t)(lo16) & 0xFFFFu))
#define HF_VAE_PACK_SRC_ROWS(hin_full, keep_y0) HF_VAE_PACK_ROWS((hin_full), (keep_y0))
#define HF_VAE_PACK_CORE_ROWS(core_y0, core_y1) HF_VAE_PACK_ROWS((core_y0), (core_y1))

#ifndef HF_FLAG_EXT_SPARSE_NORM
#define HF_FLAG_EXT_SPARSE_NORM         (1u << 20)
#endif
#ifndef HF_FLAG_EXT_OUTLIER_BYPASS
#define HF_FLAG_EXT_OUTLIER_BYPASS      (1u << 21)
#endif
#ifndef HF_FEAT_V6X_NF4_VLUT32
#define HF_FEAT_V6X_NF4_VLUT32          (1u << 18)
#endif
#ifndef HF_FEAT_SPARSE_NORM_HVX
#define HF_FEAT_SPARSE_NORM_HVX         (1u << 19)
#endif
#define HF_SPARSE_NORM_MAGIC            0x33354853u
#define HF_SPARSE_NORM_PACK_PARAM3(mode, topk_or_q) \
    ((((uint32_t)(mode)) & 0xFFFFu) | ((((uint32_t)(topk_or_q)) & 0xFFFFu) << 16))

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t topk_channels;
    float    outlier_thresh;
    float    rms_eps;
    uint32_t flags;
    uint32_t reserved[9];
} hf_sparse_norm_meta_hdr_t;
#if defined(__cplusplus)
static_assert(sizeof(hf_sparse_norm_meta_hdr_t) == 64u, "hf_sparse_norm_meta_hdr_t must remain 64 bytes");
#else
_Static_assert(sizeof(hf_sparse_norm_meta_hdr_t) == 64u, "hf_sparse_norm_meta_hdr_t must remain 64 bytes");
#endif

static inline void hf_desc_set_aux_va0(hf_op_desc_t *d, uint64_t va, uint32_t sz) {
    d->reserved[0] = (uint32_t)(va & 0xFFFFFFFFULL);
    d->reserved[1] = (uint32_t)(va >> 32);
    d->reserved[4] = sz;
}
static inline uint64_t hf_desc_get_aux_va0(const hf_op_desc_t *d) {
    return ((uint64_t)d->reserved[1] << 32) | (uint64_t)d->reserved[0];
}
static inline uint32_t hf_desc_get_aux_sz0(const hf_op_desc_t *d) {
    return d->reserved[4];
}
static inline void hf_desc_set_aux_va1(hf_op_desc_t *d, uint64_t va, uint32_t sz) {
    d->reserved[2] = (uint32_t)(va & 0xFFFFFFFFULL);
    d->reserved[3] = (uint32_t)(va >> 32);
    d->reserved[5] = sz;
}
static inline uint64_t hf_desc_get_aux_va1(const hf_op_desc_t *d) {
    return ((uint64_t)d->reserved[3] << 32) | (uint64_t)d->reserved[2];
}
static inline uint32_t hf_desc_get_aux_sz1(const hf_op_desc_t *d) {
    return d->reserved[5];
}

#define HF_ATTN_EXACT_TXT_NONE      0xFFFFu
#define HF_ATTN_PACK_PARAM2(o_row, exact_txt) \
    ((((uint32_t)(o_row)) & 0xFFFFu) | ((((uint32_t)(exact_txt)) & 0xFFFFu) << 16))

typedef enum {
    HF_POLICY_FP32_EXACT       = 0u,
    HF_POLICY_SAFE_FP16        = 1u,
    HF_POLICY_KH32_I8PC_FOLD   = 2u,
    HF_POLICY_KH32_W8A8X2      = 3u,
    HF_POLICY_VLUT4_2L_G16     = 4u,
    HF_POLICY_HMX_INT4_2X      = 5u,
    HF_POLICY_FFN_FP8_CASCADE  = 6u,
    HF_POLICY_VLUT4_SINGLE     = 7u,
    HF_POLICY_NF4_VLUT32       = 7u,
    HF_POLICY_KH32_Q4X2_PC     = 8u,
    HF_POLICY_MULSCALE_M8_G32  = 9u,
} hf_policy_fmt_t;

static inline void hf_policy_to_op_fields(
    hf_policy_fmt_t pol,
    uint32_t *out_op_id,
    uint32_t *out_weight_fmt,
    uint32_t *out_rot_mode,
    uint32_t *out_act_mode,
    uint32_t *out_flags,
    uint32_t *out_group_size
) {
    *out_op_id      = HF_OP_GEMM_HETERO;
    *out_weight_fmt = HF_FMT_FP32;
    *out_rot_mode   = HF_ROT_NONE;
    *out_act_mode   = HF_ACT_U8_SINGLE;
    *out_flags      = 0u;
    *out_group_size = 0u;

    switch (pol) {
        case HF_POLICY_SAFE_FP16:
            *out_weight_fmt = HF_FMT_SAFE_FP16;
            *out_act_mode   = HF_ACT_FP16_SAFE;
            break;
        case HF_POLICY_KH32_I8PC_FOLD:
            *out_weight_fmt = HF_FMT_INT8_HMX;
            *out_rot_mode   = HF_ROT_FWHT32;
            *out_act_mode   = HF_ACT_U8_SINGLE;
            *out_flags      = HF_FLAG_HAS_FOLD;
            break;
        case HF_POLICY_KH32_W8A8X2:
            *out_weight_fmt = HF_FMT_INT8_HMX;
            *out_rot_mode   = HF_ROT_FWHT32;
            *out_act_mode   = HF_ACT_U8_DUAL_RES;
            *out_flags      = HF_FLAG_HAS_FOLD;
            break;
        case HF_POLICY_VLUT4_2L_G16:
            *out_weight_fmt = HF_FMT_VLUT4_TWO_LEVEL;
            *out_rot_mode   = HF_ROT_FWHT32;
            *out_act_mode   = HF_ACT_U8_SINGLE;
            *out_flags      = HF_FLAG_HAS_FOLD;
            *out_group_size = 16u;
            break;
        case HF_POLICY_HMX_INT4_2X:
            *out_weight_fmt = HF_FMT_INT4_2X_HMX;
            *out_rot_mode   = HF_ROT_FWHT32;
            *out_act_mode   = HF_ACT_U8_SINGLE;
            *out_flags      = HF_FLAG_HAS_FOLD;
            break;
        case HF_POLICY_FFN_FP8_CASCADE:
            *out_op_id      = HF_OP_FFN_FP8_CASCADE;
            *out_weight_fmt = HF_FMT_FP8_E4M3_HMX;
            *out_rot_mode   = HF_ROT_NONE;
            *out_act_mode   = HF_ACT_FP8_DIRECT;
            break;
        case HF_POLICY_VLUT4_SINGLE:
            *out_weight_fmt = HF_FMT_VLUT4_SINGLE;
            *out_rot_mode   = HF_ROT_FWHT32;
            *out_act_mode   = HF_ACT_U8_SINGLE;
            *out_flags      = HF_FLAG_HAS_FOLD;
            break;
        case HF_POLICY_KH32_Q4X2_PC:
            *out_weight_fmt = HF_FMT_INT4_1X_HMX;
            *out_rot_mode   = HF_ROT_FWHT32;
            *out_act_mode   = HF_ACT_U8_SINGLE;
            *out_flags      = HF_FLAG_HAS_FOLD;
            break;
        case HF_POLICY_MULSCALE_M8_G32:
            *out_weight_fmt = HF_FMT_MULSCALE_M8;
            *out_rot_mode   = HF_ROT_FWHT32;
            *out_act_mode   = HF_ACT_U8_SINGLE;
            *out_flags      = HF_FLAG_HAS_FOLD;
            *out_group_size = 32u;
            break;
        case HF_POLICY_FP32_EXACT:
        default:
            *out_weight_fmt = HF_FMT_FP32;
            *out_act_mode   = HF_ACT_FP16_SAFE;
            break;
    }
}

static inline const char *hf_policy_name(hf_policy_fmt_t pol) {
    switch (pol) {
        case HF_POLICY_FP32_EXACT:      return "FP32_EXACT";
        case HF_POLICY_SAFE_FP16:       return "SAFE_FP16";
        case HF_POLICY_KH32_I8PC_FOLD:  return "KH32_I8PC_FOLD";
        case HF_POLICY_KH32_W8A8X2:     return "KH32_W8A8X2";
        case HF_POLICY_VLUT4_2L_G16:    return "VLUT4_2L_G16";
        case HF_POLICY_HMX_INT4_2X:     return "HMX_INT4_2X";
        case HF_POLICY_FFN_FP8_CASCADE: return "FFN_FP8_CASCADE";
        case HF_POLICY_VLUT4_SINGLE:    return "VLUT4_SINGLE";
        case HF_POLICY_KH32_Q4X2_PC:    return "KH32_Q4X2_PC";
        case HF_POLICY_MULSCALE_M8_G32: return "MULSCALE_M8_G32";
        default:                        return "UNKNOWN";
    }
}

typedef enum {
    HF_GPU_TASK_NONE       = 0u,
    HF_GPU_TASK_VAE_STRIP  = 1u,
    HF_GPU_TASK_ATTN_FP16  = 2u,
    HF_GPU_TASK_GEMM_FP16  = 3u,
} hf_gpu_task_kind_t;

typedef struct {
    uint32_t kind;
    uint32_t priority;
    int32_t  in_dmabuf_fd;
    int32_t  out_dmabuf_fd;
    uint64_t in_offset;
    uint64_t out_offset;
    uint64_t in_bytes;
    uint64_t out_bytes;
    uint32_t dims[4];
    uint64_t fence_id;
} hf_gpu_offload_req_t;

#ifdef __cplusplus
}
#endif

#endif
