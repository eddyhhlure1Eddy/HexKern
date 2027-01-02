#ifndef HF_HETERO_ABI_H
#define HF_HETERO_ABI_H

#include <stdint.h>

#define HF_ABI_MAGIC               0x34464855u
#define HF_ABI_VERSION             0x00040001u

typedef enum {
    HF_TARGET_AUTO          = 0u,
    HF_TARGET_HEXAGON_V79   = 79u,
    HF_TARGET_HEXAGON_V81   = 81u,
    HF_TARGET_HEXAGON_V83   = 83u,
    HF_TARGET_HEXAGON_V85   = 85u,
    HF_TARGET_ARM_SME1      = 101u,
    HF_TARGET_ADRENO_GPU    = 201u,
} hf_target_arch_t;

#define HF_FEAT_HMX_FP16           (1u << 0)
#define HF_FEAT_HMX_INT8           (1u << 1)
#define HF_FEAT_HMX_INT4_1X        (1u << 2)
#define HF_FEAT_HMX_INT4_2X        (1u << 3)
#define HF_FEAT_HMX_FP8_IN         (1u << 4)
#define HF_FEAT_HMX_FP8_OUT_V81    (1u << 5)
#define HF_FEAT_HVX_VLUT32_1LVL    (1u << 6)
#define HF_FEAT_HVX_VLUT32_2LVL    (1u << 7)
#define HF_FEAT_HVX_FWHT32_0Q      (1u << 8)
#define HF_FEAT_HVX_V81_F8_ENC     (1u << 9)
#define HF_FEAT_HMX_SWAPACC        (1u << 10)
#define HF_FEAT_DMA_ASYNC_DB       (1u << 11)
#define HF_FEAT_ADRENO_GPU_SLOT    (1u << 12)

typedef enum {
    HF_FMT_FP32              = 0u,
    HF_FMT_SAFE_FP16         = 1u,
    HF_FMT_FP8_E4M3_HMX      = 2u,
    HF_FMT_INT8_HMX          = 3u,
    HF_FMT_INT4_1X_HMX       = 4u,
    HF_FMT_VLUT4_SINGLE      = 5u,
    HF_FMT_NF4_VLUT32        = 5u,
    HF_FMT_VLUT4_TWO_LEVEL   = 6u,
    HF_FMT_INT4_2X_HMX       = 7u,
    HF_FMT_MULSCALE_M8       = 8u,
    HF_FMT_DUAL4_N2X         = 9u,
    HF_FMT_RESERVED_EXT      = 255u,
} hf_tensor_fmt_t;

#define HF_ROT_NONE                0u
#define HF_ROT_FWHT32              1u

#define HF_ACT_U8_SINGLE           0u
#define HF_ACT_U8_DUAL_RES         1u
#define HF_ACT_FP8_DIRECT          2u
#define HF_ACT_FP16_SAFE           3u

#define HF_OP_NOP                  0u
#define HF_OP_GEMM_HETERO          20u
#define HF_OP_FFN_FP8_CASCADE      21u
#define HF_OP_SWIGLU_F32           22u
#define HF_OP_FFN_GATE_UP_FUSED    23u
#define HF_OP_TE_RES_RMSNORM_F32   24u

#define HF_FLAG_A_IS_F32           (1u << 0)
#define HF_FLAG_C_IS_F32           (1u << 1)
#define HF_FLAG_USE_DMA_B          (1u << 2)
#define HF_FLAG_B_STATIC           (1u << 3)
#define HF_FLAG_HAS_FOLD           (1u << 4)
#define HF_FLAG_USE_SWAPACC        (1u << 5)
#define HF_FLAG_A_PREROTATED       (1u << 6)
#define HF_FLAG_FFN_FORCE_F16_MID  (1u << 7)
#define HF_FLAG_TWO_LVL_64         (1u << 8)
#define HF_FLAG_FFN_HAS_FOLD2      (1u << 9)
#define HF_FLAG_A_IS_BF16_ROT      (1u << 10)
#define HF_FLAG_A_IS_SCALED_FP16   (1u << 11)
#define HF_FLAG_A_IS_F16_EXPLICIT  (1u << 12)

#define HF_V8B_F_I8_PV             (1u << 0)
#define HF_V8B_F_NO_ZERO_SKIP      (1u << 1)
#define HF_V8B_F_NKC64             (1u << 2)
#define HF_V8B_F_KLADDER_SQRT2     (1u << 3)
#define HF_V8B_F_H128              (1u << 4)
#define HF_V8B_F_NO_L2FETCH        (1u << 5)
#define HF_V8B_F_THR_12OCT         (1u << 6)
#define HF_V8B_F_PREPACKED_V       (1u << 7)
#define HF_V8B_F_FORCE_FP16_PV     (1u << 8)
#define HF_V8B_F_FORCE_4BANK_PV    (1u << 9)
#define HF_V8B_F_ENABLE            (1u << 13)
#define HF_V8B_F_FORCE_V8          (1u << 14)
#define HF_V8B_F_FORCE_V7          (1u << 15)
#define HF_V8B_F_PROF              (1u << 31)
#define HF_V8B_FLAGS_RESERVED_MASK 0x7FFF1C00u

#define HF_ROUTE_SAFE_FP16            1u
#define HF_ROUTE_SAFE_FP16_SWAP       2u
#define HF_ROUTE_HMX_INT8             3u
#define HF_ROUTE_HMX_INT8_SWAP        4u
#define HF_ROUTE_HMX_DUAL_ACT         5u
#define HF_ROUTE_HMX_INT4_1X          6u
#define HF_ROUTE_VLUT4_SINGLE         7u
#define HF_ROUTE_VLUT4_TWO_LEVEL      8u
#define HF_ROUTE_HMX_INT4_2X          9u
#define HF_ROUTE_V81_FFN_FP8_DIRECT   10u
#define HF_ROUTE_V79_FFN_FP8_BRIDGE   11u
#define HF_ROUTE_HVX_SWIGLU_F32       12u
#define HF_ROUTE_V81_FFN_F16MID_AB    13u
#define HF_ROUTE_FFN_GATE_UP_FUSED    14u
#define HF_ROUTE_MULSCALE_M8          15u
#define HF_ROUTE_DUAL4_N2X            16u
#define HF_ROUTE_TE_RES_RMSNORM_F32   17u

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t target_arch;
    uint32_t hvx_arch;
    uint32_t hmx_arch;
    uint32_t feat_mask;
    uint32_t n_hw_threads;
    uint32_t n_hvx_units;
    uint32_t n_dma_workers;
    uint32_t vtcm_total_kb;
    uint32_t vtcm_acq_kb;
    uint32_t dsp_mhz_x10;
    uint32_t hmx_mhz_x10;
    uint32_t power_rc_mask;
    uint32_t gpu_slot_id;
    uint32_t reserved[5];
} hf_arch_profile_t;

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t op_id;
    uint32_t flags;
    uint32_t weight_fmt;
    uint32_t rot_mode;
    uint32_t act_mode;
    uint32_t target_hint;

    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t h_mid;
    uint32_t group_size;
    uint32_t iters;

    uint64_t va_a;
    uint64_t va_b;
    uint64_t va_c;
    uint64_t va_scale;
    uint64_t va_wsum;
    uint64_t va_lut;
    uint64_t va_fold;
    uint64_t va_b2;
    uint64_t va_scale2;
    uint64_t va_b3;
    uint64_t va_scale3;
    uint64_t va_fold2;

    uint32_t size_a;
    uint32_t size_b;
    uint32_t size_c;
    uint32_t size_scale;
    uint32_t size_wsum;
    uint32_t size_lut;
    uint32_t size_fold;
    uint32_t size_b2;
    uint32_t size_scale2;
    uint32_t size_b3;
    uint32_t size_scale3;
    uint32_t size_fold2;

    uint32_t param[4];
    uint32_t reserved[8];
} hf_op_desc_t;

typedef struct __attribute__((packed, aligned(8))) {
    int32_t  rc;
    uint32_t arch_used;
    uint32_t route_taken;
    uint32_t feat_used;
    uint64_t us_elapsed;
    uint64_t pcycles;
    uint64_t ops_done;
    uint64_t bytes_moved;
    uint32_t dsp_mhz_x10;
    uint32_t hmx_mhz_x10;
    uint32_t extra[4];
} hf_op_stats_t;

#endif
