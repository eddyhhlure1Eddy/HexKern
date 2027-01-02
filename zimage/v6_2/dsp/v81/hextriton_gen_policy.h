#ifndef HEXTRITON_GEN_POLICY_H
#define HEXTRITON_GEN_POLICY_H

#include <stdint.h>
#include <stdbool.h>

#define HTR_META_MAGIC            0x31525448u
#define HTR2_META_SCHEMA_VER      2u
#define HTR_ABI_VERSION           0x00040001u
#define HTR_TARGET_ARCH           81u
#define HTR_BUILD_TAG             "htr2_v81_multiunit"
#define HTR_CONFIG_HASH_STR       "htr2_v81_osres0_nhvx8_ndma2_dma128k_u1u2u3u4u5u6_exp1_v20261230"

#define HTR2_CAP_U1_HMX_I8_2BANK          (1ULL << 32)
#define HTR2_CAP_U2_PROTO_B_5OP           (1ULL << 33)
#define HTR2_CAP_U3_VLUT4_2L_FREE128      (1ULL << 34)
#define HTR2_CAP_U4_HMX_INT4_2X           (1ULL << 35)
#define HTR2_CAP_U5_V79_BF16_VTCM_CASC    (1ULL << 36)
#define HTR2_CAP_U5_V81_FP8_VTCM_CASC     (1ULL << 37)
#define HTR2_CAP_U6_PARALLEL_POSTNORM     (1ULL << 38)
#define HTR2_CAP_U6_PAIRED_HOLD_KSPLIT2   (1ULL << 39)
#define HTR2_CAP_X16_COMPACT_SAFE         (1ULL << 40)
#define HTR2_CAP_V79_OS20_SAFE            (1ULL << 41)
#define HTR2_CAP_BATCH128                 (1ULL << 42)
#define HTR2_CAP_EXHAUSTIVE_DISPATCH      (1ULL << 43)

#define HTR_CAPABILITIES_MASK     (0x00000FFFULL \
                                 | HTR2_CAP_U1_HMX_I8_2BANK \
                                 | HTR2_CAP_U2_PROTO_B_5OP \
                                 | HTR2_CAP_U3_VLUT4_2L_FREE128 \
                                 | HTR2_CAP_U4_HMX_INT4_2X \
                                 | HTR2_CAP_U5_V79_BF16_VTCM_CASC \
                                 | HTR2_CAP_U5_V81_FP8_VTCM_CASC \
                                 | HTR2_CAP_U6_PARALLEL_POSTNORM \
                                 | HTR2_CAP_U6_PAIRED_HOLD_KSPLIT2 \
                                 | HTR2_CAP_X16_COMPACT_SAFE \
                                 | HTR2_CAP_BATCH128 \
                                 | HTR2_CAP_EXHAUSTIVE_DISPATCH)

#define HTR_MAX_HW_THREADS        12u
#define HTR_OS_RESERVE            0u
#define HTR_DISABLE_V81_INSNS     0u
#define HTR_NHVX                  8u
#define HTR_NDMA                  2u
#define HTR_DMA_CHUNK_KB          128u
#define HTR_DMA_CHUNK_BYTES       131072u
#define HTR_USE_V81_VCVT          1u
#define HTR_FORCE_BF16_OUT        0u
#define HTR_VTCM_BUDGET_KB        8176u

#ifndef HF_QURT_OS_RESERVE
#define HF_QURT_OS_RESERVE        0u
#endif
#ifndef HF_V81_MAX_DMA
#define HF_V81_MAX_DMA            2u
#endif

#define HTR_MID_MODE_FP32                 0u
#define HTR_MID_MODE_SCALED_FP16          1u
#define HTR_MID_MODE_BF16_ROT             2u
#define HTR_TILE_ORDER_ROW_MAJOR          0u
#define HTR_TILE_ORDER_TILE_FIRST_4CHUNK  1u

#define HTR_OP20_BM               28u
#define HTR_OP20_BN               8u
#define HTR_OP20_BK               32u
#define HTR_OP20_DB_A             0u
#define HTR_OP20_DB_B             1u
#define HTR_OP20_TILE_ORDER       1u
#define HTR_OP20_FORCE_BF16_OUT   0u

#define HTR_OP23_BM               28u
#define HTR_OP23_BN               8u
#define HTR_OP23_BK               32u
#define HTR_OP23_DB_A             0u
#define HTR_OP23_DB_B             1u
#define HTR_OP23_MID_MODE         1u
#define HTR_OP23_VMM_IN_VTCM      1u
#define HTR_OP23_TILE_ORDER       1u
#define HTR_OP23_FORCE_BF16_OUT   0u
#ifndef HF_F23_MIN_BN
#define HF_F23_MIN_BN             2u
#endif

#define HTR_ATTN_PREPACK_V        0u
#define HTR_META_FLAGS_PACKED     0x00000005u

#if HTR_OP20_FORCE_BF16_OUT
#define HTR_OP20_PACK_16B(v0, v1) hf_f32pair_to_seq_bf16_rne((v0), (v1))
#else
#define HTR_OP20_PACK_16B(v0, v1) hf_f32pair_to_seq_f16((v0), (v1))
#endif

#define HTR_PIPE3_STAGE_PROLOGUE(env_p, dma_fn, dma_arg, pack_fn, pack_arg) do { \
    if (HTR_OP23_DB_B && (env_p)->dma_start != NULL) {                           \
        (env_p)->dma_start((env_p), (dma_fn), (dma_arg));                        \
        (env_p)->run_hvx((env_p), (pack_fn), (pack_arg));                        \
        (env_p)->dma_wait((env_p));                                              \
    } else {                                                                     \
        (env_p)->run_hvx((env_p), (pack_fn), (pack_arg));                        \
    }                                                                            \
} while (0)

#define HTR_PIPE3_STAGE_STEADY(env_p, has_dma, dma_fn, dma_arg, hmx_fn, hmx_arg, hvx_fn, hvx_arg) do { \
    if ((has_dma) && (env_p)->dma_start != NULL) {                               \
        (env_p)->dma_start((env_p), (dma_fn), (dma_arg));                        \
    }                                                                            \
    (env_p)->hmx_start((env_p), (hmx_fn), (hmx_arg));                            \
    (env_p)->run_hvx((env_p), (hvx_fn), (hvx_arg));                              \
    (env_p)->hmx_wait((env_p));                                                  \
    if ((has_dma) && (env_p)->dma_wait != NULL) {                                \
        (env_p)->dma_wait((env_p));                                              \
    }                                                                            \
} while (0)

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t abi_ver;
    uint64_t capabilities_mask;
    uint64_t arch;
    uint32_t struct_size;
    uint32_t nhvx;
    uint32_t ndma;
    uint32_t os_reserve;
    uint32_t dma_chunk_kb;
    uint32_t op20_bm;
    uint32_t op20_bn;
    uint32_t op23_bm;
    uint32_t op23_bn;
    uint32_t bk;
    uint32_t db_a;
    uint32_t db_b;
    uint32_t mid_mode_id;
    uint32_t vmm_in_vtcm;
    uint32_t prepack_v;
    uint32_t flags_packed;
    char     tag[32];
    char     config_hash[65];
    uint8_t  pad[7];
} hf_htr_capabilities_t;

typedef struct {
    uint32_t hf_op_code;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t bm;
    uint32_t bn;
    uint32_t bk;
    uint32_t flags;
} htr_graph_policy_t;

#define HTR_GRAPH_FLAG_DB_A       (1u << 0)
#define HTR_GRAPH_FLAG_DB_B       (1u << 1)
#define HTR_GRAPH_FLAG_FORCE_BF16 (1u << 2)
#define HTR_GRAPH_FLAG_VMM_VTCM   (1u << 3)
#define HTR_GRAPH_FLAG_PREPACK_V  (1u << 4)
#define HTR_GRAPH_UNIT_SHIFT      5u

#define HTR_NUM_GRAPHS                          8u

#define HTR_G0_IMGGEN_OP20_W2_SAFE_FP16_V81_BM  13u
#define HTR_G0_IMGGEN_OP20_W2_SAFE_FP16_V81_BN  4u
#define HTR_G0_IMGGEN_OP20_W2_SAFE_FP16_V81_BF16 1u

#define HTR_G1_IMGGEN_OP20_W2_I8PC_V81_BM       13u
#define HTR_G1_IMGGEN_OP20_W2_I8PC_V81_BN       4u
#define HTR_G1_IMGGEN_OP20_W2_I8PC_V81_BF16     0u

#define HTR_G2_IMGGEN_OP23_FFN_V81_BM           13u
#define HTR_G2_IMGGEN_OP23_FFN_V81_BN           4u
#define HTR_G2_IMGGEN_OP23_FFN_V81_BF16         0u

#define HTR_G3_IMGGEN_OP23_FFN_INT4_2X_V81_BM   22u
#define HTR_G3_IMGGEN_OP23_FFN_INT4_2X_V81_BN   4u

#define HTR_G4_IMGGEN_OP90_QKV_2BANK_V81_BM     22u
#define HTR_G4_IMGGEN_OP90_QKV_2BANK_V81_BN     8u

#define HTR_G5_IMGGEN_OP91_OUT_2BANK_V81_BM     22u
#define HTR_G5_IMGGEN_OP91_OUT_2BANK_V81_BN     8u

#define HTR_G6_IMGGEN_OP92_FFN_2BANK_V81_BM     22u
#define HTR_G6_IMGGEN_OP92_FFN_2BANK_V81_BN     4u

#define HTR_G7_IMGGEN_OP93_W2_2BANK_V81_BM      11u
#define HTR_G7_IMGGEN_OP93_W2_2BANK_V81_BN      2u

#if defined(__cplusplus)
static_assert(sizeof(hf_htr_capabilities_t) == 192u, "hf_htr_capabilities_t must be 192 bytes");
static_assert(HTR_DMA_CHUNK_KB == 128u && HTR_DMA_CHUNK_BYTES == 131072u, "V81 DMA chunk must be 128KB");
static_assert(HTR_OS_RESERVE == 0u && HTR_NHVX == 8u && HTR_NDMA == 2u, "V81 hardware thread contract");
static_assert((HTR_NHVX + 1u + HTR_NDMA + 1u + HTR_OS_RESERVE) <= HTR_MAX_HW_THREADS,
              "V81 active worker count must stay <= 12 (0 QuRT semaphore contention in OP 23!)");
static_assert(HF_V81_MAX_DMA <= 2u, "HF_V81_MAX_DMA must stay <= 2 to guarantee threads <= 12");
static_assert(HTR_G0_IMGGEN_OP20_W2_SAFE_FP16_V81_BM <= HTR_OP20_BM &&
              HTR_G0_IMGGEN_OP20_W2_SAFE_FP16_V81_BN <= HTR_OP20_BN, "G0 must fit OP20 ceiling");
static_assert(HTR_G2_IMGGEN_OP23_FFN_V81_BM <= HTR_OP23_BM &&
              HTR_G2_IMGGEN_OP23_FFN_V81_BN <= HTR_OP23_BN, "G2 must fit OP23 ceiling");
#else
_Static_assert(sizeof(hf_htr_capabilities_t) == 192u, "hf_htr_capabilities_t must be 192 bytes");
_Static_assert(HTR_DMA_CHUNK_KB == 128u && HTR_DMA_CHUNK_BYTES == 131072u, "V81 DMA chunk must be 128KB");
_Static_assert(HTR_OS_RESERVE == 0u && HTR_NHVX == 8u && HTR_NDMA == 2u, "V81 hardware thread contract");
_Static_assert((HTR_NHVX + 1u + HTR_NDMA + 1u + HTR_OS_RESERVE) <= HTR_MAX_HW_THREADS,
               "V81 active worker count must stay <= 12 (0 QuRT semaphore contention in OP 23!)");
_Static_assert(HF_V81_MAX_DMA <= 2u, "HF_V81_MAX_DMA must stay <= 2 to guarantee threads <= 12");
_Static_assert(HTR_G0_IMGGEN_OP20_W2_SAFE_FP16_V81_BM <= HTR_OP20_BM &&
               HTR_G0_IMGGEN_OP20_W2_SAFE_FP16_V81_BN <= HTR_OP20_BN, "G0 must fit OP20 ceiling");
_Static_assert(HTR_G2_IMGGEN_OP23_FFN_V81_BM <= HTR_OP23_BM &&
               HTR_G2_IMGGEN_OP23_FFN_V81_BN <= HTR_OP23_BN, "G2 must fit OP23 ceiling");
#endif

#ifdef __cplusplus
extern "C" {
#endif

extern const hf_htr_capabilities_t hf_htr_metadata;
int hf_htr_get_capabilities(hf_htr_capabilities_t *out);
const char *hf_htr_get_config_hash(void);
uint32_t hf_htr_get_graph_count(void);
const htr_graph_policy_t *hf_htr_get_graph_table(void);

#ifdef __cplusplus
}
#endif

#endif
