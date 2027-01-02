#ifndef HF_EXT_PLUGIN_ABI_H
#define HF_EXT_PLUGIN_ABI_H

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_v6x_abi_ext.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef HF_FEAT_HTR2_DISPATCH
#define HF_FEAT_HTR2_DISPATCH           (1u << 22)
#endif
#ifndef HF_FEAT_HTR2_PROTO_B_5OP
#define HF_FEAT_HTR2_PROTO_B_5OP        (1u << 23)
#endif
#ifndef HF_FEAT_HTR2_VLUT4_2L_V6X
#define HF_FEAT_HTR2_VLUT4_2L_V6X       (1u << 24)
#endif
#ifndef HF_FEAT_HTR2_INT4_2X_V6X
#define HF_FEAT_HTR2_INT4_2X_V6X        (1u << 25)
#endif
#ifndef HF_FEAT_HTR2_VTCM_FFN_CASC
#define HF_FEAT_HTR2_VTCM_FFN_CASC      (1u << 26)
#endif

#ifndef HF_FEAT_NF4_2L_KH32
#define HF_FEAT_NF4_2L_KH32             (1u << 27)
#endif
#ifndef HF_FEAT_NF4_2L_PROTOB
#define HF_FEAT_NF4_2L_PROTOB           (1u << 28)
#endif
#ifndef HF_FEAT_NF4_2L_KV
#define HF_FEAT_NF4_2L_KV               (1u << 29)
#endif
#ifndef HF_FEAT_HWDEC_FP4_A1A2A3
#define HF_FEAT_HWDEC_FP4_A1A2A3        (1u << 30)
#endif
#ifndef HF_FEAT_ATTN_V9_SPARSE
#define HF_FEAT_ATTN_V9_SPARSE          (1u << 31)
#endif

#define HF_FEAT_MASK_MAINLINE_LEGACY    0x003FFFFFu
#define HF_FEAT_MASK_HTR2_ALL           (HF_FEAT_HTR2_DISPATCH | HF_FEAT_HTR2_PROTO_B_5OP | \
                                         HF_FEAT_HTR2_VLUT4_2L_V6X | HF_FEAT_HTR2_INT4_2X_V6X | \
                                         HF_FEAT_HTR2_VTCM_FFN_CASC)
#define HF_FEAT_MASK_FP4_HWDEC_ALL      (HF_FEAT_NF4_2L_KH32 | HF_FEAT_NF4_2L_PROTOB | \
                                         HF_FEAT_NF4_2L_KV | HF_FEAT_HWDEC_FP4_A1A2A3 | \
                                         HF_FEAT_ATTN_V9_SPARSE)

#ifndef HF_FMT_NF4_VLUT32_EXT
#define HF_FMT_NF4_VLUT32_EXT           0x15u
#endif
#ifndef HF_FMT_NF4_VLUT32_CANON
#define HF_FMT_NF4_VLUT32_CANON         HF_FMT_NF4_VLUT32_EXT
#endif
#ifndef HF_FMT_NF4_2L_KH32
#define HF_FMT_NF4_2L_KH32              0x19u
#endif
#ifndef HF_FMT_NF4_2L_PROTOB
#define HF_FMT_NF4_2L_PROTOB            0x1Au
#endif
#ifndef HF_FMT_NF4_2L_KV
#define HF_FMT_NF4_2L_KV                0x1Bu
#endif

#ifndef HF_FMT_HWDEC_FREE128_G32
#define HF_FMT_HWDEC_FREE128_G32        0x21u
#endif
#ifndef HF_FMT_HWDEC_FREE128_G16
#define HF_FMT_HWDEC_FREE128_G16        0x22u
#endif
#ifndef HF_FMT_HWDEC_FREE128_G8
#define HF_FMT_HWDEC_FREE128_G8         0x23u
#endif
#ifndef HF_FMT_HWDEC_MULSCALE8_G32
#define HF_FMT_HWDEC_MULSCALE8_G32      0x24u
#endif
#ifndef HF_FMT_HWDEC_MULSCALE8_G16
#define HF_FMT_HWDEC_MULSCALE8_G16      0x25u
#endif
#ifndef HF_FMT_HWDEC_MULSCALE4_G8
#define HF_FMT_HWDEC_MULSCALE4_G8       0x26u
#endif
#ifndef HF_FMT_HWDEC_WEIGHTN_1X_2L
#define HF_FMT_HWDEC_WEIGHTN_1X_2L      0x27u
#endif
#ifndef HF_FMT_HWDEC_WEIGHTN_2X_2L
#define HF_FMT_HWDEC_WEIGHTN_2X_2L      0x28u
#endif
#ifndef HF_FMT_HWDEC_DUALU8_CVT2X1
#define HF_FMT_HWDEC_DUALU8_CVT2X1      0x29u
#endif

#ifndef HF_NF4_1L_TILE_BYTES
#define HF_NF4_1L_TILE_BYTES            512u
#define HF_NF4_2L_TILE_BYTES            544u
#define HF_NF4_2L_GROUP4_NIB_BYTES      2048u
#define HF_NF4_2L_GROUP4_SF_BYTES       128u
#define HF_NF4_2L_GROUP4_BYTES          2176u
#define HF_NF4_2L_GROUP4_HMX_BYTES      4096u
#define HF_NF4_2L_GROUP4_INPLACE_OFF    1920u
#define HF_NF4_2L_FINE_GROUP_K          16u
#define HF_NF4_2L_NUM_SUBSCALES         8u
#define HF_NF4_2L_LUT_ENTRIES           128u
#endif

#ifndef HF_NF4_PROTOB_MAGIC
#define HF_NF4_PROTOB_MAGIC             0x3242504Eu
#define HF_NF4_PROTOB_VERSION           1u
#define HF_NF4_PROTOB_F_ZERO_BASE       (1u << 0)
#define HF_NF4_PROTOB_F_HMX_WEIGHT_HF   (1u << 1)
#define HF_NF4_PROTOB_F_HAS_COL_SCALE   (1u << 2)
#endif

#ifndef HF_NF4_KV_MAGIC
#define HF_NF4_KV_MAGIC                 0x32564B4Eu
#define HF_NF4_KV_VERSION               1u
#define HF_NF4_KV_F_SCALE_F16           (1u << 0)
#define HF_NF4_KV_F_HEAD_MAJOR          (1u << 1)
#endif

#ifndef HF_OP_ATTN_V9_SPARSE
#define HF_OP_ATTN_V9_SPARSE            89u
#endif
#ifndef HF_ROUTE_ATTN_V9_SPARSE
#define HF_ROUTE_ATTN_V9_SPARSE         89u
#endif
#ifndef HF_OP_ATTN_V7_LOSSLESS_V9_ROUTE
#define HF_OP_ATTN_V7_LOSSLESS_V9_ROUTE 82u
#endif

#ifndef HF_V9S_F_I8_PV
#define HF_V9S_F_I8_PV                  (1u << 0)
#endif
#ifndef HF_V9S_F_4B_PV
#define HF_V9S_F_4B_PV                  (1u << 1)
#endif
#ifndef HF_V9S_F_SPARSE_E2E
#define HF_V9S_F_SPARSE_E2E             (1u << 16)
#endif
#ifndef HF_V9S_F_KV_NF4
#define HF_V9S_F_KV_NF4                 (1u << 17)
#endif
#ifndef HF_V9S_MODE_SHIFT
#define HF_V9S_MODE_SHIFT               18u
#endif
#ifndef HF_V9S_MODE_MASK
#define HF_V9S_MODE_MASK                (3u << 18)
#endif
#ifndef HF_V9S_MODE_AUTO
#define HF_V9S_MODE_AUTO                0u
#define HF_V9S_MODE_STEP0_LOSSLESS_55DB 1u
#define HF_V9S_MODE_BALANCED_72PCT      2u
#define HF_V9S_MODE_TURBO_82PCT         3u
#endif

#ifndef HF_V9S_PROF_T_DEFINED
#define HF_V9S_PROF_T_DEFINED 1
typedef struct {
    union { uint64_t total_cyc;        uint64_t total_cy; };
    union { uint64_t loop_cyc;         uint64_t mode_used; };
    uint64_t coarse_oracle_cy;
    uint64_t qk_hmx_cy;
    uint64_t softmax_hvx_cy;
    uint64_t pv_hmx_cy;
    union { uint64_t hvx_wall_cyc;     uint64_t flags_used; };
    uint64_t redo_heads;
    uint64_t qk_total_tiles;
    uint64_t qk_kept_tiles;
    uint64_t qk_skipped_tiles;
    uint64_t pv_skipped_tiles;
    uint64_t pv_total_tiles;
    uint64_t hmx_qk_txt_cyc;
    union { uint64_t hvx_fin_cyc;      uint64_t epilogue_hvx_cy; };
    uint64_t meta_br_ns;
} hf_v9s_prof_t;
#endif

#ifndef HF_NF4_2L_TENSOR_FORMAT_H
#ifndef HF_NF4_2L_PROTOB_TAIL_T_DEFINED
#define HF_NF4_2L_PROTOB_TAIL_T_DEFINED 1
typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t version;
    uint32_t N;
    uint32_t K;
    uint32_t k_hot;
    uint32_t flags;
    uint32_t body_bytes;
    uint32_t total_bytes;
    uint32_t off_hot_idx;
    uint32_t off_hot_scale;
    uint32_t off_hot_w_hf;
    uint32_t hot_w_hf_bytes;
    uint32_t reserved[20];
} hf_nf4_2l_protob_tail_t;
#endif

#ifndef HF_NF4_2L_KV_HEADER_T_DEFINED
#define HF_NF4_2L_KV_HEADER_T_DEFINED 1
typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t version;
    uint32_t n_heads;
    uint32_t seq_len;
    uint32_t seq_pad;
    uint32_t head_dim;
    uint32_t flags;
    uint32_t n_seq_blocks;
    uint32_t off_blocks;
    uint32_t off_scales;
    uint32_t off_lut;
    uint32_t total_bytes;
    uint32_t reserved[20];
} hf_nf4_2l_kv_header_t;
#endif
#endif

#ifndef HF_A1_ABI_MAGIC
#define HF_A1_ABI_MAGIC                 0x41314634u
#define HF_A1_ABI_VERSION               1u
#define HF_A1_OP_INT8_2B                1u
#define HF_A1_OP_INT4_1X_2L             2u
#define HF_A1_OP_INT4_2X_2L             3u
#define HF_A1_FLAG_USE_H32              (1u << 0)
#define HF_A1_FLAG_HAS_FOLD             (1u << 1)
#define HF_A1_FLAG_USE_SWAPACC          (1u << 2)
#define HF_A1_FLAG_B_STATIC             (1u << 3)
#define HF_A1_FLAG_C_IS_F16             (1u << 4)
#define HF_A1_FLAG_USE_DMA              (1u << 5)
#endif

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t version;
    uint32_t op_mode;
    uint32_t flags;
    uint32_t seg_k;
    uint32_t nseg;
    uint32_t force_bm;
    uint32_t force_bn64;
    uint64_t va_vh;
    uint64_t va_seg_sf16;
    uint64_t va_super_sc;
    uint64_t va_weff_sum;
    uint32_t size_vh;
    uint32_t size_seg_sf16;
    uint32_t size_super_sc;
    uint32_t size_weff_sum;
    uint32_t reserved[12];
} hf_a1_weightn_2l_meta_t;

#ifndef HF_A3_ABI_MAGIC
#define HF_A3_ABI_MAGIC                 0x41335538u
#define HF_A3_ABI_VERSION               1u
#define HF_A3_OP_INT8_2BANK             0u
#define HF_A3_OP_3A1_CVT_2X1            1u
#define HF_A3_OP_3A2_ADAPT_2B           2u
#define HF_A3_OP_3A3_ELASTIC_2B         3u
#define HF_A3_OP_3B1_CVT_2X2            4u
#define HF_A3_OP_3B2_W16A16_4B          5u
#define HF_A3_FLAG_USE_H32              (1u << 0)
#define HF_A3_FLAG_USE_FOLD             (1u << 1)
#define HF_A3_FLAG_USE_SWAPACC          (1u << 2)
#define HF_A3_FLAG_SYNC_IN              (1u << 3)
#define HF_A3_FLAG_SYNC_OUT             (1u << 4)
#endif

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t version;
    uint32_t a3_op;
    uint32_t k_split;
    uint32_t flags;
    uint32_t force_slots;
    uint32_t force_bn;
    uint32_t force_vc_m;
    float    elastic_thresh;
    uint32_t offset_vh;
    uint32_t offset_sc_sh;
    uint32_t offset_extra0;
    uint32_t offset_extra1;
    uint32_t size_meta;
    uint64_t va_meta;
} hf_a3_dualu8_meta_t;

#ifndef HF_FLAG_HTR2_PROTO_B_FUSED
#define HF_FLAG_HTR2_PROTO_B_FUSED      (1u << 27)
#endif

#ifndef HF_V6X_PLAN_FORCE_WS1PASS
#define HF_V6X_PLAN_FORCE_WS1PASS       (1u << 28)
#define HF_V6X_PLAN_PAIRED_HOLD         (1u << 29)
#define HF_V6X_PLAN_KSPLIT2             (1u << 30)
#define HF_V6X_PLAN_PAR_POSTNORM        (1u << 31)
#endif

#ifndef HTR2_META_MAGIC
#define HTR2_META_MAGIC                 0x32525448u
#define HTR2_META_SECTION_NAME          ".hf_htr2_meta"
#endif

#ifndef HTR2_TARGET_HINT_MAGIC
#define HTR2_TARGET_HINT_MAGIC          0x56u
#define HTR2_BLOCK_ID_ANY               0xFFFFFFFFu
#define HTR2_UNIT_AUTO                  0u
#define HTR2_UNIT_U1_HMX_I8_2BANK       1u
#define HTR2_UNIT_U2_PROTO_B_DUALSCALE  2u
#define HTR2_UNIT_U3_VLUT4_2L_FREE128   3u
#define HTR2_UNIT_U4_HMX_INT4_2X        4u
#define HTR2_UNIT_U5_VTCM_FFN_CASCADE   5u
#define HTR2_UNIT_U6_HVX_HOST_COUNIT    6u
#endif

#ifndef HTR2_SCHED_IDS_DEFINED
#define HTR2_SCHED_IDS_DEFINED          1
#define HTR2_SCHED_AUTO                 0u
#define HTR2_SCHED_U1_W2_KSPLIT2_BN4    1u
#define HTR2_SCHED_U1_PAIRED_HOLD_BN2   2u
#define HTR2_SCHED_U1_WS1PASS_BN8       3u
#define HTR2_SCHED_U2_PROTOB_KHOT64     4u
#define HTR2_SCHED_U2_PROTOB_KHOT128    5u
#define HTR2_SCHED_U3_FREE128_G16       6u
#define HTR2_SCHED_U3_FREE64_G16        7u
#define HTR2_SCHED_U4_INT4_2X_CM        8u
#define HTR2_SCHED_U5_VTCM_FP8_CASC     9u
#define HTR2_SCHED_U5_VTCM_U8_RG_CASC   10u
#endif

#ifndef HTR2_DISPATCH_MISS
#define HTR2_DISPATCH_MISS              1
#endif

#ifndef HTR2_CODEGEN_META_T_DEFINED
#define HTR2_CODEGEN_META_T_DEFINED 1
typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t arch;
    uint32_t nhvx;
    uint32_t ndma;
    uint32_t os_reserve;
    uint32_t dma_chunk_kb;
    uint32_t units_mask;
    uint32_t shapes_mask;
} htr2_codegen_meta_t;
#endif

static inline bool htr2_has_target_hint(const hf_op_desc_t *op) {
    return (op != NULL) && (((op->target_hint >> 24) & 0xFFu) == HTR2_TARGET_HINT_MAGIC);
}

static inline uint32_t htr2_pack_target_hint(uint32_t unit, uint32_t sched_id) {
    return ((uint32_t)HTR2_TARGET_HINT_MAGIC << 24)
         | ((unit & 0xFFu) << 16)
         | (sched_id & 0xFFu);
}

static inline uint32_t htr2_pack_target_hint_block(uint32_t unit, int32_t block_id, uint32_t sched_id) {
    const uint32_t b8 = (block_id >= 0 && block_id < 254) ? ((uint32_t)block_id + 1u) : 0u;
    return ((uint32_t)HTR2_TARGET_HINT_MAGIC << 24)
         | ((unit & 0xFFu) << 16)
         | (b8 << 8)
         | (sched_id & 0xFFu);
}

static inline uint32_t htr2_decode_unit_hint(const hf_op_desc_t *op) {
    if (!htr2_has_target_hint(op)) return HTR2_UNIT_AUTO;
    return (op->target_hint >> 16) & 0xFFu;
}

static inline uint32_t htr2_decode_block_id(const hf_op_desc_t *op) {
    if (!htr2_has_target_hint(op)) return HTR2_BLOCK_ID_ANY;
    const uint32_t enc = (op->target_hint >> 8) & 0xFFu;
    return (enc == 0u) ? HTR2_BLOCK_ID_ANY : (enc - 1u);
}

static inline uint32_t htr2_decode_sched_id(const hf_op_desc_t *op) {
    if (!htr2_has_target_hint(op)) return HTR2_SCHED_AUTO;
    return op->target_hint & 0xFFu;
}

static inline size_t hf_ext_align_up_128(size_t x) {
    return (x + 127u) & ~(size_t)127u;
}

static inline bool hf_ext_is_nf4_1lvl_fmt(uint32_t weight_fmt) {
    return (weight_fmt == HF_FMT_NF4_VLUT32_EXT) || (weight_fmt == (uint32_t)HF_FMT_VLUT4_SINGLE);
}

static inline bool hf_ext_is_nf4_2lvl_fmt(uint32_t weight_fmt) {
    return (weight_fmt == HF_FMT_NF4_2L_KH32) || (weight_fmt == (uint32_t)HF_FMT_VLUT4_TWO_LEVEL);
}

static inline bool hf_ext_is_nf4_protob_fmt(uint32_t weight_fmt) {
    return (weight_fmt == HF_FMT_NF4_2L_PROTOB);
}

static inline bool hf_ext_is_nf4_kv_fmt(uint32_t weight_fmt) {
    return (weight_fmt == HF_FMT_NF4_2L_KV);
}

static inline bool hf_ext_is_hwdec_dualplane_fmt(uint32_t weight_fmt) {
    return (weight_fmt >= HF_FMT_HWDEC_FREE128_G32) && (weight_fmt <= HF_FMT_HWDEC_MULSCALE4_G8);
}

static inline bool hf_ext_is_hwdec_free128_fmt(uint32_t weight_fmt) {
    return (weight_fmt >= HF_FMT_HWDEC_FREE128_G32) && (weight_fmt <= HF_FMT_HWDEC_FREE128_G8);
}

static inline bool hf_ext_is_hwdec_mulscale_fmt(uint32_t weight_fmt) {
    return (weight_fmt >= HF_FMT_HWDEC_MULSCALE8_G32) && (weight_fmt <= HF_FMT_HWDEC_MULSCALE4_G8);
}

static inline bool hf_ext_is_hwdec_weightn_2l_fmt(uint32_t weight_fmt) {
    return (weight_fmt == HF_FMT_HWDEC_WEIGHTN_1X_2L) || (weight_fmt == HF_FMT_HWDEC_WEIGHTN_2X_2L);
}

static inline bool hf_ext_is_hwdec_dualu8_fmt(uint32_t weight_fmt) {
    return (weight_fmt == HF_FMT_HWDEC_DUALU8_CVT2X1);
}

static inline bool hf_ext_is_hwdec_dispatch_fmt(uint32_t weight_fmt) {
    return (weight_fmt == HF_FMT_NF4_2L_KH32)
        || (weight_fmt == HF_FMT_NF4_2L_PROTOB)
        || ((weight_fmt >= HF_FMT_HWDEC_FREE128_G32) && (weight_fmt <= HF_FMT_HWDEC_DUALU8_CVT2X1));
}

static inline bool hf_ext_is_any_ext_fmt(uint32_t weight_fmt) {
    return (weight_fmt == HF_FMT_NF4_VLUT32_EXT)
        || (weight_fmt == HF_FMT_NF4_2L_KH32)
        || (weight_fmt == HF_FMT_NF4_2L_PROTOB)
        || (weight_fmt == HF_FMT_NF4_2L_KV)
        || ((weight_fmt >= HF_FMT_HWDEC_FREE128_G32) && (weight_fmt <= HF_FMT_HWDEC_DUALU8_CVT2X1));
}

static inline uint32_t hf_ext_hwdec_sf_bytes_per_tile(uint32_t weight_fmt) {
    switch (weight_fmt) {
        case HF_FMT_HWDEC_FREE128_G32:   return 16u;
        case HF_FMT_HWDEC_FREE128_G16:   return 32u;
        case HF_FMT_HWDEC_FREE128_G8:    return 64u;
        case HF_FMT_HWDEC_MULSCALE8_G32: return 32u;
        case HF_FMT_HWDEC_MULSCALE8_G16: return 64u;
        case HF_FMT_HWDEC_MULSCALE4_G8:  return 64u;
        default:                         return 0u;
    }
}

static inline uint32_t hf_ext_hwdec_group_size(uint32_t weight_fmt) {
    switch (weight_fmt) {
        case HF_FMT_NF4_2L_KH32:
        case HF_FMT_NF4_2L_PROTOB:
        case HF_FMT_NF4_2L_KV:
        case HF_FMT_HWDEC_FREE128_G16:
        case HF_FMT_HWDEC_MULSCALE8_G16: return 16u;
        case HF_FMT_HWDEC_FREE128_G32:
        case HF_FMT_HWDEC_MULSCALE8_G32: return 32u;
        case HF_FMT_HWDEC_FREE128_G8:
        case HF_FMT_HWDEC_MULSCALE4_G8:  return 8u;
        default:                         return 0u;
    }
}

static inline size_t hf_ext_nf4_1l_body_bytes(uint32_t N, uint32_t K) {
    return (size_t)(N >> 5) * (size_t)(K >> 5) * (size_t)HF_NF4_1L_TILE_BYTES;
}

static inline size_t hf_ext_nf4_2l_body_bytes(uint32_t N, uint32_t K) {
    return (size_t)(N >> 5) * (size_t)(K >> 7) * (size_t)HF_NF4_2L_GROUP4_BYTES;
}

static inline size_t hf_ext_hwdec_dualplane_nib_bytes(uint32_t N, uint32_t K) {
    return (size_t)(N >> 5) * (size_t)(K >> 5) * 512u;
}

static inline size_t hf_ext_hwdec_dualplane_sf_bytes(uint32_t weight_fmt, uint32_t N, uint32_t K) {
    return (size_t)(N >> 5) * (size_t)(K >> 5) * (size_t)hf_ext_hwdec_sf_bytes_per_tile(weight_fmt);
}

static inline size_t hf_ext_hwdec_dualplane_body_bytes(uint32_t weight_fmt, uint32_t N, uint32_t K) {
    return hf_ext_hwdec_dualplane_nib_bytes(N, K) + hf_ext_hwdec_dualplane_sf_bytes(weight_fmt, N, K);
}

static inline size_t hf_ext_nf4_2l_protob_hot_hf_bytes(uint32_t N, uint32_t k_hot) {
    return (size_t)(N >> 5) * (size_t)(k_hot >> 5) * 2048u;
}

static inline size_t hf_ext_nf4_2l_protob_total_bytes(uint32_t N, uint32_t K, uint32_t k_hot,
                                                      bool has_col_scale) {
    const size_t body = hf_ext_nf4_2l_body_bytes(N, K);
    const size_t hdr  = sizeof(hf_nf4_2l_protob_tail_t);
    const size_t idx  = hf_ext_align_up_128((size_t)k_hot * sizeof(uint16_t));
    const size_t sc   = has_col_scale ? hf_ext_align_up_128((size_t)N * sizeof(float)) : 0u;
    const size_t whf  = hf_ext_nf4_2l_protob_hot_hf_bytes(N, k_hot);
    return body + hdr + idx + sc + whf;
}

static inline size_t hf_ext_nf4_2l_kv_total_bytes(uint32_t n_heads, uint32_t seq_len,
                                                  uint32_t head_dim, bool scale_f16) {
    const uint32_t seq_pad  = (seq_len + 31u) & ~31u;
    const uint32_t n_sblk   = seq_pad >> 5;
    const uint32_t d_groups = head_dim >> 7;
    const size_t   hdr      = sizeof(hf_nf4_2l_kv_header_t);
    const size_t   blks     = (size_t)n_heads * (size_t)n_sblk * (size_t)d_groups
                            * (size_t)HF_NF4_2L_GROUP4_BYTES;
    const size_t   sc_elem  = scale_f16 ? sizeof(uint16_t) : sizeof(float);
    const size_t   scs      = hf_ext_align_up_128((size_t)n_heads * (size_t)seq_pad * sc_elem);
    return hdr + blks + scs + 128u;
}

static inline size_t hf_ext_a1_weightn_1x_bytes(uint32_t N, uint32_t K) {
    return (size_t)(N >> 6) * 2u * (size_t)(K >> 5) * 512u;
}

static inline size_t hf_ext_a1_weightn_2x_bytes(uint32_t N, uint32_t K) {
    return (size_t)(N >> 6) * (size_t)(K >> 5) * 1024u;
}

static inline size_t hf_ext_a1_vh_bytes(uint32_t N, uint32_t nseg) {
    return (size_t)(N >> 6) * (size_t)nseg * 1024u;
}

static inline size_t hf_ext_a1_seg_sf16_bytes(uint32_t N, uint32_t nseg) {
    return (size_t)(N >> 6) * (size_t)nseg * 64u * sizeof(uint16_t);
}

static inline size_t hf_ext_a3_dualu8_w_bytes(uint32_t a3_op, uint32_t N, uint32_t K) {
    const size_t ntiles = (size_t)(N >> 5) * (size_t)(K >> 5);
    switch (a3_op) {
        case HF_A3_OP_3A1_CVT_2X1:
        case HF_A3_OP_3B1_CVT_2X2:
        case HF_A3_OP_3B2_W16A16_4B:
            return ntiles * 2048u;
        case HF_A3_OP_INT8_2BANK:
        case HF_A3_OP_3A2_ADAPT_2B:
        case HF_A3_OP_3A3_ELASTIC_2B:
        default:
            return ntiles * 1024u;
    }
}

static inline bool hf_ext_nf4_2l_read_protob_tail(
    const uint8_t *va_b, uint32_t weight_fmt, uint32_t N, uint32_t K, uint32_t size_b,
    hf_nf4_2l_protob_tail_t *tail_out
) {
    if (!va_b || !tail_out || (N & 31u) != 0u || (K & 127u) != 0u) return false;
    size_t body = 0u;
    if (hf_ext_is_hwdec_dualplane_fmt(weight_fmt)) body = hf_ext_hwdec_dualplane_body_bytes(weight_fmt, N, K);
    else if (hf_ext_is_nf4_1lvl_fmt(weight_fmt))   body = hf_ext_nf4_1l_body_bytes(N, K);
    else                                           body = hf_ext_nf4_2l_body_bytes(N, K);
    if (size_b == 0u) {
        if (!hf_ext_is_nf4_protob_fmt(weight_fmt)) return false;
    } else if ((size_t)size_b < body + sizeof(hf_nf4_2l_protob_tail_t)) {
        return false;
    }
    hf_nf4_2l_protob_tail_t tmp;
    memcpy(&tmp, va_b + body, sizeof(tmp));
    if (tmp.magic != HF_NF4_PROTOB_MAGIC || tmp.version != HF_NF4_PROTOB_VERSION) return false;
    if (tmp.N != N || tmp.K != K || tmp.k_hot == 0u || (tmp.k_hot & 31u) != 0u) return false;
    if (tmp.body_bytes != (uint32_t)body) return false;
    if (size_b != 0u && tmp.total_bytes > size_b) return false;
    if (tmp.total_bytes < (uint32_t)(body + sizeof(hf_nf4_2l_protob_tail_t))) return false;
    *tail_out = tmp;
    return true;
}

static inline const char *hf_ext_fmt_name(uint32_t weight_fmt) {
    switch (weight_fmt) {
        case HF_FMT_NF4_VLUT32_EXT:       return "NF4_VLUT32_EXT(0x15)";
        case HF_FMT_NF4_2L_KH32:          return "NF4_2L_KH32(0x19)";
        case HF_FMT_NF4_2L_PROTOB:        return "NF4_2L_PROTOB(0x1A)";
        case HF_FMT_NF4_2L_KV:            return "NF4_2L_KV(0x1B)";
        case HF_FMT_HWDEC_FREE128_G32:    return "HWDEC_FREE128_G32(0x21)";
        case HF_FMT_HWDEC_FREE128_G16:    return "HWDEC_FREE128_G16(0x22)";
        case HF_FMT_HWDEC_FREE128_G8:     return "HWDEC_FREE128_G8(0x23)";
        case HF_FMT_HWDEC_MULSCALE8_G32:  return "HWDEC_MULSCALE8_G32(0x24)";
        case HF_FMT_HWDEC_MULSCALE8_G16:  return "HWDEC_MULSCALE8_G16(0x25)";
        case HF_FMT_HWDEC_MULSCALE4_G8:   return "HWDEC_MULSCALE4_G8(0x26)";
        case HF_FMT_HWDEC_WEIGHTN_1X_2L:  return "HWDEC_WEIGHTN_1X_2L(0x27)";
        case HF_FMT_HWDEC_WEIGHTN_2X_2L:  return "HWDEC_WEIGHTN_2X_2L(0x28)";
        case HF_FMT_HWDEC_DUALU8_CVT2X1:  return "HWDEC_DUALU8_CVT2X1(0x29)";
        default:                          return "LEGACY_OR_UNKNOWN";
    }
}

#if defined(__cplusplus)
#define HF_EXT_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define HF_EXT_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

HF_EXT_STATIC_ASSERT(sizeof(hf_arch_profile_t) == 80u,        "hf_arch_profile_t must remain 80 bytes");
HF_EXT_STATIC_ASSERT(sizeof(hf_op_desc_t) == 248u,            "hf_op_desc_t must remain 248 bytes");
HF_EXT_STATIC_ASSERT(sizeof(hf_op_stats_t) == 72u,            "hf_op_stats_t must remain 72 bytes");
HF_EXT_STATIC_ASSERT(sizeof(hf_nf4_2l_protob_tail_t) == 128u, "hf_nf4_2l_protob_tail_t must be 128 bytes");
HF_EXT_STATIC_ASSERT(sizeof(hf_nf4_2l_kv_header_t) == 128u,   "hf_nf4_2l_kv_header_t must be 128 bytes");
HF_EXT_STATIC_ASSERT(sizeof(hf_v9s_prof_t) == 128u,           "hf_v9s_prof_t must be 128 bytes");
HF_EXT_STATIC_ASSERT(sizeof(hf_a1_weightn_2l_meta_t) == 128u, "hf_a1_weightn_2l_meta_t must be 128 bytes");
HF_EXT_STATIC_ASSERT(sizeof(hf_a3_dualu8_meta_t) == 64u,      "hf_a3_dualu8_meta_t must be 64 bytes");
HF_EXT_STATIC_ASSERT(sizeof(htr2_codegen_meta_t) == 32u,      "htr2_codegen_meta_t must be 32 bytes");

HF_EXT_STATIC_ASSERT((HF_FEAT_MASK_MAINLINE_LEGACY & HF_FEAT_MASK_HTR2_ALL) == 0u,
                     "HTR2 feat bits 22..26 collide with mainline bits 0..21");
HF_EXT_STATIC_ASSERT((HF_FEAT_MASK_MAINLINE_LEGACY & HF_FEAT_MASK_FP4_HWDEC_ALL) == 0u,
                     "FP4/HWDEC feat bits 27..31 collide with mainline bits 0..21");
HF_EXT_STATIC_ASSERT((HF_FEAT_MASK_HTR2_ALL & HF_FEAT_MASK_FP4_HWDEC_ALL) == 0u,
                     "HTR2 feat bits 22..26 collide with FP4/HWDEC bits 27..31");
HF_EXT_STATIC_ASSERT((HF_FEAT_MASK_MAINLINE_LEGACY | HF_FEAT_MASK_HTR2_ALL | HF_FEAT_MASK_FP4_HWDEC_ALL) == 0xFFFFFFFFu,
                     "feat_mask partition must cover all 32 bits cleanly");
HF_EXT_STATIC_ASSERT((HF_FEAT_HTR2_DISPATCH + HF_FEAT_HTR2_PROTO_B_5OP +
                      HF_FEAT_HTR2_VLUT4_2L_V6X + HF_FEAT_HTR2_INT4_2X_V6X +
                      HF_FEAT_HTR2_VTCM_FFN_CASC) == 0x07C00000u,
                     "HTR2 feat bits 22..26 must be pairwise disjoint");
HF_EXT_STATIC_ASSERT((HF_FEAT_NF4_2L_KH32 + HF_FEAT_NF4_2L_PROTOB +
                      HF_FEAT_NF4_2L_KV + HF_FEAT_HWDEC_FP4_A1A2A3 +
                      HF_FEAT_ATTN_V9_SPARSE) == 0xF8000000u,
                     "FP4/HWDEC/V9S feat bits 27..31 must be pairwise disjoint");
HF_EXT_STATIC_ASSERT((HF_FEAT_V6X_QKV_STRIP_OFFSET & (HF_FEAT_MASK_HTR2_ALL | HF_FEAT_MASK_FP4_HWDEC_ALL)) == 0u,
                     "Mainline bit 21 must not overlap bits 22..31");
HF_EXT_STATIC_ASSERT(HF_OP_ATTN_V9_SPARSE == 89u, "HF_OP_ATTN_V9_SPARSE must remain 89");

#undef HF_EXT_STATIC_ASSERT

#ifdef __cplusplus
}
#endif

#endif
