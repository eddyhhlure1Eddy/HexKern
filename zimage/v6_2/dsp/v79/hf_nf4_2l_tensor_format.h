#ifndef HF_NF4_2L_TENSOR_FORMAT_H
#define HF_NF4_2L_TENSOR_FORMAT_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef HF_NF4_2L_FORMAT_TARGET_ARCH
#define HF_NF4_2L_FORMAT_TARGET_ARCH 79u
#endif

#ifndef HF_OP_ATTN_V9_SPARSE
#define HF_OP_ATTN_V9_SPARSE            89u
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

#ifndef HF_FMT_NF4_VLUT32_EXT
#define HF_FMT_NF4_VLUT32_EXT           0x15u
#endif
#ifndef HF_FMT_NF4_VLUT32
#define HF_FMT_NF4_VLUT32               0x15u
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

#define HF_MT_WFMT_INT8                 0u
#define HF_MT_WFMT_INT4_1X              1u
#define HF_MT_WFMT_NF4_VLUT32_LEGACY    2u
#define HF_MT_WFMT_NF4_VLUT32           3u
#define HF_MT_WFMT_NF4_2L_KH32          4u
#define HF_MT_WFMT_NF4_2L_PROTOB        5u

#ifndef MT_V6X_WFMT_NF4_2L_KH32
#define MT_V6X_WFMT_NF4_2L_KH32         4u
#endif
#ifndef MT_V6X_WFMT_NF4_2L_PROTOB
#define MT_V6X_WFMT_NF4_2L_PROTOB       5u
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

static const float HF_NF4_QUANTILES_F32[16] = {
    -1.00000000f, -0.69619280f, -0.52507305f, -0.39491749f,
    -0.28444138f, -0.18477343f, -0.09105004f,  0.00000000f,
     0.07958030f,  0.16093020f,  0.24611230f,  0.33791524f,
     0.44070983f,  0.56261700f,  0.72295684f,  1.00000000f
};

static const float HF_NF4_2L_SUB_RATIOS_F32[8] = {
    0.18750000f, 0.28125000f, 0.37500000f, 0.48437500f,
    0.60937500f, 0.73437500f, 0.85937500f, 1.00000000f
};

static const int8_t HF_NF4_2L_CANONICAL_CB16[16] = {
    -127, -88, -67, -50, -36, -23, -12,   0,
      10,  21,  31,  43,  56,  71,  92, 127
};

static const float HF_NVFP4_E2M1_LEVELS_F32[16] = {
    -6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f,
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f, 6.0f
};
static const int8_t HF_NVFP4_E2M1_CANONICAL_CB16[16] = {
    -127, -85, -64, -42, -32, -21, -11,   0,
       0,  11,  21,  32,  42,  64,  85, 127
};

static const uint8_t HF_HWDEC_CANONICAL_SCALELUT16[16] = {
     16u,  24u,  32u,  44u,  56u,  72u,  88u, 104u,
    122u, 140u, 160u, 180u, 200u, 220u, 238u, 255u
};

static const int8_t HF_NF4_2L_CANONICAL_CB128[128] = {

     -24, -17, -13,  -9,  -7,  -4,  -2,   0,   2,   4,   6,   8,  10,  13,  17,  24,

     -36, -25, -19, -14, -10,  -7,  -3,   0,   3,   6,   9,  12,  16,  20,  26,  36,

     -48, -33, -25, -19, -14,  -9,  -4,   0,   4,   8,  12,  16,  21,  27,  34,  48,

     -62, -43, -32, -24, -17, -11,  -6,   0,   5,  10,  15,  21,  27,  35,  44,  62,

     -77, -54, -41, -31, -22, -14,  -7,   0,   6,  12,  19,  26,  34,  44,  56,  77,

     -93, -65, -49, -37, -27, -17,  -8,   0,   7,  15,  23,  32,  41,  52,  67,  93,

    -109, -76, -57, -43, -31, -20, -10,   0,   9,  18,  27,  37,  48,  61,  79, 109,

    -127, -88, -67, -50, -36, -23, -12,   0,  10,  21,  31,  43,  56,  71,  92, 127
};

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

#if defined(__cplusplus)
static_assert(sizeof(hf_nf4_2l_protob_tail_t) == 128u, "hf_nf4_2l_protob_tail_t must be 128B");
static_assert(sizeof(hf_nf4_2l_kv_header_t) == 128u,   "hf_nf4_2l_kv_header_t must be 128B");
static_assert(sizeof(hf_v9s_prof_t) == 128u,           "hf_v9s_prof_t must be 128B");
#else
_Static_assert(sizeof(hf_nf4_2l_protob_tail_t) == 128u, "hf_nf4_2l_protob_tail_t must be 128B");
_Static_assert(sizeof(hf_nf4_2l_kv_header_t) == 128u,   "hf_nf4_2l_kv_header_t must be 128B");
_Static_assert(sizeof(hf_v9s_prof_t) == 128u,           "hf_v9s_prof_t must be 128B");
#endif

static inline size_t hf_nf4_align_up_128(size_t x) {
    return (x + 127u) & ~(size_t)127u;
}

static inline bool hf_nf4_is_1lvl_fmt(uint32_t weight_fmt) {

    return (weight_fmt == HF_FMT_NF4_VLUT32_EXT) || (weight_fmt == 5u);
}

static inline bool hf_nf4_is_2lvl_fmt(uint32_t weight_fmt) {

    return (weight_fmt == HF_FMT_NF4_2L_KH32) || (weight_fmt == 6u);
}

static inline bool hf_nf4_is_protob_fmt(uint32_t weight_fmt) {
    return (weight_fmt == HF_FMT_NF4_2L_PROTOB);
}

static inline bool hf_hwdec_is_dualplane_fmt(uint32_t weight_fmt) {
    return (weight_fmt >= HF_FMT_HWDEC_FREE128_G32) && (weight_fmt <= HF_FMT_HWDEC_MULSCALE4_G8);
}

static inline bool hf_hwdec_is_free128_dualplane(uint32_t weight_fmt) {
    return (weight_fmt >= HF_FMT_HWDEC_FREE128_G32) && (weight_fmt <= HF_FMT_HWDEC_FREE128_G8);
}

static inline bool hf_hwdec_is_mulscale_dualplane(uint32_t weight_fmt) {
    return (weight_fmt >= HF_FMT_HWDEC_MULSCALE8_G32) && (weight_fmt <= HF_FMT_HWDEC_MULSCALE4_G8);
}

static inline uint32_t hf_hwdec_sf_bytes_per_tile(uint32_t weight_fmt) {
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

static inline size_t hf_hwdec_dualplane_nib_bytes(uint32_t N, uint32_t K) {
    return (size_t)(N >> 5) * (size_t)(K >> 5) * 512u;
}

static inline size_t hf_hwdec_dualplane_sf_bytes(uint32_t weight_fmt, uint32_t N, uint32_t K) {
    return (size_t)(N >> 5) * (size_t)(K >> 5) * (size_t)hf_hwdec_sf_bytes_per_tile(weight_fmt);
}

static inline size_t hf_hwdec_dualplane_body_bytes(uint32_t weight_fmt, uint32_t N, uint32_t K) {
    return hf_hwdec_dualplane_nib_bytes(N, K) + hf_hwdec_dualplane_sf_bytes(weight_fmt, N, K);
}

static inline int8_t hf_hwdec_mulscale_round_ref(uint8_t u_scale, int8_t w_base) {
    const int32_t prod = (int32_t)u_scale * (int32_t)w_base;
    int32_t q = (prod + 128) >> 8;
    if (q < -128) q = -128;
    if (q >  127) q =  127;
    return (int8_t)q;
}

static inline void hf_hwdec_prep_hvx_scalelut16(uint8_t hvx_lut[128], const uint8_t *u16) {
    const uint8_t *src = u16 ? u16 : HF_HWDEC_CANONICAL_SCALELUT16;
    memset(hvx_lut, 0, 128u);
    for (uint32_t i = 0u; i < 16u; ++i) hvx_lut[2u * i] = src[i];
}

static inline bool hf_nf4_is_any_fmt(uint32_t weight_fmt) {
    return hf_nf4_is_1lvl_fmt(weight_fmt)
        || hf_nf4_is_2lvl_fmt(weight_fmt)
        || hf_nf4_is_protob_fmt(weight_fmt)
        || hf_hwdec_is_dualplane_fmt(weight_fmt);
}

static inline size_t hf_nf4_1l_body_bytes(uint32_t N, uint32_t K) {
    return (size_t)(N >> 5) * (size_t)(K >> 5) * (size_t)HF_NF4_1L_TILE_BYTES;
}

static inline size_t hf_nf4_2l_body_bytes(uint32_t N, uint32_t K) {
    return (size_t)(N >> 5) * (size_t)(K >> 7) * (size_t)HF_NF4_2L_GROUP4_BYTES;
}

static inline size_t hf_nf4_2l_protob_hot_hf_bytes(uint32_t N, uint32_t k_hot) {
    return (size_t)(N >> 5) * (size_t)(k_hot >> 5) * 2048u;
}

static inline size_t hf_nf4_2l_protob_total_bytes(uint32_t N, uint32_t K, uint32_t k_hot,
                                                  bool has_col_scale) {
    const size_t body = hf_nf4_2l_body_bytes(N, K);
    const size_t hdr  = sizeof(hf_nf4_2l_protob_tail_t);
    const size_t idx  = hf_nf4_align_up_128((size_t)k_hot * sizeof(uint16_t));
    const size_t sc   = has_col_scale ? hf_nf4_align_up_128((size_t)N * sizeof(float)) : 0u;
    const size_t whf  = hf_nf4_2l_protob_hot_hf_bytes(N, k_hot);
    return body + hdr + idx + sc + whf;
}

static inline size_t hf_nf4_2l_kv_total_bytes(uint32_t n_heads, uint32_t seq_len,
                                              uint32_t head_dim, bool scale_f16) {
    const uint32_t seq_pad  = (seq_len + 31u) & ~31u;
    const uint32_t n_sblk   = seq_pad >> 5;
    const uint32_t d_groups = head_dim >> 7;
    const size_t   hdr      = sizeof(hf_nf4_2l_kv_header_t);
    const size_t   blks     = (size_t)n_heads * (size_t)n_sblk * (size_t)d_groups
                            * (size_t)HF_NF4_2L_GROUP4_BYTES;
    const size_t   sc_elem  = scale_f16 ? sizeof(uint16_t) : sizeof(float);
    const size_t   scs      = hf_nf4_align_up_128((size_t)n_heads * (size_t)seq_pad * sc_elem);
    return hdr + blks + scs + 128u;
}

static inline int8_t hf_nf4_round_clip_i8(float x) {
    if (x >= 127.0f)  return (int8_t)127;
    if (x <= -127.0f) return (int8_t)-127;
    const int32_t q = (x >= 0.0f) ? (int32_t)(x + 0.5f) : -(int32_t)((-x) + 0.5f);
    if (q > 127)  return (int8_t)127;
    if (q < -127) return (int8_t)-127;
    return (int8_t)q;
}

static inline void hf_nf4_2l_build_cb128(int8_t cb128[128], const float *sub_ratios_8) {
    const float *sr = sub_ratios_8 ? sub_ratios_8 : HF_NF4_2L_SUB_RATIOS_F32;
    for (uint32_t s = 0u; s < 8u; ++s) {
        const float amp = 127.0f * sr[s];
        for (uint32_t i = 0u; i < 16u; ++i) {
            cb128[s * 16u + i] = hf_nf4_round_clip_i8(amp * HF_NF4_QUANTILES_F32[i]);
        }
    }
}

static inline void hf_nf4_2l_prep_hvx_lut128(uint8_t hvx_lut[128], const int8_t *cb128) {
    const int8_t *src = cb128 ? cb128 : HF_NF4_2L_CANONICAL_CB128;
    memset(hvx_lut, 0, 128u);
    for (uint32_t idx = 0u; idx < 128u; ++idx) {
        const uint32_t bank = idx >> 5;
        const uint32_t pos  = idx & 31u;
        hvx_lut[((bank & 1u) << 6) + (pos << 1) + (bank >> 1)] = (uint8_t)src[idx];
    }
}

static inline void hf_nf4_1l_prep_hvx_lut16(uint8_t hvx_lut[128], const int8_t *cb16) {
    const int8_t *src = cb16 ? cb16 : HF_NF4_2L_CANONICAL_CB16;
    memset(hvx_lut, 0, 128u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        hvx_lut[2u * i] = (uint8_t)src[i];
    }
}

static inline void hf_nf4_2l_pack_indices_and_sf(
    const uint8_t *idx_nk,
    const uint8_t *sf_n_k16,
    uint32_t N,
    uint32_t K,
    uint8_t *dst_2176
) {
    const uint32_t nt   = N >> 5;
    const uint32_t kt   = K >> 5;
    const uint32_t ng4  = kt >> 2;
    const uint32_t k_g16 = K >> 4;
    for (uint32_t n_t = 0u; n_t < nt; ++n_t) {
        for (uint32_t g = 0u; g < ng4; ++g) {
            uint8_t *grp = dst_2176 + ((size_t)n_t * ng4 + g) * HF_NF4_2L_GROUP4_BYTES;
            uint8_t *sf_dst = grp + HF_NF4_2L_GROUP4_NIB_BYTES;
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint32_t k_t = g * 4u + t;
                uint8_t *tile = grp + (size_t)t * 512u;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint8_t *pv = tile + (size_t)j * 128u;
                    const uint32_t k_even = k_t * 32u + (2u * j) * 4u;
                    const uint32_t k_odd  = k_even + 4u;
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        const uint8_t *row = idx_nk + (size_t)(n_t * 32u + c) * K;
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            const uint8_t lo = row[k_even + s] & 0x0Fu;
                            const uint8_t hi = row[k_odd  + s] & 0x0Fu;
                            pv[c * 4u + s] = (uint8_t)(lo | (hi << 4));
                        }
                    }
                }
                for (uint32_t c = 0u; c < 32u; ++c) {
                    const uint8_t *sf_row = sf_n_k16 + (size_t)(n_t * 32u + c) * k_g16;
                    const uint8_t sf0 = sf_row[k_t * 2u + 0u] & 0x07u;
                    const uint8_t sf1 = sf_row[k_t * 2u + 1u] & 0x07u;
                    sf_dst[t * 32u + c] = (uint8_t)(sf0 | (sf1 << 4));
                }
            }
        }
    }
}

static inline void hf_nf4_2l_unpack_to_hmx_i8(
    const uint8_t *src_2176,
    size_t n_groups4,
    const int8_t *cb128,
    int8_t *dst_hmx_i8
) {
    const int8_t *cb = cb128 ? cb128 : HF_NF4_2L_CANONICAL_CB128;
    for (size_t g = 0u; g < n_groups4; ++g) {
        const uint8_t *sg     = src_2176 + g * HF_NF4_2L_GROUP4_BYTES;
        const uint8_t *sf_vec = sg + HF_NF4_2L_GROUP4_NIB_BYTES;
        int8_t        *dg     = dst_hmx_i8 + g * HF_NF4_2L_GROUP4_HMX_BYTES;
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint8_t *st  = sg + (size_t)t * 512u;
            const uint8_t *sft = sf_vec + (size_t)t * 32u;
            int8_t        *dt  = dg + (size_t)t * 1024u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint8_t *pv = st + (size_t)j * 128u;
                int8_t        *v0 = dt + (size_t)(2u * j + 0u) * 128u;
                int8_t        *v1 = dt + (size_t)(2u * j + 1u) * 128u;
                const bool     hi_half = (j >= 2u);
                for (uint32_t c = 0u; c < 32u; ++c) {
                    const uint8_t sf = hi_half ? ((sft[c] >> 4) & 0x07u) : (sft[c] & 0x07u);
                    const uint32_t base = (uint32_t)sf << 4;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint8_t b = pv[c * 4u + s];
                        v0[c * 4u + s] = cb[base | (b & 0x0Fu)];
                        v1[c * 4u + s] = cb[base | (b >> 4)];
                    }
                }
            }
        }
    }
}

static inline void hf_nf4_2l_to_splitplane(
    uint8_t *dst_nib_plane,
    uint8_t *dst_sf_plane,
    const uint8_t *src_2176,
    size_t n_groups4
) {
    for (size_t g = 0u; g < n_groups4; ++g) {
        const uint8_t *sg = src_2176 + g * HF_NF4_2L_GROUP4_BYTES;
        memcpy(dst_nib_plane + g * HF_NF4_2L_GROUP4_NIB_BYTES, sg, HF_NF4_2L_GROUP4_NIB_BYTES);
        memcpy(dst_sf_plane  + g * HF_NF4_2L_GROUP4_SF_BYTES,  sg + HF_NF4_2L_GROUP4_NIB_BYTES,
               HF_NF4_2L_GROUP4_SF_BYTES);
    }
}

static inline void hf_nf4_2l_pack_protob_hot_hf(
    const uint16_t *w_hot_rm_f16,
    uint32_t N,
    uint32_t k_hot,
    uint16_t *dst_weight_hf
) {
    const uint32_t nt     = N >> 5;
    const uint32_t kt_hot = k_hot >> 5;
    for (uint32_t n_t = 0u; n_t < nt; ++n_t) {
        for (uint32_t k_t = 0u; k_t < kt_hot; ++k_t) {
            uint16_t *tile = dst_weight_hf + ((size_t)n_t * kt_hot + k_t) * 1024u;
            for (uint32_t g = 0u; g < 16u; ++g) {
                uint16_t *vec = tile + (size_t)g * 64u;
                const uint32_t k0 = k_t * 32u + g * 2u;
                for (uint32_t c = 0u; c < 32u; ++c) {
                    const uint16_t *row = w_hot_rm_f16 + (size_t)(n_t * 32u + c) * k_hot;
                    vec[c * 2u + 0u] = row[k0 + 0u];
                    vec[c * 2u + 1u] = row[k0 + 1u];
                }
            }
        }
    }
}

static inline const hf_nf4_2l_protob_tail_t *hf_nf4_2l_get_protob_tail(
    const uint8_t *va_b, uint32_t N, uint32_t K, uint32_t size_b
) {
    if (!va_b || (N & 31u) != 0u || (K & 127u) != 0u) return NULL;
    const size_t body = hf_nf4_2l_body_bytes(N, K);
    if (size_b != 0u && (size_t)size_b < body + sizeof(hf_nf4_2l_protob_tail_t)) return NULL;
    const hf_nf4_2l_protob_tail_t *tail = (const hf_nf4_2l_protob_tail_t *)(va_b + body);
    if (tail->magic != HF_NF4_PROTOB_MAGIC || tail->version != HF_NF4_PROTOB_VERSION) return NULL;
    if (tail->N != N || tail->K != K || tail->k_hot == 0u || (tail->k_hot & 31u) != 0u) return NULL;
    if (size_b != 0u && tail->total_bytes > size_b) return NULL;
    return tail;
}

static inline const hf_nf4_2l_protob_tail_t *hf_nf4_get_protob_tail_any(
    const uint8_t *va_b, uint32_t weight_fmt, uint32_t N, uint32_t K, uint32_t size_b
) {
    if (!va_b || (N & 31u) != 0u || (K & 127u) != 0u) return NULL;
    size_t body = 0u;
    if (hf_hwdec_is_dualplane_fmt(weight_fmt)) body = hf_hwdec_dualplane_body_bytes(weight_fmt, N, K);
    else if (hf_nf4_is_1lvl_fmt(weight_fmt))   body = hf_nf4_1l_body_bytes(N, K);
    else                                       body = hf_nf4_2l_body_bytes(N, K);
    if (size_b == 0u) {
        if (!hf_nf4_is_protob_fmt(weight_fmt)) return NULL;
    } else if ((size_t)size_b < body + sizeof(hf_nf4_2l_protob_tail_t)) {
        return NULL;
    }
    const hf_nf4_2l_protob_tail_t *tail = (const hf_nf4_2l_protob_tail_t *)(va_b + body);
    if (tail->magic != HF_NF4_PROTOB_MAGIC || tail->version != HF_NF4_PROTOB_VERSION) return NULL;
    if (tail->N != N || tail->K != K || tail->k_hot == 0u || (tail->k_hot & 31u) != 0u) return NULL;
    if (size_b != 0u && tail->total_bytes > size_b) return NULL;
    return tail;
}

static inline void hf_nf4_2l_pack_kv_block(
    const uint8_t idx_32x128[32u * 128u],
    const uint8_t sf_32x8[32u * 8u],
    uint8_t dst_2176[HF_NF4_2L_GROUP4_BYTES]
) {
    hf_nf4_2l_pack_indices_and_sf(idx_32x128, sf_32x8, 32u, 128u, dst_2176);
}

static inline void hf_nf4_2l_unpack_kv_block_i8(
    const uint8_t src_2176[HF_NF4_2L_GROUP4_BYTES],
    const int8_t *cb128,
    int8_t dst_4096[HF_NF4_2L_GROUP4_HMX_BYTES]
) {
    hf_nf4_2l_unpack_to_hmx_i8(src_2176, 1u, cb128, dst_4096);
}

#ifdef __cplusplus
}
#endif

#endif
