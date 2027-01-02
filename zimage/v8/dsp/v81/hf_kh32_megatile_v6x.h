#ifndef HF_KH32_MEGATILE_V6X_H
#define HF_KH32_MEGATILE_V6X_H

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_protos.h>
#include "hf_nf4_vlut32_format.h"
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#define MT_V6X_VTCM_GUARD_BYTES  16384u
#define MT_V6X_VTCM_HARD_CAP_B   (8176u * 1024u)
#define MT_V6X_VTCM_HEADER_B     4096u

#define MT_V6X_MAX_W             8u
#define MT_V6X_MAX_ROWS          8192u
#define MT_V6X_MAX_TILES         (MT_V6X_MAX_ROWS / 64u)
#define MT_V6X_MAX_T32           (MT_V6X_MAX_ROWS / 32u)
#define MT_V6X_MAX_K             12288u
#define MT_V6X_MAX_N             16384u
#define MT_V6X_MAX_SLOTS         32u
#define MT_V6X_MAX_VY            64u
#define MT_V6X_MAX_VC_DEPTH      4u
#define MT_V6X_MAX_JOBS          16384u
#define MT_V6X_WCACHE_SLOTS      256u

#define MT_V6X_CVT_B0_RETAIN     0x8003u
#define MT_V6X_CVT_B1_RETAIN     0x9003u
#define MT_V6X_CVT_B2_RETAIN     0xA003u
#define MT_V6X_CVT_B3_CLEAR      0xB002u

#define MT_V6X_CVT_2B_HI_RETAIN  0x8001u
#define MT_V6X_CVT_2B_LO_CLEAR   0x9002u

#define MT_V6X_F16_GAIN1         1.0014f
#define MT_V6X_F16_GAIN3         1.0015f

#define MT_V6X_MIN(a, b)         ((a) < (b) ? (a) : (b))
#define MT_V6X_MAX(a, b)         ((a) > (b) ? (a) : (b))
#define MT_V6X_ALIGN_UP(x, a)    (((x) + ((a) - 1u)) & ~((a) - 1u))

typedef enum {
    MT_V6X_WFMT_INT8       = 0u,
    MT_V6X_WFMT_INT4_1X    = 1u,
    MT_V6X_WFMT_NF4_VLUT32 = 2u,
    MT_V6X_WFMT_A2_0X26    = 3u
} mt_v6x_wfmt_t;

typedef enum {
    MT_V6X_PRO_RAW_F16           = 0u,
    MT_V6X_PRO_RAW_F32           = 1u,
    MT_V6X_PRO_BF16_ROT          = 2u,
    MT_V6X_PRO_FUSED_OP70_F16    = 3u,
    MT_V6X_PRO_FUSED_OP70_F32    = 4u,
    MT_V6X_PRO_FUSED_OP70_BF16   = 5u,
    MT_V6X_PRO_RAW_BF16          = 6u
} mt_v6x_prologue_t;

typedef enum {
    MT_V6X_EPI_LINEAR_F16         = 0u,
    MT_V6X_EPI_LINEAR_F32         = 1u,
    MT_V6X_EPI_QKV_NORM_ROPE_F16  = 2u,
    MT_V6X_EPI_GATE_RES_F16       = 3u,
    MT_V6X_EPI_POSTNORM_RES_F16   = 4u,
    MT_V6X_EPI_FFN_SWIGLU_BF16ROT = 5u,
    MT_V6X_EPI_FFN_SWIGLU_F16     = 6u,
    MT_V6X_EPI_LINEAR_BF16        = 7u
} mt_v6x_epilogue_t;

#define MT_V6X_FLAG_USE_H32          (1u << 0)
#define MT_V6X_FLAG_USE_SWAPACC      (1u << 1)
#define MT_V6X_FLAG_FP32_H32         (1u << 2)
#define MT_V6X_FLAG_FORCE_VY_VTCM    (1u << 3)
#define MT_V6X_FLAG_NO_STAGGER       (1u << 4)
#define MT_V6X_FLAG_COOP_SIM         (1u << 5)
#define MT_V6X_FLAG_HW_DMA_CHAIN     (1u << 6)
#define MT_V6X_FLAG_X_IS_F32         (1u << 7)
#define MT_V6X_FLAG_FORCE_4BANK      (1u << 8)
#define MT_V6X_FLAG_B_STATIC         (1u << 9)
#define MT_V6X_FLAG_FORCE_WS1PASS    (1u << 10)
#define MT_V6X_FLAG_X_IS_BF16        (1u << 11)
#define MT_V6X_FLAG_PROTOB_HOT64     (1u << 12)
#define MT_V6X_FLAG_DUAL_U8          (1u << 13)
#define MT_V6X_RC_PASS               (-77)

struct mt_v6x_env_s;
typedef void (*mt_v6x_hvx_fn)(uint32_t ith, uint32_t nth, void *arg);
typedef void (*mt_v6x_hmx_fn)(void *arg);

typedef struct mt_v6x_env_s {
    uint8_t  *vtcm_base;
    uint32_t  vtcm_size;
    uint32_t  n_hvx;
    uint32_t  max_hw_threads;
    bool      is_sim_single_thread;
    void     *opaque;
    void (*run_hvx)(struct mt_v6x_env_s *env, mt_v6x_hvx_fn fn, void *arg);
    void (*hmx_start)(struct mt_v6x_env_s *env, mt_v6x_hmx_fn fn, void *arg);
    void (*hmx_wait)(struct mt_v6x_env_s *env);
    void (*dma_copy)(struct mt_v6x_env_s *env, uint8_t *vtcm_dst, const uint8_t *ddr_src, size_t bytes);
} mt_v6x_env_t;

typedef struct {
    uint32_t          M;
    uint32_t          N;
    uint32_t          K;
    mt_v6x_wfmt_t     w_fmt;
    mt_v6x_prologue_t pro_mode;
    mt_v6x_epilogue_t epi_mode;
    uint32_t          flags;

    const void       *a_ptr;
    const float      *inv_fold;
    const float      *op70_eff_w;
    float             op70_eps;
    const float      *a_row_minmax;

    const uint8_t    *w0;
    const float      *col_scale0;
    const int32_t    *col_wsum0;
    const uint8_t    *w1;
    const float      *col_scale1;
    const int32_t    *col_wsum1;
    const int8_t     *lut16;

    void             *c_ptr;

    uint32_t          n_heads;
    uint32_t          head_dim;
    const float      *qn_w;
    const float      *kn_w;
    const float      *pe_cs;
    float             q_mul;
    float             qk_eps;
    uint16_t         *k_out_f16;
    uint16_t         *v_out_f16;
    uint32_t          qkv_m_stride;
    uint32_t          qkv_row_offset;

    const uint16_t   *x_res_f16;
    const float      *x_res_f32;
    const float      *post_eff_w;
    float             post_eps;
    uint16_t         *y_stage_f16;

    const float      *inv_fold_w2;
    float            *out_row_minmax;

    float            *hot_act_f32;
    const uint8_t    *w_hot_fp16;
    uint32_t          k_hot;

    uint32_t          force_slots;
    uint32_t          force_bn;

    uint32_t          ffn_legacy;
    uint32_t          stream_tune;
    uint32_t          y_stage_bytes;
    const uint8_t    *a2_lut256;
    uint32_t          w0_size_bytes;
} mt_v6x_desc_t;

typedef struct {
    uint32_t slots;
    uint32_t bm_rows;
    uint32_t bn_tiles;
    uint32_t bn_cols;
    uint32_t vc_m;
    uint32_t vc_depth;
    uint32_t n_waves;
    uint32_t n_col_chunks;
    uint32_t weight_passes;
    uint32_t vtcm_used_bytes;
    uint32_t vtcm_limit_bytes;
    bool     weight_resident;
    bool     use_vy_vtcm;
    bool     use_stagger;
    bool     use_2bank;
    bool     vh_resident;
    bool     use_paired_hold;
    bool     ws_1pass;
    uint32_t exact32_fallback_tiles;
    uint32_t f16_info;
    uint32_t sem_ops;
    uint32_t dma_threads_used;
    uint64_t weight_ddr_bytes;
    uint64_t act_ddr_bytes;
    uint64_t total_pcycles;
    uint64_t pack_pcycles;
    uint64_t dma_pcycles;
    uint64_t hmx_pcycles;
    uint64_t epi_pcycles;
    uint16_t prof_us[8];
} mt_v6x_stats_t;

static float      mt_v6x_eff_wf[MT_V6X_MAX_K]                                  __attribute__((aligned(128)));
static uint16_t   mt_v6x_eff_wf_f16[MT_V6X_MAX_K]                              __attribute__((aligned(128)));

static atomic_uint l10_invalid_ffn;
static uint32_t l10_badrow,l10_badlo,l10_badhi,l10_badsa,l10_badzp;
static float      mt_v6x_row_sa[MT_V6X_MAX_ROWS]                               __attribute__((aligned(128)));
static uint32_t   mt_v6x_row_zp[MT_V6X_MAX_ROWS]                               __attribute__((aligned(128)));
static float      mt_v6x_hot_row_sc[MT_V6X_MAX_ROWS]                           __attribute__((aligned(128)));
static uint16_t   mt_v6x_rot_f16[MT_V6X_MAX_W][4u * (MT_V6X_MAX_K + 64u)]      __attribute__((aligned(128)));
static float      mt_v6x_rot_f32[MT_V6X_MAX_W][MT_V6X_MAX_K]                   __attribute__((aligned(128)));
static float      mt_v6x_row_sq_s[MT_V6X_MAX_VC_DEPTH][MT_V6X_MAX_ROWS]        __attribute__((aligned(128)));
static float      mt_v6x_mm_min[MT_V6X_MAX_VC_DEPTH][MT_V6X_MAX_ROWS]          __attribute__((aligned(128)));
static float      mt_v6x_mm_max[MT_V6X_MAX_VC_DEPTH][MT_V6X_MAX_ROWS]          __attribute__((aligned(128)));
static uint8_t    mt_v6x_lut_abs4[128]                                         __attribute__((aligned(128)));

typedef struct {
    const uint8_t *w_ptr;
    const float   *col_scale;
    const int32_t *col_wsum;
    uint32_t       N;
    uint32_t       K;
    uint32_t       w_fmt;
    const int8_t  *lut16;
    bool           valid;
    uint32_t       lru_tick;
    size_t         cap_n;
    void          *raw_blk;
    uint8_t       *vh_ddr;
    float         *sc_sh;
    float         *ws_sc;

    void          *f16_raw;
    uint16_t      *f16_s;
    int16_t       *f16_z;
    uint32_t       f16_cap;
    uint32_t       f16_relax;
    const float   *f16_fold;
    atomic_uint    f16_zcap;
    atomic_uint    f16_bad;
} mt_v6x_wcache_entry_t;

static mt_v6x_wcache_entry_t mt_v6x_wcache[MT_V6X_WCACHE_SLOTS];
static uint32_t              mt_v6x_wcache_clock = 0u;
static mt_v6x_wcache_entry_t mt_v6x_dyn_tmp[2];

typedef struct {
    void     *au8_raw;
    uint8_t  *au8_buf;
    size_t    au8_cap;
    void     *yst_raw;
    uint16_t *yst_buf;
    size_t    yst_cap;
    bool      yst_l1d_dirty;
} mt_v6x_ws_pool_t;

static mt_v6x_ws_pool_t mt_v6x_ws_pool;

static inline void mt_v6x_syncht(void) {
    asm volatile("syncht\n" ::: "memory");
}

#include "hf_v6x_clean.h"

static inline void mt_v6x_dccleaninva_range(const void *ptr, size_t bytes) {
    const uintptr_t p0 = (uintptr_t)ptr & ~(uintptr_t)31u;
    const uintptr_t p1 = (uintptr_t)ptr + bytes;
    for (uintptr_t p = p0; p < p1; p += 32u) {
        asm volatile("dccleaninva(%0)\n" :: "r"(p) : "memory");
    }
}

static uint8_t *mt_v6x_ws_ensure_au8(size_t need_bytes) {
    if (mt_v6x_ws_pool.au8_cap >= need_bytes && mt_v6x_ws_pool.au8_buf != NULL) {
        return mt_v6x_ws_pool.au8_buf;
    }
    const size_t sz = MT_V6X_ALIGN_UP(need_bytes, 128u);
    void *raw = malloc(sz + 128u);
    if (!raw) return NULL;
    if (mt_v6x_ws_pool.au8_raw) free(mt_v6x_ws_pool.au8_raw);
    uintptr_t base = MT_V6X_ALIGN_UP((uintptr_t)raw, 128u);
    mt_v6x_dccleaninva_range((const void *)base, sz);
    mt_v6x_syncht();
    mt_v6x_ws_pool.au8_raw = raw;
    mt_v6x_ws_pool.au8_buf = (uint8_t *)base;
    mt_v6x_ws_pool.au8_cap = sz;
    return mt_v6x_ws_pool.au8_buf;
}

static uint16_t *mt_v6x_ws_ensure_yst(size_t need_bytes) {
    if (mt_v6x_ws_pool.yst_cap >= need_bytes && mt_v6x_ws_pool.yst_buf != NULL) {
        return mt_v6x_ws_pool.yst_buf;
    }
    const size_t sz = MT_V6X_ALIGN_UP(need_bytes + 128u, 128u);
    void *raw = malloc(sz + 128u);
    if (!raw) return NULL;
    if (mt_v6x_ws_pool.yst_raw) free(mt_v6x_ws_pool.yst_raw);
    uintptr_t base = MT_V6X_ALIGN_UP((uintptr_t)raw, 128u);
    mt_v6x_dccleaninva_range((const void *)base, sz);
    mt_v6x_syncht();
    mt_v6x_ws_pool.yst_raw = raw;
    mt_v6x_ws_pool.yst_buf = (uint16_t *)base;
    mt_v6x_ws_pool.yst_cap = sz;
    mt_v6x_ws_pool.yst_l1d_dirty = false;
    return mt_v6x_ws_pool.yst_buf;
}

static bool mt_v6x_wcache_ensure_bufs(mt_v6x_wcache_entry_t *e, uint32_t N) {
    if (e->cap_n >= (size_t)N && e->vh_ddr && e->sc_sh && e->ws_sc) return true;
    const size_t nt = (size_t)(N >> 5);
    const size_t vh_sz = MT_V6X_ALIGN_UP(nt * 512u, 128u);
    const size_t fl_sz = MT_V6X_ALIGN_UP((size_t)N * sizeof(float), 128u);
    const size_t tot   = vh_sz + 2u * fl_sz + 128u;
    void *raw = malloc(tot);
    if (!raw) return false;
    if (e->raw_blk) free(e->raw_blk);
    uintptr_t base = MT_V6X_ALIGN_UP((uintptr_t)raw, 128u);

    mt_v6x_dccleaninva_range((const void *)base, vh_sz + 2u * fl_sz);
    mt_v6x_syncht();
    e->raw_blk = raw;
    e->vh_ddr  = (uint8_t *)base;
    e->sc_sh   = (float *)(base + vh_sz);
    e->ws_sc   = (float *)(base + vh_sz + fl_sz);
    e->cap_n   = (size_t)N;
    e->valid   = false;
    return true;
}

static mt_v6x_wcache_entry_t *mt_v6x_wcache_acquire(
    uint32_t m_idx, const uint8_t *w_ptr, const float *col_scale, const int32_t *col_wsum,
    uint32_t N, uint32_t K, uint32_t w_fmt, const int8_t *lut16, bool is_static,
    const mt_v6x_wcache_entry_t *exclude, bool *hit_out
) {
    *hit_out = false;
    if (!is_static) {
        mt_v6x_wcache_entry_t *e = &mt_v6x_dyn_tmp[m_idx & 1u];
        if (!mt_v6x_wcache_ensure_bufs(e, N)) return NULL;
        e->w_ptr     = w_ptr;
        e->col_scale = col_scale;
        e->col_wsum  = col_wsum;
        e->N         = N;
        e->K         = K;
        e->w_fmt     = w_fmt;
        e->lut16     = lut16;
        e->valid     = false;
        return e;
    }
    const uint32_t tick = ++mt_v6x_wcache_clock;
    uint32_t victim       = (exclude == &mt_v6x_wcache[0]) ? 1u : 0u;
    uint32_t best_lru     = 0xFFFFFFFFu;
    uint32_t reuse_victim = 0xFFFFFFFFu;
    uint32_t reuse_lru    = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < MT_V6X_WCACHE_SLOTS; ++i) {
        mt_v6x_wcache_entry_t *e = &mt_v6x_wcache[i];
        if (e == exclude) continue;
        if (e->valid && e->w_ptr == w_ptr && e->col_scale == col_scale &&
            e->col_wsum == col_wsum && e->N == N && e->K == K &&
            e->w_fmt == w_fmt && e->lut16 == lut16) {
            e->lru_tick = tick;
            *hit_out = true;
            return e;
        }
        if (e->cap_n >= (size_t)N && e->raw_blk != NULL) {
            const uint32_t rk = e->valid ? e->lru_tick : 0u;
            if (reuse_victim == 0xFFFFFFFFu || rk < reuse_lru) {
                reuse_victim = i;
                reuse_lru    = rk;
            }
        }
        if (!e->valid && best_lru != 0u) {
            victim = i;
            best_lru = 0u;
        } else if (e->valid && e->lru_tick < best_lru) {
            victim = i;
            best_lru = e->lru_tick;
        }
    }
    mt_v6x_wcache_entry_t *e = &mt_v6x_wcache[victim];
    if (!mt_v6x_wcache_ensure_bufs(e, N)) {
        if (reuse_victim != 0xFFFFFFFFu) {
            e = &mt_v6x_wcache[reuse_victim];
        } else {
            e = &mt_v6x_dyn_tmp[m_idx & 1u];
            if (!mt_v6x_wcache_ensure_bufs(e, N)) return NULL;
        }
    }
    e->w_ptr     = w_ptr;
    e->col_scale = col_scale;
    e->col_wsum  = col_wsum;
    e->N         = N;
    e->K         = K;
    e->w_fmt     = w_fmt;
    e->lut16     = lut16;
    e->valid     = false;
    e->lru_tick  = tick;
    return e;
}

typedef struct {
    void    *next;
    uint32_t length     : 24;
    uint32_t desc_size  : 2;
    uint32_t dst_comp   : 1;
    uint32_t src_comp   : 1;
    uint32_t dst_bypass : 1;
    uint32_t src_bypass : 1;
    uint32_t order      : 1;
    uint32_t done       : 1;
    uint32_t src;
    uint32_t dst;
} mt_v6x_dma_t0_t;

typedef union {
    mt_v6x_dma_t0_t t0;
    uint32_t        w[8];
} mt_v6x_dma_slot_t;

_Static_assert(sizeof(mt_v6x_dma_t0_t) == 16u, "DMA Type-0 descriptor must be 16B");
_Static_assert(sizeof(mt_v6x_dma_slot_t) == 32u, "DMA slot must be 32B");

static mt_v6x_dma_slot_t mt_v6x_dma_dummy    __attribute__((aligned(64)));
static mt_v6x_dma_slot_t mt_v6x_dma_desc[64] __attribute__((aligned(64)));

static inline uint64_t mt_v6x_pcycles(void) {
#ifdef HF_ON_QURT
    return 0ULL;
#else
    uint64_t c = 0u;
    asm volatile("%0 = pcycle" : "=r"(c));
    return c;
#endif
}

static inline uint32_t mt_v6x_f32_to_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    return u;
}

static inline float mt_v6x_rsqrtf_exact(float x) {
    if (x <= 0.0f) return 0.0f;
    uint32_t i;
    memcpy(&i, &x, 4u);
    i = 0x5f375a86u - (i >> 1);
    float y;
    memcpy(&y, &i, 4u);
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}
static inline bool mt_v6x_isfinite_f32(float x) {
    uint32_t i;
    memcpy(&i, &x, 4u);
    return (i & 0x7F800000u) != 0x7F800000u;
}
static inline int32_t mt_v6x_round_nonneg_i32(float x) {
    return (x <= 0.0f) ? 0 : (int32_t)(x + 0.5f);
}

static inline float mt_v6x_bits_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline uint16_t mt_v6x_f32_to_f16_bits(float f) {
    uint32_t x = 0u;
    memcpy(&x, &f, 4u);
    const uint32_t sign  = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x7F800000u) {
        if (abs_x > 0x7F800000u) return (uint16_t)(sign | 0x7E00u | ((abs_x >> 13) & 0x03FFu));
        return (uint16_t)(sign | 0x7C00u);
    }
    if (abs_x >= 0x47800000u) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (abs_x < 0x38800000u) {
        if (abs_x < 0x33000000u) return (uint16_t)sign;
        const uint32_t exp   = (abs_x >> 23) & 0xFFu;
        const uint32_t mant  = (abs_x & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t half  = 1u << (shift - 1u);
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        uint32_t q = mant >> shift;
        if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
        return (uint16_t)(sign | q);
    }
    uint32_t exp = ((abs_x >> 23) - 112u) & 0xFFu;
    const uint32_t mant = abs_x & 0x007FFFFFu;
    const uint32_t rem  = mant & 0x00001FFFu;
    uint32_t q = mant >> 13;
    if (rem > 0x00001000u || (rem == 0x00001000u && (q & 1u) != 0u)) {
        ++q;
        if (q == 0x0400u) {
            q = 0u;
            ++exp;
            if (exp >= 31u) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | (exp << 10) | q);
}

static inline float mt_v6x_f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    const uint32_t exp  = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t       mant = (uint32_t)h & 0x03FFu;
    uint32_t       u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t e = 113u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1u; --e; }
            mant &= 0x03FFu;
            u = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = (mant == 0u) ? (sign | 0x7F800000u) : (sign | 0x7FC00000u | (mant << 13));
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline size_t mt_v6x_safe_vtcm_limit(uint32_t vtcm_size) {
    if (vtcm_size <= MT_V6X_VTCM_GUARD_BYTES + MT_V6X_VTCM_HEADER_B) return 0u;
    const size_t guarded = (size_t)vtcm_size - (size_t)MT_V6X_VTCM_GUARD_BYTES;
    return MT_V6X_MIN(guarded, (size_t)MT_V6X_VTCM_HARD_CAP_B);
}

static inline size_t mt_v6x_stagger_2k(size_t sz, bool enable) {
    if (!enable || sz == 0u) return sz;
    return ((sz & 2048u) == 0u) ? (sz + 2048u) : sz;
}

static inline uint32_t mt_v6x_udiv32(uint32_t num, uint32_t den) {
    if (den == 0u || num < den) return 0u;
    if (den == 1u) return num;
    uint32_t shift = (uint32_t)(__builtin_clz(den) - __builtin_clz(num));
    uint32_t d = den << shift;
    uint32_t q = 0u;
    for (uint32_t i = 0u; i <= shift; ++i) {
        q <<= 1u;
        if (num >= d) {
            num -= d;
            q |= 1u;
        }
        d >>= 1u;
    }
    return q;
}

static inline uint32_t mt_v6x_umod32(uint32_t num, uint32_t den) {
    return num - mt_v6x_udiv32(num, den) * den;
}

static inline uint32_t mt_v6x_hmx_safe_chunk(const void *a_p, uint32_t a_tb,
                                             const void *b_p, uint32_t b_tb,
                                             uint32_t rem) {
    uint32_t ch = MT_V6X_MIN(rem, 32u);
    const uint32_t a_left = 0x100000u - ((uint32_t)(uintptr_t)a_p & 0xFFFFFu);
    const uint32_t b_left = 0x100000u - ((uint32_t)(uintptr_t)b_p & 0xFFFFFu);
    const uint32_t ca = a_left >> __builtin_ctz(a_tb);
    const uint32_t cb = b_left >> __builtin_ctz(b_tb);
    if (ca < ch) ch = ca;
    if (cb < ch) ch = cb;
    return (ch > 0u) ? ch : 1u;
}

static inline void mt_v6x_hw_dma_begin(uint32_t *cnt) { *cnt = 0u; }

static inline void mt_v6x_hw_dma_push_ex(uint32_t *cnt, uint8_t *vtcm_dst,
                                         const uint8_t *ddr_src, size_t total_bytes,
                                         uint32_t src_bypass, uint32_t max_descs) {
    if (!total_bytes || *cnt >= 64u) return;
    const uint32_t avail  = 64u - *cnt;
    const uint32_t budget = (avail > max_descs) ? max_descs : avail;
    size_t burst = (total_bytes >= 524288u) ? 524288u : total_bytes;
    if (total_bytes > burst * (size_t)budget) {
        burst = MT_V6X_ALIGN_UP((size_t)mt_v6x_udiv32((uint32_t)(total_bytes + (size_t)budget - 1u), budget), 4096u);
        if (burst > 0xFFFF00u) burst = 0xFFFF00u;
    }
    for (size_t off = 0u; off < total_bytes && *cnt < 64u; off += burst) {
        mt_v6x_dma_t0_t *cur = &mt_v6x_dma_desc[(*cnt)++].t0;
        cur->next       = NULL;
        cur->length     = (uint32_t)MT_V6X_MIN(burst, total_bytes - off);
        cur->desc_size  = 0u;
        cur->dst_comp   = 0u;
        cur->src_comp   = 0u;
        cur->dst_bypass = 0u;
        cur->src_bypass = src_bypass & 1u;
        cur->order      = 0u;
        cur->done       = 0u;
        cur->src        = (uint32_t)(uintptr_t)(ddr_src + off);
        cur->dst        = (uint32_t)(uintptr_t)(vtcm_dst + off);
    }
}

static inline void mt_v6x_hw_dma_commit(uint32_t *cnt) {
    const uint32_t n = *cnt;
    if (!n) return;
    for (uint32_t i = 0u; i + 1u < n; ++i) {
        mt_v6x_dma_desc[i].t0.next = &mt_v6x_dma_desc[i + 1u].t0;
    }

    mt_v6x_dma_desc[n - 1u].t0.order = 1u;
    mt_v6x_dma_dummy.t0.next = NULL;
    mt_v6x_dma_dummy.w[1] = 0x80000000u;

    asm volatile(" release(%0):at" :: "r"(&mt_v6x_dma_desc[0]) : "memory");
    asm volatile(" dmlink(%0, %1)" :: "r"(&mt_v6x_dma_dummy.t0), "r"(&mt_v6x_dma_desc[0].t0) : "memory");
}

static inline void mt_v6x_hw_dma_wait(uint32_t *cnt) {
    if (!*cnt) return;
    unsigned int r = 0u;
    MT_S_TIMED(8, MT_S_T_HDMA, asm volatile(" %0 = dmwait" : "=r"(r) :: "memory"));
    (void)r;
    mt_v6x_syncht();
    *cnt = 0u;
}

static inline bool mt_v6x_hw_dma_poll_done(uint32_t *cnt) {
    const uint32_t n = *cnt;
    if (n == 0u) return true;
    unsigned int r = 0u;
    asm volatile(" %0 = dmpoll" : "=r"(r) :: "memory");
    (void)r;
    const volatile mt_v6x_dma_t0_t *last = &mt_v6x_dma_desc[n - 1u].t0;
    if (last->done) {
        mt_v6x_hw_dma_wait(cnt);
        return true;
    }
    return false;
}

static inline void mt_v6x_l2fetch_1d(const void *p, uint32_t bytes) {
    if (!bytes) return;
    const uint32_t w = (bytes > 65535u) ? 65535u : bytes;
    const uint64_t ctl = ((uint64_t)w << 32) | ((uint64_t)w << 16) | 1ULL;
    asm volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctl));
}

static inline HVX_Vector mt_v6x_vsplat_f32(float f) {
    return Q6_V_vsplat_R((int32_t)mt_v6x_f32_to_bits(f));
}

static inline HVX_Vector mt_v6x_vsplat_f16(float f) {
    return Q6_Vh_vsplat_R((int32_t)mt_v6x_f32_to_f16_bits(f));
}

static inline HVX_Vector mt_v6x_load_u(const void *ptr) {
    const uintptr_t addr = (uintptr_t)ptr;
    const HVX_Vector *p = (const HVX_Vector *)(addr & ~(uintptr_t)127u);
    const unsigned int rem = (unsigned int)(addr & 127u);
    if (rem == 0u) return p[0];
    return Q6_V_valign_VVR(p[1], p[0], rem);
}

static inline void mt_v6x_store_u(void *ptr, HVX_Vector v) {
    const uintptr_t addr = (uintptr_t)ptr;
    if ((addr & 127u) == 0u) {
        *(HVX_Vector *)ptr = v;
    } else {
        *(HVX_UVector *)ptr = v;
    }
}

static inline HVX_VectorPair mt_v6x_seq_f16_to_f32pair(HVX_Vector v_seq) {
    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_seq), Q6_Vh_vsplat_R(0x3C00));
}

static inline HVX_Vector mt_v6x_f32pair_to_seq_f16(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector v_max = mt_v6x_vsplat_f32(65504.0f);
    const HVX_Vector v_min = mt_v6x_vsplat_f32(-65504.0f);
    v0 = Q6_Vsf_vmax_VsfVsf(v_min, Q6_Vsf_vmin_VsfVsf(v_max, v0));
    v1 = Q6_Vsf_vmax_VsfVsf(v_min, Q6_Vsf_vmin_VsfVsf(v_max, v1));
#if (__HVX_ARCH__ >= 81)

    return Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(v0, v1));
#else
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v0, z);
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v1, z);
    return Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));
#endif
}

static inline HVX_VectorPair mt_v6x_seq_bf16_to_f32pair(HVX_Vector v_bf16) {
    return Q6_W_vshuff_VVR(v_bf16, Q6_V_vzero(), -2);
}

static inline HVX_Vector mt_v6x_f32pair_to_seq_bf16_rne(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector v_half = Q6_V_vsplat_R(0x8000);
    return Q6_Vh_vpacko_VwVw(Q6_Vw_vadd_VwVw(v1, v_half), Q6_Vw_vadd_VwVw(v0, v_half));
}

static inline HVX_Vector mt_v6x_f32pair_to_hmx_f16(HVX_Vector v_even, HVX_Vector v_odd) {
    const HVX_Vector v_max = mt_v6x_vsplat_f32(65504.0f);
    const HVX_Vector v_min = mt_v6x_vsplat_f32(-65504.0f);
    v_even = Q6_Vsf_vmax_VsfVsf(v_min, Q6_Vsf_vmin_VsfVsf(v_max, v_even));
    v_odd  = Q6_Vsf_vmax_VsfVsf(v_min, Q6_Vsf_vmin_VsfVsf(v_max, v_odd));
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v_even, z);
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v_odd, z);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
}

static inline HVX_VectorPair mt_v6x_hmx_f16_to_f32pair(HVX_Vector v_tile) {
    return Q6_Wsf_vmpy_VhfVhf(v_tile, Q6_Vh_vsplat_R(0x3C00));
}

static inline void mt_v6x_hot_pow2_from_max_u(uint32_t max_u, float *out_sc, float *out_inv) {
    const uint32_t exp8 = (max_u >> 23) & 0xFFu;
    if (exp8 < 20u || exp8 == 0xFFu) {
        *out_sc  = 0.0f;
        *out_inv = 0.0f;
        return;
    }
    int32_t sh = (int32_t)exp8 - 128;
    if (sh > 60)  sh = 60;
    if (sh < -60) sh = -60;
    *out_sc  = mt_v6x_bits_to_f32((uint32_t)(127 + sh) << 23);
    *out_inv = mt_v6x_bits_to_f32((uint32_t)(127 - sh) << 23);
}

static inline float mt_v6x_hsum_f32(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(v, 0));
}

static inline float mt_v6x_hmin_f32(HVX_Vector v) {
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(v, 0));
}

static inline float mt_v6x_hmax_f32(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(v, 0));
}

static inline void mt_v6x_hsum4_sf(
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
    float *o0, float *o1, float *o2, float *o3
) {
    const HVX_VectorPair p01 = Q6_W_vdeal_VVR(v1, v0, -4);
    const HVX_VectorPair p23 = Q6_W_vdeal_VVR(v3, v2, -4);
    const HVX_Vector s01 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
    const HVX_Vector s23 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(p23), Q6_V_hi_W(p23));
    const HVX_VectorPair p = Q6_W_vdeal_VVR(s23, s01, -4);
    HVX_Vector s = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p));
    s = Q6_Vsf_vadd_VsfVsf(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vsf_vadd_VsfVsf(s, Q6_V_vror_VR(s,  8));
    s = Q6_Vsf_vadd_VsfVsf(s, Q6_V_vror_VR(s,  4));
    *o0 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s,  0));
    *o1 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s, 32));
    *o2 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s, 64));
    *o3 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s, 96));
}

static inline void mt_v6x_hsum4_qf32(
    HVX_Vector q0, HVX_Vector q1, HVX_Vector q2, HVX_Vector q3,
    float *o0, float *o1, float *o2, float *o3
) {
    const HVX_VectorPair p01 = Q6_W_vdeal_VVR(q1, q0, -4);
    const HVX_VectorPair p23 = Q6_W_vdeal_VVR(q3, q2, -4);
    const HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
    const HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p23), Q6_V_hi_W(p23));
    const HVX_VectorPair p = Q6_W_vdeal_VVR(s23, s01, -4);
    HVX_Vector s = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p), Q6_V_hi_W(p));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s,  8));
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_V_vror_VR(s,  4));
    const HVX_Vector sf = Q6_Vsf_equals_Vqf32(s);
    *o0 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(sf,  0));
    *o1 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(sf, 32));
    *o2 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(sf, 64));
    *o3 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(sf, 96));
}

static inline void mt_v6x_hmin4_f32(
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
    float *o0, float *o1, float *o2, float *o3
) {
    const HVX_VectorPair p01 = Q6_W_vdeal_VVR(v1, v0, -4);
    const HVX_VectorPair p23 = Q6_W_vdeal_VVR(v3, v2, -4);
    const HVX_Vector s01 = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
    const HVX_Vector s23 = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(p23), Q6_V_hi_W(p23));
    const HVX_VectorPair p = Q6_W_vdeal_VVR(s23, s01, -4);
    HVX_Vector s = Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p));
    s = Q6_Vsf_vmin_VsfVsf(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vsf_vmin_VsfVsf(s, Q6_V_vror_VR(s,  8));
    s = Q6_Vsf_vmin_VsfVsf(s, Q6_V_vror_VR(s,  4));
    *o0 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s,  0));
    *o1 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s, 32));
    *o2 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s, 64));
    *o3 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s, 96));
}

static inline void mt_v6x_hmax4_f32(
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
    float *o0, float *o1, float *o2, float *o3
) {
    const HVX_VectorPair p01 = Q6_W_vdeal_VVR(v1, v0, -4);
    const HVX_VectorPair p23 = Q6_W_vdeal_VVR(v3, v2, -4);
    const HVX_Vector s01 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
    const HVX_Vector s23 = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p23), Q6_V_hi_W(p23));
    const HVX_VectorPair p = Q6_W_vdeal_VVR(s23, s01, -4);
    HVX_Vector s = Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p));
    s = Q6_Vsf_vmax_VsfVsf(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vsf_vmax_VsfVsf(s, Q6_V_vror_VR(s,  8));
    s = Q6_Vsf_vmax_VsfVsf(s, Q6_V_vror_VR(s,  4));
    *o0 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s,  0));
    *o1 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s, 32));
    *o2 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s, 64));
    *o3 = mt_v6x_bits_to_f32((uint32_t)Q6_R_vextract_VR(s, 96));
}

static inline uint16_t mt_v6x_hmax_u16(HVX_Vector v) {
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 2));
    return (uint16_t)((uint32_t)Q6_R_vextract_VR(v, 0) & 0xFFFFu);
}

static inline uint32_t mt_v6x_hmax_u32(HVX_Vector v) {
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vmax_VwVw(v, Q6_V_vror_VR(v, 4));
    return (uint32_t)Q6_R_vextract_VR(v, 0);
}

static inline float mt_v6x_hmin_f16(HVX_Vector v) {
    v = Q6_Vhf_vmin_VhfVhf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vhf_vmin_VhfVhf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vhf_vmin_VhfVhf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vhf_vmin_VhfVhf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vhf_vmin_VhfVhf(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vhf_vmin_VhfVhf(v, Q6_V_vror_VR(v, 2));
    return mt_v6x_f16_bits_to_f32((uint16_t)((uint32_t)Q6_R_vextract_VR(v, 0) & 0xFFFFu));
}

static inline float mt_v6x_hmax_f16(HVX_Vector v) {
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 4));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 2));
    return mt_v6x_f16_bits_to_f32((uint16_t)((uint32_t)Q6_R_vextract_VR(v, 0) & 0xFFFFu));
}

#define MT_V6X_FWHT32_QF16_STAGE(a0, a1, s_bytes) do {                                   \
    HVX_VectorPair _e = Q6_W_vdeal_VVR((a1), (a0), -(s_bytes));                          \
    HVX_Vector _s = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_V_lo_W(_e), Q6_V_hi_W(_e));              \
    HVX_Vector _d = Q6_Vqf16_vsub_Vqf16Vqf16(Q6_V_lo_W(_e), Q6_V_hi_W(_e));              \
    HVX_VectorPair _o = Q6_W_vshuff_VVR(_d, _s, -(s_bytes));                             \
    (a0) = Q6_V_lo_W(_o); (a1) = Q6_V_hi_W(_o);                                          \
} while (0)

static inline void mt_v6x_fwht32_f16_x2(HVX_Vector *pv0, HVX_Vector *pv1) {
    HVX_VectorPair e0 = Q6_W_vdeal_VVR(*pv1, *pv0, -2);
    HVX_Vector s0 = Q6_Vqf16_vadd_VhfVhf(Q6_V_lo_W(e0), Q6_V_hi_W(e0));
    HVX_Vector d0 = Q6_Vqf16_vsub_VhfVhf(Q6_V_lo_W(e0), Q6_V_hi_W(e0));
    HVX_VectorPair o0 = Q6_W_vshuff_VVR(d0, s0, -2);
    HVX_Vector a0 = Q6_V_lo_W(o0), a1 = Q6_V_hi_W(o0);
    MT_V6X_FWHT32_QF16_STAGE(a0, a1, 4);
    MT_V6X_FWHT32_QF16_STAGE(a0, a1, 8);
    MT_V6X_FWHT32_QF16_STAGE(a0, a1, 16);
    MT_V6X_FWHT32_QF16_STAGE(a0, a1, 32);
    *pv0 = Q6_Vhf_equals_Vqf16(a0);
    *pv1 = Q6_Vhf_equals_Vqf16(a1);
}

static inline HVX_Vector mt_v6x_sf_to_qf32(HVX_Vector v) {
#if (__HVX_ARCH__ >= 81)
    return Q6_Vqf32_equals_Vsf(v);
#else
    return Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vzero());
#endif
}

#define MT_V6X_FWHT32_QF32_STAGE(v0, v1, v2, v3, s_bytes) do {                           \
    HVX_VectorPair _e0 = Q6_W_vdeal_VVR((v1), (v0), -(s_bytes));                         \
    HVX_VectorPair _e1 = Q6_W_vdeal_VVR((v3), (v2), -(s_bytes));                         \
    HVX_Vector _s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0));           \
    HVX_Vector _d0 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0));           \
    HVX_Vector _s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(_e1), Q6_V_hi_W(_e1));           \
    HVX_Vector _d1 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(_e1), Q6_V_hi_W(_e1));           \
    HVX_VectorPair _o0 = Q6_W_vshuff_VVR(_d0, _s0, -(s_bytes));                          \
    HVX_VectorPair _o1 = Q6_W_vshuff_VVR(_d1, _s1, -(s_bytes));                          \
    (v0) = Q6_V_lo_W(_o0); (v1) = Q6_V_hi_W(_o0);                                        \
    (v2) = Q6_V_lo_W(_o1); (v3) = Q6_V_hi_W(_o1);                                        \
} while (0)

#define MT_V6X_FWHT32_QF32_STAGE2(v0, v1, s_bytes) do {                                  \
    HVX_VectorPair _e0 = Q6_W_vdeal_VVR((v1), (v0), -(s_bytes));                         \
    HVX_Vector _s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0));           \
    HVX_Vector _d0 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0));           \
    HVX_VectorPair _o0 = Q6_W_vshuff_VVR(_d0, _s0, -(s_bytes));                          \
    (v0) = Q6_V_lo_W(_o0); (v1) = Q6_V_hi_W(_o0);                                        \
} while (0)

static inline void mt_v6x_fwht32_qf32_to_sf_x2(HVX_Vector *v0, HVX_Vector *v1) {
    HVX_Vector a0 = *v0, a1 = *v1;
    MT_V6X_FWHT32_QF32_STAGE2(a0, a1, 4);
    MT_V6X_FWHT32_QF32_STAGE2(a0, a1, 8);
    MT_V6X_FWHT32_QF32_STAGE2(a0, a1, 16);
    MT_V6X_FWHT32_QF32_STAGE2(a0, a1, 32);
    MT_V6X_FWHT32_QF32_STAGE2(a0, a1, 64);
    *v0 = Q6_Vsf_equals_Vqf32(a0);
    *v1 = Q6_Vsf_equals_Vqf32(a1);
}

static inline void mt_v6x_fwht32_qf32_to_sf_x4(HVX_Vector *v0, HVX_Vector *v1,
                                               HVX_Vector *v2, HVX_Vector *v3) {
    HVX_Vector a0 = *v0, a1 = *v1, a2 = *v2, a3 = *v3;
    MT_V6X_FWHT32_QF32_STAGE(a0, a1, a2, a3, 4);
    MT_V6X_FWHT32_QF32_STAGE(a0, a1, a2, a3, 8);
    MT_V6X_FWHT32_QF32_STAGE(a0, a1, a2, a3, 16);
    MT_V6X_FWHT32_QF32_STAGE(a0, a1, a2, a3, 32);
    MT_V6X_FWHT32_QF32_STAGE(a0, a1, a2, a3, 64);
    *v0 = Q6_Vsf_equals_Vqf32(a0);
    *v1 = Q6_Vsf_equals_Vqf32(a1);
    *v2 = Q6_Vsf_equals_Vqf32(a2);
    *v3 = Q6_Vsf_equals_Vqf32(a3);
}

static inline void mt_v6x_fwht32_f32_x4(HVX_Vector *v0, HVX_Vector *v1,
                                        HVX_Vector *v2, HVX_Vector *v3) {
    HVX_VectorPair e0 = Q6_W_vdeal_VVR(*v1, *v0, -4);
    HVX_VectorPair e1 = Q6_W_vdeal_VVR(*v3, *v2, -4);
    HVX_Vector s0 = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(e0), Q6_V_hi_W(e0));
    HVX_Vector d0 = Q6_Vqf32_vsub_VsfVsf(Q6_V_lo_W(e0), Q6_V_hi_W(e0));
    HVX_Vector s1 = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(e1), Q6_V_hi_W(e1));
    HVX_Vector d1 = Q6_Vqf32_vsub_VsfVsf(Q6_V_lo_W(e1), Q6_V_hi_W(e1));
    HVX_VectorPair o0 = Q6_W_vshuff_VVR(d0, s0, -4);
    HVX_VectorPair o1 = Q6_W_vshuff_VVR(d1, s1, -4);
    HVX_Vector a0 = Q6_V_lo_W(o0), a1 = Q6_V_hi_W(o0);
    HVX_Vector a2 = Q6_V_lo_W(o1), a3 = Q6_V_hi_W(o1);
    MT_V6X_FWHT32_QF32_STAGE(a0, a1, a2, a3, 8);
    MT_V6X_FWHT32_QF32_STAGE(a0, a1, a2, a3, 16);
    MT_V6X_FWHT32_QF32_STAGE(a0, a1, a2, a3, 32);
    MT_V6X_FWHT32_QF32_STAGE(a0, a1, a2, a3, 64);
    *v0 = Q6_Vsf_equals_Vqf32(a0);
    *v1 = Q6_Vsf_equals_Vqf32(a1);
    *v2 = Q6_Vsf_equals_Vqf32(a2);
    *v3 = Q6_Vsf_equals_Vqf32(a3);
}

static inline void mt_v6x_pack_4x64_qf_to_vtcm(
    uint8_t *dst_tile_rg,
    uint8_t *ddr_tile_rg,
    HVX_Vector y0, HVX_Vector y1, HVX_Vector y2, HVX_Vector y3,
    const HVX_Vector inv[4], const HVX_Vector off[4]
) {
    const HVX_Vector v_lo = Q6_Vh_vsplat_R(0x6000);
    const HVX_Vector v_hi = Q6_Vh_vsplat_R(0x61FE);
    HVX_Vector a0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(y0, inv[0]), off[0]));
    HVX_Vector a1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(y1, inv[1]), off[1]));
    HVX_Vector a2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(y2, inv[2]), off[2]));
    HVX_Vector a3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(y3, inv[3]), off[3]));
    a0 = Q6_Vuh_vlsr_VuhR(Q6_Vhf_vmax_VhfVhf(v_lo, Q6_Vhf_vmin_VhfVhf(v_hi, a0)), 1);
    a1 = Q6_Vuh_vlsr_VuhR(Q6_Vhf_vmax_VhfVhf(v_lo, Q6_Vhf_vmin_VhfVhf(v_hi, a1)), 1);
    a2 = Q6_Vuh_vlsr_VuhR(Q6_Vhf_vmax_VhfVhf(v_lo, Q6_Vhf_vmin_VhfVhf(v_hi, a2)), 1);
    a3 = Q6_Vuh_vlsr_VuhR(Q6_Vhf_vmax_VhfVhf(v_lo, Q6_Vhf_vmin_VhfVhf(v_hi, a3)), 1);
    const HVX_VectorPair w = Q6_W_vshuff_VVR(Q6_Vb_vshuffe_VbVb(a3, a2),
                                             Q6_Vb_vshuffe_VbVb(a1, a0), -2);
    *(HVX_Vector *)(dst_tile_rg + 0u)    = Q6_V_lo_W(w);
    *(HVX_Vector *)(dst_tile_rg + 2048u) = Q6_V_hi_W(w);
    if (ddr_tile_rg) {
        *(HVX_Vector *)(ddr_tile_rg + 0u)    = Q6_V_lo_W(w);
        *(HVX_Vector *)(ddr_tile_rg + 2048u) = Q6_V_hi_W(w);
    }
}

static inline HVX_Vector mt_v6x_quant_4vec_f32_to_u8_rne_rsf(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    int32_t inv_bits, HVX_Vector v_mzp
) {
    const HVX_Vector v_mb = Q6_V_vsplat_R(0x4B400000);
    HVX_Vector q0 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(x0, inv_bits), v_mzp)), v_mb);
    HVX_Vector q1 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(x1, inv_bits), v_mzp)), v_mb);
    HVX_Vector q2 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(x2, inv_bits), v_mzp)), v_mb);
    HVX_Vector q3 = Q6_Vw_vsub_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(x3, inv_bits), v_mzp)), v_mb);
    return Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q3, q2), Q6_Vh_vpack_VwVw_sat(q1, q0));
}

static inline HVX_Vector mt_v6x_quant_4vec_f32_to_u8_rsf(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    int32_t inv_bits, HVX_Vector v_zpp
) {
    const HVX_Vector vz = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(x0, inv_bits), v_zpp))));
    HVX_Vector q1 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(x1, inv_bits), v_zpp))));
    HVX_Vector q2 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(x2, inv_bits), v_zpp))));
    HVX_Vector q3 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(x3, inv_bits), v_zpp))));
    return Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q3, q2), Q6_Vh_vpack_VwVw_sat(q1, q0));
}

static inline HVX_Vector mt_v6x_quant_4vec_f32_to_u8(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_invs, HVX_Vector v_zpp
) {
    const HVX_Vector vz = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x0, v_invs), v_zpp))));
    HVX_Vector q1 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x1, v_invs), v_zpp))));
    HVX_Vector q2 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x2, v_invs), v_zpp))));
    HVX_Vector q3 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x3, v_invs), v_zpp))));
    return Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q3, q2), Q6_Vh_vpack_VwVw_sat(q1, q0));
}

static inline void mt_v6x_pack_4rows_u8_k128(
    uint8_t *dst_4tiles, uint8_t *ddr_4tiles, uint32_t rg,
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3
) {
    HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
    HVX_VectorPair p23 = Q6_W_vshuff_VVR(v3, v2, -1);
    HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -2);
    HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -2);
    const size_t off = (size_t)rg * 128u;
    *(HVX_Vector *)(dst_4tiles + 0u * 2048u + off) = Q6_V_lo_W(q01);
    *(HVX_Vector *)(dst_4tiles + 1u * 2048u + off) = Q6_V_hi_W(q01);
    *(HVX_Vector *)(dst_4tiles + 2u * 2048u + off) = Q6_V_lo_W(q23);
    *(HVX_Vector *)(dst_4tiles + 3u * 2048u + off) = Q6_V_hi_W(q23);
    if (ddr_4tiles) {
        *(HVX_Vector *)(ddr_4tiles + 0u * 2048u + off) = Q6_V_lo_W(q01);
        *(HVX_Vector *)(ddr_4tiles + 1u * 2048u + off) = Q6_V_hi_W(q01);
        *(HVX_Vector *)(ddr_4tiles + 2u * 2048u + off) = Q6_V_lo_W(q23);
        *(HVX_Vector *)(ddr_4tiles + 3u * 2048u + off) = Q6_V_hi_W(q23);
    }
}

static inline void mt_v6x_unpack_2bank_rg(
    HVX_Vector v_hi_u8, HVX_Vector v_lo_u8,
    HVX_Vector *r0, HVX_Vector *r1, HVX_Vector *r2, HVX_Vector *r3
) {
    const HVX_Vector v_x80 = Q6_Vb_vsplat_R(0x80);
    const HVX_VectorPair p = Q6_Wb_vshuffoe_VbVb(Q6_V_vxor_VV(v_hi_u8, v_x80), v_lo_u8);
    const HVX_VectorPair u02 = Q6_Ww_vunpack_Vh(Q6_Vh_vdeal_Vh(Q6_V_lo_W(p)));
    const HVX_VectorPair u13 = Q6_Ww_vunpack_Vh(Q6_Vh_vdeal_Vh(Q6_V_hi_W(p)));
    *r0 = Q6_V_lo_W(u02); *r2 = Q6_V_hi_W(u02);
    *r1 = Q6_V_lo_W(u13); *r3 = Q6_V_hi_W(u13);
}

static inline void mt_v6x_unpack_4bank_rg(
    HVX_Vector vb3, HVX_Vector vb2, HVX_Vector vb1, HVX_Vector vb0,
    HVX_Vector *r0, HVX_Vector *r1, HVX_Vector *r2, HVX_Vector *r3
) {
    HVX_VectorPair pl  = Q6_W_vshuff_VVR(vb1, vb0, -1);
    HVX_VectorPair ph  = Q6_W_vshuff_VVR(vb3, vb2, -1);
    HVX_VectorPair w01 = Q6_W_vshuff_VVR(Q6_V_lo_W(ph), Q6_V_lo_W(pl), -2);
    HVX_VectorPair w23 = Q6_W_vshuff_VVR(Q6_V_hi_W(ph), Q6_V_hi_W(pl), -2);
    HVX_VectorPair d01 = Q6_W_vdeal_VVR(Q6_V_hi_W(w01), Q6_V_lo_W(w01), -4);
    HVX_VectorPair d23 = Q6_W_vdeal_VVR(Q6_V_hi_W(w23), Q6_V_lo_W(w23), -4);
    HVX_VectorPair r02 = Q6_W_vdeal_VVR(Q6_V_lo_W(d23), Q6_V_lo_W(d01), -4);
    HVX_VectorPair r13 = Q6_W_vdeal_VVR(Q6_V_hi_W(d23), Q6_V_hi_W(d01), -4);
    *r0 = Q6_V_lo_W(r02); *r1 = Q6_V_lo_W(r13);
    *r2 = Q6_V_hi_W(r02); *r3 = Q6_V_hi_W(r13);
}

static inline void mt_v6x_silu_sf_to_qf32_x2(HVX_Vector *px0, HVX_Vector *px1) {
    const int32_t    k_nlog2e = (int32_t)mt_v6x_f32_to_bits(-1.4426950408889634f);
    const HVX_Vector v_lo     = mt_v6x_vsplat_f32(-100.0f);
    const HVX_Vector v_hi     = mt_v6x_vsplat_f32(100.0f);
    const HVX_Vector v_magic  = mt_v6x_vsplat_f32(12582912.0f);
    const HVX_Vector v_mbias  = Q6_V_vsplat_R(0x4B3FFF81);
    const HVX_Vector v_c3_qf  = mt_v6x_sf_to_qf32(mt_v6x_vsplat_f32(0.0558755733f));
    const HVX_Vector v_c2     = mt_v6x_vsplat_f32(0.2422948331f);
    const HVX_Vector v_c1     = mt_v6x_vsplat_f32(0.6931272745f);
    const HVX_Vector v_c0     = mt_v6x_vsplat_f32(0.9999482036f);
    const HVX_Vector v_one    = mt_v6x_vsplat_f32(1.0f);

    HVX_Vector x0 = *px0, x1 = *px1;
    HVX_Vector z0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(x0, k_nlog2e))));
    HVX_Vector z1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(x1, k_nlog2e))));

    HVX_Vector t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(z0, v_magic));
    HVX_Vector t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(z1, v_magic));

    HVX_Vector f0 = Q6_Vqf32_vsub_VsfVsf(z0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t0, v_magic)));
    HVX_Vector f1 = Q6_Vqf32_vsub_VsfVsf(z1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t1, v_magic)));

    HVX_Vector p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f0, v_c3_qf), v_c2);
    HVX_Vector p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(f1, v_c3_qf), v_c2);
    p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_c1);
    p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_c1);
    p0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p0, f0), v_c0);
    p1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p1, f1), v_c0);

    HVX_Vector d0_qf = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p0), Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(t0, v_mbias), 23)), v_one);
    HVX_Vector d1_qf = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(p1), Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(t1, v_mbias), 23)), v_one);
    HVX_Vector d0 = Q6_Vsf_equals_Vqf32(d0_qf);
    HVX_Vector d1 = Q6_Vsf_equals_Vqf32(d1_qf);

    const HVX_Vector v_rcpm   = Q6_V_vsplat_R((int32_t)0x7EF127EAu);
    const HVX_Vector v_two_qf = mt_v6x_sf_to_qf32(mt_v6x_vsplat_f32(2.0f));
    HVX_Vector y0 = Q6_Vw_vsub_VwVw(v_rcpm, d0);
    HVX_Vector y1 = Q6_Vw_vsub_VwVw(v_rcpm, d1);

    HVX_Vector y0_qf = Q6_Vqf32_vmpy_VsfVsf(y0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_VsfVsf(d0, y0))));
    HVX_Vector y1_qf = Q6_Vqf32_vmpy_VsfVsf(y1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v_two_qf, Q6_Vqf32_vmpy_VsfVsf(d1, y1))));

    *px0 = Q6_Vqf32_vmpy_VsfVsf(x0, Q6_Vsf_equals_Vqf32(y0_qf));
    *px1 = Q6_Vqf32_vmpy_VsfVsf(x1, Q6_Vsf_equals_Vqf32(y1_qf));
}

static inline void mt_v6x_silu_f32_x4(HVX_Vector *px0, HVX_Vector *px1,
                                      HVX_Vector *px2, HVX_Vector *px3) {
    mt_v6x_silu_sf_to_qf32_x2(px0, px1);
    mt_v6x_silu_sf_to_qf32_x2(px2, px3);
    *px0 = Q6_Vsf_equals_Vqf32(*px0);
    *px1 = Q6_Vsf_equals_Vqf32(*px1);
    *px2 = Q6_Vsf_equals_Vqf32(*px2);
    *px3 = Q6_Vsf_equals_Vqf32(*px3);
}

static inline void mt_v6x_hmx_init_scale_int(uint8_t *scl_256b, uint32_t sh) {
    volatile uint32_t *p = (volatile uint32_t *)scl_256b;
    const uint32_t w = (sh << 10);
    for (uint32_t i = 0u; i < 32u; ++i) { p[i] = w; p[32u + i] = 0u; }
}

static inline void mt_v6x_hmx_init_scale_f16_uniform(uint8_t *scl_256b, uint16_t f16_val) {
    volatile uint32_t *p = (volatile uint32_t *)scl_256b;
    for (uint32_t i = 0u; i < 32u; ++i) { p[i] = (uint32_t)f16_val; p[32u + i] = 0u; }
}

static inline void mt_v6x_hmx_kloop_hf(const uint8_t *ap, const uint8_t *bp, uint32_t kt_hot) {
    uint32_t rem = kt_hot;
    while (rem > 0u) {
        const uint32_t ch  = mt_v6x_hmx_safe_chunk(ap, 2048u, bp, 2048u, rem);
        const uint32_t rng = 2048u * ch - 1u;
        asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                     :: "r"(rng), "r"(ap), "r"(bp) : "memory");
        ap += (size_t)ch * 2048u;
        bp += (size_t)ch * 2048u;
        rem -= ch;
    }
}

static inline void mt_v6x_hmx_setup_4bank(const uint8_t *s0, const uint8_t *s1,
                                          const uint8_t *s2, const uint8_t *s3) {
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s0 | 0u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s1 | 1u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s2 | 2u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s3 | 3u) : "memory");
    asm volatile("mxclracc\n" ::: "memory");
}

static inline void mt_v6x_hmx_load_bias_2bank(const uint8_t *h_512b) {
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)h_512b | 0u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(h_512b + 256u) | 1u) : "memory");
}

static inline void mt_v6x_hmx_kloop(const uint8_t *ap, const uint8_t *bp,
                                    uint32_t kt, uint32_t w_btb, bool is_int4) {
    uint32_t rem = kt;
    while (rem > 0u) {
        const uint32_t ch = mt_v6x_hmx_safe_chunk(ap, 2048u, bp, w_btb, rem);
        const uint32_t ra = 2048u * ch - 1u;
        const uint32_t rb = w_btb * ch - 1u;
        if (is_int4) {
            asm volatile("{\n activation.ub = mxmem(%2, %0):deep\n weight.n = mxmem(%3, %1)\n}\n"
                         :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
        } else {
            asm volatile("{\n activation.ub = mxmem(%2, %0):deep\n weight.b = mxmem(%3, %1)\n}\n"
                         :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
        }
        ap += (size_t)ch * 2048u;
        bp += (size_t)ch * w_btb;
        rem -= ch;
    }
}

static inline void mt_v6x_hmx_drain_2bank(uint8_t *o) {
    const uint32_t r0 = MT_V6X_CVT_2B_HI_RETAIN, r1 = MT_V6X_CVT_2B_LO_CLEAR, z = 0u;
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r0) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 0u),    "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r1) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 2048u), "r"(z) : "memory");
}

static inline void mt_v6x_hmx_drain_4bank(uint8_t *o) {
    const uint32_t r0 = MT_V6X_CVT_B0_RETAIN, r1 = MT_V6X_CVT_B1_RETAIN;
    const uint32_t r2 = MT_V6X_CVT_B2_RETAIN, r3 = MT_V6X_CVT_B3_CLEAR, z = 0u;
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r0) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 0u),    "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r1) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 2048u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r2) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 4096u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r3) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 6144u), "r"(z) : "memory");
}

typedef struct {
    uint32_t slots;
    uint32_t va_slots;
    uint32_t bn;
    uint32_t vc_bn;
    uint32_t vc_m;
    uint32_t vc_depth;
    uint32_t n_waves;
    uint32_t n_chunks;
    uint32_t weight_passes;
    size_t   va_slot_b;
    size_t   vb_one_b;
    size_t   vh_one_b;
    size_t   vc_one_b;
    size_t   vc_hold_one_b;
    size_t   vy_slot_b;
    size_t   va_hot_slot_b;
    size_t   vb_hot_one_b;
    size_t   vc_hot_one_b;
    uint32_t vc_hot_cnt;
    size_t   vtcm_used;
    size_t   vtcm_limit;
    bool     weight_res;
    bool     use_vy_vtcm;
    bool     use_stagger;
    bool     use_2bank;
    bool     vh_resident;
    bool     use_paired_hold;
    bool     use_hot_wave;
    bool     ws_1pass;
} mt_v6x_plan_t;

static inline size_t mt_v6x_calc_vc_one_bytes(uint32_t vc_m, uint32_t vc_bn, bool use_2bank) {
    if (use_2bank) {

        const size_t sz_2b = (size_t)vc_m * (size_t)vc_bn * 4096u;
        const size_t sz_fb = (size_t)vc_bn * 8192u;
        return MT_V6X_ALIGN_UP(MT_V6X_MAX(sz_2b, sz_fb), 2048u);
    }
    return MT_V6X_ALIGN_UP((size_t)vc_m * (size_t)vc_bn * 8192u, 2048u);
}

static inline size_t mt_v6x_calc_vtcm_bytes(
    uint32_t slots, uint32_t vc_bn, uint32_t vc_m, uint32_t vc_depth,
    uint32_t nw, size_t va_slot_b, size_t vb_one_b, size_t vh_one_b,
    size_t vc_hold_one_b, size_t vy_slot_b,
    size_t va_hot_slot_b, size_t vb_hot_one_b, size_t vc_hot_one_b, uint32_t vc_hot_cnt,
    bool single_vb, bool single_vh, bool use_vy_vtcm, bool use_stagger,
    bool use_2bank, bool use_paired_hold
) {
    const size_t sz_va  = (size_t)slots * va_slot_b;
    const size_t sz_vy  = use_vy_vtcm ? ((size_t)slots * vy_slot_b) : 0u;
    const size_t vb_grp = (size_t)nw * vb_one_b;
    const size_t sz_vb  = single_vb ? vb_grp : (mt_v6x_stagger_2k(vb_grp, use_stagger) + vb_grp);
    const size_t vh_grp = (size_t)nw * vh_one_b;
    const size_t sz_vh  = use_2bank ? (single_vh ? vh_grp : (2u * vh_grp)) : 0u;
    const size_t sz_vch = use_paired_hold ? (mt_v6x_stagger_2k(vc_hold_one_b, use_stagger) + vc_hold_one_b) : 0u;
    const size_t vc_one = mt_v6x_calc_vc_one_bytes(vc_m, vc_bn, use_2bank);
    const size_t vc_grp = (size_t)nw * vc_one;
    const size_t vc_str = (vc_depth > 1u) ? mt_v6x_stagger_2k(vc_grp, use_stagger) : vc_grp;
    const size_t sz_vc  = (vc_depth > 1u) ? ((size_t)(vc_depth - 1u) * vc_str + vc_grp) : vc_grp;
    const size_t sz_vah = (size_t)slots * va_hot_slot_b;
    const size_t sz_vbh = single_vb ? vb_hot_one_b : (2u * vb_hot_one_b);
    const size_t sz_vchot = (size_t)vc_hot_cnt * vc_hot_one_b;
    return MT_V6X_VTCM_HEADER_B + sz_va + sz_vy + sz_vb + sz_vh + sz_vch + sz_vc + sz_vah + sz_vbh + sz_vchot;
}

static inline bool mt_v6x_env_force_4bank(void) {
    return false;
}

static inline int mt_v6x_env_ws1pass_mode(const mt_v6x_desc_t *d) {
    if ((d->flags & MT_V6X_FLAG_FORCE_WS1PASS) != 0u) return 1;
    return -1;
}

static bool mt_v6x_plan_vtcm_m_outer(const mt_v6x_desc_t *d, uint32_t vtcm_size, mt_v6x_plan_t *out) {
    if (!d || !out || !d->M || !d->N || !d->K || (d->K & 127u) != 0u || (d->N & 31u) != 0u) {
        return false;
    }
    const uint32_t mt   = (d->M + 63u) >> 6;
    const uint32_t nt   = d->N >> 5;
    const uint32_t kt   = d->K >> 5;
    const uint32_t nw   = (d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT ||
                           d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_F16) ? 2u : 1u;
    const uint32_t wbtb = (d->w_fmt == MT_V6X_WFMT_INT4_1X) ? 512u : 1024u;
    const size_t   lim  = mt_v6x_safe_vtcm_limit(vtcm_size);
    if (lim <= MT_V6X_VTCM_HEADER_B) return false;

    const bool is_qkv_rope = (d->epi_mode == MT_V6X_EPI_QKV_NORM_ROPE_F16);
    const bool is_postnorm = (d->epi_mode == MT_V6X_EPI_POSTNORM_RES_F16);
    const bool force_vy    = is_postnorm && ((d->flags & MT_V6X_FLAG_FORCE_VY_VTCM) != 0u);
    const bool force_4bank = ((d->flags & MT_V6X_FLAG_FORCE_4BANK) != 0u) || mt_v6x_env_force_4bank();
    const bool use_2bank   = !force_4bank;
    if (is_qkv_rope && (nt & 3u) != 0u) return false;

    const uint32_t bn_step = is_qkv_rope ? 4u : ((d->K >= 8192u && nt >= 1u) ? 1u : (nt >= 2u ? 2u : 1u));
    const uint32_t bn_cap  = d->force_bn ? d->force_bn
                           : MT_V6X_MIN(nt, is_qkv_rope ? 12u : (nw == 2u ? 8u : (d->K >= 8192u ? 4u : 10u)));
    const uint32_t bn_lo   = d->force_bn ? d->force_bn : bn_step;

    const size_t va_slot_b    = (size_t)kt * 2048u;
    const size_t vy_slot_b    = MT_V6X_ALIGN_UP((size_t)64u * (size_t)d->N * 2u, 2048u);
    const size_t vh_res_one_b = use_2bank ? MT_V6X_ALIGN_UP((size_t)nt * 512u, 2048u) : 0u;
    const bool   has_hot_w2   = (nw == 1u) && ((d->flags & MT_V6X_FLAG_PROTOB_HOT64) != 0u) &&
                                (d->hot_act_f32 != NULL) && (d->w_hot_fp16 != NULL);
    const uint32_t kt_hot     = has_hot_w2 ? ((d->k_hot ? d->k_hot : 64u) >> 5) : 0u;
    const size_t va_hot_sl_b  = has_hot_w2 ? ((size_t)2u * (size_t)kt_hot * 2048u) : 0u;

    bool found = false;
    mt_v6x_plan_t best;
    memset(&best, 0, sizeof(best));
    best.weight_passes = 0xFFFFFFFFu;

    const uint32_t vy_lo    = force_vy ? 1u : 0u;
    const uint32_t vy_hi    = is_postnorm ? 1u : 0u;
    const uint32_t vc_m_max = use_2bank ? 4u : 2u;

    for (uint32_t vy_try = vy_lo; vy_try <= vy_hi; ++vy_try) {
        const bool use_vy = (vy_try != 0u);
        for (uint32_t bn = bn_lo; ; ) {
            if (bn == 0u || bn > nt) break;
            if (!is_qkv_rope || (bn & 3u) == 0u) {
                const bool w_res = (bn == nt);
                uint32_t vc_bn = bn;
                if (w_res) {
                    const uint32_t vcap = is_qkv_rope ? 12u : (nw == 2u ? 8u : (d->K >= 8192u ? 4u : 8u));
                    if (vc_bn > vcap) vc_bn = vcap;
                }
                const size_t vb_one_b = MT_V6X_ALIGN_UP((size_t)bn * (size_t)kt * (size_t)wbtb, 2048u);
                const size_t vb_tot_b = (w_res ? 1u : 2u) * (size_t)nw * vb_one_b;
                const size_t vh_one_b = use_2bank ? MT_V6X_ALIGN_UP((size_t)bn * 512u, 2048u) : 0u;
                const size_t vh_tot_b = use_2bank ? ((w_res ? 1u : 2u) * (size_t)nw * vh_one_b) : 0u;
                const size_t vb_hot_b_base = has_hot_w2 ? ((size_t)bn * (size_t)kt_hot * 2048u) : 0u;
                const size_t vb_hot_tot_b  = has_hot_w2 ? ((w_res ? 1u : 2u) * vb_hot_b_base) : 0u;

                for (uint32_t vc_d = 3u; vc_d >= 2u; --vc_d) {
                    for (uint32_t vc_m = vc_m_max; vc_m >= 1u; --vc_m) {
                        const size_t vc_one_b = mt_v6x_calc_vc_one_bytes(vc_m, vc_bn, use_2bank);
                        const size_t vc_tot_b = (size_t)vc_d * (size_t)nw * vc_one_b;
                        const size_t vc_hot_b_base = has_hot_w2 ? ((size_t)vc_m * 2u * (size_t)vc_bn * 2048u) : 0u;
                        const size_t fixed_b  = MT_V6X_VTCM_HEADER_B + vb_tot_b + vh_tot_b + vc_tot_b
                                              + vb_hot_tot_b + (size_t)vc_d * vc_hot_b_base;
                        if (fixed_b >= lim) continue;

                        const size_t per_slot = va_slot_b + (use_vy ? vy_slot_b : 0u) + va_hot_sl_b;
                        uint32_t max_sl = mt_v6x_udiv32((uint32_t)(lim - fixed_b), (uint32_t)per_slot);
                        if (max_sl > mt) max_sl = mt;
                        if (max_sl > MT_V6X_MAX_SLOTS) max_sl = MT_V6X_MAX_SLOTS;
                        if (d->force_slots) {
                            if (d->force_slots > max_sl) continue;
                            max_sl = d->force_slots;
                        }
                        if (max_sl < 1u) continue;

                        const uint32_t passes = w_res ? 1u : mt_v6x_udiv32(mt + max_sl - 1u, max_sl);

                        uint32_t eff_sl = max_sl;
                        if (!d->force_slots && !w_res && passes > 0u) {
                            eff_sl = mt_v6x_udiv32(mt + passes - 1u, passes);
                            if (eff_sl < 1u) eff_sl = 1u;
                            if (eff_sl > max_sl) eff_sl = max_sl;
                        }
                        const uint32_t eff_vc_m = MT_V6X_MIN(vc_m, eff_sl);
                        const bool no_stg = (d->flags & MT_V6X_FLAG_NO_STAGGER) != 0u;

                        bool try_pair = false;
                        size_t vch_one_b = 0u;
                        size_t eff_vbh_b = vb_hot_b_base;
                        size_t eff_vch_b = has_hot_w2 ? ((size_t)eff_vc_m * 2u * (size_t)vc_bn * 2048u) : 0u;
                        uint32_t eff_vch_cnt = has_hot_w2 ? vc_d : 0u;
                        if (!w_res && bn == 1u && nw == 1u && !is_qkv_rope && nt >= 2u) {
                            const size_t cand_h   = MT_V6X_ALIGN_UP((size_t)eff_sl * 8192u, 2048u);
                            const size_t cand_vbh = has_hot_w2 ? ((size_t)2u * (size_t)kt_hot * 2048u) : 0u;
                            const size_t cand_vch = has_hot_w2 ? ((size_t)eff_vc_m * 2u * 2u * 2048u) : 0u;
                            if (mt_v6x_calc_vtcm_bytes(eff_sl, vc_bn, eff_vc_m, vc_d, nw, va_slot_b, vb_one_b,
                                                       vh_one_b, cand_h, vy_slot_b, va_hot_sl_b, cand_vbh, cand_vch,
                                                       eff_vch_cnt, w_res, w_res, use_vy, false, use_2bank, true) <= lim) {
                                try_pair  = true;
                                vch_one_b = cand_h;
                                eff_vbh_b = cand_vbh;
                                eff_vch_b = cand_vch;
                            }
                        }

                        bool try_vh_res = (use_2bank && w_res);
                        size_t eff_vh_one_b = vh_one_b;
                        if (use_2bank && !w_res) {
                            if (mt_v6x_calc_vtcm_bytes(eff_sl, vc_bn, eff_vc_m, vc_d, nw, va_slot_b, vb_one_b,
                                                       vh_res_one_b, vch_one_b, vy_slot_b, va_hot_sl_b, eff_vbh_b, eff_vch_b,
                                                       eff_vch_cnt, w_res, true, use_vy, false, use_2bank, try_pair) <= lim) {
                                try_vh_res   = true;
                                eff_vh_one_b = vh_res_one_b;
                            }
                        }
                        const bool single_vh = w_res || try_vh_res;

                        bool try_hot_wave = false;
                        if (has_hot_w2 && !w_res && (try_pair || vc_bn == bn)) {
                            const uint32_t hw_cnt = try_pair ? 1u : 2u;
                            const uint32_t hw_bn  = try_pair ? 2u : bn;
                            const size_t   hw_b   = (size_t)eff_sl * 2u * (size_t)hw_bn * 2048u;
                            if (mt_v6x_calc_vtcm_bytes(eff_sl, vc_bn, eff_vc_m, vc_d, nw, va_slot_b, vb_one_b,
                                                       eff_vh_one_b, vch_one_b, vy_slot_b, va_hot_sl_b, eff_vbh_b, hw_b,
                                                       hw_cnt, w_res, single_vh, use_vy, false, use_2bank, try_pair) <= lim) {
                                try_hot_wave = true;
                                eff_vch_b    = hw_b;
                                eff_vch_cnt  = hw_cnt;
                            }
                        }

                        bool use_stg = !no_stg &&
                            (mt_v6x_calc_vtcm_bytes(eff_sl, vc_bn, eff_vc_m, vc_d, nw, va_slot_b, vb_one_b,
                                                    eff_vh_one_b, vch_one_b, vy_slot_b, va_hot_sl_b, eff_vbh_b, eff_vch_b,
                                                    eff_vch_cnt, w_res, single_vh, use_vy, true, use_2bank, try_pair) <= lim);
                        const size_t used = mt_v6x_calc_vtcm_bytes(eff_sl, vc_bn, eff_vc_m, vc_d, nw, va_slot_b,
                                                                   vb_one_b, eff_vh_one_b, vch_one_b, vy_slot_b,
                                                                   va_hot_sl_b, eff_vbh_b, eff_vch_b, eff_vch_cnt,
                                                                   w_res, single_vh, use_vy, use_stg,
                                                                   use_2bank, try_pair);
                        if (used > lim) continue;

                        const bool vy_win_this = is_postnorm && (nw == 1u) && (d->K <= 4096u) && (!has_hot_w2) &&
                                                 use_vy && (bn >= 6u) && (passes <= 9u) && (eff_sl >= 7u);
                        const bool vy_win_best = found && is_postnorm && (nw == 1u) && (d->K <= 4096u) && (!has_hot_w2) &&
                                                 best.use_vy_vtcm && (best.bn >= 6u) && (best.weight_passes <= 9u) && (best.slots >= 7u);

                        bool better = false;
                        if (!found) {
                            better = true;
                        } else if (vy_win_this != vy_win_best) {
                            better = vy_win_this;
                        } else if (passes != best.weight_passes) {
                            better = (passes < best.weight_passes);
                        } else if (use_vy != best.use_vy_vtcm) {
                            better = use_vy;
                        } else {
                            const bool div_n = (mt_v6x_umod32(nt, bn) == 0u);
                            const bool div_b = (mt_v6x_umod32(nt, best.bn) == 0u);
                            if (bn != best.bn) {
                                if (bn >= best.bn + bn_step) better = true;
                                else if (best.bn >= bn + bn_step) better = false;
                                else better = (div_n != div_b) ? div_n : (bn > best.bn);
                            } else if (vc_d != best.vc_depth) {
                                better = (vc_d > best.vc_depth);
                            } else if (try_pair != best.use_paired_hold) {
                                better = try_pair;
                            } else if (try_hot_wave != best.use_hot_wave) {
                                better = try_hot_wave;
                            } else if (eff_vc_m != best.vc_m) {
                                better = (eff_vc_m > best.vc_m);
                            } else if (try_vh_res != best.vh_resident) {
                                better = try_vh_res;
                            } else if (eff_sl != best.slots) {
                                better = (eff_sl > best.slots);
                            }
                        }

                        if (better) {
                            found = true;
                            best.slots           = eff_sl;
                            best.bn              = bn;
                            best.vc_bn           = vc_bn;
                            best.vc_m            = eff_vc_m;
                            best.vc_depth        = vc_d;
                            best.n_waves         = mt_v6x_udiv32(mt + eff_sl - 1u, eff_sl);
                            best.n_chunks        = mt_v6x_udiv32(nt + bn - 1u, bn);
                            best.weight_passes   = passes;
                            best.va_slot_b       = va_slot_b;
                            best.vb_one_b        = vb_one_b;
                            best.vh_one_b        = eff_vh_one_b;
                            best.vc_one_b        = mt_v6x_calc_vc_one_bytes(eff_vc_m, vc_bn, use_2bank);
                            best.vc_hold_one_b   = vch_one_b;
                            best.vy_slot_b       = vy_slot_b;
                            best.va_hot_slot_b   = va_hot_sl_b;
                            best.vb_hot_one_b    = eff_vbh_b;
                            best.vc_hot_one_b    = eff_vch_b;
                            best.vc_hot_cnt      = eff_vch_cnt;
                            best.vtcm_used       = used;
                            best.vtcm_limit      = lim;
                            best.weight_res      = w_res;
                            best.use_vy_vtcm     = use_vy;
                            best.use_stagger     = use_stg;
                            best.use_2bank       = use_2bank;
                            best.vh_resident     = try_vh_res;
                            best.use_paired_hold = try_pair;
                            best.use_hot_wave    = try_hot_wave;
                            best.ws_1pass        = false;
                        }
                    }
                }
            }
            if (bn == nt || d->force_bn != 0u) break;
            if (bn + bn_step <= bn_cap) {
                bn += bn_step;
            } else if (bn < nt) {
                bn = nt;
            } else {
                break;
            }
        }
    }
    if (!found) return false;
    best.va_slots = best.slots;

    if (best.use_vy_vtcm && !best.weight_res && !d->force_slots && !d->force_bn &&
        !has_hot_w2 && nw == 1u && d->K <= 4096u && mt > best.slots) {
        const uint32_t try_bns[2] = { 8u, 10u };
        bool upgraded_vy = false;
        for (uint32_t bi = 0u; bi < 2u && !upgraded_vy; ++bi) {
            const uint32_t bn_t = try_bns[bi];
            if (bn_t > nt || mt_v6x_umod32(nt, bn_t) != 0u) continue;
            const size_t vb_t  = MT_V6X_ALIGN_UP((size_t)bn_t * (size_t)kt * (size_t)wbtb, 2048u);
            const size_t vh_t  = use_2bank ? vh_res_one_b : 0u;
            const uint32_t vcd_t = 3u, vcm_t = 2u;
            const size_t vc_t  = mt_v6x_calc_vc_one_bytes(vcm_t, bn_t, use_2bank);
            for (uint32_t w_sl = 7u; w_sl >= 6u; --w_sl) {
                const size_t base_b = mt_v6x_calc_vtcm_bytes(w_sl, bn_t, vcm_t, vcd_t, nw, va_slot_b, vb_t,
                                                             vh_t, 0u, vy_slot_b, 0u, 0u, 0u, 0u,
                                                             false, use_2bank, true, false, use_2bank, false);
                if (base_b >= lim) continue;
                const uint32_t extra_va = mt_v6x_udiv32((uint32_t)(lim - base_b), (uint32_t)va_slot_b);
                uint32_t va_sl = w_sl + extra_va;
                if (va_sl > 2u * w_sl) va_sl = 2u * w_sl;
                if (va_sl > MT_V6X_MAX_SLOTS) va_sl = MT_V6X_MAX_SLOTS;
                if (va_sl > mt) va_sl = mt;
                if (va_sl >= w_sl + 4u) {
                    const size_t used_t = base_b + (size_t)(va_sl - w_sl) * va_slot_b;
                    if (used_t <= lim) {
                        const uint32_t p_t = mt_v6x_udiv32(mt + w_sl - 1u, w_sl);
                        best.slots         = w_sl;
                        best.va_slots      = va_sl;
                        best.bn            = bn_t;
                        best.vc_bn         = bn_t;
                        best.vc_m          = vcm_t;
                        best.vc_depth      = vcd_t;
                        best.n_waves       = p_t;
                        best.n_chunks      = mt_v6x_udiv32(nt + bn_t - 1u, bn_t);
                        best.weight_passes = p_t;
                        best.vb_one_b      = vb_t;
                        best.vh_one_b      = vh_t;
                        best.vc_one_b      = vc_t;
                        best.vtcm_used     = used_t;
                        best.vh_resident   = use_2bank;
                        best.use_stagger   = false;
                        upgraded_vy        = true;
                        break;
                    }
                }
            }
        }
    }

    if (is_postnorm && !best.use_vy_vtcm && !best.weight_res && !d->force_slots &&
        nw == 1u && d->K >= 8192u && best.slots >= 9u && mt > best.slots) {
        const uint32_t va_sl = best.va_slots;
        const uint32_t w_sl  = (va_sl >= 11u) ? 8u : (va_sl - 3u);
        const uint32_t p_t   = (w_sl >= 6u) ? mt_v6x_udiv32(mt + w_sl - 1u, w_sl) : 0xFFFFFFFFu;
        if (w_sl >= 6u && va_sl >= w_sl + 3u && p_t <= best.weight_passes + 2u) {
            const size_t new_vch = best.use_paired_hold ? MT_V6X_ALIGN_UP((size_t)w_sl * 8192u, 2048u) : best.vc_hold_one_b;
            size_t new_hot_b     = best.vc_hot_one_b;
            uint32_t new_hot_cnt = best.vc_hot_cnt;
            if (has_hot_w2 && best.use_hot_wave) {
                const uint32_t hw_bn = best.use_paired_hold ? 2u : best.bn;
                new_hot_b   = (size_t)w_sl * 2u * (size_t)hw_bn * 2048u;
                new_hot_cnt = 2u;
            }
            const bool single_vh = best.weight_res || best.vh_resident;
            size_t base_t = mt_v6x_calc_vtcm_bytes(w_sl, best.vc_bn, best.vc_m, best.vc_depth, nw, va_slot_b,
                                                   best.vb_one_b, best.vh_one_b, new_vch, best.vy_slot_b,
                                                   va_hot_sl_b, best.vb_hot_one_b, new_hot_b, new_hot_cnt,
                                                   false, single_vh, false, best.use_stagger, best.use_2bank,
                                                   best.use_paired_hold);
            size_t used_t = base_t + (size_t)(va_sl - w_sl) * (va_slot_b + va_hot_sl_b);
            if (used_t > lim && new_hot_cnt == 2u) {
                new_hot_cnt = 1u;
                base_t = mt_v6x_calc_vtcm_bytes(w_sl, best.vc_bn, best.vc_m, best.vc_depth, nw, va_slot_b,
                                                best.vb_one_b, best.vh_one_b, new_vch, best.vy_slot_b,
                                                va_hot_sl_b, best.vb_hot_one_b, new_hot_b, new_hot_cnt,
                                                false, single_vh, false, best.use_stagger, best.use_2bank,
                                                best.use_paired_hold);
                used_t = base_t + (size_t)(va_sl - w_sl) * (va_slot_b + va_hot_sl_b);
            }
            if (used_t <= lim) {
                best.slots         = w_sl;
                best.n_waves       = p_t;
                best.weight_passes = p_t;
                best.vc_hold_one_b = new_vch;
                best.vc_hot_one_b  = new_hot_b;
                best.vc_hot_cnt    = new_hot_cnt;
                best.vtcm_used     = used_t;
            }
        }
    }

    if (is_postnorm && !best.use_vy_vtcm && !best.weight_res && !d->force_slots && !d->force_bn &&
        !has_hot_w2 && nw == 1u && d->K >= 8192u && best.bn == 1u && (nt & 1u) == 0u && mt > best.slots) {
        const uint32_t bn_t  = 2u;
        const uint32_t w_sl  = 10u;
        const uint32_t p_t   = mt_v6x_udiv32(mt + w_sl - 1u, w_sl);
        if (p_t <= best.weight_passes + 1u) {
            const size_t vb_t     = MT_V6X_ALIGN_UP((size_t)bn_t * (size_t)kt * (size_t)wbtb, 2048u);
            const size_t vh_t     = use_2bank ? vh_res_one_b : 0u;
            const size_t vbh_t    = has_hot_w2 ? ((size_t)bn_t * (size_t)kt_hot * 2048u) : 0u;
            const size_t vch_hot  = has_hot_w2 ? ((size_t)w_sl * 2u * (size_t)bn_t * 2048u) : 0u;
            const uint32_t vch_cn = has_hot_w2 ? 2u : 0u;
            const uint32_t vcd_t  = 3u;
            const uint32_t vcm_t  = use_2bank ? 4u : 2u;
            const size_t vc_t     = mt_v6x_calc_vc_one_bytes(vcm_t, bn_t, use_2bank);
            const size_t used_t   = mt_v6x_calc_vtcm_bytes(w_sl, bn_t, vcm_t, vcd_t, nw, va_slot_b, vb_t,
                                                           vh_t, 0u, vy_slot_b, va_hot_sl_b, vbh_t, vch_hot,
                                                           vch_cn, false, use_2bank, false, false,
                                                           use_2bank, false);
            if (used_t <= lim) {
                best.slots           = w_sl;
                best.va_slots        = w_sl;
                best.bn              = bn_t;
                best.vc_bn           = bn_t;
                best.vc_m            = vcm_t;
                best.vc_depth        = vcd_t;
                best.n_waves         = p_t;
                best.n_chunks        = nt >> 1;
                best.weight_passes   = p_t;
                best.vb_one_b        = vb_t;
                best.vh_one_b        = vh_t;
                best.vc_one_b        = vc_t;
                best.vc_hold_one_b   = 0u;
                best.vb_hot_one_b    = vbh_t;
                best.vc_hot_one_b    = vch_hot;
                best.vc_hot_cnt      = vch_cn;
                best.vtcm_used       = used_t;
                best.vh_resident     = use_2bank;
                best.use_paired_hold = false;
                best.use_hot_wave    = has_hot_w2;
                best.use_stagger     = false;
            }
        }
    }

    *out = best;
    return true;
}

static bool mt_v6x_plan_vtcm_ws1pass(const mt_v6x_desc_t *d, uint32_t vtcm_size, mt_v6x_plan_t *out) {
    if (!d || !out || !d->M || !d->N || !d->K || (d->K & 127u) != 0u || (d->N & 31u) != 0u) {
        return false;
    }
    const uint32_t mt   = (d->M + 63u) >> 6;
    const uint32_t nt   = d->N >> 5;
    const uint32_t kt   = d->K >> 5;
    if (mt < 2u || nt < 2u) return false;
    const uint32_t nw   = (d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT ||
                           d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_F16) ? 2u : 1u;
    const uint32_t wbtb = (d->w_fmt == MT_V6X_WFMT_INT4_1X) ? 512u : 1024u;
    const size_t   lim  = mt_v6x_safe_vtcm_limit(vtcm_size);
    if (lim <= MT_V6X_VTCM_HEADER_B) return false;

    const bool is_qkv_rope = (d->epi_mode == MT_V6X_EPI_QKV_NORM_ROPE_F16);
    const bool force_4bank = ((d->flags & MT_V6X_FLAG_FORCE_4BANK) != 0u) || mt_v6x_env_force_4bank();
    const bool use_2bank   = !force_4bank;
    if (is_qkv_rope && (nt & 3u) != 0u) return false;

    const uint32_t bn_step  = is_qkv_rope ? 4u : (nt >= 2u ? 2u : 1u);
    const uint32_t vc_bn_hi = is_qkv_rope ? 8u : ((nw == 2u || d->K >= 8192u) ? 4u : 8u);
    const size_t va_slot_b  = (size_t)kt * 2048u;
    const size_t vy_slot_b  = MT_V6X_ALIGN_UP((size_t)64u * (size_t)d->N * 2u, 2048u);
    const bool no_stg       = (d->flags & MT_V6X_FLAG_NO_STAGGER) != 0u;

    bool found = false;
    mt_v6x_plan_t best;
    memset(&best, 0, sizeof(best));
    best.n_chunks = 0xFFFFFFFFu;

    for (uint32_t va_half = 2u; va_half >= 1u; --va_half) {
        const uint32_t slots = 2u * va_half;
        if (slots > mt || slots > MT_V6X_MAX_SLOTS) continue;
        const uint32_t vc_m = va_half;

        for (uint32_t vc_d = 3u; vc_d >= 2u; --vc_d) {
            const uint32_t vc_bn = MT_V6X_MIN(nt, vc_bn_hi);
            const size_t vc_one_b = mt_v6x_calc_vc_one_bytes(vc_m, vc_bn, use_2bank);
            const size_t fixed_b  = MT_V6X_VTCM_HEADER_B
                                  + (size_t)slots * va_slot_b
                                  + (size_t)vc_d * (size_t)nw * vc_one_b;
            if (fixed_b >= lim) continue;

            const size_t avail_b = lim - fixed_b;
            const size_t per_bn  = (size_t)nw * ((size_t)kt * (size_t)wbtb + (use_2bank ? 512u : 0u));
            if (per_bn == 0u || avail_b < per_bn) continue;

            uint32_t max_bn = mt_v6x_udiv32((uint32_t)avail_b, (uint32_t)per_bn);
            if (max_bn > nt) max_bn = nt;
            max_bn = mt_v6x_udiv32(max_bn, bn_step) * bn_step;
            if (max_bn < bn_step) continue;

            while (max_bn >= bn_step) {
                const uint32_t eff_vcbn = MT_V6X_MIN(vc_bn, max_bn);
                const size_t vb_one = MT_V6X_ALIGN_UP((size_t)max_bn * (size_t)kt * (size_t)wbtb, 2048u);
                const size_t vh_one = use_2bank ? MT_V6X_ALIGN_UP((size_t)max_bn * 512u, 2048u) : 0u;
                if (mt_v6x_calc_vtcm_bytes(slots, eff_vcbn, vc_m, vc_d, nw, va_slot_b, vb_one,
                                           vh_one, 0u, vy_slot_b, 0u, 0u, 0u, 0u, true, true, false,
                                           false, use_2bank, false) <= lim) {
                    break;
                }
                if (max_bn <= bn_step) { max_bn = 0u; break; }
                max_bn -= bn_step;
            }
            if (max_bn < bn_step) continue;

            const uint32_t n_ch = mt_v6x_udiv32(nt + max_bn - 1u, max_bn);
            uint32_t eff_bn = mt_v6x_udiv32(nt + n_ch - 1u, n_ch);
            eff_bn = mt_v6x_udiv32(eff_bn + bn_step - 1u, bn_step) * bn_step;
            if (eff_bn > max_bn) eff_bn = max_bn;
            if (eff_bn < bn_step) eff_bn = bn_step;

            const uint32_t eff_vcbn = MT_V6X_MIN(vc_bn, eff_bn);
            const size_t vb_one = MT_V6X_ALIGN_UP((size_t)eff_bn * (size_t)kt * (size_t)wbtb, 2048u);
            const size_t vh_one = use_2bank ? MT_V6X_ALIGN_UP((size_t)eff_bn * 512u, 2048u) : 0u;
            const bool use_stg  = !no_stg &&
                (mt_v6x_calc_vtcm_bytes(slots, eff_vcbn, vc_m, vc_d, nw, va_slot_b, vb_one,
                                        vh_one, 0u, vy_slot_b, 0u, 0u, 0u, 0u, true, true, false,
                                        true, use_2bank, false) <= lim);
            const size_t used   = mt_v6x_calc_vtcm_bytes(slots, eff_vcbn, vc_m, vc_d, nw, va_slot_b,
                                                         vb_one, vh_one, 0u, vy_slot_b, 0u, 0u, 0u, 0u, true, true,
                                                         false, use_stg, use_2bank, false);
            if (used > lim) continue;

            bool better = false;
            if (!found) {
                better = true;
            } else if (n_ch != best.n_chunks) {
                better = (n_ch < best.n_chunks);
            } else if (va_half != best.vc_m) {
                better = (va_half > best.vc_m);
            } else if (vc_d != best.vc_depth) {
                better = (vc_d > best.vc_depth);
            }

            if (better) {
                found = true;
                best.slots           = slots;
                best.bn              = eff_bn;
                best.vc_bn           = eff_vcbn;
                best.vc_m            = vc_m;
                best.vc_depth        = vc_d;
                best.n_waves         = mt_v6x_udiv32(mt + va_half - 1u, va_half);
                best.n_chunks        = n_ch;
                best.weight_passes   = 1u;
                best.va_slot_b       = va_slot_b;
                best.vb_one_b        = vb_one;
                best.vh_one_b        = vh_one;
                best.vc_one_b        = mt_v6x_calc_vc_one_bytes(vc_m, eff_vcbn, use_2bank);
                best.vc_hold_one_b   = 0u;
                best.vy_slot_b       = vy_slot_b;
                best.vtcm_used       = used;
                best.vtcm_limit      = lim;
                best.weight_res      = (eff_bn == nt);
                best.use_vy_vtcm     = false;
                best.use_stagger     = use_stg;
                best.use_2bank       = use_2bank;
                best.vh_resident     = (eff_bn == nt) && use_2bank;
                best.use_paired_hold = false;
                best.ws_1pass        = true;
            }
        }
    }
    if (!found) return false;
    *out = best;
    return true;
}

static bool mt_v6x_plan_vtcm(const mt_v6x_desc_t *d, uint32_t vtcm_size, mt_v6x_plan_t *out) {
    mt_v6x_plan_t m_plan;
    if (!mt_v6x_plan_vtcm_m_outer(d, vtcm_size, &m_plan)) return false;

    const int ws_mode = ((d->flags & MT_V6X_FLAG_PROTOB_HOT64) != 0u) ? -1 : mt_v6x_env_ws1pass_mode(d);
    const bool block_auto_ws = (ws_mode == 0) &&
                               (d->epi_mode == MT_V6X_EPI_POSTNORM_RES_F16) &&
                               ((d->flags & MT_V6X_FLAG_FORCE_VY_VTCM) != 0u);
    if (ws_mode >= 0 && !block_auto_ws && !d->force_slots && !d->force_bn &&
        m_plan.weight_passes >= 2u && !m_plan.weight_res) {
        mt_v6x_plan_t ws_plan;
        if (mt_v6x_plan_vtcm_ws1pass(d, vtcm_size, &ws_plan)) {
            if (ws_mode == 1) {
                *out = ws_plan;
                return true;
            }

            const uint32_t mt = (d->M + 63u) >> 6;
            const uint32_t nt = d->N >> 5;
            const uint32_t kt = d->K >> 5;
            const uint32_t nw = (d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT ||
                                 d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_F16) ? 2u : 1u;
            const uint32_t w_ddr_btb = (d->w_fmt == MT_V6X_WFMT_INT4_1X ||
                                        d->w_fmt == MT_V6X_WFMT_NF4_VLUT32) ? 512u : 1024u;
            const uint64_t w_once  = (uint64_t)nw * (uint64_t)nt * (uint64_t)kt * (uint64_t)w_ddr_btb;
            const uint64_t a_u8    = (uint64_t)mt * (uint64_t)kt * 2048ULL;
            const bool is_postnorm = (d->epi_mode == MT_V6X_EPI_POSTNORM_RES_F16);
            const uint64_t yst_b   = is_postnorm ? (2ULL * (uint64_t)d->M * (uint64_t)d->N * 2ULL) : 0ULL;
            const uint64_t cost_m  = (uint64_t)m_plan.weight_passes * w_once
                                   + (m_plan.use_vy_vtcm ? 0ULL : yst_b);
            const uint64_t cost_ws = w_once + (w_once >> 3)
                                   + (uint64_t)ws_plan.n_chunks * a_u8 + yst_b;
            if (cost_ws < cost_m) {
                *out = ws_plan;
                return true;
            }
        }
    }
    *out = m_plan;
    return true;
}

typedef struct {
    uint16_t    ch;
    uint16_t    n_tile0;
    uint16_t    tile0;
    uint16_t    ntiles;
    uint16_t    ring_b;
    uint16_t    bn_cur;
    uint16_t    hold_b;
    uint16_t    w_base;
    uint16_t    flags;
    uint16_t    hot_b;
    atomic_uint taken;
    atomic_uint done;
} mt_v6x_vc_job_t;

#define MT_V6X_JOB_LAST_CH      (1u << 0)
#define MT_V6X_JOB_IS_4BANK     (1u << 1)
#define MT_V6X_JOB_PAIRED_HOLD  (1u << 2)
#define MT_V6X_JOB_HOT_WAVE     (1u << 3)
#define MT_V6X_LUT_RING_SZ      1024u
#define MT_V6X_LUT_RING_MASK    (MT_V6X_LUT_RING_SZ - 1u)
#define MT_V6X_ABSSUM_RING_SZ   1024u
#define MT_V6X_ABSSUM_RING_MASK (MT_V6X_ABSSUM_RING_SZ - 1u)
#define MT_V6X_ABSSUM_UNIT_BITS 12u
#define MT_V6X_ABSSUM_UNIT_MASK ((1u << MT_V6X_ABSSUM_UNIT_BITS) - 1u)

typedef struct {
    uint16_t    bn_cur;
    uint16_t    g_base;
    uint16_t    g_rem;
    uint8_t     bbuf;
    uint8_t     g_cnt;
    uint8_t     total;
    uint8_t     pad;
    atomic_uint state;
    atomic_uint done;
} mt_v6x_lut_job_t;

typedef struct {
    uint16_t    ch;
    uint16_t    bn_cur;
    uint16_t    total;
    uint8_t     bbuf;
    uint8_t     copy_only;
    atomic_uint state;
    atomic_uint done;
} mt_v6x_abssum_job_t;

struct mt_s_tab_s;

typedef struct {
    mt_v6x_env_t        *env;
    const mt_v6x_desc_t *d;
    mt_v6x_plan_t        plan;
    uint32_t             M, N, K, mt, nt, kt, nw, w_btb, w_ddr_btb, n_emit_chunks;
    bool                 is_int4, is_nf4, use_h32, use_swap, fp32_h32, x_is_f32, x_is_bf16, protob_hot;
    uint32_t             k_hot, kt_hot;
    uint8_t              lut_128b[128] __attribute__((aligned(128)));
    bool                 use_2bank, eff_wf_f16_ok;
    bool                 vh_prebaked;
    const float         *eff_wf;

    mt_v6x_wcache_entry_t *wc[2];
    uint8_t               *vh_ddr[2];
    float                 *col_sc_sh[2];
    float                 *col_ws_sc[2];

    bool                   ffn16;
    bool                   f16_pack;
    bool                   f16_roll;
    bool                   f16_exec;
    bool                   f16_pair;
    bool                   f16_pack_cap;
    uint32_t               f16_relax;
    uint32_t               f16_zcap;
    const uint16_t        *f16_s[2];
    const int16_t         *f16_z[2];
    atomic_uint            f16_live;
    atomic_uint            f16_packers;

    uint8_t               *a_u8_ddr;
    uint16_t              *y_stage_ws;

    uint8_t             *vs0, *vs1, *vs2, *vs3, *vs_hot;
    uint8_t             *va;
    uint8_t             *vy;
    uint8_t             *vb[2][2];
    uint8_t             *vh[2][2];
    uint8_t             *vc_hold[2];
    uint8_t             *vc[MT_V6X_MAX_VC_DEPTH][2];
    uint8_t             *va_hot;
    uint8_t             *vb_hot[2];
    uint8_t             *vc_hot[MT_V6X_MAX_VC_DEPTH];

    atomic_uint          tile_packed[MT_V6X_MAX_T32];
    atomic_uint          tile_exact32[MT_V6X_MAX_T32];
    atomic_uint          tile_sub_done[MT_V6X_MAX_T32];
    atomic_uint          va_slot_allowed_tile[MT_V6X_MAX_SLOTS];
    atomic_uint          vy_slot_allowed_tile[MT_V6X_MAX_VY];
    atomic_uint          tile_fin_state[MT_V6X_MAX_T32];
    atomic_uint          tile_fin_done[MT_V6X_MAX_T32];
    atomic_uint          fin_ready_cnt;
    atomic_uint          fin_done_cnt;
    atomic_uint          hold_busy[2];
    atomic_uint          hot_wave_busy[2];
    atomic_uint          next_pack_g;
    atomic_uint          vc_pub;
    atomic_uint          vc_all_done;
    atomic_uint          ring_busy[MT_V6X_MAX_VC_DEPTH];
    mt_v6x_vc_job_t      jobs[MT_V6X_MAX_JOBS];

    mt_v6x_abssum_job_t  abssum_jobs[MT_V6X_ABSSUM_RING_SZ];
    atomic_uint          abssum_pub;
    atomic_uint          abssum_done_seq;
    mt_v6x_lut_job_t     lut_jobs[MT_V6X_LUT_RING_SZ];
    atomic_uint          lut_pub;
    atomic_uint          lut_done_seq;

    uint64_t             pack_pcycles;
    uint64_t             dma_pcycles;
    uint64_t             hmx_pcycles;
    uint64_t             epi_pcycles;
    uint64_t             weight_ddr_bytes;
    uint32_t             exact32_fallback_tiles;

    uint32_t             s_kind;
    uint32_t             s_tr, s_rgs, s_yb;
    struct mt_s_tab_s   *s_tab;
    uint8_t             *s_stage;
    uint32_t             s_stage_b;
    uint32_t             s_a_byp, s_x_byp;
    uint32_t             s_fin_cap, s_pack_cap, s_fed;
    uint32_t             s_gap;
    uint32_t             s_relax;
    float                s_emax;
    atomic_uint          s_fin_act, s_pack_act, s_tab_done, s_claim;
    atomic_uint          s_bad[MT_V6X_MAX_T32];
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    uint8_t             *s_vnib[2];
    uint8_t             *s_vsf[2];
    uint8_t              s_a2_lut[256] __attribute__((aligned(128)));
    const uint8_t       *s_a2_vh_src;
    const float         *s_a2_sc_sh;
    const float         *s_a2_ws_sc;
    const int32_t       *s_a2_wsum;
    bool                 s_a2_on;
    bool                 s_a2_redo_4b;
    uint32_t             s_a2_segs;
    uint32_t             s_a2_seg_base;
    uint32_t             s_a2_seg_rem;
    atomic_uint          s_a2_u_state[2];
    atomic_uint          s_a2_u_done[2];
#endif

    uint32_t             vy_slots;
    uint8_t              slot_lut[MT_V6X_MAX_T32];
    uint8_t              vy_slot_lut[MT_V6X_MAX_T32];
} mt_v6x_ctx_t;

static mt_v6x_ctx_t mt_v6x_global_ctx __attribute__((aligned(128)));

static inline uint8_t *mt_v6x_vh_ptr(const mt_v6x_ctx_t *c, uint32_t b_buf,
                                     uint32_t m_idx, uint32_t col_tile, uint32_t pj) {
    return c->vh[b_buf][m_idx] + (size_t)(c->plan.vh_resident ? col_tile : pj) * 512u;
}

static inline uint16_t *mt_v6x_ystage_tile_ptr(const mt_v6x_ctx_t *c, uint32_t tile) {
    if (c->plan.use_vy_vtcm) {
        return (uint16_t *)(c->vy + (size_t)c->vy_slot_lut[tile] * c->plan.vy_slot_b);
    }
    if (c->plan.ws_1pass) {
        return c->y_stage_ws + (size_t)tile * 64u * (size_t)c->N;
    }
    return c->d->y_stage_f16 + (size_t)c->vy_slot_lut[tile] * 64u * (size_t)c->N;
}

static void mt_v6x_abssum_col_tile_hvx(const mt_v6x_ctx_t *c, uint32_t ch, uint32_t b_buf,
                                       uint32_t m_idx, uint32_t pj) {
    const uint32_t col_tile = ch * c->plan.bn + pj;
    const uint32_t col0     = col_tile * 32u;
    const uint8_t *w_ptr    = c->vb[b_buf][m_idx] + (size_t)pj * (size_t)c->kt * (size_t)c->w_btb;
    HVX_Vector acc = Q6_V_vzero();

    if (!c->is_int4) {
        const HVX_Vector *wp = (const HVX_Vector *)w_ptr;
        const uint32_t nvec = c->kt * 8u;
        for (uint32_t i = 0u; i < nvec; ++i) {
            acc = Q6_Vuw_vrmpyacc_VuwVubRub(acc, Q6_Vb_vabs_Vb(wp[i]), 0x01010101);
        }
    } else {
        const HVX_Vector *wp = (const HVX_Vector *)w_ptr;
        const HVX_Vector v_0f  = Q6_Vb_vsplat_R(0x0F);
        const HVX_Vector v_lut = *(const HVX_Vector *)mt_v6x_lut_abs4;
        const uint32_t nvec = c->kt * 4u;
        for (uint32_t i = 0u; i < nvec; ++i) {
            const HVX_Vector raw = wp[i];
            const HVX_Vector alo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(raw, v_0f), v_lut, 0);
            const HVX_Vector ahi = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(raw, 4), v_lut, 0);
            acc = Q6_Vuw_vrmpyacc_VuwVubRub(acc, Q6_Vub_vadd_VubVub_sat(alo, ahi), 0x01010101);
        }
    }

    const float   *sc_arr = (m_idx == 0u) ? c->d->col_scale0 : c->d->col_scale1;
    const int32_t *ws_arr = (m_idx == 0u) ? c->d->col_wsum0  : c->d->col_wsum1;
    const bool     has_ws = (ws_arr != NULL);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_sc   = mt_v6x_load_u(sc_arr + col0);
    const HVX_Vector v_ws   = has_ws ? mt_v6x_load_u(ws_arr + col0) : v_zero;

    HVX_Vector v_bound;
    if (has_ws) {

        const HVX_Vector v_absws      = Q6_Vw_vmax_VwVw(v_ws, Q6_Vw_vsub_VwVw(v_zero, v_ws));
        const HVX_VectorPred q_gt32k  = Q6_Q_vcmp_gt_VwVw(acc, Q6_V_vsplat_R(32768));
        const HVX_VectorPred q_gt160k = Q6_Q_vcmp_gt_VwVw(acc, Q6_V_vsplat_R(163840));
        const HVX_Vector v_b128       = Q6_Vw_vasl_VwR(acc, 7);
        const HVX_Vector v_b84        = Q6_Vw_vmpyie_VwVuh(acc, Q6_V_vsplat_R(84));
        const HVX_Vector v_b52        = Q6_Vw_vmpyie_VwVuh(acc, Q6_V_vsplat_R(52));
        const HVX_Vector v_bsafe      = c->protob_hot ? v_b128
                                                      : Q6_V_vmux_QVV(q_gt160k, v_b52,
                                                                      Q6_V_vmux_QVV(q_gt32k, v_b84, v_b128));
        const HVX_Vector v_a32        = Q6_Vw_vasl_VwR(acc, 5);
        const HVX_Vector v_a24        = Q6_Vw_vmpyie_VwVuh(acc, Q6_V_vsplat_R(24));
        const HVX_Vector v_bdc        = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(v_absws, 7),
                                                        Q6_V_vmux_QVV(q_gt160k, v_a24, v_a32));
        v_bound = Q6_Vw_vmax_VwVw(v_bsafe, v_bdc);
    } else {
        v_bound = Q6_Vw_vmpyie_VwVuh(acc, Q6_V_vsplat_R(255));
    }

    const HVX_Vector v_one = Q6_V_vsplat_R(1);
    HVX_Vector v_s   = v_zero;
    HVX_Vector v_rnd = v_zero;
    for (uint32_t k = 0u; k < 14u; ++k) {
        const HVX_VectorPred q_gt = Q6_Q_vcmp_gt_VwVw(v_bound, Q6_V_vsplat_R((int32_t)((32768u << k) - 1u)));
        v_s   = Q6_Vw_vadd_VwVw(v_s, Q6_V_vmux_QVV(q_gt, v_one, v_zero));
        v_rnd = Q6_V_vmux_QVV(q_gt, Q6_V_vsplat_R((int32_t)(1u << k)), v_rnd);
    }

    if (c->ffn16) {
        v_s   = Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(v_s, Q6_V_vsplat_R((int32_t)c->f16_relax)), v_zero);
        v_rnd = Q6_Vuw_vlsr_VuwR(Q6_Vw_vasl_VwVw(v_one, v_s), 1);
    }
    const HVX_Vector v_pow2s = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(127), v_s), 23);
    const HVX_Vector v_sc_sh = Q6_Vsf_vmpy_VsfVsf(v_sc, v_pow2s);
    const HVX_Vector v_ws_sc = has_ws ? Q6_Vsf_vmpy_VsfVsf(v_sc, Q6_Vsf_equals_Vw(v_ws)) : v_zero;

    const HVX_Vector v_off = has_ws
        ? Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(v_zero, Q6_Vw_vasl_VwR(v_ws, 7)), v_rnd)
        : v_rnd;
    const HVX_Vector v_vh0 = Q6_V_vor_VV(Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_s), 10),
                                         Q6_V_vsplat_R((int32_t)(128u << 23)));
    const HVX_Vector v_vh2 = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_s), 10);

    *(HVX_Vector *)(c->col_sc_sh[m_idx] + col0) = v_sc_sh;
    *(HVX_Vector *)(c->col_ws_sc[m_idx] + col0) = v_ws_sc;
    if (c->ffn16) {
        mt_v6x_wcache_entry_t *e = c->wc[m_idx];
        HVX_Vector v_st = v_sc_sh;
        if (m_idx == 1u) {
            if (c->d->inv_fold_w2) {
                v_st = Q6_Vsf_vmpy_VsfVsf(v_st, mt_v6x_load_u(c->d->inv_fold_w2 + col0));
            }
            v_st = Q6_Vsf_vmpy_VsfVsf(v_st, mt_v6x_vsplat_f32(-0.25f));
        }

        const HVX_Vector v_qs = Q6_Vqf32_vmpy_VsfVsf(v_st, mt_v6x_vsplat_f32((m_idx == 0u) ? MT_V6X_F16_GAIN1 : MT_V6X_F16_GAIN3));
        const HVX_Vector v_zw = Q6_Vw_vasr_VwVw(
            Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(v_ws, (int32_t)(9u - c->f16_relax)), v_rnd), v_s);
        *(HVX_Vector *)(e->f16_s + (size_t)col0 * 2u) = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_qs, v_qs));
        *(HVX_Vector *)(e->f16_z + (size_t)col0 * 2u) = Q6_Vh_vshuffe_VhVh(v_zw, v_zw);
        const uint32_t zm = mt_v6x_hmax_u32(Q6_Vw_vabs_Vw(v_zw));
        const uint32_t sm = mt_v6x_hmax_u32(Q6_V_vand_VV(v_st, Q6_V_vsplat_R(0x7FFFFFFF)));
        unsigned int cur = atomic_load_explicit(&e->f16_zcap, memory_order_relaxed);
        while (zm > cur && !atomic_compare_exchange_weak_explicit(&e->f16_zcap, &cur, zm,
                                                                  memory_order_relaxed, memory_order_relaxed)) { }
        if (zm > 32767u || sm > 0x3FF33333u) {
            atomic_store_explicit(&e->f16_bad, 1u, memory_order_relaxed);
        }
    }

    HVX_Vector *vt_dst = (HVX_Vector *)mt_v6x_vh_ptr(c, b_buf, m_idx, col_tile, pj);
    HVX_Vector *l2_dst = (HVX_Vector *)(c->vh_ddr[m_idx] + (size_t)col_tile * 512u);
    vt_dst[0] = v_vh0; vt_dst[1] = v_off; vt_dst[2] = v_vh2; vt_dst[3] = v_off;
    l2_dst[0] = v_vh0; l2_dst[1] = v_off; l2_dst[2] = v_vh2; l2_dst[3] = v_off;
    mt_v6x_syncht();
}

static void mt_v6x_copy_vh_col_tile_hvx(const mt_v6x_ctx_t *c, uint32_t ch, uint32_t b_buf,
                                        uint32_t m_idx, uint32_t pj) {
    const uint32_t col_tile = ch * c->plan.bn + pj;
    const HVX_Vector *l2_src = (const HVX_Vector *)(c->vh_ddr[m_idx] + (size_t)col_tile * 512u);
    HVX_Vector       *vt_dst = (HVX_Vector *)mt_v6x_vh_ptr(c, b_buf, m_idx, col_tile, pj);
    vt_dst[0] = l2_src[0];
    vt_dst[1] = l2_src[1];
    vt_dst[2] = l2_src[2];
    vt_dst[3] = l2_src[3];
    mt_v6x_syncht();
}

static inline uint8_t *mt_v6x_va_slot_rg(const mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg) {
    return c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b + (size_t)rg * 128u;
}

static void mt_v6x_pack_hot_rg(mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg) {
    const float   *hot_in = c->d->hot_act_f32;
    const uint32_t k_hot  = c->k_hot;
    const uint32_t kt_hot = c->kt_hot;
    const uint32_t row0   = tile * 64u + rg * 4u;
    const uint32_t fbi    = (rg < 8u) ? 0u : 1u;
    const uint32_t fr0    = (rg & 7u) * 2u;
    const uint32_t sl     = (uint32_t)c->slot_lut[tile];
    const bool     al     = (((uintptr_t)hot_in & 127u) == 0u);
    const HVX_Vector v_amask = Q6_V_vsplat_R(0x7FFFFFFFu);
    const HVX_Vector v_zero  = Q6_V_vzero();
    uint8_t *slot_base = c->va_hot + ((size_t)sl * 2u + fbi) * (size_t)kt_hot * 2048u;

    for (uint32_t p = 0u; p < 2u; ++p) {
        const uint32_t re = row0 + 2u * p;
        const uint32_t ro = re + 1u;
        float sce = 0.0f, inve = 0.0f, sco = 0.0f, invo = 0.0f;
        const float *pe = (re < c->M) ? (hot_in + (size_t)re * k_hot) : NULL;
        const float *po = (ro < c->M) ? (hot_in + (size_t)ro * k_hot) : NULL;
        if (pe) {
            HVX_Vector vm = v_zero;
            for (uint32_t k = 0u; k < k_hot; k += 32u) {
                const HVX_Vector v = al ? *(const HVX_Vector *)(pe + k) : mt_v6x_load_u(pe + k);
                vm = Q6_Vw_vmax_VwVw(vm, Q6_V_vand_VV(v, v_amask));
            }
            mt_v6x_hot_pow2_from_max_u(mt_v6x_hmax_u32(vm), &sce, &inve);
            mt_v6x_hot_row_sc[re] = sce;
        }
        if (po) {
            HVX_Vector vm = v_zero;
            for (uint32_t k = 0u; k < k_hot; k += 32u) {
                const HVX_Vector v = al ? *(const HVX_Vector *)(po + k) : mt_v6x_load_u(po + k);
                vm = Q6_Vw_vmax_VwVw(vm, Q6_V_vand_VV(v, v_amask));
            }
            mt_v6x_hot_pow2_from_max_u(mt_v6x_hmax_u32(vm), &sco, &invo);
            mt_v6x_hot_row_sc[ro] = sco;
        }
        const HVX_Vector v_ie = mt_v6x_vsplat_f32(inve);
        const HVX_Vector v_io = mt_v6x_vsplat_f32(invo);
        for (uint32_t k = 0u; k < kt_hot; ++k) {
            const HVX_Vector f0 = pe ? Q6_Vsf_vmpy_VsfVsf(al ? *(const HVX_Vector *)(pe + k * 32u)
                                                             : mt_v6x_load_u(pe + k * 32u), v_ie) : v_zero;
            const HVX_Vector f1 = po ? Q6_Vsf_vmpy_VsfVsf(al ? *(const HVX_Vector *)(po + k * 32u)
                                                             : mt_v6x_load_u(po + k * 32u), v_io) : v_zero;
            HVX_Vector *tdst = (HVX_Vector *)(slot_base + (size_t)k * 2048u);
            tdst[fr0 + p] = mt_v6x_f32pair_to_hmx_f16(f0, f1);
        }
    }
}

static __attribute__((noinline)) void mt_v6x_pack_raw_f16_h32_rg(
    mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg, uint32_t ith
) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t row0    = tile * 64u + rg * 4u;
    const uint32_t K       = c->K;
    const uint32_t kt_full4 = (K >> 7) * 4u;
    const uint16_t *a16    = (const uint16_t *)d->a_ptr;
    const float    *wf     = c->eff_wf;
    const bool a_aligned   = (((uintptr_t)a16 & 127u) == 0u);
    const bool wf_al       = (wf != NULL) && (((uintptr_t)wf & 127u) == 0u);
    const uint32_t row_bytes = K * 2u;
    const uint32_t u8_stride = K + 128u;
    uint8_t *u8_base = (uint8_t *)mt_v6x_rot_f16[ith];
    float   *rf      = mt_v6x_rot_f32[ith];
    uint8_t *t_dst   = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
    uint8_t *ddr_t   = (c->plan.ws_1pass && c->plan.n_chunks > 1u && c->a_u8_ddr != NULL)
                     ? (c->a_u8_ddr + (size_t)tile * c->plan.va_slot_b) : NULL;
    const HVX_Vector v_pinf = mt_v6x_vsplat_f32(1e30f);
    const HVX_Vector v_ninf = mt_v6x_vsplat_f32(-1e30f);
    bool tile_hi_dyn = false;

    if (row0 < c->M) {
        const uint32_t nr0 = (c->M - row0 >= 4u) ? 4u : (c->M - row0);
        if (row_bytes <= 16384u) {
            mt_v6x_l2fetch_1d(a16 + (size_t)row0 * K, nr0 * row_bytes);
        } else {
            mt_v6x_l2fetch_1d(a16 + (size_t)row0 * K, row_bytes);
        }
    }

    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = row0 + q;
        const bool is_last_q = (q == 3u);
        if (r >= c->M) {
            if (!is_last_q) {
                uint8_t *u8_r = u8_base + (size_t)q * u8_stride;
                const HVX_Vector vz = Q6_V_vzero();
                for (uint32_t k = 0u; k < K; k += 128u) *(HVX_Vector *)(u8_r + k) = vz;
            } else {
                const uint8_t *u0 = u8_base + 0u * (size_t)u8_stride;
                const uint8_t *u1 = u8_base + 1u * (size_t)u8_stride;
                const uint8_t *u2 = u8_base + 2u * (size_t)u8_stride;
                const HVX_Vector vz = Q6_V_vzero();
                for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
                    const uint32_t k0 = kt0 * 32u;
                    mt_v6x_pack_4rows_u8_k128(t_dst + (size_t)kt0 * 2048u,
                        ddr_t ? (ddr_t + (size_t)kt0 * 2048u) : NULL, rg,
                        *(const HVX_Vector *)(u0 + k0), *(const HVX_Vector *)(u1 + k0),
                        *(const HVX_Vector *)(u2 + k0), vz);
                }
            }
            continue;
        }
        if (r + 4u < c->M) {
            mt_v6x_l2fetch_1d(a16 + (size_t)(r + 4u) * K, row_bytes);
        }

        const uint16_t *xr_base = a16 + (size_t)r * K;
        HVX_Vector vn = v_pinf, vx = v_ninf;
        if (wf && wf_al && a_aligned) {
            for (uint32_t k = 0u; k < K; k += 128u) {
                const HVX_VectorPair p01 = mt_v6x_seq_f16_to_f32pair(*(const HVX_Vector *)(xr_base + k + 0u));
                const HVX_VectorPair p23 = mt_v6x_seq_f16_to_f32pair(*(const HVX_Vector *)(xr_base + k + 64u));
                HVX_Vector v0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p01), *(const HVX_Vector *)(wf + k + 0u));
                HVX_Vector v1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p01), *(const HVX_Vector *)(wf + k + 32u));
                HVX_Vector v2 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p23), *(const HVX_Vector *)(wf + k + 64u));
                HVX_Vector v3 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p23), *(const HVX_Vector *)(wf + k + 96u));
                mt_v6x_fwht32_qf32_to_sf_x4(&v0, &v1, &v2, &v3);
                *(HVX_Vector *)(rf + k + 0u)  = v0;
                *(HVX_Vector *)(rf + k + 32u) = v1;
                *(HVX_Vector *)(rf + k + 64u) = v2;
                *(HVX_Vector *)(rf + k + 96u) = v3;
                vn = Q6_Vsf_vmin_VsfVsf(vn, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                vx = Q6_Vsf_vmax_VsfVsf(vx, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
            }
        } else {
            for (uint32_t k = 0u; k < K; k += 128u) {
                const HVX_Vector bh0 = a_aligned ? *(const HVX_Vector *)(xr_base + k + 0u)  : mt_v6x_load_u(xr_base + k + 0u);
                const HVX_Vector bh1 = a_aligned ? *(const HVX_Vector *)(xr_base + k + 64u) : mt_v6x_load_u(xr_base + k + 64u);
                const HVX_VectorPair p01 = mt_v6x_seq_f16_to_f32pair(bh0);
                const HVX_VectorPair p23 = mt_v6x_seq_f16_to_f32pair(bh1);
                HVX_Vector v0 = Q6_V_lo_W(p01), v1 = Q6_V_hi_W(p01);
                HVX_Vector v2 = Q6_V_lo_W(p23), v3 = Q6_V_hi_W(p23);
                if (wf) {
                    v0 = Q6_Vqf32_vmpy_VsfVsf(v0, wf_al ? *(const HVX_Vector *)(wf + k + 0u)  : mt_v6x_load_u(wf + k + 0u));
                    v1 = Q6_Vqf32_vmpy_VsfVsf(v1, wf_al ? *(const HVX_Vector *)(wf + k + 32u) : mt_v6x_load_u(wf + k + 32u));
                    v2 = Q6_Vqf32_vmpy_VsfVsf(v2, wf_al ? *(const HVX_Vector *)(wf + k + 64u) : mt_v6x_load_u(wf + k + 64u));
                    v3 = Q6_Vqf32_vmpy_VsfVsf(v3, wf_al ? *(const HVX_Vector *)(wf + k + 96u) : mt_v6x_load_u(wf + k + 96u));
                    mt_v6x_fwht32_qf32_to_sf_x4(&v0, &v1, &v2, &v3);
                } else {
                    mt_v6x_fwht32_f32_x4(&v0, &v1, &v2, &v3);
                }
                *(HVX_Vector *)(rf + k + 0u)  = v0;
                *(HVX_Vector *)(rf + k + 32u) = v1;
                *(HVX_Vector *)(rf + k + 64u) = v2;
                *(HVX_Vector *)(rf + k + 96u) = v3;
                vn = Q6_Vsf_vmin_VsfVsf(vn, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                vx = Q6_Vsf_vmax_VsfVsf(vx, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
            }
        }

        const float mn  = mt_v6x_hmin_f32(vn);
        const float mx  = mt_v6x_hmax_f32(vx);
        const float rlo = MT_V6X_MIN(mn, 0.0f);
        const float rhi = MT_V6X_MAX(mx, 0.0f);
        const float raw_rng = rhi - rlo;
        float sa = 0.0f, inv = 0.0f;
        int32_t zp = 0;
        if (raw_rng > 1e-12f) {
            sa  = raw_rng * (1.0f / 255.0f);
            inv = 255.0f / raw_rng;
            zp  = mt_v6x_round_nonneg_i32(-rlo * inv);
            if (zp < 0) zp = 0;
            if (zp > 255) zp = 255;
        }
        if (c->use_2bank && (MT_V6X_MAX(fabsf(mn), fabsf(mx)) > 40000.0f ||
                             (K >= 1024u && (zp < 20 || zp > 235)))) {
            tile_hi_dyn = true;
        }
        mt_v6x_row_sa[r] = sa;
        mt_v6x_row_zp[r] = (uint32_t)zp;

        const int32_t    inv_bits = (int32_t)mt_v6x_f32_to_bits(inv);
        const HVX_Vector v_mzp    = mt_v6x_vsplat_f32(12582912.0f + (float)zp);
        if (!is_last_q) {
            uint8_t *u8_r = u8_base + (size_t)q * u8_stride;
            for (uint32_t k = 0u; k < K; k += 128u) {
                *(HVX_Vector *)(u8_r + k) = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(
                    *(const HVX_Vector *)(rf + k + 0u),  *(const HVX_Vector *)(rf + k + 32u),
                    *(const HVX_Vector *)(rf + k + 64u), *(const HVX_Vector *)(rf + k + 96u),
                    inv_bits, v_mzp);
            }
        } else {
            const uint8_t *u0 = u8_base + 0u * (size_t)u8_stride;
            const uint8_t *u1 = u8_base + 1u * (size_t)u8_stride;
            const uint8_t *u2 = u8_base + 2u * (size_t)u8_stride;
            for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
                const uint32_t k0 = kt0 * 32u;
                const HVX_Vector u3 = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(
                    *(const HVX_Vector *)(rf + k0 + 0u),  *(const HVX_Vector *)(rf + k0 + 32u),
                    *(const HVX_Vector *)(rf + k0 + 64u), *(const HVX_Vector *)(rf + k0 + 96u),
                    inv_bits, v_mzp);
                mt_v6x_pack_4rows_u8_k128(t_dst + (size_t)kt0 * 2048u,
                    ddr_t ? (ddr_t + (size_t)kt0 * 2048u) : NULL, rg,
                    *(const HVX_Vector *)(u0 + k0), *(const HVX_Vector *)(u1 + k0),
                    *(const HVX_Vector *)(u2 + k0), u3);
            }
        }
    }
    if (tile_hi_dyn) {
        atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
    }
}

static __attribute__((noinline)) void mt_v6x_pack_bf16_rot_rg(
    mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg
) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t row0    = tile * 64u + rg * 4u;
    const uint32_t K       = c->K;
    const uint32_t kt_full4 = (K >> 7) * 4u;
    const uint16_t *a_bf16 = (const uint16_t *)d->a_ptr;
    const bool a_aligned   = (((uintptr_t)a_bf16 & 127u) == 0u);
    uint8_t *t_dst         = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
    uint8_t *ddr_t         = (c->plan.ws_1pass && c->plan.n_chunks > 1u && c->a_u8_ddr != NULL)
                           ? (c->a_u8_ddr + (size_t)tile * c->plan.va_slot_b) : NULL;

    int32_t inv_b[4] = {0, 0, 0, 0};
    float   mzp_f[4] = {12582912.0f, 12582912.0f, 12582912.0f, 12582912.0f};
    const uint16_t *rp[4] = {NULL, NULL, NULL, NULL};
    bool tile_hi_dyn = false;
    const HVX_Vector v_pinf = mt_v6x_vsplat_f32(1e30f);
    const HVX_Vector v_ninf = mt_v6x_vsplat_f32(-1e30f);

    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = row0 + q;
        if (r >= c->M) continue;
        rp[q] = a_bf16 + (size_t)r * K;
        float xmin = 0.0f, xmax = 0.0f;
        if (d->a_row_minmax) {
            xmin = d->a_row_minmax[2u * r + 0u];
            xmax = d->a_row_minmax[2u * r + 1u];
        } else {
            HVX_Vector vn = v_pinf, vx = v_ninf;
            for (uint32_t k = 0u; k < K; k += 128u) {
                const HVX_Vector b0 = a_aligned ? *(const HVX_Vector *)(rp[q] + k + 0u)  : mt_v6x_load_u(rp[q] + k + 0u);
                const HVX_Vector b1 = a_aligned ? *(const HVX_Vector *)(rp[q] + k + 64u) : mt_v6x_load_u(rp[q] + k + 64u);
                HVX_VectorPair p01 = mt_v6x_seq_bf16_to_f32pair(b0);
                HVX_VectorPair p23 = mt_v6x_seq_bf16_to_f32pair(b1);
                vn = Q6_Vsf_vmin_VsfVsf(vn, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(p01), Q6_V_hi_W(p01)),
                                                               Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(p23), Q6_V_hi_W(p23))));
                vx = Q6_Vsf_vmax_VsfVsf(vx, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p01), Q6_V_hi_W(p01)),
                                                               Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p23), Q6_V_hi_W(p23))));
            }
            xmin = mt_v6x_hmin_f32(vn);
            xmax = mt_v6x_hmax_f32(vx);
        }
        if (xmin > 0.0f) xmin = 0.0f;
        if (xmax < 0.0f) xmax = 0.0f;
        float rng = xmax - xmin;
        if (rng < 1e-8f) rng = 1e-8f;
        const float sa  = rng * (1.0f / 255.0f);
        const float inv = 255.0f / rng;
        int32_t zp = mt_v6x_round_nonneg_i32(-xmin * inv);
        if (zp < 0) zp = 0;
        if (zp > 255) zp = 255;
        if (c->use_2bank && (rng > 40000.0f || (K >= 1024u && (zp < 20 || zp > 235)))) {
            tile_hi_dyn = true;
        }
        mt_v6x_row_sa[r] = sa;
        mt_v6x_row_zp[r] = (uint32_t)zp;
        inv_b[q] = (int32_t)mt_v6x_f32_to_bits(inv);
        mzp_f[q] = 12582912.0f + (float)zp;
    }
    if (tile_hi_dyn) {
        atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
    }

    const HVX_Vector vm0 = mt_v6x_vsplat_f32(mzp_f[0]);
    const HVX_Vector vm1 = mt_v6x_vsplat_f32(mzp_f[1]);
    const HVX_Vector vm2 = mt_v6x_vsplat_f32(mzp_f[2]);
    const HVX_Vector vm3 = mt_v6x_vsplat_f32(mzp_f[3]);
    const int32_t ib0 = inv_b[0], ib1 = inv_b[1], ib2 = inv_b[2], ib3 = inv_b[3];
    const uint16_t *r0 = rp[0], *r1 = rp[1], *r2 = rp[2], *r3 = rp[3];

    if (a_aligned && r0 && r1 && r2 && r3) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            if (row0 + 4u + q < c->M) {
                mt_v6x_l2fetch_1d(a_bf16 + (size_t)(row0 + 4u + q) * K, K * 2u);
            }
        }
        for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
            const uint32_t k0 = kt0 * 32u;
            HVX_VectorPair p0a = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(r0 + k0 + 0u));
            HVX_VectorPair p0b = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(r0 + k0 + 64u));
            const HVX_Vector u0 = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a), Q6_V_lo_W(p0b), Q6_V_hi_W(p0b), ib0, vm0);

            HVX_VectorPair p1a = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(r1 + k0 + 0u));
            HVX_VectorPair p1b = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(r1 + k0 + 64u));
            const HVX_Vector u1 = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a), Q6_V_lo_W(p1b), Q6_V_hi_W(p1b), ib1, vm1);

            HVX_VectorPair p2a = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(r2 + k0 + 0u));
            HVX_VectorPair p2b = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(r2 + k0 + 64u));
            const HVX_Vector u2 = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(Q6_V_lo_W(p2a), Q6_V_hi_W(p2a), Q6_V_lo_W(p2b), Q6_V_hi_W(p2b), ib2, vm2);

            HVX_VectorPair p3a = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(r3 + k0 + 0u));
            HVX_VectorPair p3b = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(r3 + k0 + 64u));
            const HVX_Vector u3 = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(Q6_V_lo_W(p3a), Q6_V_hi_W(p3a), Q6_V_lo_W(p3b), Q6_V_hi_W(p3b), ib3, vm3);

            mt_v6x_pack_4rows_u8_k128(t_dst + (size_t)kt0 * 2048u,
                                      ddr_t ? (ddr_t + (size_t)kt0 * 2048u) : NULL, rg, u0, u1, u2, u3);
        }
    } else {
        for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
            const uint32_t k0 = kt0 * 32u;
            HVX_Vector u0 = Q6_V_vzero(), u1 = Q6_V_vzero(), u2 = Q6_V_vzero(), u3 = Q6_V_vzero();
            if (r0) {
                HVX_VectorPair pa = mt_v6x_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(r0 + k0) : mt_v6x_load_u(r0 + k0));
                HVX_VectorPair pb = mt_v6x_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(r0 + k0 + 64u) : mt_v6x_load_u(r0 + k0 + 64u));
                u0 = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(Q6_V_lo_W(pa), Q6_V_hi_W(pa), Q6_V_lo_W(pb), Q6_V_hi_W(pb), ib0, vm0);
            }
            if (r1) {
                HVX_VectorPair pa = mt_v6x_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(r1 + k0) : mt_v6x_load_u(r1 + k0));
                HVX_VectorPair pb = mt_v6x_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(r1 + k0 + 64u) : mt_v6x_load_u(r1 + k0 + 64u));
                u1 = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(Q6_V_lo_W(pa), Q6_V_hi_W(pa), Q6_V_lo_W(pb), Q6_V_hi_W(pb), ib1, vm1);
            }
            if (r2) {
                HVX_VectorPair pa = mt_v6x_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(r2 + k0) : mt_v6x_load_u(r2 + k0));
                HVX_VectorPair pb = mt_v6x_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(r2 + k0 + 64u) : mt_v6x_load_u(r2 + k0 + 64u));
                u2 = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(Q6_V_lo_W(pa), Q6_V_hi_W(pa), Q6_V_lo_W(pb), Q6_V_hi_W(pb), ib2, vm2);
            }
            if (r3) {
                HVX_VectorPair pa = mt_v6x_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(r3 + k0) : mt_v6x_load_u(r3 + k0));
                HVX_VectorPair pb = mt_v6x_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(r3 + k0 + 64u) : mt_v6x_load_u(r3 + k0 + 64u));
                u3 = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(Q6_V_lo_W(pa), Q6_V_hi_W(pa), Q6_V_lo_W(pb), Q6_V_hi_W(pb), ib3, vm3);
            }
            mt_v6x_pack_4rows_u8_k128(t_dst + (size_t)kt0 * 2048u,
                                      ddr_t ? (ddr_t + (size_t)kt0 * 2048u) : NULL, rg, u0, u1, u2, u3);
        }
    }
}

static __attribute__((noinline)) void mt_v6x_pack_op70_bf16_h32_rg(
    mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg, uint32_t ith
) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t row0    = tile * 64u + rg * 4u;
    const uint32_t K       = c->K;
    const uint32_t kt_full4 = (K >> 7) * 4u;
    const float inv_K      = 1.0f / (float)K;
    const uint16_t *a16    = (const uint16_t *)d->a_ptr;
    const float    *wf     = c->eff_wf;
    const bool a_aligned   = (((uintptr_t)a16 & 127u) == 0u);
    const bool wf_al       = (wf != NULL) && (((uintptr_t)wf & 127u) == 0u);
    const uint32_t row_bytes = K * 2u;
    const uint32_t u8_stride = K + 128u;
    uint8_t *u8_base = (uint8_t *)mt_v6x_rot_f16[ith];
    float   *rf      = mt_v6x_rot_f32[ith];
    uint8_t *t_dst   = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
    uint8_t *ddr_t   = (c->plan.ws_1pass && c->plan.n_chunks > 1u && c->a_u8_ddr != NULL)
                     ? (c->a_u8_ddr + (size_t)tile * c->plan.va_slot_b) : NULL;
    const HVX_Vector v_pinf = mt_v6x_vsplat_f32(1e30f);
    const HVX_Vector v_ninf = mt_v6x_vsplat_f32(-1e30f);
    bool tile_hi_dyn = false;

    if (row0 < c->M) {
        const uint32_t nr0 = (c->M - row0 >= 4u) ? 4u : (c->M - row0);
        if (row_bytes <= 16384u) {
            mt_v6x_l2fetch_1d(a16 + (size_t)row0 * K, nr0 * row_bytes);
        } else {
            mt_v6x_l2fetch_1d(a16 + (size_t)row0 * K, row_bytes);
        }
    }

    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = row0 + q;
        const bool is_last_q = (q == 3u);
        if (r >= c->M) {
            if (!is_last_q) {
                uint8_t *u8_r = u8_base + (size_t)q * u8_stride;
                const HVX_Vector vz = Q6_V_vzero();
                for (uint32_t k = 0u; k < K; k += 128u) *(HVX_Vector *)(u8_r + k) = vz;
            } else {
                const uint8_t *u0 = u8_base + 0u * (size_t)u8_stride;
                const uint8_t *u1 = u8_base + 1u * (size_t)u8_stride;
                const uint8_t *u2 = u8_base + 2u * (size_t)u8_stride;
                const HVX_Vector vz = Q6_V_vzero();
                for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
                    const uint32_t k0 = kt0 * 32u;
                    mt_v6x_pack_4rows_u8_k128(t_dst + (size_t)kt0 * 2048u,
                        ddr_t ? (ddr_t + (size_t)kt0 * 2048u) : NULL, rg,
                        *(const HVX_Vector *)(u0 + k0), *(const HVX_Vector *)(u1 + k0),
                        *(const HVX_Vector *)(u2 + k0), vz);
                }
            }
            continue;
        }
        if (r + 4u < c->M) {
            mt_v6x_l2fetch_1d(a16 + (size_t)(r + 4u) * K, row_bytes);
        }

        const uint16_t *xr_base = a16 + (size_t)r * K;

        HVX_VectorPair sqp0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
        HVX_VectorPair sqp1 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
        if (a_aligned) {
            for (uint32_t k = 0u; k < K; k += 128u) {
                const HVX_Vector b0 = *(const HVX_Vector *)(xr_base + k + 0u);
                const HVX_Vector b1 = *(const HVX_Vector *)(xr_base + k + 64u);
                sqp0 = Q6_Wsf_vmpyacc_WsfVbfVbf(sqp0, b0, b0);
                sqp1 = Q6_Wsf_vmpyacc_WsfVbfVbf(sqp1, b1, b1);
            }
        } else {
            for (uint32_t k = 0u; k < K; k += 128u) {
                const HVX_Vector b0 = mt_v6x_load_u(xr_base + k + 0u);
                const HVX_Vector b1 = mt_v6x_load_u(xr_base + k + 64u);
                sqp0 = Q6_Wsf_vmpyacc_WsfVbfVbf(sqp0, b0, b0);
                sqp1 = Q6_Wsf_vmpyacc_WsfVbfVbf(sqp1, b1, b1);
            }
        }
        const HVX_Vector sq_v = Q6_Vsf_vadd_VsfVsf(
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sqp0), Q6_V_hi_W(sqp0)),
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sqp1), Q6_V_hi_W(sqp1)));
        const float mean = mt_v6x_hsum_f32(sq_v) * inv_K;
        float inv_rms = 0.0f;
        if (mt_v6x_isfinite_f32(mean) && mean >= 0.0f) {
            inv_rms = mt_v6x_rsqrtf_exact(mean + d->op70_eps);
            if (!mt_v6x_isfinite_f32(inv_rms)) inv_rms = 0.0f;
        }

        HVX_Vector vn = v_pinf, vx = v_ninf;
        const HVX_Vector v_inv_qf = mt_v6x_sf_to_qf32(mt_v6x_vsplat_f32(inv_rms));
        if (wf && wf_al && a_aligned) {
            for (uint32_t k = 0u; k < K; k += 128u) {
                const HVX_VectorPair p01 = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(xr_base + k + 0u));
                const HVX_VectorPair p23 = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(xr_base + k + 64u));
                HVX_Vector v0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p01), *(const HVX_Vector *)(wf + k + 0u)),  v_inv_qf);
                HVX_Vector v1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p01), *(const HVX_Vector *)(wf + k + 32u)), v_inv_qf);
                HVX_Vector v2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p23), *(const HVX_Vector *)(wf + k + 64u)), v_inv_qf);
                HVX_Vector v3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p23), *(const HVX_Vector *)(wf + k + 96u)), v_inv_qf);
                mt_v6x_fwht32_qf32_to_sf_x4(&v0, &v1, &v2, &v3);
                *(HVX_Vector *)(rf + k + 0u)  = v0;
                *(HVX_Vector *)(rf + k + 32u) = v1;
                *(HVX_Vector *)(rf + k + 64u) = v2;
                *(HVX_Vector *)(rf + k + 96u) = v3;
                vn = Q6_Vsf_vmin_VsfVsf(vn, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                vx = Q6_Vsf_vmax_VsfVsf(vx, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
            }
        } else {
            const int32_t inv_b = (int32_t)mt_v6x_f32_to_bits(inv_rms);
            for (uint32_t k = 0u; k < K; k += 128u) {
                const HVX_VectorPair p01 = mt_v6x_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(xr_base + k + 0u)  : mt_v6x_load_u(xr_base + k + 0u));
                const HVX_VectorPair p23 = mt_v6x_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(xr_base + k + 64u) : mt_v6x_load_u(xr_base + k + 64u));
                HVX_Vector v0, v1, v2, v3;
                if (wf) {
                    v0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p01), wf_al ? *(const HVX_Vector *)(wf + k + 0u)  : mt_v6x_load_u(wf + k + 0u)),  v_inv_qf);
                    v1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p01), wf_al ? *(const HVX_Vector *)(wf + k + 32u) : mt_v6x_load_u(wf + k + 32u)), v_inv_qf);
                    v2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p23), wf_al ? *(const HVX_Vector *)(wf + k + 64u) : mt_v6x_load_u(wf + k + 64u)), v_inv_qf);
                    v3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p23), wf_al ? *(const HVX_Vector *)(wf + k + 96u) : mt_v6x_load_u(wf + k + 96u)), v_inv_qf);
                } else {
                    v0 = Q6_Vqf32_vmpy_VsfRsf(Q6_V_lo_W(p01), inv_b);
                    v1 = Q6_Vqf32_vmpy_VsfRsf(Q6_V_hi_W(p01), inv_b);
                    v2 = Q6_Vqf32_vmpy_VsfRsf(Q6_V_lo_W(p23), inv_b);
                    v3 = Q6_Vqf32_vmpy_VsfRsf(Q6_V_hi_W(p23), inv_b);
                }
                mt_v6x_fwht32_qf32_to_sf_x4(&v0, &v1, &v2, &v3);
                *(HVX_Vector *)(rf + k + 0u)  = v0;
                *(HVX_Vector *)(rf + k + 32u) = v1;
                *(HVX_Vector *)(rf + k + 64u) = v2;
                *(HVX_Vector *)(rf + k + 96u) = v3;
                vn = Q6_Vsf_vmin_VsfVsf(vn, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                vx = Q6_Vsf_vmax_VsfVsf(vx, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
            }
        }

        const float mn  = mt_v6x_hmin_f32(vn);
        const float mx  = mt_v6x_hmax_f32(vx);
        const float rlo = MT_V6X_MIN(mn, 0.0f);
        const float rhi = MT_V6X_MAX(mx, 0.0f);
        const float raw_rng = rhi - rlo;
        float sa = 0.0f, inv = 0.0f;
        int32_t zp = 0;
        if (raw_rng > 1e-12f) {
            sa  = raw_rng * (1.0f / 255.0f);
            inv = 255.0f / raw_rng;
            zp  = mt_v6x_round_nonneg_i32(-rlo * inv);
            if (zp < 0) zp = 0;
            if (zp > 255) zp = 255;
        }
        if (c->use_2bank && (MT_V6X_MAX(fabsf(mn), fabsf(mx)) > 40000.0f ||
                             (K >= 1024u && (zp < 20 || zp > 235)))) {
            tile_hi_dyn = true;
        }
        mt_v6x_row_sa[r] = sa;
        mt_v6x_row_zp[r] = (uint32_t)zp;

        const int32_t    inv_bits = (int32_t)mt_v6x_f32_to_bits(inv);
        const HVX_Vector v_mzp    = mt_v6x_vsplat_f32(12582912.0f + (float)zp);
        if (!is_last_q) {
            uint8_t *u8_r = u8_base + (size_t)q * u8_stride;
            for (uint32_t k = 0u; k < K; k += 128u) {
                *(HVX_Vector *)(u8_r + k) = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(
                    *(const HVX_Vector *)(rf + k + 0u),  *(const HVX_Vector *)(rf + k + 32u),
                    *(const HVX_Vector *)(rf + k + 64u), *(const HVX_Vector *)(rf + k + 96u),
                    inv_bits, v_mzp);
            }
        } else {
            const uint8_t *u0 = u8_base + 0u * (size_t)u8_stride;
            const uint8_t *u1 = u8_base + 1u * (size_t)u8_stride;
            const uint8_t *u2 = u8_base + 2u * (size_t)u8_stride;
            for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
                const uint32_t k0 = kt0 * 32u;
                const HVX_Vector u3 = mt_v6x_quant_4vec_f32_to_u8_rne_rsf(
                    *(const HVX_Vector *)(rf + k0 + 0u),  *(const HVX_Vector *)(rf + k0 + 32u),
                    *(const HVX_Vector *)(rf + k0 + 64u), *(const HVX_Vector *)(rf + k0 + 96u),
                    inv_bits, v_mzp);
                mt_v6x_pack_4rows_u8_k128(t_dst + (size_t)kt0 * 2048u,
                    ddr_t ? (ddr_t + (size_t)kt0 * 2048u) : NULL, rg,
                    *(const HVX_Vector *)(u0 + k0), *(const HVX_Vector *)(u1 + k0),
                    *(const HVX_Vector *)(u2 + k0), u3);
            }
        }
    }
    if (tile_hi_dyn) {
        atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
    }
}

static void mt_v6x_pack_one_rg(mt_v6x_ctx_t *c, uint32_t g, uint32_t ith) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t tile = g >> 4;
    const uint32_t rg   = g & 15u;
    const uint32_t row0 = tile * 64u + rg * 4u;
    if (c->protob_hot && c->nw == 1u) {
        mt_v6x_pack_hot_rg(c, tile, rg);
    }
    if (d->pro_mode == MT_V6X_PRO_BF16_ROT) {
        mt_v6x_pack_bf16_rot_rg(c, tile, rg);
        return;
    }
    if (d->pro_mode == MT_V6X_PRO_FUSED_OP70_BF16 && c->use_h32) {
        mt_v6x_pack_op70_bf16_h32_rg(c, tile, rg, ith);
        return;
    }
    if (d->pro_mode == MT_V6X_PRO_RAW_F16 && c->use_h32) {
        mt_v6x_pack_raw_f16_h32_rg(c, tile, rg, ith);
        return;
    }
    const uint32_t K    = c->K;
    const uint32_t kv64 = K >> 6;
    const uint32_t kt_full4 = (K >> 7) * 4u;
    const float inv_K   = 1.0f / (float)K;
    uint8_t *ddr_t      = (c->plan.ws_1pass && c->plan.n_chunks > 1u && c->a_u8_ddr != NULL)
                        ? (c->a_u8_ddr + (size_t)tile * c->plan.va_slot_b) : NULL;

    if (d->pro_mode == MT_V6X_PRO_BF16_ROT) {
        const uint16_t *a_bf16 = (const uint16_t *)d->a_ptr;
        const bool a_aligned   = (((uintptr_t)a_bf16 & 127u) == 0u);
        const HVX_Vector v_pinf = mt_v6x_vsplat_f32(1e30f);
        const HVX_Vector v_ninf = mt_v6x_vsplat_f32(-1e30f);
        int32_t inv_bits[4];
        HVX_Vector v_zpp[4];
        const uint16_t *rp[4];
        bool tile_hi_dyn = false;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r = row0 + q;
            if (r >= c->M) {
                rp[q] = NULL;
                inv_bits[q] = 0;
                v_zpp[q] = Q6_V_vzero();
                continue;
            }
            rp[q] = a_bf16 + (size_t)r * K;
            if (r + 4u < c->M) {
                mt_v6x_l2fetch_1d(a_bf16 + (size_t)(r + 4u) * K, K * 2u);
            }
            float xmin = 0.0f, xmax = 0.0f;
            if (d->a_row_minmax) {
                xmin = d->a_row_minmax[2u * r + 0u];
                xmax = d->a_row_minmax[2u * r + 1u];
            } else {
                HVX_Vector vn = v_pinf, vx = v_ninf;
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_Vector b0 = a_aligned ? *(const HVX_Vector *)(rp[q] + k + 0u)  : mt_v6x_load_u(rp[q] + k + 0u);
                    const HVX_Vector b1 = a_aligned ? *(const HVX_Vector *)(rp[q] + k + 64u) : mt_v6x_load_u(rp[q] + k + 64u);
                    HVX_VectorPair p01 = mt_v6x_seq_bf16_to_f32pair(b0);
                    HVX_VectorPair p23 = mt_v6x_seq_bf16_to_f32pair(b1);
                    vn = Q6_Vsf_vmin_VsfVsf(vn, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(p01), Q6_V_hi_W(p01)),
                                                                   Q6_Vsf_vmin_VsfVsf(Q6_V_lo_W(p23), Q6_V_hi_W(p23))));
                    vx = Q6_Vsf_vmax_VsfVsf(vx, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p01), Q6_V_hi_W(p01)),
                                                                   Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(p23), Q6_V_hi_W(p23))));
                }
                xmin = mt_v6x_hmin_f32(vn);
                xmax = mt_v6x_hmax_f32(vx);
            }
            if (xmin > 0.0f) xmin = 0.0f;
            if (xmax < 0.0f) xmax = 0.0f;
            float rng = xmax - xmin;
            if (rng < 1e-8f) rng = 1e-8f;
            float sa = rng * (1.0f / 255.0f);
            float inv = 255.0f / rng;
            int32_t zp = mt_v6x_round_nonneg_i32(-xmin * inv);
            if (zp < 0) zp = 0;
            if (zp > 255) zp = 255;
            if (c->use_2bank && (rng > 40000.0f || (K >= 1024u && (zp < 20 || zp > 235)))) {
                tile_hi_dyn = true;
            }
            mt_v6x_row_sa[r] = sa;
            mt_v6x_row_zp[r] = (uint32_t)zp;
            inv_bits[q] = (int32_t)mt_v6x_f32_to_bits(inv);
            v_zpp[q] = mt_v6x_vsplat_f32((float)zp + 0.5f);
        }
        if (tile_hi_dyn) {
            atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
        }
        uint8_t *t_dst = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
        for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
            const uint32_t k0 = kt0 * 32u;
            HVX_Vector u8_r[4];
            for (uint32_t q = 0u; q < 4u; ++q) {
                if (!rp[q]) {
                    u8_r[q] = Q6_V_vzero();
                } else {
                    const HVX_Vector b0 = a_aligned ? *(const HVX_Vector *)(rp[q] + k0 + 0u)  : mt_v6x_load_u(rp[q] + k0 + 0u);
                    const HVX_Vector b1 = a_aligned ? *(const HVX_Vector *)(rp[q] + k0 + 64u) : mt_v6x_load_u(rp[q] + k0 + 64u);
                    HVX_VectorPair p01 = mt_v6x_seq_bf16_to_f32pair(b0);
                    HVX_VectorPair p23 = mt_v6x_seq_bf16_to_f32pair(b1);
                    u8_r[q] = mt_v6x_quant_4vec_f32_to_u8_rsf(Q6_V_lo_W(p01), Q6_V_hi_W(p01),
                                                              Q6_V_lo_W(p23), Q6_V_hi_W(p23),
                                                              inv_bits[q], v_zpp[q]);
                }
            }
            mt_v6x_pack_4rows_u8_k128(t_dst + (size_t)kt0 * 2048u,
                                      ddr_t ? (ddr_t + (size_t)kt0 * 2048u) : NULL, rg,
                                      u8_r[0], u8_r[1], u8_r[2], u8_r[3]);
        }
        return;
    }

    const bool do_op70   = (d->pro_mode == MT_V6X_PRO_FUSED_OP70_F16 ||
                            d->pro_mode == MT_V6X_PRO_FUSED_OP70_F32 ||
                            d->pro_mode == MT_V6X_PRO_FUSED_OP70_BF16);
    const bool in_bf16   = (d->pro_mode == MT_V6X_PRO_FUSED_OP70_BF16 ||
                            d->pro_mode == MT_V6X_PRO_RAW_BF16);
    const bool in_f16    = (d->pro_mode == MT_V6X_PRO_FUSED_OP70_F16 ||
                            d->pro_mode == MT_V6X_PRO_RAW_F16);
    const bool in_16b    = in_f16 || in_bf16;
    const uint16_t *a16  = (const uint16_t *)d->a_ptr;
    const float    *a32  = (const float *)d->a_ptr;
    const float    *wf   = c->eff_wf;
    const bool a_aligned = (((uintptr_t)d->a_ptr & 127u) == 0u);
    const bool wf_al     = (wf != NULL) && (((uintptr_t)wf & 127u) == 0u);
    const uint32_t row_bytes = in_16b ? (K * 2u) : (K * 4u);

    if (c->fp32_h32 || (!do_op70)) {
        const HVX_Vector v_pinf = mt_v6x_vsplat_f32(1e30f);
        const HVX_Vector v_ninf = mt_v6x_vsplat_f32(-1e30f);
        const uint32_t u8_stride = K + 128u;
        uint8_t *u8_base = (uint8_t *)mt_v6x_rot_f16[ith];
        float   *rf      = mt_v6x_rot_f32[ith];
        uint8_t *t_dst   = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
        bool tile_hi_dyn = false;

        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r = row0 + q;
            const bool is_last_q = (q == 3u);
            if (r >= c->M) {
                if (!is_last_q) {
                    uint8_t *u8_r = u8_base + (size_t)q * u8_stride;
                    const HVX_Vector vz = Q6_V_vzero();
                    for (uint32_t k = 0u; k < K; k += 128u) {
                        *(HVX_Vector *)(u8_r + k) = vz;
                    }
                } else {
                    const uint8_t *u0 = u8_base + 0u * (size_t)u8_stride;
                    const uint8_t *u1 = u8_base + 1u * (size_t)u8_stride;
                    const uint8_t *u2 = u8_base + 2u * (size_t)u8_stride;
                    const HVX_Vector vz = Q6_V_vzero();
                    for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
                        const uint32_t k0 = kt0 * 32u;
                        mt_v6x_pack_4rows_u8_k128(t_dst + (size_t)kt0 * 2048u,
                            ddr_t ? (ddr_t + (size_t)kt0 * 2048u) : NULL, rg,
                            *(const HVX_Vector *)(u0 + k0), *(const HVX_Vector *)(u1 + k0),
                            *(const HVX_Vector *)(u2 + k0), vz);
                    }
                }
                continue;
            }
            if (q + 1u < 4u && r + 1u < c->M) {
                const void *nxt = in_16b ? (const void *)(a16 + (size_t)(r + 1u) * K)
                                         : (const void *)(a32 + (size_t)(r + 1u) * K);
                mt_v6x_l2fetch_1d(nxt, row_bytes);
            }

            float inv_rms = 1.0f;
            if (do_op70) {
                HVX_Vector s0_qf = Q6_V_vzero(), s1_qf = Q6_V_vzero();
                if (in_bf16) {
                    const uint16_t *xr = a16 + (size_t)r * K;
                    for (uint32_t k = 0u; k < K; k += 128u) {
                        const HVX_Vector b0 = a_aligned ? *(const HVX_Vector *)(xr + k + 0u)  : mt_v6x_load_u(xr + k + 0u);
                        const HVX_Vector b1 = a_aligned ? *(const HVX_Vector *)(xr + k + 64u) : mt_v6x_load_u(xr + k + 64u);
                        const HVX_VectorPair p01 = mt_v6x_seq_bf16_to_f32pair(b0);
                        const HVX_VectorPair p23 = mt_v6x_seq_bf16_to_f32pair(b1);
                        const HVX_Vector x0 = Q6_V_lo_W(p01), x1 = Q6_V_hi_W(p01);
                        const HVX_Vector x2 = Q6_V_lo_W(p23), x3 = Q6_V_hi_W(p23);
                        s0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(s0_qf, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, x0), Q6_Vqf32_vmpy_VsfVsf(x1, x1)));
                        s1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(s1_qf, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, x2), Q6_Vqf32_vmpy_VsfVsf(x3, x3)));
                    }
                } else if (in_f16) {
                    const uint16_t *xr = a16 + (size_t)r * K;
                    for (uint32_t k = 0u; k < K; k += 128u) {
                        const HVX_Vector h0 = a_aligned ? *(const HVX_Vector *)(xr + k + 0u)  : mt_v6x_load_u(xr + k + 0u);
                        const HVX_Vector h1 = a_aligned ? *(const HVX_Vector *)(xr + k + 64u) : mt_v6x_load_u(xr + k + 64u);
                        const HVX_VectorPair sq0 = Q6_Wsf_vmpy_VhfVhf(h0, h0);
                        const HVX_VectorPair sq1 = Q6_Wsf_vmpy_VhfVhf(h1, h1);
                        s0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(s0_qf, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(sq0), Q6_V_hi_W(sq0)));
                        s1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(s1_qf, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(sq1), Q6_V_hi_W(sq1)));
                    }
                } else {
                    const float *xr = a32 + (size_t)r * K;
                    for (uint32_t k = 0u; k < K; k += 128u) {
                        const HVX_Vector x0 = a_aligned ? *(const HVX_Vector *)(xr + k + 0u)  : mt_v6x_load_u(xr + k + 0u);
                        const HVX_Vector x1 = a_aligned ? *(const HVX_Vector *)(xr + k + 32u) : mt_v6x_load_u(xr + k + 32u);
                        const HVX_Vector x2 = a_aligned ? *(const HVX_Vector *)(xr + k + 64u) : mt_v6x_load_u(xr + k + 64u);
                        const HVX_Vector x3 = a_aligned ? *(const HVX_Vector *)(xr + k + 96u) : mt_v6x_load_u(xr + k + 96u);
                        s0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(s0_qf, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, x0), Q6_Vqf32_vmpy_VsfVsf(x1, x1)));
                        s1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(s1_qf, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, x2), Q6_Vqf32_vmpy_VsfVsf(x3, x3)));
                    }
                }
                const float mean = mt_v6x_hsum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s0_qf, s1_qf))) * inv_K;
                inv_rms = 0.0f;
                if (mt_v6x_isfinite_f32(mean) && mean >= 0.0f) {
                    inv_rms = mt_v6x_rsqrtf_exact(mean + d->op70_eps);
                    if (!mt_v6x_isfinite_f32(inv_rms)) inv_rms = 0.0f;
                }
            }

            const int32_t inv_rms_bits = (int32_t)mt_v6x_f32_to_bits(inv_rms);
            HVX_Vector vn = v_pinf, vx = v_ninf;
            for (uint32_t k = 0u; k < K; k += 128u) {
                HVX_Vector v0, v1, v2, v3;
                if (in_bf16) {
                    const uint16_t *xr = a16 + (size_t)r * K + k;
                    const HVX_Vector bh0 = a_aligned ? *(const HVX_Vector *)(xr + 0u)  : mt_v6x_load_u(xr + 0u);
                    const HVX_Vector bh1 = a_aligned ? *(const HVX_Vector *)(xr + 64u) : mt_v6x_load_u(xr + 64u);
                    HVX_VectorPair p01 = mt_v6x_seq_bf16_to_f32pair(bh0);
                    HVX_VectorPair p23 = mt_v6x_seq_bf16_to_f32pair(bh1);
                    v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                    v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                } else if (in_f16) {
                    const uint16_t *xr = a16 + (size_t)r * K + k;
                    const HVX_Vector bh0 = a_aligned ? *(const HVX_Vector *)(xr + 0u)  : mt_v6x_load_u(xr + 0u);
                    const HVX_Vector bh1 = a_aligned ? *(const HVX_Vector *)(xr + 64u) : mt_v6x_load_u(xr + 64u);
                    HVX_VectorPair p01 = mt_v6x_seq_f16_to_f32pair(bh0);
                    HVX_VectorPair p23 = mt_v6x_seq_f16_to_f32pair(bh1);
                    v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                    v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                } else {
                    const float *xr = a32 + (size_t)r * K + k;
                    v0 = a_aligned ? *(const HVX_Vector *)(xr + 0u)  : mt_v6x_load_u(xr + 0u);
                    v1 = a_aligned ? *(const HVX_Vector *)(xr + 32u) : mt_v6x_load_u(xr + 32u);
                    v2 = a_aligned ? *(const HVX_Vector *)(xr + 64u) : mt_v6x_load_u(xr + 64u);
                    v3 = a_aligned ? *(const HVX_Vector *)(xr + 96u) : mt_v6x_load_u(xr + 96u);
                }
                if (c->use_h32) {
                    if (do_op70 && wf) {
                        v0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(v0, inv_rms_bits));
                        v1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(v1, inv_rms_bits));
                        v2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(v2, inv_rms_bits));
                        v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(v3, inv_rms_bits));
                        v0 = Q6_Vqf32_vmpy_VsfVsf(v0, wf_al ? *(const HVX_Vector *)(wf + k + 0u)  : mt_v6x_load_u(wf + k + 0u));
                        v1 = Q6_Vqf32_vmpy_VsfVsf(v1, wf_al ? *(const HVX_Vector *)(wf + k + 32u) : mt_v6x_load_u(wf + k + 32u));
                        v2 = Q6_Vqf32_vmpy_VsfVsf(v2, wf_al ? *(const HVX_Vector *)(wf + k + 64u) : mt_v6x_load_u(wf + k + 64u));
                        v3 = Q6_Vqf32_vmpy_VsfVsf(v3, wf_al ? *(const HVX_Vector *)(wf + k + 96u) : mt_v6x_load_u(wf + k + 96u));
                        mt_v6x_fwht32_qf32_to_sf_x4(&v0, &v1, &v2, &v3);
                    } else if (wf) {
                        v0 = Q6_Vqf32_vmpy_VsfVsf(v0, wf_al ? *(const HVX_Vector *)(wf + k + 0u)  : mt_v6x_load_u(wf + k + 0u));
                        v1 = Q6_Vqf32_vmpy_VsfVsf(v1, wf_al ? *(const HVX_Vector *)(wf + k + 32u) : mt_v6x_load_u(wf + k + 32u));
                        v2 = Q6_Vqf32_vmpy_VsfVsf(v2, wf_al ? *(const HVX_Vector *)(wf + k + 64u) : mt_v6x_load_u(wf + k + 64u));
                        v3 = Q6_Vqf32_vmpy_VsfVsf(v3, wf_al ? *(const HVX_Vector *)(wf + k + 96u) : mt_v6x_load_u(wf + k + 96u));
                        mt_v6x_fwht32_qf32_to_sf_x4(&v0, &v1, &v2, &v3);
                    } else if (do_op70) {
                        v0 = Q6_Vqf32_vmpy_VsfRsf(v0, inv_rms_bits);
                        v1 = Q6_Vqf32_vmpy_VsfRsf(v1, inv_rms_bits);
                        v2 = Q6_Vqf32_vmpy_VsfRsf(v2, inv_rms_bits);
                        v3 = Q6_Vqf32_vmpy_VsfRsf(v3, inv_rms_bits);
                        mt_v6x_fwht32_qf32_to_sf_x4(&v0, &v1, &v2, &v3);
                    } else {
                        mt_v6x_fwht32_f32_x4(&v0, &v1, &v2, &v3);
                    }
                } else {
                    if (do_op70) {
                        v0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(v0, inv_rms_bits));
                        v1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(v1, inv_rms_bits));
                        v2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(v2, inv_rms_bits));
                        v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(v3, inv_rms_bits));
                    }
                    if (wf) {
                        v0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, wf_al ? *(const HVX_Vector *)(wf + k + 0u)  : mt_v6x_load_u(wf + k + 0u)));
                        v1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, wf_al ? *(const HVX_Vector *)(wf + k + 32u) : mt_v6x_load_u(wf + k + 32u)));
                        v2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, wf_al ? *(const HVX_Vector *)(wf + k + 64u) : mt_v6x_load_u(wf + k + 64u)));
                        v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, wf_al ? *(const HVX_Vector *)(wf + k + 96u) : mt_v6x_load_u(wf + k + 96u)));
                    }
                }
                *(HVX_Vector *)(rf + k + 0u)  = v0;
                *(HVX_Vector *)(rf + k + 32u) = v1;
                *(HVX_Vector *)(rf + k + 64u) = v2;
                *(HVX_Vector *)(rf + k + 96u) = v3;
                vn = Q6_Vsf_vmin_VsfVsf(vn, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                vx = Q6_Vsf_vmax_VsfVsf(vx, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
            }

            const float mn  = mt_v6x_hmin_f32(vn);
            const float mx  = mt_v6x_hmax_f32(vx);
            const float rlo = MT_V6X_MIN(mn, 0.0f);
            const float rhi = MT_V6X_MAX(mx, 0.0f);
            const float raw_rng = rhi - rlo;
            float sa = 0.0f, inv = 0.0f;
            int32_t zp = 0;
            if (raw_rng > 1e-12f) {
                sa  = raw_rng * (1.0f / 255.0f);
                inv = 255.0f / raw_rng;
                zp  = mt_v6x_round_nonneg_i32(-rlo * inv);
                if (zp < 0) zp = 0;
                if (zp > 255) zp = 255;
            }
            if (c->use_2bank && (MT_V6X_MAX(fabsf(mn), fabsf(mx)) > 40000.0f ||
                                 (K >= 1024u && (zp < 20 || zp > 235)))) {
                tile_hi_dyn = true;
            }
            mt_v6x_row_sa[r] = sa;
            mt_v6x_row_zp[r] = (uint32_t)zp;

            const int32_t    inv_bits = (int32_t)mt_v6x_f32_to_bits(inv);
            const HVX_Vector v_zpp    = mt_v6x_vsplat_f32((float)zp + 0.5f);
            if (!is_last_q) {
                uint8_t *u8_r = u8_base + (size_t)q * u8_stride;
                for (uint32_t k = 0u; k < K; k += 128u) {
                    *(HVX_Vector *)(u8_r + k) = mt_v6x_quant_4vec_f32_to_u8_rsf(
                        *(const HVX_Vector *)(rf + k + 0u),  *(const HVX_Vector *)(rf + k + 32u),
                        *(const HVX_Vector *)(rf + k + 64u), *(const HVX_Vector *)(rf + k + 96u),
                        inv_bits, v_zpp);
                }
            } else {
                const uint8_t *u0 = u8_base + 0u * (size_t)u8_stride;
                const uint8_t *u1 = u8_base + 1u * (size_t)u8_stride;
                const uint8_t *u2 = u8_base + 2u * (size_t)u8_stride;
                for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
                    const uint32_t k0 = kt0 * 32u;
                    const HVX_Vector u3 = mt_v6x_quant_4vec_f32_to_u8_rsf(
                        *(const HVX_Vector *)(rf + k0 + 0u),  *(const HVX_Vector *)(rf + k0 + 32u),
                        *(const HVX_Vector *)(rf + k0 + 64u), *(const HVX_Vector *)(rf + k0 + 96u),
                        inv_bits, v_zpp);
                    mt_v6x_pack_4rows_u8_k128(t_dst + (size_t)kt0 * 2048u,
                        ddr_t ? (ddr_t + (size_t)kt0 * 2048u) : NULL, rg,
                        *(const HVX_Vector *)(u0 + k0), *(const HVX_Vector *)(u1 + k0),
                        *(const HVX_Vector *)(u2 + k0), u3);
                }
            }
        }
        if (tile_hi_dyn) {
            atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
        }
        return;
    }

    float row_lo[4]  = { 0.0f, 0.0f, 0.0f, 0.0f };
    float row_hi[4]  = { 0.0f, 0.0f, 0.0f, 0.0f };
    float row_pre[4] = { 1.0f, 1.0f, 1.0f, 1.0f };

    const float h32_pre_inv = (c->use_h32 && !c->fp32_h32) ? 0.125f : 1.0f;
    const float h32_pre_mul = (c->use_h32 && !c->fp32_h32) ? 8.0f   : 1.0f;
    const bool  apply_sc    = do_op70 || (h32_pre_inv != 1.0f);
    const uint32_t rot_stride = K + 64u;
    bool tile_hi_dyn = false;

    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = row0 + q;
        HVX_Vector *rb = (HVX_Vector *)(mt_v6x_rot_f16[ith] + (size_t)q * rot_stride);
        if (r >= c->M) {
            for (uint32_t k = 0u; k < kv64; ++k) rb[k] = Q6_V_vzero();
            continue;
        }
        if (q + 1u < 4u && r + 1u < c->M) {
            const void *nxt = in_16b ? (const void *)(a16 + (size_t)(r + 1u) * K)
                                     : (const void *)(a32 + (size_t)(r + 1u) * K);
            mt_v6x_l2fetch_1d(nxt, row_bytes);
        }

        float inv_rms = 1.0f;
        if (do_op70) {
            HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
            if (in_bf16) {
                const uint16_t *xr = a16 + (size_t)r * K;
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_Vector b0 = a_aligned ? *(const HVX_Vector *)(xr + k + 0u)  : mt_v6x_load_u(xr + k + 0u);
                    const HVX_Vector b1 = a_aligned ? *(const HVX_Vector *)(xr + k + 64u) : mt_v6x_load_u(xr + k + 64u);
                    const HVX_VectorPair p01 = mt_v6x_seq_bf16_to_f32pair(b0);
                    const HVX_VectorPair p23 = mt_v6x_seq_bf16_to_f32pair(b1);
                    const HVX_Vector x0 = Q6_V_lo_W(p01), x1 = Q6_V_hi_W(p01);
                    const HVX_Vector x2 = Q6_V_lo_W(p23), x3 = Q6_V_hi_W(p23);
                    s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, x0), Q6_Vsf_vmpy_VsfVsf(x1, x1)));
                    s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, x2), Q6_Vsf_vmpy_VsfVsf(x3, x3)));
                }
            } else if (in_f16) {
                const uint16_t *xr = a16 + (size_t)r * K;
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_Vector h0 = a_aligned ? *(const HVX_Vector *)(xr + k + 0u)  : mt_v6x_load_u(xr + k + 0u);
                    const HVX_Vector h1 = a_aligned ? *(const HVX_Vector *)(xr + k + 64u) : mt_v6x_load_u(xr + k + 64u);
                    const HVX_VectorPair sq0 = Q6_Wsf_vmpy_VhfVhf(h0, h0);
                    const HVX_VectorPair sq1 = Q6_Wsf_vmpy_VhfVhf(h1, h1);
                    s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq0), Q6_V_hi_W(sq0)));
                    s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq1), Q6_V_hi_W(sq1)));
                }
            } else {
                const float *xr = a32 + (size_t)r * K;
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_Vector x0 = a_aligned ? *(const HVX_Vector *)(xr + k + 0u)  : mt_v6x_load_u(xr + k + 0u);
                    const HVX_Vector x1 = a_aligned ? *(const HVX_Vector *)(xr + k + 32u) : mt_v6x_load_u(xr + k + 32u);
                    const HVX_Vector x2 = a_aligned ? *(const HVX_Vector *)(xr + k + 64u) : mt_v6x_load_u(xr + k + 64u);
                    const HVX_Vector x3 = a_aligned ? *(const HVX_Vector *)(xr + k + 96u) : mt_v6x_load_u(xr + k + 96u);
                    s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, x0), Q6_Vsf_vmpy_VsfVsf(x1, x1)));
                    s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, x2), Q6_Vsf_vmpy_VsfVsf(x3, x3)));
                }
            }
            const float mean = mt_v6x_hsum_f32(Q6_Vsf_vadd_VsfVsf(s0, s1)) * inv_K;
            inv_rms = 0.0f;
            if (mt_v6x_isfinite_f32(mean) && mean >= 0.0f) {
                inv_rms = mt_v6x_rsqrtf_exact(mean + d->op70_eps);
                if (!mt_v6x_isfinite_f32(inv_rms)) inv_rms = 0.0f;
            }
        }

        bool need_fp32_row = c->fp32_h32 || (!do_op70);
        if (!need_fp32_row) {
            const float sc_f32 = inv_rms * h32_pre_inv;
            HVX_Vector vn16    = Q6_V_vzero();
            HVX_Vector vx16    = Q6_V_vzero();
            row_pre[q] = h32_pre_mul;

            const bool use_fast_qf16 = in_f16 && (!wf || c->eff_wf_f16_ok) &&
                                       (!apply_sc || (sc_f32 >= 1e-3f && sc_f32 <= 1024.0f));
            if (use_fast_qf16) {

                const HVX_Vector v_7fff  = Q6_Vh_vsplat_R(0x7FFF);
                const HVX_Vector v_sc_hf = mt_v6x_vsplat_f16(sc_f32);
                const HVX_Vector v_sc_qf = Q6_Vqf16_vadd_VhfVhf(v_sc_hf, Q6_V_vzero());
                const HVX_Vector *wf16   = (const HVX_Vector *)mt_v6x_eff_wf_f16;
                const uint16_t   *xr     = a16 + (size_t)r * K;
                HVX_Vector u_pre_max     = Q6_V_vzero();
                HVX_Vector u_post_max    = Q6_V_vzero();

                for (uint32_t k = 0u; k < K; k += 128u) {
                    const uint32_t k64 = k >> 6;
                    HVX_Vector h0 = a_aligned ? *(const HVX_Vector *)(xr + k + 0u)  : mt_v6x_load_u(xr + k + 0u);
                    HVX_Vector h1 = a_aligned ? *(const HVX_Vector *)(xr + k + 64u) : mt_v6x_load_u(xr + k + 64u);

                    u_pre_max = Q6_Vuh_vmax_VuhVuh(u_pre_max, Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(h0, v_7fff),
                                                                                 Q6_V_vand_VV(h1, v_7fff)));
                    if (apply_sc && wf) {
                        h0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(h0, wf16[k64 + 0u]), v_sc_qf));
                        h1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(h1, wf16[k64 + 1u]), v_sc_qf));
                    } else if (apply_sc) {
                        h0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(h0, v_sc_hf));
                        h1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(h1, v_sc_hf));
                    } else if (wf) {
                        h0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(h0, wf16[k64 + 0u]));
                        h1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(h1, wf16[k64 + 1u]));
                    }
                    u_pre_max = Q6_Vuh_vmax_VuhVuh(u_pre_max, Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(h0, v_7fff),
                                                                                 Q6_V_vand_VV(h1, v_7fff)));
                    if (c->use_h32) {
                        mt_v6x_fwht32_f16_x2(&h0, &h1);
                    }
                    rb[k64 + 0u] = h0;
                    rb[k64 + 1u] = h1;
                    u_post_max = Q6_Vuh_vmax_VuhVuh(u_post_max, Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(h0, v_7fff),
                                                                                   Q6_V_vand_VV(h1, v_7fff)));
                    vn16 = Q6_Vhf_vmin_VhfVhf(vn16, Q6_Vhf_vmin_VhfVhf(h0, h1));
                    vx16 = Q6_Vhf_vmax_VhfVhf(vx16, Q6_Vhf_vmax_VhfVhf(h0, h1));
                }
                const uint16_t pre_bits  = mt_v6x_hmax_u16(u_pre_max);
                const uint16_t post_bits = mt_v6x_hmax_u16(u_post_max);

                const uint16_t pre_lim   = c->use_h32 ? 0x67F8u : 0x7B53u;
                if (pre_bits > pre_lim || post_bits > 0x7B53u) {
                    need_fp32_row = true;
                }
            } else {

                const HVX_Vector v_sc   = mt_v6x_vsplat_f32(sc_f32);
                const HVX_Vector v_absm = Q6_V_vsplat_R(0x7FFFFFFF);
                const HVX_Vector v_7fff = Q6_Vh_vsplat_R(0x7FFF);
                HVX_Vector u32_pre_max  = Q6_V_vzero();
                HVX_Vector u16_post_max = Q6_V_vzero();

                for (uint32_t k = 0u; k < K; k += 128u) {
                    HVX_Vector v0, v1, v2, v3;
                    if (in_bf16) {
                        const uint16_t *xr = a16 + (size_t)r * K + k;
                        const HVX_Vector bh0 = a_aligned ? *(const HVX_Vector *)(xr + 0u)  : mt_v6x_load_u(xr + 0u);
                        const HVX_Vector bh1 = a_aligned ? *(const HVX_Vector *)(xr + 64u) : mt_v6x_load_u(xr + 64u);
                        HVX_VectorPair p01 = mt_v6x_seq_bf16_to_f32pair(bh0);
                        HVX_VectorPair p23 = mt_v6x_seq_bf16_to_f32pair(bh1);
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else if (in_f16) {
                        const uint16_t *xr = a16 + (size_t)r * K + k;
                        const HVX_Vector bh0 = a_aligned ? *(const HVX_Vector *)(xr + 0u)  : mt_v6x_load_u(xr + 0u);
                        const HVX_Vector bh1 = a_aligned ? *(const HVX_Vector *)(xr + 64u) : mt_v6x_load_u(xr + 64u);
                        HVX_VectorPair p01 = mt_v6x_seq_f16_to_f32pair(bh0);
                        HVX_VectorPair p23 = mt_v6x_seq_f16_to_f32pair(bh1);
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else {
                        const float *xr = a32 + (size_t)r * K + k;
                        v0 = a_aligned ? *(const HVX_Vector *)(xr + 0u)  : mt_v6x_load_u(xr + 0u);
                        v1 = a_aligned ? *(const HVX_Vector *)(xr + 32u) : mt_v6x_load_u(xr + 32u);
                        v2 = a_aligned ? *(const HVX_Vector *)(xr + 64u) : mt_v6x_load_u(xr + 64u);
                        v3 = a_aligned ? *(const HVX_Vector *)(xr + 96u) : mt_v6x_load_u(xr + 96u);
                    }
                    if (apply_sc) {
                        v0 = Q6_Vsf_vmpy_VsfVsf(v0, v_sc);
                        v1 = Q6_Vsf_vmpy_VsfVsf(v1, v_sc);
                        v2 = Q6_Vsf_vmpy_VsfVsf(v2, v_sc);
                        v3 = Q6_Vsf_vmpy_VsfVsf(v3, v_sc);
                    }
                    if (wf) {
                        v0 = Q6_Vsf_vmpy_VsfVsf(v0, wf_al ? *(const HVX_Vector *)(wf + k + 0u)  : mt_v6x_load_u(wf + k + 0u));
                        v1 = Q6_Vsf_vmpy_VsfVsf(v1, wf_al ? *(const HVX_Vector *)(wf + k + 32u) : mt_v6x_load_u(wf + k + 32u));
                        v2 = Q6_Vsf_vmpy_VsfVsf(v2, wf_al ? *(const HVX_Vector *)(wf + k + 64u) : mt_v6x_load_u(wf + k + 64u));
                        v3 = Q6_Vsf_vmpy_VsfVsf(v3, wf_al ? *(const HVX_Vector *)(wf + k + 96u) : mt_v6x_load_u(wf + k + 96u));
                    }
                    const HVX_Vector a01 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(v0, v_absm), Q6_V_vand_VV(v1, v_absm));
                    const HVX_Vector a23 = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(v2, v_absm), Q6_V_vand_VV(v3, v_absm));
                    u32_pre_max = Q6_Vw_vmax_VwVw(u32_pre_max, Q6_Vw_vmax_VwVw(a01, a23));

                    HVX_Vector h0 = mt_v6x_f32pair_to_seq_f16(v0, v1);
                    HVX_Vector h1 = mt_v6x_f32pair_to_seq_f16(v2, v3);
                    if (c->use_h32) {
                        mt_v6x_fwht32_f16_x2(&h0, &h1);
                    }
                    rb[(k >> 6) + 0u] = h0;
                    rb[(k >> 6) + 1u] = h1;
                    u16_post_max = Q6_Vuh_vmax_VuhVuh(u16_post_max, Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(h0, v_7fff),
                                                                                       Q6_V_vand_VV(h1, v_7fff)));
                    vn16 = Q6_Vhf_vmin_VhfVhf(vn16, Q6_Vhf_vmin_VhfVhf(h0, h1));
                    vx16 = Q6_Vhf_vmax_VhfVhf(vx16, Q6_Vhf_vmax_VhfVhf(h0, h1));
                }
                const uint32_t pre_u32  = mt_v6x_hmax_u32(u32_pre_max);
                const uint16_t post_u16 = mt_v6x_hmax_u16(u16_post_max);

                const uint32_t pre_lim32 = c->use_h32 ? 0x44FF0000u : 0x476A6000u;
                if (pre_u32 > pre_lim32 || post_u16 > 0x7B53u) {
                    need_fp32_row = true;
                }
            }

            if (!need_fp32_row) {
                row_lo[q] = mt_v6x_hmin_f16(vn16);
                row_hi[q] = mt_v6x_hmax_f16(vx16);
                if (!mt_v6x_isfinite_f32(row_lo[q]) || !mt_v6x_isfinite_f32(row_hi[q])) {
                    need_fp32_row = true;
                } else {
                    const float span = MT_V6X_MAX(row_hi[q], 0.0f) - MT_V6X_MIN(row_lo[q], 0.0f);
                    if (span > 0.0f && span < 0.005f) {
                        if (use_fast_qf16 && span < 0.001f) {
                            need_fp32_row = true;
                        } else {
                            const HVX_Vector v_up64 = mt_v6x_vsplat_f16(64.0f);
                            for (uint32_t k64 = 0u; k64 < kv64; ++k64) {
                                rb[k64] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(rb[k64], v_up64));
                            }
                            row_lo[q]  *= 64.0f;
                            row_hi[q]  *= 64.0f;
                            row_pre[q] *= (1.0f / 64.0f);
                        }
                    }
                }
            }
        }
        if (need_fp32_row) {

            const HVX_Vector v_sc32 = mt_v6x_vsplat_f32(inv_rms);
            const bool apply_sc32   = do_op70;
            const HVX_Vector v_pinf = mt_v6x_vsplat_f32(1e30f);
            const HVX_Vector v_ninf = mt_v6x_vsplat_f32(-1e30f);
            HVX_Vector vn = v_pinf, vx = v_ninf;
            float *rf = mt_v6x_rot_f32[ith];
            for (uint32_t k = 0u; k < K; k += 128u) {
                HVX_Vector v0, v1, v2, v3;
                if (in_bf16) {
                    const uint16_t *xr = a16 + (size_t)r * K + k;
                    HVX_VectorPair p01 = mt_v6x_seq_bf16_to_f32pair(mt_v6x_load_u(xr + 0u));
                    HVX_VectorPair p23 = mt_v6x_seq_bf16_to_f32pair(mt_v6x_load_u(xr + 64u));
                    v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                    v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                } else if (in_f16) {
                    const uint16_t *xr = a16 + (size_t)r * K + k;
                    HVX_VectorPair p01 = mt_v6x_seq_f16_to_f32pair(mt_v6x_load_u(xr + 0u));
                    HVX_VectorPair p23 = mt_v6x_seq_f16_to_f32pair(mt_v6x_load_u(xr + 64u));
                    v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                    v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                } else {
                    const float *xr = a32 + (size_t)r * K + k;
                    v0 = mt_v6x_load_u(xr + 0u);  v1 = mt_v6x_load_u(xr + 32u);
                    v2 = mt_v6x_load_u(xr + 64u); v3 = mt_v6x_load_u(xr + 96u);
                }
                if (apply_sc32) {
                    v0 = Q6_Vsf_vmpy_VsfVsf(v0, v_sc32);
                    v1 = Q6_Vsf_vmpy_VsfVsf(v1, v_sc32);
                    v2 = Q6_Vsf_vmpy_VsfVsf(v2, v_sc32);
                    v3 = Q6_Vsf_vmpy_VsfVsf(v3, v_sc32);
                }
                if (wf) {
                    v0 = Q6_Vsf_vmpy_VsfVsf(v0, mt_v6x_load_u(wf + k + 0u));
                    v1 = Q6_Vsf_vmpy_VsfVsf(v1, mt_v6x_load_u(wf + k + 32u));
                    v2 = Q6_Vsf_vmpy_VsfVsf(v2, mt_v6x_load_u(wf + k + 64u));
                    v3 = Q6_Vsf_vmpy_VsfVsf(v3, mt_v6x_load_u(wf + k + 96u));
                }
                if (c->use_h32) mt_v6x_fwht32_f32_x4(&v0, &v1, &v2, &v3);
                *(HVX_Vector *)(rf + k + 0u)  = v0;
                *(HVX_Vector *)(rf + k + 32u) = v1;
                *(HVX_Vector *)(rf + k + 64u) = v2;
                *(HVX_Vector *)(rf + k + 96u) = v3;
                vn = Q6_Vsf_vmin_VsfVsf(vn, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                vx = Q6_Vsf_vmax_VsfVsf(vx, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
            }
            float mn = mt_v6x_hmin_f32(vn), mx = mt_v6x_hmax_f32(vx);
            float am = MT_V6X_MAX(fabsf(mn), fabsf(mx));
            if (c->use_2bank && am > 40000.0f) {
                tile_hi_dyn = true;
            }
            float ps = 1.0f;
            if (am > 0.0f && am < 0.5f) {
                while (am < 0.5f * ps && ps > 1e-6f) ps *= 0.5f;
            } else {
                while (am > 16384.0f * ps && ps < 1e20f) ps *= 2.0f;
            }
            row_pre[q] = ps;
            const HVX_Vector v_ips = mt_v6x_vsplat_f32(1.0f / ps);
            for (uint32_t k = 0u; k < K; k += 128u) {
                HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(rf + k + 0u),  v_ips);
                HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(rf + k + 32u), v_ips);
                HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(rf + k + 64u), v_ips);
                HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(rf + k + 96u), v_ips);
                rb[(k >> 6) + 0u] = mt_v6x_f32pair_to_seq_f16(v0, v1);
                rb[(k >> 6) + 1u] = mt_v6x_f32pair_to_seq_f16(v2, v3);
            }
            row_lo[q] = mn / ps;
            row_hi[q] = mx / ps;
        }
    }

    HVX_Vector q_inv[4], q_off[4];
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = row0 + q;
        if (r >= c->M) {
            q_inv[q] = Q6_V_vzero();
            q_off[q] = Q6_Vh_vsplat_R(0x6000);
            continue;
        }
        const float rlo     = MT_V6X_MIN(row_lo[q], 0.0f);
        const float rhi     = MT_V6X_MAX(row_hi[q], 0.0f);
        const float raw_rng = rhi - rlo;
        uint16_t ib = 0u;
        float    sa = 0.0f;
        int32_t  zp = 0;
        if (raw_rng > 1e-12f) {
            const float rng   = MT_V6X_MAX(raw_rng, 1e-6f);
            float       inv_f = 253.5f / rng;
            if (inv_f > 65504.0f) inv_f = 65504.0f;
            ib = mt_v6x_f32_to_f16_bits(inv_f);
            const float fi = mt_v6x_f16_bits_to_f32(ib);
            sa = (fi > 0.0f) ? (row_pre[q] / fi) : 0.0f;
            zp = mt_v6x_round_nonneg_i32(-rlo * fi);
            if (zp < 0) zp = 0;
            if (zp > 255) zp = 255;
        }
        if (c->use_2bank && K >= 1024u && (zp < 20 || zp > 235)) {
            tile_hi_dyn = true;
        }
        mt_v6x_row_sa[r] = sa;
        mt_v6x_row_zp[r] = (uint32_t)zp;
        q_inv[q] = Q6_Vh_vsplat_R((int32_t)ib);
        q_off[q] = Q6_Vh_vsplat_R((int32_t)(0x6000u | ((uint32_t)zp << 1)));
    }
    if (tile_hi_dyn) {
        atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
    }

    uint8_t *dst_rg = mt_v6x_va_slot_rg(c, tile, rg);
    uint8_t *ddr_rg = ddr_t ? (ddr_t + (size_t)rg * 128u) : NULL;
    const HVX_Vector *r0 = (const HVX_Vector *)(mt_v6x_rot_f16[ith] + 0u * (size_t)rot_stride);
    const HVX_Vector *r1 = (const HVX_Vector *)(mt_v6x_rot_f16[ith] + 1u * (size_t)rot_stride);
    const HVX_Vector *r2 = (const HVX_Vector *)(mt_v6x_rot_f16[ith] + 2u * (size_t)rot_stride);
    const HVX_Vector *r3 = (const HVX_Vector *)(mt_v6x_rot_f16[ith] + 3u * (size_t)rot_stride);
    for (uint32_t k = 0u; k < kv64; ++k) {
        mt_v6x_pack_4x64_qf_to_vtcm(dst_rg + (size_t)k * 4096u,
                                    ddr_rg ? (ddr_rg + (size_t)k * 4096u) : NULL,
                                    r0[k], r1[k], r2[k], r3[k], q_inv, q_off);
    }
}

static inline void mt_v6x_unpack_tile_rg(const uint8_t *t, uint32_t rg, bool is_4b,
                                         HVX_Vector *r0, HVX_Vector *r1,
                                         HVX_Vector *r2, HVX_Vector *r3) {
    if (!is_4b) {
        mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(t + 0u))[rg],
                               ((const HVX_Vector *)(t + 2048u))[rg], r0, r1, r2, r3);
    } else {
        mt_v6x_unpack_4bank_rg(((const HVX_Vector *)(t + 0u))[rg],    ((const HVX_Vector *)(t + 2048u))[rg],
                               ((const HVX_Vector *)(t + 4096u))[rg], ((const HVX_Vector *)(t + 6144u))[rg],
                               r0, r1, r2, r3);
    }
}

static inline HVX_Vector mt_v6x_dequant_any(HVX_Vector v_i32, HVX_Vector v_sc,
                                            HVX_Vector v_ws, HVX_Vector v_sa,
                                            HVX_Vector v_dz_or_zp, bool is_4b, bool has_ws) {
    if (!is_4b) {
        HVX_Vector yd = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_i32), v_sc), v_sa);
        if (has_ws) {
            yd = Q6_Vsf_vadd_VsfVsf(yd, Q6_Vsf_vmpy_VsfVsf(v_ws, v_dz_or_zp));
        }
        return yd;
    }
    HVX_Vector vc = Q6_Vw_vsub_VwVw(v_i32, Q6_Vw_vmpyie_VwVuh(v_ws, v_dz_or_zp));
    return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vc), Q6_Vsf_vmpy_VsfVsf(v_sc, v_sa));
}

static inline HVX_Vector mt_v6x_dequant_2b_qf32(
    HVX_Vector v_i32, HVX_Vector v_sc_qf, HVX_Vector v_ws,
    int32_t sa_bits, int32_t dz_bits, bool has_ws
) {
    HVX_Vector p = Q6_Vqf32_vmpy_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(v_i32), sa_bits), v_sc_qf);
    if (has_ws) {
        p = Q6_Vqf32_vadd_Vqf32Vqf32(p, Q6_Vqf32_vmpy_VsfRsf(v_ws, dz_bits));
    }
    return p;
}

static inline void mt_v6x_store64_noplt(void *dst, HVX_Vector v) {
    uint64_t tmp[16] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = v;
    uint8_t *d = (uint8_t *)dst;
    if (((uintptr_t)d & 7u) == 0u) {
        uint64_t *d64 = (uint64_t *)d;
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint64_t w = tmp[i];
            asm volatile("" : "+r"(w));
            d64[i] = w;
        }
    } else {
        const uint8_t *s = (const uint8_t *)tmp;
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint8_t b = s[i];
            asm volatile("" : "+r"(b));
            d[i] = b;
        }
    }
}

static inline HVX_Vector mt_v6x_load64_noplt(const void *src) {
    uint64_t tmp[16] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = Q6_V_vzero();
    const uint8_t *s = (const uint8_t *)src;
    if (((uintptr_t)s & 7u) == 0u) {
        const uint64_t *s64 = (const uint64_t *)s;
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint64_t w = s64[i];
            asm volatile("" : "+r"(w));
            tmp[i] = w;
        }
    } else {
        uint8_t *d = (uint8_t *)tmp;
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint8_t b = s[i];
            asm volatile("" : "+r"(b));
            d[i] = b;
        }
    }
    return *(const HVX_Vector *)tmp;
}

static void mt_v6x_postnorm_finalize_tile(const mt_v6x_ctx_t *c, uint32_t tile,
                                          uint32_t ith, uint32_t nth) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t row0 = tile * 64u;
    const uint32_t nr   = MT_V6X_MIN(64u, c->M - row0);
    const uint32_t N    = c->N;
    const uint16_t *y_tile = mt_v6x_ystage_tile_ptr(c, tile);
    const float    *ew    = d->post_eff_w;
    const bool      ew_al = (((uintptr_t)ew & 127u) == 0u);
    const float     inv_N = 1.0f / (float)N;
    const bool      pf_y  = !c->plan.use_vy_vtcm;
    const uint32_t  r_beg = (nth == 4u) ? (ith * 16u) : ith;
    const uint32_t  r_end = (nth == 4u) ? MT_V6X_MIN(nr, r_beg + 16u) : nr;
    const uint32_t  r_stp = (nth == 4u) ? 1u : nth;

    if (c->x_is_f32) {
        const float *x_res = d->x_res_f32 ? d->x_res_f32 : (const float *)d->x_res_f16;
        float       *x_out = (float *)d->c_ptr;
        const bool   xr_al = (((uintptr_t)x_res & 127u) == 0u) && ((N & 31u) == 0u);
        const bool   xo_al = (((uintptr_t)x_out & 127u) == 0u) && ((N & 31u) == 0u);
        for (uint32_t r_loc = r_beg; r_loc < r_end; r_loc += r_stp) {
            const uint32_t r = row0 + r_loc;
            float sq_sum = 0.0f;
            for (uint32_t rb = 0u; rb < c->plan.vc_depth; ++rb) {
                sq_sum += mt_v6x_row_sq_s[rb][r];
            }
            const float mean_y = sq_sum * inv_N;
            const float inv_y  = mt_v6x_rsqrtf_exact(mean_y + d->post_eps);
            const int32_t invy_b = (int32_t)mt_v6x_f32_to_bits(inv_y);
            const uint16_t *yr = y_tile + (size_t)r_loc * N;
            const float    *rr = x_res  + (size_t)r * N;
            float          *dr = x_out  + (size_t)r * N;
            const bool      yr_al = (((uintptr_t)yr & 127u) == 0u);
            if (r_loc + r_stp < r_end) {
                if (pf_y) mt_v6x_l2fetch_1d(y_tile + (size_t)(r_loc + r_stp) * N, N * 2u);
                mt_v6x_l2fetch_1d(x_res + (size_t)(row0 + r_loc + r_stp) * N, N * 4u);
            }
            uint32_t col = 0u;
            for (; col + 64u <= N; col += 64u) {
                HVX_VectorPair yp = mt_v6x_seq_bf16_to_f32pair(yr_al ? *(const HVX_Vector *)(yr + col) : mt_v6x_load_u(yr + col));
                const HVX_Vector x0 = xr_al ? *(const HVX_Vector *)(rr + col + 0u)  : mt_v6x_load_u(rr + col + 0u);
                const HVX_Vector x1 = xr_al ? *(const HVX_Vector *)(rr + col + 32u) : mt_v6x_load_u(rr + col + 32u);
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col + 0u)  : mt_v6x_load_u(ew + col + 0u);
                const HVX_Vector e1 = ew_al ? *(const HVX_Vector *)(ew + col + 32u) : mt_v6x_load_u(ew + col + 32u);
                const HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_V_lo_W(yp), invy_b));
                const HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_V_hi_W(yp), invy_b));
                const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s0, e0), x0));
                const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s1, e1), x1));
                if (xo_al) {
                    *(HVX_Vector *)(dr + col + 0u)  = o0;
                    *(HVX_Vector *)(dr + col + 32u) = o1;
                } else {
                    mt_v6x_store_u(dr + col + 0u,  o0);
                    mt_v6x_store_u(dr + col + 32u, o1);
                }
            }
            if (col < N) {
                uint8_t ty[128] __attribute__((aligned(128)));
                memset(ty, 0, sizeof(ty));
                memcpy(ty, yr + col, 64u);
                HVX_VectorPair yp = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)ty);
                HVX_Vector x0 = mt_v6x_load_u(rr + col);
                HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_V_lo_W(yp), invy_b));
                HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s0, mt_v6x_load_u(ew + col)), x0));
                mt_v6x_store_u(dr + col, o0);
            }
        }
        return;
    }

    const uint16_t *x_res  = d->x_res_f16;
    uint16_t       *x_out  = (uint16_t *)d->c_ptr;
    const bool      xr_al  = (((uintptr_t)x_res & 127u) == 0u) && ((N & 63u) == 0u);
    const bool      xo_al  = (((uintptr_t)x_out & 127u) == 0u) && ((N & 63u) == 0u);
    const bool      x_bf16 = c->x_is_bf16;

    if (x_bf16) {
        const bool all_al = ew_al && xr_al && xo_al && (((uintptr_t)y_tile & 127u) == 0u) && ((N & 127u) == 0u);
        if (r_beg < r_end) {
            if (pf_y) mt_v6x_l2fetch_1d(y_tile + (size_t)r_beg * N, N * 2u);
            mt_v6x_l2fetch_1d(x_res + (size_t)(row0 + r_beg) * N, N * 2u);
        }
        for (uint32_t r_loc = r_beg; r_loc < r_end; r_loc += r_stp) {
            const uint32_t r = row0 + r_loc;
            float sq_sum = 0.0f;
            for (uint32_t rb = 0u; rb < c->plan.vc_depth; ++rb) {
                sq_sum += mt_v6x_row_sq_s[rb][r];
            }
            float inv_y = 0.0f;
            if (mt_v6x_isfinite_f32(sq_sum) && sq_sum >= 0.0f) {
                inv_y = mt_v6x_rsqrtf_exact(sq_sum * inv_N + d->post_eps);
                if (!mt_v6x_isfinite_f32(inv_y)) inv_y = 0.0f;
            }
            const HVX_Vector v_invy_qf = mt_v6x_sf_to_qf32(mt_v6x_vsplat_f32(inv_y));
            const uint16_t *yr = y_tile + (size_t)r_loc * N;
            const uint16_t *rr = x_res  + (size_t)r * N;
            uint16_t       *dr = x_out  + (size_t)r * N;
            if (r_loc + r_stp < r_end) {
                if (pf_y) mt_v6x_l2fetch_1d(y_tile + (size_t)(r_loc + r_stp) * N, N * 2u);
                mt_v6x_l2fetch_1d(x_res + (size_t)(row0 + r_loc + r_stp) * N, N * 2u);
            }
            if (r_loc + 2u * r_stp < r_end) {
                if (pf_y) mt_v6x_l2fetch_1d(y_tile + (size_t)(r_loc + 2u * r_stp) * N, N * 2u);
                mt_v6x_l2fetch_1d(x_res + (size_t)(row0 + r_loc + 2u * r_stp) * N, N * 2u);
            }
            if (all_al) {
                for (uint32_t col = 0u; col < N; col += 128u) {
                    const HVX_VectorPair yp0 = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(yr + col + 0u));
                    const HVX_VectorPair yp1 = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(yr + col + 64u));
                    const HVX_VectorPair xp0 = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(rr + col + 0u));
                    const HVX_VectorPair xp1 = mt_v6x_seq_bf16_to_f32pair(*(const HVX_Vector *)(rr + col + 64u));
                    const HVX_Vector s0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(yp0), *(const HVX_Vector *)(ew + col + 0u)),  v_invy_qf);
                    const HVX_Vector s1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(yp0), *(const HVX_Vector *)(ew + col + 32u)), v_invy_qf);
                    const HVX_Vector s2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(yp1), *(const HVX_Vector *)(ew + col + 64u)), v_invy_qf);
                    const HVX_Vector s3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(yp1), *(const HVX_Vector *)(ew + col + 96u)), v_invy_qf);
                    const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, Q6_V_lo_W(xp0)));
                    const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, Q6_V_hi_W(xp0)));
                    const HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s2, Q6_V_lo_W(xp1)));
                    const HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s3, Q6_V_hi_W(xp1)));
                    *(HVX_Vector *)(dr + col + 0u)  = mt_v6x_f32pair_to_seq_bf16_rne(o0, o1);
                    *(HVX_Vector *)(dr + col + 64u) = mt_v6x_f32pair_to_seq_bf16_rne(o2, o3);
                }
            } else {
                const bool yr_al = (((uintptr_t)yr & 127u) == 0u);
                uint32_t col = 0u;
                for (; col + 64u <= N; col += 64u) {
                    const HVX_VectorPair yp = mt_v6x_seq_bf16_to_f32pair(yr_al ? *(const HVX_Vector *)(yr + col) : mt_v6x_load_u(yr + col));
                    const HVX_VectorPair xp = mt_v6x_seq_bf16_to_f32pair(xr_al ? *(const HVX_Vector *)(rr + col) : mt_v6x_load_u(rr + col));
                    const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col + 0u)  : mt_v6x_load_u(ew + col + 0u);
                    const HVX_Vector e1 = ew_al ? *(const HVX_Vector *)(ew + col + 32u) : mt_v6x_load_u(ew + col + 32u);
                    const HVX_Vector s0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(yp), e0), v_invy_qf);
                    const HVX_Vector s1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(yp), e1), v_invy_qf);
                    const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, Q6_V_lo_W(xp)));
                    const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s1, Q6_V_hi_W(xp)));
                    const HVX_Vector oh = mt_v6x_f32pair_to_seq_bf16_rne(o0, o1);
                    if (xo_al) *(HVX_Vector *)(dr + col) = oh;
                    else       mt_v6x_store_u(dr + col, oh);
                }
                if (col < N) {
                    const HVX_VectorPair yp = mt_v6x_seq_bf16_to_f32pair(mt_v6x_load64_noplt(yr + col));
                    const HVX_VectorPair xp = mt_v6x_seq_bf16_to_f32pair(mt_v6x_load64_noplt(rr + col));
                    const HVX_Vector s0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(yp), mt_v6x_load_u(ew + col)), v_invy_qf);
                    const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(s0, Q6_V_lo_W(xp)));
                    mt_v6x_store64_noplt(dr + col, mt_v6x_f32pair_to_seq_bf16_rne(o0, Q6_V_vzero()));
                }
            }
        }
        return;
    }

    for (uint32_t r_loc = r_beg; r_loc < r_end; r_loc += r_stp) {
        const uint32_t r = row0 + r_loc;
        float sq_sum = 0.0f;
        for (uint32_t rb = 0u; rb < c->plan.vc_depth; ++rb) {
            sq_sum += mt_v6x_row_sq_s[rb][r];
        }
        float inv_y = 0.0f;
        if (mt_v6x_isfinite_f32(sq_sum) && sq_sum >= 0.0f) {
            inv_y = mt_v6x_rsqrtf_exact(sq_sum * inv_N + d->post_eps);
            if (!mt_v6x_isfinite_f32(inv_y)) inv_y = 0.0f;
        }
        const int32_t invy_b = (int32_t)mt_v6x_f32_to_bits(inv_y);
        const uint16_t *yr = y_tile + (size_t)r_loc * N;
        const uint16_t *rr = x_res  + (size_t)r * N;
        uint16_t       *dr = x_out  + (size_t)r * N;
        const bool      yr_al = (((uintptr_t)yr & 127u) == 0u);
        if (r_loc + r_stp < r_end) {
            if (pf_y) mt_v6x_l2fetch_1d(y_tile + (size_t)(r_loc + r_stp) * N, N * 2u);
            mt_v6x_l2fetch_1d(x_res + (size_t)(row0 + r_loc + r_stp) * N, N * 2u);
        }
        uint32_t col = 0u;
        for (; col + 64u <= N; col += 64u) {
            const HVX_VectorPair yp = mt_v6x_seq_bf16_to_f32pair(yr_al ? *(const HVX_Vector *)(yr + col) : mt_v6x_load_u(yr + col));
            const HVX_VectorPair xp = mt_v6x_seq_f16_to_f32pair(xr_al ? *(const HVX_Vector *)(rr + col) : mt_v6x_load_u(rr + col));
            const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col + 0u)  : mt_v6x_load_u(ew + col + 0u);
            const HVX_Vector e1 = ew_al ? *(const HVX_Vector *)(ew + col + 32u) : mt_v6x_load_u(ew + col + 32u);
            const HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_V_lo_W(yp), invy_b));
            const HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_V_hi_W(yp), invy_b));
            const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s0, e0), Q6_V_lo_W(xp)));
            const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s1, e1), Q6_V_hi_W(xp)));
            const HVX_Vector oh = mt_v6x_f32pair_to_seq_f16(o0, o1);
            if (xo_al) *(HVX_Vector *)(dr + col) = oh;
            else       mt_v6x_store_u(dr + col, oh);
        }
        if (col < N) {
            const HVX_VectorPair yp = mt_v6x_seq_bf16_to_f32pair(mt_v6x_load64_noplt(yr + col));
            const HVX_VectorPair xp = mt_v6x_seq_f16_to_f32pair(mt_v6x_load64_noplt(rr + col));
            const HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_V_lo_W(yp), invy_b));
            const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(s0, mt_v6x_load_u(ew + col)), Q6_V_lo_W(xp)));
            mt_v6x_store64_noplt(dr + col, mt_v6x_f32pair_to_seq_f16(o0, Q6_V_vzero()));
        }
    }
}

static void mt_v6x_f16_tile_minmax(const mt_v6x_ctx_t *c, uint32_t tile, float lo[64], float hi[64]);

static void mt_v6x_ffn_finalize_minmax_tile(const mt_v6x_ctx_t *c, uint32_t tile) {
    if (!c->d->out_row_minmax) return;
    const uint32_t row0 = tile * 64u;
    const uint32_t nr   = MT_V6X_MIN(64u, c->M - row0);
    float f16_lo[64], f16_hi[64];
    if (c->ffn16) mt_v6x_f16_tile_minmax(c, tile, f16_lo, f16_hi);
    for (uint32_t r_loc = 0u; r_loc < nr; ++r_loc) {
        const uint32_t r = row0 + r_loc;
        float mn = 1e30f, mx = -1e30f;
        for (uint32_t rb = 0u; rb < c->plan.vc_depth; ++rb) {
            if (mt_v6x_mm_min[rb][r] < mn) mn = mt_v6x_mm_min[rb][r];
            if (mt_v6x_mm_max[rb][r] > mx) mx = mt_v6x_mm_max[rb][r];
        }
        if (c->ffn16) {
            if (!(f16_lo[r_loc] >= mn)) mn = f16_lo[r_loc];
            if (!(f16_hi[r_loc] <= mx)) mx = f16_hi[r_loc];
        }
        if (!mt_v6x_isfinite_f32(mx-mn) || mx<mn || mx>1e30f || mn<-1e30f) {
            if (atomic_fetch_add_explicit(&l10_invalid_ffn,1u,memory_order_relaxed)==0u) {
                l10_badrow=r;
                l10_badlo=mt_v6x_f32_to_bits(mn);l10_badhi=mt_v6x_f32_to_bits(mx);
                l10_badsa=mt_v6x_f32_to_bits(mt_v6x_row_sa[r]);l10_badzp=mt_v6x_row_zp[r];
            }
        }
        c->d->out_row_minmax[2u * r + 0u] = mn;
        c->d->out_row_minmax[2u * r + 1u] = mx;
    }
}

static inline __attribute__((always_inline)) void mt_v6x_drain_qkv_impl(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step, bool is_4b
) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t tile    = (uint32_t)j->tile0 + pos;
    const uint32_t mb      = tile * 64u;
    const uint32_t n0      = (uint32_t)j->n_tile0;
    const uint32_t bn      = (uint32_t)j->bn_cur;
    const uint32_t rb      = (uint32_t)j->ring_b;
    const size_t   tile_b  = is_4b ? 8192u : 4096u;
    const uint8_t *vc0     = c->vc[rb][0] + (size_t)pos * bn * tile_b;
    const bool     has_ws0 = (d->col_wsum0 != NULL);
    {
        const uint32_t H = d->n_heads;
        const float inv_128 = 1.0f / 128.0f;
        const uint32_t qkv_stride = (d->qkv_m_stride != 0u) ? d->qkv_m_stride : c->M;
        const uint32_t qkv_roff   = d->qkv_row_offset;
        const bool pe_al = (((uintptr_t)d->pe_cs & 127u) == 0u);

        for (uint32_t hb = 0u; hb < (bn >> 2); ++hb) {
            const uint32_t ha = (n0 >> 2) + hb;
            uint32_t kind = 0u, h = ha;
            if (h >= H) { h -= H; kind = 1u; }
            if (h >= H) { h -= H; kind = 2u; }
            const uint32_t nb0 = (n0 + hb * 4u) * 32u;
            const uint8_t *t0  = vc0 + (size_t)(hb * 4u + 0u) * tile_b;
            const uint8_t *t1  = t0 + tile_b;
            const uint8_t *t2  = t1 + tile_b;
            const uint8_t *t3  = t2 + tile_b;

            HVX_Vector sw0, sw1, sw2, sw3, ws0, ws1, ws2, ws3;
            if (!is_4b) {
                sw0 = *(const HVX_Vector *)(c->col_sc_sh[0] + nb0 + 0u);
                sw1 = *(const HVX_Vector *)(c->col_sc_sh[0] + nb0 + 32u);
                sw2 = *(const HVX_Vector *)(c->col_sc_sh[0] + nb0 + 64u);
                sw3 = *(const HVX_Vector *)(c->col_sc_sh[0] + nb0 + 96u);
                ws0 = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb0 + 0u)  : Q6_V_vzero();
                ws1 = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb0 + 32u) : Q6_V_vzero();
                ws2 = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb0 + 64u) : Q6_V_vzero();
                ws3 = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb0 + 96u) : Q6_V_vzero();
            } else {
                sw0 = mt_v6x_load_u(d->col_scale0 + nb0 + 0u);
                sw1 = mt_v6x_load_u(d->col_scale0 + nb0 + 32u);
                sw2 = mt_v6x_load_u(d->col_scale0 + nb0 + 64u);
                sw3 = mt_v6x_load_u(d->col_scale0 + nb0 + 96u);
                ws0 = has_ws0 ? mt_v6x_load_u(d->col_wsum0 + nb0 + 0u)  : Q6_V_vzero();
                ws1 = has_ws0 ? mt_v6x_load_u(d->col_wsum0 + nb0 + 32u) : Q6_V_vzero();
                ws2 = has_ws0 ? mt_v6x_load_u(d->col_wsum0 + nb0 + 64u) : Q6_V_vzero();
                ws3 = has_ws0 ? mt_v6x_load_u(d->col_wsum0 + nb0 + 96u) : Q6_V_vzero();
            }

            uint16_t *dst_head = ((kind == 0u) ? (uint16_t *)d->c_ptr
                                : ((kind == 1u) ? d->k_out_f16 : d->v_out_f16))
                               + ((size_t)h * (size_t)qkv_stride + (size_t)qkv_roff) * 128u;
            const bool dst_al = (((uintptr_t)dst_head & 127u) == 0u);
            HVX_Vector ne0 = Q6_V_vzero(), no0 = Q6_V_vzero();
            HVX_Vector ne1 = Q6_V_vzero(), no1 = Q6_V_vzero();
            if (kind != 2u) {
                const float *nw_ptr = (kind == 0u) ? d->qn_w : d->kn_w;
                const HVX_VectorPair np0 = Q6_W_vdeal_VVR(mt_v6x_load_u(nw_ptr + 32u), mt_v6x_load_u(nw_ptr + 0u),  -4);
                const HVX_VectorPair np1 = Q6_W_vdeal_VVR(mt_v6x_load_u(nw_ptr + 96u), mt_v6x_load_u(nw_ptr + 64u), -4);
                ne0 = Q6_V_lo_W(np0); no0 = Q6_V_hi_W(np0);
                ne1 = Q6_V_lo_W(np1); no1 = Q6_V_hi_W(np1);
            }
            const float head_scale = (kind == 0u) ? d->q_mul : 1.0f;

            for (uint32_t rg = rg_start; rg < rg_end; rg += rg_step) {
                const uint32_t rm0 = mb + rg * 4u;
                if (rm0 >= c->M) break;
                if (kind != 2u && rm0 + 4u < c->M) {
                    mt_v6x_l2fetch_1d(d->pe_cs + (size_t)(qkv_roff + rm0 + 4u) * 128u, 2048u);
                }
                HVX_Vector a0[4], a1[4], a2[4], a3[4];
                mt_v6x_unpack_tile_rg(t0, rg, is_4b, &a0[0], &a0[1], &a0[2], &a0[3]);
                mt_v6x_unpack_tile_rg(t1, rg, is_4b, &a1[0], &a1[1], &a1[2], &a1[3]);
                mt_v6x_unpack_tile_rg(t2, rg, is_4b, &a2[0], &a2[1], &a2[2], &a2[3]);
                mt_v6x_unpack_tile_rg(t3, rg, is_4b, &a3[0], &a3[1], &a3[2], &a3[3]);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t r = rm0 + q;
                    if (r >= c->M) break;
                    const float sa_r    = mt_v6x_row_sa[r];
                    const uint32_t zp_r = mt_v6x_row_zp[r];
                    const HVX_Vector v_sa = mt_v6x_vsplat_f32(sa_r);
                    const HVX_Vector v_dz = is_4b
                        ? Q6_V_vsplat_R((int32_t)zp_r)
                        : mt_v6x_vsplat_f32(sa_r * (float)(128 - (int32_t)zp_r));
                    HVX_Vector y0 = mt_v6x_dequant_any(a0[q], sw0, ws0, v_sa, v_dz, is_4b, has_ws0);
                    HVX_Vector y1 = mt_v6x_dequant_any(a1[q], sw1, ws1, v_sa, v_dz, is_4b, has_ws0);
                    HVX_Vector y2 = mt_v6x_dequant_any(a2[q], sw2, ws2, v_sa, v_dz, is_4b, has_ws0);
                    HVX_Vector y3 = mt_v6x_dequant_any(a3[q], sw3, ws3, v_sa, v_dz, is_4b, has_ws0);
                    uint16_t *dr = dst_head + (size_t)r * 128u;
                    if (kind == 2u) {
                        const HVX_Vector oh0 = mt_v6x_f32pair_to_seq_f16(y0, y1);
                        const HVX_Vector oh1 = mt_v6x_f32pair_to_seq_f16(y2, y3);
                        if (dst_al) {
                            *(HVX_Vector *)(dr + 0u)  = oh0;
                            *(HVX_Vector *)(dr + 64u) = oh1;
                        } else {
                            mt_v6x_store_u(dr + 0u,  oh0);
                            mt_v6x_store_u(dr + 64u, oh1);
                        }
                    } else {
                        HVX_Vector p01 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, y0), Q6_Vsf_vmpy_VsfVsf(y1, y1));
                        HVX_Vector p23 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y2, y2), Q6_Vsf_vmpy_VsfVsf(y3, y3));
                        const float sq = mt_v6x_hsum_f32(Q6_Vsf_vadd_VsfVsf(p01, p23));
                        const HVX_Vector v_inv = mt_v6x_vsplat_f32(head_scale * mt_v6x_rsqrtf_exact(sq * inv_128 + d->qk_eps));

                        const float *pe = d->pe_cs + (size_t)(qkv_roff + r) * 128u;
                        const HVX_Vector pe0 = pe_al ? *(const HVX_Vector *)(pe + 0u)  : mt_v6x_load_u(pe + 0u);
                        const HVX_Vector pe1 = pe_al ? *(const HVX_Vector *)(pe + 32u) : mt_v6x_load_u(pe + 32u);
                        const HVX_Vector pe2 = pe_al ? *(const HVX_Vector *)(pe + 64u) : mt_v6x_load_u(pe + 64u);
                        const HVX_Vector pe3 = pe_al ? *(const HVX_Vector *)(pe + 96u) : mt_v6x_load_u(pe + 96u);
                        const HVX_VectorPair pep0 = Q6_W_vdeal_VVR(pe1, pe0, -4);
                        const HVX_VectorPair pep1 = Q6_W_vdeal_VVR(pe3, pe2, -4);
                        const HVX_Vector vc0v = Q6_V_lo_W(pep0), vs0v = Q6_V_hi_W(pep0);
                        const HVX_Vector vc1v = Q6_V_lo_W(pep1), vs1v = Q6_V_hi_W(pep1);

                        const HVX_VectorPair dp0 = Q6_W_vdeal_VVR(y1, y0, -4);
                        const HVX_VectorPair dp1 = Q6_W_vdeal_VVR(y3, y2, -4);
                        HVX_Vector qa0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dp0), v_inv), ne0);
                        HVX_Vector qb0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dp0), v_inv), no0);
                        HVX_Vector qa1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dp1), v_inv), ne1);
                        HVX_Vector qb1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dp1), v_inv), no1);

                        HVX_Vector oe0 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qa0, vc0v), Q6_Vsf_vmpy_VsfVsf(qb0, vs0v));
                        HVX_Vector oo0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qa0, vs0v), Q6_Vsf_vmpy_VsfVsf(qb0, vc0v));
                        HVX_Vector oe1 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qa1, vc1v), Q6_Vsf_vmpy_VsfVsf(qb1, vs1v));
                        HVX_Vector oo1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qa1, vs1v), Q6_Vsf_vmpy_VsfVsf(qb1, vc1v));
                        const HVX_VectorPair sh0 = Q6_W_vshuff_VVR(oo0, oe0, -4);
                        const HVX_VectorPair sh1 = Q6_W_vshuff_VVR(oo1, oe1, -4);
                        const HVX_Vector oh0 = mt_v6x_f32pair_to_seq_f16(Q6_V_lo_W(sh0), Q6_V_hi_W(sh0));
                        const HVX_Vector oh1 = mt_v6x_f32pair_to_seq_f16(Q6_V_lo_W(sh1), Q6_V_hi_W(sh1));
                        if (dst_al) {
                            *(HVX_Vector *)(dr + 0u)  = oh0;
                            *(HVX_Vector *)(dr + 64u) = oh1;
                        } else {
                            mt_v6x_store_u(dr + 0u,  oh0);
                            mt_v6x_store_u(dr + 64u, oh1);
                        }
                    }
                }
            }
        }
    }
}

static inline __attribute__((always_inline)) void mt_v6x_drain_ffn_impl(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step, bool is_4b
) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t tile    = (uint32_t)j->tile0 + pos;
    const uint32_t mb      = tile * 64u;
    const uint32_t n0      = (uint32_t)j->n_tile0;
    const uint32_t bn      = (uint32_t)j->bn_cur;
    const uint32_t rb      = (uint32_t)j->ring_b;
    const size_t   tile_b  = is_4b ? 8192u : 4096u;
    const uint8_t *vc0     = c->vc[rb][0] + (size_t)pos * bn * tile_b;
    const bool     has_ws0 = (d->col_wsum0 != NULL);
    {
        const bool do_bf16_rot = (d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT);
        const bool has_ws1     = (d->col_wsum1 != NULL);
        const bool pb_hot      = c->protob_hot;
        const uint32_t hot_c0  = pb_hot ? (c->N - c->k_hot) : c->N;
        const bool hot_al      = pb_hot && (((uintptr_t)d->hot_act_f32 & 127u) == 0u);
        const uint8_t *vc1     = c->vc[rb][1] + (size_t)pos * bn * tile_b;
        uint16_t *c_f16        = (uint16_t *)d->c_ptr;
        const bool c_al        = (((uintptr_t)c_f16 & 127u) == 0u) && ((c->N & 63u) == 0u) && ((n0 & 1u) == 0u);
        const bool fw2_al      = (d->inv_fold_w2 != NULL) && (((uintptr_t)d->inv_fold_w2 & 127u) == 0u);
        const HVX_Vector v_pinf = mt_v6x_vsplat_f32(1e30f), v_ninf = mt_v6x_vsplat_f32(-1e30f);

        for (uint32_t rg = rg_start; rg < rg_end; rg += rg_step) {
            const uint32_t rm0 = mb + rg * 4u;
            if (rm0 >= c->M) break;
            const uint32_t nv = MT_V6X_MIN(4u, c->M - rm0);
            HVX_Vector vmin[4], vmax[4];
            float   sa_r[4], dz_r[4];
            int32_t zp_r[4];
            for (uint32_t q = 0u; q < 4u; ++q) {
                if (q < nv) {
                    const uint32_t r = rm0 + q;
                    sa_r[q] = mt_v6x_row_sa[r];
                    zp_r[q] = (int32_t)mt_v6x_row_zp[r];
                    dz_r[q] = sa_r[q] * (float)(128 - zp_r[q]);
                    if (do_bf16_rot) {
                        vmin[q] = mt_v6x_vsplat_f32(mt_v6x_mm_min[rb][r]);
                        vmax[q] = mt_v6x_vsplat_f32(mt_v6x_mm_max[rb][r]);
                    } else {
                        vmin[q] = v_pinf; vmax[q] = v_ninf;
                    }
                } else {
                    sa_r[q] = 0.0f; dz_r[q] = 0.0f; zp_r[q] = 0;
                    vmin[q] = v_pinf; vmax[q] = v_ninf;
                }
            }
            for (uint32_t bj = 0u; bj < bn; bj += 2u) {
                const uint32_t nb0 = (n0 + bj) * 32u;
                const uint32_t nb1 = nb0 + 32u;
                const bool has_b   = (bj + 1u < bn) && (nb1 < c->N);

                const uint8_t *p1a = vc0 + (size_t)bj * tile_b;
                const uint8_t *p3a = vc1 + (size_t)bj * tile_b;
                HVX_Vector ya[4];
                {
                    HVX_Vector sw1a, ws1a, r1a[4], u1a[4];
                    if (!is_4b) {
                        sw1a = *(const HVX_Vector *)(c->col_sc_sh[0] + nb0);
                        ws1a = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb0) : Q6_V_vzero();
                    } else {
                        sw1a = mt_v6x_load_u(d->col_scale0 + nb0);
                        ws1a = has_ws0 ? mt_v6x_load_u(d->col_wsum0 + nb0) : Q6_V_vzero();
                    }
                    mt_v6x_unpack_tile_rg(p1a, rg, is_4b, &r1a[0], &r1a[1], &r1a[2], &r1a[3]);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        if (q < nv) {
                            const HVX_Vector vsa = mt_v6x_vsplat_f32(sa_r[q]);
                            const HVX_Vector vdz = is_4b ? Q6_V_vsplat_R(zp_r[q]) : mt_v6x_vsplat_f32(dz_r[q]);
                            u1a[q] = mt_v6x_dequant_any(r1a[q], sw1a, ws1a, vsa, vdz, is_4b, has_ws0);
                        } else {
                            u1a[q] = Q6_V_vzero();
                        }
                    }
                    mt_v6x_silu_f32_x4(&u1a[0], &u1a[1], &u1a[2], &u1a[3]);

                    HVX_Vector sw3a, ws3a, r3a[4];
                    if (!is_4b) {
                        sw3a = *(const HVX_Vector *)(c->col_sc_sh[1] + nb0);
                        ws3a = has_ws1 ? *(const HVX_Vector *)(c->col_ws_sc[1] + nb0) : Q6_V_vzero();
                    } else {
                        sw3a = mt_v6x_load_u(d->col_scale1 + nb0);
                        ws3a = has_ws1 ? mt_v6x_load_u(d->col_wsum1 + nb0) : Q6_V_vzero();
                    }
                    mt_v6x_unpack_tile_rg(p3a, rg, is_4b, &r3a[0], &r3a[1], &r3a[2], &r3a[3]);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        if (q < nv) {
                            const HVX_Vector vsa = mt_v6x_vsplat_f32(sa_r[q]);
                            const HVX_Vector vdz = is_4b ? Q6_V_vsplat_R(zp_r[q]) : mt_v6x_vsplat_f32(dz_r[q]);
                            const HVX_Vector u3q = mt_v6x_dequant_any(r3a[q], sw3a, ws3a, vsa, vdz, is_4b, has_ws1);
                            ya[q] = Q6_Vsf_vmpy_VsfVsf(u1a[q], u3q);
                        } else {
                            ya[q] = Q6_V_vzero();
                        }
                    }
                }
                if (pb_hot && nb0 >= hot_c0) {
                    const uint32_t h_off = nb0 - hot_c0;
                    const HVX_Vector vz  = Q6_V_vzero();
                    for (uint32_t q = 0u; q < nv; ++q) {
                        float *hd = d->hot_act_f32 + (size_t)(rm0 + q) * c->k_hot + h_off;
                        if (hot_al) *(HVX_Vector *)hd = ya[q];
                        else        mt_v6x_store_u(hd, ya[q]);
                        ya[q] = vz;
                        if (do_bf16_rot) {
                            vmin[q] = Q6_Vsf_vmin_VsfVsf(vmin[q], vz);
                            vmax[q] = Q6_Vsf_vmax_VsfVsf(vmax[q], vz);
                        }
                    }
                    for (uint32_t q = nv; q < 4u; ++q) ya[q] = vz;
                } else if (do_bf16_rot) {
                    if (d->inv_fold_w2) {
                        const HVX_Vector vf0 = fw2_al ? *(const HVX_Vector *)(d->inv_fold_w2 + nb0)
                                                      : mt_v6x_load_u(d->inv_fold_w2 + nb0);
                        for (uint32_t q = 0u; q < 4u; ++q) ya[q] = Q6_Vsf_vmpy_VsfVsf(ya[q], vf0);
                    }
                    mt_v6x_fwht32_f32_x4(&ya[0], &ya[1], &ya[2], &ya[3]);
                    for (uint32_t q = 0u; q < nv; ++q) {
                        vmin[q] = Q6_Vsf_vmin_VsfVsf(vmin[q], ya[q]);
                        vmax[q] = Q6_Vsf_vmax_VsfVsf(vmax[q], ya[q]);
                    }
                }

                if (has_b) {
                    const uint8_t *p1b = p1a + tile_b, *p3b = p3a + tile_b;
                    HVX_Vector yb[4];
                    {
                        HVX_Vector sw1b, ws1b, r1b[4], u1b[4];
                        if (!is_4b) {
                            sw1b = *(const HVX_Vector *)(c->col_sc_sh[0] + nb1);
                            ws1b = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb1) : Q6_V_vzero();
                        } else {
                            sw1b = mt_v6x_load_u(d->col_scale0 + nb1);
                            ws1b = has_ws0 ? mt_v6x_load_u(d->col_wsum0 + nb1) : Q6_V_vzero();
                        }
                        mt_v6x_unpack_tile_rg(p1b, rg, is_4b, &r1b[0], &r1b[1], &r1b[2], &r1b[3]);
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            if (q < nv) {
                                const HVX_Vector vsa = mt_v6x_vsplat_f32(sa_r[q]);
                                const HVX_Vector vdz = is_4b ? Q6_V_vsplat_R(zp_r[q]) : mt_v6x_vsplat_f32(dz_r[q]);
                                u1b[q] = mt_v6x_dequant_any(r1b[q], sw1b, ws1b, vsa, vdz, is_4b, has_ws0);
                            } else {
                                u1b[q] = Q6_V_vzero();
                            }
                        }
                        mt_v6x_silu_f32_x4(&u1b[0], &u1b[1], &u1b[2], &u1b[3]);

                        HVX_Vector sw3b, ws3b, r3b[4];
                        if (!is_4b) {
                            sw3b = *(const HVX_Vector *)(c->col_sc_sh[1] + nb1);
                            ws3b = has_ws1 ? *(const HVX_Vector *)(c->col_ws_sc[1] + nb1) : Q6_V_vzero();
                        } else {
                            sw3b = mt_v6x_load_u(d->col_scale1 + nb1);
                            ws3b = has_ws1 ? mt_v6x_load_u(d->col_wsum1 + nb1) : Q6_V_vzero();
                        }
                        mt_v6x_unpack_tile_rg(p3b, rg, is_4b, &r3b[0], &r3b[1], &r3b[2], &r3b[3]);
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            if (q < nv) {
                                const HVX_Vector vsa = mt_v6x_vsplat_f32(sa_r[q]);
                                const HVX_Vector vdz = is_4b ? Q6_V_vsplat_R(zp_r[q]) : mt_v6x_vsplat_f32(dz_r[q]);
                                const HVX_Vector u3q = mt_v6x_dequant_any(r3b[q], sw3b, ws3b, vsa, vdz, is_4b, has_ws1);
                                yb[q] = Q6_Vsf_vmpy_VsfVsf(u1b[q], u3q);
                            } else {
                                yb[q] = Q6_V_vzero();
                            }
                        }
                    }
                    if (pb_hot && nb1 >= hot_c0) {
                        const uint32_t h_off = nb1 - hot_c0;
                        const HVX_Vector vz  = Q6_V_vzero();
                        for (uint32_t q = 0u; q < nv; ++q) {
                            float *hd = d->hot_act_f32 + (size_t)(rm0 + q) * c->k_hot + h_off;
                            if (hot_al) *(HVX_Vector *)hd = yb[q];
                            else        mt_v6x_store_u(hd, yb[q]);
                            yb[q] = vz;
                            if (do_bf16_rot) {
                                vmin[q] = Q6_Vsf_vmin_VsfVsf(vmin[q], vz);
                                vmax[q] = Q6_Vsf_vmax_VsfVsf(vmax[q], vz);
                                const HVX_Vector ob = mt_v6x_f32pair_to_seq_bf16_rne(ya[q], yb[q]);
                                uint16_t *dp = c_f16 + (size_t)(rm0 + q) * c->N + nb0;
                                if (c_al) *(HVX_Vector *)dp = ob;
                                else      mt_v6x_store_u(dp, ob);
                            } else {
                                const HVX_Vector oh = mt_v6x_f32pair_to_seq_f16(ya[q], yb[q]);
                                uint16_t *dp = c_f16 + (size_t)(rm0 + q) * c->N + nb0;
                                if (c_al) *(HVX_Vector *)dp = oh;
                                else      mt_v6x_store_u(dp, oh);
                            }
                        }
                    } else if (do_bf16_rot) {
                        if (d->inv_fold_w2) {
                            const HVX_Vector vf1 = fw2_al ? *(const HVX_Vector *)(d->inv_fold_w2 + nb1)
                                                          : mt_v6x_load_u(d->inv_fold_w2 + nb1);
                            for (uint32_t q = 0u; q < 4u; ++q) yb[q] = Q6_Vsf_vmpy_VsfVsf(yb[q], vf1);
                        }
                        mt_v6x_fwht32_f32_x4(&yb[0], &yb[1], &yb[2], &yb[3]);
                        for (uint32_t q = 0u; q < nv; ++q) {
                            vmin[q] = Q6_Vsf_vmin_VsfVsf(vmin[q], yb[q]);
                            vmax[q] = Q6_Vsf_vmax_VsfVsf(vmax[q], yb[q]);
                            const HVX_Vector ob = mt_v6x_f32pair_to_seq_bf16_rne(ya[q], yb[q]);
                            uint16_t *dp = c_f16 + (size_t)(rm0 + q) * c->N + nb0;
                            if (c_al) *(HVX_Vector *)dp = ob;
                            else      mt_v6x_store_u(dp, ob);
                        }
                    } else {
                        for (uint32_t q = 0u; q < nv; ++q) {
                            const HVX_Vector oh = mt_v6x_f32pair_to_seq_f16(ya[q], yb[q]);
                            uint16_t *dp = c_f16 + (size_t)(rm0 + q) * c->N + nb0;
                            if (c_al) *(HVX_Vector *)dp = oh;
                            else      mt_v6x_store_u(dp, oh);
                        }
                    }
                } else {
                    for (uint32_t q = 0u; q < nv; ++q) {
                        const HVX_Vector ov = do_bf16_rot
                            ? mt_v6x_f32pair_to_seq_bf16_rne(ya[q], Q6_V_vzero())
                            : mt_v6x_f32pair_to_seq_f16(ya[q], Q6_V_vzero());
                        mt_v6x_store64_noplt(c_f16 + (size_t)(rm0 + q) * c->N + nb0, ov);
                    }
                }
            }
            if (do_bf16_rot) {
                for (uint32_t q = 0u; q < nv; ++q) {
                    mt_v6x_mm_min[rb][rm0 + q] = mt_v6x_hmin_f32(vmin[q]);
                    mt_v6x_mm_max[rb][rm0 + q] = mt_v6x_hmax_f32(vmax[q]);
                }
            }
        }
    }
}

static inline __attribute__((always_inline)) void mt_v6x_drain_lin_impl(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step, bool is_4b
) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t tile    = (uint32_t)j->tile0 + pos;
    const uint32_t mb      = tile * 64u;
    const uint32_t n0      = (uint32_t)j->n_tile0;
    const uint32_t bn      = (uint32_t)j->bn_cur;
    const uint32_t rb      = (uint32_t)j->ring_b;
    const bool is_paired   = ((j->flags & MT_V6X_JOB_PAIRED_HOLD) != 0u);
    const size_t   tile_b  = is_4b ? 8192u : 4096u;
    const uint32_t hmx_bn  = is_paired ? 1u : bn;
    const uint8_t *vc0     = c->vc[rb][0] + (size_t)pos * hmx_bn * tile_b;
    const bool     has_ws0 = (d->col_wsum0 != NULL);

    const bool is_gate_res = (d->epi_mode == MT_V6X_EPI_GATE_RES_F16);
    const bool is_postnorm = (d->epi_mode == MT_V6X_EPI_POSTNORM_RES_F16);
    const bool is_f32_out  = (d->epi_mode == MT_V6X_EPI_LINEAR_F32);
    const bool is_bf16_out = (d->epi_mode == MT_V6X_EPI_LINEAR_BF16);
    uint16_t *y_stage_tile = is_postnorm ? mt_v6x_ystage_tile_ptr(c, tile) : NULL;
    const bool yst_al = (y_stage_tile != NULL) && (((uintptr_t)y_stage_tile & 127u) == 0u) && ((c->N & 63u) == 0u) && ((n0 & 1u) == 0u);
    const bool dst_al = (((uintptr_t)d->c_ptr & 127u) == 0u) && ((c->N & 63u) == 0u) && (is_f32_out || ((n0 & 1u) == 0u));

    for (uint32_t rg = rg_start; rg < rg_end; rg += rg_step) {
        const uint32_t rm0 = mb + rg * 4u;
        if (rm0 >= c->M) break;
        const uint32_t nv = MT_V6X_MIN(4u, c->M - rm0);
        HVX_Vector sq_s[4];
        float   sa_r[4], dz_r[4];
        int32_t zp_r[4];
        for (uint32_t q = 0u; q < 4u; ++q) {
            sq_s[q] = Q6_V_vzero();
            if (q < nv) {
                const uint32_t r = rm0 + q;
                sa_r[q] = mt_v6x_row_sa[r];
                zp_r[q] = (int32_t)mt_v6x_row_zp[r];
                dz_r[q] = sa_r[q] * (float)(128 - zp_r[q]);
            } else {
                sa_r[q] = 0.0f; dz_r[q] = 0.0f; zp_r[q] = 0;
            }
        }

        for (uint32_t bj = 0u; bj < bn; bj += 2u) {
            const uint32_t nb0 = (n0 + bj) * 32u;
            const uint32_t nb1 = nb0 + 32u;
            const bool has_b   = (bj + 1u < bn) && (nb1 < c->N);

            HVX_Vector swa, wsa;
            if (!is_4b) {
                swa = *(const HVX_Vector *)(c->col_sc_sh[0] + nb0);
                wsa = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb0) : Q6_V_vzero();
            } else {
                swa = mt_v6x_load_u(d->col_scale0 + nb0);
                wsa = has_ws0 ? mt_v6x_load_u(d->col_wsum0 + nb0) : Q6_V_vzero();
            }
            const uint8_t *ca = is_paired
                ? (c->vc_hold[j->hold_b] + (size_t)(tile - (uint32_t)j->w_base) * 8192u)
                : (vc0 + (size_t)bj * tile_b);
            HVX_Vector ra[4];
            mt_v6x_unpack_tile_rg(ca, rg, is_4b, &ra[0], &ra[1], &ra[2], &ra[3]);

            HVX_Vector swb = Q6_V_vzero(), wsb = Q6_V_vzero();
            HVX_Vector rbv[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
            if (has_b) {
                if (!is_4b) {
                    swb = *(const HVX_Vector *)(c->col_sc_sh[0] + nb1);
                    wsb = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb1) : Q6_V_vzero();
                } else {
                    swb = mt_v6x_load_u(d->col_scale0 + nb1);
                    wsb = has_ws0 ? mt_v6x_load_u(d->col_wsum0 + nb1) : Q6_V_vzero();
                }
                const uint8_t *cb = is_paired ? vc0 : (ca + tile_b);
                mt_v6x_unpack_tile_rg(cb, rg, is_4b, &rbv[0], &rbv[1], &rbv[2], &rbv[3]);
            }

            const HVX_Vector ga = is_gate_res ? mt_v6x_load_u(d->post_eff_w + nb0) : Q6_V_vzero();
            const HVX_Vector gb = (is_gate_res && has_b) ? mt_v6x_load_u(d->post_eff_w + nb1) : Q6_V_vzero();
            HVX_Vector vha[4], vhb[4];
            if (c->protob_hot) {
                const bool     hot_w  = ((j->flags & MT_V6X_JOB_HOT_WAVE) != 0u);
                const uint32_t h_idx  = hot_w ? (tile - (uint32_t)j->w_base) : pos;
                const uint32_t fbi    = (rg < 8u) ? (h_idx * 2u) : (h_idx * 2u + 1u);
                const uint32_t fr0    = (rg & 7u) * 2u;
                const uint8_t *vch_p  = c->vc_hot[j->hot_b];
                const HVX_Vector *hta = (const HVX_Vector *)(vch_p + ((size_t)fbi * bn + bj) * 2048u);
                const HVX_VectorPair ha0 = mt_v6x_hmx_f16_to_f32pair(hta[fr0]);
                const HVX_VectorPair ha1 = mt_v6x_hmx_f16_to_f32pair(hta[fr0 + 1u]);
                vha[0] = Q6_V_lo_W(ha0); vha[1] = Q6_V_hi_W(ha0);
                vha[2] = Q6_V_lo_W(ha1); vha[3] = Q6_V_hi_W(ha1);
                if (has_b) {
                    const HVX_Vector *htb = (const HVX_Vector *)(vch_p + ((size_t)fbi * bn + bj + 1u) * 2048u);
                    const HVX_VectorPair hb0 = mt_v6x_hmx_f16_to_f32pair(htb[fr0]);
                    const HVX_VectorPair hb1 = mt_v6x_hmx_f16_to_f32pair(htb[fr0 + 1u]);
                    vhb[0] = Q6_V_lo_W(hb0); vhb[1] = Q6_V_hi_W(hb0);
                    vhb[2] = Q6_V_lo_W(hb1); vhb[3] = Q6_V_hi_W(hb1);
                }
            }

            for (uint32_t q = 0u; q < nv; ++q) {
                const uint32_t r = rm0 + q;
                const HVX_Vector vsa = mt_v6x_vsplat_f32(sa_r[q]);
                const HVX_Vector vdz = is_4b ? Q6_V_vsplat_R(zp_r[q]) : mt_v6x_vsplat_f32(dz_r[q]);
                HVX_Vector ya = mt_v6x_dequant_any(ra[q], swa, wsa, vsa, vdz, is_4b, has_ws0);
                HVX_Vector yb = has_b ? mt_v6x_dequant_any(rbv[q], swb, wsb, vsa, vdz, is_4b, has_ws0)
                                      : Q6_V_vzero();
                if (c->protob_hot) {
                    const HVX_Vector vhsc = mt_v6x_vsplat_f32(mt_v6x_hot_row_sc[r]);
                    ya = Q6_Vsf_vadd_VsfVsf(ya, Q6_Vsf_vmpy_VsfVsf(vha[q], vhsc));
                    if (has_b) yb = Q6_Vsf_vadd_VsfVsf(yb, Q6_Vsf_vmpy_VsfVsf(vhb[q], vhsc));
                }

                if (is_f32_out) {
                    float *dst = (float *)d->c_ptr + (size_t)r * c->N + nb0;
                    if (dst_al) {
                        *(HVX_Vector *)(dst + 0u) = ya;
                        if (has_b) *(HVX_Vector *)(dst + 32u) = yb;
                    } else {
                        mt_v6x_store_u(dst, ya);
                        if (has_b) mt_v6x_store_u(dst + 32u, yb);
                    }
                } else if (is_gate_res && c->x_is_f32) {
                    const float *xr = (d->x_res_f32 ? d->x_res_f32 : (const float *)d->x_res_f16) + (size_t)r * c->N + nb0;
                    float       *xo = (float *)d->c_ptr + (size_t)r * c->N + nb0;
                    mt_v6x_store_u(xo + 0u, Q6_Vsf_vadd_VsfVsf(mt_v6x_load_u(xr + 0u), Q6_Vsf_vmpy_VsfVsf(ga, ya)));
                    if (has_b) mt_v6x_store_u(xo + 32u, Q6_Vsf_vadd_VsfVsf(mt_v6x_load_u(xr + 32u), Q6_Vsf_vmpy_VsfVsf(gb, yb)));
                } else if (is_gate_res && c->x_is_bf16) {
                    const uint16_t *xr = d->x_res_f16 + (size_t)r * c->N + nb0;
                    uint16_t       *xo = (uint16_t *)d->c_ptr + (size_t)r * c->N + nb0;
                    if (has_b) {
                        HVX_VectorPair xp = mt_v6x_seq_bf16_to_f32pair(mt_v6x_load_u(xr));
                        HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya));
                        HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(gb, yb));
                        mt_v6x_store_u(xo, mt_v6x_f32pair_to_seq_bf16_rne(o0, o1));
                    } else {
                        HVX_VectorPair xp = mt_v6x_seq_bf16_to_f32pair(mt_v6x_load64_noplt(xr));
                        HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya));
                        mt_v6x_store64_noplt(xo, mt_v6x_f32pair_to_seq_bf16_rne(o0, Q6_V_vzero()));
                    }
                } else if (is_gate_res) {
                    const uint16_t *xr = d->x_res_f16 + (size_t)r * c->N + nb0;
                    uint16_t       *xo = (uint16_t *)d->c_ptr + (size_t)r * c->N + nb0;
                    if (has_b) {
                        HVX_VectorPair xp = mt_v6x_seq_f16_to_f32pair(mt_v6x_load_u(xr));
                        HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya));
                        HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(gb, yb));
                        mt_v6x_store_u(xo, mt_v6x_f32pair_to_seq_f16(o0, o1));
                    } else {
                        HVX_VectorPair xp = mt_v6x_seq_f16_to_f32pair(mt_v6x_load64_noplt(xr));
                        HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya));
                        mt_v6x_store64_noplt(xo, mt_v6x_f32pair_to_seq_f16(o0, Q6_V_vzero()));
                    }
                } else if (is_postnorm) {
                    HVX_Vector p2 = Q6_Vsf_vmpy_VsfVsf(ya, ya);
                    if (has_b) p2 = Q6_Vsf_vadd_VsfVsf(p2, Q6_Vsf_vmpy_VsfVsf(yb, yb));
                    sq_s[q] = Q6_Vsf_vadd_VsfVsf(sq_s[q], p2);
                    uint16_t *dy = y_stage_tile + (size_t)(rg * 4u + q) * c->N + nb0;
                    if (has_b) {
                        const HVX_Vector ob = mt_v6x_f32pair_to_seq_bf16_rne(ya, yb);
                        if (yst_al) *(HVX_Vector *)dy = ob;
                        else        mt_v6x_store_u(dy, ob);
                    } else {
                        mt_v6x_store64_noplt(dy, mt_v6x_f32pair_to_seq_bf16_rne(ya, Q6_V_vzero()));
                    }
                } else if (is_bf16_out) {
                    uint16_t *dst = (uint16_t *)d->c_ptr + (size_t)r * c->N + nb0;
                    if (has_b) {
                        const HVX_Vector ob = mt_v6x_f32pair_to_seq_bf16_rne(ya, yb);
                        if (dst_al) *(HVX_Vector *)dst = ob;
                        else        mt_v6x_store_u(dst, ob);
                    } else {
                        mt_v6x_store64_noplt(dst, mt_v6x_f32pair_to_seq_bf16_rne(ya, Q6_V_vzero()));
                    }
                } else {
                    uint16_t *dst = (uint16_t *)d->c_ptr + (size_t)r * c->N + nb0;
                    if (has_b) {
                        const HVX_Vector oh = mt_v6x_f32pair_to_seq_f16(ya, yb);
                        if (dst_al) *(HVX_Vector *)dst = oh;
                        else        mt_v6x_store_u(dst, oh);
                    } else {
                        mt_v6x_store64_noplt(dst, mt_v6x_f32pair_to_seq_f16(ya, Q6_V_vzero()));
                    }
                }
            }
        }
        if (is_postnorm) {
            for (uint32_t q = 0u; q < nv; ++q) {
                const uint32_t r = rm0 + q;
                mt_v6x_row_sq_s[rb][r] += mt_v6x_hsum_f32(sq_s[q]);
            }
        }
    }
}

static __attribute__((noinline)) void mt_v6x_drain_qkv_4b(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step
) {
    mt_v6x_drain_qkv_impl(c, j, pos, rg_start, rg_end, rg_step, true);
}

static __attribute__((noinline)) void mt_v6x_drain_ffn_4b(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step
) {
    mt_v6x_drain_ffn_impl(c, j, pos, rg_start, rg_end, rg_step, true);
}

static __attribute__((noinline)) void mt_v6x_drain_lin_4b(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step
) {
    mt_v6x_drain_lin_impl(c, j, pos, rg_start, rg_end, rg_step, true);
}

static __attribute__((noinline)) void mt_v6x_drain_qkv_2b(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step
) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t tile    = (uint32_t)j->tile0 + pos;
    const uint32_t mb      = tile * 64u;
    const uint32_t n0      = (uint32_t)j->n_tile0;
    const uint32_t bn      = (uint32_t)j->bn_cur;
    const uint32_t rb      = (uint32_t)j->ring_b;
    const uint8_t *vc0     = c->vc[rb][0] + (size_t)pos * bn * 4096u;
    const bool     has_ws0 = (d->col_wsum0 != NULL);
    const uint32_t H       = d->n_heads;
    const float    inv_128 = 1.0f / 128.0f;
    const uint32_t qkv_stride = (d->qkv_m_stride != 0u) ? d->qkv_m_stride : c->M;
    const uint32_t qkv_roff   = d->qkv_row_offset;
    const bool     pe_al      = (((uintptr_t)d->pe_cs & 127u) == 0u);
    const float   *sc_base    = c->col_sc_sh[0];
    const float   *ws_base    = c->col_ws_sc[0];

    for (uint32_t hb = 0u; hb < (bn >> 2); ++hb) {
        const uint32_t ha = (n0 >> 2) + hb;
        uint32_t kind = 0u, h = ha;
        if (h >= H) { h -= H; kind = 1u; }
        if (h >= H) { h -= H; kind = 2u; }
        const uint32_t nb0 = (n0 + hb * 4u) * 32u;
        const uint8_t *t0  = vc0 + (size_t)(hb * 4u + 0u) * 4096u;
        const uint8_t *t1  = t0 + 4096u;
        const uint8_t *t2  = t1 + 4096u;
        const uint8_t *t3  = t2 + 4096u;

        uint16_t *dst_head = ((kind == 0u) ? (uint16_t *)d->c_ptr
                            : ((kind == 1u) ? d->k_out_f16 : d->v_out_f16))
                           + ((size_t)h * (size_t)qkv_stride + (size_t)qkv_roff) * 128u;
        const bool dst_al = (((uintptr_t)dst_head & 127u) == 0u);

        if (kind == 2u) {
            const HVX_Vector sw0_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(sc_base + nb0 + 0u));
            const HVX_Vector sw1_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(sc_base + nb0 + 32u));
            const HVX_Vector ws0    = has_ws0 ? *(const HVX_Vector *)(ws_base + nb0 + 0u)  : Q6_V_vzero();
            const HVX_Vector ws1    = has_ws0 ? *(const HVX_Vector *)(ws_base + nb0 + 32u) : Q6_V_vzero();
            const HVX_Vector sw2_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(sc_base + nb0 + 64u));
            const HVX_Vector sw3_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(sc_base + nb0 + 96u));
            const HVX_Vector ws2    = has_ws0 ? *(const HVX_Vector *)(ws_base + nb0 + 64u) : Q6_V_vzero();
            const HVX_Vector ws3    = has_ws0 ? *(const HVX_Vector *)(ws_base + nb0 + 96u) : Q6_V_vzero();
            HVX_Vector v_last_dep   = Q6_V_vzero();
            for (uint32_t rg = rg_start; rg < rg_end; rg += rg_step) {
                const uint32_t rm0 = mb + rg * 4u;
                if (rm0 >= c->M) break;
                const uint32_t nv = MT_V6X_MIN(4u, c->M - rm0);
                int32_t sa0 = 0, sa1 = 0, sa2 = 0, sa3 = 0;
                int32_t dz0 = 0, dz1 = 0, dz2 = 0, dz3 = 0;
                { const float s = mt_v6x_row_sa[rm0 + 0u]; sa0 = (int32_t)mt_v6x_f32_to_bits(s); dz0 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 0u])); }
                if (nv > 1u) { const float s = mt_v6x_row_sa[rm0 + 1u]; sa1 = (int32_t)mt_v6x_f32_to_bits(s); dz1 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 1u])); }
                if (nv > 2u) { const float s = mt_v6x_row_sa[rm0 + 2u]; sa2 = (int32_t)mt_v6x_f32_to_bits(s); dz2 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 2u])); }
                if (nv > 3u) { const float s = mt_v6x_row_sa[rm0 + 3u]; sa3 = (int32_t)mt_v6x_f32_to_bits(s); dz3 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 3u])); }

                HVX_Vector a00, a01, a02, a03, a10, a11, a12, a13;
                mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(t0 + 0u))[rg], ((const HVX_Vector *)(t0 + 2048u))[rg], &a00, &a01, &a02, &a03);
                mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(t1 + 0u))[rg], ((const HVX_Vector *)(t1 + 2048u))[rg], &a10, &a11, &a12, &a13);
                #define MT_QKV_V_HALF(q, av, bv, swa, wsa, swb, wsb, sab, dzb, off_e) do { \
                    const HVX_Vector _y0 = Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32((av), (swa), (wsa), (sab), (dzb), has_ws0)); \
                    const HVX_Vector _y1 = Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32((bv), (swb), (wsb), (sab), (dzb), has_ws0)); \
                    const HVX_Vector _oh = mt_v6x_f32pair_to_seq_f16(_y0, _y1); \
                    uint16_t *_dr = dst_head + (size_t)(rm0 + (q)) * 128u + (off_e); \
                    if (dst_al) *(HVX_Vector *)_dr = _oh; \
                    else        mt_v6x_store_u(_dr, _oh); \
                } while (0)
                MT_QKV_V_HALF(0u, a00, a10, sw0_qf, ws0, sw1_qf, ws1, sa0, dz0, 0u);
                if (nv > 1u) MT_QKV_V_HALF(1u, a01, a11, sw0_qf, ws0, sw1_qf, ws1, sa1, dz1, 0u);
                if (nv > 2u) MT_QKV_V_HALF(2u, a02, a12, sw0_qf, ws0, sw1_qf, ws1, sa2, dz2, 0u);
                if (nv > 3u) MT_QKV_V_HALF(3u, a03, a13, sw0_qf, ws0, sw1_qf, ws1, sa3, dz3, 0u);

                mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(t2 + 0u))[rg], ((const HVX_Vector *)(t2 + 2048u))[rg], &a00, &a01, &a02, &a03);
                mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(t3 + 0u))[rg], ((const HVX_Vector *)(t3 + 2048u))[rg], &a10, &a11, &a12, &a13);
                v_last_dep = a13;
                MT_QKV_V_HALF(0u, a00, a10, sw2_qf, ws2, sw3_qf, ws3, sa0, dz0, 64u);
                if (nv > 1u) MT_QKV_V_HALF(1u, a01, a11, sw2_qf, ws2, sw3_qf, ws3, sa1, dz1, 64u);
                if (nv > 2u) MT_QKV_V_HALF(2u, a02, a12, sw2_qf, ws2, sw3_qf, ws3, sa2, dz2, 64u);
                if (nv > 3u) MT_QKV_V_HALF(3u, a03, a13, sw2_qf, ws2, sw3_qf, ws3, sa3, dz3, 64u);
                #undef MT_QKV_V_HALF
            }

            { volatile uint32_t _hv_retire = (uint32_t)Q6_R_vextract_VR(v_last_dep, 0); (void)_hv_retire; }
            continue;
        }

        const float *nw_ptr = (kind == 0u) ? d->qn_w : d->kn_w;
        const HVX_VectorPair np0 = Q6_W_vdeal_VVR(mt_v6x_load_u(nw_ptr + 32u), mt_v6x_load_u(nw_ptr + 0u),  -4);
        const HVX_VectorPair np1 = Q6_W_vdeal_VVR(mt_v6x_load_u(nw_ptr + 96u), mt_v6x_load_u(nw_ptr + 64u), -4);
        const HVX_Vector ne0 = Q6_V_lo_W(np0), no0 = Q6_V_hi_W(np0);
        const HVX_Vector ne1 = Q6_V_lo_W(np1), no1 = Q6_V_hi_W(np1);
        const HVX_Vector sw0_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(sc_base + nb0 + 0u));
        const HVX_Vector sw1_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(sc_base + nb0 + 32u));
        const HVX_Vector sw2_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(sc_base + nb0 + 64u));
        const HVX_Vector sw3_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(sc_base + nb0 + 96u));
        const float head_scale = (kind == 0u) ? d->q_mul : 1.0f;

        for (uint32_t rg = rg_start; rg < rg_end; rg += rg_step) {
            const uint32_t rm0 = mb + rg * 4u;
            if (rm0 >= c->M) break;
            if (rm0 + 4u < c->M) {
                mt_v6x_l2fetch_1d(d->pe_cs + (size_t)(qkv_roff + rm0 + 4u) * 128u, 2048u);
            }
            const uint32_t nv = MT_V6X_MIN(4u, c->M - rm0);
            HVX_Vector a00, a01, a02, a03, a10, a11, a12, a13;
            HVX_Vector a20, a21, a22, a23, a30, a31, a32, a33;
            mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(t0 + 0u))[rg], ((const HVX_Vector *)(t0 + 2048u))[rg], &a00, &a01, &a02, &a03);
            mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(t1 + 0u))[rg], ((const HVX_Vector *)(t1 + 2048u))[rg], &a10, &a11, &a12, &a13);
            mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(t2 + 0u))[rg], ((const HVX_Vector *)(t2 + 2048u))[rg], &a20, &a21, &a22, &a23);
            mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(t3 + 0u))[rg], ((const HVX_Vector *)(t3 + 2048u))[rg], &a30, &a31, &a32, &a33);

            #define MT_QKV_QK_ROW(q, v0i, v1i, v2i, v3i) do { \
                const uint32_t _r = rm0 + (q); \
                const float _sa = mt_v6x_row_sa[_r]; \
                const int32_t _sab = (int32_t)mt_v6x_f32_to_bits(_sa); \
                const int32_t _dzb = (int32_t)mt_v6x_f32_to_bits(_sa * (float)(128 - (int32_t)mt_v6x_row_zp[_r])); \
                const HVX_Vector _y0 = mt_v6x_dequant_2b_qf32((v0i), sw0_qf, \
                                                              has_ws0 ? *(const HVX_Vector *)(ws_base + nb0 + 0u)  : Q6_V_vzero(), _sab, _dzb, has_ws0); \
                const HVX_Vector _y1 = mt_v6x_dequant_2b_qf32((v1i), sw1_qf, \
                                                              has_ws0 ? *(const HVX_Vector *)(ws_base + nb0 + 32u) : Q6_V_vzero(), _sab, _dzb, has_ws0); \
                const HVX_Vector _y2 = mt_v6x_dequant_2b_qf32((v2i), sw2_qf, \
                                                              has_ws0 ? *(const HVX_Vector *)(ws_base + nb0 + 64u) : Q6_V_vzero(), _sab, _dzb, has_ws0); \
                const HVX_Vector _y3 = mt_v6x_dequant_2b_qf32((v3i), sw3_qf, \
                                                              has_ws0 ? *(const HVX_Vector *)(ws_base + nb0 + 96u) : Q6_V_vzero(), _sab, _dzb, has_ws0); \
                const HVX_Vector _p01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(_y0, _y0), Q6_Vqf32_vmpy_Vqf32Vqf32(_y1, _y1)); \
                const HVX_Vector _p23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(_y2, _y2), Q6_Vqf32_vmpy_Vqf32Vqf32(_y3, _y3)); \
                const float _sq = mt_v6x_hsum_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(_p01, _p23))); \
                const int32_t _invb = (int32_t)mt_v6x_f32_to_bits(head_scale * mt_v6x_rsqrtf_exact(_sq * inv_128 + d->qk_eps)); \
                const float *_pe = d->pe_cs + (size_t)(qkv_roff + _r) * 128u; \
                uint16_t *_dr = dst_head + (size_t)_r * 128u; \
                { \
                    const HVX_Vector _pe0 = pe_al ? *(const HVX_Vector *)(_pe + 0u)  : mt_v6x_load_u(_pe + 0u); \
                    const HVX_Vector _pe1 = pe_al ? *(const HVX_Vector *)(_pe + 32u) : mt_v6x_load_u(_pe + 32u); \
                    const HVX_VectorPair _pep = Q6_W_vdeal_VVR(_pe1, _pe0, -4); \
                    const HVX_Vector _vc = mt_v6x_sf_to_qf32(Q6_V_lo_W(_pep)); \
                    const HVX_Vector _vs = mt_v6x_sf_to_qf32(Q6_V_hi_W(_pep)); \
                    const HVX_VectorPair _dp = Q6_W_vdeal_VVR(_y1, _y0, -4); \
                    const HVX_Vector _qa = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(_dp), Q6_Vqf32_vmpy_VsfRsf(ne0, _invb)); \
                    const HVX_Vector _qb = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(_dp), Q6_Vqf32_vmpy_VsfRsf(no0, _invb)); \
                    const HVX_Vector _oe = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(_qa, _vc), Q6_Vqf32_vmpy_Vqf32Vqf32(_qb, _vs))); \
                    const HVX_Vector _oo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(_qa, _vs), Q6_Vqf32_vmpy_Vqf32Vqf32(_qb, _vc))); \
                    const HVX_VectorPair _sh = Q6_W_vshuff_VVR(_oo, _oe, -4); \
                    const HVX_Vector _oh = mt_v6x_f32pair_to_seq_f16(Q6_V_lo_W(_sh), Q6_V_hi_W(_sh)); \
                    if (dst_al) *(HVX_Vector *)(_dr + 0u) = _oh; \
                    else        mt_v6x_store_u(_dr + 0u, _oh); \
                } \
                { \
                    const HVX_Vector _pe2 = pe_al ? *(const HVX_Vector *)(_pe + 64u) : mt_v6x_load_u(_pe + 64u); \
                    const HVX_Vector _pe3 = pe_al ? *(const HVX_Vector *)(_pe + 96u) : mt_v6x_load_u(_pe + 96u); \
                    const HVX_VectorPair _pep = Q6_W_vdeal_VVR(_pe3, _pe2, -4); \
                    const HVX_Vector _vc = mt_v6x_sf_to_qf32(Q6_V_lo_W(_pep)); \
                    const HVX_Vector _vs = mt_v6x_sf_to_qf32(Q6_V_hi_W(_pep)); \
                    const HVX_VectorPair _dp = Q6_W_vdeal_VVR(_y3, _y2, -4); \
                    const HVX_Vector _qa = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(_dp), Q6_Vqf32_vmpy_VsfRsf(ne1, _invb)); \
                    const HVX_Vector _qb = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(_dp), Q6_Vqf32_vmpy_VsfRsf(no1, _invb)); \
                    const HVX_Vector _oe = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(_qa, _vc), Q6_Vqf32_vmpy_Vqf32Vqf32(_qb, _vs))); \
                    const HVX_Vector _oo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(_qa, _vs), Q6_Vqf32_vmpy_Vqf32Vqf32(_qb, _vc))); \
                    const HVX_VectorPair _sh = Q6_W_vshuff_VVR(_oo, _oe, -4); \
                    const HVX_Vector _oh = mt_v6x_f32pair_to_seq_f16(Q6_V_lo_W(_sh), Q6_V_hi_W(_sh)); \
                    if (dst_al) *(HVX_Vector *)(_dr + 64u) = _oh; \
                    else        mt_v6x_store_u(_dr + 64u, _oh); \
                } \
            } while (0)
            MT_QKV_QK_ROW(0u, a00, a10, a20, a30);
            if (nv > 1u) MT_QKV_QK_ROW(1u, a01, a11, a21, a31);
            if (nv > 2u) MT_QKV_QK_ROW(2u, a02, a12, a22, a32);
            if (nv > 3u) MT_QKV_QK_ROW(3u, a03, a13, a23, a33);
            #undef MT_QKV_QK_ROW
        }
    }
}

static __attribute__((noinline)) void mt_v6x_drain_ffn_bf16rot_2b(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step
) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t tile    = (uint32_t)j->tile0 + pos;
    const uint32_t mb      = tile * 64u;
    const uint32_t n0      = (uint32_t)j->n_tile0;
    const uint32_t bn      = (uint32_t)j->bn_cur;
    const uint32_t rb      = (uint32_t)j->ring_b;
    const uint8_t *vc0     = c->vc[rb][0] + (size_t)pos * bn * 4096u;
    const uint8_t *vc1     = c->vc[rb][1] + (size_t)pos * bn * 4096u;
    const bool     has_ws0 = (d->col_wsum0 != NULL);
    const bool     has_ws1 = (d->col_wsum1 != NULL);
    const bool     pb_hot  = c->protob_hot;
    const uint32_t hot_c0  = pb_hot ? (c->N - c->k_hot) : c->N;
    const bool     hot_al  = pb_hot && (((uintptr_t)d->hot_act_f32 & 127u) == 0u);
    uint16_t      *c_f16   = (uint16_t *)d->c_ptr;
    const bool     c_al    = (((uintptr_t)c_f16 & 127u) == 0u) && ((c->N & 63u) == 0u) && ((n0 & 1u) == 0u);
    const bool     fw2_al  = (d->inv_fold_w2 != NULL) && (((uintptr_t)d->inv_fold_w2 & 127u) == 0u);
    const uint32_t N       = c->N;

    for (uint32_t rg = rg_start; rg < rg_end; rg += rg_step) {
        const uint32_t rm0 = mb + rg * 4u;
        if (rm0 >= c->M) break;
        const uint32_t nv = MT_V6X_MIN(4u, c->M - rm0);
        HVX_Vector vmin0 = mt_v6x_vsplat_f32(mt_v6x_mm_min[rb][rm0 + 0u]);
        HVX_Vector vmax0 = mt_v6x_vsplat_f32(mt_v6x_mm_max[rb][rm0 + 0u]);
        HVX_Vector vmin1 = (nv > 1u) ? mt_v6x_vsplat_f32(mt_v6x_mm_min[rb][rm0 + 1u]) : mt_v6x_vsplat_f32(1e30f);
        HVX_Vector vmax1 = (nv > 1u) ? mt_v6x_vsplat_f32(mt_v6x_mm_max[rb][rm0 + 1u]) : mt_v6x_vsplat_f32(-1e30f);
        HVX_Vector vmin2 = (nv > 2u) ? mt_v6x_vsplat_f32(mt_v6x_mm_min[rb][rm0 + 2u]) : mt_v6x_vsplat_f32(1e30f);
        HVX_Vector vmax2 = (nv > 2u) ? mt_v6x_vsplat_f32(mt_v6x_mm_max[rb][rm0 + 2u]) : mt_v6x_vsplat_f32(-1e30f);
        HVX_Vector vmin3 = (nv > 3u) ? mt_v6x_vsplat_f32(mt_v6x_mm_min[rb][rm0 + 3u]) : mt_v6x_vsplat_f32(1e30f);
        HVX_Vector vmax3 = (nv > 3u) ? mt_v6x_vsplat_f32(mt_v6x_mm_max[rb][rm0 + 3u]) : mt_v6x_vsplat_f32(-1e30f);
        int32_t sa0 = 0, sa1 = 0, sa2 = 0, sa3 = 0;
        int32_t dz0 = 0, dz1 = 0, dz2 = 0, dz3 = 0;
        { const float s = mt_v6x_row_sa[rm0 + 0u]; sa0 = (int32_t)mt_v6x_f32_to_bits(s); dz0 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 0u])); }
        if (nv > 1u) { const float s = mt_v6x_row_sa[rm0 + 1u]; sa1 = (int32_t)mt_v6x_f32_to_bits(s); dz1 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 1u])); }
        if (nv > 2u) { const float s = mt_v6x_row_sa[rm0 + 2u]; sa2 = (int32_t)mt_v6x_f32_to_bits(s); dz2 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 2u])); }
        if (nv > 3u) { const float s = mt_v6x_row_sa[rm0 + 3u]; sa3 = (int32_t)mt_v6x_f32_to_bits(s); dz3 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 3u])); }

        for (uint32_t bj = 0u; bj < bn; bj += 2u) {
            const uint32_t nb0 = (n0 + bj) * 32u;
            const uint32_t nb1 = nb0 + 32u;
            const bool has_b   = (bj + 1u < bn) && (nb1 < N);
            const uint8_t *p1a = vc0 + (size_t)bj * 4096u;
            const uint8_t *p3a = vc1 + (size_t)bj * 4096u;

            HVX_Vector ya0, ya1, ya2, ya3;
            {
                const HVX_Vector sw1_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(c->col_sc_sh[0] + nb0));
                const HVX_Vector ws1    = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb0) : Q6_V_vzero();
                HVX_Vector u0, u1, u2, u3;
                mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(p1a + 0u))[rg], ((const HVX_Vector *)(p1a + 2048u))[rg],
                                       &u0, &u1, &u2, &u3);
                ya0 = Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32(u0, sw1_qf, ws1, sa0, dz0, has_ws0));
                ya1 = (nv > 1u) ? Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32(u1, sw1_qf, ws1, sa1, dz1, has_ws0)) : Q6_V_vzero();
                ya2 = (nv > 2u) ? Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32(u2, sw1_qf, ws1, sa2, dz2, has_ws0)) : Q6_V_vzero();
                ya3 = (nv > 3u) ? Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32(u3, sw1_qf, ws1, sa3, dz3, has_ws0)) : Q6_V_vzero();
                mt_v6x_silu_sf_to_qf32_x2(&ya0, &ya1);
                if (nv > 2u) mt_v6x_silu_sf_to_qf32_x2(&ya2, &ya3);

                const HVX_Vector sw3_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(c->col_sc_sh[1] + nb0));
                const HVX_Vector ws3    = has_ws1 ? *(const HVX_Vector *)(c->col_ws_sc[1] + nb0) : Q6_V_vzero();
                mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(p3a + 0u))[rg], ((const HVX_Vector *)(p3a + 2048u))[rg],
                                       &u0, &u1, &u2, &u3);
                ya0 = Q6_Vqf32_vmpy_Vqf32Vqf32(ya0, mt_v6x_dequant_2b_qf32(u0, sw3_qf, ws3, sa0, dz0, has_ws1));
                ya1 = (nv > 1u) ? Q6_Vqf32_vmpy_Vqf32Vqf32(ya1, mt_v6x_dequant_2b_qf32(u1, sw3_qf, ws3, sa1, dz1, has_ws1)) : Q6_V_vzero();
                ya2 = (nv > 2u) ? Q6_Vqf32_vmpy_Vqf32Vqf32(ya2, mt_v6x_dequant_2b_qf32(u2, sw3_qf, ws3, sa2, dz2, has_ws1)) : Q6_V_vzero();
                ya3 = (nv > 3u) ? Q6_Vqf32_vmpy_Vqf32Vqf32(ya3, mt_v6x_dequant_2b_qf32(u3, sw3_qf, ws3, sa3, dz3, has_ws1)) : Q6_V_vzero();
            }
            if (pb_hot && nb0 >= hot_c0) {
                const uint32_t h_off = nb0 - hot_c0;
                const HVX_Vector vz  = Q6_V_vzero();
                #define MT_FFN_HOT_A(q, yv, vn, vx) do { \
                    const HVX_Vector _yf = Q6_Vsf_equals_Vqf32(yv); \
                    float *_hd = d->hot_act_f32 + (size_t)(rm0 + (q)) * c->k_hot + h_off; \
                    if (hot_al) *(HVX_Vector *)_hd = _yf; else mt_v6x_store_u(_hd, _yf); \
                    (yv) = vz; (vn) = Q6_Vsf_vmin_VsfVsf((vn), vz); (vx) = Q6_Vsf_vmax_VsfVsf((vx), vz); \
                } while (0)
                MT_FFN_HOT_A(0u, ya0, vmin0, vmax0);
                if (nv > 1u) MT_FFN_HOT_A(1u, ya1, vmin1, vmax1); else ya1 = vz;
                if (nv > 2u) MT_FFN_HOT_A(2u, ya2, vmin2, vmax2); else ya2 = vz;
                if (nv > 3u) MT_FFN_HOT_A(3u, ya3, vmin3, vmax3); else ya3 = vz;
                #undef MT_FFN_HOT_A
            } else {
                if (d->inv_fold_w2) {
                    const HVX_Vector vf0_qf = mt_v6x_sf_to_qf32(
                        fw2_al ? *(const HVX_Vector *)(d->inv_fold_w2 + nb0) : mt_v6x_load_u(d->inv_fold_w2 + nb0));
                    ya0 = Q6_Vqf32_vmpy_Vqf32Vqf32(ya0, vf0_qf);
                    ya1 = Q6_Vqf32_vmpy_Vqf32Vqf32(ya1, vf0_qf);
                    ya2 = Q6_Vqf32_vmpy_Vqf32Vqf32(ya2, vf0_qf);
                    ya3 = Q6_Vqf32_vmpy_Vqf32Vqf32(ya3, vf0_qf);
                }
                mt_v6x_fwht32_qf32_to_sf_x4(&ya0, &ya1, &ya2, &ya3);
                vmin0 = Q6_Vsf_vmin_VsfVsf(vmin0, ya0); vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, ya0);
                vmin1 = Q6_Vsf_vmin_VsfVsf(vmin1, ya1); vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, ya1);
                vmin2 = Q6_Vsf_vmin_VsfVsf(vmin2, ya2); vmax2 = Q6_Vsf_vmax_VsfVsf(vmax2, ya2);
                vmin3 = Q6_Vsf_vmin_VsfVsf(vmin3, ya3); vmax3 = Q6_Vsf_vmax_VsfVsf(vmax3, ya3);
            }

            if (has_b) {
                const uint8_t *p1b = p1a + 4096u, *p3b = p3a + 4096u;
                HVX_Vector yb0, yb1, yb2, yb3;
                {
                    const HVX_Vector sw1_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(c->col_sc_sh[0] + nb1));
                    const HVX_Vector ws1    = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb1) : Q6_V_vzero();
                    HVX_Vector u0, u1, u2, u3;
                    mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(p1b + 0u))[rg], ((const HVX_Vector *)(p1b + 2048u))[rg],
                                           &u0, &u1, &u2, &u3);
                    yb0 = Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32(u0, sw1_qf, ws1, sa0, dz0, has_ws0));
                    yb1 = (nv > 1u) ? Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32(u1, sw1_qf, ws1, sa1, dz1, has_ws0)) : Q6_V_vzero();
                    yb2 = (nv > 2u) ? Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32(u2, sw1_qf, ws1, sa2, dz2, has_ws0)) : Q6_V_vzero();
                    yb3 = (nv > 3u) ? Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32(u3, sw1_qf, ws1, sa3, dz3, has_ws0)) : Q6_V_vzero();
                    mt_v6x_silu_sf_to_qf32_x2(&yb0, &yb1);
                    if (nv > 2u) mt_v6x_silu_sf_to_qf32_x2(&yb2, &yb3);

                    const HVX_Vector sw3_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(c->col_sc_sh[1] + nb1));
                    const HVX_Vector ws3    = has_ws1 ? *(const HVX_Vector *)(c->col_ws_sc[1] + nb1) : Q6_V_vzero();
                    mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(p3b + 0u))[rg], ((const HVX_Vector *)(p3b + 2048u))[rg],
                                           &u0, &u1, &u2, &u3);
                    yb0 = Q6_Vqf32_vmpy_Vqf32Vqf32(yb0, mt_v6x_dequant_2b_qf32(u0, sw3_qf, ws3, sa0, dz0, has_ws1));
                    yb1 = (nv > 1u) ? Q6_Vqf32_vmpy_Vqf32Vqf32(yb1, mt_v6x_dequant_2b_qf32(u1, sw3_qf, ws3, sa1, dz1, has_ws1)) : Q6_V_vzero();
                    yb2 = (nv > 2u) ? Q6_Vqf32_vmpy_Vqf32Vqf32(yb2, mt_v6x_dequant_2b_qf32(u2, sw3_qf, ws3, sa2, dz2, has_ws1)) : Q6_V_vzero();
                    yb3 = (nv > 3u) ? Q6_Vqf32_vmpy_Vqf32Vqf32(yb3, mt_v6x_dequant_2b_qf32(u3, sw3_qf, ws3, sa3, dz3, has_ws1)) : Q6_V_vzero();
                }
                if (pb_hot && nb1 >= hot_c0) {
                    const uint32_t h_off = nb1 - hot_c0;
                    const HVX_Vector vz  = Q6_V_vzero();
                    #define MT_FFN_HOT_B(q, yav, ybv, vn, vx) do { \
                        const HVX_Vector _yf = Q6_Vsf_equals_Vqf32(ybv); \
                        float *_hd = d->hot_act_f32 + (size_t)(rm0 + (q)) * c->k_hot + h_off; \
                        if (hot_al) *(HVX_Vector *)_hd = _yf; else mt_v6x_store_u(_hd, _yf); \
                        (vn) = Q6_Vsf_vmin_VsfVsf((vn), vz); (vx) = Q6_Vsf_vmax_VsfVsf((vx), vz); \
                        const HVX_Vector _ob = mt_v6x_f32pair_to_seq_bf16_rne((yav), vz); \
                        uint16_t *_dp = c_f16 + (size_t)(rm0 + (q)) * N + nb0; \
                        if (c_al) *(HVX_Vector *)_dp = _ob; else mt_v6x_store_u(_dp, _ob); \
                    } while (0)
                    MT_FFN_HOT_B(0u, ya0, yb0, vmin0, vmax0);
                    if (nv > 1u) MT_FFN_HOT_B(1u, ya1, yb1, vmin1, vmax1);
                    if (nv > 2u) MT_FFN_HOT_B(2u, ya2, yb2, vmin2, vmax2);
                    if (nv > 3u) MT_FFN_HOT_B(3u, ya3, yb3, vmin3, vmax3);
                    #undef MT_FFN_HOT_B
                } else {
                    if (d->inv_fold_w2) {
                        const HVX_Vector vf1_qf = mt_v6x_sf_to_qf32(
                            fw2_al ? *(const HVX_Vector *)(d->inv_fold_w2 + nb1) : mt_v6x_load_u(d->inv_fold_w2 + nb1));
                        yb0 = Q6_Vqf32_vmpy_Vqf32Vqf32(yb0, vf1_qf);
                        yb1 = Q6_Vqf32_vmpy_Vqf32Vqf32(yb1, vf1_qf);
                        yb2 = Q6_Vqf32_vmpy_Vqf32Vqf32(yb2, vf1_qf);
                        yb3 = Q6_Vqf32_vmpy_Vqf32Vqf32(yb3, vf1_qf);
                    }
                    mt_v6x_fwht32_qf32_to_sf_x4(&yb0, &yb1, &yb2, &yb3);
                    vmin0 = Q6_Vsf_vmin_VsfVsf(vmin0, yb0); vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, yb0);
                    vmin1 = Q6_Vsf_vmin_VsfVsf(vmin1, yb1); vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, yb1);
                    vmin2 = Q6_Vsf_vmin_VsfVsf(vmin2, yb2); vmax2 = Q6_Vsf_vmax_VsfVsf(vmax2, yb2);
                    vmin3 = Q6_Vsf_vmin_VsfVsf(vmin3, yb3); vmax3 = Q6_Vsf_vmax_VsfVsf(vmax3, yb3);
                    #define MT_FFN_STORE(q, yav, ybv) do { \
                        const HVX_Vector _ob = mt_v6x_f32pair_to_seq_bf16_rne((yav), (ybv)); \
                        uint16_t *_dp = c_f16 + (size_t)(rm0 + (q)) * N + nb0; \
                        if (c_al) *(HVX_Vector *)_dp = _ob; else mt_v6x_store_u(_dp, _ob); \
                    } while (0)
                    MT_FFN_STORE(0u, ya0, yb0);
                    if (nv > 1u) MT_FFN_STORE(1u, ya1, yb1);
                    if (nv > 2u) MT_FFN_STORE(2u, ya2, yb2);
                    if (nv > 3u) MT_FFN_STORE(3u, ya3, yb3);
                    #undef MT_FFN_STORE
                }
            } else {
                mt_v6x_store64_noplt(c_f16 + (size_t)(rm0 + 0u) * N + nb0, mt_v6x_f32pair_to_seq_bf16_rne(ya0, Q6_V_vzero()));
                if (nv > 1u) mt_v6x_store64_noplt(c_f16 + (size_t)(rm0 + 1u) * N + nb0, mt_v6x_f32pair_to_seq_bf16_rne(ya1, Q6_V_vzero()));
                if (nv > 2u) mt_v6x_store64_noplt(c_f16 + (size_t)(rm0 + 2u) * N + nb0, mt_v6x_f32pair_to_seq_bf16_rne(ya2, Q6_V_vzero()));
                if (nv > 3u) mt_v6x_store64_noplt(c_f16 + (size_t)(rm0 + 3u) * N + nb0, mt_v6x_f32pair_to_seq_bf16_rne(ya3, Q6_V_vzero()));
            }
        }
        {
            float mn0, mn1, mn2, mn3, mx0, mx1, mx2, mx3;
            mt_v6x_hmin4_f32(vmin0, vmin1, vmin2, vmin3, &mn0, &mn1, &mn2, &mn3);
            mt_v6x_hmax4_f32(vmax0, vmax1, vmax2, vmax3, &mx0, &mx1, &mx2, &mx3);
            mt_v6x_mm_min[rb][rm0 + 0u] = mn0; mt_v6x_mm_max[rb][rm0 + 0u] = mx0;
            if (nv > 1u) { mt_v6x_mm_min[rb][rm0 + 1u] = mn1; mt_v6x_mm_max[rb][rm0 + 1u] = mx1; }
            if (nv > 2u) { mt_v6x_mm_min[rb][rm0 + 2u] = mn2; mt_v6x_mm_max[rb][rm0 + 2u] = mx2; }
            if (nv > 3u) { mt_v6x_mm_min[rb][rm0 + 3u] = mn3; mt_v6x_mm_max[rb][rm0 + 3u] = mx3; }
        }
    }
}

static __attribute__((noinline)) void mt_v6x_drain_postnorm_std_2b(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step
) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t tile    = (uint32_t)j->tile0 + pos;
    const uint32_t mb      = tile * 64u;
    const uint32_t n0      = (uint32_t)j->n_tile0;
    const uint32_t bn      = (uint32_t)j->bn_cur;
    const uint32_t rb      = (uint32_t)j->ring_b;
    const bool is_paired   = ((j->flags & MT_V6X_JOB_PAIRED_HOLD) != 0u);
    const uint32_t hmx_bn  = is_paired ? 1u : bn;
    const uint8_t *vc0     = c->vc[rb][0] + (size_t)pos * hmx_bn * 4096u;
    const bool     has_ws0 = (d->col_wsum0 != NULL);
    uint16_t *y_stage_tile = mt_v6x_ystage_tile_ptr(c, tile);
    const bool     yst_al  = (((uintptr_t)y_stage_tile & 127u) == 0u) && ((c->N & 63u) == 0u) && ((n0 & 1u) == 0u);
    const uint32_t N       = c->N;

    for (uint32_t rg = rg_start; rg < rg_end; rg += rg_step) {
        const uint32_t rm0 = mb + rg * 4u;
        if (rm0 >= c->M) break;
        const uint32_t nv = MT_V6X_MIN(4u, c->M - rm0);
        const HVX_Vector vz = Q6_V_vzero();
        HVX_VectorPair sq0 = Q6_W_vcombine_VV(vz, vz), sq1 = Q6_W_vcombine_VV(vz, vz);
        HVX_VectorPair sq2 = Q6_W_vcombine_VV(vz, vz), sq3 = Q6_W_vcombine_VV(vz, vz);
        int32_t sa0 = 0, sa1 = 0, sa2 = 0, sa3 = 0;
        int32_t dz0 = 0, dz1 = 0, dz2 = 0, dz3 = 0;
        { const float s = mt_v6x_row_sa[rm0 + 0u]; sa0 = (int32_t)mt_v6x_f32_to_bits(s); dz0 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 0u])); }
        if (nv > 1u) { const float s = mt_v6x_row_sa[rm0 + 1u]; sa1 = (int32_t)mt_v6x_f32_to_bits(s); dz1 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 1u])); }
        if (nv > 2u) { const float s = mt_v6x_row_sa[rm0 + 2u]; sa2 = (int32_t)mt_v6x_f32_to_bits(s); dz2 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 2u])); }
        if (nv > 3u) { const float s = mt_v6x_row_sa[rm0 + 3u]; sa3 = (int32_t)mt_v6x_f32_to_bits(s); dz3 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 3u])); }
        uint16_t *yst_rg = y_stage_tile + (size_t)(rg * 4u) * N;

        for (uint32_t bj = 0u; bj < bn; bj += 2u) {
            const uint32_t nb0 = (n0 + bj) * 32u;
            const uint32_t nb1 = nb0 + 32u;
            const bool has_b   = (bj + 1u < bn) && (nb1 < N);
            const uint8_t *ca  = is_paired
                ? (c->vc_hold[j->hold_b] + (size_t)(tile - (uint32_t)j->w_base) * 8192u)
                : (vc0 + (size_t)bj * 4096u);
            const HVX_Vector swa_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(c->col_sc_sh[0] + nb0));
            const HVX_Vector wsa    = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb0) : Q6_V_vzero();
            HVX_Vector ra0, ra1, ra2, ra3;
            mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(ca + 0u))[rg], ((const HVX_Vector *)(ca + 2048u))[rg],
                                   &ra0, &ra1, &ra2, &ra3);
            if (has_b) {
                const uint8_t *cb = is_paired ? vc0 : (ca + 4096u);
                const HVX_Vector swb_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(c->col_sc_sh[0] + nb1));
                const HVX_Vector wsb    = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb1) : Q6_V_vzero();
                HVX_Vector rb0, rb1, rb2, rb3;
                mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(cb + 0u))[rg], ((const HVX_Vector *)(cb + 2048u))[rg],
                                       &rb0, &rb1, &rb2, &rb3);
                #define MT_PN_STD_ROW(q, rav, rbv, sab, dzb, sqp) do { \
                    const HVX_Vector _ya = Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32((rav), swa_qf, wsa, (sab), (dzb), has_ws0)); \
                    const HVX_Vector _yb = Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32((rbv), swb_qf, wsb, (sab), (dzb), has_ws0)); \
                    const HVX_Vector _ob = mt_v6x_f32pair_to_seq_bf16_rne(_ya, _yb); \
                    (sqp) = Q6_Wsf_vmpyacc_WsfVbfVbf((sqp), _ob, _ob); \
                    uint16_t *_dy = yst_rg + (size_t)(q) * N + nb0; \
                    if (yst_al) *(HVX_Vector *)_dy = _ob; \
                    else        mt_v6x_store_u(_dy, _ob); \
                } while (0)
                MT_PN_STD_ROW(0u, ra0, rb0, sa0, dz0, sq0);
                if (nv > 1u) MT_PN_STD_ROW(1u, ra1, rb1, sa1, dz1, sq1);
                if (nv > 2u) MT_PN_STD_ROW(2u, ra2, rb2, sa2, dz2, sq2);
                if (nv > 3u) MT_PN_STD_ROW(3u, ra3, rb3, sa3, dz3, sq3);
                #undef MT_PN_STD_ROW
            } else {
                #define MT_PN_STD_ODD(q, rav, sab, dzb, sqp) do { \
                    const HVX_Vector _ya = Q6_Vsf_equals_Vqf32(mt_v6x_dequant_2b_qf32((rav), swa_qf, wsa, (sab), (dzb), has_ws0)); \
                    const HVX_Vector _ob = mt_v6x_f32pair_to_seq_bf16_rne(_ya, Q6_V_vzero()); \
                    (sqp) = Q6_Wsf_vmpyacc_WsfVbfVbf((sqp), _ob, _ob); \
                    mt_v6x_store64_noplt(yst_rg + (size_t)(q) * N + nb0, _ob); \
                } while (0)
                MT_PN_STD_ODD(0u, ra0, sa0, dz0, sq0);
                if (nv > 1u) MT_PN_STD_ODD(1u, ra1, sa1, dz1, sq1);
                if (nv > 2u) MT_PN_STD_ODD(2u, ra2, sa2, dz2, sq2);
                if (nv > 3u) MT_PN_STD_ODD(3u, ra3, sa3, dz3, sq3);
                #undef MT_PN_STD_ODD
            }
        }
        {
            float s0, s1, s2, s3;
            mt_v6x_hsum4_sf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq0), Q6_V_hi_W(sq0)),
                            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq1), Q6_V_hi_W(sq1)),
                            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq2), Q6_V_hi_W(sq2)),
                            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq3), Q6_V_hi_W(sq3)),
                            &s0, &s1, &s2, &s3);
            mt_v6x_row_sq_s[rb][rm0 + 0u] += s0;
            if (nv > 1u) mt_v6x_row_sq_s[rb][rm0 + 1u] += s1;
            if (nv > 2u) mt_v6x_row_sq_s[rb][rm0 + 2u] += s2;
            if (nv > 3u) mt_v6x_row_sq_s[rb][rm0 + 3u] += s3;
        }
    }
}

static __attribute__((noinline)) void mt_v6x_drain_postnorm_pb_2b(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step
) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t tile    = (uint32_t)j->tile0 + pos;
    const uint32_t mb      = tile * 64u;
    const uint32_t n0      = (uint32_t)j->n_tile0;
    const uint32_t bn      = (uint32_t)j->bn_cur;
    const uint32_t rb      = (uint32_t)j->ring_b;
    const bool is_paired   = ((j->flags & MT_V6X_JOB_PAIRED_HOLD) != 0u);
    const uint32_t hmx_bn  = is_paired ? 1u : bn;
    const uint8_t *vc0     = c->vc[rb][0] + (size_t)pos * hmx_bn * 4096u;
    const bool     has_ws0 = (d->col_wsum0 != NULL);
    uint16_t *y_stage_tile = mt_v6x_ystage_tile_ptr(c, tile);
    const bool     yst_al  = (((uintptr_t)y_stage_tile & 127u) == 0u) && ((c->N & 63u) == 0u) && ((n0 & 1u) == 0u);
    const bool     hot_w   = ((j->flags & MT_V6X_JOB_HOT_WAVE) != 0u);
    const uint32_t h_idx   = hot_w ? (tile - (uint32_t)j->w_base) : pos;
    const uint8_t *vch_p   = c->vc_hot[j->hot_b];
    const uint32_t N       = c->N;

    for (uint32_t rg = rg_start; rg < rg_end; rg += rg_step) {
        const uint32_t rm0 = mb + rg * 4u;
        if (rm0 >= c->M) break;
        const uint32_t nv = MT_V6X_MIN(4u, c->M - rm0);
        const HVX_Vector vz = Q6_V_vzero();
        HVX_VectorPair sq0 = Q6_W_vcombine_VV(vz, vz), sq1 = Q6_W_vcombine_VV(vz, vz);
        HVX_VectorPair sq2 = Q6_W_vcombine_VV(vz, vz), sq3 = Q6_W_vcombine_VV(vz, vz);
        int32_t sa0 = 0, sa1 = 0, sa2 = 0, sa3 = 0;
        int32_t dz0 = 0, dz1 = 0, dz2 = 0, dz3 = 0;
        int32_t hs0 = 0, hs1 = 0, hs2 = 0, hs3 = 0;
        { const float s = mt_v6x_row_sa[rm0 + 0u]; sa0 = (int32_t)mt_v6x_f32_to_bits(s); dz0 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 0u])); hs0 = (int32_t)mt_v6x_f32_to_bits(mt_v6x_hot_row_sc[rm0 + 0u]); }
        if (nv > 1u) { const float s = mt_v6x_row_sa[rm0 + 1u]; sa1 = (int32_t)mt_v6x_f32_to_bits(s); dz1 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 1u])); hs1 = (int32_t)mt_v6x_f32_to_bits(mt_v6x_hot_row_sc[rm0 + 1u]); }
        if (nv > 2u) { const float s = mt_v6x_row_sa[rm0 + 2u]; sa2 = (int32_t)mt_v6x_f32_to_bits(s); dz2 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 2u])); hs2 = (int32_t)mt_v6x_f32_to_bits(mt_v6x_hot_row_sc[rm0 + 2u]); }
        if (nv > 3u) { const float s = mt_v6x_row_sa[rm0 + 3u]; sa3 = (int32_t)mt_v6x_f32_to_bits(s); dz3 = (int32_t)mt_v6x_f32_to_bits(s * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + 3u])); hs3 = (int32_t)mt_v6x_f32_to_bits(mt_v6x_hot_row_sc[rm0 + 3u]); }
        uint16_t *yst_rg = y_stage_tile + (size_t)(rg * 4u) * N;
        const uint32_t fbi = (rg < 8u) ? (h_idx * 2u) : (h_idx * 2u + 1u);
        const uint32_t fr0 = (rg & 7u) * 2u;

        for (uint32_t bj = 0u; bj < bn; bj += 2u) {
            const uint32_t nb0 = (n0 + bj) * 32u;
            const uint32_t nb1 = nb0 + 32u;
            const bool has_b   = (bj + 1u < bn) && (nb1 < N);
            const uint8_t *ca  = is_paired
                ? (c->vc_hold[j->hold_b] + (size_t)(tile - (uint32_t)j->w_base) * 8192u)
                : (vc0 + (size_t)bj * 4096u);
            const HVX_Vector swa_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(c->col_sc_sh[0] + nb0));
            const HVX_Vector wsa    = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb0) : Q6_V_vzero();
            const HVX_Vector *hta   = (const HVX_Vector *)(vch_p + ((size_t)fbi * bn + bj) * 2048u);
            HVX_Vector ra0, ra1, ra2, ra3;
            mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(ca + 0u))[rg], ((const HVX_Vector *)(ca + 2048u))[rg],
                                   &ra0, &ra1, &ra2, &ra3);
            if (has_b) {
                const uint8_t *cb = is_paired ? vc0 : (ca + 4096u);
                const HVX_Vector swb_qf = mt_v6x_sf_to_qf32(*(const HVX_Vector *)(c->col_sc_sh[0] + nb1));
                const HVX_Vector wsb    = has_ws0 ? *(const HVX_Vector *)(c->col_ws_sc[0] + nb1) : Q6_V_vzero();
                const HVX_Vector *htb   = (const HVX_Vector *)(vch_p + ((size_t)fbi * bn + bj + 1u) * 2048u);
                HVX_Vector rb0, rb1, rb2, rb3;
                mt_v6x_unpack_2bank_rg(((const HVX_Vector *)(cb + 0u))[rg], ((const HVX_Vector *)(cb + 2048u))[rg],
                                       &rb0, &rb1, &rb2, &rb3);
                #define MT_PN_PB_ROW(q, rav, rbv, hav, hbv, sab, dzb, hsb, sqp) do { \
                    const HVX_Vector _ya = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32( \
                        mt_v6x_dequant_2b_qf32((rav), swa_qf, wsa, (sab), (dzb), has_ws0), \
                        Q6_Vqf32_vmpy_VsfRsf((hav), (hsb)))); \
                    const HVX_Vector _yb = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32( \
                        mt_v6x_dequant_2b_qf32((rbv), swb_qf, wsb, (sab), (dzb), has_ws0), \
                        Q6_Vqf32_vmpy_VsfRsf((hbv), (hsb)))); \
                    const HVX_Vector _ob = mt_v6x_f32pair_to_seq_bf16_rne(_ya, _yb); \
                    (sqp) = Q6_Wsf_vmpyacc_WsfVbfVbf((sqp), _ob, _ob); \
                    uint16_t *_dy = yst_rg + (size_t)(q) * N + nb0; \
                    if (yst_al) *(HVX_Vector *)_dy = _ob; \
                    else        mt_v6x_store_u(_dy, _ob); \
                } while (0)
                {
                    const HVX_VectorPair ha = mt_v6x_hmx_f16_to_f32pair(hta[fr0]);
                    const HVX_VectorPair hb = mt_v6x_hmx_f16_to_f32pair(htb[fr0]);
                    MT_PN_PB_ROW(0u, ra0, rb0, Q6_V_lo_W(ha), Q6_V_lo_W(hb), sa0, dz0, hs0, sq0);
                    if (nv > 1u) MT_PN_PB_ROW(1u, ra1, rb1, Q6_V_hi_W(ha), Q6_V_hi_W(hb), sa1, dz1, hs1, sq1);
                }
                if (nv > 2u) {
                    const HVX_VectorPair ha = mt_v6x_hmx_f16_to_f32pair(hta[fr0 + 1u]);
                    const HVX_VectorPair hb = mt_v6x_hmx_f16_to_f32pair(htb[fr0 + 1u]);
                    MT_PN_PB_ROW(2u, ra2, rb2, Q6_V_lo_W(ha), Q6_V_lo_W(hb), sa2, dz2, hs2, sq2);
                    if (nv > 3u) MT_PN_PB_ROW(3u, ra3, rb3, Q6_V_hi_W(ha), Q6_V_hi_W(hb), sa3, dz3, hs3, sq3);
                }
                #undef MT_PN_PB_ROW
            } else {
                #define MT_PN_PB_ODD(q, rav, hav, sab, dzb, hsb, sqp) do { \
                    const HVX_Vector _ya = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32( \
                        mt_v6x_dequant_2b_qf32((rav), swa_qf, wsa, (sab), (dzb), has_ws0), \
                        Q6_Vqf32_vmpy_VsfRsf((hav), (hsb)))); \
                    const HVX_Vector _ob = mt_v6x_f32pair_to_seq_bf16_rne(_ya, Q6_V_vzero()); \
                    (sqp) = Q6_Wsf_vmpyacc_WsfVbfVbf((sqp), _ob, _ob); \
                    mt_v6x_store64_noplt(yst_rg + (size_t)(q) * N + nb0, _ob); \
                } while (0)
                {
                    const HVX_VectorPair ha = mt_v6x_hmx_f16_to_f32pair(hta[fr0]);
                    MT_PN_PB_ODD(0u, ra0, Q6_V_lo_W(ha), sa0, dz0, hs0, sq0);
                    if (nv > 1u) MT_PN_PB_ODD(1u, ra1, Q6_V_hi_W(ha), sa1, dz1, hs1, sq1);
                }
                if (nv > 2u) {
                    const HVX_VectorPair ha = mt_v6x_hmx_f16_to_f32pair(hta[fr0 + 1u]);
                    MT_PN_PB_ODD(2u, ra2, Q6_V_lo_W(ha), sa2, dz2, hs2, sq2);
                    if (nv > 3u) MT_PN_PB_ODD(3u, ra3, Q6_V_hi_W(ha), sa3, dz3, hs3, sq3);
                }
                #undef MT_PN_PB_ODD
            }
        }
        {
            float s0, s1, s2, s3;
            mt_v6x_hsum4_sf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq0), Q6_V_hi_W(sq0)),
                            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq1), Q6_V_hi_W(sq1)),
                            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq2), Q6_V_hi_W(sq2)),
                            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq3), Q6_V_hi_W(sq3)),
                            &s0, &s1, &s2, &s3);
            mt_v6x_row_sq_s[rb][rm0 + 0u] += s0;
            if (nv > 1u) mt_v6x_row_sq_s[rb][rm0 + 1u] += s1;
            if (nv > 2u) mt_v6x_row_sq_s[rb][rm0 + 2u] += s2;
            if (nv > 3u) mt_v6x_row_sq_s[rb][rm0 + 3u] += s3;
        }
    }
}

static __attribute__((noinline)) void mt_v6x_drain_ffn_2b(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step
) {
    mt_v6x_drain_ffn_impl(c, j, pos, rg_start, rg_end, rg_step, false);
}

static __attribute__((noinline)) void mt_v6x_drain_lin_2b(
    const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
    uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step
) {
    mt_v6x_drain_lin_impl(c, j, pos, rg_start, rg_end, rg_step, false);
}

#include "hf_v6x_ffn_drain16.h"

static void mt_v6x_drain_vc_tile(const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
                                 uint32_t pos, uint32_t rg_start, uint32_t rg_end, uint32_t rg_step) {
    const mt_v6x_epilogue_t em = c->d->epi_mode;
    if ((j->flags & MT_V6X_JOB_IS_4BANK) == 0u) {
        if (em == MT_V6X_EPI_POSTNORM_RES_F16) {
            if (!c->protob_hot) mt_v6x_drain_postnorm_std_2b(c, j, pos, rg_start, rg_end, rg_step);
            else                mt_v6x_drain_postnorm_pb_2b(c, j, pos, rg_start, rg_end, rg_step);
        } else if (em == MT_V6X_EPI_FFN_SWIGLU_BF16ROT) {
            mt_v6x_drain_ffn_bf16rot_2b(c, j, pos, rg_start, rg_end, rg_step);
        } else if (em == MT_V6X_EPI_QKV_NORM_ROPE_F16) {
            mt_v6x_drain_qkv_2b(c, j, pos, rg_start, rg_end, rg_step);
        } else if (em == MT_V6X_EPI_FFN_SWIGLU_F16) {
            mt_v6x_drain_ffn_2b(c, j, pos, rg_start, rg_end, rg_step);
        } else {
            mt_v6x_drain_lin_2b(c, j, pos, rg_start, rg_end, rg_step);
        }
        return;
    }
    if (em == MT_V6X_EPI_QKV_NORM_ROPE_F16) {
        mt_v6x_drain_qkv_4b(c, j, pos, rg_start, rg_end, rg_step);
    } else if (em == MT_V6X_EPI_FFN_SWIGLU_BF16ROT || em == MT_V6X_EPI_FFN_SWIGLU_F16) {
        mt_v6x_drain_ffn_4b(c, j, pos, rg_start, rg_end, rg_step);
    } else {
        mt_v6x_drain_lin_4b(c, j, pos, rg_start, rg_end, rg_step);
    }
}

static __attribute__((noinline)) void mt_v6x_unpack_nf4_inplace_hvx(
    uint8_t *vb_base, uint32_t n_tiles, HVX_Vector v_lut
) {
    if (n_tiles == 0u) return;
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const size_t n_pvecs = (size_t)n_tiles * 4u;
    const HVX_Vector *p_in  = (const HVX_Vector *)(vb_base + n_pvecs * 128u);
    HVX_Vector       *w_out = (HVX_Vector *)vb_base;

    size_t i = 0u;
    for (; i + 3u < n_pvecs; i += 2u) {
        const HVX_Vector vp0 = p_in[i + 0u];
        const HVX_Vector vp1 = p_in[i + 1u];
        const HVX_Vector l0  = Q6_V_vand_VV(vp0, v_m0f);
        const HVX_Vector h0  = Q6_Vub_vlsr_VubR(vp0, 4);
        const HVX_Vector l1  = Q6_V_vand_VV(vp1, v_m0f);
        const HVX_Vector h1  = Q6_Vub_vlsr_VubR(vp1, 4);
        w_out[2u * i + 0u] = Q6_Vb_vlut32_VbVbI(l0, v_lut, 0);
        w_out[2u * i + 1u] = Q6_Vb_vlut32_VbVbI(h0, v_lut, 0);
        w_out[2u * i + 2u] = Q6_Vb_vlut32_VbVbI(l1, v_lut, 0);
        w_out[2u * i + 3u] = Q6_Vb_vlut32_VbVbI(h1, v_lut, 0);
    }

    const size_t rem = n_pvecs - i;
    HVX_Vector tail_vp[4];
    for (size_t t = 0u; t < rem; ++t) {
        tail_vp[t] = p_in[i + t];
    }
    for (size_t t = 0u; t < rem; ++t) {
        const HVX_Vector vp = tail_vp[t];
        const HVX_Vector lo = Q6_V_vand_VV(vp, v_m0f);
        const HVX_Vector hi = Q6_Vub_vlsr_VubR(vp, 4);
        w_out[2u * (i + t) + 0u] = Q6_Vb_vlut32_VbVbI(lo, v_lut, 0);
        w_out[2u * (i + t) + 1u] = Q6_Vb_vlut32_VbVbI(hi, v_lut, 0);
    }
}

static inline uint32_t mt_v6x_nf4_group_count(uint32_t bn_cur, uint32_t nw) {
    if (bn_cur <= 1u) return 1u;
    const uint32_t cap = (nw >= 2u) ? 4u : 8u;
    return (bn_cur <= cap) ? bn_cur : cap;
}

static inline void mt_v6x_lut_kick(mt_v6x_ctx_t *c, uint32_t bn_cur, uint32_t bbuf, uint32_t *p_lut_seq) {
    const uint32_t seq    = *p_lut_seq;
    const uint32_t g_cnt  = mt_v6x_nf4_group_count(bn_cur, c->nw);
    const uint32_t g_base = mt_v6x_udiv32(bn_cur, g_cnt);
    const uint32_t g_rem  = bn_cur - g_base * g_cnt;
    mt_v6x_lut_job_t *lq  = &c->lut_jobs[seq & MT_V6X_LUT_RING_MASK];

    atomic_store_explicit(&lq->state, 0xFFFFFFFFu, memory_order_release);
    lq->bn_cur = (uint16_t)bn_cur;
    lq->g_base = (uint16_t)g_base;
    lq->g_rem  = (uint16_t)g_rem;
    lq->bbuf   = (uint8_t)bbuf;
    lq->g_cnt  = (uint8_t)g_cnt;
    lq->total  = (uint8_t)(c->nw * g_cnt);
    atomic_store_explicit(&lq->done,  0u, memory_order_relaxed);
    atomic_store_explicit(&lq->state, (seq << MT_V6X_ABSSUM_UNIT_BITS), memory_order_release);
    atomic_store_explicit(&c->lut_pub, seq + 1u, memory_order_release);
    *p_lut_seq = seq + 1u;
}

static inline void mt_v6x_lut_wait(mt_v6x_ctx_t *c, uint32_t seq) {
    mt_v6x_lut_job_t *lq = &c->lut_jobs[seq & MT_V6X_LUT_RING_MASK];
    const uint32_t tot = (uint32_t)lq->total;
    while (atomic_load_explicit(&lq->done, memory_order_acquire) < tot) {
        asm volatile("pause(#16)\n" ::: "memory");
    }
    mt_v6x_syncht();
    atomic_store_explicit(&c->lut_done_seq, seq + 1u, memory_order_release);
}

static inline void mt_v6x_abssum_kick(mt_v6x_ctx_t *c, uint32_t ch, uint32_t bn_cur,
                                      uint32_t bbuf, bool copy_only, uint32_t *p_as_seq) {
    const uint32_t seq = *p_as_seq;
    mt_v6x_abssum_job_t *aj = &c->abssum_jobs[seq & MT_V6X_ABSSUM_RING_MASK];

    atomic_store_explicit(&aj->state, 0xFFFFFFFFu, memory_order_release);
    aj->ch        = (uint16_t)ch;
    aj->bn_cur    = (uint16_t)bn_cur;
    aj->total     = (uint16_t)(c->nw * bn_cur);
    aj->bbuf      = (uint8_t)bbuf;
    aj->copy_only = copy_only ? 1u : 0u;
    atomic_store_explicit(&aj->done,  0u, memory_order_relaxed);
    atomic_store_explicit(&aj->state, (seq << MT_V6X_ABSSUM_UNIT_BITS), memory_order_release);
    atomic_store_explicit(&c->abssum_pub, seq + 1u, memory_order_release);
    *p_as_seq = seq + 1u;
}

static inline void mt_v6x_abssum_wait(mt_v6x_ctx_t *c, uint32_t seq) {
    mt_v6x_abssum_job_t *aj = &c->abssum_jobs[seq & MT_V6X_ABSSUM_RING_MASK];
    const uint32_t tot = (uint32_t)aj->total;
    while (atomic_load_explicit(&aj->done, memory_order_acquire) < tot) {
        asm volatile("pause(#32)\n" ::: "memory");
    }
    mt_v6x_syncht();
    atomic_store_explicit(&c->abssum_done_seq, seq + 1u, memory_order_release);
}

static void mt_v6x_load_weight_chunk(mt_v6x_ctx_t *c, uint32_t ch, uint32_t b_buf,
                                     uint32_t *dma_cnt, bool async_hw) {
    const uint32_t n0   = ch * c->plan.bn;
    const uint32_t bn   = MT_V6X_MIN(c->plan.bn, c->nt - n0);
    const size_t   colb = (size_t)c->kt * (size_t)c->w_ddr_btb;
    const size_t   tot  = (size_t)bn * colb;
    c->weight_ddr_bytes += (uint64_t)tot * (uint64_t)c->nw;

    uint32_t hot_n0 = 0u, hot_bn = 0u;
    size_t   hot_off = 0u, hot_tot = 0u;
    if (c->protob_hot && c->nw == 1u) {
        if (c->plan.use_paired_hold) {
            if ((ch & 1u) != 0u) {
                hot_n0 = ch - 1u;
                hot_bn = 2u;
            } else if (ch + 1u == c->plan.n_chunks) {
                hot_n0 = ch;
                hot_bn = 1u;
            }
        } else {
            hot_n0 = n0;
            hot_bn = bn;
        }
        if (hot_bn > 0u) {
            const size_t hcolb = (size_t)c->kt_hot * 2048u;
            hot_off = (size_t)hot_n0 * hcolb;
            hot_tot = (size_t)hot_bn * hcolb;
            c->weight_ddr_bytes += (uint64_t)hot_tot;
        }
    }

    if (c->is_nf4) {

        const uint32_t g_cnt  = mt_v6x_nf4_group_count(bn, c->nw);
        const uint32_t g_base = mt_v6x_udiv32(bn, g_cnt);
        const uint32_t g_rem  = bn - g_base * g_cnt;
        const size_t   col_u  = (size_t)c->kt * 1024u;
        const bool use_cb = (c->env->dma_copy != NULL) && ((c->d->flags & MT_V6X_FLAG_HW_DMA_CHAIN) == 0u);
        const uint32_t max_d = 8u;
        if (!use_cb) mt_v6x_hw_dma_begin(dma_cnt);
        for (uint32_t m_idx = 0u; m_idx < c->nw; ++m_idx) {
            const uint8_t *w_src = (m_idx == 0u) ? c->d->w0 : c->d->w1;
            uint8_t       *v_dst = c->vb[b_buf][m_idx];
            for (uint32_t g = 0u; g < g_cnt; ++g) {
                const uint32_t j0  = g * g_base + MT_V6X_MIN(g, g_rem);
                const uint32_t cnt = g_base + ((g < g_rem) ? 1u : 0u);
                const size_t   g_b = (size_t)cnt * colb;
                uint8_t       *dst = v_dst + (size_t)j0 * col_u + g_b;
                const uint8_t *src = w_src + (size_t)(n0 + j0) * colb;
                if (use_cb) {
                    c->env->dma_copy(c->env, dst, src, g_b);
                } else {
                    mt_v6x_hw_dma_push_ex(dma_cnt, dst, src, g_b, 1u, max_d);
                }
            }
        }
        if (hot_tot > 0u) {
            if (use_cb) c->env->dma_copy(c->env, c->vb_hot[b_buf], c->d->w_hot_fp16 + hot_off, hot_tot);
            else        mt_v6x_hw_dma_push_ex(dma_cnt, c->vb_hot[b_buf], c->d->w_hot_fp16 + hot_off, hot_tot, 1u, 8u);
        }
        if (!use_cb) {
            mt_v6x_hw_dma_commit(dma_cnt);
            if (!async_hw) mt_v6x_hw_dma_wait(dma_cnt);
        }
        return;
    }

    if (c->env->dma_copy && ((c->d->flags & MT_V6X_FLAG_HW_DMA_CHAIN) == 0u)) {
        c->env->dma_copy(c->env, c->vb[b_buf][0], c->d->w0 + (size_t)n0 * colb, tot);
        if (c->nw > 1u) {
            c->env->dma_copy(c->env, c->vb[b_buf][1], c->d->w1 + (size_t)n0 * colb, tot);
        }
        if (hot_tot > 0u) {
            c->env->dma_copy(c->env, c->vb_hot[b_buf], c->d->w_hot_fp16 + hot_off, hot_tot);
        }
        return;
    }

    mt_v6x_hw_dma_begin(dma_cnt);
    mt_v6x_hw_dma_push_ex(dma_cnt, c->vb[b_buf][0], c->d->w0 + (size_t)n0 * colb, tot, 1u, 32u);
    if (c->nw > 1u) {
        mt_v6x_hw_dma_push_ex(dma_cnt, c->vb[b_buf][1], c->d->w1 + (size_t)n0 * colb, tot, 1u, 32u);
    }
    if (hot_tot > 0u) {
        mt_v6x_hw_dma_push_ex(dma_cnt, c->vb_hot[b_buf], c->d->w_hot_fp16 + hot_off, hot_tot, 1u, 8u);
    }
    mt_v6x_hw_dma_commit(dma_cnt);
    if (!async_hw) {
        mt_v6x_hw_dma_wait(dma_cnt);
    }
}

static void mt_v6x_load_act_chunk(mt_v6x_ctx_t *c, uint32_t t0, uint32_t ntiles,
                                  uint32_t *dma_cnt, bool async_hw) {
    const size_t   tot = (size_t)ntiles * c->plan.va_slot_b;
    uint8_t       *dst = c->va + (size_t)c->slot_lut[t0] * c->plan.va_slot_b;
    const uint8_t *src = c->a_u8_ddr + (size_t)t0 * c->plan.va_slot_b;
    if (c->env->dma_copy && ((c->d->flags & MT_V6X_FLAG_HW_DMA_CHAIN) == 0u)) {
        c->env->dma_copy(c->env, dst, src, tot);
        return;
    }

    mt_v6x_hw_dma_begin(dma_cnt);
    mt_v6x_hw_dma_push_ex(dma_cnt, dst, src, tot, 0u, 32u);
    mt_v6x_hw_dma_commit(dma_cnt);
    if (!async_hw) {
        mt_v6x_hw_dma_wait(dma_cnt);
    }
}

static void mt_v6x_hmx_exec_microbatch_ex(const mt_v6x_ctx_t *c, uint32_t b_buf,
                                          uint32_t n_tile0, uint32_t pj0,
                                          uint32_t tile0, uint32_t ntiles,
                                          uint32_t bn_sub, uint32_t rb, bool is_4b) {
    const uint32_t total1 = ntiles * bn_sub;
    const uint32_t total  = total1 * c->nw;
    const size_t   col_b  = (size_t)c->kt * (size_t)c->w_btb;

    if (!is_4b) {

        if (c->use_swap && total >= 2u) {
            asm volatile("mxclracc\n" ::: "memory");
            asm volatile("mxswapacc\n" ::: "memory");
            asm volatile("mxclracc\n" ::: "memory");
            asm volatile("mxswapacc\n" ::: "memory");
            uint32_t cur_m  = 0xFFFFFFFFu;
            uint32_t cur_pj = 0xFFFFFFFFu;
            for (uint32_t m_idx = 0u; m_idx < c->nw; ++m_idx) {
                for (uint32_t pj = 0u; pj < bn_sub; ++pj) {
                    const uint8_t *bp = c->vb[b_buf][m_idx] + (size_t)(pj0 + pj) * col_b;
                    for (uint32_t pi = 0u; pi < ntiles; ++pi) {
                        const uint32_t tile = tile0 + pi;
                        const uint8_t *ap   = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
                        uint8_t       *ct   = c->vc[rb][m_idx] + ((size_t)pi * bn_sub + pj) * 4096u;
                        mt_v6x_hmx_kloop(ap, bp, c->kt, c->w_btb, c->is_int4);
                        if (m_idx != cur_m || pj != cur_pj) {
                            mt_v6x_hmx_load_bias_2bank(mt_v6x_vh_ptr(c, b_buf, m_idx, n_tile0 + pj, pj0 + pj));
                            cur_m  = m_idx;
                            cur_pj = pj;
                        }
                        mt_v6x_hmx_drain_2bank(ct);
                        asm volatile("mxswapacc\n" ::: "memory");
                    }
                }
            }
            if ((total & 1u) != 0u) {
                asm volatile("mxswapacc\n" ::: "memory");
            }
            return;
        }
        asm volatile("mxclracc\n" ::: "memory");
        for (uint32_t m_idx = 0u; m_idx < c->nw; ++m_idx) {
            for (uint32_t pj = 0u; pj < bn_sub; ++pj) {
                const uint8_t *bp = c->vb[b_buf][m_idx] + (size_t)(pj0 + pj) * col_b;
                mt_v6x_hmx_load_bias_2bank(mt_v6x_vh_ptr(c, b_buf, m_idx, n_tile0 + pj, pj0 + pj));
                for (uint32_t pi = 0u; pi < ntiles; ++pi) {
                    const uint32_t tile = tile0 + pi;
                    const uint8_t *ap   = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
                    uint8_t       *ct   = c->vc[rb][m_idx] + ((size_t)pi * bn_sub + pj) * 4096u;
                    mt_v6x_hmx_kloop(ap, bp, c->kt, c->w_btb, c->is_int4);
                    mt_v6x_hmx_drain_2bank(ct);
                }
            }
        }
        return;
    }

    mt_v6x_hmx_setup_4bank(c->vs0, c->vs1, c->vs2, c->vs3);
    if (c->use_swap && total >= 2u) {
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        asm volatile("mxswapacc\n" ::: "memory");
        for (uint32_t m_idx = 0u; m_idx < c->nw; ++m_idx) {
            for (uint32_t pi = 0u; pi < ntiles; ++pi) {
                const uint32_t tile = tile0 + pi;
                const uint8_t *ap   = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
                for (uint32_t pj = 0u; pj < bn_sub; ++pj) {
                    const uint8_t *bp = c->vb[b_buf][m_idx] + (size_t)(pj0 + pj) * col_b;
                    uint8_t       *ct = c->vc[rb][m_idx] + ((size_t)pi * bn_sub + pj) * 8192u;
                    mt_v6x_hmx_kloop(ap, bp, c->kt, c->w_btb, c->is_int4);
                    mt_v6x_hmx_drain_4bank(ct);
                    asm volatile("mxswapacc\n" ::: "memory");
                }
            }
        }
        if ((total & 1u) != 0u) {
            asm volatile("mxswapacc\n" ::: "memory");
        }
        return;
    }

    for (uint32_t m_idx = 0u; m_idx < c->nw; ++m_idx) {
        for (uint32_t pi = 0u; pi < ntiles; ++pi) {
            const uint32_t tile = tile0 + pi;
            const uint8_t *ap   = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
            for (uint32_t pj = 0u; pj < bn_sub; ++pj) {
                const uint8_t *bp = c->vb[b_buf][m_idx] + (size_t)(pj0 + pj) * col_b;
                uint8_t       *ct = c->vc[rb][m_idx] + ((size_t)pi * bn_sub + pj) * 8192u;
                mt_v6x_hmx_kloop(ap, bp, c->kt, c->w_btb, c->is_int4);
                mt_v6x_hmx_drain_4bank(ct);
            }
        }
    }
}

static void mt_v6x_hmx_exec_even_hold_run(const mt_v6x_ctx_t *c, uint32_t b_buf,
                                          uint32_t ch, uint32_t w_base,
                                          uint32_t t_start, uint32_t ntiles,
                                          uint32_t hb, bool is_4b) {
    const uint8_t *bp = c->vb[b_buf][0];
    if (!is_4b) {
        if (c->use_swap && ntiles >= 2u) {
            asm volatile("mxclracc\n" ::: "memory");
            asm volatile("mxswapacc\n" ::: "memory");
            asm volatile("mxclracc\n" ::: "memory");
            asm volatile("mxswapacc\n" ::: "memory");
            mt_v6x_hmx_load_bias_2bank(mt_v6x_vh_ptr(c, b_buf, 0u, ch, 0u));
            for (uint32_t pi = 0u; pi < ntiles; ++pi) {
                const uint32_t tile = t_start + pi;
                const uint8_t *ap   = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
                uint8_t       *ct   = c->vc_hold[hb] + (size_t)(tile - w_base) * 8192u;
                mt_v6x_hmx_kloop(ap, bp, c->kt, c->w_btb, c->is_int4);
                mt_v6x_hmx_drain_2bank(ct);
                asm volatile("mxswapacc\n" ::: "memory");
            }
            if ((ntiles & 1u) != 0u) {
                asm volatile("mxswapacc\n" ::: "memory");
            }
            return;
        }
        asm volatile("mxclracc\n" ::: "memory");
        mt_v6x_hmx_load_bias_2bank(mt_v6x_vh_ptr(c, b_buf, 0u, ch, 0u));
        for (uint32_t pi = 0u; pi < ntiles; ++pi) {
            const uint32_t tile = t_start + pi;
            const uint8_t *ap   = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
            uint8_t       *ct   = c->vc_hold[hb] + (size_t)(tile - w_base) * 8192u;
            mt_v6x_hmx_kloop(ap, bp, c->kt, c->w_btb, c->is_int4);
            mt_v6x_hmx_drain_2bank(ct);
        }
        return;
    }

    mt_v6x_hmx_setup_4bank(c->vs0, c->vs1, c->vs2, c->vs3);
    if (c->use_swap && ntiles >= 2u) {
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        asm volatile("mxswapacc\n" ::: "memory");
        for (uint32_t pi = 0u; pi < ntiles; ++pi) {
            const uint32_t tile = t_start + pi;
            const uint8_t *ap   = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
            uint8_t       *ct   = c->vc_hold[hb] + (size_t)(tile - w_base) * 8192u;
            mt_v6x_hmx_kloop(ap, bp, c->kt, c->w_btb, c->is_int4);
            mt_v6x_hmx_drain_4bank(ct);
            asm volatile("mxswapacc\n" ::: "memory");
        }
        if ((ntiles & 1u) != 0u) {
            asm volatile("mxswapacc\n" ::: "memory");
        }
        return;
    }
    for (uint32_t pi = 0u; pi < ntiles; ++pi) {
        const uint32_t tile = t_start + pi;
        const uint8_t *ap   = c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b;
        uint8_t       *ct   = c->vc_hold[hb] + (size_t)(tile - w_base) * 8192u;
        mt_v6x_hmx_kloop(ap, bp, c->kt, c->w_btb, c->is_int4);
        mt_v6x_hmx_drain_4bank(ct);
    }
}

static void mt_v6x_hmx_exec_hot_f16(const mt_v6x_ctx_t *c, uint32_t b_buf,
                                    uint32_t hot_pj0, uint32_t tile0,
                                    uint32_t ntiles, uint32_t bn_job, uint8_t *vc_hot_dst) {
    const uint32_t rs_clr = 2u, z = 0u;
    const uint32_t kt_hot = c->kt_hot;
    const size_t   tile_k = (size_t)kt_hot * 2048u;
    asm volatile("bias = mxmem2(%0)\n" :: "r"(c->vs_hot) : "memory");
    if (c->use_swap) {
        asm volatile("mxclracc.hf\n mxswapacc.hf\n mxclracc.hf\n mxswapacc.hf\n" ::: "memory");
        for (uint32_t pi = 0u; pi < ntiles; ++pi) {
            const uint32_t sl = (uint32_t)c->slot_lut[tile0 + pi];
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t i32 = pi * 2u + sub;
                const uint8_t *ap  = c->va_hot + ((size_t)sl * 2u + sub) * tile_k;
                for (uint32_t pj = 0u; pj < bn_job; ++pj) {
                    const uint8_t *bp = c->vb_hot[b_buf] + (size_t)(hot_pj0 + pj) * tile_k;
                    uint8_t       *ot = vc_hot_dst + ((size_t)i32 * bn_job + pj) * 2048u;
                    mt_v6x_hmx_kloop_hf(ap, bp, kt_hot);
                    asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
                    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(ot), "r"(z) : "memory");
                    asm volatile("mxswapacc.hf\n" ::: "memory");
                }
            }
        }
        return;
    }
    asm volatile("mxclracc.hf\n" ::: "memory");
    for (uint32_t pi = 0u; pi < ntiles; ++pi) {
        const uint32_t sl = (uint32_t)c->slot_lut[tile0 + pi];
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t i32 = pi * 2u + sub;
            const uint8_t *ap  = c->va_hot + ((size_t)sl * 2u + sub) * tile_k;
            for (uint32_t pj = 0u; pj < bn_job; ++pj) {
                const uint8_t *bp = c->vb_hot[b_buf] + (size_t)(hot_pj0 + pj) * tile_k;
                uint8_t       *ot = vc_hot_dst + ((size_t)i32 * bn_job + pj) * 2048u;
                mt_v6x_hmx_kloop_hf(ap, bp, kt_hot);
                asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
                asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(ot), "r"(z) : "memory");
            }
        }
    }
}

#include "hf_v6x_ffn_exec.h"

static inline void mt_v6x_async_emit_one_job_ex(
    mt_v6x_ctx_t *c, uint32_t active_b, uint32_t ch, uint32_t n_tile0, uint32_t pj0,
    uint32_t t0, uint32_t ntiles, uint32_t bn_hmx, uint32_t bn_job,
    uint32_t hold_b, uint32_t w_base,
    bool is_last_sub, bool is_4b, bool is_paired, bool release_va,
    bool hot_wave, uint32_t hot_b, bool skip_hot_exec,
    uint32_t *p_rb, uint32_t *p_job_seq
) {
    const uint32_t rb       = *p_rb;
    const uint32_t va_slots = c->plan.va_slots ? c->plan.va_slots : c->plan.slots;
    const uint32_t vc_d     = c->plan.vc_depth;

    MT_S_TIMED(8, MT_S_T_HRING, while (atomic_load_explicit(&c->ring_busy[rb], memory_order_acquire) != 0u) {
        asm volatile("pause(#32)\n" ::: "memory");
    });
#ifdef A2_PROF
    const uint64_t a2_t0 = mt_s_now();
#endif

    const uint32_t hmx_nt0 = is_paired ? (n_tile0 + 1u) : n_tile0;
    uint64_t th = mt_v6x_pcycles();
    if (c->f16_exec && !is_4b && pj0 == 0u) {
        mt_v6x_ffn_hmx_exec(c, active_b, hmx_nt0, t0, ntiles, bn_hmx, rb);
    } else {
        mt_v6x_hmx_exec_microbatch_ex(c, active_b, hmx_nt0, pj0, t0, ntiles, bn_hmx, rb, is_4b);
    }
    if (c->protob_hot && c->nw == 1u && !skip_hot_exec) {
        const uint32_t hot_pj0 = is_paired ? 0u : pj0;
        uint8_t *hot_dst = hot_wave
            ? (c->vc_hot[hot_b] + (size_t)(t0 - w_base) * 2u * (size_t)bn_job * 2048u)
            : c->vc_hot[rb];
        mt_v6x_hmx_exec_hot_f16(c, active_b, hot_pj0, t0, ntiles, bn_job, hot_dst);
    }
    mt_v6x_syncht();
    c->hmx_pcycles += (mt_v6x_pcycles() - th);
#ifdef A2_PROF
    mt_s_note(8u, MT_S_T_HMX, a2_t0);
#endif

    if (release_va) {
        for (uint32_t ti = 0u; ti < ntiles; ++ti) {
            const uint32_t sl = (uint32_t)c->slot_lut[t0 + ti];
            atomic_store_explicit(&c->va_slot_allowed_tile[sl], t0 + ti + va_slots, memory_order_release);
        }
    }

    if (is_paired) {
        atomic_fetch_add_explicit(&c->hold_busy[hold_b], 1u, memory_order_acq_rel);
    }
    if (hot_wave) {
        atomic_fetch_add_explicit(&c->hot_wave_busy[hot_b], 1u, memory_order_acq_rel);
    }

    const uint32_t jseq = *p_job_seq;
    mt_v6x_vc_job_t *j = &c->jobs[jseq];
    j->ch      = (uint16_t)ch;
    j->n_tile0 = (uint16_t)n_tile0;
    j->tile0   = (uint16_t)t0;
    j->ntiles  = (uint16_t)ntiles;
    j->ring_b  = (uint16_t)rb;
    j->bn_cur  = (uint16_t)bn_job;
    j->hold_b  = (uint16_t)hold_b;
    j->w_base  = (uint16_t)w_base;
    j->hot_b   = (uint16_t)(hot_wave ? hot_b : rb);
    j->flags   = (uint16_t)((is_last_sub ? MT_V6X_JOB_LAST_CH : 0u)
                          | (is_4b ? MT_V6X_JOB_IS_4BANK : 0u)
                          | (is_paired ? MT_V6X_JOB_PAIRED_HOLD : 0u)
                          | (hot_wave ? MT_V6X_JOB_HOT_WAVE : 0u));
    atomic_store_explicit(&j->taken, 0u, memory_order_relaxed);
    atomic_store_explicit(&j->done,  0u, memory_order_relaxed);
    atomic_store_explicit(&c->ring_busy[rb], 1u, memory_order_release);
    atomic_store_explicit(&c->vc_pub, jseq + 1u, memory_order_release);
    *p_job_seq = jseq + 1u;
    *p_rb      = (rb + 1u == vc_d) ? 0u : (rb + 1u);
}

static inline void mt_v6x_async_emit_one_job(
    mt_v6x_ctx_t *c, uint32_t active_b, uint32_t ch, uint32_t n_tile0, uint32_t pj0,
    uint32_t t0, uint32_t ntiles, uint32_t bn_hmx, uint32_t bn_job,
    uint32_t hold_b, uint32_t w_base,
    bool is_last_sub, bool is_4b, bool is_paired, bool release_va,
    uint32_t *p_rb, uint32_t *p_job_seq
) {
    mt_v6x_async_emit_one_job_ex(c, active_b, ch, n_tile0, pj0, t0, ntiles, bn_hmx, bn_job,
                                 hold_b, w_base, is_last_sub, is_4b, is_paired, release_va,
                                 false, 0u, false, p_rb, p_job_seq);
}

static void mt_v6x_ws1pass_hmx_main(mt_v6x_ctx_t *c) {
    const uint32_t C          = c->plan.n_chunks;
    const uint32_t va_half    = c->plan.vc_m;
    const uint32_t vc_bn      = c->plan.vc_bn;
    const bool     use_hw_dma = (c->env->dma_copy == NULL) || ((c->d->flags & MT_V6X_FLAG_HW_DMA_CHAIN) != 0u);
    uint32_t w_dma_cnt = 0u;
    uint32_t a_dma_cnt = 0u;
    uint32_t job_seq   = 0u;
    uint32_t lut_seq   = 0u;
    uint32_t as_seq    = 0u;
    uint32_t rb        = 0u;

    for (uint32_t ch = 0u; ch < C; ++ch) {
        const uint32_t n0     = ch * c->plan.bn;
        const uint32_t bn_cur = MT_V6X_MIN(c->plan.bn, c->nt - n0);

        uint64_t td = mt_v6x_pcycles();
        mt_v6x_load_weight_chunk(c, ch, 0u, &w_dma_cnt, false);
        if (c->is_nf4) {
            const uint32_t cur_ls = lut_seq;
            mt_v6x_lut_kick(c, bn_cur, 0u, &lut_seq);
            mt_v6x_lut_wait(c, cur_ls);
        }
        c->dma_pcycles += (mt_v6x_pcycles() - td);

        if (c->use_2bank) {
            const uint32_t cur_as = as_seq;
            mt_v6x_abssum_kick(c, ch, bn_cur, 0u, c->vh_prebaked, &as_seq);
            mt_v6x_abssum_wait(c, cur_as);
        }

        if (ch == 0u) {
            for (uint32_t t0 = 0u; t0 < c->mt; t0 += va_half) {
                const uint32_t ntiles = MT_V6X_MIN(va_half, c->mt - t0);
                bool any_exact = false;
                for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                    while (atomic_load_explicit(&c->tile_packed[t0 + ti], memory_order_acquire) < 16u) {
                        asm volatile("pause(#32)\n" ::: "memory");
                    }
                    if (c->use_2bank && atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u) {
                        any_exact = true;
                        ++c->exact32_fallback_tiles;
                    }
                }
                for (uint32_t j0 = 0u; j0 < bn_cur; j0 += vc_bn) {
                    const uint32_t bn_sub      = MT_V6X_MIN(vc_bn, bn_cur - j0);
                    const bool     is_last_j0  = (j0 + bn_sub >= bn_cur);
                    const bool     is_last_sub = (ch + 1u == C) && is_last_j0;
                    if (!c->use_2bank) {
                        mt_v6x_async_emit_one_job(c, 0u, ch, n0 + j0, j0, t0, ntiles, bn_sub, bn_sub,
                                                  0u, 0u, is_last_sub, true, false, is_last_j0, &rb, &job_seq);
                    } else if (!any_exact) {
                        mt_v6x_async_emit_one_job(c, 0u, ch, n0 + j0, j0, t0, ntiles, bn_sub, bn_sub,
                                                  0u, 0u, is_last_sub, false, false, is_last_j0, &rb, &job_seq);
                    } else {
                        for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                            const bool fb = (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u);
                            mt_v6x_async_emit_one_job(c, 0u, ch, n0 + j0, j0, t0 + ti, 1u, bn_sub, bn_sub,
                                                      0u, 0u, is_last_sub, fb, false, is_last_j0, &rb, &job_seq);
                        }
                    }
                }
            }
        } else {
            uint64_t ta0 = mt_v6x_pcycles();
            mt_v6x_load_act_chunk(c, 0u, MT_V6X_MIN(va_half, c->mt), &a_dma_cnt, use_hw_dma);
            c->dma_pcycles += (mt_v6x_pcycles() - ta0);

            for (uint32_t t0 = 0u; t0 < c->mt; t0 += va_half) {
                const uint32_t ntiles = MT_V6X_MIN(va_half, c->mt - t0);
                uint64_t ta = mt_v6x_pcycles();
                if (use_hw_dma) mt_v6x_hw_dma_wait(&a_dma_cnt);
                if (t0 + va_half < c->mt) {
                    mt_v6x_load_act_chunk(c, t0 + va_half, MT_V6X_MIN(va_half, c->mt - (t0 + va_half)),
                                          &a_dma_cnt, use_hw_dma);
                }
                c->dma_pcycles += (mt_v6x_pcycles() - ta);

                bool any_exact = false;
                if (c->use_2bank) {
                    for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                        if (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u) {
                            any_exact = true;
                        }
                    }
                }
                for (uint32_t j0 = 0u; j0 < bn_cur; j0 += vc_bn) {
                    const uint32_t bn_sub      = MT_V6X_MIN(vc_bn, bn_cur - j0);
                    const bool     is_last_sub = (ch + 1u == C) && (j0 + bn_sub >= bn_cur);
                    if (!c->use_2bank) {
                        mt_v6x_async_emit_one_job(c, 0u, ch, n0 + j0, j0, t0, ntiles, bn_sub, bn_sub,
                                                  0u, 0u, is_last_sub, true, false, false, &rb, &job_seq);
                    } else if (!any_exact) {
                        mt_v6x_async_emit_one_job(c, 0u, ch, n0 + j0, j0, t0, ntiles, bn_sub, bn_sub,
                                                  0u, 0u, is_last_sub, false, false, false, &rb, &job_seq);
                    } else {
                        for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                            const bool fb = (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u);
                            mt_v6x_async_emit_one_job(c, 0u, ch, n0 + j0, j0, t0 + ti, 1u, bn_sub, bn_sub,
                                                      0u, 0u, is_last_sub, fb, false, false, &rb, &job_seq);
                        }
                    }
                }
            }
        }
    }
    atomic_store_explicit(&c->vc_all_done, job_seq, memory_order_release);
}

#include "hf_v6x_ffn_pack.h"
#include "hf_v6x_ffn_roll.h"

static void mt_v6x_async_hmx_main(void *arg) {
    mt_v6x_ctx_t *c = (mt_v6x_ctx_t *)arg;
    if (c->f16_roll) {
        mt_v6x_ffn_roll_main(c);
        return;
    }
    if (c->plan.ws_1pass) {
        mt_v6x_ws1pass_hmx_main(c);
        return;
    }

    const uint32_t C       = c->plan.n_chunks;
    const uint32_t slots   = c->plan.slots;
    const uint32_t vc_m    = c->plan.vc_m;
    const uint32_t vc_bn   = c->plan.vc_bn;
    const bool use_hw_dma  = (c->env->dma_copy == NULL) || ((c->d->flags & MT_V6X_FLAG_HW_DMA_CHAIN) != 0u);
    uint32_t dma_cnt = 0u;
    uint32_t job_seq = 0u;
    uint32_t lut_seq = 0u;
    uint32_t as_seq  = 0u;
    uint32_t rb      = 0u;
    uint32_t b_cur   = 0u;
    bool     next_lut_kicked = false;
    uint32_t next_lut_seq    = 0u;
    bool     next_vh_kicked  = false;
    uint32_t next_vh_seq     = 0u;

    uint64_t t_d0 = mt_v6x_pcycles();
    mt_v6x_load_weight_chunk(c, 0u, 0u, &dma_cnt, use_hw_dma);
    c->dma_pcycles += (mt_v6x_pcycles() - t_d0);
    if (c->use_2bank && c->vh_prebaked) {
        const uint32_t bn0 = c->plan.vh_resident ? c->nt : MT_V6X_MIN(c->plan.bn, c->nt);
        next_vh_seq = as_seq;
        mt_v6x_abssum_kick(c, 0u, bn0, 0u, true, &as_seq);
        next_vh_kicked = true;
    }

    for (uint32_t w_base = 0u; w_base < c->mt; w_base += slots) {
        const uint32_t w_end = MT_V6X_MIN(w_base + slots, c->mt);
        for (uint32_t ch = 0u; ch < C; ++ch) {
            const uint32_t n0       = ch * c->plan.bn;
            const uint32_t bn_cur   = MT_V6X_MIN(c->plan.bn, c->nt - n0);
            const bool is_last_step = (w_end >= c->mt) && (ch + 1u >= C);
            const uint32_t active_b = c->plan.weight_res ? 0u : b_cur;
            uint32_t next_ch_cur = 0u;
            uint32_t next_bn_cur = 0u;
            bool     has_next_dma = false;

            if (!c->plan.weight_res) {
                uint64_t td = mt_v6x_pcycles();
                if (c->is_nf4) {
                    if (next_lut_kicked) {
                        mt_v6x_lut_wait(c, next_lut_seq);
                        next_lut_kicked = false;
                    } else {
                        if (use_hw_dma) mt_v6x_hw_dma_wait(&dma_cnt);
                        const uint32_t cur_ls = lut_seq;
                        mt_v6x_lut_kick(c, bn_cur, active_b, &lut_seq);
                        mt_v6x_lut_wait(c, cur_ls);
                    }
                } else {
                    if (use_hw_dma) mt_v6x_hw_dma_wait(&dma_cnt);
                }
                if (!is_last_step) {
                    next_ch_cur = (ch + 1u < C) ? (ch + 1u) : 0u;
                    next_bn_cur = MT_V6X_MIN(c->plan.bn, c->nt - next_ch_cur * c->plan.bn);
                    mt_v6x_load_weight_chunk(c, next_ch_cur, b_cur ^ 1u, &dma_cnt, use_hw_dma);
                    has_next_dma = true;
                }
                c->dma_pcycles += (mt_v6x_pcycles() - td);
            } else if (w_base == 0u && ch == 0u) {
                uint64_t td = mt_v6x_pcycles();
                if (use_hw_dma) mt_v6x_hw_dma_wait(&dma_cnt);
                if (c->is_nf4) {
                    const uint32_t cur_ls = lut_seq;
                    mt_v6x_lut_kick(c, bn_cur, 0u, &lut_seq);
                    mt_v6x_lut_wait(c, cur_ls);
                }
                c->dma_pcycles += (mt_v6x_pcycles() - td);
            }

            if (c->use_2bank) {
                if (next_vh_kicked) {
                    mt_v6x_abssum_wait(c, next_vh_seq);
                    next_vh_kicked = false;
                }
                if (!c->vh_prebaked && w_base == 0u) {
                    const uint32_t cur_as = as_seq;
                    mt_v6x_abssum_kick(c, ch, bn_cur, active_b, false, &as_seq);
                    mt_v6x_abssum_wait(c, cur_as);
                }
                if (!c->plan.weight_res && !c->plan.vh_resident && !is_last_step) {
                    const bool next_is_w0 = (w_base == 0u) && (ch + 1u < C);
                    if (c->vh_prebaked || !next_is_w0) {
                        next_vh_seq = as_seq;
                        mt_v6x_abssum_kick(c, next_ch_cur, next_bn_cur, b_cur ^ 1u, true, &as_seq);
                        next_vh_kicked = true;
                    }
                }
            }

            if (c->plan.use_paired_hold) {
                const bool     do_even_hold = ((ch & 1u) == 0u) && (ch + 1u < C);
                const bool     do_odd_pair  = ((ch & 1u) != 0u);
                const uint32_t hb           = (ch >> 1) & 1u;

                if (do_even_hold) {
                    while (atomic_load_explicit(&c->hold_busy[hb], memory_order_acquire) != 0u) {
                        asm volatile("pause(#32)\n" ::: "memory");
                    }
                    atomic_store_explicit(&c->hold_busy[hb], 1u, memory_order_relaxed);
                    if (ch == 0u) {

                        for (uint32_t t0 = w_base; t0 < w_end; t0 += vc_m) {
                            const uint32_t ntiles = MT_V6X_MIN(vc_m, w_end - t0);
                            bool any_exact = false;
                            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                while (atomic_load_explicit(&c->tile_packed[t0 + ti], memory_order_acquire) < 16u) {
                                    asm volatile("pause(#32)\n" ::: "memory");
                                }
                                if (c->use_2bank &&
                                    atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u) {
                                    any_exact = true;
                                    ++c->exact32_fallback_tiles;
                                }
                            }
                            uint64_t th = mt_v6x_pcycles();
                            if (!c->use_2bank) {
                                mt_v6x_hmx_exec_even_hold_run(c, active_b, ch, w_base, t0, ntiles, hb, true);
                            } else if (!any_exact) {
                                mt_v6x_hmx_exec_even_hold_run(c, active_b, ch, w_base, t0, ntiles, hb, false);
                            } else {
                                for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                    const bool fb = (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u);
                                    mt_v6x_hmx_exec_even_hold_run(c, active_b, ch, w_base, t0 + ti, 1u, hb, fb);
                                }
                            }
                            c->hmx_pcycles += (mt_v6x_pcycles() - th);
                        }
                    } else {

                        uint32_t t = w_base;
                        while (t < w_end) {
                            const bool fb = (!c->use_2bank) ||
                                            (atomic_load_explicit(&c->tile_exact32[t], memory_order_acquire) != 0u);
                            uint32_t t_end = t + 1u;
                            while (t_end < w_end) {
                                const bool fb2 = (!c->use_2bank) ||
                                                 (atomic_load_explicit(&c->tile_exact32[t_end], memory_order_acquire) != 0u);
                                if (fb2 != fb) break;
                                ++t_end;
                            }
                            uint64_t th = mt_v6x_pcycles();
                            mt_v6x_hmx_exec_even_hold_run(c, active_b, ch, w_base, t, t_end - t, hb, fb);
                            c->hmx_pcycles += (mt_v6x_pcycles() - th);
                            t = t_end;
                        }
                    }
                    mt_v6x_syncht();
                    if (c->is_nf4 && has_next_dma && !next_lut_kicked) {
                        if (!use_hw_dma || mt_v6x_hw_dma_poll_done(&dma_cnt)) {
                            next_lut_seq = lut_seq;
                            mt_v6x_lut_kick(c, next_bn_cur, b_cur ^ 1u, &lut_seq);
                            next_lut_kicked = true;
                        }
                    }
                } else if (do_odd_pair) {
                    const bool is_last_sub = (ch + 1u == C);
                    const bool do_hw = c->protob_hot && c->nw == 1u && c->plan.use_hot_wave;
                    const uint32_t hwb = (c->plan.vc_hot_cnt >= 2u) ? ((ch >> 1) & 1u) : 0u;
                    if (do_hw) {
                        while (atomic_load_explicit(&c->hot_wave_busy[hwb], memory_order_acquire) != 0u) {
                            asm volatile("pause(#32)\n" ::: "memory");
                        }
                        atomic_store_explicit(&c->hot_wave_busy[hwb], 1u, memory_order_relaxed);
                        uint64_t th = mt_v6x_pcycles();
                        mt_v6x_hmx_exec_hot_f16(c, active_b, 0u, w_base, w_end - w_base, 2u, c->vc_hot[hwb]);
                        c->hmx_pcycles += (mt_v6x_pcycles() - th);
                    }
                    for (uint32_t t0 = w_base; t0 < w_end; t0 += vc_m) {
                        const uint32_t ntiles = MT_V6X_MIN(vc_m, w_end - t0);
                        bool any_exact = false;
                        if (c->use_2bank) {
                            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                if (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u) {
                                    any_exact = true;
                                }
                            }
                        }
                        if (!c->use_2bank) {
                            mt_v6x_async_emit_one_job_ex(c, active_b, ch, ch - 1u, 0u, t0, ntiles, 1u, 2u,
                                                         hb, w_base, is_last_sub, true, true, is_last_sub,
                                                         do_hw, hwb, do_hw, &rb, &job_seq);
                        } else if (!any_exact) {
                            mt_v6x_async_emit_one_job_ex(c, active_b, ch, ch - 1u, 0u, t0, ntiles, 1u, 2u,
                                                         hb, w_base, is_last_sub, false, true, is_last_sub,
                                                         do_hw, hwb, do_hw, &rb, &job_seq);
                        } else {

                            uint32_t ti = 0u;
                            while (ti < ntiles) {
                                const bool fb = (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u);
                                uint32_t ti_end = ti + 1u;
                                while (ti_end < ntiles &&
                                       ((atomic_load_explicit(&c->tile_exact32[t0 + ti_end], memory_order_acquire) != 0u) == fb)) {
                                    ++ti_end;
                                }
                                mt_v6x_async_emit_one_job_ex(c, active_b, ch, ch - 1u, 0u, t0 + ti, ti_end - ti, 1u, 2u,
                                                             hb, w_base, is_last_sub, fb, true, is_last_sub,
                                                             do_hw, hwb, do_hw, &rb, &job_seq);
                                ti = ti_end;
                            }
                        }
                        if (c->is_nf4 && has_next_dma && !next_lut_kicked) {
                            if (!use_hw_dma || mt_v6x_hw_dma_poll_done(&dma_cnt)) {
                                next_lut_seq = lut_seq;
                                mt_v6x_lut_kick(c, next_bn_cur, b_cur ^ 1u, &lut_seq);
                                next_lut_kicked = true;
                            }
                        }
                    }
                    if (do_hw) {
                        atomic_fetch_sub_explicit(&c->hot_wave_busy[hwb], 1u, memory_order_release);
                    }
                    atomic_fetch_sub_explicit(&c->hold_busy[hb], 1u, memory_order_release);
                } else {

                    const bool is_last_sub = (ch + 1u == C);
                    for (uint32_t t0 = w_base; t0 < w_end; t0 += vc_m) {
                        const uint32_t ntiles = MT_V6X_MIN(vc_m, w_end - t0);
                        bool any_exact = false;
                        for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                            while (atomic_load_explicit(&c->tile_packed[t0 + ti], memory_order_acquire) < 16u) {
                                asm volatile("pause(#32)\n" ::: "memory");
                            }
                            if (c->use_2bank && atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u) {
                                any_exact = true;
                                if (ch == 0u) ++c->exact32_fallback_tiles;
                            }
                        }
                        if (!c->use_2bank) {
                            mt_v6x_async_emit_one_job(c, active_b, ch, ch, 0u, t0, ntiles, 1u, 1u,
                                                      0u, w_base, is_last_sub, true, false, is_last_sub, &rb, &job_seq);
                        } else if (!any_exact) {
                            mt_v6x_async_emit_one_job(c, active_b, ch, ch, 0u, t0, ntiles, 1u, 1u,
                                                      0u, w_base, is_last_sub, false, false, is_last_sub, &rb, &job_seq);
                        } else {
                            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                const bool fb = (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u);
                                mt_v6x_async_emit_one_job(c, active_b, ch, ch, 0u, t0 + ti, 1u, 1u, 1u,
                                                          0u, w_base, is_last_sub, fb, false, is_last_sub, &rb, &job_seq);
                            }
                        }
                    }
                }
            } else {
                const bool do_hw_ch = c->protob_hot && c->nw == 1u && c->plan.use_hot_wave;
                const uint32_t hw_b = ch & 1u;
                const bool pre_hw   = do_hw_ch && (ch > 0u);
                if (do_hw_ch) {
                    while (atomic_load_explicit(&c->hot_wave_busy[hw_b], memory_order_acquire) != 0u) {
                        asm volatile("pause(#32)\n" ::: "memory");
                    }
                    atomic_store_explicit(&c->hot_wave_busy[hw_b], 1u, memory_order_relaxed);
                    if (pre_hw) {
                        uint64_t th = mt_v6x_pcycles();
                        mt_v6x_hmx_exec_hot_f16(c, active_b, 0u, w_base, w_end - w_base, bn_cur, c->vc_hot[hw_b]);
                        c->hmx_pcycles += (mt_v6x_pcycles() - th);
                    }
                }
                for (uint32_t j0 = 0u; j0 < bn_cur; j0 += vc_bn) {
                    const uint32_t bn_sub      = MT_V6X_MIN(vc_bn, bn_cur - j0);
                    const bool     is_last_sub = (ch + 1u == C) && (j0 + bn_sub >= bn_cur);
                    for (uint32_t t0 = w_base; t0 < w_end; t0 += vc_m) {
                        const uint32_t ntiles = MT_V6X_MIN(vc_m, w_end - t0);
                        bool any_exact = false;
                        for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                            while (atomic_load_explicit(&c->tile_packed[t0 + ti], memory_order_acquire) < 16u) {
                                asm volatile("pause(#32)\n" ::: "memory");
                            }
                            if (c->use_2bank && atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u) {
                                any_exact = true;
                                if (ch == 0u && j0 == 0u) ++c->exact32_fallback_tiles;
                            }
                        }

                        if (!c->use_2bank) {
                            mt_v6x_async_emit_one_job_ex(c, active_b, ch, n0 + j0, j0, t0, ntiles, bn_sub, bn_sub,
                                                         0u, w_base, is_last_sub, true, false, is_last_sub,
                                                         do_hw_ch, hw_b, pre_hw, &rb, &job_seq);
                        } else if (!any_exact) {
                            mt_v6x_async_emit_one_job_ex(c, active_b, ch, n0 + j0, j0, t0, ntiles, bn_sub, bn_sub,
                                                         0u, w_base, is_last_sub, false, false, is_last_sub,
                                                         do_hw_ch, hw_b, pre_hw, &rb, &job_seq);
                        } else {
                            uint32_t ti = 0u;
                            while (ti < ntiles) {
                                const bool fb = (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_acquire) != 0u);
                                uint32_t ti_end = ti + 1u;
                                while (ti_end < ntiles &&
                                       ((atomic_load_explicit(&c->tile_exact32[t0 + ti_end], memory_order_acquire) != 0u) == fb)) {
                                    ++ti_end;
                                }
                                mt_v6x_async_emit_one_job_ex(c, active_b, ch, n0 + j0, j0, t0 + ti, ti_end - ti, bn_sub, bn_sub,
                                                             0u, w_base, is_last_sub, fb, false, is_last_sub,
                                                             do_hw_ch, hw_b, pre_hw, &rb, &job_seq);
                                ti = ti_end;
                            }
                        }
                        if (c->is_nf4 && has_next_dma && !next_lut_kicked) {
                            if (!use_hw_dma || mt_v6x_hw_dma_poll_done(&dma_cnt)) {
                                next_lut_seq = lut_seq;
                                mt_v6x_lut_kick(c, next_bn_cur, b_cur ^ 1u, &lut_seq);
                                next_lut_kicked = true;
                            }
                        }
                    }
                }
                if (do_hw_ch) {
                    atomic_fetch_sub_explicit(&c->hot_wave_busy[hw_b], 1u, memory_order_release);
                }
            }
            if (!c->plan.weight_res) b_cur ^= 1u;
        }
    }
    atomic_store_explicit(&c->vc_all_done, job_seq, memory_order_release);
}

static inline bool mt_v6x_try_pack_one_async(mt_v6x_ctx_t *c, uint32_t ith) {
    const uint32_t G = c->mt * 16u;
    unsigned int g = atomic_load_explicit(&c->next_pack_g, memory_order_acquire);
    if (g >= G) return false;
    const uint32_t tile = g >> 4;
    const uint32_t sl   = (uint32_t)c->slot_lut[tile];
    if (tile > atomic_load_explicit(&c->va_slot_allowed_tile[sl], memory_order_acquire)) {
        return false;
    }
    if (c->f16_pack_cap && atomic_load_explicit(&c->f16_live, memory_order_relaxed) >= MT_V6X_F16_FED &&
        atomic_load_explicit(&c->f16_packers, memory_order_relaxed) >= MT_V6X_F16_PACKERS) {
        return false;
    }
    if (atomic_compare_exchange_strong_explicit(&c->next_pack_g, &g, g + 1u,
                                                memory_order_acq_rel, memory_order_acquire)) {
        if (c->ffn16) {
            atomic_fetch_add_explicit(&c->f16_packers, 1u, memory_order_relaxed);
            MT_S_TIMED(ith, MT_S_T_PACK, mt_v6x_ffn_pack_any(c, g, ith); mt_v6x_f16_fill_rg(c, g));
            atomic_fetch_sub_explicit(&c->f16_packers, 1u, memory_order_relaxed);
        } else {
            MT_S_TIMED(ith, MT_S_T_PACK, mt_v6x_pack_one_rg(c, g, ith));
        }
        mt_v6x_syncht();
        atomic_fetch_add_explicit(&c->tile_packed[g >> 4], 1u, memory_order_release);
        return true;
    }
    return false;
}

static inline bool mt_v6x_try_fin_one_async(mt_v6x_ctx_t *c, uint32_t *p_hint, uint32_t ith) {
    (void)ith;
    if (atomic_load_explicit(&c->fin_done_cnt, memory_order_acquire) >=
        atomic_load_explicit(&c->fin_ready_cnt, memory_order_acquire)) {
        return false;
    }
    uint32_t h = *p_hint;
    while (h < c->mt && atomic_load_explicit(&c->tile_fin_done[h], memory_order_acquire) >= 4u) {
        ++h;
    }
    *p_hint = h;
    for (uint32_t t = h; t < c->mt; ++t) {
        unsigned int st = atomic_load_explicit(&c->tile_fin_state[t], memory_order_acquire);
        if (st >= 4u) continue;
        if (atomic_compare_exchange_strong_explicit(&c->tile_fin_state[t], &st, st + 1u,
                                                    memory_order_acq_rel, memory_order_acquire)) {
            MT_S_TIMED(ith, MT_S_T_FIN, mt_v6x_postnorm_finalize_tile(c, t, st, 4u));
            mt_v6x_syncht();
            const uint32_t dn = atomic_fetch_add_explicit(&c->tile_fin_done[t], 1u, memory_order_acq_rel) + 1u;
            if (dn == 4u) {
                if (!c->plan.ws_1pass) {
                    const uint32_t ysl = (uint32_t)c->vy_slot_lut[t];
                    atomic_store_explicit(&c->vy_slot_allowed_tile[ysl],
                                          t + c->vy_slots, memory_order_release);
                }
                atomic_fetch_add_explicit(&c->fin_done_cnt, 1u, memory_order_release);
            }
            return true;
        }
    }
    return false;
}

static void mt_v6x_async_hvx_main(uint32_t ith, uint32_t nth, void *arg) {
    mt_v6x_ctx_t *c = (mt_v6x_ctx_t *)arg;
    (void)nth;
    const uint32_t n_emit   = c->n_emit_chunks;
    const bool is_postnorm  = (c->d->epi_mode == MT_V6X_EPI_POSTNORM_RES_F16);
    const bool is_bf16rot   = (c->d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT);
    const bool need_as_jobs = c->use_2bank;
    const HVX_Vector v_lut  = c->is_nf4 ? *(const HVX_Vector *)c->lut_128b : Q6_V_vzero();
    uint32_t cur_job  = 0u;
    uint32_t cur_lut  = 0u;
    uint32_t cur_as   = 0u;
    uint32_t fin_hint = 0u;

    for (;;) {
        if (c->is_nf4) {
            const uint32_t done_s = atomic_load_explicit(&c->lut_done_seq, memory_order_acquire);
            if (cur_lut < done_s) cur_lut = done_s;
            bool did_lut = false;
            while (cur_lut < atomic_load_explicit(&c->lut_pub, memory_order_acquire)) {
                mt_v6x_lut_job_t *lq = &c->lut_jobs[cur_lut & MT_V6X_LUT_RING_MASK];
                unsigned int st = atomic_load_explicit(&lq->state, memory_order_acquire);
                if ((st >> MT_V6X_ABSSUM_UNIT_BITS) != cur_lut) {
                    ++cur_lut;
                    continue;
                }
                const uint32_t u     = st & MT_V6X_ABSSUM_UNIT_MASK;
                const uint32_t tot_u = (uint32_t)lq->total;
                if (u >= tot_u) {
                    ++cur_lut;
                    continue;
                }
                if (!atomic_compare_exchange_strong_explicit(
                        &lq->state, &st, st + 1u, memory_order_acq_rel, memory_order_acquire)) {
                    continue;
                }
                const uint32_t g_cnt  = (uint32_t)lq->g_cnt;
                const uint32_t g_base = (uint32_t)lq->g_base;
                const uint32_t g_rem  = (uint32_t)lq->g_rem;
                const uint32_t bb_u   = (uint32_t)lq->bbuf;
                const uint32_t m_idx  = (u >= g_cnt) ? 1u : 0u;
                const uint32_t g      = (m_idx == 0u) ? u : (u - g_cnt);
                const uint32_t j0     = g * g_base + MT_V6X_MIN(g, g_rem);
                const uint32_t cnt    = g_base + ((g < g_rem) ? 1u : 0u);
                mt_v6x_unpack_nf4_inplace_hvx(c->vb[bb_u][m_idx] + (size_t)j0 * (size_t)c->kt * 1024u,
                                              cnt * c->kt, v_lut);
                mt_v6x_syncht();
                atomic_fetch_add_explicit(&lq->done, 1u, memory_order_release);
                did_lut = true;
                break;
            }
            if (did_lut) continue;
        }
        if (need_as_jobs) {
            const uint32_t done_as = atomic_load_explicit(&c->abssum_done_seq, memory_order_acquire);
            if (cur_as < done_as) cur_as = done_as;
            bool did_as = false;
            while (cur_as < atomic_load_explicit(&c->abssum_pub, memory_order_acquire)) {
                mt_v6x_abssum_job_t *aj = &c->abssum_jobs[cur_as & MT_V6X_ABSSUM_RING_MASK];
                unsigned int st = atomic_load_explicit(&aj->state, memory_order_acquire);
                if ((st >> MT_V6X_ABSSUM_UNIT_BITS) != cur_as) {
                    ++cur_as;
                    continue;
                }
                const uint32_t u     = st & MT_V6X_ABSSUM_UNIT_MASK;
                const uint32_t tot_u = (uint32_t)aj->total;
                if (u >= tot_u) {
                    ++cur_as;
                    continue;
                }
                if (!atomic_compare_exchange_strong_explicit(
                        &aj->state, &st, st + 1u, memory_order_acq_rel, memory_order_acquire)) {
                    continue;
                }
                const uint32_t ch_u  = (uint32_t)aj->ch;
                const uint32_t bn_u  = (uint32_t)aj->bn_cur;
                const uint32_t bb_u  = (uint32_t)aj->bbuf;
                const bool     cp_u  = (aj->copy_only != 0u);
                const uint32_t m_idx = (u >= bn_u) ? 1u : 0u;
                const uint32_t pj    = (m_idx == 0u) ? u : (u - bn_u);
                if (cp_u) {
                    mt_v6x_copy_vh_col_tile_hvx(c, ch_u, bb_u, m_idx, pj);
                } else {
                    mt_v6x_abssum_col_tile_hvx(c, ch_u, bb_u, m_idx, pj);
                }
                mt_v6x_syncht();
                atomic_fetch_add_explicit(&aj->done, 1u, memory_order_release);
                did_as = true;
                break;
            }
            if (did_as) continue;
        }
        const uint32_t pub = atomic_load_explicit(&c->vc_pub, memory_order_acquire);
        if ((pub + 1u) < (cur_job + c->plan.vc_depth)) {
            if (mt_v6x_try_pack_one_async(c, ith)) continue;
        }
        bool did_vc = false;
        while (cur_job < atomic_load_explicit(&c->vc_pub, memory_order_acquire)) {
            mt_v6x_vc_job_t *j = &c->jobs[cur_job];
            const uint32_t tot_units = (uint32_t)j->ntiles * 4u;
            const uint32_t u = atomic_fetch_add_explicit(&j->taken, 1u, memory_order_relaxed);
            if (u >= tot_units) { ++cur_job; continue; }
            const uint32_t pos  = u >> 2;
            const uint32_t sub  = u & 3u;
            const uint32_t tile = (uint32_t)j->tile0 + pos;
            if (is_postnorm && !c->plan.ws_1pass) {
                const uint32_t ysl = (uint32_t)c->vy_slot_lut[tile];
                while (tile > atomic_load_explicit(&c->vy_slot_allowed_tile[ysl], memory_order_acquire)) {
                    if (!mt_v6x_try_fin_one_async(c, &fin_hint, ith)) {
                        asm volatile("pause(#16)\n" ::: "memory");
                    }
                }
            }
            if (c->ffn16 && (j->flags & MT_V6X_JOB_IS_4BANK) == 0u) {
                MT_S_TIMED(ith, MT_S_T_DRAIN, mt_v6x_drain_ffn16(c, j, pos, sub));
            } else {
                MT_S_TIMED(ith, MT_S_T_DRAIN, mt_v6x_drain_vc_tile(c, j, pos, sub * 4u, sub * 4u + 4u, 1u));
            }
            if (is_bf16rot) {
                const bool step4 = c->ffn16 && (j->flags & MT_V6X_JOB_IS_4BANK) == 0u;
                const size_t rb = (size_t)c->N * 2u;
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t r0 = tile * 64u + (step4 ? (sub + 4u * i) : (sub * 4u + i)) * 4u;
                    if (r0 < c->M) mt_s_clean_box((const uint8_t *)c->d->c_ptr + (size_t)r0 * rb + (size_t)j->n_tile0 * 64u,
                                                  (uint32_t)j->bn_cur * 64u, MT_V6X_MIN(4u, c->M - r0), rb);
                }
            }
            if (is_postnorm || c->ffn16 || ((j->flags & MT_V6X_JOB_IS_4BANK) != 0u)) {
                mt_v6x_syncht();
            } else {
                asm volatile("barrier" ::: "memory");
            }
            const uint32_t done_now = atomic_fetch_add_explicit(&j->done, 1u, memory_order_acq_rel) + 1u;
            if (done_now == tot_units) {
                atomic_store_explicit(&c->ring_busy[j->ring_b], 0u, memory_order_release);
                if ((j->flags & MT_V6X_JOB_PAIRED_HOLD) != 0u) {
                    atomic_fetch_sub_explicit(&c->hold_busy[j->hold_b], 1u, memory_order_release);
                }
                if ((j->flags & MT_V6X_JOB_HOT_WAVE) != 0u) {
                    atomic_fetch_sub_explicit(&c->hot_wave_busy[j->hot_b], 1u, memory_order_release);
                }
            }
            if (is_postnorm || is_bf16rot) {
                const uint32_t cd = atomic_fetch_add_explicit(&c->tile_sub_done[tile], 1u, memory_order_acq_rel) + 1u;
                if (cd == 4u * n_emit) {
                    if (is_postnorm) {
                        atomic_store_explicit(&c->tile_fin_state[tile], 0u, memory_order_release);
                        atomic_fetch_add_explicit(&c->fin_ready_cnt, 1u, memory_order_release);
                    } else if (is_bf16rot) {
                        mt_v6x_ffn_finalize_minmax_tile(c, tile);
                    }
                }
            }
            did_vc = true;
            break;
        }
        if (did_vc) continue;
        if (mt_v6x_try_pack_one_async(c, ith)) continue;
        if (is_postnorm && mt_v6x_try_fin_one_async(c, &fin_hint, ith)) continue;
        if (cur_job >= atomic_load_explicit(&c->vc_all_done, memory_order_acquire) &&
            (!is_postnorm || atomic_load_explicit(&c->fin_done_cnt, memory_order_acquire) >= c->mt)) {
            break;
        }
        MT_S_TIMED(ith, MT_S_T_IDLE, asm volatile("pause(#64)\n" ::: "memory"));
    }

    mt_v6x_syncht();
}

#include "hf_v6x_stream.h"

typedef struct {
    mt_v6x_ctx_t   *c;
    uint32_t        w_base;
    uint32_t        w_end;
    uint32_t        ch;
    uint32_t        b_buf;
    uint32_t        bn_cur;
    mt_v6x_vc_job_t job;
} mt_v6x_coop_arg_t;

static void mt_v6x_coop_pack_wave(uint32_t ith, uint32_t nth, void *arg) {
    const mt_v6x_coop_arg_t *ca = (const mt_v6x_coop_arg_t *)arg;
    const uint32_t g0 = ca->w_base * 16u;
    const uint32_t g1 = ca->w_end  * 16u;
    for (uint32_t g = g0 + ith; g < g1; g += nth) {
        mt_v6x_pack_one_rg(ca->c, g, ith);
    }
    mt_v6x_syncht();
}

static void mt_v6x_coop_unpack_nf4(uint32_t ith, uint32_t nth, void *arg) {
    const mt_v6x_coop_arg_t *ca = (const mt_v6x_coop_arg_t *)arg;
    const mt_v6x_ctx_t *c = ca->c;
    const HVX_Vector v_lut = *(const HVX_Vector *)c->lut_128b;
    const uint32_t g_cnt  = mt_v6x_nf4_group_count(ca->bn_cur, c->nw);
    const uint32_t g_base = mt_v6x_udiv32(ca->bn_cur, g_cnt);
    const uint32_t g_rem  = ca->bn_cur - g_base * g_cnt;
    const uint32_t tot    = c->nw * g_cnt;
    for (uint32_t u = ith; u < tot; u += nth) {
        const uint32_t m_idx = (u >= g_cnt) ? 1u : 0u;
        const uint32_t g     = (m_idx == 0u) ? u : (u - g_cnt);
        const uint32_t j0    = g * g_base + MT_V6X_MIN(g, g_rem);
        const uint32_t cnt   = g_base + ((g < g_rem) ? 1u : 0u);
        mt_v6x_unpack_nf4_inplace_hvx(c->vb[ca->b_buf][m_idx] + (size_t)j0 * (size_t)c->kt * 1024u,
                                      cnt * c->kt, v_lut);
    }
    mt_v6x_syncht();
}

static void mt_v6x_coop_abssum_chunk(uint32_t ith, uint32_t nth, void *arg) {
    const mt_v6x_coop_arg_t *ca = (const mt_v6x_coop_arg_t *)arg;
    const mt_v6x_ctx_t *c = ca->c;
    const uint32_t tot = c->nw * ca->bn_cur;
    for (uint32_t u = ith; u < tot; u += nth) {
        const uint32_t m_idx = (u >= ca->bn_cur) ? 1u : 0u;
        const uint32_t pj    = (m_idx == 0u) ? u : (u - ca->bn_cur);
        mt_v6x_abssum_col_tile_hvx(c, ca->ch, ca->b_buf, m_idx, pj);
    }
}

static void mt_v6x_coop_copy_vh_chunk(uint32_t ith, uint32_t nth, void *arg) {
    const mt_v6x_coop_arg_t *ca = (const mt_v6x_coop_arg_t *)arg;
    const mt_v6x_ctx_t *c = ca->c;
    const uint32_t tot = c->nw * ca->bn_cur;
    for (uint32_t u = ith; u < tot; u += nth) {
        const uint32_t m_idx = (u >= ca->bn_cur) ? 1u : 0u;
        const uint32_t pj    = (m_idx == 0u) ? u : (u - ca->bn_cur);
        mt_v6x_copy_vh_col_tile_hvx(c, ca->ch, ca->b_buf, m_idx, pj);
    }
}

static void mt_v6x_coop_drain_job(uint32_t ith, uint32_t nth, void *arg) {
    const mt_v6x_coop_arg_t *ca = (const mt_v6x_coop_arg_t *)arg;
    const mt_v6x_ctx_t *c = ca->c;
    const mt_v6x_vc_job_t *j = &ca->job;
    const uint32_t tot_rg = (uint32_t)j->ntiles * 16u;
    for (uint32_t w = ith; w < tot_rg; w += nth) {
        const uint32_t pos = w >> 4;
        const uint32_t rg  = w & 15u;
        mt_v6x_drain_vc_tile(c, j, pos, rg, rg + 1u, 1u);
    }
    mt_v6x_syncht();
}

static void mt_v6x_coop_finalize_wave(uint32_t ith, uint32_t nth, void *arg) {
    const mt_v6x_coop_arg_t *ca = (const mt_v6x_coop_arg_t *)arg;
    const mt_v6x_ctx_t *c = ca->c;
    for (uint32_t tile = ca->w_base; tile < ca->w_end; ++tile) {
        if (c->d->epi_mode == MT_V6X_EPI_POSTNORM_RES_F16) {
            mt_v6x_postnorm_finalize_tile(c, tile, ith, nth);
        } else if (c->d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT && ith == 0u) {
            mt_v6x_ffn_finalize_minmax_tile(c, tile);
        }
    }
    mt_v6x_syncht();
}

static inline void mt_v6x_coop_exec_one(mt_v6x_ctx_t *c, mt_v6x_coop_arg_t *ca,
                                        uint32_t b_buf, uint32_t ch, uint32_t n_tile0, uint32_t pj0,
                                        uint32_t t0, uint32_t ntiles, uint32_t bn_hmx, uint32_t bn_job,
                                        uint32_t hold_b, uint32_t w_base,
                                        bool is_last_sub, bool is_4b, bool is_paired, uint32_t *p_rb) {
    const uint32_t rb      = *p_rb;
    const uint32_t hmx_nt0 = is_paired ? (n_tile0 + 1u) : n_tile0;
    uint64_t th0 = mt_v6x_pcycles();
    mt_v6x_hmx_exec_microbatch_ex(c, b_buf, hmx_nt0, pj0, t0, ntiles, bn_hmx, rb, is_4b);
    if (c->protob_hot && c->nw == 1u) {
        const uint32_t hot_pj0 = is_paired ? 0u : pj0;
        const uint32_t hb_c    = c->plan.use_hot_wave ? 0u : rb;
        mt_v6x_hmx_exec_hot_f16(c, b_buf, hot_pj0, t0, ntiles, bn_job, c->vc_hot[hb_c]);
    }
    mt_v6x_syncht();
    c->hmx_pcycles += (mt_v6x_pcycles() - th0);

    ca->job.ch      = (uint16_t)ch;
    ca->job.n_tile0 = (uint16_t)n_tile0;
    ca->job.tile0   = (uint16_t)t0;
    ca->job.ntiles  = (uint16_t)ntiles;
    ca->job.ring_b  = (uint16_t)rb;
    ca->job.bn_cur  = (uint16_t)bn_job;
    ca->job.hold_b  = (uint16_t)hold_b;
    ca->job.w_base  = (uint16_t)w_base;
    ca->job.hot_b   = (uint16_t)(c->plan.use_hot_wave ? 0u : rb);
    ca->job.flags   = (uint16_t)((is_last_sub ? MT_V6X_JOB_LAST_CH : 0u)
                               | (is_4b ? MT_V6X_JOB_IS_4BANK : 0u)
                               | (is_paired ? MT_V6X_JOB_PAIRED_HOLD : 0u));

    uint64_t te0 = mt_v6x_pcycles();
    c->env->run_hvx(c->env, mt_v6x_coop_drain_job, ca);
    c->epi_pcycles += (mt_v6x_pcycles() - te0);
    *p_rb = (rb + 1u == c->plan.vc_depth) ? 0u : (rb + 1u);
}

static void mt_v6x_run_ws1pass_cooperative(mt_v6x_ctx_t *c) {
    const uint32_t C       = c->plan.n_chunks;
    const uint32_t va_half = c->plan.vc_m;
    const uint32_t vc_bn   = c->plan.vc_bn;
    uint32_t dma_cnt       = 0u;
    uint32_t rb            = 0u;

    for (uint32_t ch = 0u; ch < C; ++ch) {
        const uint32_t n0     = ch * c->plan.bn;
        const uint32_t bn_cur = MT_V6X_MIN(c->plan.bn, c->nt - n0);
        mt_v6x_coop_arg_t ca;
        memset(&ca, 0, sizeof(ca));
        ca.c = c; ca.ch = ch; ca.b_buf = 0u; ca.bn_cur = bn_cur;

        uint64_t td0 = mt_v6x_pcycles();
        mt_v6x_load_weight_chunk(c, ch, 0u, &dma_cnt, false);
        c->dma_pcycles += (mt_v6x_pcycles() - td0);
        if (c->is_nf4) {
            c->env->run_hvx(c->env, mt_v6x_coop_unpack_nf4, &ca);
        }
        if (c->use_2bank) {
            c->env->run_hvx(c->env, c->vh_prebaked ? mt_v6x_coop_copy_vh_chunk : mt_v6x_coop_abssum_chunk, &ca);
        }

        for (uint32_t t0 = 0u; t0 < c->mt; t0 += va_half) {
            const uint32_t ntiles = MT_V6X_MIN(va_half, c->mt - t0);
            if (ch == 0u) {
                ca.w_base = t0; ca.w_end = t0 + ntiles;
                uint64_t tp0 = mt_v6x_pcycles();
                c->env->run_hvx(c->env, mt_v6x_coop_pack_wave, &ca);
                c->pack_pcycles += (mt_v6x_pcycles() - tp0);
            } else {
                uint64_t ta0 = mt_v6x_pcycles();
                mt_v6x_load_act_chunk(c, t0, ntiles, &dma_cnt, false);
                c->dma_pcycles += (mt_v6x_pcycles() - ta0);
            }

            bool any_exact = false;
            if (c->use_2bank) {
                for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                    if (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_relaxed) != 0u) {
                        any_exact = true;
                        if (ch == 0u) ++c->exact32_fallback_tiles;
                    }
                }
            }
            for (uint32_t j0 = 0u; j0 < bn_cur; j0 += vc_bn) {
                const uint32_t bn_sub      = MT_V6X_MIN(vc_bn, bn_cur - j0);
                const bool     is_last_sub = (ch + 1u == C) && (j0 + bn_sub >= bn_cur);
                if (!c->use_2bank) {
                    mt_v6x_coop_exec_one(c, &ca, 0u, ch, n0 + j0, j0, t0, ntiles, bn_sub, bn_sub,
                                         0u, 0u, is_last_sub, true, false, &rb);
                } else if (!any_exact) {
                    mt_v6x_coop_exec_one(c, &ca, 0u, ch, n0 + j0, j0, t0, ntiles, bn_sub, bn_sub,
                                         0u, 0u, is_last_sub, false, false, &rb);
                } else {
                    for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                        const bool fb = (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_relaxed) != 0u);
                        mt_v6x_coop_exec_one(c, &ca, 0u, ch, n0 + j0, j0, t0 + ti, 1u, bn_sub, bn_sub,
                                             0u, 0u, is_last_sub, fb, false, &rb);
                    }
                }
            }
        }
    }

    if (c->d->epi_mode == MT_V6X_EPI_POSTNORM_RES_F16 ||
        c->d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT) {
        mt_v6x_coop_arg_t caf;
        memset(&caf, 0, sizeof(caf));
        caf.c = c; caf.w_base = 0u; caf.w_end = c->mt;
        uint64_t tf0 = mt_v6x_pcycles();
        c->env->run_hvx(c->env, mt_v6x_coop_finalize_wave, &caf);
        c->epi_pcycles += (mt_v6x_pcycles() - tf0);
    }
}

static void mt_v6x_run_cooperative(mt_v6x_ctx_t *c) {
    if (c->plan.ws_1pass) {
        mt_v6x_run_ws1pass_cooperative(c);
        return;
    }

    const uint32_t C     = c->plan.n_chunks;
    const uint32_t slots = c->plan.slots;
    const uint32_t vc_m  = c->plan.vc_m;
    const uint32_t vc_bn = c->plan.vc_bn;
    uint32_t dma_cnt     = 0u;
    uint32_t rb          = 0u;

    if (c->plan.weight_res) {
        uint64_t t0 = mt_v6x_pcycles();
        mt_v6x_load_weight_chunk(c, 0u, 0u, &dma_cnt, false);
        c->dma_pcycles += (mt_v6x_pcycles() - t0);
        if (c->is_nf4) {
            mt_v6x_coop_arg_t ca_l;
            memset(&ca_l, 0, sizeof(ca_l));
            ca_l.c = c; ca_l.b_buf = 0u; ca_l.bn_cur = c->nt;
            c->env->run_hvx(c->env, mt_v6x_coop_unpack_nf4, &ca_l);
        }
        if (c->use_2bank) {
            mt_v6x_coop_arg_t ca0;
            memset(&ca0, 0, sizeof(ca0));
            ca0.c = c; ca0.ch = 0u; ca0.b_buf = 0u; ca0.bn_cur = c->nt;
            c->env->run_hvx(c->env, c->vh_prebaked ? mt_v6x_coop_copy_vh_chunk : mt_v6x_coop_abssum_chunk, &ca0);
        }
    } else if (c->use_2bank && c->plan.vh_resident && c->vh_prebaked) {
        mt_v6x_coop_arg_t ca0;
        memset(&ca0, 0, sizeof(ca0));
        ca0.c = c; ca0.ch = 0u; ca0.b_buf = 0u; ca0.bn_cur = c->nt;
        c->env->run_hvx(c->env, mt_v6x_coop_copy_vh_chunk, &ca0);
    }

    for (uint32_t w_base = 0u; w_base < c->mt; w_base += slots) {
        const uint32_t w_end = MT_V6X_MIN(w_base + slots, c->mt);
        mt_v6x_coop_arg_t ca;
        memset(&ca, 0, sizeof(ca));
        ca.c = c; ca.w_base = w_base; ca.w_end = w_end;

        uint64_t tp0 = mt_v6x_pcycles();
        c->env->run_hvx(c->env, mt_v6x_coop_pack_wave, &ca);
        c->pack_pcycles += (mt_v6x_pcycles() - tp0);

        for (uint32_t ch = 0u; ch < C; ++ch) {
            const uint32_t n0     = ch * c->plan.bn;
            const uint32_t bn_cur = MT_V6X_MIN(c->plan.bn, c->nt - n0);
            const uint32_t b_buf  = c->plan.weight_res ? 0u : (ch & 1u);

            if (!c->plan.weight_res) {
                const bool have_vh_ddr = c->use_2bank && (c->vh_prebaked || w_base > 0u);
                uint64_t td0 = mt_v6x_pcycles();
                mt_v6x_load_weight_chunk(c, ch, b_buf, &dma_cnt, false);
                c->dma_pcycles += (mt_v6x_pcycles() - td0);
                if (c->is_nf4) {
                    ca.b_buf = b_buf; ca.bn_cur = bn_cur;
                    c->env->run_hvx(c->env, mt_v6x_coop_unpack_nf4, &ca);
                }
                if (c->use_2bank) {
                    if (!have_vh_ddr) {
                        ca.ch = ch; ca.b_buf = b_buf; ca.bn_cur = bn_cur;
                        c->env->run_hvx(c->env, mt_v6x_coop_abssum_chunk, &ca);
                    } else if (!c->plan.vh_resident) {
                        ca.ch = ch; ca.b_buf = b_buf; ca.bn_cur = bn_cur;
                        c->env->run_hvx(c->env, mt_v6x_coop_copy_vh_chunk, &ca);
                    }
                }
            }

            if (c->plan.use_paired_hold) {
                const bool     do_even_hold = ((ch & 1u) == 0u) && (ch + 1u < C);
                const bool     do_odd_pair  = ((ch & 1u) != 0u);
                const uint32_t hb           = (ch >> 1) & 1u;

                if (do_even_hold) {
                    uint32_t t = w_base;
                    while (t < w_end) {
                        const bool fb = (!c->use_2bank) ||
                                        (atomic_load_explicit(&c->tile_exact32[t], memory_order_relaxed) != 0u);
                        if (ch == 0u && c->use_2bank && fb) ++c->exact32_fallback_tiles;
                        uint32_t t_end = t + 1u;
                        while (t_end < w_end) {
                            const bool fb2 = (!c->use_2bank) ||
                                             (atomic_load_explicit(&c->tile_exact32[t_end], memory_order_relaxed) != 0u);
                            if (fb2 != fb) break;
                            if (ch == 0u && c->use_2bank && fb2) ++c->exact32_fallback_tiles;
                            ++t_end;
                        }
                        uint64_t th0 = mt_v6x_pcycles();
                        mt_v6x_hmx_exec_even_hold_run(c, b_buf, ch, w_base, t, t_end - t, hb, fb);
                        c->hmx_pcycles += (mt_v6x_pcycles() - th0);
                        t = t_end;
                    }
                    mt_v6x_syncht();
                } else if (do_odd_pair) {
                    const bool is_last_sub = (ch + 1u == C);
                    for (uint32_t t0 = w_base; t0 < w_end; t0 += vc_m) {
                        const uint32_t ntiles = MT_V6X_MIN(vc_m, w_end - t0);
                        bool any_exact = false;
                        if (c->use_2bank) {
                            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                if (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_relaxed) != 0u) {
                                    any_exact = true;
                                }
                            }
                        }
                        if (!c->use_2bank) {
                            mt_v6x_coop_exec_one(c, &ca, b_buf, ch, ch - 1u, 0u, t0, ntiles, 1u, 2u,
                                                 hb, w_base, is_last_sub, true, true, &rb);
                        } else if (!any_exact) {
                            mt_v6x_coop_exec_one(c, &ca, b_buf, ch, ch - 1u, 0u, t0, ntiles, 1u, 2u,
                                                 hb, w_base, is_last_sub, false, true, &rb);
                        } else {
                            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                const bool fb = (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_relaxed) != 0u);
                                mt_v6x_coop_exec_one(c, &ca, b_buf, ch, ch - 1u, 0u, t0 + ti, 1u, 1u, 2u,
                                                     hb, w_base, is_last_sub, fb, true, &rb);
                            }
                        }
                    }
                } else {
                    const bool is_last_sub = (ch + 1u == C);
                    for (uint32_t t0 = w_base; t0 < w_end; t0 += vc_m) {
                        const uint32_t ntiles = MT_V6X_MIN(vc_m, w_end - t0);
                        bool any_exact = false;
                        if (c->use_2bank) {
                            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                if (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_relaxed) != 0u) {
                                    any_exact = true;
                                    if (ch == 0u) ++c->exact32_fallback_tiles;
                                }
                            }
                        }
                        if (!c->use_2bank) {
                            mt_v6x_coop_exec_one(c, &ca, b_buf, ch, ch, 0u, t0, ntiles, 1u, 1u,
                                                 0u, w_base, is_last_sub, true, false, &rb);
                        } else if (!any_exact) {
                            mt_v6x_coop_exec_one(c, &ca, b_buf, ch, ch, 0u, t0, ntiles, 1u, 1u,
                                                 0u, w_base, is_last_sub, false, false, &rb);
                        } else {
                            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                const bool fb = (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_relaxed) != 0u);
                                mt_v6x_coop_exec_one(c, &ca, b_buf, ch, ch, 0u, t0 + ti, 1u, 1u, 1u,
                                                     0u, w_base, is_last_sub, fb, false, &rb);
                            }
                        }
                    }
                }
            } else {
                for (uint32_t j0 = 0u; j0 < bn_cur; j0 += vc_bn) {
                    const uint32_t bn_sub      = MT_V6X_MIN(vc_bn, bn_cur - j0);
                    const bool     is_last_sub = (ch + 1u == C) && (j0 + bn_sub >= bn_cur);
                    for (uint32_t t0 = w_base; t0 < w_end; t0 += vc_m) {
                        const uint32_t ntiles = MT_V6X_MIN(vc_m, w_end - t0);
                        bool any_exact = false;
                        if (c->use_2bank) {
                            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                if (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_relaxed) != 0u) {
                                    any_exact = true;
                                    if (ch == 0u && j0 == 0u) ++c->exact32_fallback_tiles;
                                }
                            }
                        }
                        if (!c->use_2bank) {
                            mt_v6x_coop_exec_one(c, &ca, b_buf, ch, n0 + j0, j0, t0, ntiles, bn_sub, bn_sub,
                                                 0u, w_base, is_last_sub, true, false, &rb);
                        } else if (!any_exact) {
                            mt_v6x_coop_exec_one(c, &ca, b_buf, ch, n0 + j0, j0, t0, ntiles, bn_sub, bn_sub,
                                                 0u, w_base, is_last_sub, false, false, &rb);
                        } else {
                            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                const bool fb = (atomic_load_explicit(&c->tile_exact32[t0 + ti], memory_order_relaxed) != 0u);
                                mt_v6x_coop_exec_one(c, &ca, b_buf, ch, n0 + j0, j0, t0 + ti, 1u, bn_sub, bn_sub,
                                                     0u, w_base, is_last_sub, fb, false, &rb);
                            }
                        }
                    }
                }
            }
        }

        if (c->d->epi_mode == MT_V6X_EPI_POSTNORM_RES_F16 ||
            c->d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT) {
            uint64_t tf0 = mt_v6x_pcycles();
            c->env->run_hvx(c->env, mt_v6x_coop_finalize_wave, &ca);
            c->epi_pcycles += (mt_v6x_pcycles() - tf0);
        }
    }
}

static uint64_t mt_v6x_estimate_act_ddr_bytes(const mt_v6x_ctx_t *c) {
    const mt_v6x_desc_t *d = c->d;
    const uint64_t M = (uint64_t)c->M, N = (uint64_t)c->N, K = (uint64_t)c->K;
    uint64_t a_in = 0ULL;
    if (d->pro_mode == MT_V6X_PRO_RAW_F32 || d->pro_mode == MT_V6X_PRO_FUSED_OP70_F32) {
        a_in = M * K * 4ULL;
    } else {
        a_in = M * K * 2ULL;
    }
    uint64_t ws_a_u8 = 0ULL;
    if (c->plan.ws_1pass && c->plan.n_chunks > 1u) {

        ws_a_u8 = (uint64_t)c->plan.n_chunks * (uint64_t)c->mt * (uint64_t)c->plan.va_slot_b;
    }
    uint64_t c_io = 0ULL;
    switch (d->epi_mode) {
    case MT_V6X_EPI_LINEAR_F32:
        c_io = M * N * 4ULL;
        break;
    case MT_V6X_EPI_LINEAR_F16:
    case MT_V6X_EPI_LINEAR_BF16:
    case MT_V6X_EPI_QKV_NORM_ROPE_F16:
    case MT_V6X_EPI_FFN_SWIGLU_BF16ROT:
    case MT_V6X_EPI_FFN_SWIGLU_F16:
        c_io = M * N * 2ULL;
        break;
    case MT_V6X_EPI_GATE_RES_F16:
        c_io = 2ULL * M * N * (c->x_is_f32 ? 4ULL : 2ULL);
        break;
    case MT_V6X_EPI_POSTNORM_RES_F16:
        c_io = 2ULL * M * N * (c->x_is_f32 ? 4ULL : 2ULL)
             + (c->plan.use_vy_vtcm ? 0ULL : (2ULL * M * N * 2ULL));
        break;
    default:
        c_io = M * N * 2ULL;
        break;
    }
    const uint64_t hot_io = c->protob_hot ? (M * (uint64_t)c->k_hot * 4ULL) : 0ULL;
    return a_in + ws_a_u8 + c_io + hot_io;
}

static uint32_t mt_v6x_f16_try_relax = MT_V6X_F16_RELAX;

static int mt_v6x_run(mt_v6x_env_t *env, const mt_v6x_desc_t *d, mt_v6x_stats_t *st) {
    if (!env || !d || !env->vtcm_base || !env->run_hvx) return -1;
    if (!d->M || !d->N || !d->K || d->M > MT_V6X_MAX_ROWS || d->K > MT_V6X_MAX_K) return -2;
    if ((d->K & 127u) != 0u || (d->N & 31u) != 0u || env->n_hvx == 0u || env->n_hvx > MT_V6X_MAX_W) return -3;
    if (!d->a_ptr || !d->w0 || !d->col_scale0 || !d->c_ptr) return -4;

    const bool is_ffn = (d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT ||
                         d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_F16);
    const bool is_postnorm = (d->epi_mode == MT_V6X_EPI_POSTNORM_RES_F16);
    if (is_ffn && (!d->w1 || !d->col_scale1)) return -5;
    if (d->epi_mode == MT_V6X_EPI_QKV_NORM_ROPE_F16) {
        const uint32_t qkv_stride = (d->qkv_m_stride != 0u) ? d->qkv_m_stride : d->M;
        if (!d->n_heads || d->head_dim != 128u || d->N != 3u * d->n_heads * 128u ||
            !d->qn_w || !d->kn_w || !d->pe_cs || !d->k_out_f16 || !d->v_out_f16 ||
            d->qkv_row_offset > qkv_stride || (d->qkv_row_offset + d->M) > qkv_stride) return -6;
    }
    const bool x_is_f32 = ((d->flags & MT_V6X_FLAG_X_IS_F32) != 0u);
    if ((d->epi_mode == MT_V6X_EPI_GATE_RES_F16 || is_postnorm) &&
        ((!d->x_res_f16 && !(x_is_f32 && d->x_res_f32)) || !d->post_eff_w)) return -7;
    if ((d->pro_mode == MT_V6X_PRO_FUSED_OP70_F16 ||
         d->pro_mode == MT_V6X_PRO_FUSED_OP70_F32 ||
         d->pro_mode == MT_V6X_PRO_FUSED_OP70_BF16) &&
        !d->op70_eff_w) return -8;

    const bool protob_hot = ((d->flags & MT_V6X_FLAG_PROTOB_HOT64) != 0u);
    const uint32_t k_hot  = protob_hot ? (d->k_hot ? d->k_hot : 64u) : 0u;
    if (protob_hot) {
        if ((k_hot & 63u) != 0u || k_hot == 0u || k_hot > 256u) return -16;
        if (is_ffn) {
            if (!d->hot_act_f32 || k_hot > d->N) return -17;
        } else {
            if (!d->hot_act_f32 || !d->w_hot_fp16) return -18;
        }
    }

    const uint32_t nt = d->N >> 5;

    mt_v6x_plan_t plan;
    mt_s_setup_t  stream;
    mt_s_setup(env, d, &plan, &stream);
    const bool s_on = stream.kind != MT_S_OFF;
    const uint32_t mt = s_on ? stream.mt : ((d->M + 63u) >> 6);
    if (!s_on && ((d->flags & MT_V6X_FLAG_DUAL_U8) != 0u || d->w_fmt == MT_V6X_WFMT_A2_0X26)) return MT_V6X_RC_PASS;
    if (!s_on && !mt_v6x_plan_vtcm(d, env->vtcm_size, &plan)) return -9;

    uint8_t  *ws_au8 = NULL;
    uint16_t *ws_yst = NULL;
    if (plan.ws_1pass) {
        bool ws_ok = true;
        if (plan.n_chunks > 1u) {
            ws_au8 = mt_v6x_ws_ensure_au8((size_t)mt * plan.va_slot_b);
            if (!ws_au8) ws_ok = false;
        }
        if (ws_ok && is_postnorm) {
            const size_t yst_sz = (size_t)mt * 64u * (size_t)d->N * sizeof(uint16_t);
            ws_yst = mt_v6x_ws_ensure_yst(yst_sz);
            if (!ws_yst) {
                ws_ok = false;
            } else {
                const bool odd_tail = ((d->N & 63u) != 0u);
                if (mt_v6x_ws_pool.yst_l1d_dirty || odd_tail) {
                    mt_v6x_dccleaninva_range(ws_yst, yst_sz);
                    mt_v6x_syncht();
                }
                mt_v6x_ws_pool.yst_l1d_dirty = odd_tail;
            }
        }
        if (!ws_ok) {
            if (!mt_v6x_plan_vtcm_m_outer(d, env->vtcm_size, &plan)) return -9;
            ws_au8 = NULL;
            ws_yst = NULL;
        }
    }

    if (plan.vtcm_used > plan.vtcm_limit || plan.vtcm_used > MT_V6X_VTCM_HARD_CAP_B) return -10;
    if (is_postnorm && !plan.ws_1pass && !plan.use_vy_vtcm && !d->y_stage_f16) return -11;

    uint32_t n_emit_chunks = 0u;
    if (plan.use_paired_hold) {
        n_emit_chunks = (plan.n_chunks + 1u) >> 1;
    } else {
        for (uint32_t ch = 0u; ch < plan.n_chunks; ++ch) {
            const uint32_t n0 = ch * plan.bn;
            const uint32_t bn_cur = MT_V6X_MIN(plan.bn, nt - n0);
            n_emit_chunks += mt_v6x_udiv32(bn_cur + plan.vc_bn - 1u, plan.vc_bn);
        }
    }
    const uint32_t total_micro_jobs_worst = mt * n_emit_chunks;
    if (total_micro_jobs_worst > MT_V6X_MAX_JOBS) return -12;

    mt_v6x_ctx_t *c = &mt_v6x_global_ctx;
    if (is_ffn || s_on) {
        const size_t j0 = __builtin_offsetof(mt_v6x_ctx_t, jobs), j1 = j0 + sizeof(c->jobs);
        memset(c, 0, j0);
        memset((uint8_t *)c + j1, 0, sizeof(*c) - j1);
    } else {
        memset(c, 0, sizeof(*c));
    }
    mt_v6x_desc_t d_a2_local;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    if (s_on && stream.a2_wsum != NULL) {
        d_a2_local = *d;
        d_a2_local.col_wsum0 = stream.a2_wsum;
        d = &d_a2_local;
    }
#else
    (void)d_a2_local;
#endif
    c->env           = env;
    c->d             = d;
    c->plan          = plan;
    c->M             = d->M;
    c->N             = d->N;
    c->K             = d->K;
    c->mt            = mt;
    c->nt            = nt;
    c->kt            = d->K >> 5;
    c->nw            = is_ffn ? 2u : 1u;
    c->n_emit_chunks = n_emit_chunks;
    c->is_int4       = (d->w_fmt == MT_V6X_WFMT_INT4_1X);
    c->is_nf4        = (d->w_fmt == MT_V6X_WFMT_NF4_VLUT32);
    c->w_btb         = c->is_int4 ? 512u : 1024u;
    c->w_ddr_btb     = (c->is_int4 || c->is_nf4) ? 512u : 1024u;
    c->use_h32       = (d->flags & MT_V6X_FLAG_USE_H32) != 0u;
    c->use_swap      = (d->flags & MT_V6X_FLAG_USE_SWAPACC) != 0u;
    c->fp32_h32      = (d->flags & MT_V6X_FLAG_FP32_H32) != 0u;
    c->x_is_f32      = x_is_f32;
    c->x_is_bf16     = (!x_is_f32) && ((d->flags & MT_V6X_FLAG_X_IS_BF16) != 0u);
    c->protob_hot    = protob_hot;
    c->k_hot         = k_hot;
    c->kt_hot        = k_hot >> 5;
    c->use_2bank     = plan.use_2bank;
    c->a_u8_ddr      = ws_au8;
    c->y_stage_ws    = ws_yst;
    const uint32_t va_slots = plan.va_slots ? plan.va_slots : plan.slots;
    {
        uint32_t sl = 0u;
        for (uint32_t t = 0u; t < mt; ++t) {
            c->slot_lut[t] = (uint8_t)sl;
            if (++sl == va_slots) sl = 0u;
        }
    }

    c->vy_slots = s_on ? stream.vy : plan.slots;
    if (s_on) mt_s_bind(c, &stream);
    {
        uint32_t ysl = 0u;
        for (uint32_t t = 0u; t < mt; ++t) {
            c->vy_slot_lut[t] = (uint8_t)ysl;
            if (++ysl == c->vy_slots) ysl = 0u;
        }
    }

    c->ffn16 = d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT && c->use_2bank && !plan.ws_1pass &&
               (d->ffn_legacy & 1u) == 0u && (d->flags & MT_V6X_FLAG_NO_STAGGER) == 0u &&
               !env->is_sim_single_thread && (d->flags & MT_V6X_FLAG_COOP_SIM) == 0u &&
               env->hmx_start != NULL && env->hmx_wait != NULL &&
               d->col_wsum0 != NULL && d->col_wsum1 != NULL &&
               ((plan.bn | plan.vc_bn | nt) & 1u) == 0u && ((uintptr_t)d->c_ptr & 127u) == 0u &&
               (!protob_hot || (((uintptr_t)d->hot_act_f32 & 127u) == 0u)) &&
               mt_v6x_f16_try_relax != 0u && !mt_v6x_f16_banned(d->w0);
    c->f16_relax = mt_v6x_f16_try_relax;
    c->f16_roll  = c->ffn16 && (d->ffn_legacy & 2u) == 0u && !plan.weight_res && !plan.use_paired_hold &&
                   d->w_fmt == MT_V6X_WFMT_INT8 && plan.n_chunks >= 2u && plan.vc_bn == plan.bn &&
                   (env->dma_copy == NULL || (d->flags & MT_V6X_FLAG_HW_DMA_CHAIN) != 0u);
    c->f16_exec  = c->f16_roll && (d->ffn_legacy & 16u) == 0u && c->use_swap;
    c->f16_pair  = false;
    c->f16_pack_cap = c->f16_roll && (d->ffn_legacy & 32u) == 0u && env->n_hvx >= 4u;

    const uint32_t wkey = (uint32_t)d->w_fmt | (c->ffn16 ? 0x100u : 0u);

    if (c->use_2bank && !s_on) {
        const bool is_static = ((d->flags & MT_V6X_FLAG_B_STATIC) != 0u);
        bool hit0 = false, hit1 = true;
        c->wc[0] = mt_v6x_wcache_acquire(0u, d->w0, d->col_scale0, d->col_wsum0,
                                         d->N, d->K, wkey, d->lut16,
                                         is_static, NULL, &hit0);
        if (!c->wc[0]) return -14;
        c->vh_ddr[0]    = c->wc[0]->vh_ddr;
        c->col_sc_sh[0] = c->wc[0]->sc_sh;
        c->col_ws_sc[0] = c->wc[0]->ws_sc;
        if (c->nw > 1u) {
            c->wc[1] = mt_v6x_wcache_acquire(1u, d->w1, d->col_scale1, d->col_wsum1,
                                             d->N, d->K, wkey, d->lut16,
                                             is_static, c->wc[0], &hit1);
            if (!c->wc[1] || c->wc[1] == c->wc[0]) return -15;
            c->vh_ddr[1]    = c->wc[1]->vh_ddr;
            c->col_sc_sh[1] = c->wc[1]->sc_sh;
            c->col_ws_sc[1] = c->wc[1]->ws_sc;
        }
        if (c->ffn16) {
            mt_v6x_wcache_entry_t *e0 = c->wc[0], *e1 = c->wc[1];
            if (!mt_v6x_f16_ensure(e0, d->N) || !mt_v6x_f16_ensure(e1, d->N)) return -19;
            if (!(hit0 && hit1 && e0->valid && e1->valid && e1->f16_fold == d->inv_fold_w2 &&
                  e0->f16_relax == e1->f16_relax)) {
                hit0 = hit1 = false;
                for (uint32_t m = 0u; m < 2u; ++m) {
                    c->wc[m]->valid     = false;
                    c->wc[m]->f16_relax = mt_v6x_f16_try_relax;
                    c->wc[m]->f16_fold  = d->inv_fold_w2;
                    atomic_store_explicit(&c->wc[m]->f16_zcap, 0u, memory_order_relaxed);
                    atomic_store_explicit(&c->wc[m]->f16_bad, 0u, memory_order_relaxed);
                }
                c->f16_zcap = 32767u;
            } else {
                const uint32_t z0 = atomic_load_explicit(&e0->f16_zcap, memory_order_relaxed);
                const uint32_t z1 = atomic_load_explicit(&e1->f16_zcap, memory_order_relaxed);
                c->f16_zcap = (z0 > z1) ? z0 : z1;
            }
            c->f16_relax = e0->f16_relax;
            for (uint32_t m = 0u; m < 2u; ++m) {
                c->f16_s[m] = c->wc[m]->f16_s;
                c->f16_z[m] = c->wc[m]->f16_z;
            }
            atomic_store_explicit(&mt_v6x_f16_sat, 0u, memory_order_relaxed);
            atomic_store_explicit(&mt_v6x_f16_fb_units, 0u, memory_order_relaxed);
        }
        c->vh_prebaked = is_static && hit0 && hit1;
    }

    if (c->is_nf4) {
        hf_nf4_prep_vlut32_table(c->lut_128b, d->lut16);
        mt_v6x_dccleaninva_range(c->lut_128b, sizeof(c->lut_128b));
    }

    if (c->use_2bank && c->is_int4) {
        static const uint8_t abs4[16] = { 0,1,2,3,4,5,6,7, 8,7,6,5,4,3,2,1 };
        memset(mt_v6x_lut_abs4, 0, sizeof(mt_v6x_lut_abs4));
        for (uint32_t i = 0u; i < 16u; ++i) mt_v6x_lut_abs4[2u * i] = abs4[i];
        mt_v6x_dccleaninva_range(mt_v6x_lut_abs4, sizeof(mt_v6x_lut_abs4));
    }

    const bool do_op70 = (d->pro_mode == MT_V6X_PRO_FUSED_OP70_F16 ||
                          d->pro_mode == MT_V6X_PRO_FUSED_OP70_F32 ||
                          d->pro_mode == MT_V6X_PRO_FUSED_OP70_BF16);
    if (do_op70) {
        if (d->inv_fold) {
            for (uint32_t k = 0u; k < d->K; ++k) {
                mt_v6x_eff_wf[k] = d->op70_eff_w[k] * d->inv_fold[k];
            }
            mt_v6x_dccleaninva_range(mt_v6x_eff_wf, (size_t)d->K * sizeof(float));
            c->eff_wf = mt_v6x_eff_wf;
        } else {
            c->eff_wf = d->op70_eff_w;
        }
    } else {
        if (d->inv_fold && (((uintptr_t)d->inv_fold & 127u) != 0u) && d->K <= MT_V6X_MAX_K) {
            memcpy(mt_v6x_eff_wf, d->inv_fold, (size_t)d->K * sizeof(float));
            mt_v6x_dccleaninva_range(mt_v6x_eff_wf, (size_t)d->K * sizeof(float));
            c->eff_wf = mt_v6x_eff_wf;
        } else {
            c->eff_wf = d->inv_fold;
        }
    }
    c->eff_wf_f16_ok = false;
    if (c->eff_wf != NULL && do_op70 && !c->fp32_h32 && d->pro_mode == MT_V6X_PRO_FUSED_OP70_F16) {
        bool ok16 = true;
        for (uint32_t k = 0u; k < d->K; ++k) {
            const float v  = c->eff_wf[k];
            const float av = fabsf(v);
            if (!mt_v6x_isfinite_f32(v) || (av > 0.0f && (av < 1e-3f || av > 1024.0f))) {
                ok16 = false;
                break;
            }
            mt_v6x_eff_wf_f16[k] = mt_v6x_f32_to_f16_bits(v);
        }
        if (ok16) mt_v6x_dccleaninva_range(mt_v6x_eff_wf_f16, (size_t)d->K * sizeof(uint16_t));
        c->eff_wf_f16_ok = ok16;
    }

    c->f16_pack = c->ffn16 && (d->ffn_legacy & 4u) == 0u && c->use_h32 && c->fp32_h32 &&
                  (d->pro_mode == MT_V6X_PRO_FUSED_OP70_BF16 || d->pro_mode == MT_V6X_PRO_RAW_BF16) &&
                  ((uintptr_t)d->a_ptr & 127u) == 0u;
    atomic_store_explicit(&mt_v6x_f16_wf_state, 0u, memory_order_relaxed);

    uint8_t *vtcm = (uint8_t *)MT_V6X_ALIGN_UP((uintptr_t)env->vtcm_base, 2048u);
    c->vs0 = vtcm + 0u; c->vs1 = vtcm + 256u; c->vs2 = vtcm + 512u; c->vs3 = vtcm + 768u;
    c->vs_hot = vtcm + 1024u;
    mt_v6x_hmx_init_scale_int(c->vs0, 0u);
    mt_v6x_hmx_init_scale_int(c->vs1, 8u);
    mt_v6x_hmx_init_scale_int(c->vs2, 16u);
    mt_v6x_hmx_init_scale_int(c->vs3, 24u);
    mt_v6x_hmx_init_scale_f16_uniform(c->vs_hot, 0x3C00u);
    mt_v6x_dccleaninva_range(vtcm, 1280u);
    mt_v6x_syncht();

    const bool single_vb = plan.weight_res || plan.ws_1pass;
    const bool single_vh = plan.weight_res || plan.vh_resident || plan.ws_1pass;

    uint8_t *p = vtcm + MT_V6X_VTCM_HEADER_B;
    c->va = p; p += (size_t)va_slots * plan.va_slot_b;
    if (plan.use_vy_vtcm) {
        c->vy = p; p += (size_t)plan.slots * plan.vy_slot_b;
    }
    const size_t vb_grp = (size_t)c->nw * plan.vb_one_b;
    const size_t vb_str = single_vb ? vb_grp : mt_v6x_stagger_2k(vb_grp, plan.use_stagger);
    c->vb[0][0] = p;
    c->vb[0][1] = (c->nw > 1u) ? (p + plan.vb_one_b) : NULL;
    p += vb_str;
    if (!single_vb) {
        c->vb[1][0] = p;
        c->vb[1][1] = (c->nw > 1u) ? (p + plan.vb_one_b) : NULL;
        p += vb_grp;
    } else {
        c->vb[1][0] = c->vb[0][0];
        c->vb[1][1] = c->vb[0][1];
    }

    if (c->use_2bank) {
        const size_t vh_grp = (size_t)c->nw * plan.vh_one_b;
        c->vh[0][0] = p;
        c->vh[0][1] = (c->nw > 1u) ? (p + plan.vh_one_b) : NULL;
        p += vh_grp;
        if (!single_vh) {
            c->vh[1][0] = p;
            c->vh[1][1] = (c->nw > 1u) ? (p + plan.vh_one_b) : NULL;
            p += vh_grp;
        } else {
            c->vh[1][0] = c->vh[0][0];
            c->vh[1][1] = c->vh[0][1];
        }
    }

    if (plan.use_paired_hold) {
        const size_t vch_str = mt_v6x_stagger_2k(plan.vc_hold_one_b, plan.use_stagger);
        c->vc_hold[0] = p; p += vch_str;
        c->vc_hold[1] = p; p += plan.vc_hold_one_b;
    }

    const size_t vc_grp = (size_t)c->nw * plan.vc_one_b;
    const size_t vc_str = (plan.vc_depth > 1u) ? mt_v6x_stagger_2k(vc_grp, plan.use_stagger) : vc_grp;
    for (uint32_t rb = 0u; rb < plan.vc_depth; ++rb) {
        c->vc[rb][0] = p;
        c->vc[rb][1] = (c->nw > 1u) ? (p + plan.vc_one_b) : NULL;
        p += (rb + 1u < plan.vc_depth) ? vc_str : vc_grp;
    }
    if (plan.va_hot_slot_b > 0u) {
        c->va_hot = p;
        p += (size_t)va_slots * plan.va_hot_slot_b;
        c->vb_hot[0] = p;
        p += plan.vb_hot_one_b;
        if (!single_vb) {
            c->vb_hot[1] = p;
            p += plan.vb_hot_one_b;
        } else {
            c->vb_hot[1] = c->vb_hot[0];
        }
        for (uint32_t rb = 0u; rb < plan.vc_hot_cnt; ++rb) {
            c->vc_hot[rb] = p;
            p += plan.vc_hot_one_b;
        }
    }
    c->s_stage = p; p += (size_t)env->n_hvx * stream.stage_b;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    if (stream.a2_vnib_b > 0u) {
        c->s_vnib[0] = p; p += stream.a2_vnib_b;
        c->s_vnib[1] = p; p += stream.a2_vnib_b;
        c->s_vsf[0]  = p; p += stream.a2_vsf_b;
        c->s_vsf[1]  = p; p += stream.a2_vsf_b;
    }
#endif
    const size_t actual_used = (size_t)(p - vtcm);
    if (actual_used > plan.vtcm_limit || actual_used > MT_V6X_VTCM_HARD_CAP_B) return -13;

    for (uint32_t i = 0u; i < mt; ++i) {
        atomic_store_explicit(&c->tile_exact32[i], 0u, memory_order_relaxed);
    }
    if (is_postnorm && !s_on) {
        for (uint32_t rb = 0u; rb < plan.vc_depth; ++rb) {
            memset(mt_v6x_row_sq_s[rb], 0, (size_t)d->M * sizeof(float));
        }
    } else if (d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT && !c->ffn16) {
        for (uint32_t rb = 0u; rb < plan.vc_depth; ++rb) {
            for (uint32_t r = 0u; r < d->M; ++r) {
                mt_v6x_mm_min[rb][r] =  1e30f;
                mt_v6x_mm_max[rb][r] = -1e30f;
            }
        }
    }

    const uint64_t t_start = mt_v6x_pcycles();
    const bool use_coop = env->is_sim_single_thread ||
                          ((d->flags & MT_V6X_FLAG_COOP_SIM) != 0u) ||
                          (env->hmx_start == NULL) || (env->hmx_wait == NULL);

    if (use_coop) {
        mt_v6x_run_cooperative(c);
    } else {
        for (uint32_t i = 0u; i < mt; ++i) {
            atomic_store_explicit(&c->tile_packed[i], 0u, memory_order_relaxed);
            atomic_store_explicit(&c->tile_sub_done[i], 0u, memory_order_relaxed);
            atomic_store_explicit(&c->tile_fin_state[i], 0xFFFFFFFFu, memory_order_relaxed);
            atomic_store_explicit(&c->tile_fin_done[i], 0u, memory_order_relaxed);
        }
        for (uint32_t s = 0u; s < va_slots; ++s) {
            atomic_store_explicit(&c->va_slot_allowed_tile[s], s, memory_order_relaxed);
        }
        for (uint32_t s = 0u; s < c->vy_slots; ++s) {
            atomic_store_explicit(&c->vy_slot_allowed_tile[s], s, memory_order_relaxed);
        }
        for (uint32_t rb = 0u; rb < plan.vc_depth; ++rb) {
            atomic_store_explicit(&c->ring_busy[rb], 0u, memory_order_relaxed);
        }
        atomic_store_explicit(&c->fin_ready_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&c->fin_done_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&c->hold_busy[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&c->hold_busy[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&c->hot_wave_busy[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&c->hot_wave_busy[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&c->next_pack_g, 0u, memory_order_relaxed);
        atomic_store_explicit(&c->vc_pub, 0u, memory_order_relaxed);
        atomic_store_explicit(&c->abssum_pub, 0u, memory_order_relaxed);
        atomic_store_explicit(&c->abssum_done_seq, 0u, memory_order_relaxed);
        if (c->use_2bank) {
            for (uint32_t i = 0u; i < MT_V6X_ABSSUM_RING_SZ; ++i) {
                atomic_store_explicit(&c->abssum_jobs[i].state, 0xFFFFFFFFu, memory_order_relaxed);
                atomic_store_explicit(&c->abssum_jobs[i].done, 0u, memory_order_relaxed);
            }
        }
        atomic_store_explicit(&c->lut_pub, 0u, memory_order_relaxed);
        atomic_store_explicit(&c->lut_done_seq, 0u, memory_order_relaxed);
        if (c->is_nf4) {
            for (uint32_t i = 0u; i < MT_V6X_LUT_RING_SZ; ++i) {
                atomic_store_explicit(&c->lut_jobs[i].state, 0xFFFFFFFFu, memory_order_relaxed);
                atomic_store_explicit(&c->lut_jobs[i].done, 0u, memory_order_relaxed);
            }
        }
        atomic_store_explicit(&c->vc_all_done, 0xFFFFFFFFu, memory_order_release);

        if (s_on) mt_s_prepare(c);
#ifdef A2_PROF
        mt_s_trace_begin();
#endif
        env->hmx_start(env, s_on ? mt_s_hmx_main : mt_v6x_async_hmx_main, c);
        env->run_hvx(env, s_on ? mt_s_hvx_main : mt_v6x_async_hvx_main, c);
        env->hmx_wait(env);
        if (d->epi_mode == MT_V6X_EPI_FFN_SWIGLU_BF16ROT) mt_s_region_fresh(d->c_ptr, (size_t)d->M * d->N * 2u);
    }

    if (c->ffn16) {
        const bool bad = atomic_load_explicit(&c->wc[0]->f16_bad, memory_order_relaxed) != 0u ||
                         atomic_load_explicit(&c->wc[1]->f16_bad, memory_order_relaxed) != 0u;
        if (bad || atomic_load_explicit(&mt_v6x_f16_sat, memory_order_relaxed) != 0u) {
            c->wc[0]->valid = false;
            c->wc[1]->valid = false;
            const uint32_t next = bad ? 0u : (c->f16_relax - 1u);
            if (next == 0u) mt_v6x_f16_ban_add(d->w0);
            atomic_store_explicit(&l10_invalid_ffn, 0u, memory_order_relaxed);
            mt_v6x_f16_try_relax = next;
            const int rc = mt_v6x_run(env, d, st);
            mt_v6x_f16_try_relax = MT_V6X_F16_RELAX;
            return rc;
        }
        if (atomic_load_explicit(&mt_v6x_f16_fb_units, memory_order_relaxed) == 0u &&
            c->exact32_fallback_tiles == 0u &&
            ((uintptr_t)d->c_ptr & 127u) == 0u && (d->N & 63u) == 0u && (d->M & 3u) == 0u) {
            mt_s_region_fresh(d->c_ptr, (size_t)d->M * (size_t)d->N * 2u);
        }
    }

    if (c->use_2bank && !c->vh_prebaked && ((d->flags & MT_V6X_FLAG_B_STATIC) != 0u)) {
        if (c->wc[0]) c->wc[0]->valid = true;
        if (c->nw > 1u && c->wc[1]) c->wc[1]->valid = true;
    }

    const uint64_t t_total = mt_v6x_pcycles() - t_start;
    if (st) {
        memset(st, 0, sizeof(*st));
        st->slots                  = plan.slots;
        st->bm_rows                = plan.slots * 64u;
        st->bn_tiles               = plan.bn;
        st->bn_cols                = plan.bn * 32u;
        st->vc_m                   = plan.vc_m;
        st->vc_depth               = plan.vc_depth;
        st->n_waves                = plan.n_waves;
        st->n_col_chunks           = plan.n_chunks;
        st->weight_passes          = plan.weight_passes;
        st->vtcm_used_bytes        = (uint32_t)actual_used;
        st->vtcm_limit_bytes       = (uint32_t)plan.vtcm_limit;
        st->weight_resident        = plan.weight_res;
        st->use_vy_vtcm            = plan.use_vy_vtcm;
        st->use_stagger            = plan.use_stagger;
        st->use_2bank              = plan.use_2bank;
        st->vh_resident            = plan.vh_resident;
        st->use_paired_hold        = plan.use_paired_hold;
        st->ws_1pass               = plan.ws_1pass;
        st->exact32_fallback_tiles = c->exact32_fallback_tiles;
        st->sem_ops                = 0u;
        st->dma_threads_used       = 0u;
        st->f16_info               = c->ffn16 ? (0x8000u | (c->f16_relax << 12) |
            MT_V6X_MIN(atomic_load_explicit(&mt_v6x_f16_fb_units, memory_order_relaxed), 4095u)) : 0u;
        st->weight_ddr_bytes       = c->weight_ddr_bytes;
        st->act_ddr_bytes          = mt_v6x_estimate_act_ddr_bytes(c);
        st->total_pcycles          = t_total;
        st->pack_pcycles           = c->pack_pcycles;
        st->dma_pcycles            = c->dma_pcycles;
        st->hmx_pcycles            = c->hmx_pcycles;
        st->epi_pcycles            = c->epi_pcycles;
#ifdef A2_PROF
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint64_t s = 0u;
            for (uint32_t i = 0u; i < 8u; ++i) s += mt_s_time[i][k];
            st->prof_us[k] = (uint16_t)((k < 4u ? s / env->n_hvx : mt_s_time[8][k]) * 10u / 192u);
        }
#endif
    }
    if (s_on) {
        const int again = mt_s_finish(env, d, &stream);
        if (again < 0) return again;
        if (st) st->f16_info = 0x8000u | MT_V6X_MIN((uint32_t)again, 4095u);
    }
    return 0;
}

#endif
