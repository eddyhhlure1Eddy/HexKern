#ifndef HF_HWDEC_A3_DUALU8_FAST_H
#define HF_HWDEC_A3_DUALU8_FAST_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_v6x_abi_ext.h"
#include "hf_ext_plugin_abi.h"
#include "hf_hw_primitives.h"

#define HF_A3_DUALU8_FAST_VERSION   6u

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
#define HF_A3F_TARGET_ARCH          81u
#define HF_A3F_NHVX                 8u
#define HF_A3F_MAX_HW_THREADS       12u
#define HF_A3F_DMA_CHUNK_B          524288u
#define HF_A3F_HMX_MUL_NUM          9ULL
#define HF_A3F_DMA_BW_DIV           52000ULL
#else
#define HF_A3F_TARGET_ARCH          79u
#define HF_A3F_NHVX                 6u
#define HF_A3F_MAX_HW_THREADS       8u
#define HF_A3F_DMA_CHUNK_B          65536u
#define HF_A3F_HMX_MUL_NUM          13ULL
#define HF_A3F_DMA_BW_DIV           36000ULL
#endif

#define HF_A3F_DMA_RING_CAP         512u
#ifndef HF_NF4_MT_DMA_RING_CAP
#define HF_NF4_MT_DMA_RING_CAP      512u
#endif

#define HF_A3F_VTCM_GUARD_B         16384u
#define HF_A3F_VTCM_HARD_CAP_B      (8176u * 1024u)
#define HF_A3F_VTCM_HEADER_B        4096u
#define HF_A3F_MAX_W                8u
#define HF_A3F_MAX_MATS             2u
#define HF_A3F_MAX_ROWS             8192u
#define HF_A3F_MAX_TILES32          (HF_A3F_MAX_ROWS / 32u)
#define HF_A3F_MAX_K                12288u
#define HF_A3F_ROT_STRIDE           (HF_A3F_MAX_K + 32u)
#define HF_A3F_DRAIN_TMP_STRIDE     544u
#define HF_A3F_MAX_N                16384u
#define HF_A3F_MAX_KSPLIT           2u
#define HF_A3F_MAX_SLOTS32          64u
#define HF_A3F_MAX_VC_DEPTH         4u
#define HF_A3F_FIN_WAYS             4u
#define HF_A3F_MAX_BIAS_CHUNKS      512u
#define HF_A3F_MAX_TILE_STEPS       (HF_A3F_MAX_TILES32 * HF_A3F_MAX_KSPLIT)
#define HF_A3F_WCACHE_SLOTS         64u
#define HF_A3F_CVT_2X1_CLR          0x8022u

#define HF_A3F_DISPATCH_OK          0
#define HF_A3F_DISPATCH_PASSTHROUGH 1

#ifndef HF_A3_FLAG_W_KSPLIT_MAJOR
#define HF_A3_FLAG_W_KSPLIT_MAJOR   (1u << 8)
#endif

#define HF_A3F_MIN(a, b)            ((a) < (b) ? (a) : (b))
#define HF_A3F_MAX(a, b)            ((a) > (b) ? (a) : (b))
#define HF_A3F_ALIGN_UP(x, a)       (((x) + ((a) - 1u)) & ~((a) - 1u))

#if defined(__cplusplus)
static_assert(HF_A3F_DMA_RING_CAP >= 512u, "A3 Dual-U8 DMA ring must be >= 512 slots");
#else
_Static_assert(HF_A3F_DMA_RING_CAP >= 512u, "A3 Dual-U8 DMA ring must be >= 512 slots");
#endif

typedef enum {
    HF_A3F_TOPO_OP20   = 0u,
    HF_A3F_TOPO_QKV90  = 1u,
    HF_A3F_TOPO_OUT91  = 2u,
    HF_A3F_TOPO_FFN92  = 3u,
    HF_A3F_TOPO_W2_93  = 4u
} hf_a3f_topo_t;

static inline void hf_a3f_syncht(void) {
    asm volatile("syncht\n" ::: "memory");
}

static inline void hf_a3f_pause(void) {
    asm volatile("pause(#16)\n" ::: "memory");
}

static inline void hf_a3f_dccleaninva_range(const void *ptr, size_t bytes) {
    if (!ptr || !bytes) return;
    const uintptr_t p0 = (uintptr_t)ptr & ~(uintptr_t)31u;
    const uintptr_t p1 = ((uintptr_t)ptr + bytes + 31u) & ~(uintptr_t)31u;
    for (uintptr_t p = p0; p < p1; p += 32u) {
        asm volatile("dccleaninva(%0)\n" :: "r"(p) : "memory");
    }
}

static inline void hf_a3f_l2fetch_1d(const void *p, uint32_t bytes) {
    if (!bytes) return;
    const uint32_t w = (bytes > 65535u) ? 65535u : bytes;
    const uint64_t ctl = ((uint64_t)w << 32) | ((uint64_t)w << 16) | 1ULL;
    asm volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctl));
}

static inline void hf_a3f_l2fetch_2d(const void *p, uint32_t width_b, uint32_t stride_b, uint32_t height) {
    if (!width_b || !height) return;
    const uint32_t w  = (width_b  > 65535u) ? 65535u : width_b;
    const uint32_t st = (stride_b > 65535u) ? 65535u : stride_b;
    const uint32_t h  = (height   > 65535u) ? 65535u : height;
    const uint64_t ctl = ((uint64_t)st << 32) | ((uint64_t)w << 16) | (uint64_t)h;
    asm volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctl));
}

static inline uint32_t hf_a3f_udiv32(uint32_t num, uint32_t den) {
    if (den == 0u || num < den) return 0u;
    if (den == 1u) return num;
    if ((den & (den - 1u)) == 0u) return num >> (uint32_t)__builtin_ctz(den);
    uint32_t shift = (uint32_t)(__builtin_clz(den) - __builtin_clz(num));
    uint32_t d = den << shift;
    uint32_t q = 0u;
    for (uint32_t i = 0u; i <= shift; ++i) {
        q <<= 1u;
        if (num >= d) { num -= d; q |= 1u; }
        d >>= 1u;
    }
    return q;
}

static inline uint64_t hf_a3f_udiv64_u32(uint64_t num, uint32_t den) {
    if (den == 0u || num < (uint64_t)den) return 0ULL;
    if ((den & (den - 1u)) == 0u) return num >> (uint32_t)__builtin_ctz(den);
    uint64_t d64 = (uint64_t)den;
    uint32_t shift = (uint32_t)(__builtin_clzll(d64) - __builtin_clzll(num));
    d64 <<= shift;
    uint64_t q = 0ULL;
    for (uint32_t i = 0u; i <= shift; ++i) {
        q <<= 1u;
        if (num >= d64) { num -= d64; q |= 1ULL; }
        d64 >>= 1u;
    }
    return q;
}

static inline uint32_t hf_a3f_f32_to_u32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    return u;
}

static inline float hf_a3f_u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline bool hf_a3f_isfinite_f32(float x) {
    return (hf_a3f_f32_to_u32(x) & 0x7F800000u) != 0x7F800000u;
}

static inline float hf_a3f_fabs_f32(float x) {
    return hf_a3f_u32_to_f32(hf_a3f_f32_to_u32(x) & 0x7FFFFFFFu);
}

static inline float hf_a3f_rcp_pos_f32(float x) {
    uint32_t u = hf_a3f_f32_to_u32(x);
    float y = hf_a3f_u32_to_f32(0x7EF127EAu - u);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

static inline __attribute__((always_inline)) float hf_a3f_rsqrt_pos_f32(float x) {
    if (x <= 1e-30f) x = 1e-30f;
    uint32_t i = 0x5F375A86u - (hf_a3f_f32_to_u32(x) >> 1);
    float y = hf_a3f_u32_to_f32(i);
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

static inline uint32_t hf_a3f_hmx_safe_chunk(const void *a_p, const void *b_p, uint32_t rem) {
    uint32_t ch = HF_A3F_MIN(rem, 32u);
    const uint32_t a_left = 0x100000u - ((uint32_t)(uintptr_t)a_p & 0xFFFFFu);
    const uint32_t b_left = 0x100000u - ((uint32_t)(uintptr_t)b_p & 0xFFFFFu);
    const uint32_t ca = a_left >> 11;
    const uint32_t cb = b_left >> 10;
    if (ca < ch) ch = ca;
    if (cb < ch) ch = cb;
    return (ch > 0u) ? ch : 1u;
}

static inline uint64_t hf_a3f_read_u64(const void *p) {
    uint64_t v = 0ULL;
    memcpy(&v, p, sizeof(v));
    return v;
}

typedef struct {
    void     *next;
    uint32_t  length     : 24;
    uint32_t  desc_size  : 2;
    uint32_t  dst_comp   : 1;
    uint32_t  src_comp   : 1;
    uint32_t  dst_bypass : 1;
    uint32_t  src_bypass : 1;
    uint32_t  order      : 1;
    uint32_t  done       : 1;
    uint32_t  src;
    uint32_t  dst;
} hf_a3f_dma_t0_t;

typedef union __attribute__((aligned(64))) {
    hf_a3f_dma_t0_t t0;
    uint32_t        w[16];
} hf_a3f_dma_slot_t;

#if defined(__cplusplus)
static_assert(sizeof(hf_a3f_dma_t0_t) == 16u, "Type-0 DMA desc must be 16B");
static_assert(sizeof(hf_a3f_dma_slot_t) == 64u, "DMA slot must be 64B");
#else
_Static_assert(sizeof(hf_a3f_dma_t0_t) == 16u, "Type-0 DMA desc must be 16B");
_Static_assert(sizeof(hf_a3f_dma_slot_t) == 64u, "DMA slot must be 64B");
#endif

static inline void hf_a3f_hw_dma_begin(uint32_t *cnt) { *cnt = 0u; }

#if defined(HF_ON_QURT)
static inline void hf_a3f_hw_dma_push(
    hf_a3f_dma_slot_t *ring, uint32_t *cnt,
    uint8_t *vtcm_dst, const uint8_t *ddr_src,
    size_t total_bytes, uint32_t src_bypass, uint32_t max_descs_for_seg
) {
    if (!total_bytes || *cnt >= HF_A3F_DMA_RING_CAP) return;
    const uint32_t avail  = HF_A3F_DMA_RING_CAP - *cnt;
    const uint32_t budget = (max_descs_for_seg > 0u && max_descs_for_seg < avail)
                            ? max_descs_for_seg : avail;
    size_t burst = (size_t)HF_A3F_DMA_CHUNK_B;
    if (total_bytes > burst * (size_t)budget) {
        burst = HF_A3F_ALIGN_UP(
            (size_t)hf_a3f_udiv32((uint32_t)(total_bytes + (size_t)budget - 1u), budget),
            4096u
        );
        if (burst > 0xFFFF00u) burst = 0xFFFF00u;
    }
    for (size_t off = 0u; off < total_bytes && *cnt < HF_A3F_DMA_RING_CAP; off += burst) {
        hf_a3f_dma_t0_t *cur = &ring[(*cnt)++].t0;
        cur->next       = NULL;
        cur->length     = (uint32_t)HF_A3F_MIN(burst, total_bytes - off);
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

static inline void hf_a3f_hw_dma_commit(
    hf_a3f_dma_slot_t *ring, hf_a3f_dma_slot_t *dummy, uint32_t *cnt
) {
    const uint32_t n = *cnt;
    if (!n) return;
    for (uint32_t i = 0u; i + 1u < n; ++i) {
        ring[i].t0.next = &ring[i + 1u].t0;
    }
    ring[n - 1u].t0.order = 1u;
    dummy->t0.next = NULL;
    dummy->w[1]    = 0x80000000u;
    asm volatile(" release(%0):at" :: "r"(dummy) : "memory");
    for (uint32_t i = 0u; i < n; ++i) {
        asm volatile(" release(%0):at" :: "r"(&ring[i]) : "memory");
    }
    asm volatile(" dmlink(%0, %1)" :: "r"(&dummy->t0), "r"(&ring[0].t0) : "memory");
}

static inline void hf_a3f_hw_dma_wait(uint32_t *cnt) {
    if (!*cnt) return;
    unsigned int r = 0u;
    asm volatile(" %0 = dmwait" : "=r"(r) :: "memory");
    (void)r;
    hf_a3f_syncht();
    *cnt = 0u;
}
#else
static inline void hf_a3f_hw_dma_push(
    hf_a3f_dma_slot_t *ring, uint32_t *cnt,
    uint8_t *vtcm_dst, const uint8_t *ddr_src,
    size_t total_bytes, uint32_t src_bypass, uint32_t max_descs_for_seg
) {
    (void)ring; (void)src_bypass; (void)max_descs_for_seg;
    if (!total_bytes) return;
    memcpy(vtcm_dst, ddr_src, total_bytes);
    if (cnt) (*cnt)++;
}
static inline void hf_a3f_hw_dma_commit(
    hf_a3f_dma_slot_t *ring, hf_a3f_dma_slot_t *dummy, uint32_t *cnt
) { (void)ring; (void)dummy; (void)cnt; }
static inline void hf_a3f_hw_dma_wait(uint32_t *cnt) {
    if (cnt && *cnt) { hf_a3f_syncht(); *cnt = 0u; }
}
#endif

typedef struct {
    const uint8_t *w_ptr;
    const float   *col_scale;
    uint32_t       N;
    uint32_t       K;
    uint32_t       k_splits;
    uint32_t       w_ksplit_major;
    uint64_t       w_fp0;
    uint64_t       w_fp1;
    uint64_t       sc_fp0;
    uint64_t       sc_fp1;
    uint32_t       lru_tick;
    bool           valid;
    void          *raw_blk;
    size_t         cap_bytes;
    uint8_t       *vh_ddr;
    float         *sc_sh_ddr;
} hf_a3f_wcache_entry_t;

typedef struct __attribute__((aligned(64))) {
    uint32_t    s;
    uint32_t    w;
    uint32_t    ks;
    uint32_t    w_base;
    uint32_t    n0;
    uint32_t    bn_cur;
    uint32_t    pi0;
    uint32_t    cnt;
    uint32_t    rb;
    uint32_t    nunits;
    atomic_uint state __attribute__((aligned(64)));
    atomic_uint rem   __attribute__((aligned(64)));
} hf_a3f_vc_job_t;

typedef struct {
    hf_env_t           *env;
    const hf_op_desc_t *op;
    hf_a3f_topo_t       topo;
    uint32_t M, N, K, mt32, nt, kt, nw_mat;
    uint32_t k_splits, k_sub, kt_sub;
    uint32_t slots32, bn, vc_bn, vc_m, vc_depth, n_chunks, total_col_subs, weight_passes;
    uint32_t n_steps, total_gch, total_tile_steps, total_pack_u, wave0_bias_gch;

    bool     is_postnorm, gate_only, do_op70, out_bf16_rot;
    bool     a_is_f32, a_is_bf16, a_is_bf16_rot;
    bool     x_is_f32, x_is_bf16;
    bool     c_is_f16, c_is_bf16;
    bool     use_h32, use_swap, use_vy_vtcm, use_rot_vtcm, use_hw_dma, fast_f16_pack;
    bool     all_meta_cached, any_meta_uncached, w_ksplit_major;
    float    op70_eps, post_eps, q_mul, qk_eps;
    uint32_t n_heads, qkv_stride, qkv_roff;

    const float   *eff_wf;
    const float   *post_eff_w;
    const float   *a_row_minmax;
    const float   *qn_w;
    const float   *kn_w;
    const float   *pe_cs;
    const float   *inv_fold_w2;
    uint16_t      *k_out_f16;
    uint16_t      *v_out_f16;
    float         *out_row_minmax;

    const uint8_t         *w_i8[HF_A3F_MAX_MATS];
    const float           *col_scale[HF_A3F_MAX_MATS];
    bool                   has_prebaked_meta[HF_A3F_MAX_MATS];
    bool                   meta_from_wcache[HF_A3F_MAX_MATS];
    const uint8_t         *pre_vh_ddr[HF_A3F_MAX_MATS];
    const float           *pre_sc_sh_ddr[HF_A3F_MAX_MATS];
    hf_a3f_wcache_entry_t *wcache_fill[HF_A3F_MAX_MATS];

    float   *y_stage_f32;

    uint8_t *va;
    float   *vy_f32;
    uint8_t *vh_res[HF_A3F_MAX_MATS][HF_A3F_MAX_KSPLIT];
    uint8_t *vb[2][HF_A3F_MAX_MATS];
    uint8_t *vc[HF_A3F_MAX_VC_DEPTH][HF_A3F_MAX_MATS];
    float   *rot_base;
    size_t   rot_stride;
    size_t   va_slot_b, vy_slot_b, vtcm_used;

    uint32_t cur_w_base, cur_w_end, cur_n_tiles;
    uint64_t weight_ddr_bytes;

    uint16_t ts_s[HF_A3F_MAX_TILE_STEPS];
    uint16_t ts_tile[HF_A3F_MAX_TILE_STEPS];
    uint8_t  ts_ks[HF_A3F_MAX_TILE_STEPS];
    uint8_t  ts_slot[HF_A3F_MAX_TILE_STEPS];
    uint8_t  tile_slot_lut[HF_A3F_MAX_TILES32];
    uint16_t tile_wave_lut[HF_A3F_MAX_TILES32];

    atomic_uint dma_done_gch                         __attribute__((aligned(64)));
    atomic_uint hmx_cur_step                         __attribute__((aligned(64)));
    atomic_uint hmx_all_done                         __attribute__((aligned(64)));
    atomic_uint meta_next_col                        __attribute__((aligned(64)));
    atomic_uint meta_rem                             __attribute__((aligned(64)));
    atomic_uint meta_loaded                          __attribute__((aligned(64)));
    atomic_uint next_pack_u                          __attribute__((aligned(64)));
    atomic_uint fin_ready_cnt                        __attribute__((aligned(64)));
    atomic_uint fin_done_cnt                         __attribute__((aligned(64)));
    atomic_uint va_slot_step[HF_A3F_MAX_SLOTS32]     __attribute__((aligned(64)));
    atomic_uint va_ready_step[HF_A3F_MAX_SLOTS32]    __attribute__((aligned(64)));
    atomic_uint vy_slot_wave[HF_A3F_MAX_SLOTS32]     __attribute__((aligned(64)));
    atomic_uint va_gti_done[HF_A3F_MAX_TILE_STEPS];
    atomic_uint tile_ch_done[HF_A3F_MAX_TILES32];
    atomic_uint tile_fin_state[HF_A3F_MAX_TILES32];
    atomic_uint tile_fin_done[HF_A3F_MAX_TILES32];
    atomic_uint bias_next_j[HF_A3F_MAX_BIAS_CHUNKS];
    atomic_uint bias_rem[HF_A3F_MAX_BIAS_CHUNKS];
    atomic_uint bias_ready[HF_A3F_MAX_BIAS_CHUNKS];
    hf_a3f_vc_job_t vc_job[HF_A3F_MAX_VC_DEPTH];

    hf_a3f_dma_slot_t *dma_ring;
    hf_a3f_dma_slot_t *dma_dummy;
    float             *eff_wf_buf;
    float             *rot_f32_heap;
    float             *drain_tmp;
    float             *row_sa[HF_A3F_MAX_KSPLIT];
    float             *row_sq_s[HF_A3F_MAX_VC_DEPTH];
    float             *mm_min_s[HF_A3F_MAX_VC_DEPTH];
    float             *mm_max_s[HF_A3F_MAX_VC_DEPTH];
    float             *sc_sh[HF_A3F_MAX_MATS];
} hf_a3f_ctx_t;

typedef struct {
    void                 *raw;
    hf_a3f_ctx_t         *ctx;
    hf_a3f_dma_slot_t    *dma_ring;
    hf_a3f_dma_slot_t    *dma_dummy;
    float                *eff_wf_buf;
    float                *rot_f32_heap;
    float                *drain_tmp;
    float                *row_sa[HF_A3F_MAX_KSPLIT];
    float                *row_sq_s[HF_A3F_MAX_VC_DEPTH];
    float                *mm_min_s[HF_A3F_MAX_VC_DEPTH];
    float                *mm_max_s[HF_A3F_MAX_VC_DEPTH];
    float                *sc_sh[HF_A3F_MAX_MATS];
    void                 *yst_raw;
    float                *yst_f32_buf;
    size_t                yst_cap_bytes;
    hf_a3f_wcache_entry_t wcache[HF_A3F_WCACHE_SLOTS];
    uint32_t              wcache_clock;
} hf_a3f_scratch_t;

static hf_a3f_scratch_t hf_a3f_g_scr;

static __attribute__((noinline)) int hf_a3f_scratch_ensure(void) {
    if (hf_a3f_g_scr.raw != NULL) return 0;
    const size_t sz_ctx   = HF_A3F_ALIGN_UP(sizeof(hf_a3f_ctx_t), 128u);
    const size_t sz_ring  = HF_A3F_ALIGN_UP((size_t)HF_A3F_DMA_RING_CAP * sizeof(hf_a3f_dma_slot_t), 128u);
    const size_t sz_dum   = HF_A3F_ALIGN_UP(sizeof(hf_a3f_dma_slot_t), 128u);
    const size_t sz_ewf   = HF_A3F_ALIGN_UP((size_t)HF_A3F_MAX_K * sizeof(float), 128u);
    const size_t sz_rot   = HF_A3F_ALIGN_UP((size_t)HF_A3F_MAX_W * 2u * (size_t)HF_A3F_ROT_STRIDE * sizeof(float), 128u);
    const size_t sz_dtmp  = HF_A3F_ALIGN_UP((size_t)HF_A3F_MAX_W * (size_t)HF_A3F_DRAIN_TMP_STRIDE * sizeof(float), 128u);
    const size_t sz_row   = HF_A3F_ALIGN_UP((size_t)HF_A3F_MAX_ROWS * sizeof(float), 128u);
    const size_t sz_sc    = HF_A3F_ALIGN_UP((size_t)HF_A3F_MAX_KSPLIT * (size_t)HF_A3F_MAX_N * sizeof(float), 128u);
    const size_t total    = sz_ctx + sz_ring + sz_dum + sz_ewf + sz_rot + sz_dtmp
                          + (size_t)HF_A3F_MAX_KSPLIT * sz_row
                          + 3u * (size_t)HF_A3F_MAX_VC_DEPTH * sz_row
                          + (size_t)HF_A3F_MAX_MATS * sz_sc + 256u;

    void *raw = malloc(total);
    if (!raw) return -1;
    uintptr_t p = HF_A3F_ALIGN_UP((uintptr_t)raw, 128u);
    hf_a3f_g_scr.raw          = raw;
    hf_a3f_g_scr.ctx          = (hf_a3f_ctx_t *)p;      p += sz_ctx;
    hf_a3f_g_scr.dma_ring     = (hf_a3f_dma_slot_t *)p; p += sz_ring;
    hf_a3f_g_scr.dma_dummy    = (hf_a3f_dma_slot_t *)p; p += sz_dum;
    hf_a3f_g_scr.eff_wf_buf   = (float *)p;             p += sz_ewf;
    hf_a3f_g_scr.rot_f32_heap = (float *)p;             p += sz_rot;
    hf_a3f_g_scr.drain_tmp    = (float *)p;             p += sz_dtmp;
    for (uint32_t i = 0u; i < HF_A3F_MAX_KSPLIT; ++i) {
        hf_a3f_g_scr.row_sa[i] = (float *)p;            p += sz_row;
    }
    for (uint32_t i = 0u; i < HF_A3F_MAX_VC_DEPTH; ++i) {
        hf_a3f_g_scr.row_sq_s[i] = (float *)p;          p += sz_row;
        hf_a3f_g_scr.mm_min_s[i] = (float *)p;          p += sz_row;
        hf_a3f_g_scr.mm_max_s[i] = (float *)p;          p += sz_row;
    }
    for (uint32_t m = 0u; m < HF_A3F_MAX_MATS; ++m) {
        hf_a3f_g_scr.sc_sh[m] = (float *)p;             p += sz_sc;
    }

    hf_a3f_dccleaninva_range(hf_a3f_g_scr.rot_f32_heap, sz_rot);
    hf_a3f_dccleaninva_range(hf_a3f_g_scr.drain_tmp,    sz_dtmp);
    for (uint32_t m = 0u; m < HF_A3F_MAX_MATS; ++m) {
        hf_a3f_dccleaninva_range(hf_a3f_g_scr.sc_sh[m], sz_sc);
    }
    hf_a3f_syncht();
    return 0;
}

static __attribute__((noinline)) float *hf_a3f_ystage_f32_ensure(size_t need_bytes) {
    if (hf_a3f_g_scr.yst_cap_bytes >= need_bytes && hf_a3f_g_scr.yst_f32_buf != NULL) {
        return hf_a3f_g_scr.yst_f32_buf;
    }
    const size_t sz = HF_A3F_ALIGN_UP(need_bytes + 128u, 128u);
    void *raw = malloc(sz + 128u);
    if (!raw) return NULL;
    if (hf_a3f_g_scr.yst_raw) free(hf_a3f_g_scr.yst_raw);
    uintptr_t base = HF_A3F_ALIGN_UP((uintptr_t)raw, 128u);
    hf_a3f_dccleaninva_range((const void *)base, sz);
    hf_a3f_syncht();
    hf_a3f_g_scr.yst_raw       = raw;
    hf_a3f_g_scr.yst_f32_buf   = (float *)base;
    hf_a3f_g_scr.yst_cap_bytes = sz;
    return hf_a3f_g_scr.yst_f32_buf;
}

static __attribute__((noinline)) bool hf_a3f_wcache_ensure_buf(
    hf_a3f_wcache_entry_t *e, uint32_t k_splits, uint32_t N
) {
    const size_t vh_sz = HF_A3F_ALIGN_UP((size_t)k_splits * (size_t)(N >> 5) * 256u, 128u);
    const size_t sc_sz = HF_A3F_ALIGN_UP((size_t)k_splits * (size_t)N * sizeof(float), 128u);
    const size_t need  = vh_sz + sc_sz;
    if (e->raw_blk != NULL && e->cap_bytes >= need) {
        uintptr_t base = HF_A3F_ALIGN_UP((uintptr_t)e->raw_blk, 128u);
        e->vh_ddr    = (uint8_t *)base;
        e->sc_sh_ddr = (float *)(base + vh_sz);
        return true;
    }
    void *raw = malloc(need + 128u);
    if (!raw) return false;
    if (e->raw_blk) free(e->raw_blk);
    uintptr_t base = HF_A3F_ALIGN_UP((uintptr_t)raw, 128u);
    hf_a3f_dccleaninva_range((const void *)base, need);
    hf_a3f_syncht();
    e->raw_blk   = raw;
    e->cap_bytes = need;
    e->vh_ddr    = (uint8_t *)base;
    e->sc_sh_ddr = (float *)(base + vh_sz);
    e->valid     = false;
    return true;
}

static __attribute__((noinline)) hf_a3f_wcache_entry_t *hf_a3f_wcache_lookup_or_alloc(
    const uint8_t *w_i8, const float *col_scale,
    uint32_t N, uint32_t K, uint32_t k_splits, bool w_ksplit_major,
    const hf_a3f_wcache_entry_t *exclude, bool *hit_out
) {
    *hit_out = false;
    const size_t w_tot  = (size_t)N * (size_t)K;
    const size_t sc_tot = (size_t)N * sizeof(float);
    const uint64_t w_fp0  = (w_tot >= 32u)
                          ? (hf_a3f_read_u64(w_i8) ^ hf_a3f_read_u64(w_i8 + (w_tot >> 2)))
                          : ((w_tot >= 16u) ? hf_a3f_read_u64(w_i8) : 0ULL);
    const uint64_t w_fp1  = (w_tot >= 32u)
                          ? (hf_a3f_read_u64(w_i8 + (w_tot >> 1)) ^ hf_a3f_read_u64(w_i8 + w_tot - 8u))
                          : ((w_tot >= 16u) ? hf_a3f_read_u64(w_i8 + w_tot - 8u) : 0ULL);
    const uint64_t sc_fp0 = (sc_tot >= 16u)
                          ? (hf_a3f_read_u64(col_scale) ^ hf_a3f_read_u64((const uint8_t *)col_scale + ((sc_tot >> 1) & ~(size_t)7u)))
                          : ((sc_tot >= 8u) ? hf_a3f_read_u64(col_scale) : 0ULL);
    const uint64_t sc_fp1 = (sc_tot >= 8u) ? hf_a3f_read_u64((const uint8_t *)col_scale + sc_tot - 8u) : 0ULL;
    const uint32_t tick   = ++hf_a3f_g_scr.wcache_clock;
    const uint32_t wkm    = w_ksplit_major ? 1u : 0u;

    uint32_t victim   = (&hf_a3f_g_scr.wcache[0] == exclude) ? 1u : 0u;
    uint32_t best_lru = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < HF_A3F_WCACHE_SLOTS; ++i) {
        hf_a3f_wcache_entry_t *e = &hf_a3f_g_scr.wcache[i];
        if (e == exclude) continue;
        if (e->valid && e->w_ptr == w_i8 && e->col_scale == col_scale &&
            e->N == N && e->K == K && e->k_splits == k_splits &&
            e->w_ksplit_major == wkm &&
            e->w_fp0 == w_fp0 && e->w_fp1 == w_fp1 &&
            e->sc_fp0 == sc_fp0 && e->sc_fp1 == sc_fp1) {
            e->lru_tick = tick;
            *hit_out = true;
            return e;
        }
        if (!e->valid && best_lru != 0u) {
            victim   = i;
            best_lru = 0u;
        } else if (e->valid && e->lru_tick < best_lru) {
            victim   = i;
            best_lru = e->lru_tick;
        }
    }

    hf_a3f_wcache_entry_t *e = &hf_a3f_g_scr.wcache[victim];
    if (!hf_a3f_wcache_ensure_buf(e, k_splits, N)) return NULL;
    e->w_ptr          = w_i8;
    e->col_scale      = col_scale;
    e->N              = N;
    e->K              = K;
    e->k_splits       = k_splits;
    e->w_ksplit_major = wkm;
    e->w_fp0          = w_fp0;
    e->w_fp1          = w_fp1;
    e->sc_fp0         = sc_fp0;
    e->sc_fp1         = sc_fp1;
    e->lru_tick       = tick;
    e->valid          = false;
    return e;
}

static inline HVX_Vector hf_a3f_vsplat_f32(float f) {
    return Q6_V_vsplat_R((int32_t)hf_a3f_f32_to_u32(f));
}

static inline HVX_Vector hf_a3f_load_u(const void *ptr) {
    const uintptr_t addr = (uintptr_t)ptr;
    const HVX_Vector *p = (const HVX_Vector *)(addr & ~(uintptr_t)127u);
    const unsigned int rem = (unsigned int)(addr & 127u);
    if (rem == 0u) return p[0];
    return Q6_V_valign_VVR(p[1], p[0], rem);
}

static inline void hf_a3f_store_u(void *ptr, HVX_Vector v) {
    if (((uintptr_t)ptr & 127u) == 0u) {
        *(HVX_Vector *)ptr = v;
    } else {
        *(HVX_UVector *)ptr = v;
    }
}

static inline HVX_Vector hf_a3f_load64_hvx(const void *ptr) {
    const uintptr_t addr   = (uintptr_t)ptr;
    const HVX_Vector *p0   = (const HVX_Vector *)(addr & ~(uintptr_t)127u);
    const unsigned int off = (unsigned int)(addr & 127u);
    HVX_Vector v;
    if (off == 0u) {
        v = p0[0];
    } else if (off <= 64u) {
        v = Q6_V_vror_VR(p0[0], (int)off);
    } else {
        v = Q6_V_valign_VVR(p0[1], p0[0], off);
    }
    return Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), v, Q6_V_vzero());
}

static inline void hf_a3f_store64_hvx(void *ptr, HVX_Vector v) {
    const uintptr_t addr     = (uintptr_t)ptr;
    HVX_Vector *p0           = (HVX_Vector *)(addr & ~(uintptr_t)127u);
    const unsigned int off   = (unsigned int)(addr & 127u);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    if (off == 0u) {
        Q6_vmem_QRIV(q64, p0, v);
    } else if (off == 64u) {
        Q6_vmem_QRIV(Q6_Q_not_Q(q64), p0, Q6_V_vror_VR(v, 64));
    } else {
        const HVX_Vector vr = Q6_V_vror_VR(v, (int)(128u - off));
        if (off < 64u) {
            const HVX_VectorPred q = Q6_Q_xor_QQ(Q6_Q_vsetq_R(off + 64u), Q6_Q_vsetq_R(off));
            Q6_vmem_QRIV(q, p0, vr);
        } else {
            Q6_vmem_QRIV(Q6_Q_not_Q(Q6_Q_vsetq_R(off)), p0, vr);
            Q6_vmem_QRIV(Q6_Q_vsetq_R(off - 64u), p0 + 1, vr);
        }
    }
}

static inline HVX_VectorPair hf_a3f_seq_f16_to_f32pair(HVX_Vector v_seq) {
    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_seq), Q6_Vh_vsplat_R(0x3C00));
}

static inline HVX_Vector hf_a3f_f32pair_to_seq_f16(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector v_max = hf_a3f_vsplat_f32(65504.0f);
    const HVX_Vector v_min = hf_a3f_vsplat_f32(-65504.0f);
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

static inline HVX_VectorPair hf_a3f_seq_bf16_to_f32pair(HVX_Vector v_bf16) {
    return Q6_W_vshuff_VVR(v_bf16, Q6_V_vzero(), -2);
}

static inline HVX_Vector hf_a3f_f32pair_to_seq_bf16_rne(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector v_one  = Q6_V_vsplat_R(1);
    const HVX_Vector v_7fff = Q6_V_vsplat_R(0x7FFF);
    HVX_Vector b0 = Q6_Vw_vadd_VwVw(v_7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v0, 16), v_one));
    HVX_Vector b1 = Q6_Vw_vadd_VwVw(v_7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v1, 16), v_one));
    return Q6_Vh_vpacko_VwVw(Q6_Vw_vadd_VwVw(v1, b1), Q6_Vw_vadd_VwVw(v0, b0));
}

static inline uint32_t hf_a3f_vextract_u32(HVX_Vector v, uint32_t byte_off) {
    uint32_t out;
    asm volatile("%0 = vextract(%1, %2)" : "=r"(out) : "v"(v), "r"(byte_off));
    return out;
}

static inline float hf_a3f_hmin_f32(HVX_Vector v) {
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return hf_a3f_u32_to_f32(hf_a3f_vextract_u32(v, 0u));
}

static inline float hf_a3f_hmax_f32(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return hf_a3f_u32_to_f32(hf_a3f_vextract_u32(v, 0u));
}

static inline float hf_a3f_hmax_bf16_abs_u16(HVX_Vector v) {
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v,  4));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v,  2));
    const uint32_t u16 = hf_a3f_vextract_u32(v, 0u) & 0xFFFFu;
    return hf_a3f_u32_to_f32(u16 << 16);
}

static inline float hf_a3f_hsum_f32(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return hf_a3f_u32_to_f32(hf_a3f_vextract_u32(v, 0u));
}

#define HF_A3F_FWHT32_STAGE(v0, v1, v2, v3, sb) do {                            \
    HVX_VectorPair _e0 = Q6_W_vdeal_VVR((v1), (v0), -(sb));                     \
    HVX_VectorPair _e1 = Q6_W_vdeal_VVR((v3), (v2), -(sb));                     \
    HVX_Vector _s0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0));        \
    HVX_Vector _d0 = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0));        \
    HVX_Vector _s1 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(_e1), Q6_V_hi_W(_e1));        \
    HVX_Vector _d1 = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(_e1), Q6_V_hi_W(_e1));        \
    HVX_VectorPair _o0 = Q6_W_vshuff_VVR(_d0, _s0, -(sb));                      \
    HVX_VectorPair _o1 = Q6_W_vshuff_VVR(_d1, _s1, -(sb));                      \
    (v0) = Q6_V_lo_W(_o0); (v1) = Q6_V_hi_W(_o0);                               \
    (v2) = Q6_V_lo_W(_o1); (v3) = Q6_V_hi_W(_o1);                               \
} while (0)

static inline void hf_a3f_fwht32_f32_x4(HVX_Vector *v0, HVX_Vector *v1,
                                        HVX_Vector *v2, HVX_Vector *v3) {
    HVX_Vector a0 = *v0, a1 = *v1, a2 = *v2, a3 = *v3;
    HF_A3F_FWHT32_STAGE(a0, a1, a2, a3,  4);
    HF_A3F_FWHT32_STAGE(a0, a1, a2, a3,  8);
    HF_A3F_FWHT32_STAGE(a0, a1, a2, a3, 16);
    HF_A3F_FWHT32_STAGE(a0, a1, a2, a3, 32);
    HF_A3F_FWHT32_STAGE(a0, a1, a2, a3, 64);
    *v0 = a0; *v1 = a1; *v2 = a2; *v3 = a3;
}

static inline void hf_a3f_silu_f32_x2(HVX_Vector *px0, HVX_Vector *px1) {
    const HVX_Vector v_sign  = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_mag   = Q6_V_vsplat_R((int32_t)0x4B400000u);
    const HVX_Vector v_lo    = hf_a3f_vsplat_f32(-40.0f);
    const HVX_Vector v_hi    = hf_a3f_vsplat_f32(40.0f);
    const HVX_Vector v_log2e = hf_a3f_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_ln2   = hf_a3f_vsplat_f32(0.6931471805599453f);

    const HVX_Vector x0 = *px0, x1 = *px1;
    const HVX_Vector e0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_V_vxor_VV(x0, v_sign)));
    const HVX_Vector e1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_V_vxor_VV(x1, v_sign)));
    const HVX_Vector n0 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(e0, v_log2e), v_mag), v_mag);
    const HVX_Vector n1 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(e1, v_log2e), v_mag), v_mag);
    const HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(e0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(n0), v_ln2));
    const HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(e1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(n1), v_ln2));

    const HVX_Vector c5     = hf_a3f_vsplat_f32(0.0083333333f);
    const HVX_Vector c4     = hf_a3f_vsplat_f32(0.0416666667f);
    const HVX_Vector c3     = hf_a3f_vsplat_f32(0.1666666667f);
    const HVX_Vector v_half = hf_a3f_vsplat_f32(0.5f);
    const HVX_Vector v_one  = hf_a3f_vsplat_f32(1.0f);
    HVX_Vector p0 = Q6_Vsf_vadd_VsfVsf(c4, Q6_Vsf_vmpy_VsfVsf(c5, r0));
    HVX_Vector p1 = Q6_Vsf_vadd_VsfVsf(c4, Q6_Vsf_vmpy_VsfVsf(c5, r1));
    p0 = Q6_Vsf_vadd_VsfVsf(c3,     Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(c3,     Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p0 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p0 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p0 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p1, r1));

    const HVX_Vector v_127  = Q6_V_vsplat_R(127);
    const HVX_Vector v_rcpm = Q6_V_vsplat_R((int32_t)0x7EF127EAu);
    const HVX_Vector v_two  = hf_a3f_vsplat_f32(2.0f);
    const HVX_Vector d0 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p0, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n0, v_127), 23)));
    const HVX_Vector d1 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p1, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n1, v_127), 23)));
    HVX_Vector y0 = Q6_Vw_vsub_VwVw(v_rcpm, d0);
    HVX_Vector y1 = Q6_Vw_vsub_VwVw(v_rcpm, d1);
    y0 = Q6_Vsf_vmpy_VsfVsf(y0, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d0, y0)));
    y1 = Q6_Vsf_vmpy_VsfVsf(y1, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d1, y1)));
    y0 = Q6_Vsf_vmpy_VsfVsf(y0, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d0, y0)));
    y1 = Q6_Vsf_vmpy_VsfVsf(y1, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d1, y1)));
    y0 = Q6_Vsf_vmpy_VsfVsf(y0, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d0, y0)));
    y1 = Q6_Vsf_vmpy_VsfVsf(y1, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d1, y1)));
    *px0 = Q6_Vsf_vmpy_VsfVsf(x0, y0);
    *px1 = Q6_Vsf_vmpy_VsfVsf(x1, y1);
}

static inline void hf_a3f_apply_rope64(HVX_Vector *x0, HVX_Vector *x1,
                                       HVX_Vector cs0, HVX_Vector cs1) {
    const HVX_VectorPair xp = Q6_W_vdeal_VVR(*x1, *x0, -4);
    const HVX_VectorPair cp = Q6_W_vdeal_VVR(cs1, cs0, -4);
    const HVX_Vector xe = Q6_V_lo_W(xp), xo = Q6_V_hi_W(xp);
    const HVX_Vector cc = Q6_V_lo_W(cp), ss = Q6_V_hi_W(cp);
    const HVX_Vector ye = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xe, cc), Q6_Vsf_vmpy_VsfVsf(xo, ss));
    const HVX_Vector yo = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xe, ss), Q6_Vsf_vmpy_VsfVsf(xo, cc));
    const HVX_VectorPair yp = Q6_W_vshuff_VVR(yo, ye, -4);
    *x0 = Q6_V_lo_W(yp);
    *x1 = Q6_V_hi_W(yp);
}

static inline void hf_a3f_quant_4vec_u16_rne_split(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_invs, HVX_Vector *out_lo, HVX_Vector *out_hi
) {
    const HVX_Vector v_lo  = hf_a3f_vsplat_f32(-32767.0f);
    const HVX_Vector v_hi  = hf_a3f_vsplat_f32(32767.0f);
    const HVX_Vector v_mag = Q6_V_vsplat_R((int32_t)0x4B400000u);
    const HVX_Vector v_b80 = Q6_Vb_vsplat_R((int32_t)0x80u);
    const HVX_Vector y0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_vmpy_VsfVsf(x0, v_invs)));
    const HVX_Vector y1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_vmpy_VsfVsf(x1, v_invs)));
    const HVX_Vector y2 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_vmpy_VsfVsf(x2, v_invs)));
    const HVX_Vector y3 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_vmpy_VsfVsf(x3, v_invs)));
    const HVX_Vector q0 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(y0, v_mag), v_mag);
    const HVX_Vector q1 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(y1, v_mag), v_mag);
    const HVX_Vector q2 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(y2, v_mag), v_mag);
    const HVX_Vector q3 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(y3, v_mag), v_mag);
    const HVX_Vector s01 = Q6_Vh_vpack_VwVw_sat(q1, q0);
    const HVX_Vector s23 = Q6_Vh_vpack_VwVw_sat(q3, q2);
    *out_lo = Q6_Vb_vpacke_VhVh(s23, s01);
    *out_hi = Q6_V_vxor_VV(Q6_Vb_vpacko_VhVh(s23, s01), v_b80);
}

static inline void hf_a3f_store_cm_4rows_k128(
    uint8_t *t_base, uint32_t k,
    HVX_Vector r0, HVX_Vector r1, HVX_Vector r2, HVX_Vector r3
) {
    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(r1, r0, -32);
    const HVX_VectorPair p23 = Q6_W_vshuff_VVR(r3, r2, -32);
    const HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -64);
    const HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -64);
    uint8_t *d4 = t_base + ((size_t)(k >> 5) << 11);
    *(HVX_Vector *)(d4 + 0u)    = Q6_V_lo_W(q01);
    *(HVX_Vector *)(d4 + 2048u) = Q6_V_hi_W(q01);
    *(HVX_Vector *)(d4 + 4096u) = Q6_V_lo_W(q23);
    *(HVX_Vector *)(d4 + 6144u) = Q6_V_hi_W(q23);
}

static inline void hf_a3f_unpack_2x1_rg4(
    const uint8_t *vc_col2k, uint32_t rg8,
    HVX_Vector *r0, HVX_Vector *r1, HVX_Vector *r2, HVX_Vector *r3
) {
    const HVX_Vector *vp = (const HVX_Vector *)vc_col2k;
    const HVX_Vector v0  = vp[2u * rg8 + 0u];
    const HVX_Vector v1  = vp[2u * rg8 + 1u];
    const HVX_VectorPair d   = Q6_W_vdeal_VVR(v1, v0, -32);
    const HVX_VectorPair s   = Q6_W_vshuff_VVR(Q6_V_hi_W(d), Q6_V_lo_W(d), -1);
    const HVX_VectorPair u01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(s));
    const HVX_VectorPair u23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(s));
    *r0 = Q6_V_lo_W(u01);
    *r1 = Q6_V_hi_W(u01);
    *r2 = Q6_V_lo_W(u23);
    *r3 = Q6_V_hi_W(u23);
}

static __attribute__((noinline)) void hf_a3f_pack_f16_fold_h32_pair(
    const hf_a3f_ctx_t *c, uint32_t ith, uint32_t ks,
    uint32_t row0, uint32_t rg, uint8_t *t_base
) {
    const uint32_t K       = c->K;
    const uint32_t k_sub   = c->k_sub;
    const uint32_t k_off   = ks * k_sub;
    const uint32_t nblk    = k_sub >> 7;
    const uint16_t *base_a = (const uint16_t *)(uintptr_t)c->op->va_a;

    if ((rg & 1u) == 0u) {
        if (row0 + 2u < c->M) {
            const uint32_t h0 = (row0 + 3u < c->M) ? 2u : 1u;
            hf_a3f_l2fetch_2d(base_a + (size_t)(row0 + 2u) * K + k_off, k_sub << 1, K << 1, h0);
        }
        if (row0 + 32u < c->M) {
            const uint32_t rem = c->M - (row0 + 32u);
            const uint32_t h1  = (rem >= 4u) ? 4u : rem;
            hf_a3f_l2fetch_2d(base_a + (size_t)(row0 + 32u) * K + k_off, k_sub << 1, K << 1, h1);
        }
    }

    float *rf0 = c->rot_base + (size_t)ith * 2u * c->rot_stride;
    float *rf1 = rf0 + c->rot_stride;
    float *sa_bank = c->row_sa[ks];
    const HVX_Vector * __restrict vw = (const HVX_Vector *)(c->eff_wf + k_off);
    float invs0 = 0.0f, invs1 = 0.0f;

    for (uint32_t q = 0u; q < 2u; ++q) {
        const uint32_t r = row0 + q;
        const HVX_Vector * __restrict va_in = (const HVX_Vector *)(base_a + (size_t)r * K + k_off);
        HVX_Vector * __restrict vrf         = (HVX_Vector *)((q == 0u) ? rf0 : rf1);
        const HVX_Vector v_one_f16 = Q6_Vh_vsplat_R(0x3C00);
        const HVX_Vector v_absm    = Q6_V_vsplat_R(0x7FFFFFFF);
        HVX_Vector vmax_abs        = Q6_V_vzero();
        for (uint32_t b = 0u; b < nblk; ++b) {
            const HVX_VectorPair p01 = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(va_in[2u * b + 0u]), v_one_f16);
            const HVX_VectorPair p23 = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(va_in[2u * b + 1u]), v_one_f16);
            HVX_Vector x0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), vw[4u * b + 0u]);
            HVX_Vector x1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), vw[4u * b + 1u]);
            HVX_Vector x2 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p23), vw[4u * b + 2u]);
            HVX_Vector x3 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p23), vw[4u * b + 3u]);
            hf_a3f_fwht32_f32_x4(&x0, &x1, &x2, &x3);
            vrf[4u * b + 0u] = x0;
            vrf[4u * b + 1u] = x1;
            vrf[4u * b + 2u] = x2;
            vrf[4u * b + 3u] = x3;
            const HVX_Vector a01 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(x0, v_absm), Q6_V_vand_VV(x1, v_absm));
            const HVX_Vector a23 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(x2, v_absm), Q6_V_vand_VV(x3, v_absm));
            vmax_abs = Q6_Vsf_vmax_VsfVsf(vmax_abs, Q6_Vsf_vmax_VsfVsf(a01, a23));
        }
        const float amax  = hf_a3f_hmax_f32(vmax_abs);
        const bool  am_ok = hf_a3f_isfinite_f32(amax) && (amax > 1e-30f);
        sa_bank[r]        = am_ok ? (amax * (1.0f / 32767.0f)) : 1.0f;
        const float invs  = am_ok ? (32767.0f * hf_a3f_rcp_pos_f32(amax)) : 0.0f;
        if (q == 0u) invs0 = invs;
        else         invs1 = invs;
    }

    asm volatile("" ::: "memory");

    const HVX_Vector v_inv0 = hf_a3f_vsplat_f32(invs0);
    const HVX_Vector v_inv1 = hf_a3f_vsplat_f32(invs1);
    const HVX_Vector * __restrict sp0 = (const HVX_Vector *)rf0;
    const HVX_Vector * __restrict sp1 = (const HVX_Vector *)rf1;
    for (uint32_t b = 0u; b < nblk; ++b) {
        HVX_Vector l0, h0, l1, h1;
        hf_a3f_quant_4vec_u16_rne_split(
            sp0[4u * b + 0u], sp0[4u * b + 1u], sp0[4u * b + 2u], sp0[4u * b + 3u],
            v_inv0, &l0, &h0);
        hf_a3f_quant_4vec_u16_rne_split(
            sp1[4u * b + 0u], sp1[4u * b + 1u], sp1[4u * b + 2u], sp1[4u * b + 3u],
            v_inv1, &l1, &h1);
        hf_a3f_store_cm_4rows_k128(t_base, b << 7, l0, h0, l1, h1);
    }
}

static __attribute__((noinline)) void hf_a3f_hvx_pack_one_rg(
    const hf_a3f_ctx_t *c, uint32_t ith, uint32_t ks,
    uint32_t tile, uint32_t slot_idx, uint32_t rg
) {
    const uint32_t row0   = tile * 32u + rg * 2u;
    const uint32_t r0     = row0 + 0u;
    const uint32_t r1     = row0 + 1u;
    const bool     v0_ok  = (r0 < c->M);
    const bool     v1_ok  = (r1 < c->M);
    const uint32_t K      = c->K;
    const uint32_t k_sub  = c->k_sub;
    const uint32_t k_off  = ks * k_sub;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_x80  = Q6_Vb_vsplat_R((int32_t)0x80u);
    float *sa_bank  = c->row_sa[ks];
    uint8_t *t_base = c->va + (size_t)slot_idx * c->va_slot_b + ((size_t)rg << 7);

    if (!v0_ok && !v1_ok) {
        if (r0 < HF_A3F_MAX_ROWS) sa_bank[r0] = 0.0f;
        if (r1 < HF_A3F_MAX_ROWS) sa_bank[r1] = 0.0f;
        for (uint32_t k = 0u; k < k_sub; k += 128u) {
            hf_a3f_store_cm_4rows_k128(t_base, k, v_zero, v_x80, v_zero, v_x80);
        }
        return;
    }

    if (c->a_is_bf16_rot) {
        const bool a_al = (((uintptr_t)c->op->va_a & 127u) == 0u) && ((K & 63u) == 0u);
        const uint16_t *xr0 = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)r0 * K + k_off;
        const uint16_t *xr1 = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)r1 * K + k_off;
        float invs0 = 0.0f, invs1 = 0.0f;
        const HVX_Vector v_7fff = Q6_Vh_vsplat_R(0x7FFF);

        for (uint32_t q = 0u; q < 2u; ++q) {
            const uint32_t r = row0 + q;
            if (r >= c->M) {
                if (r < HF_A3F_MAX_ROWS) sa_bank[r] = 0.0f;
                continue;
            }
            if (r + 2u < c->M) {
                hf_a3f_l2fetch_1d((const uint16_t *)(uintptr_t)c->op->va_a + (size_t)(r + 2u) * K + k_off, k_sub << 1);
            }
            float amax = 0.0f;
            if (c->k_splits == 1u && c->a_row_minmax != NULL) {
                const float mn = hf_a3f_fabs_f32(c->a_row_minmax[2u * r + 0u]);
                const float mx = hf_a3f_fabs_f32(c->a_row_minmax[2u * r + 1u]);
                amax = (mx > mn) ? mx : mn;
            } else {
                const uint16_t *xr = (q == 0u) ? xr0 : xr1;
                HVX_Vector vmax_u = v_zero;
                for (uint32_t kl = 0u; kl < k_sub; kl += 128u) {
                    const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr + kl +  0u) : hf_a3f_load_u(xr + kl +  0u);
                    const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr + kl + 64u) : hf_a3f_load_u(xr + kl + 64u);
                    vmax_u = Q6_Vuh_vmax_VuhVuh(vmax_u, Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(a0, v_7fff), Q6_V_vand_VV(a1, v_7fff)));
                }
                amax = hf_a3f_hmax_bf16_abs_u16(vmax_u);
            }
            const bool am_ok = hf_a3f_isfinite_f32(amax) && (amax > 1e-30f);
            const float sa   = am_ok ? (amax * (1.0f / 32767.0f)) : 1.0f;
            const float invs = am_ok ? (32767.0f * hf_a3f_rcp_pos_f32(amax)) : 0.0f;
            sa_bank[r] = sa;
            if (q == 0u) invs0 = invs;
            else         invs1 = invs;
        }

        const HVX_Vector v_inv0 = hf_a3f_vsplat_f32(invs0);
        const HVX_Vector v_inv1 = hf_a3f_vsplat_f32(invs1);
        for (uint32_t kl = 0u; kl < k_sub; kl += 128u) {
            HVX_Vector l0 = v_zero, h0 = v_x80, l1 = v_zero, h1 = v_x80;
            if (v0_ok) {
                const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr0 + kl +  0u) : hf_a3f_load_u(xr0 + kl +  0u);
                const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr0 + kl + 64u) : hf_a3f_load_u(xr0 + kl + 64u);
                HVX_VectorPair p01 = hf_a3f_seq_bf16_to_f32pair(a0);
                HVX_VectorPair p23 = hf_a3f_seq_bf16_to_f32pair(a1);
                hf_a3f_quant_4vec_u16_rne_split(Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23), v_inv0, &l0, &h0);
            }
            if (v1_ok) {
                const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr1 + kl +  0u) : hf_a3f_load_u(xr1 + kl +  0u);
                const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr1 + kl + 64u) : hf_a3f_load_u(xr1 + kl + 64u);
                HVX_VectorPair p01 = hf_a3f_seq_bf16_to_f32pair(a0);
                HVX_VectorPair p23 = hf_a3f_seq_bf16_to_f32pair(a1);
                hf_a3f_quant_4vec_u16_rne_split(Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23), v_inv1, &l1, &h1);
            }
            hf_a3f_store_cm_4rows_k128(t_base, kl, l0, h0, l1, h1);
        }
        return;
    }

    const HVX_Vector v_absm = Q6_V_vsplat_R(0x7FFFFFFF);
    float *rf0 = c->rot_base + (size_t)ith * 2u * c->rot_stride;
    float *rf1 = rf0 + c->rot_stride;
    const bool do_op70 = c->do_op70;
    const bool do_fold = (c->eff_wf != NULL);
    const bool do_h32  = c->use_h32;
    const bool in_f32  = c->a_is_f32;
    const bool in_bf16 = c->a_is_bf16;
    const bool a_al    = (((uintptr_t)c->op->va_a & 127u) == 0u) && ((K & 63u) == 0u);
    const bool wf_al   = do_fold && (((uintptr_t)c->eff_wf & 127u) == 0u);
    const float inv_K  = do_op70 ? hf_a3f_rcp_pos_f32((float)K) : 0.0f;
    float invs0 = 0.0f, invs1 = 0.0f;

    for (uint32_t q = 0u; q < 2u; ++q) {
        const uint32_t r = row0 + q;
        float *rf = (q == 0u) ? rf0 : rf1;
        if (r >= c->M) {
            if (r < HF_A3F_MAX_ROWS) sa_bank[r] = 0.0f;
            continue;
        }
        if (r + 1u < c->M) {
            const uint32_t rb_prefetch = k_sub * (in_f32 ? 4u : 2u);
            const uint8_t *nxt = (const uint8_t *)(uintptr_t)c->op->va_a
                               + ((size_t)(r + 1u) * K + k_off) * (in_f32 ? 4u : 2u);
            hf_a3f_l2fetch_1d(nxt, rb_prefetch);
        }

        float inv_rms = 1.0f;
        if (do_op70) {
            HVX_Vector s0 = v_zero, s1 = v_zero;
            if (in_f32) {
                const float *xr = (const float *)(uintptr_t)c->op->va_a + (size_t)r * K;
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_Vector x0 = a_al ? *(const HVX_Vector *)(xr + k +  0u) : hf_a3f_load_u(xr + k +  0u);
                    const HVX_Vector x1 = a_al ? *(const HVX_Vector *)(xr + k + 32u) : hf_a3f_load_u(xr + k + 32u);
                    const HVX_Vector x2 = a_al ? *(const HVX_Vector *)(xr + k + 64u) : hf_a3f_load_u(xr + k + 64u);
                    const HVX_Vector x3 = a_al ? *(const HVX_Vector *)(xr + k + 96u) : hf_a3f_load_u(xr + k + 96u);
                    s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, x0), Q6_Vsf_vmpy_VsfVsf(x1, x1)));
                    s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, x2), Q6_Vsf_vmpy_VsfVsf(x3, x3)));
                }
            } else if (in_bf16) {
                const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)r * K;
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_VectorPair p01 = hf_a3f_seq_bf16_to_f32pair(a_al ? *(const HVX_Vector *)(xr + k +  0u) : hf_a3f_load_u(xr + k +  0u));
                    const HVX_VectorPair p23 = hf_a3f_seq_bf16_to_f32pair(a_al ? *(const HVX_Vector *)(xr + k + 64u) : hf_a3f_load_u(xr + k + 64u));
                    const HVX_Vector x0 = Q6_V_lo_W(p01), x1 = Q6_V_hi_W(p01);
                    const HVX_Vector x2 = Q6_V_lo_W(p23), x3 = Q6_V_hi_W(p23);
                    s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, x0), Q6_Vsf_vmpy_VsfVsf(x1, x1)));
                    s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, x2), Q6_Vsf_vmpy_VsfVsf(x3, x3)));
                }
            } else {
                const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)r * K;
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_Vector h0 = a_al ? *(const HVX_Vector *)(xr + k +  0u) : hf_a3f_load_u(xr + k +  0u);
                    const HVX_Vector h1 = a_al ? *(const HVX_Vector *)(xr + k + 64u) : hf_a3f_load_u(xr + k + 64u);
                    const HVX_VectorPair sq0 = Q6_Wsf_vmpy_VhfVhf(h0, h0);
                    const HVX_VectorPair sq1 = Q6_Wsf_vmpy_VhfVhf(h1, h1);
                    s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq0), Q6_V_hi_W(sq0)));
                    s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq1), Q6_V_hi_W(sq1)));
                }
            }
            const float mean = hf_a3f_hsum_f32(Q6_Vsf_vadd_VsfVsf(s0, s1)) * inv_K;
            inv_rms = (hf_a3f_isfinite_f32(mean) && mean >= 0.0f)
                    ? hf_a3f_rsqrt_pos_f32(mean + c->op70_eps) : 0.0f;
            if (!hf_a3f_isfinite_f32(inv_rms)) inv_rms = 0.0f;
        }

        const HVX_Vector v_ir = hf_a3f_vsplat_f32(inv_rms);
        HVX_Vector vmax_abs = v_zero;
        for (uint32_t kl = 0u; kl < k_sub; kl += 128u) {
            const uint32_t k = k_off + kl;
            HVX_Vector x0, x1, x2, x3;
            if (in_f32) {
                const float *xr = (const float *)(uintptr_t)c->op->va_a + (size_t)r * K + k;
                if (a_al) {
                    x0 = *(const HVX_Vector *)(xr +  0u); x1 = *(const HVX_Vector *)(xr + 32u);
                    x2 = *(const HVX_Vector *)(xr + 64u); x3 = *(const HVX_Vector *)(xr + 96u);
                } else {
                    x0 = hf_a3f_load_u(xr +  0u); x1 = hf_a3f_load_u(xr + 32u);
                    x2 = hf_a3f_load_u(xr + 64u); x3 = hf_a3f_load_u(xr + 96u);
                }
            } else {
                const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)r * K + k;
                const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr +  0u) : hf_a3f_load_u(xr +  0u);
                const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr + 64u) : hf_a3f_load_u(xr + 64u);
                const HVX_VectorPair p01 = in_bf16 ? hf_a3f_seq_bf16_to_f32pair(a0) : hf_a3f_seq_f16_to_f32pair(a0);
                const HVX_VectorPair p23 = in_bf16 ? hf_a3f_seq_bf16_to_f32pair(a1) : hf_a3f_seq_f16_to_f32pair(a1);
                x0 = Q6_V_lo_W(p01); x1 = Q6_V_hi_W(p01);
                x2 = Q6_V_lo_W(p23); x3 = Q6_V_hi_W(p23);
            }
            if (do_op70) {
                x0 = Q6_Vsf_vmpy_VsfVsf(x0, v_ir);
                x1 = Q6_Vsf_vmpy_VsfVsf(x1, v_ir);
                x2 = Q6_Vsf_vmpy_VsfVsf(x2, v_ir);
                x3 = Q6_Vsf_vmpy_VsfVsf(x3, v_ir);
            }
            if (do_fold) {
                if (wf_al) {
                    x0 = Q6_Vsf_vmpy_VsfVsf(x0, *(const HVX_Vector *)(c->eff_wf + k +  0u));
                    x1 = Q6_Vsf_vmpy_VsfVsf(x1, *(const HVX_Vector *)(c->eff_wf + k + 32u));
                    x2 = Q6_Vsf_vmpy_VsfVsf(x2, *(const HVX_Vector *)(c->eff_wf + k + 64u));
                    x3 = Q6_Vsf_vmpy_VsfVsf(x3, *(const HVX_Vector *)(c->eff_wf + k + 96u));
                } else {
                    x0 = Q6_Vsf_vmpy_VsfVsf(x0, hf_a3f_load_u(c->eff_wf + k +  0u));
                    x1 = Q6_Vsf_vmpy_VsfVsf(x1, hf_a3f_load_u(c->eff_wf + k + 32u));
                    x2 = Q6_Vsf_vmpy_VsfVsf(x2, hf_a3f_load_u(c->eff_wf + k + 64u));
                    x3 = Q6_Vsf_vmpy_VsfVsf(x3, hf_a3f_load_u(c->eff_wf + k + 96u));
                }
            }
            if (do_h32) hf_a3f_fwht32_f32_x4(&x0, &x1, &x2, &x3);
            *(HVX_Vector *)(rf + kl +  0u) = x0;
            *(HVX_Vector *)(rf + kl + 32u) = x1;
            *(HVX_Vector *)(rf + kl + 64u) = x2;
            *(HVX_Vector *)(rf + kl + 96u) = x3;
            const HVX_Vector a01 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(x0, v_absm), Q6_V_vand_VV(x1, v_absm));
            const HVX_Vector a23 = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(x2, v_absm), Q6_V_vand_VV(x3, v_absm));
            vmax_abs = Q6_Vsf_vmax_VsfVsf(vmax_abs, Q6_Vsf_vmax_VsfVsf(a01, a23));
        }
        const float amax  = hf_a3f_hmax_f32(vmax_abs);
        const bool  am_ok = hf_a3f_isfinite_f32(amax) && (amax > 1e-30f);
        const float sa    = am_ok ? (amax * (1.0f / 32767.0f)) : 1.0f;
        const float invs  = am_ok ? (32767.0f * hf_a3f_rcp_pos_f32(amax)) : 0.0f;
        sa_bank[r] = sa;
        if (q == 0u) invs0 = invs;
        else         invs1 = invs;
    }

    const HVX_Vector v_inv0 = hf_a3f_vsplat_f32(invs0);
    const HVX_Vector v_inv1 = hf_a3f_vsplat_f32(invs1);
    const HVX_Vector * __restrict sp0 = (const HVX_Vector *)rf0;
    const HVX_Vector * __restrict sp1 = (const HVX_Vector *)rf1;
    const uint32_t nblk = k_sub >> 7;
    for (uint32_t b = 0u; b < nblk; ++b) {
        HVX_Vector l0 = v_zero, h0 = v_x80, l1 = v_zero, h1 = v_x80;
        if (v0_ok) {
            hf_a3f_quant_4vec_u16_rne_split(
                sp0[4u * b + 0u], sp0[4u * b + 1u], sp0[4u * b + 2u], sp0[4u * b + 3u],
                v_inv0, &l0, &h0);
        }
        if (v1_ok) {
            hf_a3f_quant_4vec_u16_rne_split(
                sp1[4u * b + 0u], sp1[4u * b + 1u], sp1[4u * b + 2u], sp1[4u * b + 3u],
                v_inv1, &l1, &h1);
        }
        hf_a3f_store_cm_4rows_k128(t_base, b << 7, l0, h0, l1, h1);
    }
}

static __attribute__((noinline)) void hf_a3f_hvx_copy_meta_col(
    const hf_a3f_ctx_t *c, uint32_t m_idx, uint32_t ks, uint32_t col_tile
) {
    const uint32_t col0 = col_tile * 32u;
    const uint8_t *src_vh = c->pre_vh_ddr[m_idx] + ((size_t)ks * c->nt + col_tile) * 256u;
    const float   *src_sc = c->pre_sc_sh_ddr[m_idx] + (size_t)ks * c->N + col0;
    HVX_Vector v_lo = hf_a3f_load_u(src_vh + 0u);
    HVX_Vector v_hi = hf_a3f_load_u(src_vh + 128u);
    HVX_Vector v_sc = hf_a3f_load_u(src_sc);
#if (__HEXAGON_ARCH__ < 81)
    if (!c->meta_from_wcache[m_idx]) {
        const HVX_Vector v_sh   = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_lo, 10), Q6_V_vsplat_R(0x3F));
        const HVX_Vector v_16   = Q6_V_vsplat_R(16);
        const HVX_VectorPred q_gt16 = Q6_Q_vcmp_gt_VwVw(v_sh, v_16);
        const HVX_Vector v_diff = Q6_V_vmux_QVV(q_gt16, Q6_Vw_vsub_VwVw(v_sh, v_16), Q6_V_vzero());
        const HVX_Vector v_shc  = Q6_V_vmux_QVV(q_gt16, v_16, v_sh);
        const HVX_Vector v_mul  = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(127), v_diff), 23);
        v_lo = Q6_Vw_vasl_VwR(v_shc, 10);
        v_sc = Q6_Vsf_vmpy_VsfVsf(v_sc, v_mul);
    }
#endif
    HVX_Vector *vh = (HVX_Vector *)(c->vh_res[m_idx][ks] + (size_t)col_tile * 256u);
    vh[0] = v_lo;
    vh[1] = v_hi;
    *(HVX_Vector *)(c->sc_sh[m_idx] + (size_t)ks * c->N + col0) = v_sc;
}

static __attribute__((noinline)) void hf_a3f_hvx_bake_bias_one_col(
    const hf_a3f_ctx_t *c, uint32_t m_idx, uint32_t ks, uint32_t n0, uint32_t j, uint32_t b_buf
) {
    const uint32_t col_tile = n0 + j;
    const uint32_t col0     = col_tile * 32u;
    HVX_Vector *vh = (HVX_Vector *)(c->vh_res[m_idx][ks] + (size_t)col_tile * 256u);

    const HVX_Vector v_ones = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one  = Q6_V_vsplat_R(1);
    const size_t col_v = (size_t)c->kt_sub * 1024u;
    const HVX_Vector *vp = (const HVX_Vector *)(c->vb[b_buf][m_idx] + (size_t)j * col_v);

    HVX_Vector acc_abs = v_zero, acc_sum = v_zero, acc_sq = v_zero, max_blk_l1 = v_zero;
    for (uint32_t tk = 0u; tk < c->kt_sub; ++tk) {
        const HVX_Vector *tp = vp + (size_t)tk * 8u;
        HVX_Vector blk_l1 = v_zero;
        for (uint32_t v = 0u; v < 8u; ++v) {
            const HVX_Vector w  = tp[v];
            const HVX_Vector aw = Q6_Vb_vmax_VbVb(w, Q6_Vb_vsub_VbVb_sat(v_zero, w));
            blk_l1  = Q6_Vuw_vrmpyacc_VuwVubVub(blk_l1, aw, v_ones);
            acc_sq  = Q6_Vw_vrmpyacc_VwVbVb(acc_sq, w, w);
            acc_sum = Q6_Vw_vrmpyacc_VwVbVb(acc_sum, w, v_ones);
        }
        acc_abs    = Q6_Vw_vadd_VwVw(acc_abs, blk_l1);
        max_blk_l1 = Q6_Vw_vmax_VwVw(max_blk_l1, blk_l1);
    }

    const HVX_Vector abs_sum = Q6_Vw_vmax_VwVw(acc_sum, Q6_Vw_vsub_VwVw(v_zero, acc_sum));
    const HVX_Vector v_coh   = Q6_Vw_vmax_VwVw(abs_sum, Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(max_blk_l1, 1), max_blk_l1));
    const HVX_Vector v_sqf   = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(acc_sq), hf_a3f_vsplat_f32(1.0f));
    HVX_Vector v_rsq         = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5F375A86), Q6_Vw_vasr_VwR(v_sqf, 1));
    const HVX_Vector v_half  = Q6_Vsf_vmpy_VsfVsf(v_sqf, hf_a3f_vsplat_f32(0.5f));
    const HVX_Vector v_1p5   = hf_a3f_vsplat_f32(1.5f);
    v_rsq = Q6_Vsf_vmpy_VsfVsf(v_rsq, Q6_Vsf_vsub_VsfVsf(v_1p5, Q6_Vsf_vmpy_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(v_rsq, v_rsq))));
    v_rsq = Q6_Vsf_vmpy_VsfVsf(v_rsq, Q6_Vsf_vsub_VsfVsf(v_1p5, Q6_Vsf_vmpy_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(v_rsq, v_rsq))));
    const HVX_Vector v_gaus  = Q6_Vw_equals_Vsf(
        Q6_Vsf_vadd_VsfVsf(
            Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v_sqf, v_rsq), hf_a3f_vsplat_f32(5.5f)),
            hf_a3f_vsplat_f32(16.0f)
        )
    );
    const HVX_Vector v_bnd = Q6_Vw_vmin_VwVw(acc_abs, Q6_Vw_vmax_VwVw(v_gaus, v_coh));

    HVX_Vector v_rsh = Q6_V_vsplat_R(8);
    for (uint32_t b = 8u; b < 22u; ++b) {
        const HVX_VectorPred q_gt = Q6_Q_vcmp_gt_VwVw(v_bnd, Q6_V_vsplat_R((int32_t)((1u << b) - 1u)));
        v_rsh = Q6_Vw_vadd_VwVw(v_rsh, Q6_V_vmux_QVV(q_gt, v_one, v_zero));
    }
    const HVX_Vector v_sh    = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_rsh);
    const HVX_Vector v_pow2r = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(127), v_rsh), 23);
    const HVX_Vector v_lo    = Q6_Vw_vasl_VwR(v_sh, 10);
    const HVX_Vector v_hi    = Q6_Vw_vsub_VwVw(v_zero, Q6_Vw_vasl_VwR(acc_sum, 7));
    const HVX_Vector v_sc    = Q6_Vsf_vmpy_VsfVsf(hf_a3f_load_u(c->col_scale[m_idx] + col0), v_pow2r);

    *(HVX_Vector *)(c->sc_sh[m_idx] + (size_t)ks * c->N + col0) = v_sc;
    vh[0] = v_lo;
    vh[1] = v_hi;
    if (c->wcache_fill[m_idx] != NULL) {
        HVX_Vector *dvh = (HVX_Vector *)(c->wcache_fill[m_idx]->vh_ddr + ((size_t)ks * c->nt + col_tile) * 256u);
        dvh[0] = v_lo;
        dvh[1] = v_hi;
        *(HVX_Vector *)(c->wcache_fill[m_idx]->sc_sh_ddr + (size_t)ks * c->N + col0) = v_sc;
    }
}

static inline float *hf_a3f_ystage_f32_slot_ptr(const hf_a3f_ctx_t *c, uint32_t sl) {
    if (c->use_vy_vtcm) {
        return (float *)((uint8_t *)c->vy_f32 + (size_t)sl * c->vy_slot_b);
    }
    return c->y_stage_f32 + (size_t)sl * 32u * (size_t)c->N;
}

static __attribute__((noinline)) void hf_a3f_drain_postnorm_f32_unit(
    const hf_a3f_ctx_t *c, const hf_a3f_vc_job_t *jb, uint32_t u
) {
    const uint32_t pi_rel  = u >> 3;
    const uint32_t rg      = u & 7u;
    const uint32_t ti      = jb->pi0 + pi_rel;
    const uint32_t tile32  = jb->w_base + ti;
    const uint32_t rm0     = tile32 * 32u + rg * 4u;
    if (rm0 >= c->M) return;

    const uint32_t nv       = HF_A3F_MIN(4u, c->M - rm0);
    const uint32_t n0       = jb->n0;
    const uint32_t bn_cur   = jb->bn_cur;
    const uint32_t rb       = jb->rb;
    const uint32_t ks       = jb->ks;
    const uint32_t N        = c->N;
    const bool     is_first = (ks == 0u);
    const bool     is_final = (ks + 1u == c->k_splits);
    float         *y_tile   = hf_a3f_ystage_f32_slot_ptr(c, ti);
    const bool     y_al     = (((uintptr_t)y_tile & 127u) == 0u);

    const float *sa_bank = c->row_sa[ks];
    const float *sc_bank = c->sc_sh[0] + (size_t)ks * N;
    const int32_t sa0 = (nv > 0u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 0u]) : 0;
    const int32_t sa1 = (nv > 1u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 1u]) : 0;
    const int32_t sa2 = (nv > 2u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 2u]) : 0;
    const int32_t sa3 = (nv > 3u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 3u]) : 0;

    const uint8_t *vc_tile0 = c->vc[rb][0] + (size_t)pi_rel * (size_t)bn_cur * 2048u;
    HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero(), sq2 = Q6_V_vzero(), sq3 = Q6_V_vzero();
    float *yr0 = y_tile + (size_t)(rg * 4u + 0u) * N;
    float *yr1 = y_tile + (size_t)(rg * 4u + 1u) * N;
    float *yr2 = y_tile + (size_t)(rg * 4u + 2u) * N;
    float *yr3 = y_tile + (size_t)(rg * 4u + 3u) * N;
    const bool y_al_all = y_al && ((N & 31u) == 0u);

    if (c->k_splits == 1u && nv == 4u && y_al_all) {
        const uint32_t col_base = n0 * 32u;
        HVX_Vector * __restrict vy0 = (HVX_Vector *)(yr0 + col_base);
        HVX_Vector * __restrict vy1 = (HVX_Vector *)(yr1 + col_base);
        HVX_Vector * __restrict vy2 = (HVX_Vector *)(yr2 + col_base);
        HVX_Vector * __restrict vy3 = (HVX_Vector *)(yr3 + col_base);
        const HVX_Vector * __restrict vsc = (const HVX_Vector *)(sc_bank + col_base);
        const HVX_Vector vsa0 = Q6_V_vsplat_R(sa0);
        const HVX_Vector vsa1 = Q6_V_vsplat_R(sa1);
        const HVX_Vector vsa2 = Q6_V_vsplat_R(sa2);
        const HVX_Vector vsa3 = Q6_V_vsplat_R(sa3);
        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            HVX_Vector r0, r1, r2, r3;
            hf_a3f_unpack_2x1_rg4(vc_tile0 + (size_t)bj * 2048u, rg, &r0, &r1, &r2, &r3);
            const HVX_Vector sc = vsc[bj];
            const HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r0), Q6_Vsf_vmpy_VsfVsf(vsa0, sc));
            const HVX_Vector y1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r1), Q6_Vsf_vmpy_VsfVsf(vsa1, sc));
            const HVX_Vector y2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r2), Q6_Vsf_vmpy_VsfVsf(vsa2, sc));
            const HVX_Vector y3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r3), Q6_Vsf_vmpy_VsfVsf(vsa3, sc));
            vy0[bj] = y0;
            vy1[bj] = y1;
            vy2[bj] = y2;
            vy3[bj] = y3;
            sq0 = Q6_Vsf_vadd_VsfVsf(sq0, Q6_Vsf_vmpy_VsfVsf(y0, y0));
            sq1 = Q6_Vsf_vadd_VsfVsf(sq1, Q6_Vsf_vmpy_VsfVsf(y1, y1));
            sq2 = Q6_Vsf_vadd_VsfVsf(sq2, Q6_Vsf_vmpy_VsfVsf(y2, y2));
            sq3 = Q6_Vsf_vadd_VsfVsf(sq3, Q6_Vsf_vmpy_VsfVsf(y3, y3));
        }
        float *sq_bank = c->row_sq_s[rb];
        sq_bank[rm0 + 0u] += hf_a3f_hsum_f32(sq0);
        sq_bank[rm0 + 1u] += hf_a3f_hsum_f32(sq1);
        sq_bank[rm0 + 2u] += hf_a3f_hsum_f32(sq2);
        sq_bank[rm0 + 3u] += hf_a3f_hsum_f32(sq3);
        return;
    }

    for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
        const uint32_t col = (n0 + bj) * 32u;
        HVX_Vector r0, r1, r2, r3;
        hf_a3f_unpack_2x1_rg4(vc_tile0 + (size_t)bj * 2048u, rg, &r0, &r1, &r2, &r3);
        const HVX_Vector sc = *(const HVX_Vector *)(sc_bank + col);

#define HF_A3F_POST_ACC_ROW(Q_OK, R_VEC, SA_BITS, YR_PTR, SQ_VEC) do {                          \
    if (Q_OK) {                                                                                 \
        HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(R_VEC),                             \
                            Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(SA_BITS), sc));                    \
        float *_d = (YR_PTR) + col;                                                             \
        if (!is_first) {                                                                        \
            _y = Q6_Vsf_vadd_VsfVsf(_y, y_al ? *(const HVX_Vector *)_d : hf_a3f_load_u(_d));    \
        }                                                                                       \
        if (is_final) {                                                                         \
            (SQ_VEC) = Q6_Vsf_vadd_VsfVsf((SQ_VEC), Q6_Vsf_vmpy_VsfVsf(_y, _y));                \
        }                                                                                       \
        if (y_al) *(HVX_Vector *)_d = _y;                                                       \
        else      hf_a3f_store_u(_d, _y);                                                       \
    }                                                                                           \
} while (0)
        HF_A3F_POST_ACC_ROW(nv > 0u, r0, sa0, yr0, sq0);
        HF_A3F_POST_ACC_ROW(nv > 1u, r1, sa1, yr1, sq1);
        HF_A3F_POST_ACC_ROW(nv > 2u, r2, sa2, yr2, sq2);
        HF_A3F_POST_ACC_ROW(nv > 3u, r3, sa3, yr3, sq3);
#undef HF_A3F_POST_ACC_ROW
    }

    if (is_final) {
        float *sq_bank = c->row_sq_s[rb];
        if (nv > 0u) sq_bank[rm0 + 0u] += hf_a3f_hsum_f32(sq0);
        if (nv > 1u) sq_bank[rm0 + 1u] += hf_a3f_hsum_f32(sq1);
        if (nv > 2u) sq_bank[rm0 + 2u] += hf_a3f_hsum_f32(sq2);
        if (nv > 3u) sq_bank[rm0 + 3u] += hf_a3f_hsum_f32(sq3);
    }
}

static __attribute__((noinline)) void hf_a3f_drain_gateres_unit(
    const hf_a3f_ctx_t *c, uint32_t ith, const hf_a3f_vc_job_t *jb, uint32_t u
) {
    const uint32_t pi_rel  = u >> 3;
    const uint32_t rg      = u & 7u;
    const uint32_t ti      = jb->pi0 + pi_rel;
    const uint32_t tile32  = jb->w_base + ti;
    const uint32_t rm0     = tile32 * 32u + rg * 4u;
    if (rm0 >= c->M) return;

    const uint32_t nv       = HF_A3F_MIN(4u, c->M - rm0);
    const uint32_t n0       = jb->n0;
    const uint32_t bn_cur   = jb->bn_cur;
    const uint32_t rb       = jb->rb;
    const uint32_t ks       = jb->ks;
    const uint32_t N        = c->N;
    const bool     is_first = (ks == 0u);
    const bool     is_final = (ks + 1u == c->k_splits);
    float         *y_tile   = (c->k_splits > 1u) ? hf_a3f_ystage_f32_slot_ptr(c, ti) : NULL;
    const uint8_t *vc_tile0 = c->vc[rb][0] + (size_t)pi_rel * (size_t)bn_cur * 2048u;
    const float   *sa_bank  = c->row_sa[ks];
    const float   *sc_bank  = c->sc_sh[0] + (size_t)ks * N;
    float         *dtmp     = c->drain_tmp + (size_t)ith * (size_t)HF_A3F_DRAIN_TMP_STRIDE;

    const int32_t sa0 = (nv > 0u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 0u]) : 0;
    const int32_t sa1 = (nv > 1u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 1u]) : 0;
    const int32_t sa2 = (nv > 2u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 2u]) : 0;
    const int32_t sa3 = (nv > 3u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 3u]) : 0;

    if (!is_final && y_tile != NULL) {
        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t col = (n0 + bj) * 32u;
            HVX_Vector r0, r1, r2, r3;
            hf_a3f_unpack_2x1_rg4(vc_tile0 + (size_t)bj * 2048u, rg, &r0, &r1, &r2, &r3);
            const HVX_Vector sc = *(const HVX_Vector *)(sc_bank + col);
#define HF_A3F_GR_STAGE_ROW(Q_IDX, R_VEC, SA_BITS) do {                                         \
    if (nv > (Q_IDX)) {                                                                         \
        float *_dy = y_tile + (size_t)(rg * 4u + (Q_IDX)) * N + col;                            \
        HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(R_VEC),                             \
                            Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(SA_BITS), sc));                    \
        if (!is_first) _y = Q6_Vsf_vadd_VsfVsf(_y, hf_a3f_load_u(_dy));                         \
        hf_a3f_store_u(_dy, _y);                                                                \
    }                                                                                           \
} while (0)
            HF_A3F_GR_STAGE_ROW(0u, r0, sa0);
            HF_A3F_GR_STAGE_ROW(1u, r1, sa1);
            HF_A3F_GR_STAGE_ROW(2u, r2, sa2);
            HF_A3F_GR_STAGE_ROW(3u, r3, sa3);
#undef HF_A3F_GR_STAGE_ROW
        }
        return;
    }

    if (c->x_is_f32) {
        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t col = (n0 + bj) * 32u;
            HVX_Vector r0, r1, r2, r3;
            hf_a3f_unpack_2x1_rg4(vc_tile0 + (size_t)bj * 2048u, rg, &r0, &r1, &r2, &r3);
            const HVX_Vector sc = *(const HVX_Vector *)(sc_bank + col);
            const HVX_Vector ga = hf_a3f_load_u(c->post_eff_w + col);
#define HF_A3F_GR_F32_ROW(Q_IDX, R_VEC, SA_BITS) do {                                           \
    if (nv > (Q_IDX)) {                                                                         \
        const uint32_t _r = rm0 + (Q_IDX);                                                      \
        const float *_xr  = (const float *)(uintptr_t)c->op->va_b3 + (size_t)_r * N + col;      \
        float       *_xo  = (float *)(uintptr_t)c->op->va_c + (size_t)_r * N + col;             \
        HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(R_VEC),                             \
                            Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(SA_BITS), sc));                    \
        if (!is_first && y_tile != NULL) {                                                      \
            _y = Q6_Vsf_vadd_VsfVsf(_y, hf_a3f_load_u(y_tile + (size_t)(rg * 4u + (Q_IDX)) * N + col)); \
        }                                                                                       \
        hf_a3f_store_u(_xo, Q6_Vsf_vadd_VsfVsf(hf_a3f_load_u(_xr), Q6_Vsf_vmpy_VsfVsf(ga, _y)));\
    }                                                                                           \
} while (0)
            HF_A3F_GR_F32_ROW(0u, r0, sa0);
            HF_A3F_GR_F32_ROW(1u, r1, sa1);
            HF_A3F_GR_F32_ROW(2u, r2, sa2);
            HF_A3F_GR_F32_ROW(3u, r3, sa3);
#undef HF_A3F_GR_F32_ROW
        }
        return;
    }

    const bool n0_even = ((n0 & 1u) == 0u) && ((N & 63u) == 0u);
    const bool x_al    = n0_even && (((uintptr_t)c->op->va_b3 & 127u) == 0u);
    const bool c_al    = n0_even && (((uintptr_t)c->op->va_c & 127u) == 0u);

#define HF_A3F_GR_PREP_PAIR(BJ_VAR, HAS_B_VAR, COL0_VAR) do {                                   \
    for (uint32_t _t = 0u; _t < ((HAS_B_VAR) ? 2u : 1u); ++_t) {                                \
        const uint32_t _col = (COL0_VAR) + _t * 32u;                                            \
        HVX_Vector _r0, _r1, _r2, _r3;                                                          \
        hf_a3f_unpack_2x1_rg4(vc_tile0 + (size_t)((BJ_VAR) + _t) * 2048u, rg, &_r0, &_r1, &_r2, &_r3); \
        const HVX_Vector _sc = *(const HVX_Vector *)(sc_bank + _col);                           \
        const HVX_Vector _g  = hf_a3f_load_u(c->post_eff_w + _col);                             \
        if (nv > 0u) {                                                                          \
            HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(_r0), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa0), _sc)); \
            if (!is_first && y_tile != NULL) _y = Q6_Vsf_vadd_VsfVsf(_y, hf_a3f_load_u(y_tile + (size_t)(rg * 4u + 0u) * N + _col)); \
            *(HVX_Vector *)(dtmp + (0u * 2u + _t) * 32u) = Q6_Vsf_vmpy_VsfVsf(_g, _y);          \
        }                                                                                       \
        if (nv > 1u) {                                                                          \
            HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(_r1), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa1), _sc)); \
            if (!is_first && y_tile != NULL) _y = Q6_Vsf_vadd_VsfVsf(_y, hf_a3f_load_u(y_tile + (size_t)(rg * 4u + 1u) * N + _col)); \
            *(HVX_Vector *)(dtmp + (1u * 2u + _t) * 32u) = Q6_Vsf_vmpy_VsfVsf(_g, _y);          \
        }                                                                                       \
        if (nv > 2u) {                                                                          \
            HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(_r2), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa2), _sc)); \
            if (!is_first && y_tile != NULL) _y = Q6_Vsf_vadd_VsfVsf(_y, hf_a3f_load_u(y_tile + (size_t)(rg * 4u + 2u) * N + _col)); \
            *(HVX_Vector *)(dtmp + (2u * 2u + _t) * 32u) = Q6_Vsf_vmpy_VsfVsf(_g, _y);          \
        }                                                                                       \
        if (nv > 3u) {                                                                          \
            HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(_r3), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa3), _sc)); \
            if (!is_first && y_tile != NULL) _y = Q6_Vsf_vadd_VsfVsf(_y, hf_a3f_load_u(y_tile + (size_t)(rg * 4u + 3u) * N + _col)); \
            *(HVX_Vector *)(dtmp + (3u * 2u + _t) * 32u) = Q6_Vsf_vmpy_VsfVsf(_g, _y);          \
        }                                                                                       \
    }                                                                                           \
} while (0)

    if (c->x_is_bf16) {
        for (uint32_t bj = 0u; bj < bn_cur; bj += 2u) {
            const bool has_b    = (bj + 1u < bn_cur);
            const uint32_t col0 = (n0 + bj) * 32u;
            HF_A3F_GR_PREP_PAIR(bj, has_b, col0);
            for (uint32_t q = 0u; q < nv; ++q) {
                const uint32_t r    = rm0 + q;
                const uint16_t *xr  = (const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * N + col0;
                uint16_t       *xo  = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N + col0;
                const HVX_Vector gy0 = *(const HVX_Vector *)(dtmp + (q * 2u + 0u) * 32u);
                if (has_b) {
                    const HVX_Vector gy1 = *(const HVX_Vector *)(dtmp + (q * 2u + 1u) * 32u);
                    const HVX_VectorPair xp = hf_a3f_seq_bf16_to_f32pair(x_al ? *(const HVX_Vector *)xr : hf_a3f_load_u(xr));
                    const HVX_Vector ob = hf_a3f_f32pair_to_seq_bf16_rne(
                        Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), gy0),
                        Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), gy1));
                    if (c_al) *(HVX_Vector *)xo = ob;
                    else      hf_a3f_store_u(xo, ob);
                } else {
                    const HVX_VectorPair xp = hf_a3f_seq_bf16_to_f32pair(hf_a3f_load64_hvx(xr));
                    hf_a3f_store64_hvx(xo, hf_a3f_f32pair_to_seq_bf16_rne(
                        Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), gy0), Q6_V_vzero()));
                }
            }
        }
    } else {
        for (uint32_t bj = 0u; bj < bn_cur; bj += 2u) {
            const bool has_b    = (bj + 1u < bn_cur);
            const uint32_t col0 = (n0 + bj) * 32u;
            HF_A3F_GR_PREP_PAIR(bj, has_b, col0);
            for (uint32_t q = 0u; q < nv; ++q) {
                const uint32_t r    = rm0 + q;
                const uint16_t *xr  = (const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * N + col0;
                uint16_t       *xo  = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N + col0;
                const HVX_Vector gy0 = *(const HVX_Vector *)(dtmp + (q * 2u + 0u) * 32u);
                if (has_b) {
                    const HVX_Vector gy1 = *(const HVX_Vector *)(dtmp + (q * 2u + 1u) * 32u);
                    const HVX_VectorPair xp = hf_a3f_seq_f16_to_f32pair(x_al ? *(const HVX_Vector *)xr : hf_a3f_load_u(xr));
                    const HVX_Vector oh = hf_a3f_f32pair_to_seq_f16(
                        Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), gy0),
                        Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), gy1));
                    if (c_al) *(HVX_Vector *)xo = oh;
                    else      hf_a3f_store_u(xo, oh);
                } else {
                    const HVX_VectorPair xp = hf_a3f_seq_f16_to_f32pair(hf_a3f_load64_hvx(xr));
                    hf_a3f_store64_hvx(xo, hf_a3f_f32pair_to_seq_f16(
                        Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), gy0), Q6_V_vzero()));
                }
            }
        }
    }
#undef HF_A3F_GR_PREP_PAIR
}

static __attribute__((noinline)) void hf_a3f_drain_op20_unit(
    const hf_a3f_ctx_t *c, uint32_t ith, const hf_a3f_vc_job_t *jb, uint32_t u
) {
    const uint32_t pi_rel   = u >> 3;
    const uint32_t rg       = u & 7u;
    const uint32_t ti       = jb->pi0 + pi_rel;
    const uint32_t tile32   = jb->w_base + ti;
    const uint32_t rm0      = tile32 * 32u + rg * 4u;
    if (rm0 >= c->M) return;

    const uint32_t nv       = HF_A3F_MIN(4u, c->M - rm0);
    const uint32_t n0       = jb->n0;
    const uint32_t bn_cur   = jb->bn_cur;
    const uint32_t rb       = jb->rb;
    const uint32_t ks       = jb->ks;
    const uint32_t N        = c->N;
    const bool     is_first = (ks == 0u);
    const bool     is_final = (ks + 1u == c->k_splits);
    float         *y_tile   = (c->k_splits > 1u && (c->c_is_f16 || c->c_is_bf16))
                            ? hf_a3f_ystage_f32_slot_ptr(c, ti) : NULL;
    const uint8_t *vc_tile0 = c->vc[rb][0] + (size_t)pi_rel * (size_t)bn_cur * 2048u;
    const float   *sa_bank  = c->row_sa[ks];
    const float   *sc_bank  = c->sc_sh[0] + (size_t)ks * N;
    float         *dtmp     = c->drain_tmp + (size_t)ith * (size_t)HF_A3F_DRAIN_TMP_STRIDE;

    const int32_t sa0 = (nv > 0u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 0u]) : 0;
    const int32_t sa1 = (nv > 1u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 1u]) : 0;
    const int32_t sa2 = (nv > 2u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 2u]) : 0;
    const int32_t sa3 = (nv > 3u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 3u]) : 0;

    if (!is_final && y_tile != NULL) {
        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t col = (n0 + bj) * 32u;
            HVX_Vector r0, r1, r2, r3;
            hf_a3f_unpack_2x1_rg4(vc_tile0 + (size_t)bj * 2048u, rg, &r0, &r1, &r2, &r3);
            const HVX_Vector sc = *(const HVX_Vector *)(sc_bank + col);
#define HF_A3F_OP20_STAGE_ROW(Q_IDX, R_VEC, SA_BITS) do {                                       \
    if (nv > (Q_IDX)) {                                                                         \
        float *_dy = y_tile + (size_t)(rg * 4u + (Q_IDX)) * N + col;                            \
        HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(R_VEC),                             \
                            Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(SA_BITS), sc));                    \
        if (!is_first) _y = Q6_Vsf_vadd_VsfVsf(_y, hf_a3f_load_u(_dy));                         \
        hf_a3f_store_u(_dy, _y);                                                                \
    }                                                                                           \
} while (0)
            HF_A3F_OP20_STAGE_ROW(0u, r0, sa0);
            HF_A3F_OP20_STAGE_ROW(1u, r1, sa1);
            HF_A3F_OP20_STAGE_ROW(2u, r2, sa2);
            HF_A3F_OP20_STAGE_ROW(3u, r3, sa3);
#undef HF_A3F_OP20_STAGE_ROW
        }
        return;
    }

    if (!c->c_is_f16 && !c->c_is_bf16) {
        const bool dst_al = (((uintptr_t)c->op->va_c & 127u) == 0u);
        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t col = (n0 + bj) * 32u;
            HVX_Vector r0, r1, r2, r3;
            hf_a3f_unpack_2x1_rg4(vc_tile0 + (size_t)bj * 2048u, rg, &r0, &r1, &r2, &r3);
            const HVX_Vector sc = *(const HVX_Vector *)(sc_bank + col);
#define HF_A3F_OP20_F32_ROW(Q_IDX, R_VEC, SA_BITS) do {                                         \
    if (nv > (Q_IDX)) {                                                                         \
        float *_xo = (float *)(uintptr_t)c->op->va_c + (size_t)(rm0 + (Q_IDX)) * N + col;       \
        HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(R_VEC),                             \
                            Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(SA_BITS), sc));                    \
        if (!is_first) _y = Q6_Vsf_vadd_VsfVsf(dst_al ? *(const HVX_Vector *)_xo : hf_a3f_load_u(_xo), _y); \
        if (dst_al) *(HVX_Vector *)_xo = _y;                                                    \
        else        hf_a3f_store_u(_xo, _y);                                                    \
    }                                                                                           \
} while (0)
            HF_A3F_OP20_F32_ROW(0u, r0, sa0);
            HF_A3F_OP20_F32_ROW(1u, r1, sa1);
            HF_A3F_OP20_F32_ROW(2u, r2, sa2);
            HF_A3F_OP20_F32_ROW(3u, r3, sa3);
#undef HF_A3F_OP20_F32_ROW
        }
        return;
    }

    const bool c_al = ((n0 & 1u) == 0u) && ((N & 63u) == 0u) && (((uintptr_t)c->op->va_c & 127u) == 0u);

#define HF_A3F_OP20_PREP_PAIR(BJ_VAR, HAS_B_VAR, COL0_VAR) do {                                 \
    for (uint32_t _t = 0u; _t < ((HAS_B_VAR) ? 2u : 1u); ++_t) {                                \
        const uint32_t _col = (COL0_VAR) + _t * 32u;                                            \
        HVX_Vector _r0, _r1, _r2, _r3;                                                          \
        hf_a3f_unpack_2x1_rg4(vc_tile0 + (size_t)((BJ_VAR) + _t) * 2048u, rg, &_r0, &_r1, &_r2, &_r3); \
        const HVX_Vector _sc = *(const HVX_Vector *)(sc_bank + _col);                           \
        if (nv > 0u) {                                                                          \
            HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(_r0), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa0), _sc)); \
            if (!is_first && y_tile != NULL) _y = Q6_Vsf_vadd_VsfVsf(_y, hf_a3f_load_u(y_tile + (size_t)(rg * 4u + 0u) * N + _col)); \
            *(HVX_Vector *)(dtmp + (0u * 2u + _t) * 32u) = _y;                                  \
        }                                                                                       \
        if (nv > 1u) {                                                                          \
            HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(_r1), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa1), _sc)); \
            if (!is_first && y_tile != NULL) _y = Q6_Vsf_vadd_VsfVsf(_y, hf_a3f_load_u(y_tile + (size_t)(rg * 4u + 1u) * N + _col)); \
            *(HVX_Vector *)(dtmp + (1u * 2u + _t) * 32u) = _y;                                  \
        }                                                                                       \
        if (nv > 2u) {                                                                          \
            HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(_r2), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa2), _sc)); \
            if (!is_first && y_tile != NULL) _y = Q6_Vsf_vadd_VsfVsf(_y, hf_a3f_load_u(y_tile + (size_t)(rg * 4u + 2u) * N + _col)); \
            *(HVX_Vector *)(dtmp + (2u * 2u + _t) * 32u) = _y;                                  \
        }                                                                                       \
        if (nv > 3u) {                                                                          \
            HVX_Vector _y = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(_r3), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa3), _sc)); \
            if (!is_first && y_tile != NULL) _y = Q6_Vsf_vadd_VsfVsf(_y, hf_a3f_load_u(y_tile + (size_t)(rg * 4u + 3u) * N + _col)); \
            *(HVX_Vector *)(dtmp + (3u * 2u + _t) * 32u) = _y;                                  \
        }                                                                                       \
    }                                                                                           \
} while (0)

    if (c->c_is_bf16) {
        for (uint32_t bj = 0u; bj < bn_cur; bj += 2u) {
            const bool has_b    = (bj + 1u < bn_cur);
            const uint32_t col0 = (n0 + bj) * 32u;
            HF_A3F_OP20_PREP_PAIR(bj, has_b, col0);
            for (uint32_t q = 0u; q < nv; ++q) {
                uint16_t *xo = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)(rm0 + q) * N + col0;
                const HVX_Vector y0 = *(const HVX_Vector *)(dtmp + (q * 2u + 0u) * 32u);
                if (has_b) {
                    const HVX_Vector y1 = *(const HVX_Vector *)(dtmp + (q * 2u + 1u) * 32u);
                    const HVX_Vector ob = hf_a3f_f32pair_to_seq_bf16_rne(y0, y1);
                    if (c_al) *(HVX_Vector *)xo = ob;
                    else      hf_a3f_store_u(xo, ob);
                } else {
                    hf_a3f_store64_hvx(xo, hf_a3f_f32pair_to_seq_bf16_rne(y0, Q6_V_vzero()));
                }
            }
        }
    } else {
        for (uint32_t bj = 0u; bj < bn_cur; bj += 2u) {
            const bool has_b    = (bj + 1u < bn_cur);
            const uint32_t col0 = (n0 + bj) * 32u;
            HF_A3F_OP20_PREP_PAIR(bj, has_b, col0);
            for (uint32_t q = 0u; q < nv; ++q) {
                uint16_t *xo = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)(rm0 + q) * N + col0;
                const HVX_Vector y0 = *(const HVX_Vector *)(dtmp + (q * 2u + 0u) * 32u);
                if (has_b) {
                    const HVX_Vector y1 = *(const HVX_Vector *)(dtmp + (q * 2u + 1u) * 32u);
                    const HVX_Vector oh = hf_a3f_f32pair_to_seq_f16(y0, y1);
                    if (c_al) *(HVX_Vector *)xo = oh;
                    else      hf_a3f_store_u(xo, oh);
                } else {
                    hf_a3f_store64_hvx(xo, hf_a3f_f32pair_to_seq_f16(y0, Q6_V_vzero()));
                }
            }
        }
    }
#undef HF_A3F_OP20_PREP_PAIR
}

static __attribute__((noinline)) void hf_a3f_drain_qkv90_unit(
    const hf_a3f_ctx_t *c, uint32_t ith, const hf_a3f_vc_job_t *jb, uint32_t u
) {
    const uint32_t pi_rel  = u >> 3;
    const uint32_t rg      = u & 7u;
    const uint32_t ti      = jb->pi0 + pi_rel;
    const uint32_t tile32  = jb->w_base + ti;
    const uint32_t rm0     = tile32 * 32u + rg * 4u;
    if (rm0 >= c->M) return;

    const uint32_t nv       = HF_A3F_MIN(4u, c->M - rm0);
    const uint32_t n0       = jb->n0;
    const uint32_t bn_cur   = jb->bn_cur;
    const uint32_t H        = c->n_heads;
    const uint8_t *vc_tile0 = c->vc[jb->rb][0] + (size_t)pi_rel * (size_t)bn_cur * 2048u;
    const float   *sa_bank  = c->row_sa[0];
    const float   *sc_bank  = c->sc_sh[0];
    uint16_t      *q_out    = (uint16_t *)(uintptr_t)c->op->va_c;
    float         *dtmp     = c->drain_tmp + (size_t)ith * (size_t)HF_A3F_DRAIN_TMP_STRIDE;

    for (uint32_t bj = 0u; bj + 3u < bn_cur; bj += 4u) {
        const uint32_t col_head = (n0 + bj) * 32u;
        const uint32_t ha       = (n0 + bj) >> 2;
        uint32_t kind = 0u, h = ha;
        if (h >= H) { h -= H; kind = 1u; }
        if (h >= H) { h -= H; kind = 2u; }
        uint16_t    *base_out = (kind == 0u) ? q_out : ((kind == 1u) ? c->k_out_f16 : c->v_out_f16);
        const float *nw_p     = (kind == 0u) ? c->qn_w : c->kn_w;

        for (uint32_t t = 0u; t < 4u; ++t) {
            HVX_Vector r0, r1, r2, r3;
            hf_a3f_unpack_2x1_rg4(vc_tile0 + (size_t)(bj + t) * 2048u, rg, &r0, &r1, &r2, &r3);
            const HVX_Vector sc = *(const HVX_Vector *)(sc_bank + col_head + t * 32u);
            if (nv > 0u) *(HVX_Vector *)(dtmp + 0u * 128u + t * 32u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r0), Q6_Vsf_vmpy_VsfVsf(hf_a3f_vsplat_f32(sa_bank[rm0 + 0u]), sc));
            if (nv > 1u) *(HVX_Vector *)(dtmp + 1u * 128u + t * 32u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r1), Q6_Vsf_vmpy_VsfVsf(hf_a3f_vsplat_f32(sa_bank[rm0 + 1u]), sc));
            if (nv > 2u) *(HVX_Vector *)(dtmp + 2u * 128u + t * 32u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r2), Q6_Vsf_vmpy_VsfVsf(hf_a3f_vsplat_f32(sa_bank[rm0 + 2u]), sc));
            if (nv > 3u) *(HVX_Vector *)(dtmp + 3u * 128u + t * 32u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(r3), Q6_Vsf_vmpy_VsfVsf(hf_a3f_vsplat_f32(sa_bank[rm0 + 3u]), sc));
        }

        for (uint32_t q = 0u; q < nv; ++q) {
            const uint32_t r = rm0 + q;
            HVX_Vector y0 = *(const HVX_Vector *)(dtmp + q * 128u +  0u);
            HVX_Vector y1 = *(const HVX_Vector *)(dtmp + q * 128u + 32u);
            HVX_Vector y2 = *(const HVX_Vector *)(dtmp + q * 128u + 64u);
            HVX_Vector y3 = *(const HVX_Vector *)(dtmp + q * 128u + 96u);
            if (kind < 2u) {
                const HVX_Vector vsq = Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, y0), Q6_Vsf_vmpy_VsfVsf(y1, y1)),
                    Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y2, y2), Q6_Vsf_vmpy_VsfVsf(y3, y3)));
                const float scale = ((kind == 0u) ? c->q_mul : 1.0f)
                                  * hf_a3f_rsqrt_pos_f32(hf_a3f_hsum_f32(vsq) * (1.0f / 128.0f) + c->qk_eps);
                const HVX_Vector vir = hf_a3f_vsplat_f32(scale);
                y0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, vir), hf_a3f_load_u(nw_p +  0u));
                y1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y1, vir), hf_a3f_load_u(nw_p + 32u));
                y2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y2, vir), hf_a3f_load_u(nw_p + 64u));
                y3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y3, vir), hf_a3f_load_u(nw_p + 96u));
                const float *pe = c->pe_cs + (size_t)(c->qkv_roff + r) * 128u;
                hf_a3f_apply_rope64(&y0, &y1, hf_a3f_load_u(pe +  0u), hf_a3f_load_u(pe + 32u));
                hf_a3f_apply_rope64(&y2, &y3, hf_a3f_load_u(pe + 64u), hf_a3f_load_u(pe + 96u));
            }
            uint16_t *dst = base_out + ((size_t)h * c->qkv_stride + (c->qkv_roff + r)) * 128u;
            hf_a3f_store_u(dst +  0u, hf_a3f_f32pair_to_seq_f16(y0, y1));
            hf_a3f_store_u(dst + 64u, hf_a3f_f32pair_to_seq_f16(y2, y3));
        }
    }
}

static __attribute__((noinline)) void hf_a3f_ffn92_eval_col32(
    const hf_a3f_ctx_t *c, float *dtmp,
    const uint8_t *vc0_col, const uint8_t *vc1_col,
    uint32_t rg, uint32_t col, uint32_t t_slot,
    int32_t sa0, int32_t sa1, int32_t sa2, int32_t sa3
) {

    {
        HVX_Vector g0, g1, g2, g3;
        hf_a3f_unpack_2x1_rg4(vc0_col, rg, &g0, &g1, &g2, &g3);
        const HVX_Vector sc0 = *(const HVX_Vector *)(c->sc_sh[0] + col);
        *(HVX_Vector *)(dtmp + 256u +  0u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g0), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa0), sc0));
        *(HVX_Vector *)(dtmp + 256u + 32u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g1), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa1), sc0));
        *(HVX_Vector *)(dtmp + 256u + 64u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g2), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa2), sc0));
        *(HVX_Vector *)(dtmp + 256u + 96u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g3), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa3), sc0));

        HVX_Vector u0, u1, u2, u3;
        hf_a3f_unpack_2x1_rg4(vc1_col, rg, &u0, &u1, &u2, &u3);
        HVX_Vector sc1 = *(const HVX_Vector *)(c->sc_sh[1] + col);
        if (c->out_bf16_rot && c->inv_fold_w2 != NULL) {
            sc1 = Q6_Vsf_vmpy_VsfVsf(sc1, hf_a3f_load_u(c->inv_fold_w2 + col));
        }
        *(HVX_Vector *)(dtmp + 384u +  0u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(u0), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa0), sc1));
        *(HVX_Vector *)(dtmp + 384u + 32u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(u1), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa1), sc1));
        *(HVX_Vector *)(dtmp + 384u + 64u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(u2), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa2), sc1));
        *(HVX_Vector *)(dtmp + 384u + 96u) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(u3), Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R(sa3), sc1));
    }
    asm volatile("" ::: "memory");

    for (uint32_t p = 0u; p < 2u; ++p) {
        float *gp = dtmp + 256u + p * 64u;
        const float *up = dtmp + 384u + p * 64u;
        HVX_Vector x0 = *(const HVX_Vector *)(gp +  0u);
        HVX_Vector x1 = *(const HVX_Vector *)(gp + 32u);
        hf_a3f_silu_f32_x2(&x0, &x1);
        *(HVX_Vector *)(gp +  0u) = Q6_Vsf_vmpy_VsfVsf(x0, *(const HVX_Vector *)(up +  0u));
        *(HVX_Vector *)(gp + 32u) = Q6_Vsf_vmpy_VsfVsf(x1, *(const HVX_Vector *)(up + 32u));
    }
    asm volatile("" ::: "memory");

    {
        HVX_Vector g0 = *(const HVX_Vector *)(dtmp + 256u +  0u);
        HVX_Vector g1 = *(const HVX_Vector *)(dtmp + 256u + 32u);
        HVX_Vector g2 = *(const HVX_Vector *)(dtmp + 256u + 64u);
        HVX_Vector g3 = *(const HVX_Vector *)(dtmp + 256u + 96u);
        if (c->out_bf16_rot) {
            hf_a3f_fwht32_f32_x4(&g0, &g1, &g2, &g3);
        }
        *(HVX_Vector *)(dtmp + (0u * 2u + t_slot) * 32u) = g0;
        *(HVX_Vector *)(dtmp + (1u * 2u + t_slot) * 32u) = g1;
        *(HVX_Vector *)(dtmp + (2u * 2u + t_slot) * 32u) = g2;
        *(HVX_Vector *)(dtmp + (3u * 2u + t_slot) * 32u) = g3;
    }
}

static __attribute__((noinline)) void hf_a3f_ffn92_emit_pair(
    const hf_a3f_ctx_t *c, const float *dtmp,
    uint32_t rm0, uint32_t nv, uint32_t col0, bool c_al16,
    float *rmin, float *rmax
) {
    const uint32_t N = c->N;
    if (c->out_bf16_rot) {
        for (uint32_t q = 0u; q < nv; ++q) {
            const HVX_Vector v0 = *(const HVX_Vector *)(dtmp + (q * 2u + 0u) * 32u);
            const HVX_Vector v1 = *(const HVX_Vector *)(dtmp + (q * 2u + 1u) * 32u);
            if (c->out_row_minmax != NULL) {
                const float mn = hf_a3f_hmin_f32(Q6_Vsf_vmin_VsfVsf(v0, v1));
                const float mx = hf_a3f_hmax_f32(Q6_Vsf_vmax_VsfVsf(v0, v1));
                if (mn < rmin[q]) rmin[q] = mn;
                if (mx > rmax[q]) rmax[q] = mx;
            }
            uint16_t *dp = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)(rm0 + q) * N + col0;
            const HVX_Vector ob = hf_a3f_f32pair_to_seq_bf16_rne(v0, v1);
            if (c_al16) *(HVX_Vector *)dp = ob;
            else        hf_a3f_store_u(dp, ob);
        }
    } else if (c->c_is_f16) {
        for (uint32_t q = 0u; q < nv; ++q) {
            const HVX_Vector v0 = *(const HVX_Vector *)(dtmp + (q * 2u + 0u) * 32u);
            const HVX_Vector v1 = *(const HVX_Vector *)(dtmp + (q * 2u + 1u) * 32u);
            uint16_t *dp = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)(rm0 + q) * N + col0;
            const HVX_Vector oh = hf_a3f_f32pair_to_seq_f16(v0, v1);
            if (c_al16) *(HVX_Vector *)dp = oh;
            else        hf_a3f_store_u(dp, oh);
        }
    } else {
        for (uint32_t q = 0u; q < nv; ++q) {
            float *dp = (float *)(uintptr_t)c->op->va_c + (size_t)(rm0 + q) * N + col0;
            hf_a3f_store_u(dp +  0u, *(const HVX_Vector *)(dtmp + (q * 2u + 0u) * 32u));
            hf_a3f_store_u(dp + 32u, *(const HVX_Vector *)(dtmp + (q * 2u + 1u) * 32u));
        }
    }
}

static __attribute__((noinline)) void hf_a3f_drain_ffn92_unit(
    const hf_a3f_ctx_t *c, uint32_t ith, const hf_a3f_vc_job_t *jb, uint32_t u
) {
    const uint32_t pi_rel  = u >> 3;
    const uint32_t rg      = u & 7u;
    const uint32_t ti      = jb->pi0 + pi_rel;
    const uint32_t tile32  = jb->w_base + ti;
    const uint32_t rm0     = tile32 * 32u + rg * 4u;
    if (rm0 >= c->M) return;

    const uint32_t nv       = HF_A3F_MIN(4u, c->M - rm0);
    const uint32_t n0       = jb->n0;
    const uint32_t bn_cur   = jb->bn_cur;
    const uint32_t rb       = jb->rb;
    const uint32_t N        = c->N;
    const uint8_t *vc0_t    = c->vc[rb][0] + (size_t)pi_rel * (size_t)bn_cur * 2048u;
    const uint8_t *vc1_t    = c->vc[rb][1] + (size_t)pi_rel * (size_t)bn_cur * 2048u;
    const float   *sa_bank  = c->row_sa[0];
    float         *dtmp     = c->drain_tmp + (size_t)ith * (size_t)HF_A3F_DRAIN_TMP_STRIDE;
    const bool     c_al16   = ((n0 & 1u) == 0u) && ((N & 63u) == 0u) && (((uintptr_t)c->op->va_c & 127u) == 0u);

    const int32_t sa0 = (nv > 0u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 0u]) : 0;
    const int32_t sa1 = (nv > 1u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 1u]) : 0;
    const int32_t sa2 = (nv > 2u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 2u]) : 0;
    const int32_t sa3 = (nv > 3u) ? (int32_t)hf_a3f_f32_to_u32(sa_bank[rm0 + 3u]) : 0;

    float rmin[4] = {  1e30f,  1e30f,  1e30f,  1e30f };
    float rmax[4] = { -1e30f, -1e30f, -1e30f, -1e30f };

    for (uint32_t bj = 0u; bj + 1u < bn_cur; bj += 2u) {
        const uint32_t col0 = (n0 + bj) * 32u;
        hf_a3f_ffn92_eval_col32(c, dtmp, vc0_t + (size_t)(bj + 0u) * 2048u, vc1_t + (size_t)(bj + 0u) * 2048u,
                                rg, col0 +  0u, 0u, sa0, sa1, sa2, sa3);
        hf_a3f_ffn92_eval_col32(c, dtmp, vc0_t + (size_t)(bj + 1u) * 2048u, vc1_t + (size_t)(bj + 1u) * 2048u,
                                rg, col0 + 32u, 1u, sa0, sa1, sa2, sa3);
        hf_a3f_ffn92_emit_pair(c, dtmp, rm0, nv, col0, c_al16, rmin, rmax);
    }

    if (c->out_bf16_rot && c->out_row_minmax != NULL) {
        for (uint32_t q = 0u; q < nv; ++q) {
            if (rmin[q] < c->mm_min_s[rb][rm0 + q]) c->mm_min_s[rb][rm0 + q] = rmin[q];
            if (rmax[q] > c->mm_max_s[rb][rm0 + q]) c->mm_max_s[rb][rm0 + q] = rmax[q];
        }
    }
}

static inline void hf_a3f_hvx_drain_one_unit(
    const hf_a3f_ctx_t *c, uint32_t ith, const hf_a3f_vc_job_t *jb, uint32_t u
) {
    if (c->topo == HF_A3F_TOPO_QKV90) {
        hf_a3f_drain_qkv90_unit(c, ith, jb, u);
    } else if (c->topo == HF_A3F_TOPO_FFN92) {
        hf_a3f_drain_ffn92_unit(c, ith, jb, u);
    } else if (c->is_postnorm) {
        if (c->gate_only) hf_a3f_drain_gateres_unit(c, ith, jb, u);
        else              hf_a3f_drain_postnorm_f32_unit(c, jb, u);
    } else {
        hf_a3f_drain_op20_unit(c, ith, jb, u);
    }
}

static inline void hf_a3f_ffn_finalize_minmax_tile(const hf_a3f_ctx_t *c, uint32_t tile) {
    if (!c->out_bf16_rot || c->out_row_minmax == NULL) return;
    const uint32_t r0 = tile * 32u;
    const uint32_t nr = HF_A3F_MIN(32u, c->M - r0);
    for (uint32_t i = 0u; i < nr; ++i) {
        const uint32_t r = r0 + i;
        float mn =  1e30f;
        float mx = -1e30f;
        for (uint32_t rb = 0u; rb < c->vc_depth; ++rb) {
            if (c->mm_min_s[rb][r] < mn) mn = c->mm_min_s[rb][r];
            if (c->mm_max_s[rb][r] > mx) mx = c->mm_max_s[rb][r];
        }
        if (mn > mx) { mn = 0.0f; mx = 0.0f; }
        c->out_row_minmax[2u * r + 0u] = mn;
        c->out_row_minmax[2u * r + 1u] = mx;
    }
}

static inline __attribute__((always_inline)) float hf_a3f_postnorm_row_inv_y(
    const hf_a3f_ctx_t *c, const float *y_tile,
    uint32_t r, uint32_t r_in, uint32_t nr, uint32_t n_sub, float inv_N
) {
    if (r_in + n_sub < nr) {
        const uint32_t N = c->N;
        if (!c->use_vy_vtcm) hf_a3f_l2fetch_1d(y_tile + (size_t)(r_in + n_sub) * N, N * 4u);
        const uint32_t nb = N * (c->x_is_f32 ? 4u : 2u);
        hf_a3f_l2fetch_1d((const uint8_t *)(uintptr_t)c->op->va_b3 + (size_t)(r + n_sub) * nb, nb);
    }
    float sq_sum = 0.0f;
    for (uint32_t rb = 0u; rb < c->vc_depth; ++rb) {
        sq_sum += c->row_sq_s[rb][r];
    }
    float inv_y = 0.0f;
    if (hf_a3f_isfinite_f32(sq_sum) && sq_sum >= 0.0f) {
        inv_y = hf_a3f_rsqrt_pos_f32(sq_sum * inv_N + c->post_eps);
        if (!hf_a3f_isfinite_f32(inv_y)) inv_y = 0.0f;
    }
    return inv_y;
}

static __attribute__((noinline)) void hf_a3f_hvx_postnorm_tile_sub(
    const hf_a3f_ctx_t *c, uint32_t tile, uint32_t sub, uint32_t n_sub
) {
    const uint32_t N      = c->N;
    const float    inv_N  = hf_a3f_rcp_pos_f32((float)N);
    const float   *ew     = c->post_eff_w;
    const uint32_t row0   = tile * 32u;
    const uint32_t nr     = HF_A3F_MIN(32u, c->M - row0);
    const uint32_t sl     = (uint32_t)c->tile_slot_lut[tile];
    const float   *y_tile = hf_a3f_ystage_f32_slot_ptr(c, sl);
    const bool     y_al   = (((uintptr_t)y_tile & 127u) == 0u);
    const bool     n_64   = ((N & 63u) == 0u);
    const bool     ew_al  = (((uintptr_t)ew & 127u) == 0u);
    if (sub >= nr) return;
    {
        uint32_t h_sub = 0u;
        for (uint32_t ri = sub; ri < nr; ri += n_sub) ++h_sub;
        const uint32_t nb = N * (c->x_is_f32 ? 4u : 2u);
        hf_a3f_l2fetch_2d((const uint8_t *)(uintptr_t)c->op->va_b3 + (size_t)(row0 + sub) * nb,
                          nb, nb * n_sub, h_sub);
        if (!c->use_vy_vtcm) {
            hf_a3f_l2fetch_2d(y_tile + (size_t)sub * N, N * 4u, N * 4u * n_sub, h_sub);
        }
    }

    if (c->x_is_f32) {
        for (uint32_t r_in = sub; r_in < nr; r_in += n_sub) {
            const uint32_t r   = row0 + r_in;
            const float   *yr  = y_tile + (size_t)r_in * N;
            const HVX_Vector v_iy = hf_a3f_vsplat_f32(
                hf_a3f_postnorm_row_inv_y(c, y_tile, r, r_in, nr, n_sub, inv_N));
            const float *rr = (const float *)(uintptr_t)c->op->va_b3 + (size_t)r * N;
            float       *dr = (float *)(uintptr_t)c->op->va_c + (size_t)r * N;
            const bool rr_al = (((uintptr_t)rr & 127u) == 0u);
            const bool dr_al = (((uintptr_t)dr & 127u) == 0u);
            for (uint32_t col = 0u; col < N; col += 32u) {
                const HVX_Vector y0 = y_al  ? *(const HVX_Vector *)(yr + col) : hf_a3f_load_u(yr + col);
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col) : hf_a3f_load_u(ew + col);
                const HVX_Vector x0 = rr_al ? *(const HVX_Vector *)(rr + col) : hf_a3f_load_u(rr + col);
                const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, v_iy), e0));
                if (dr_al) *(HVX_Vector *)(dr + col) = o0;
                else       hf_a3f_store_u(dr + col, o0);
            }
        }
        return;
    }

    if (c->x_is_bf16) {
        const bool all_al = y_al && ew_al && n_64 &&
                            (((uintptr_t)c->op->va_b3 & 127u) == 0u) &&
                            (((uintptr_t)c->op->va_c & 127u) == 0u);
        if (all_al) {
            const uint32_t nvec64 = N >> 6;
            const HVX_Vector * __restrict vew = (const HVX_Vector *)ew;
            for (uint32_t r_in = sub; r_in < nr; r_in += n_sub) {
                const uint32_t r = row0 + r_in;
                float sq_sum = 0.0f;
                for (uint32_t rb = 0u; rb < c->vc_depth; ++rb) sq_sum += c->row_sq_s[rb][r];
                const float inv_y = (hf_a3f_isfinite_f32(sq_sum) && sq_sum >= 0.0f)
                                  ? hf_a3f_rsqrt_pos_f32(sq_sum * inv_N + c->post_eps) : 0.0f;
                const HVX_Vector v_iy = hf_a3f_vsplat_f32(inv_y);
                const HVX_Vector * __restrict vyr = (const HVX_Vector *)(y_tile + (size_t)r_in * N);
                const HVX_Vector * __restrict vrr = (const HVX_Vector *)((const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * N);
                HVX_Vector       * __restrict vdr = (HVX_Vector *)((uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N);
                for (uint32_t v = 0u; v < nvec64; ++v) {
                    const HVX_Vector y0 = vyr[2u * v + 0u];
                    const HVX_Vector y1 = vyr[2u * v + 1u];
                    const HVX_VectorPair xp = hf_a3f_seq_bf16_to_f32pair(vrr[v]);
                    const HVX_Vector e0 = vew[2u * v + 0u];
                    const HVX_Vector e1 = vew[2u * v + 1u];
                    const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, v_iy), e0));
                    const HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y1, v_iy), e1));
                    vdr[v] = hf_a3f_f32pair_to_seq_bf16_rne(o0, o1);
                }
            }
            return;
        }
        for (uint32_t r_in = sub; r_in < nr; r_in += n_sub) {
            const uint32_t r   = row0 + r_in;
            const float   *yr  = y_tile + (size_t)r_in * N;
            const HVX_Vector v_iy = hf_a3f_vsplat_f32(
                hf_a3f_postnorm_row_inv_y(c, y_tile, r, r_in, nr, n_sub, inv_N));
            const uint16_t *rr = (const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * N;
            uint16_t       *dr = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N;
            const bool rr_al = (((uintptr_t)rr & 127u) == 0u) && n_64;
            const bool dr_al = (((uintptr_t)dr & 127u) == 0u) && n_64;
            uint32_t col = 0u;
            for (; col + 64u <= N; col += 64u) {
                const HVX_Vector y0 = y_al  ? *(const HVX_Vector *)(yr + col +  0u) : hf_a3f_load_u(yr + col +  0u);
                const HVX_Vector y1 = y_al  ? *(const HVX_Vector *)(yr + col + 32u) : hf_a3f_load_u(yr + col + 32u);
                const HVX_Vector xv = rr_al ? *(const HVX_Vector *)(rr + col)       : hf_a3f_load_u(rr + col);
                const HVX_VectorPair xp = hf_a3f_seq_bf16_to_f32pair(xv);
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col +  0u) : hf_a3f_load_u(ew + col +  0u);
                const HVX_Vector e1 = ew_al ? *(const HVX_Vector *)(ew + col + 32u) : hf_a3f_load_u(ew + col + 32u);
                const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, v_iy), e0));
                const HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y1, v_iy), e1));
                const HVX_Vector ob = hf_a3f_f32pair_to_seq_bf16_rne(o0, o1);
                if (dr_al) *(HVX_Vector *)(dr + col) = ob;
                else       hf_a3f_store_u(dr + col, ob);
            }
            if (col < N) {
                const HVX_Vector y0 = y_al ? *(const HVX_Vector *)(yr + col) : hf_a3f_load_u(yr + col);
                const HVX_VectorPair xp = hf_a3f_seq_bf16_to_f32pair(hf_a3f_load64_hvx(rr + col));
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col) : hf_a3f_load_u(ew + col);
                const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, v_iy), e0));
                hf_a3f_store64_hvx(dr + col, hf_a3f_f32pair_to_seq_bf16_rne(o0, Q6_V_vzero()));
            }
        }
        return;
    }

    const bool all_al_f16 = y_al && ew_al && n_64 &&
                            (((uintptr_t)c->op->va_b3 & 127u) == 0u) &&
                            (((uintptr_t)c->op->va_c & 127u) == 0u);
    if (all_al_f16) {
        const uint32_t nvec64 = N >> 6;
        const HVX_Vector * __restrict vew = (const HVX_Vector *)ew;
        for (uint32_t r_in = sub; r_in < nr; r_in += n_sub) {
            const uint32_t r = row0 + r_in;
            float sq_sum = 0.0f;
            for (uint32_t rb = 0u; rb < c->vc_depth; ++rb) sq_sum += c->row_sq_s[rb][r];
            const float inv_y = (hf_a3f_isfinite_f32(sq_sum) && sq_sum >= 0.0f)
                              ? hf_a3f_rsqrt_pos_f32(sq_sum * inv_N + c->post_eps) : 0.0f;
            const HVX_Vector v_iy = hf_a3f_vsplat_f32(inv_y);
            const HVX_Vector * __restrict vyr = (const HVX_Vector *)(y_tile + (size_t)r_in * N);
            const HVX_Vector * __restrict vrr = (const HVX_Vector *)((const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * N);
            HVX_Vector       * __restrict vdr = (HVX_Vector *)((uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N);
            for (uint32_t v = 0u; v < nvec64; ++v) {
                const HVX_Vector y0 = vyr[2u * v + 0u];
                const HVX_Vector y1 = vyr[2u * v + 1u];
                const HVX_VectorPair xp = hf_a3f_seq_f16_to_f32pair(vrr[v]);
                const HVX_Vector e0 = vew[2u * v + 0u];
                const HVX_Vector e1 = vew[2u * v + 1u];
                const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, v_iy), e0));
                const HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y1, v_iy), e1));
                vdr[v] = hf_a3f_f32pair_to_seq_f16(o0, o1);
            }
        }
        return;
    }

    for (uint32_t r_in = sub; r_in < nr; r_in += n_sub) {
        const uint32_t r   = row0 + r_in;
        const float   *yr  = y_tile + (size_t)r_in * N;
        const HVX_Vector v_iy = hf_a3f_vsplat_f32(
            hf_a3f_postnorm_row_inv_y(c, y_tile, r, r_in, nr, n_sub, inv_N));
        const uint16_t *rr = (const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * N;
        uint16_t       *dr = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N;
        const bool rr_al = (((uintptr_t)rr & 127u) == 0u) && n_64;
        const bool dr_al = (((uintptr_t)dr & 127u) == 0u) && n_64;
        uint32_t col = 0u;
        for (; col + 64u <= N; col += 64u) {
            const HVX_Vector y0 = y_al  ? *(const HVX_Vector *)(yr + col +  0u) : hf_a3f_load_u(yr + col +  0u);
            const HVX_Vector y1 = y_al  ? *(const HVX_Vector *)(yr + col + 32u) : hf_a3f_load_u(yr + col + 32u);
            const HVX_Vector xv = rr_al ? *(const HVX_Vector *)(rr + col)       : hf_a3f_load_u(rr + col);
            const HVX_VectorPair xp = hf_a3f_seq_f16_to_f32pair(xv);
            const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col +  0u) : hf_a3f_load_u(ew + col +  0u);
            const HVX_Vector e1 = ew_al ? *(const HVX_Vector *)(ew + col + 32u) : hf_a3f_load_u(ew + col + 32u);
            const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, v_iy), e0));
            const HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y1, v_iy), e1));
            const HVX_Vector oh = hf_a3f_f32pair_to_seq_f16(o0, o1);
            if (dr_al) *(HVX_Vector *)(dr + col) = oh;
            else       hf_a3f_store_u(dr + col, oh);
        }
        if (col < N) {
            const HVX_Vector y0 = y_al ? *(const HVX_Vector *)(yr + col) : hf_a3f_load_u(yr + col);
            const HVX_VectorPair xp = hf_a3f_seq_f16_to_f32pair(hf_a3f_load64_hvx(rr + col));
            const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col) : hf_a3f_load_u(ew + col);
            const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, v_iy), e0));
            hf_a3f_store64_hvx(dr + col, hf_a3f_f32pair_to_seq_f16(o0, Q6_V_vzero()));
        }
    }
}

static inline bool hf_a3f_try_pack_one_unit(hf_a3f_ctx_t *c, uint32_t ith, uint32_t max_lead_steps) {
    unsigned int u = atomic_load_explicit(&c->next_pack_u, memory_order_acquire);
    if (u >= c->total_pack_u) return false;
    const uint32_t gti = u >> 3;
    const uint32_t s   = (uint32_t)c->ts_s[gti];
    if (max_lead_steps != 0xFFFFFFFFu) {
        const uint32_t cur_s = atomic_load_explicit(&c->hmx_cur_step, memory_order_acquire);
        if (s > cur_s + max_lead_steps) return false;
    }
    const uint32_t sl = (uint32_t)c->ts_slot[gti];
    if (atomic_load_explicit(&c->va_slot_step[sl], memory_order_acquire) < s) return false;
    if (!atomic_compare_exchange_weak_explicit(
            &c->next_pack_u, &u, u + 1u, memory_order_acq_rel, memory_order_relaxed)) {
        return true;
    }
    const uint32_t pu   = u & 7u;
    const uint32_t ks   = (uint32_t)c->ts_ks[gti];
    const uint32_t tile = (uint32_t)c->ts_tile[gti];
    const uint32_t row4 = tile * 32u + pu * 4u;
    if (c->fast_f16_pack && row4 + 4u <= c->M) {
        uint8_t *slot_va = c->va + (size_t)sl * c->va_slot_b;
        hf_a3f_pack_f16_fold_h32_pair(c, ith, ks, row4 + 0u, 2u * pu + 0u, slot_va + ((size_t)(2u * pu + 0u) << 7));
        hf_a3f_pack_f16_fold_h32_pair(c, ith, ks, row4 + 2u, 2u * pu + 1u, slot_va + ((size_t)(2u * pu + 1u) << 7));
    } else {
        hf_a3f_hvx_pack_one_rg(c, ith, ks, tile, sl, 2u * pu + 0u);
        hf_a3f_hvx_pack_one_rg(c, ith, ks, tile, sl, 2u * pu + 1u);
    }
    hf_a3f_syncht();
    if (atomic_fetch_add_explicit(&c->va_gti_done[gti], 1u, memory_order_acq_rel) + 1u == 8u) {
        atomic_store_explicit(&c->va_ready_step[sl], s + 1u, memory_order_release);
    }
    return true;
}

static __attribute__((noinline)) void hf_a3f_hvx_wave_worker(uint32_t ith, uint32_t nth, void *arg) {
    hf_a3f_ctx_t *c = (hf_a3f_ctx_t *)arg;
    const bool do_postnorm_fin = c->is_postnorm && !c->gate_only;
    const bool do_ffn_minmax   = (c->topo == HF_A3F_TOPO_FFN92) && c->out_bf16_rot && (c->out_row_minmax != NULL);
    const bool track_non_pn_y  = (!do_postnorm_fin) && (c->weight_passes > 1u) &&
                                 (c->k_splits > 1u && (c->c_is_f16 || c->c_is_bf16 || c->is_postnorm));
    const uint32_t single_mat_cols = c->k_splits * c->nt;
    const uint32_t total_meta_cols = c->nw_mat * single_mat_cols;
    const uint32_t vc_d            = c->vc_depth;

    const bool is_pack_prio_worker = (nth >= 6u) ? (ith >= nth - 2u) : false;

    uint32_t cur_bgch = 0u;
    uint32_t cur_bks  = 0u;
    uint32_t cur_bch  = 0u;
    uint32_t fin_hint = 0u;
    uint32_t rb_scan  = ith & (vc_d - 1u);
    if (rb_scan >= vc_d) rb_scan = 0u;

    for (;;) {
        bool did_work = false;

        if (atomic_load_explicit(&c->meta_loaded, memory_order_acquire) == 0u) {
            const uint32_t mc = atomic_fetch_add_explicit(&c->meta_next_col, 1u, memory_order_relaxed);
            if (mc < total_meta_cols) {
                uint32_t m_idx = 0u, rem_c = mc;
                if (rem_c >= single_mat_cols) { rem_c -= single_mat_cols; m_idx = 1u; }
                uint32_t mks = 0u, mct = rem_c;
                while (mct >= c->nt) { mct -= c->nt; ++mks; }
                if (c->has_prebaked_meta[m_idx]) {
                    hf_a3f_hvx_copy_meta_col(c, m_idx, mks, mct);
                    hf_a3f_syncht();
                }
                if (atomic_fetch_sub_explicit(&c->meta_rem, 1u, memory_order_acq_rel) == 1u) {
                    atomic_store_explicit(&c->meta_loaded, 1u, memory_order_release);
                }
                continue;
            }
        }

        if (c->any_meta_uncached && cur_bgch < c->wave0_bias_gch &&
            atomic_load_explicit(&c->dma_done_gch, memory_order_acquire) > cur_bgch) {
            const uint32_t n0     = cur_bch * c->bn;
            const uint32_t bn_cur = HF_A3F_MIN(c->bn, c->nt - n0);
            const uint32_t tot_j  = c->nw_mat * bn_cur;
            const uint32_t j_all  = atomic_fetch_add_explicit(&c->bias_next_j[cur_bgch], 1u, memory_order_relaxed);
            if (j_all < tot_j) {
                const uint32_t m_idx = (j_all >= bn_cur) ? 1u : 0u;
                const uint32_t j     = (j_all >= bn_cur) ? (j_all - bn_cur) : j_all;
                if (!c->has_prebaked_meta[m_idx]) {
                    hf_a3f_hvx_bake_bias_one_col(c, m_idx, cur_bks, n0, j, cur_bgch & 1u);
                    hf_a3f_syncht();
                }
                if (atomic_fetch_sub_explicit(&c->bias_rem[cur_bgch], 1u, memory_order_acq_rel) == 1u) {
                    atomic_store_explicit(&c->bias_ready[cur_bgch], 1u, memory_order_release);
                }
                continue;
            }
            cur_bgch++;
            if (++cur_bch == c->n_chunks) { cur_bch = 0u; cur_bks++; }
            continue;
        }

        if (is_pack_prio_worker && hf_a3f_try_pack_one_unit(c, ith, 0u)) {
            continue;
        }

        for (uint32_t k_rb = 0u; k_rb < vc_d; ++k_rb) {
            uint32_t rb = rb_scan + k_rb;
            if (rb >= vc_d) rb -= vc_d;
            hf_a3f_vc_job_t *jb = &c->vc_job[rb];
            unsigned int st = atomic_load_explicit(&jb->state, memory_order_acquire);
            const uint32_t seq = (uint32_t)(st >> 12);
            const uint32_t u   = (uint32_t)(st & 0xFFFu);
            if (seq != 0u && u < jb->nunits) {
                if (atomic_compare_exchange_weak_explicit(
                        &jb->state, &st, st + 1u, memory_order_acq_rel, memory_order_relaxed)) {
                    rb_scan = rb;
                    hf_a3f_hvx_drain_one_unit(c, ith, jb, u);
                    hf_a3f_syncht();
                    if (atomic_fetch_sub_explicit(&jb->rem, 1u, memory_order_acq_rel) == 1u) {
                        if (jb->ks + 1u == c->k_splits &&
                            (do_postnorm_fin || do_ffn_minmax || track_non_pn_y)) {
                            for (uint32_t k = 0u; k < jb->cnt; ++k) {
                                const uint32_t tile = jb->w_base + jb->pi0 + k;
                                const uint32_t cd = atomic_fetch_add_explicit(
                                    &c->tile_ch_done[tile], 1u, memory_order_acq_rel) + 1u;
                                if (cd == c->total_col_subs) {
                                    if (do_postnorm_fin) {
                                        atomic_store_explicit(&c->tile_fin_state[tile], 0u, memory_order_release);
                                        atomic_fetch_add_explicit(&c->fin_ready_cnt, 1u, memory_order_release);
                                    } else {
                                        if (do_ffn_minmax) {
                                            hf_a3f_ffn_finalize_minmax_tile(c, tile);
                                            hf_a3f_syncht();
                                        }
                                        if (track_non_pn_y) {
                                            const uint32_t sl = (uint32_t)c->tile_slot_lut[tile];
                                            const uint32_t tw = (uint32_t)c->tile_wave_lut[tile];
                                            atomic_store_explicit(&c->vy_slot_wave[sl], tw + 1u, memory_order_release);
                                        }
                                    }
                                }
                            }
                        }
                        atomic_store_explicit(&jb->state, 0u, memory_order_release);
                    }
                    did_work = true;
                    break;
                }
            }
        }
        if (did_work) continue;

        if (do_postnorm_fin &&
            atomic_load_explicit(&c->fin_done_cnt, memory_order_acquire) <
            atomic_load_explicit(&c->fin_ready_cnt, memory_order_acquire)) {
            while (fin_hint < c->mt32 &&
                   atomic_load_explicit(&c->tile_fin_done[fin_hint], memory_order_acquire) >= HF_A3F_FIN_WAYS) {
                ++fin_hint;
            }
            for (uint32_t t = fin_hint; t < c->mt32; ++t) {
                unsigned int fs = atomic_load_explicit(&c->tile_fin_state[t], memory_order_acquire);
                if (fs >= HF_A3F_FIN_WAYS) continue;
                if (atomic_compare_exchange_weak_explicit(
                        &c->tile_fin_state[t], &fs, fs + 1u, memory_order_acq_rel, memory_order_relaxed)) {
                    hf_a3f_hvx_postnorm_tile_sub(c, t, fs, HF_A3F_FIN_WAYS);
                    hf_a3f_syncht();
                    if (atomic_fetch_add_explicit(&c->tile_fin_done[t], 1u, memory_order_acq_rel) + 1u == HF_A3F_FIN_WAYS) {
                        const uint32_t sl = (uint32_t)c->tile_slot_lut[t];
                        const uint32_t tw = (uint32_t)c->tile_wave_lut[t];
                        atomic_store_explicit(&c->vy_slot_wave[sl], tw + 1u, memory_order_release);
                        atomic_fetch_add_explicit(&c->fin_done_cnt, 1u, memory_order_acq_rel);
                    }
                    did_work = true;
                    break;
                }
            }
            if (did_work) continue;
        }

        if (hf_a3f_try_pack_one_unit(c, ith, 0u)) continue;

        if (hf_a3f_try_pack_one_unit(c, ith, 0xFFFFFFFFu)) continue;

        if (atomic_load_explicit(&c->hmx_all_done, memory_order_acquire) != 0u) {
            bool any_vc_busy = false;
            for (uint32_t rb = 0u; rb < vc_d; ++rb) {
                if (atomic_load_explicit(&c->vc_job[rb].state, memory_order_acquire) != 0u) {
                    any_vc_busy = true;
                    break;
                }
            }
            if (!any_vc_busy &&
                (!do_postnorm_fin || atomic_load_explicit(&c->fin_done_cnt, memory_order_acquire) >= c->mt32)) {
                break;
            }
        }
        hf_a3f_pause();
    }

    hf_a3f_syncht();
}

static inline void hf_a3f_hmx_load_bias1(const uint8_t *h256) {
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)h256 | 0u) : "memory");
}

static inline void hf_a3f_hmx_mpy_cm_i8(const uint8_t *ap, const uint8_t *bp, uint32_t nt) {
    uint32_t rem = nt;
    while (rem > 0u) {
        const uint32_t ch = hf_a3f_hmx_safe_chunk(ap, bp, rem);
        const uint32_t ra = (ch << 11) - 1u;
        const uint32_t rb = (ch << 10) - 1u;
        asm volatile(
            "{\n"
            "  activation.ub = mxmem(%2, %0):deep:cm\n"
            "  weight.b      = mxmem(%3, %1)\n"
            "}\n"
            :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory"
        );
        ap  += (size_t)ch << 11;
        bp  += (size_t)ch << 10;
        rem -= ch;
    }
}

static inline void hf_a3f_hmx_drain_2x1_cm(uint8_t *out2k) {
    const uint32_t rs = HF_A3F_CVT_2X1_CLR, z = 0u;
    asm volatile("cvt.uh = acc(%0):2x1\n" :: "r"(rs) : "memory");
    asm volatile("mxmem(%0, %1):cm = cvt\n" :: "r"(out2k), "r"(z) : "memory");
}

static __attribute__((noinline)) void hf_a3f_issue_chunk_dma(
    hf_a3f_ctx_t *c, uint32_t b_buf, uint32_t ks, uint32_t ch,
    uint32_t *dma_cnt, bool async_hw
) {
    const uint32_t n0      = ch * c->bn;
    const uint32_t bn_cur  = HF_A3F_MIN(c->bn, c->nt - n0);
    const size_t   col_v   = (size_t)c->kt_sub * 1024u;
    const size_t   col_d   = c->w_ksplit_major ? col_v : ((size_t)c->kt * 1024u);
    const bool     is_cont = (c->k_splits == 1u) || c->w_ksplit_major;

    c->weight_ddr_bytes += (uint64_t)c->nw_mat * (uint64_t)bn_cur * (uint64_t)col_v;

    if (c->use_hw_dma) {
        hf_a3f_hw_dma_begin(dma_cnt);
        const uint32_t cap_per_mat = (c->nw_mat == 2u) ? (HF_A3F_DMA_RING_CAP >> 1) : HF_A3F_DMA_RING_CAP;
        for (uint32_t m_idx = 0u; m_idx < c->nw_mat; ++m_idx) {
            const uint8_t *w_base = c->w_ksplit_major
                                  ? (c->w_i8[m_idx] + (size_t)ks * (size_t)c->nt * col_v)
                                  : (c->w_i8[m_idx] + (size_t)ks * col_v);
            if (is_cont) {
                const uint8_t *src = w_base + (size_t)n0 * col_v;
                hf_a3f_hw_dma_push(c->dma_ring, dma_cnt, c->vb[b_buf][m_idx], src,
                                   (size_t)bn_cur * col_v, 1u, cap_per_mat);
            } else {
                const uint32_t budget = hf_a3f_udiv32(cap_per_mat, bn_cur);
                for (uint32_t j = 0u; j < bn_cur; ++j) {
                    const uint8_t *src = w_base + (size_t)(n0 + j) * col_d;
                    uint8_t       *dst = c->vb[b_buf][m_idx] + (size_t)j * col_v;
                    hf_a3f_hw_dma_push(c->dma_ring, dma_cnt, dst, src, col_v, 1u,
                                       (budget > 0u) ? budget : 1u);
                }
            }
        }
        hf_a3f_hw_dma_commit(c->dma_ring, c->dma_dummy, dma_cnt);
        if (!async_hw) {
            hf_a3f_hw_dma_wait(dma_cnt);
        }
        return;
    }

    for (uint32_t m_idx = 0u; m_idx < c->nw_mat; ++m_idx) {
        const uint8_t *w_base = c->w_ksplit_major
                              ? (c->w_i8[m_idx] + (size_t)ks * (size_t)c->nt * col_v)
                              : (c->w_i8[m_idx] + (size_t)ks * col_v);
        if (is_cont) {
            const uint8_t *src = w_base + (size_t)n0 * col_v;
            if (c->env->dma_copy_1d) {
                (void)c->env->dma_copy_1d(c->env, 0u, 1u, c->vb[b_buf][m_idx], src, (size_t)bn_cur * col_v, false);
            } else {
                memcpy(c->vb[b_buf][m_idx], src, (size_t)bn_cur * col_v);
            }
        } else {
            for (uint32_t j = 0u; j < bn_cur; ++j) {
                const uint8_t *src = w_base + (size_t)(n0 + j) * col_d;
                uint8_t       *dst = c->vb[b_buf][m_idx] + (size_t)j * col_v;
                if (c->env->dma_copy_1d) {
                    (void)c->env->dma_copy_1d(c->env, 0u, 1u, dst, src, col_v, false);
                } else {
                    memcpy(dst, src, col_v);
                }
            }
        }
    }
    hf_a3f_syncht();
}

static __attribute__((noinline)) void hf_a3f_hmx_exec_microbatch(
    const hf_a3f_ctx_t *c, uint32_t ks, uint32_t n0_sub, uint32_t pj0,
    uint32_t pi0, uint32_t cnt, uint32_t bn_sub, uint32_t b_buf, uint32_t rb
) {
    const size_t   col_b     = (size_t)c->kt_sub * 1024u;
    const uint32_t total_ops = c->nw_mat * cnt * bn_sub;
    const bool     do_swap   = c->use_swap && (total_ops >= 2u);

    if (do_swap) {
        asm volatile("mxclracc\n mxswapacc\n mxclracc\n mxswapacc\n" ::: "memory");
    } else {
        asm volatile("mxclracc\n" ::: "memory");
    }

    for (uint32_t m_idx = 0u; m_idx < c->nw_mat; ++m_idx) {
        const uint8_t *vb_base = c->vb[b_buf][m_idx] + (size_t)pj0 * col_b;
        const uint8_t *vh_ks   = c->vh_res[m_idx][ks];
        uint8_t       *vc_base = c->vc[rb][m_idx];

        for (uint32_t pj = 0u; pj < bn_sub; ++pj) {
            const uint8_t *bp   = vb_base + (size_t)pj * col_b;
            const uint8_t *vh_p = vh_ks + (size_t)(n0_sub + pj) * 256u;
            for (uint32_t pi_rel = 0u; pi_rel < cnt; ++pi_rel) {
                const uint8_t *ap = c->va + (size_t)(pi0 + pi_rel) * c->va_slot_b;
                uint8_t       *ct = vc_base + ((size_t)pi_rel * (size_t)bn_sub + (size_t)pj) * 2048u;
                hf_a3f_hmx_mpy_cm_i8(ap, bp, c->kt_sub);
                if (pi_rel == 0u) {
                    hf_a3f_hmx_load_bias1(vh_p);
                }
                hf_a3f_hmx_drain_2x1_cm(ct);
                if (do_swap) {
                    asm volatile("mxswapacc\n" ::: "memory");
                }
            }
        }
    }
    if (do_swap && ((total_ops & 1u) != 0u)) {
        asm volatile("mxswapacc\n" ::: "memory");
    }
    hf_a3f_syncht();
}

static __attribute__((noinline)) void hf_a3f_hmx_wave_worker(void *arg) {
    hf_a3f_ctx_t *c = (hf_a3f_ctx_t *)arg;
    const uint32_t n_chunks = c->n_chunks;
    const uint32_t vc_bn    = c->vc_bn;
    const uint32_t vc_m     = c->vc_m;
    const uint32_t vc_d     = c->vc_depth;
    const bool     need_y   = (c->is_postnorm && !c->gate_only) ||
                              (c->k_splits > 1u && (c->c_is_f16 || c->c_is_bf16 || c->is_postnorm));
    const bool     need_vy_guard = need_y && (c->weight_passes > 1u);

    uint32_t dma_cnt = 0u;
    uint32_t gch     = 0u;
    uint32_t vc_seq  = 1u;
    uint32_t rb      = 0u;

    hf_a3f_issue_chunk_dma(c, 0u, 0u, 0u, &dma_cnt, true);

    for (uint32_t w = 0u; w < c->weight_passes; ++w) {
        const uint32_t w_base  = w * c->slots32;
        const uint32_t n_tiles = HF_A3F_MIN(c->slots32, c->mt32 - w_base);

        for (uint32_t ks = 0u; ks < c->k_splits; ++ks) {
            const uint32_t s = w * c->k_splits + ks;
            atomic_store_explicit(&c->hmx_cur_step, s, memory_order_release);

            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                const uint32_t b_cur   = gch & 1u;
                const uint32_t n0_ch   = ch * c->bn;
                const uint32_t bn_ch   = HF_A3F_MIN(c->bn, c->nt - n0_ch);

                if (c->use_hw_dma) {
                    hf_a3f_hw_dma_wait(&dma_cnt);
                }
                if (c->any_meta_uncached && w == 0u) {
                    atomic_store_explicit(&c->dma_done_gch, gch + 1u, memory_order_release);
                }

                if (gch + 1u < c->total_gch) {
                    uint32_t nxt_ch = ch + 1u;
                    uint32_t nxt_ks = ks;
                    if (nxt_ch == n_chunks) {
                        nxt_ch = 0u;
                        if (++nxt_ks == c->k_splits) nxt_ks = 0u;
                    }
                    hf_a3f_issue_chunk_dma(c, b_cur ^ 1u, nxt_ks, nxt_ch, &dma_cnt, true);
                }

                while (atomic_load_explicit(&c->meta_loaded, memory_order_acquire) == 0u) {
                    hf_a3f_pause();
                }
                if (c->any_meta_uncached && w == 0u) {
                    while (atomic_load_explicit(&c->bias_ready[gch], memory_order_acquire) == 0u) {
                        hf_a3f_pause();
                    }
                }

                for (uint32_t pj0 = 0u; pj0 < bn_ch; pj0 += vc_bn) {
                    const uint32_t bn_sub      = HF_A3F_MIN(vc_bn, bn_ch - pj0);
                    const uint32_t n0_sub      = n0_ch + pj0;
                    const bool     is_first_cs = (ch == 0u && pj0 == 0u);
                    const bool     is_last_cs  = (ch + 1u == n_chunks) && (pj0 + bn_sub >= bn_ch);

                    uint32_t pi0 = 0u;
                    while (pi0 < n_tiles) {
                        if (is_first_cs) {
                            while (atomic_load_explicit(&c->va_ready_step[pi0], memory_order_acquire) <= s) {
                                hf_a3f_pause();
                            }
                            if (need_vy_guard && ks == 0u && w > 0u) {
                                while (atomic_load_explicit(&c->vy_slot_wave[pi0], memory_order_acquire) < w) {
                                    hf_a3f_pause();
                                }
                            }
                        }

                        const uint32_t max_cnt = (is_first_cs && pi0 == 0u) ? HF_A3F_MIN(2u, vc_m) : vc_m;
                        uint32_t cnt = 1u;
                        while (cnt < max_cnt && (pi0 + cnt) < n_tiles) {
                            if (is_first_cs) {
                                if (atomic_load_explicit(&c->va_ready_step[pi0 + cnt], memory_order_acquire) <= s) {
                                    break;
                                }
                                if (need_vy_guard && ks == 0u && w > 0u &&
                                    atomic_load_explicit(&c->vy_slot_wave[pi0 + cnt], memory_order_acquire) < w) {
                                    break;
                                }
                            }
                            cnt++;
                        }

                        while (atomic_load_explicit(&c->vc_job[rb].state, memory_order_acquire) != 0u) {
                            hf_a3f_pause();
                        }

                        hf_a3f_hmx_exec_microbatch(c, ks, n0_sub, pj0, pi0, cnt, bn_sub, b_cur, rb);

                        if (is_last_cs) {
                            for (uint32_t k = 0u; k < cnt; ++k) {
                                atomic_store_explicit(&c->va_slot_step[pi0 + k], s + 1u, memory_order_release);
                            }
                        }

                        hf_a3f_vc_job_t *jb = &c->vc_job[rb];
                        jb->s      = s;
                        jb->w      = w;
                        jb->ks     = ks;
                        jb->w_base = w_base;
                        jb->n0     = n0_sub;
                        jb->bn_cur = bn_sub;
                        jb->pi0    = pi0;
                        jb->cnt    = cnt;
                        jb->rb     = rb;
                        jb->nunits = cnt * 8u;
                        atomic_store_explicit(&jb->rem, jb->nunits, memory_order_relaxed);
                        atomic_store_explicit(&jb->state, ((vc_seq++) << 12), memory_order_release);
                        if (++rb == vc_d) rb = 0u;
                        pi0 += cnt;
                    }
                }

                gch++;
            }
        }
    }

    if (c->use_hw_dma && dma_cnt > 0u) {
        hf_a3f_hw_dma_wait(&dma_cnt);
    }
    atomic_store_explicit(&c->hmx_all_done, 1u, memory_order_release);
}

typedef struct {
    hf_a3f_ctx_t   *c;
    uint32_t        s;
    uint32_t        w;
    uint32_t        ks;
    uint32_t        ch;
    uint32_t        n0_ch;
    uint32_t        bn_ch;
    uint32_t        pj0;
    uint32_t        n0_sub;
    uint32_t        bn_sub;
    uint32_t        b_cur;
    uint32_t        pi0;
    uint32_t        cnt;
    uint32_t        rb;
    hf_a3f_vc_job_t jb;
} hf_a3f_coop_arg_t;

static __attribute__((noinline)) void hf_a3f_coop_meta_fn(uint32_t ith, uint32_t nth, void *arg) {
    const hf_a3f_ctx_t *c = (const hf_a3f_ctx_t *)arg;
    const uint32_t single = c->k_splits * c->nt;
    const uint32_t total  = c->nw_mat * single;
    for (uint32_t mc = ith; mc < total; mc += nth) {
        uint32_t m_idx = 0u, rem_c = mc;
        if (rem_c >= single) { rem_c -= single; m_idx = 1u; }
        uint32_t mks = 0u, mct = rem_c;
        while (mct >= c->nt) { mct -= c->nt; ++mks; }
        if (c->has_prebaked_meta[m_idx]) {
            hf_a3f_hvx_copy_meta_col(c, m_idx, mks, mct);
        }
    }
    hf_a3f_syncht();
}

static __attribute__((noinline)) void hf_a3f_coop_pack_fn(uint32_t ith, uint32_t nth, void *arg) {
    hf_a3f_coop_arg_t *ca = (hf_a3f_coop_arg_t *)arg;
    const hf_a3f_ctx_t *c = ca->c;
    const uint32_t total_rgs = c->cur_n_tiles * 16u;
    for (uint32_t prg = ith; prg < total_rgs; prg += nth) {
        const uint32_t ti = prg >> 4;
        hf_a3f_hvx_pack_one_rg(c, ith, ca->ks, c->cur_w_base + ti, ti, prg & 15u);
    }
    hf_a3f_syncht();
}

static __attribute__((noinline)) void hf_a3f_coop_dma_bias_fn(uint32_t ith, uint32_t nth, void *arg) {
    hf_a3f_coop_arg_t *ca = (hf_a3f_coop_arg_t *)arg;
    hf_a3f_ctx_t *c = ca->c;
    if (ith == 0u) {
        uint32_t dma_cnt = 0u;
        hf_a3f_issue_chunk_dma(c, ca->b_cur, ca->ks, ca->ch, &dma_cnt, false);
        if (c->any_meta_uncached && ca->w == 0u) {
            for (uint32_t m_idx = 0u; m_idx < c->nw_mat; ++m_idx) {
                if (!c->has_prebaked_meta[m_idx]) {
                    for (uint32_t j = 0u; j < ca->bn_ch; ++j) {
                        hf_a3f_hvx_bake_bias_one_col(c, m_idx, ca->ks, ca->n0_ch, j, ca->b_cur);
                    }
                }
            }
        }
    }
    (void)nth;
    hf_a3f_syncht();
}

static __attribute__((noinline)) void hf_a3f_coop_hmx_fn(void *arg) {
    const hf_a3f_coop_arg_t *ca = (const hf_a3f_coop_arg_t *)arg;
    hf_a3f_hmx_exec_microbatch(ca->c, ca->ks, ca->n0_sub, ca->pj0, ca->pi0, ca->cnt,
                               ca->bn_sub, ca->b_cur, ca->rb);
}

static __attribute__((noinline)) void hf_a3f_coop_drain_fn(uint32_t ith, uint32_t nth, void *arg) {
    const hf_a3f_coop_arg_t *ca = (const hf_a3f_coop_arg_t *)arg;
    for (uint32_t u = ith; u < ca->jb.nunits; u += nth) {
        hf_a3f_hvx_drain_one_unit(ca->c, ith, &ca->jb, u);
    }
    hf_a3f_syncht();
}

static __attribute__((noinline)) void hf_a3f_coop_postnorm_fn(uint32_t ith, uint32_t nth, void *arg) {
    const hf_a3f_ctx_t *c = (const hf_a3f_ctx_t *)arg;
    for (uint32_t t = c->cur_w_base; t < c->cur_w_end; ++t) {
        hf_a3f_hvx_postnorm_tile_sub(c, t, ith, nth);
    }
    hf_a3f_syncht();
}

static __attribute__((noinline)) void hf_a3f_exec_all_coop(hf_a3f_ctx_t *c) {
    hf_env_t *env = c->env;
    if (c->has_prebaked_meta[0] || (c->nw_mat == 2u && c->has_prebaked_meta[1])) {
        env->run_hvx(env, hf_a3f_coop_meta_fn, c);
    }
    uint32_t coop_rb = 0u;
    for (uint32_t w = 0u; w < c->weight_passes; ++w) {
        c->cur_w_base  = w * c->slots32;
        c->cur_w_end   = HF_A3F_MIN(c->cur_w_base + c->slots32, c->mt32);
        c->cur_n_tiles = c->cur_w_end - c->cur_w_base;
        for (uint32_t ks = 0u; ks < c->k_splits; ++ks) {
            hf_a3f_coop_arg_t ca;
            memset(&ca, 0, sizeof(ca));
            ca.c  = c;
            ca.s  = w * c->k_splits + ks;
            ca.w  = w;
            ca.ks = ks;
            env->run_hvx(env, hf_a3f_coop_pack_fn, &ca);
            for (uint32_t ch = 0u; ch < c->n_chunks; ++ch) {
                ca.ch    = ch;
                ca.n0_ch = ch * c->bn;
                ca.bn_ch = HF_A3F_MIN(c->bn, c->nt - ca.n0_ch);
                ca.b_cur = ch & 1u;
                env->run_hvx(env, hf_a3f_coop_dma_bias_fn, &ca);
                for (uint32_t pj0 = 0u; pj0 < ca.bn_ch; pj0 += c->vc_bn) {
                    ca.pj0    = pj0;
                    ca.n0_sub = ca.n0_ch + pj0;
                    ca.bn_sub = HF_A3F_MIN(c->vc_bn, ca.bn_ch - pj0);
                    for (uint32_t pi0 = 0u; pi0 < c->cur_n_tiles; pi0 += c->vc_m) {
                        ca.pi0 = pi0;
                        ca.cnt = HF_A3F_MIN(c->vc_m, c->cur_n_tiles - pi0);
                        ca.rb  = coop_rb;
                        if (++coop_rb >= c->vc_depth) coop_rb = 0u;
                        if (env->run_hmx) {
                            env->run_hmx(env, hf_a3f_coop_hmx_fn, &ca);
                        } else if (env->hmx_start && env->hmx_wait) {
                            env->hmx_start(env, hf_a3f_coop_hmx_fn, &ca);
                            env->hmx_wait(env);
                        } else {
                            hf_a3f_coop_hmx_fn(&ca);
                        }
                        ca.jb.s      = ca.s;
                        ca.jb.w      = w;
                        ca.jb.ks     = ks;
                        ca.jb.w_base = c->cur_w_base;
                        ca.jb.n0     = ca.n0_sub;
                        ca.jb.bn_cur = ca.bn_sub;
                        ca.jb.pi0    = pi0;
                        ca.jb.cnt    = ca.cnt;
                        ca.jb.rb     = ca.rb;
                        ca.jb.nunits = ca.cnt * 8u;
                        env->run_hvx(env, hf_a3f_coop_drain_fn, &ca);
                    }
                }
            }
        }
        if (c->is_postnorm && !c->gate_only) {
            env->run_hvx(env, hf_a3f_coop_postnorm_fn, c);
        }
        if (c->topo == HF_A3F_TOPO_FFN92 && c->out_bf16_rot && c->out_row_minmax != NULL) {
            for (uint32_t t = c->cur_w_base; t < c->cur_w_end; ++t) {
                hf_a3f_ffn_finalize_minmax_tile(c, t);
            }
        }
    }
}

static inline bool hf_a3f_can_handle_op_id(uint32_t op_id) {
    return (op_id == HF_OP_GEMM_HETERO ||
            op_id == HF_OP_FFN_GATE_UP_FUSED ||
            op_id == HF_OP_V6X_QKV_FUSED ||
            op_id == HF_OP_V6X_OUT_RES_FUSED ||
            op_id == HF_OP_V6X_FFN_SWIGLU_FUSED ||
            op_id == HF_OP_V6X_W2_POSTNORM_FUSED);
}

static __attribute__((noinline)) int hf_a3_dualu8_fast_run(
    hf_env_t *env, const hf_op_desc_t *op, hf_op_stats_t *st
) {
    if (!env || !op || op->weight_fmt != HF_FMT_HWDEC_DUALU8_CVT2X1) {
        return HF_A3F_DISPATCH_PASSTHROUGH;
    }
    if (!hf_a3f_can_handle_op_id(op->op_id)) {
        return HF_A3F_DISPATCH_PASSTHROUGH;
    }
    if ((op->flags & HF_FLAG_V6X_PROTOB_HOT64) != 0u) {
        return HF_A3F_DISPATCH_PASSTHROUGH;
    }

    const bool is_ffn = (op->op_id == HF_OP_V6X_FFN_SWIGLU_FUSED || op->op_id == HF_OP_FFN_GATE_UP_FUSED);
    const uint32_t M  = op->m;
    const uint32_t N  = (is_ffn && op->n == 0u) ? op->h_mid : op->n;
    const uint32_t K  = op->k;
    if (!M || !N || !K || M > HF_A3F_MAX_ROWS || N > HF_A3F_MAX_N || K > HF_A3F_MAX_K) return -230;
    if ((N & 31u) != 0u || (K & 127u) != 0u || !op->va_a || !op->va_b || !op->va_scale || !op->va_c) return -231;
    if (is_ffn && ((N & 63u) != 0u || !op->va_b3 || !op->va_scale3)) return -231;
    if (!env->vtcm_base || env->n_hvx == 0u || env->n_hvx > HF_A3F_MAX_W) return -237;

    if (op->op_id == HF_OP_FFN_GATE_UP_FUSED) {
        if ((op->flags & HF_FLAG_EXT_F23_OUT_SCALED_FP16) != 0u) {
            return HF_A3F_DISPATCH_PASSTHROUGH;
        }
        if (((op->flags & HF_FLAG_HAS_FOLD) != 0u) && op->va_fold != 0u &&
            op->va_fold2 != 0u && op->va_fold2 != op->va_fold &&
            ((op->flags & HF_FLAG_EXT_F23_SHARED_ACT) == 0u)) {
            if (memcmp((const void *)(uintptr_t)op->va_fold,
                       (const void *)(uintptr_t)op->va_fold2,
                       (size_t)K * sizeof(float)) != 0) {
                return HF_A3F_DISPATCH_PASSTHROUGH;
            }
        }
    }

    if (hf_a3f_scratch_ensure() != 0) return -234;

    hf_a3f_ctx_t *c = hf_a3f_g_scr.ctx;
    memset(c, 0, sizeof(*c));
    c->env          = env;
    c->op           = op;
    c->M            = M;
    c->N            = N;
    c->K            = K;
    c->mt32         = (M + 31u) >> 5;
    c->nt           = N >> 5;
    c->kt           = K >> 5;
    c->nw_mat       = is_ffn ? 2u : 1u;
    c->dma_ring     = hf_a3f_g_scr.dma_ring;
    c->dma_dummy    = hf_a3f_g_scr.dma_dummy;
    c->eff_wf_buf   = hf_a3f_g_scr.eff_wf_buf;
    c->rot_f32_heap = hf_a3f_g_scr.rot_f32_heap;
    c->drain_tmp    = hf_a3f_g_scr.drain_tmp;
    for (uint32_t i = 0u; i < HF_A3F_MAX_KSPLIT; ++i)   c->row_sa[i]   = hf_a3f_g_scr.row_sa[i];
    for (uint32_t i = 0u; i < HF_A3F_MAX_VC_DEPTH; ++i) {
        c->row_sq_s[i] = hf_a3f_g_scr.row_sq_s[i];
        c->mm_min_s[i] = hf_a3f_g_scr.mm_min_s[i];
        c->mm_max_s[i] = hf_a3f_g_scr.mm_max_s[i];
    }
    for (uint32_t m = 0u; m < HF_A3F_MAX_MATS; ++m)     c->sc_sh[m]    = hf_a3f_g_scr.sc_sh[m];

    const uint32_t plan_flags = hf_v6x_get_plan_flags(op);
    uint32_t force_slots = hf_v6x_get_force_slots(op);
    uint32_t force_bn    = hf_v6x_get_force_bn(op);
    uint32_t force_vc_m  = 0u;

    const bool allow_ks2 = (op->op_id == HF_OP_GEMM_HETERO ||
                            op->op_id == HF_OP_V6X_OUT_RES_FUSED ||
                            op->op_id == HF_OP_V6X_W2_POSTNORM_FUSED);
    uint32_t req_ks = 1u;
    if (allow_ks2) {
        req_ks = (K > 12288u && (((K >> 1) & 127u) == 0u) && op->param[2] != 1u) ? 2u : 1u;
        if ((plan_flags & HF_V6X_PLAN_KSPLIT2) != 0u && (((K >> 1) & 127u) == 0u)) {
            req_ks = 2u;
        }
        if ((op->param[2] == 1u || op->param[2] == 2u) &&
            ((hf_a3f_udiv32(K, op->param[2]) & 127u) == 0u)) {
            req_ks = op->param[2];
        }
    }

    if (op->va_lut != 0u && op->size_lut >= sizeof(hf_a3_dualu8_meta_t)) {
        hf_a3_dualu8_meta_t am;
        memcpy(&am, (const void *)(uintptr_t)op->va_lut, sizeof(am));
        if (am.magic == HF_A3_ABI_MAGIC && am.version == HF_A3_ABI_VERSION) {
            if (allow_ks2 && (am.k_split == 1u || am.k_split == 2u)) {
                const uint32_t kp = hf_a3f_udiv32(K, am.k_split);
                if (kp * am.k_split == K && (kp & 127u) == 0u) req_ks = am.k_split;
            }
            if (am.force_slots > 0u) force_slots = am.force_slots;
            if (am.force_bn    > 0u) force_bn    = am.force_bn;
            if (am.force_vc_m  > 0u) force_vc_m  = am.force_vc_m;
            if ((am.flags & HF_A3_FLAG_W_KSPLIT_MAJOR) != 0u) c->w_ksplit_major = true;
            if (am.va_meta != 0u && am.a3_op == HF_A3_OP_3A1_CVT_2X1 && c->nw_mat == 1u) {
                const size_t vh_end = (size_t)am.offset_vh    + (size_t)req_ks * (size_t)c->nt * 256u;
                const size_t sc_end = (size_t)am.offset_sc_sh + (size_t)req_ks * (size_t)N * sizeof(float);
                if ((size_t)am.size_meta >= vh_end && (size_t)am.size_meta >= sc_end) {
                    c->has_prebaked_meta[0] = true;
                    c->meta_from_wcache[0]  = false;
                    c->pre_vh_ddr[0]        = (const uint8_t *)(uintptr_t)(am.va_meta + am.offset_vh);
                    c->pre_sc_sh_ddr[0]     = (const float *)(uintptr_t)(am.va_meta + am.offset_sc_sh);
                }
            }
        }
    }

    c->k_splits = req_ks;
    c->k_sub    = hf_a3f_udiv32(K, req_ks);
    c->kt_sub   = c->k_sub >> 5;

    c->w_i8[0]      = (const uint8_t *)(uintptr_t)op->va_b;
    c->col_scale[0] = (const float *)(uintptr_t)op->va_scale;
    if (c->nw_mat == 2u) {
        c->w_i8[1]      = (const uint8_t *)(uintptr_t)op->va_b3;
        c->col_scale[1] = (const float *)(uintptr_t)op->va_scale3;
    }

    const uint64_t aux0      = hf_desc_get_aux_va0(op);
    const uint64_t aux1      = hf_desc_get_aux_va1(op);
    const bool     flag_xbf  = ((op->flags & HF_FLAG_V6X_X_IS_BF16) != 0u);
    const float   *inv_fold  = (((op->flags & HF_FLAG_HAS_FOLD) != 0u) && op->va_fold != 0u)
                             ? (const float *)(uintptr_t)op->va_fold : NULL;
    const float   *op70_w    = NULL;

    c->a_is_f32  = ((op->flags & HF_FLAG_A_IS_F32) != 0u);
    c->use_h32   = (op->rot_mode == HF_ROT_FWHT32) && ((op->flags & HF_FLAG_A_PREROTATED) == 0u);
    c->use_swap  = ((op->flags & HF_FLAG_USE_SWAPACC) != 0u);
#if defined(HF_ON_QURT)
    c->use_hw_dma = ((op->flags & HF_FLAG_USE_DMA_B) != 0u);
#else
    c->use_hw_dma = false;
#endif

    uint32_t route_id = op->op_id;
    switch (op->op_id) {
    case HF_OP_GEMM_HETERO:
        c->topo          = HF_A3F_TOPO_OP20;
        c->a_is_bf16_rot = (!c->a_is_f32) &&
                           ((op->flags & (HF_FLAG_A_IS_BF16_ROT | HF_FLAG_EXT_F23_OUT_BF16_ROT)) != 0u);
        c->a_is_bf16     = (!c->a_is_f32) && (!c->a_is_bf16_rot) && flag_xbf;
        c->a_row_minmax  = (c->a_is_bf16_rot && aux1 != 0u) ? (const float *)(uintptr_t)aux1 : NULL;
        c->c_is_bf16     = ((op->flags & HF_FLAG_EXT_QKV_BF16) != 0u) ||
                           (flag_xbf && ((op->flags & (HF_FLAG_C_IS_F32 | HF_FLAG_EXT_C_IS_F16)) == 0u));
        c->c_is_f16      = (!c->c_is_bf16) &&
                           (((op->flags & HF_FLAG_EXT_C_IS_F16) != 0u) || ((op->flags & HF_FLAG_C_IS_F32) == 0u));
        break;

    case HF_OP_V6X_QKV_FUSED:
        c->topo       = HF_A3F_TOPO_QKV90;
        route_id      = HF_ROUTE_V6X_QKV_FUSED;
        c->a_is_bf16  = (!c->a_is_f32) && flag_xbf;
        c->do_op70    = (aux0 != 0u);
        op70_w        = (const float *)(uintptr_t)aux0;
        c->op70_eps   = (op->reserved[6] != 0u) ? hf_a3f_u32_to_f32(op->reserved[6]) : 1e-5f;
        c->n_heads    = op->param[0];
        c->q_mul      = (op->param[2] != 0u) ? hf_a3f_u32_to_f32(op->param[2]) : 1.0f;
        c->qk_eps     = (op->param[3] != 0u) ? hf_a3f_u32_to_f32(op->param[3]) : 1e-6f;
        c->qn_w       = (const float *)(uintptr_t)op->va_scale2;
        c->kn_w       = (const float *)(uintptr_t)op->va_scale3;
        c->pe_cs      = (const float *)(uintptr_t)op->va_fold2;
        c->k_out_f16  = (uint16_t *)(uintptr_t)op->va_b2;
        c->v_out_f16  = (uint16_t *)(uintptr_t)op->va_b3;
        c->qkv_stride = (op->h_mid != 0u) ? op->h_mid : M;
        c->qkv_roff   = hf_desc_get_aux_sz1(op);
        if (!c->n_heads || op->param[1] != 128u || N != 3u * c->n_heads * 128u ||
            !c->qn_w || !c->kn_w || !c->pe_cs || !c->k_out_f16 || !c->v_out_f16) {
            return -232;
        }
        break;

    case HF_OP_V6X_OUT_RES_FUSED:
        c->topo        = HF_A3F_TOPO_OUT91;
        route_id       = HF_ROUTE_V6X_OUT_RES_FUSED;
        c->is_postnorm = true;
        c->gate_only   = ((op->flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u);
        c->a_is_bf16_rot = (!c->a_is_f32) && ((op->flags & HF_FLAG_A_IS_BF16_ROT) != 0u);
        c->x_is_f32    = ((op->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
        c->x_is_bf16   = (!c->x_is_f32) && flag_xbf;
        c->post_eff_w  = (const float *)(uintptr_t)aux0;
        c->post_eps    = (op->param[0] != 0u) ? hf_a3f_u32_to_f32(op->param[0]) : 1e-5f;
        if (!op->va_b3 || !c->post_eff_w) return -232;
        break;

    case HF_OP_V6X_FFN_SWIGLU_FUSED:
        c->topo           = HF_A3F_TOPO_FFN92;
        route_id          = HF_ROUTE_V6X_FFN_SWIGLU_FUSED;
        c->a_is_bf16      = (!c->a_is_f32) && flag_xbf;
        c->do_op70        = (aux0 != 0u);
        op70_w            = (const float *)(uintptr_t)aux0;
        c->op70_eps       = (op->param[0] != 0u) ? hf_a3f_u32_to_f32(op->param[0]) : 1e-5f;
        c->inv_fold_w2    = (op->va_fold2 != 0u) ? (const float *)(uintptr_t)op->va_fold2 : NULL;
        c->out_row_minmax = (aux1 != 0u) ? (float *)(uintptr_t)aux1 : NULL;
        c->out_bf16_rot   = !(((op->flags & HF_FLAG_EXT_C_IS_F16) != 0u) &&
                              ((op->flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) == 0u));
        c->c_is_f16       = (!c->out_bf16_rot) && ((op->flags & HF_FLAG_C_IS_F32) == 0u);
        break;

    case HF_OP_FFN_GATE_UP_FUSED:
        c->topo           = HF_A3F_TOPO_FFN92;
        route_id          = HF_OP_FFN_GATE_UP_FUSED;
        c->a_is_bf16      = (!c->a_is_f32) && flag_xbf;
        c->do_op70        = false;
        c->out_bf16_rot   = ((op->flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) != 0u);
        c->inv_fold_w2    = (c->out_bf16_rot && aux0 != 0u) ? (const float *)(uintptr_t)aux0 : NULL;
        c->out_row_minmax = (c->out_bf16_rot && aux1 != 0u) ? (float *)(uintptr_t)aux1 : NULL;
        c->c_is_f16       = (!c->out_bf16_rot) && ((op->flags & HF_FLAG_C_IS_F32) == 0u);
        break;

    case HF_OP_V6X_W2_POSTNORM_FUSED:
        c->topo          = HF_A3F_TOPO_W2_93;
        route_id         = HF_ROUTE_V6X_W2_POSTNORM_FUSED;
        c->is_postnorm   = true;
        c->gate_only     = ((op->flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u);
        c->a_is_bf16_rot = (!c->a_is_f32) && ((op->flags & HF_FLAG_A_IS_F16_EXPLICIT) == 0u);
        c->a_row_minmax  = (c->a_is_bf16_rot && aux1 != 0u) ? (const float *)(uintptr_t)aux1 : NULL;
        c->x_is_f32      = ((op->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
        c->x_is_bf16     = (!c->x_is_f32) && flag_xbf;
        c->post_eff_w    = (const float *)(uintptr_t)aux0;
        c->post_eps      = (op->param[0] != 0u) ? hf_a3f_u32_to_f32(op->param[0]) : 1e-5f;
        if (!op->va_b3 || !c->post_eff_w) return -232;
        break;

    default:
        return HF_A3F_DISPATCH_PASSTHROUGH;
    }

    if (c->a_is_bf16_rot) {
        c->use_h32 = false;
        c->eff_wf  = NULL;
    } else if (c->do_op70 && op70_w != NULL) {
        if (inv_fold != NULL) {
            for (uint32_t k = 0u; k < K; ++k) {
                c->eff_wf_buf[k] = op70_w[k] * inv_fold[k];
            }
            hf_a3f_dccleaninva_range(c->eff_wf_buf, (size_t)K * sizeof(float));
            hf_a3f_syncht();
            c->eff_wf = c->eff_wf_buf;
        } else {
            c->eff_wf = op70_w;
        }
    } else {
        c->eff_wf = inv_fold;
    }
    c->fast_f16_pack = (!c->a_is_bf16_rot && !c->a_is_f32 && !c->a_is_bf16 &&
                        !c->do_op70 && c->eff_wf != NULL && c->use_h32 &&
                        (((uintptr_t)c->op->va_a & 127u) == 0u) && ((c->K & 63u) == 0u) &&
                        ((c->k_sub & 63u) == 0u) && (((uintptr_t)c->eff_wf & 127u) == 0u));

    if ((op->flags & HF_FLAG_B_STATIC) != 0u) {
        hf_a3f_wcache_entry_t *first_wc = NULL;
        for (uint32_t m_idx = 0u; m_idx < c->nw_mat; ++m_idx) {
            if (c->has_prebaked_meta[m_idx]) continue;
            bool wc_hit = false;
            hf_a3f_wcache_entry_t *wc = hf_a3f_wcache_lookup_or_alloc(
                c->w_i8[m_idx], c->col_scale[m_idx], N, K, c->k_splits, c->w_ksplit_major,
                first_wc, &wc_hit
            );
            if (m_idx == 0u) first_wc = wc;
            if (wc != NULL) {
                if (wc_hit) {
                    c->has_prebaked_meta[m_idx] = true;
                    c->meta_from_wcache[m_idx]  = true;
                    c->pre_vh_ddr[m_idx]        = wc->vh_ddr;
                    c->pre_sc_sh_ddr[m_idx]     = wc->sc_sh_ddr;
                } else {
                    c->wcache_fill[m_idx] = wc;
                }
            }
        }
    }
    c->all_meta_cached   = true;
    c->any_meta_uncached = false;
    for (uint32_t m_idx = 0u; m_idx < c->nw_mat; ++m_idx) {
        if (!c->has_prebaked_meta[m_idx]) {
            c->all_meta_cached   = false;
            c->any_meta_uncached = true;
        }
    }

    const size_t vtcm_avail = (env->vtcm_size > HF_A3F_VTCM_GUARD_B + HF_A3F_VTCM_HEADER_B)
                            ? HF_A3F_MIN((size_t)env->vtcm_size - HF_A3F_VTCM_GUARD_B, (size_t)HF_A3F_VTCM_HARD_CAP_B)
                            : 0u;
    const bool need_y = (c->is_postnorm && !c->gate_only) ||
                        (c->k_splits > 1u && (c->c_is_f16 || c->c_is_bf16 || c->is_postnorm));
    c->va_slot_b = (size_t)c->kt_sub * 2048u;
    c->vy_slot_b = HF_A3F_ALIGN_UP((size_t)32u * (size_t)N * sizeof(float), 2048u);
    const size_t vh_ks_b = HF_A3F_ALIGN_UP((size_t)c->nt * 256u, 2048u);
    const size_t vh_tot  = (size_t)c->nw_mat * (size_t)c->k_splits * vh_ks_b;
    const bool can_ddr_y = (!need_y) || ((plan_flags & HF_V6X_PLAN_FORCE_VY_VTCM) == 0u);

    const uint32_t bn_step = (c->topo == HF_A3F_TOPO_QKV90) ? 4u
                           : ((c->topo == HF_A3F_TOPO_FFN92 || (c->nt & 1u) == 0u) ? 2u : 1u);
    uint32_t bn_cands[12];
    uint32_t n_cands = 0u;
    if (force_bn > 0u) {
        uint32_t fb = HF_A3F_MIN(force_bn, c->nt);
        if (bn_step > 1u && fb >= bn_step) fb = hf_a3f_udiv32(fb, bn_step) * bn_step;
        bn_cands[n_cands++] = (fb > 0u) ? fb : bn_step;
    } else if (c->topo == HF_A3F_TOPO_QKV90) {
        const uint32_t q_list[5] = { 16u, 12u, 8u, 4u, 24u };
        for (uint32_t i = 0u; i < 5u; ++i) {
            if (q_list[i] <= c->nt) bn_cands[n_cands++] = q_list[i];
        }
    } else {
        const uint32_t g_list[7] = { 12u, 8u, 6u, 4u, 2u, 10u, 16u };
        for (uint32_t i = 0u; i < 7u; ++i) {
            if (g_list[i] <= c->nt && (bn_step == 1u || (g_list[i] & 1u) == 0u)) {
                bn_cands[n_cands++] = g_list[i];
            }
        }
        if (n_cands == 0u && bn_step == 1u) bn_cands[n_cands++] = 1u;
    }

    const uint64_t w_pass_bytes = (uint64_t)c->nw_mat * (uint64_t)c->nt *
                                  (uint64_t)c->kt_sub * (uint64_t)c->k_splits * 1024ULL;
    const uint64_t hmx_base_us  = ((uint64_t)c->mt32 * (uint64_t)c->nt *
                                   (uint64_t)c->kt_sub * (uint64_t)c->k_splits *
                                   (uint64_t)c->nw_mat * HF_A3F_HMX_MUL_NUM) >> 12;
    const uint64_t wave_ovh_1   = c->a_is_bf16_rot ? 15ULL : 25ULL;
    const uint64_t y_ddr_bytes  = 2ULL * (uint64_t)M * (uint64_t)N * 4ULL * (uint64_t)c->k_splits;
    const uint64_t y_ddr_us     = hf_a3f_udiv64_u32(y_ddr_bytes, 42000u);

    bool     planned    = false;
    uint64_t best_cost  = ~0ULL;
    uint32_t best_waves = 0xFFFFFFFFu;
    uint32_t best_slots = 0u, best_bn = 2u, best_vcbn = 2u, best_vcm = 2u, best_vcd = 3u;
    bool     best_vy    = false;

    for (uint32_t pass_vy = need_y ? 0u : 1u; pass_vy < 2u; ++pass_vy) {
        const bool try_vy = (pass_vy == 0u);
        if (!try_vy && !can_ddr_y) break;
        for (uint32_t ci = 0u; ci < n_cands; ++ci) {
            const uint32_t bn = bn_cands[ci];
            const uint32_t vcbn = (c->topo == HF_A3F_TOPO_QKV90)
                                ? HF_A3F_MIN(bn, 8u)
                                : HF_A3F_MIN(bn, (c->nw_mat == 2u) ? 4u : 6u);
            const uint32_t vcd_list[2] = { 4u, 3u };
            for (uint32_t di = 0u; di < 2u; ++di) {
                const uint32_t vcd = (c->nw_mat == 2u) ? 3u : vcd_list[di];
                const uint32_t vcm_list[3] = { 4u, 2u, 1u };
                for (uint32_t vi = 0u; vi < 3u; ++vi) {
                    const uint32_t vcm = (force_vc_m > 0u) ? HF_A3F_MIN(force_vc_m, 4u) : vcm_list[vi];
                    const size_t vb_one = HF_A3F_ALIGN_UP((size_t)bn * (size_t)c->kt_sub * 1024u, 2048u);
                    const size_t vc_one = HF_A3F_ALIGN_UP((size_t)vcm * (size_t)vcbn * 2048u, 2048u);
                    const size_t fixed  = HF_A3F_VTCM_HEADER_B + vh_tot
                                        + (size_t)c->nw_mat * (2u * vb_one + (size_t)vcd * vc_one);
                    if (fixed >= vtcm_avail) {
                        if (force_vc_m > 0u) break;
                        continue;
                    }
                    const size_t per_sl = c->va_slot_b + (try_vy ? c->vy_slot_b : 0u);
                    uint32_t sl = hf_a3f_udiv32((uint32_t)(vtcm_avail - fixed), (uint32_t)per_sl);
                    if (sl > c->mt32)            sl = c->mt32;
                    if (sl > HF_A3F_MAX_SLOTS32) sl = HF_A3F_MAX_SLOTS32;
                    if (force_slots > 0u && force_slots < sl) sl = force_slots;
                    if (sl == 0u) {
                        if (force_vc_m > 0u) break;
                        continue;
                    }
                    uint32_t nw     = hf_a3f_udiv32(c->mt32 + sl - 1u, sl);
                    uint32_t eff_sl = hf_a3f_udiv32(c->mt32 + nw - 1u, nw);
                    nw              = hf_a3f_udiv32(c->mt32 + eff_sl - 1u, eff_sl);
                    const uint32_t eff_vm = HF_A3F_MIN(vcm, eff_sl);
                    const uint32_t n_ch   = hf_a3f_udiv32(c->nt + bn - 1u, bn);
                    if (n_ch * c->k_splits > HF_A3F_MAX_BIAS_CHUNKS) {
                        if (force_vc_m > 0u) break;
                        continue;
                    }
                    const uint64_t dma_us = hf_a3f_udiv64_u32((uint64_t)nw * w_pass_bytes, (uint32_t)HF_A3F_DMA_BW_DIV);
                    const uint64_t body   = (dma_us > hmx_base_us) ? dma_us : hmx_base_us;
                    const uint64_t ovh    = (uint64_t)nw * wave_ovh_1
                                          + (uint64_t)nw * (uint64_t)n_ch * (uint64_t)c->k_splits;
                    const uint64_t cost   = body + ovh + ((try_vy || !need_y) ? 0ULL : y_ddr_us);

                    bool better = !planned;
                    if (!better) {
                        if (cost < best_cost) {
                            better = true;
                        } else if (cost == best_cost) {
                            if (nw < best_waves) better = true;
                            else if (nw == best_waves && bn > best_bn) better = true;
                            else if (nw == best_waves && bn == best_bn && eff_vm > best_vcm) better = true;
                        }
                    }
                    if (better) {
                        planned    = true;
                        best_cost  = cost;
                        best_waves = nw;
                        best_slots = eff_sl;
                        best_bn    = bn;
                        best_vcbn  = vcbn;
                        best_vcm   = eff_vm;
                        best_vcd   = vcd;
                        best_vy    = try_vy;
                    }
                    if (force_vc_m > 0u) break;
                }
                if (c->nw_mat == 2u) break;
            }
        }
    }
    if (!planned) return -233;

    if (need_y && !best_vy) {
        const size_t need_y_f32_b = (size_t)best_slots * 32u * (size_t)N * sizeof(float);
        const bool caller_b2_f32_ok = (op->va_b2 != 0u &&
                                       op->va_b2 != op->va_c &&
                                       op->va_b2 != op->va_b3 &&
                                       (((uintptr_t)op->va_b2 & 3u) == 0u) &&
                                       (size_t)op->size_b2 >= need_y_f32_b);
        if (caller_b2_f32_ok) {
            c->y_stage_f32 = (float *)(uintptr_t)op->va_b2;
        } else {
            c->y_stage_f32 = hf_a3f_ystage_f32_ensure(need_y_f32_b);
            if (!c->y_stage_f32) return -235;
        }
    }

    c->slots32          = best_slots;
    c->bn               = best_bn;
    c->vc_bn            = best_vcbn;
    c->vc_m             = best_vcm;
    c->vc_depth         = best_vcd;
    c->n_chunks         = hf_a3f_udiv32(c->nt + best_bn - 1u, best_bn);
    c->weight_passes    = best_waves;
    c->use_vy_vtcm      = best_vy;
    c->n_steps          = c->weight_passes * c->k_splits;
    c->total_gch        = c->n_steps * c->n_chunks;
    c->wave0_bias_gch   = c->k_splits * c->n_chunks;
    c->total_tile_steps = c->mt32 * c->k_splits;
    c->total_pack_u     = c->total_tile_steps * 8u;

    uint32_t col_subs = 0u;
    for (uint32_t ch = 0u; ch < c->n_chunks; ++ch) {
        const uint32_t bn_ch = HF_A3F_MIN(c->bn, c->nt - ch * c->bn);
        col_subs += hf_a3f_udiv32(bn_ch + c->vc_bn - 1u, c->vc_bn);
    }
    c->total_col_subs = col_subs;

    {
        uint32_t gti = 0u;
        for (uint32_t w = 0u; w < c->weight_passes; ++w) {
            const uint32_t w_base  = w * c->slots32;
            const uint32_t n_tiles = HF_A3F_MIN(c->slots32, c->mt32 - w_base);
            for (uint32_t pi = 0u; pi < n_tiles; ++pi) {
                c->tile_slot_lut[w_base + pi] = (uint8_t)pi;
                c->tile_wave_lut[w_base + pi] = (uint16_t)w;
            }
            for (uint32_t ks = 0u; ks < c->k_splits; ++ks) {
                const uint32_t s = w * c->k_splits + ks;
                for (uint32_t pi = 0u; pi < n_tiles; ++pi) {
                    c->ts_s[gti]    = (uint16_t)s;
                    c->ts_tile[gti] = (uint16_t)(w_base + pi);
                    c->ts_ks[gti]   = (uint8_t)ks;
                    c->ts_slot[gti] = (uint8_t)pi;
                    gti++;
                }
            }
        }
    }

    const size_t vb_one = HF_A3F_ALIGN_UP((size_t)c->bn * (size_t)c->kt_sub * 1024u, 2048u);
    const size_t vc_one = HF_A3F_ALIGN_UP((size_t)c->vc_m * (size_t)c->vc_bn * 2048u, 2048u);
    uint8_t *vbase = (uint8_t *)HF_A3F_ALIGN_UP((uintptr_t)env->vtcm_base, 2048u);
    uint8_t *p     = vbase + HF_A3F_VTCM_HEADER_B;
    c->va = p; p += (size_t)c->slots32 * c->va_slot_b;
    if (c->use_vy_vtcm) {
        c->vy_f32 = (float *)p;
        p += (size_t)c->slots32 * c->vy_slot_b;
    }
    for (uint32_t m_idx = 0u; m_idx < c->nw_mat; ++m_idx) {
        for (uint32_t ks = 0u; ks < c->k_splits; ++ks) {
            c->vh_res[m_idx][ks] = p;
            p += vh_ks_b;
        }
    }
    for (uint32_t b = 0u; b < 2u; ++b) {
        for (uint32_t m_idx = 0u; m_idx < c->nw_mat; ++m_idx) {
            c->vb[b][m_idx] = p;
            p += vb_one;
        }
    }
    for (uint32_t rb = 0u; rb < c->vc_depth; ++rb) {
        for (uint32_t m_idx = 0u; m_idx < c->nw_mat; ++m_idx) {
            c->vc[rb][m_idx] = p;
            p += vc_one;
        }
    }

    c->rot_base     = c->rot_f32_heap;
    c->rot_stride   = (size_t)HF_A3F_ROT_STRIDE;
    c->use_rot_vtcm = false;
    if (!c->a_is_bf16_rot) {
        const size_t rot_vtcm_b = HF_A3F_ALIGN_UP((size_t)env->n_hvx * 2u * (size_t)c->k_sub * sizeof(float), 2048u);
        const size_t used_so_far = (size_t)(p - vbase);
        if (used_so_far + rot_vtcm_b <= vtcm_avail) {
            c->rot_base     = (float *)p;
            c->rot_stride   = (size_t)c->k_sub;
            c->use_rot_vtcm = true;
            p += rot_vtcm_b;
        }
    }

    c->vtcm_used = (size_t)(p - vbase);
    if (c->vtcm_used > vtcm_avail) return -236;

    if (c->is_postnorm && !c->gate_only) {
        for (uint32_t rb = 0u; rb < c->vc_depth; ++rb) {
            memset(c->row_sq_s[rb], 0, (size_t)M * sizeof(float));
        }
    }
    if (c->topo == HF_A3F_TOPO_FFN92 && c->out_bf16_rot && c->out_row_minmax != NULL) {
        for (uint32_t rb = 0u; rb < c->vc_depth; ++rb) {
            for (uint32_t r = 0u; r < M; ++r) {
                c->mm_min_s[rb][r] =  1e30f;
                c->mm_max_s[rb][r] = -1e30f;
            }
        }
    }

#if defined(HF_ON_QURT)
    const bool use_async_3rail = (env->hmx_start != NULL && env->hmx_wait != NULL) &&
                                 ((plan_flags & HF_V6X_PLAN_FORCE_COOP) == 0u);
#else
    const bool use_async_3rail = false;
#endif

    if (use_async_3rail) {
        const bool any_prebaked = c->has_prebaked_meta[0] ||
                                  (c->nw_mat == 2u && c->has_prebaked_meta[1]);
        atomic_store_explicit(&c->dma_done_gch,  0u, memory_order_relaxed);
        atomic_store_explicit(&c->hmx_cur_step,  0u, memory_order_relaxed);
        atomic_store_explicit(&c->hmx_all_done,  0u, memory_order_relaxed);
        atomic_store_explicit(&c->meta_next_col, 0u, memory_order_relaxed);
        atomic_store_explicit(&c->meta_rem,      c->nw_mat * c->k_splits * c->nt, memory_order_relaxed);
        atomic_store_explicit(&c->meta_loaded,   any_prebaked ? 0u : 1u, memory_order_relaxed);
        atomic_store_explicit(&c->next_pack_u,   0u, memory_order_relaxed);
        atomic_store_explicit(&c->fin_ready_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&c->fin_done_cnt,  0u, memory_order_relaxed);
        for (uint32_t sl = 0u; sl < c->slots32; ++sl) {
            atomic_store_explicit(&c->va_slot_step[sl],  0u, memory_order_relaxed);
            atomic_store_explicit(&c->va_ready_step[sl], 0u, memory_order_relaxed);
            atomic_store_explicit(&c->vy_slot_wave[sl],  0u, memory_order_relaxed);
        }
        for (uint32_t g = 0u; g < c->total_tile_steps; ++g) {
            atomic_store_explicit(&c->va_gti_done[g], 0u, memory_order_relaxed);
        }
        for (uint32_t t = 0u; t < c->mt32; ++t) {
            atomic_store_explicit(&c->tile_ch_done[t],   0u,              memory_order_relaxed);
            atomic_store_explicit(&c->tile_fin_state[t], HF_A3F_FIN_WAYS, memory_order_relaxed);
            atomic_store_explicit(&c->tile_fin_done[t],  0u,              memory_order_relaxed);
        }
        if (c->any_meta_uncached) {
            uint32_t bg = 0u;
            for (uint32_t ks = 0u; ks < c->k_splits; ++ks) {
                for (uint32_t ch = 0u; ch < c->n_chunks; ++ch) {
                    const uint32_t n0     = ch * c->bn;
                    const uint32_t bn_cur = HF_A3F_MIN(c->bn, c->nt - n0);
                    atomic_store_explicit(&c->bias_next_j[bg], 0u,                  memory_order_relaxed);
                    atomic_store_explicit(&c->bias_rem[bg],    c->nw_mat * bn_cur,  memory_order_relaxed);
                    atomic_store_explicit(&c->bias_ready[bg],  0u,                  memory_order_relaxed);
                    bg++;
                }
            }
        }
        for (uint32_t rb = 0u; rb < c->vc_depth; ++rb) {
            atomic_store_explicit(&c->vc_job[rb].state, 0u, memory_order_relaxed);
        }
        hf_a3f_syncht();

        env->hmx_start(env, hf_a3f_hmx_wave_worker, c);
        env->run_hvx(env, hf_a3f_hvx_wave_worker, c);
        env->hmx_wait(env);
    } else {
        hf_a3f_exec_all_coop(c);
    }

    for (uint32_t m_idx = 0u; m_idx < c->nw_mat; ++m_idx) {
        if (c->wcache_fill[m_idx] != NULL) {
            c->wcache_fill[m_idx]->valid = true;
        }
    }

    if (st) {
        st->rc          = 0;
        st->arch_used   = HF_A3F_TARGET_ARCH;
        st->route_taken = route_id;
        st->feat_used   = HF_FEAT_V6X_MEGATILE | HF_FEAT_HMX_INT8 | HF_FEAT_V6X_HMX_HW_BIAS |
                          HF_FEAT_HWDEC_FP4_A1A2A3 |
                          (c->use_h32 ? HF_FEAT_HVX_FWHT32_0Q : 0u) |
                          (c->use_swap ? HF_FEAT_HMX_SWAPACC : 0u) |
                          (c->x_is_f32 ? HF_FEAT_V6X_F32_RES : 0u);
        st->ops_done    = 2ULL * (uint64_t)M * (uint64_t)N * (uint64_t)K * (uint64_t)c->nw_mat;
        st->bytes_moved = c->weight_ddr_bytes;
        st->extra[0]    = ((c->slots32 * 32u) & 0xFFFFu) | ((c->bn & 0xFFFFu) << 16);
        st->extra[1]    = (c->weight_passes & 0xFFFFu) | ((c->k_splits & 0xFFFFu) << 16);
        st->extra[2]    = (c->use_vy_vtcm ? 1u : 0u) |
                          (c->use_rot_vtcm ? 2u : 0u) |
                          ((c->vc_depth & 0xFu) << 4) |
                          ((c->vc_m & 0xFu) << 8) |
                          (c->all_meta_cached ? (1u << 12) : 0u);
        st->extra[3]    = (uint32_t)c->vtcm_used;
    }
    return HF_A3F_DISPATCH_OK;
}

#ifdef HF_HWDEC_A3_FAST_STANDALONE_PLUGIN
static inline int hf_hwdec_fp4_try_dispatch(hf_env_t *env, const hf_op_desc_t *op,
                                            uint32_t *feat_used_out) {
    if (!env || !op || op->weight_fmt != HF_FMT_HWDEC_DUALU8_CVT2X1) {
        return HTR2_DISPATCH_MISS;
    }
    hf_op_stats_t loc_st;
    memset(&loc_st, 0, sizeof(loc_st));
    const int rc = hf_a3_dualu8_fast_run(env, op, &loc_st);
    if (rc == HF_A3F_DISPATCH_PASSTHROUGH) return HTR2_DISPATCH_MISS;
    if (feat_used_out) *feat_used_out = loc_st.feat_used | HF_FEAT_HWDEC_FP4_A1A2A3;
    return rc;
}
#endif

#endif
