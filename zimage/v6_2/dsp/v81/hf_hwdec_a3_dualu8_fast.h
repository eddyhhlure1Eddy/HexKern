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

#define HF_A3_DUALU8_FAST_VERSION   3u
#define HF_A3F_TARGET_ARCH          81u
#define HF_A3F_NHVX                 8u
#define HF_A3F_MAX_HW_THREADS       12u
#define HF_A3F_DMA_CHUNK_B          131072u

#define HF_A3F_DMA_RING_CAP         512u
#ifndef HF_NF4_MT_DMA_RING_CAP
#define HF_NF4_MT_DMA_RING_CAP      512u
#endif

#define HF_A3F_VTCM_GUARD_B         16384u
#define HF_A3F_VTCM_HARD_CAP_B      (8176u * 1024u)
#define HF_A3F_VTCM_HEADER_B        4096u
#define HF_A3F_MAX_W                8u
#define HF_A3F_MAX_ROWS             8192u
#define HF_A3F_MAX_TILES32          (HF_A3F_MAX_ROWS / 32u)
#define HF_A3F_MAX_K                12288u
#define HF_A3F_MAX_N                16384u
#define HF_A3F_MAX_KSPLIT           4u
#define HF_A3F_MAX_SLOTS32          64u
#define HF_A3F_MAX_BIAS_CHUNKS      512u
#define HF_A3F_MAX_TILE_STEPS       (HF_A3F_MAX_TILES32 * HF_A3F_MAX_KSPLIT)
#define HF_A3F_WCACHE_SLOTS         16u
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

static inline float hf_a3f_rsqrt_pos_f32(float x) {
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

static inline bool hf_a3f_hw_dma_poll_done(const hf_a3f_dma_slot_t *ring, uint32_t *cnt) {
    const uint32_t n = *cnt;
    if (!n) return true;
    unsigned int r = 0u;
    asm volatile(" %0 = dmpoll" : "=r"(r) :: "memory");
    (void)r;
    const volatile hf_a3f_dma_t0_t *last = &ring[n - 1u].t0;
    if (last->done) {
        hf_a3f_hw_dma_wait(cnt);
        return true;
    }
    return false;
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
static inline bool hf_a3f_hw_dma_poll_done(const hf_a3f_dma_slot_t *ring, uint32_t *cnt) {
    (void)ring;
    hf_a3f_hw_dma_wait(cnt);
    return true;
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
    uint32_t    ch;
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
    uint32_t M, N, K, mt32, nt, kt;
    uint32_t k_splits, k_sub, kt_sub;
    uint32_t slots32, bn, vc_m, n_chunks, weight_passes;
    uint32_t n_steps, total_gch, total_tile_steps, total_pack_u, wave0_bias_gch;

    bool     is_postnorm, gate_only;
    bool     a_is_f32, a_is_bf16_rot;
    bool     x_is_f32, x_is_bf16;
    bool     c_is_f16, c_is_bf16;
    bool     use_h32, use_swap, use_vy_vtcm, use_hw_dma;
    bool     has_prebaked_meta, meta_from_wcache, w_ksplit_major;
    float    post_eps;

    const float   *eff_wf;
    const float   *col_scale;
    const float   *post_eff_w;
    const float   *a_row_minmax;
    const uint8_t *w_i8;
    const uint8_t *pre_vh_ddr;
    const float   *pre_sc_sh_ddr;
    uint16_t      *y_stage_f16;

    hf_a3f_wcache_entry_t *wcache_fill;

    uint8_t *va;
    uint8_t *vy;
    uint8_t *vb[2];
    uint8_t *vh_res[HF_A3F_MAX_KSPLIT];
    uint8_t *vc[2];
    size_t   va_slot_b, vy_slot_b, vtcm_used;

    uint32_t cur_w_base, cur_w_end, cur_n_tiles, ks_cur, k_off;
    uint64_t weight_ddr_bytes;

    uint16_t ts_s[HF_A3F_MAX_TILE_STEPS];
    uint16_t ts_tile[HF_A3F_MAX_TILE_STEPS];
    uint8_t  ts_ks[HF_A3F_MAX_TILE_STEPS];
    uint8_t  ts_slot[HF_A3F_MAX_TILE_STEPS];
    uint8_t  tile_slot_lut[HF_A3F_MAX_TILES32];
    uint8_t  tile_wave_lut[HF_A3F_MAX_TILES32];

    atomic_uint dma_done_gch                         __attribute__((aligned(64)));
    atomic_uint hmx_chunk_done                       __attribute__((aligned(64)));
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
    hf_a3f_vc_job_t vc_job[2];

    hf_a3f_dma_slot_t *dma_ring;
    hf_a3f_dma_slot_t *dma_dummy;
    float             *rot_f32;
    float             *row_sa[2];
    float             *row_sq_s[2];
    float             *sc_sh;
} hf_a3f_ctx_t;

typedef struct {
    void                 *raw;
    hf_a3f_ctx_t         *ctx;
    hf_a3f_dma_slot_t    *dma_ring;
    hf_a3f_dma_slot_t    *dma_dummy;
    float                *rot_f32;
    float                *row_sa0;
    float                *row_sa1;
    float                *row_sq_s0;
    float                *row_sq_s1;
    float                *sc_sh;
    void                 *yst_raw;
    uint16_t             *yst_buf;
    size_t                yst_cap;
    hf_a3f_wcache_entry_t wcache[HF_A3F_WCACHE_SLOTS];
    uint32_t              wcache_clock;
} hf_a3f_scratch_t;

static hf_a3f_scratch_t hf_a3f_g_scr;

static __attribute__((noinline)) int hf_a3f_scratch_ensure(void) {
    if (hf_a3f_g_scr.raw != NULL) return 0;
    const size_t sz_ctx  = HF_A3F_ALIGN_UP(sizeof(hf_a3f_ctx_t), 128u);
    const size_t sz_ring = HF_A3F_ALIGN_UP((size_t)HF_A3F_DMA_RING_CAP * sizeof(hf_a3f_dma_slot_t), 128u);
    const size_t sz_dum  = HF_A3F_ALIGN_UP(sizeof(hf_a3f_dma_slot_t), 128u);
    const size_t sz_rot  = HF_A3F_ALIGN_UP((size_t)HF_A3F_MAX_W * 2u * (size_t)HF_A3F_MAX_K * sizeof(float), 128u);
    const size_t sz_sa   = HF_A3F_ALIGN_UP((size_t)HF_A3F_MAX_ROWS * sizeof(float), 128u);
    const size_t sz_sq   = HF_A3F_ALIGN_UP((size_t)HF_A3F_MAX_ROWS * sizeof(float), 128u);
    const size_t sz_sc   = HF_A3F_ALIGN_UP((size_t)HF_A3F_MAX_KSPLIT * (size_t)HF_A3F_MAX_N * sizeof(float), 128u);
    const size_t total   = sz_ctx + sz_ring + sz_dum + sz_rot + 2u * sz_sa + 2u * sz_sq + sz_sc + 256u;

    void *raw = malloc(total);
    if (!raw) return -1;
    uintptr_t p = HF_A3F_ALIGN_UP((uintptr_t)raw, 128u);
    hf_a3f_g_scr.raw       = raw;
    hf_a3f_g_scr.ctx       = (hf_a3f_ctx_t *)p;      p += sz_ctx;
    hf_a3f_g_scr.dma_ring  = (hf_a3f_dma_slot_t *)p; p += sz_ring;
    hf_a3f_g_scr.dma_dummy = (hf_a3f_dma_slot_t *)p; p += sz_dum;
    hf_a3f_g_scr.rot_f32   = (float *)p;             p += sz_rot;
    hf_a3f_g_scr.row_sa0   = (float *)p;             p += sz_sa;
    hf_a3f_g_scr.row_sa1   = (float *)p;             p += sz_sa;
    hf_a3f_g_scr.row_sq_s0 = (float *)p;             p += sz_sq;
    hf_a3f_g_scr.row_sq_s1 = (float *)p;             p += sz_sq;
    hf_a3f_g_scr.sc_sh     = (float *)p;

    hf_a3f_dccleaninva_range(hf_a3f_g_scr.rot_f32, sz_rot);
    hf_a3f_dccleaninva_range(hf_a3f_g_scr.sc_sh,   sz_sc);
    hf_a3f_syncht();
    return 0;
}

static __attribute__((noinline)) uint16_t *hf_a3f_ystage_ensure(size_t need_bytes) {
    if (hf_a3f_g_scr.yst_cap >= need_bytes && hf_a3f_g_scr.yst_buf != NULL) {
        return hf_a3f_g_scr.yst_buf;
    }
    const size_t sz = HF_A3F_ALIGN_UP(need_bytes + 128u, 128u);
    void *raw = malloc(sz + 128u);
    if (!raw) return NULL;
    if (hf_a3f_g_scr.yst_raw) free(hf_a3f_g_scr.yst_raw);
    uintptr_t base = HF_A3F_ALIGN_UP((uintptr_t)raw, 128u);
    hf_a3f_dccleaninva_range((const void *)base, sz);
    hf_a3f_syncht();
    hf_a3f_g_scr.yst_raw = raw;
    hf_a3f_g_scr.yst_buf = (uint16_t *)base;
    hf_a3f_g_scr.yst_cap = sz;
    return hf_a3f_g_scr.yst_buf;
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
    bool *hit_out
) {
    *hit_out = false;
    const size_t w_tot  = (size_t)N * (size_t)K;
    const size_t sc_tot = (size_t)N * sizeof(float);
    const uint64_t w_fp0  = (w_tot >= 16u) ? (hf_a3f_read_u64(w_i8) ^ hf_a3f_read_u64(w_i8 + (w_tot >> 1))) : 0ULL;
    const uint64_t w_fp1  = (w_tot >= 16u) ? hf_a3f_read_u64(w_i8 + w_tot - 8u) : 0ULL;
    const uint64_t sc_fp0 = (sc_tot >= 8u) ? hf_a3f_read_u64(col_scale) : 0ULL;
    const uint64_t sc_fp1 = (sc_tot >= 8u) ? hf_a3f_read_u64((const uint8_t *)col_scale + sc_tot - 8u) : 0ULL;
    const uint32_t tick   = ++hf_a3f_g_scr.wcache_clock;
    const uint32_t wkm    = w_ksplit_major ? 1u : 0u;

    uint32_t victim   = 0u;
    uint32_t best_lru = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < HF_A3F_WCACHE_SLOTS; ++i) {
        hf_a3f_wcache_entry_t *e = &hf_a3f_g_scr.wcache[i];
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

static inline HVX_Vector hf_a3f_load64_hvx(const void *ptr, bool safe_128_fwd) {
    const uintptr_t addr = (uintptr_t)ptr;
    if ((addr & 127u) == 64u) {
        const HVX_Vector v = *(const HVX_Vector *)(addr - 64u);
        return Q6_V_vror_VR(v, 64);
    }
    if ((addr & 127u) == 0u && safe_128_fwd) {
        return *(const HVX_Vector *)addr;
    }
    uint64_t tmp[16] __attribute__((aligned(128)));
    memset(tmp, 0, sizeof(tmp));
    hf_a3f_dccleaninva_range(ptr, 64u);
    hf_a3f_syncht();
    if ((addr & 7u) == 0u) {
        const uint64_t *s64 = (const uint64_t *)ptr;
        for (uint32_t i = 0u; i < 8u; ++i) tmp[i] = s64[i];
    } else {
        memcpy(tmp, ptr, 64u);
    }
    return *(const HVX_Vector *)tmp;
}

static inline void hf_a3f_store64_hvx(void *ptr, HVX_Vector v) {
    const uintptr_t addr = (uintptr_t)ptr;
    if ((addr & 127u) == 0u) {
        const HVX_VectorPred q_lo = Q6_Q_vsetq_R(64);
        Q6_vmem_QRIV(q_lo, (HVX_Vector *)addr, v);
        return;
    }
    if ((addr & 127u) == 64u) {
        const HVX_VectorPred q_hi = Q6_Q_not_Q(Q6_Q_vsetq_R(64));
        Q6_vmem_QRIV(q_hi, (HVX_Vector *)(addr - 64u), Q6_V_vror_VR(v, 64));
        return;
    }
    uint64_t tmp[16] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = v;
    uint8_t *d = (uint8_t *)ptr;
    if ((addr & 7u) == 0u) {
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
    hf_a3f_dccleaninva_range(ptr, 64u);
    hf_a3f_syncht();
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

static inline float hf_a3f_hmax_f32(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return hf_a3f_u32_to_f32((uint32_t)Q6_R_vextract_VR(v, 0));
}

static inline float hf_a3f_hmax_bf16_abs_u16(HVX_Vector v) {
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v,  4));
    v = Q6_Vuh_vmax_VuhVuh(v, Q6_V_vror_VR(v,  2));
    const uint32_t u16 = (uint32_t)Q6_R_vextract_VR(v, 0) & 0xFFFFu;
    return hf_a3f_u32_to_f32(u16 << 16);
}

static inline float hf_a3f_hsum_f32(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return hf_a3f_u32_to_f32((uint32_t)Q6_R_vextract_VR(v, 0));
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

static inline HVX_Vector hf_a3f_round_f32_to_i32(HVX_Vector x) {
    const HVX_Vector v_sign = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_half = hf_a3f_vsplat_f32(0.5f);
    HVX_Vector xr = Q6_Vsf_vadd_VsfVsf(x, Q6_V_vor_VV(Q6_V_vand_VV(x, v_sign), v_half));
    return Q6_Vw_equals_Vsf(xr);
}

static inline void hf_a3f_quant_4vec_u16_split(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_invs, HVX_Vector *out_lo, HVX_Vector *out_hi
) {
    const HVX_Vector v_lo  = hf_a3f_vsplat_f32(-32767.0f);
    const HVX_Vector v_hi  = hf_a3f_vsplat_f32(32767.0f);
    const HVX_Vector v_x80 = Q6_Vh_vsplat_R((int32_t)0x8000u);
    HVX_Vector q0 = hf_a3f_round_f32_to_i32(Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_vmpy_VsfVsf(x0, v_invs))));
    HVX_Vector q1 = hf_a3f_round_f32_to_i32(Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_vmpy_VsfVsf(x1, v_invs))));
    HVX_Vector q2 = hf_a3f_round_f32_to_i32(Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_vmpy_VsfVsf(x2, v_invs))));
    HVX_Vector q3 = hf_a3f_round_f32_to_i32(Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_vmpy_VsfVsf(x3, v_invs))));
    HVX_Vector u01 = Q6_V_vxor_VV(Q6_Vh_vpack_VwVw_sat(q1, q0), v_x80);
    HVX_Vector u23 = Q6_V_vxor_VV(Q6_Vh_vpack_VwVw_sat(q3, q2), v_x80);
    *out_lo = Q6_Vb_vpacke_VhVh(u23, u01);
    *out_hi = Q6_Vb_vpacko_VhVh(u23, u01);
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

static inline void hf_a3f_unpack_2x1_rg4(const uint8_t *vc_col2k, uint32_t rg8, HVX_Vector r_out[4]) {
    const HVX_Vector *vp = (const HVX_Vector *)vc_col2k;
    const HVX_Vector v0  = vp[2u * rg8 + 0u];
    const HVX_Vector v1  = vp[2u * rg8 + 1u];
    const HVX_VectorPair d   = Q6_W_vdeal_VVR(v1, v0, -32);
    const HVX_VectorPair s   = Q6_W_vshuff_VVR(Q6_V_hi_W(d), Q6_V_lo_W(d), -1);
    const HVX_VectorPair u01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(s));
    const HVX_VectorPair u23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(s));
    r_out[0] = Q6_V_lo_W(u01);
    r_out[1] = Q6_V_hi_W(u01);
    r_out[2] = Q6_V_lo_W(u23);
    r_out[3] = Q6_V_hi_W(u23);
}

static __attribute__((noinline)) void hf_a3f_hvx_pack_one_rg(
    const hf_a3f_ctx_t *c, uint32_t ith, uint32_t step_s, uint32_t ks,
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
    (void)step_s;
    float *sa_bank = c->row_sa[ks];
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
            float amax = 0.0f;
            if (c->k_splits == 1u && c->a_row_minmax != NULL) {
                const float mn = hf_a3f_fabs_f32(c->a_row_minmax[2u * r + 0u]);
                const float mx = hf_a3f_fabs_f32(c->a_row_minmax[2u * r + 1u]);
                amax = (mx > mn) ? mx : mn;
            } else {
                const uint16_t *xr = (q == 0u) ? xr0 : xr1;
                HVX_Vector vmax_u = v_zero;
                for (uint32_t kl = 0u; kl < k_sub; kl += 128u) {
                    if (kl + 256u < k_sub) hf_a3f_l2fetch_1d(xr + kl + 256u, 256u);
                    const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr + kl +  0u) : hf_a3f_load_u(xr + kl +  0u);
                    const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr + kl + 64u) : hf_a3f_load_u(xr + kl + 64u);
                    vmax_u = Q6_Vuh_vmax_VuhVuh(vmax_u, Q6_Vuh_vmax_VuhVuh(Q6_V_vand_VV(a0, v_7fff), Q6_V_vand_VV(a1, v_7fff)));
                }
                amax = hf_a3f_hmax_bf16_abs_u16(vmax_u);
            }
            const float sa   = (amax > 1e-30f) ? (amax * (1.0f / 32767.0f)) : 1.0f;
            const float invs = (amax > 1e-30f) ? (32767.0f * hf_a3f_rcp_pos_f32(amax)) : 0.0f;
            sa_bank[r] = sa;
            if (q == 0u) invs0 = invs;
            else         invs1 = invs;
        }

        const HVX_Vector v_inv0 = hf_a3f_vsplat_f32(invs0);
        const HVX_Vector v_inv1 = hf_a3f_vsplat_f32(invs1);
        for (uint32_t kl = 0u; kl < k_sub; kl += 128u) {
            HVX_Vector l0 = v_zero, h0 = v_x80, l1 = v_zero, h1 = v_x80;
            if (v0_ok) {
                if (kl + 256u < k_sub) hf_a3f_l2fetch_1d(xr0 + kl + 256u, 256u);
                const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr0 + kl +  0u) : hf_a3f_load_u(xr0 + kl +  0u);
                const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr0 + kl + 64u) : hf_a3f_load_u(xr0 + kl + 64u);
                HVX_VectorPair p01 = hf_a3f_seq_bf16_to_f32pair(a0);
                HVX_VectorPair p23 = hf_a3f_seq_bf16_to_f32pair(a1);
                hf_a3f_quant_4vec_u16_split(Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23), v_inv0, &l0, &h0);
            }
            if (v1_ok) {
                if (kl + 256u < k_sub) hf_a3f_l2fetch_1d(xr1 + kl + 256u, 256u);
                const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr1 + kl +  0u) : hf_a3f_load_u(xr1 + kl +  0u);
                const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr1 + kl + 64u) : hf_a3f_load_u(xr1 + kl + 64u);
                HVX_VectorPair p01 = hf_a3f_seq_bf16_to_f32pair(a0);
                HVX_VectorPair p23 = hf_a3f_seq_bf16_to_f32pair(a1);
                hf_a3f_quant_4vec_u16_split(Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23), v_inv1, &l1, &h1);
            }
            hf_a3f_store_cm_4rows_k128(t_base, kl, l0, h0, l1, h1);
        }
        return;
    }

    const HVX_Vector v_absm = Q6_V_vsplat_R(0x7FFFFFFF);
    float *rf0 = c->rot_f32 + (size_t)ith * 2u * (size_t)HF_A3F_MAX_K;
    float *rf1 = rf0 + (size_t)HF_A3F_MAX_K;
    const bool do_fold = (c->eff_wf != NULL);
    const bool do_h32  = c->use_h32;
    const bool a_al    = (((uintptr_t)c->op->va_a & 127u) == 0u) && ((K & 63u) == 0u);
    const bool wf_al   = do_fold && (((uintptr_t)c->eff_wf & 127u) == 0u);
    float invs0 = 0.0f, invs1 = 0.0f;

    for (uint32_t q = 0u; q < 2u; ++q) {
        const uint32_t r = row0 + q;
        float *rf = (q == 0u) ? rf0 : rf1;
        if (r >= c->M) {
            if (r < HF_A3F_MAX_ROWS) sa_bank[r] = 0.0f;
            continue;
        }
        HVX_Vector vmax_abs = v_zero;
        for (uint32_t kl = 0u; kl < k_sub; kl += 128u) {
            const uint32_t k = k_off + kl;
            HVX_Vector x0, x1, x2, x3;
            if (c->a_is_f32) {
                const float *xr = (const float *)(uintptr_t)c->op->va_a + (size_t)r * K + k;
                if (kl + 256u < k_sub) hf_a3f_l2fetch_1d(xr + 256u, 512u);
                if (a_al) {
                    x0 = *(const HVX_Vector *)(xr +  0u); x1 = *(const HVX_Vector *)(xr + 32u);
                    x2 = *(const HVX_Vector *)(xr + 64u); x3 = *(const HVX_Vector *)(xr + 96u);
                } else {
                    x0 = hf_a3f_load_u(xr +  0u); x1 = hf_a3f_load_u(xr + 32u);
                    x2 = hf_a3f_load_u(xr + 64u); x3 = hf_a3f_load_u(xr + 96u);
                }
            } else {
                const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)r * K + k;
                if (kl + 256u < k_sub) hf_a3f_l2fetch_1d(xr + 256u, 256u);
                const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr +  0u) : hf_a3f_load_u(xr +  0u);
                const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr + 64u) : hf_a3f_load_u(xr + 64u);
                HVX_VectorPair p01 = hf_a3f_seq_f16_to_f32pair(a0);
                HVX_VectorPair p23 = hf_a3f_seq_f16_to_f32pair(a1);
                x0 = Q6_V_lo_W(p01); x1 = Q6_V_hi_W(p01);
                x2 = Q6_V_lo_W(p23); x3 = Q6_V_hi_W(p23);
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
        const float amax = hf_a3f_hmax_f32(vmax_abs);
        const float sa   = (amax > 1e-30f) ? (amax * (1.0f / 32767.0f)) : 1.0f;
        const float invs = (amax > 1e-30f) ? (32767.0f * hf_a3f_rcp_pos_f32(amax)) : 0.0f;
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
            hf_a3f_quant_4vec_u16_split(
                sp0[4u * b + 0u], sp0[4u * b + 1u], sp0[4u * b + 2u], sp0[4u * b + 3u],
                v_inv0, &l0, &h0);
        }
        if (v1_ok) {
            hf_a3f_quant_4vec_u16_split(
                sp1[4u * b + 0u], sp1[4u * b + 1u], sp1[4u * b + 2u], sp1[4u * b + 3u],
                v_inv1, &l1, &h1);
        }
        hf_a3f_store_cm_4rows_k128(t_base, b << 7, l0, h0, l1, h1);
    }
}

static __attribute__((noinline)) void hf_a3f_hvx_copy_meta_col(
    const hf_a3f_ctx_t *c, uint32_t ks, uint32_t col_tile
) {
    const uint32_t col0 = col_tile * 32u;
    const uint8_t *src_vh = c->pre_vh_ddr + ((size_t)ks * c->nt + col_tile) * 256u;
    const float   *src_sc = c->pre_sc_sh_ddr + (size_t)ks * c->N + col0;
    HVX_Vector v_lo = hf_a3f_load_u(src_vh + 0u);
    HVX_Vector v_hi = hf_a3f_load_u(src_vh + 128u);
    HVX_Vector v_sc = hf_a3f_load_u(src_sc);
#if (__HEXAGON_ARCH__ < 81)
    if (!c->meta_from_wcache) {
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
    HVX_Vector *vh = (HVX_Vector *)(c->vh_res[ks] + (size_t)col_tile * 256u);
    vh[0] = v_lo;
    vh[1] = v_hi;
    *(HVX_Vector *)(c->sc_sh + (size_t)ks * c->N + col0) = v_sc;
}

static __attribute__((noinline)) void hf_a3f_hvx_bake_bias_one_col(
    const hf_a3f_ctx_t *c, uint32_t ks, uint32_t n0, uint32_t j, uint32_t b_buf
) {
    const uint32_t col_tile = n0 + j;
    const uint32_t col0     = col_tile * 32u;
    HVX_Vector *vh = (HVX_Vector *)(c->vh_res[ks] + (size_t)col_tile * 256u);

    const HVX_Vector v_ones = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one  = Q6_V_vsplat_R(1);
    const size_t col_v = (size_t)c->kt_sub * 1024u;
    const HVX_Vector *vp = (const HVX_Vector *)(c->vb[b_buf] + (size_t)j * col_v);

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

    const HVX_Vector v_coh  = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(max_blk_l1, 1), max_blk_l1);
    const HVX_Vector v_sqf  = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(acc_sq), hf_a3f_vsplat_f32(1.0f));
    HVX_Vector v_rsq        = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5F375A86), Q6_Vw_vasr_VwR(v_sqf, 1));
    const HVX_Vector v_half = Q6_Vsf_vmpy_VsfVsf(v_sqf, hf_a3f_vsplat_f32(0.5f));
    const HVX_Vector v_1p5  = hf_a3f_vsplat_f32(1.5f);
    v_rsq = Q6_Vsf_vmpy_VsfVsf(v_rsq, Q6_Vsf_vsub_VsfVsf(v_1p5, Q6_Vsf_vmpy_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(v_rsq, v_rsq))));
    v_rsq = Q6_Vsf_vmpy_VsfVsf(v_rsq, Q6_Vsf_vsub_VsfVsf(v_1p5, Q6_Vsf_vmpy_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(v_rsq, v_rsq))));
    const HVX_Vector v_gaus = Q6_Vw_equals_Vsf(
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
    const HVX_Vector v_sc    = Q6_Vsf_vmpy_VsfVsf(hf_a3f_load_u(c->col_scale + col0), v_pow2r);

    *(HVX_Vector *)(c->sc_sh + (size_t)ks * c->N + col0) = v_sc;
    vh[0] = v_lo;
    vh[1] = v_hi;
    if (c->wcache_fill != NULL) {
        HVX_Vector *dvh = (HVX_Vector *)(c->wcache_fill->vh_ddr + ((size_t)ks * c->nt + col_tile) * 256u);
        dvh[0] = v_lo;
        dvh[1] = v_hi;
        *(HVX_Vector *)(c->wcache_fill->sc_sh_ddr + (size_t)ks * c->N + col0) = v_sc;
    }
}

static inline uint16_t *hf_a3f_ystage_slot_ptr(const hf_a3f_ctx_t *c, uint32_t sl) {
    if (c->use_vy_vtcm) return (uint16_t *)(c->vy + (size_t)sl * c->vy_slot_b);
    return c->y_stage_f16 + (size_t)sl * 32u * (size_t)c->N;
}

static __attribute__((noinline)) void hf_a3f_hvx_drain_one_unit(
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
    const bool     need_y   = (c->is_postnorm && !c->gate_only) ||
                              (c->k_splits > 1u && (c->c_is_f16 || c->c_is_bf16 || c->is_postnorm));
    uint16_t *y_tile = need_y ? hf_a3f_ystage_slot_ptr(c, ti) : NULL;

    const bool n0_even     = ((n0 & 1u) == 0u);
    const bool n_64        = ((N & 63u) == 0u);
    const bool yst_al      = (y_tile != NULL) && (((uintptr_t)y_tile & 127u) == 0u) && n_64 && n0_even;
    const bool dst_f32_al  = (((uintptr_t)c->op->va_c & 127u) == 0u);
    const bool dst_16_al   = (((uintptr_t)c->op->va_c & 127u) == 0u) && n_64 && n0_even;
    const bool xres_f32_al = (c->is_postnorm && c->gate_only && c->x_is_f32) &&
                             (((uintptr_t)c->op->va_b3 & 127u) == 0u);
    const bool xres_16_al  = (c->is_postnorm && c->gate_only && !c->x_is_f32) &&
                             (((uintptr_t)c->op->va_b3 & 127u) == 0u) && n_64 && n0_even;

    const float *sa_bank = c->row_sa[ks];
    const float *sc_bank = c->sc_sh + (size_t)ks * N;
    HVX_Vector vsa_r[4];
    for (uint32_t q = 0u; q < nv; ++q) {
        vsa_r[q] = hf_a3f_vsplat_f32(sa_bank[rm0 + q]);
    }
    for (uint32_t q = nv; q < 4u; ++q) vsa_r[q] = Q6_V_vzero();

    const uint8_t *vc_tile0 = c->vc[rb] + (size_t)pi_rel * (size_t)bn_cur * 2048u;
    HVX_Vector sq_s[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };

    for (uint32_t bj = 0u; bj < bn_cur; bj += 2u) {
        const bool has_b    = (bj + 1u < bn_cur);
        const uint32_t col0 = (n0 + bj) * 32u;
        const uint32_t col1 = col0 + 32u;
        HVX_Vector ra[4], rbv[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
        hf_a3f_unpack_2x1_rg4(vc_tile0 + (size_t)bj * 2048u, rg, ra);
        if (has_b) hf_a3f_unpack_2x1_rg4(vc_tile0 + (size_t)(bj + 1u) * 2048u, rg, rbv);

        const HVX_Vector sc0 = *(const HVX_Vector *)(sc_bank + col0);
        const HVX_Vector sc1 = has_b ? *(const HVX_Vector *)(sc_bank + col1) : Q6_V_vzero();
        const HVX_Vector ga  = (c->is_postnorm && c->gate_only && is_final)
                               ? hf_a3f_load_u(c->post_eff_w + col0) : Q6_V_vzero();
        const HVX_Vector gb  = (c->is_postnorm && c->gate_only && is_final && has_b)
                               ? hf_a3f_load_u(c->post_eff_w + col1) : Q6_V_vzero();

        for (uint32_t q = 0u; q < nv; ++q) {
            const uint32_t r = rm0 + q;
            const HVX_Vector vsa = vsa_r[q];
            HVX_Vector ya = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ra[q]),  Q6_Vsf_vmpy_VsfVsf(vsa, sc0));
            HVX_Vector yb = has_b
                          ? Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(rbv[q]), Q6_Vsf_vmpy_VsfVsf(vsa, sc1))
                          : Q6_V_vzero();

            uint16_t *dy = y_tile ? (y_tile + (size_t)(rg * 4u + q) * N + col0) : NULL;
            if (!is_first && dy) {
                if (has_b) {
                    const HVX_Vector pv = yst_al ? *(const HVX_Vector *)dy : hf_a3f_load_u(dy);
                    HVX_VectorPair prev = hf_a3f_seq_bf16_to_f32pair(pv);
                    ya = Q6_Vsf_vadd_VsfVsf(ya, Q6_V_lo_W(prev));
                    yb = Q6_Vsf_vadd_VsfVsf(yb, Q6_V_hi_W(prev));
                } else {
                    const bool safe_y128 = n_64 || (col0 + 64u <= N) || c->use_vy_vtcm;
                    HVX_VectorPair prev = hf_a3f_seq_bf16_to_f32pair(hf_a3f_load64_hvx(dy, safe_y128));
                    ya = Q6_Vsf_vadd_VsfVsf(ya, Q6_V_lo_W(prev));
                }
            }

            if (!is_final && dy) {
                if (has_b) {
                    const HVX_Vector ob = hf_a3f_f32pair_to_seq_bf16_rne(ya, yb);
                    if (yst_al) *(HVX_Vector *)dy = ob;
                    else        hf_a3f_store_u(dy, ob);
                } else {
                    hf_a3f_store64_hvx(dy, hf_a3f_f32pair_to_seq_bf16_rne(ya, Q6_V_vzero()));
                }
            } else if (c->is_postnorm) {
                if (c->gate_only) {
                    if (c->x_is_f32) {
                        const float *xr = (const float *)(uintptr_t)c->op->va_b3 + (size_t)r * N + col0;
                        float       *xo = (float *)(uintptr_t)c->op->va_c + (size_t)r * N + col0;
                        const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(
                            xres_f32_al ? *(const HVX_Vector *)(xr + 0u) : hf_a3f_load_u(xr + 0u),
                            Q6_Vsf_vmpy_VsfVsf(ga, ya)
                        );
                        if (dst_f32_al) *(HVX_Vector *)(xo + 0u) = o0;
                        else            hf_a3f_store_u(xo + 0u, o0);
                        if (has_b) {
                            const HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(
                                xres_f32_al ? *(const HVX_Vector *)(xr + 32u) : hf_a3f_load_u(xr + 32u),
                                Q6_Vsf_vmpy_VsfVsf(gb, yb)
                            );
                            if (dst_f32_al) *(HVX_Vector *)(xo + 32u) = o1;
                            else            hf_a3f_store_u(xo + 32u, o1);
                        }
                    } else if (c->x_is_bf16) {
                        const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * N + col0;
                        uint16_t       *xo = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N + col0;
                        if (has_b) {
                            const HVX_Vector xv = xres_16_al ? *(const HVX_Vector *)xr : hf_a3f_load_u(xr);
                            HVX_VectorPair xp = hf_a3f_seq_bf16_to_f32pair(xv);
                            const HVX_Vector ob = hf_a3f_f32pair_to_seq_bf16_rne(
                                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya)),
                                Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(gb, yb))
                            );
                            if (dst_16_al) *(HVX_Vector *)xo = ob;
                            else           hf_a3f_store_u(xo, ob);
                        } else {
                            const bool safe_x128 = (((size_t)r * N + col0 + 64u) <= (size_t)c->M * N);
                            HVX_VectorPair xp = hf_a3f_seq_bf16_to_f32pair(hf_a3f_load64_hvx(xr, safe_x128));
                            const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya));
                            hf_a3f_store64_hvx(xo, hf_a3f_f32pair_to_seq_bf16_rne(o0, Q6_V_vzero()));
                        }
                    } else {
                        const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * N + col0;
                        uint16_t       *xo = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N + col0;
                        if (has_b) {
                            const HVX_Vector xv = xres_16_al ? *(const HVX_Vector *)xr : hf_a3f_load_u(xr);
                            HVX_VectorPair xp = hf_a3f_seq_f16_to_f32pair(xv);
                            const HVX_Vector oh = hf_a3f_f32pair_to_seq_f16(
                                Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya)),
                                Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(gb, yb))
                            );
                            if (dst_16_al) *(HVX_Vector *)xo = oh;
                            else           hf_a3f_store_u(xo, oh);
                        } else {
                            const bool safe_x128 = (((size_t)r * N + col0 + 64u) <= (size_t)c->M * N);
                            HVX_VectorPair xp = hf_a3f_seq_f16_to_f32pair(hf_a3f_load64_hvx(xr, safe_x128));
                            const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya));
                            hf_a3f_store64_hvx(xo, hf_a3f_f32pair_to_seq_f16(o0, Q6_V_vzero()));
                        }
                    }
                } else if (dy) {
                    HVX_Vector p2 = Q6_Vsf_vmpy_VsfVsf(ya, ya);
                    if (has_b) p2 = Q6_Vsf_vadd_VsfVsf(p2, Q6_Vsf_vmpy_VsfVsf(yb, yb));
                    sq_s[q] = Q6_Vsf_vadd_VsfVsf(sq_s[q], p2);
                    if (has_b) {
                        const HVX_Vector ob = hf_a3f_f32pair_to_seq_bf16_rne(ya, yb);
                        if (yst_al) *(HVX_Vector *)dy = ob;
                        else        hf_a3f_store_u(dy, ob);
                    } else {
                        hf_a3f_store64_hvx(dy, hf_a3f_f32pair_to_seq_bf16_rne(ya, Q6_V_vzero()));
                    }
                }
            } else if (c->c_is_bf16) {
                uint16_t *xo = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N + col0;
                if (has_b) {
                    const HVX_Vector ob = hf_a3f_f32pair_to_seq_bf16_rne(ya, yb);
                    if (dst_16_al) *(HVX_Vector *)xo = ob;
                    else           hf_a3f_store_u(xo, ob);
                } else {
                    hf_a3f_store64_hvx(xo, hf_a3f_f32pair_to_seq_bf16_rne(ya, Q6_V_vzero()));
                }
            } else if (c->c_is_f16) {
                uint16_t *xo = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N + col0;
                if (has_b) {
                    const HVX_Vector oh = hf_a3f_f32pair_to_seq_f16(ya, yb);
                    if (dst_16_al) *(HVX_Vector *)xo = oh;
                    else           hf_a3f_store_u(xo, oh);
                } else {
                    hf_a3f_store64_hvx(xo, hf_a3f_f32pair_to_seq_f16(ya, Q6_V_vzero()));
                }
            } else {
                float *xo = (float *)(uintptr_t)c->op->va_c + (size_t)r * N + col0;
                if (!is_first) {
                    ya = Q6_Vsf_vadd_VsfVsf(dst_f32_al ? *(const HVX_Vector *)(xo + 0u) : hf_a3f_load_u(xo + 0u), ya);
                    if (has_b) {
                        yb = Q6_Vsf_vadd_VsfVsf(dst_f32_al ? *(const HVX_Vector *)(xo + 32u) : hf_a3f_load_u(xo + 32u), yb);
                    }
                }
                if (dst_f32_al) {
                    *(HVX_Vector *)(xo + 0u) = ya;
                    if (has_b) *(HVX_Vector *)(xo + 32u) = yb;
                } else {
                    hf_a3f_store_u(xo + 0u, ya);
                    if (has_b) hf_a3f_store_u(xo + 32u, yb);
                }
            }
        }
    }

    if (is_final && c->is_postnorm && !c->gate_only) {
        float *sq_bank = c->row_sq_s[rb & 1u];
        for (uint32_t q = 0u; q < nv; ++q) {
            sq_bank[rm0 + q] += hf_a3f_hsum_f32(sq_s[q]);
        }
    }
}

static __attribute__((noinline)) void hf_a3f_hvx_postnorm_tile_sub(
    const hf_a3f_ctx_t *c, uint32_t tile, uint32_t sub, uint32_t n_sub
) {
    const uint32_t N     = c->N;
    const float    inv_N = hf_a3f_rcp_pos_f32((float)N);
    const float   *ew    = c->post_eff_w;
    const uint32_t row0  = tile * 32u;
    const uint32_t nr    = HF_A3F_MIN(32u, c->M - row0);
    const uint32_t sl    = (uint32_t)c->tile_slot_lut[tile];
    const uint16_t *y_tile = hf_a3f_ystage_slot_ptr(c, sl);
    const bool     n_64  = ((N & 63u) == 0u);
    const bool     ew_al = (((uintptr_t)ew & 127u) == 0u);

    for (uint32_t r_in = sub; r_in < nr; r_in += n_sub) {
        const uint32_t r = row0 + r_in;
        const uint16_t *yr = y_tile + (size_t)r_in * N;
        const bool yr_al   = (((uintptr_t)yr & 127u) == 0u) && n_64;
        if (r_in + n_sub < nr) {
            if (!c->use_vy_vtcm) hf_a3f_l2fetch_1d(y_tile + (size_t)(r_in + n_sub) * N, N * 2u);
            const uint32_t nb = N * (c->x_is_f32 ? 4u : 2u);
            hf_a3f_l2fetch_1d((const uint8_t *)(uintptr_t)c->op->va_b3 + (size_t)(r + n_sub) * nb, nb);
        }

        const float sq_sum = c->row_sq_s[0][r] + c->row_sq_s[1][r];
        float inv_y = 0.0f;
        if (hf_a3f_isfinite_f32(sq_sum) && sq_sum >= 0.0f) {
            inv_y = hf_a3f_rsqrt_pos_f32(sq_sum * inv_N + c->post_eps);
            if (!hf_a3f_isfinite_f32(inv_y)) inv_y = 0.0f;
        }
        const HVX_Vector v_iy = hf_a3f_vsplat_f32(inv_y);

        if (c->x_is_f32) {
            const float *rr = (const float *)(uintptr_t)c->op->va_b3 + (size_t)r * N;
            float       *dr = (float *)(uintptr_t)c->op->va_c + (size_t)r * N;
            const bool rr_al = (((uintptr_t)rr & 127u) == 0u);
            const bool dr_al = (((uintptr_t)dr & 127u) == 0u);
            uint32_t col = 0u;
            for (; col + 64u <= N; col += 64u) {
                HVX_VectorPair yp = hf_a3f_seq_bf16_to_f32pair(yr_al ? *(const HVX_Vector *)(yr + col) : hf_a3f_load_u(yr + col));
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col +  0u) : hf_a3f_load_u(ew + col +  0u);
                const HVX_Vector e1 = ew_al ? *(const HVX_Vector *)(ew + col + 32u) : hf_a3f_load_u(ew + col + 32u);
                const HVX_Vector x0 = rr_al ? *(const HVX_Vector *)(rr + col +  0u) : hf_a3f_load_u(rr + col +  0u);
                const HVX_Vector x1 = rr_al ? *(const HVX_Vector *)(rr + col + 32u) : hf_a3f_load_u(rr + col + 32u);
                const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                const HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(x1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(yp), v_iy), e1));
                if (dr_al) {
                    *(HVX_Vector *)(dr + col +  0u) = o0;
                    *(HVX_Vector *)(dr + col + 32u) = o1;
                } else {
                    hf_a3f_store_u(dr + col +  0u, o0);
                    hf_a3f_store_u(dr + col + 32u, o1);
                }
            }
            if (col < N) {
                const bool safe_y128 = n_64 || c->use_vy_vtcm;
                HVX_VectorPair yp = hf_a3f_seq_bf16_to_f32pair(hf_a3f_load64_hvx(yr + col, safe_y128));
                const HVX_Vector x0 = rr_al ? *(const HVX_Vector *)(rr + col) : hf_a3f_load_u(rr + col);
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col) : hf_a3f_load_u(ew + col);
                const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                if (dr_al) *(HVX_Vector *)(dr + col) = o0;
                else       hf_a3f_store_u(dr + col, o0);
            }
        } else {
            const uint16_t *rr = (const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * N;
            uint16_t       *dr = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N;
            const bool rr_al = (((uintptr_t)rr & 127u) == 0u) && n_64;
            const bool dr_al = (((uintptr_t)dr & 127u) == 0u) && n_64;
            const bool x_bf16 = c->x_is_bf16;
            uint32_t col = 0u;
            for (; col + 64u <= N; col += 64u) {
                HVX_VectorPair yp = hf_a3f_seq_bf16_to_f32pair(yr_al ? *(const HVX_Vector *)(yr + col) : hf_a3f_load_u(yr + col));
                const HVX_Vector xv = rr_al ? *(const HVX_Vector *)(rr + col) : hf_a3f_load_u(rr + col);
                HVX_VectorPair xp = x_bf16 ? hf_a3f_seq_bf16_to_f32pair(xv) : hf_a3f_seq_f16_to_f32pair(xv);
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col +  0u) : hf_a3f_load_u(ew + col +  0u);
                const HVX_Vector e1 = ew_al ? *(const HVX_Vector *)(ew + col + 32u) : hf_a3f_load_u(ew + col + 32u);
                const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                const HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(yp), v_iy), e1));
                const HVX_Vector oh = x_bf16 ? hf_a3f_f32pair_to_seq_bf16_rne(o0, o1)
                                             : hf_a3f_f32pair_to_seq_f16(o0, o1);
                if (dr_al) *(HVX_Vector *)(dr + col) = oh;
                else       hf_a3f_store_u(dr + col, oh);
            }
            if (col < N) {
                const bool safe_y128 = n_64 || c->use_vy_vtcm;
                const bool safe_x128 = (((size_t)r * N + col + 64u) <= (size_t)c->M * N);
                HVX_VectorPair yp = hf_a3f_seq_bf16_to_f32pair(hf_a3f_load64_hvx(yr + col, safe_y128));
                const HVX_Vector tx = hf_a3f_load64_hvx(rr + col, safe_x128);
                HVX_VectorPair xp = x_bf16 ? hf_a3f_seq_bf16_to_f32pair(tx) : hf_a3f_seq_f16_to_f32pair(tx);
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col) : hf_a3f_load_u(ew + col);
                const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                hf_a3f_store64_hvx(dr + col, x_bf16 ? hf_a3f_f32pair_to_seq_bf16_rne(o0, Q6_V_vzero())
                                                    : hf_a3f_f32pair_to_seq_f16(o0, Q6_V_vzero()));
            }
        }
    }
}

static inline void hf_a3f_start_chunk_dma_ith0(
    hf_a3f_ctx_t *c, uint32_t gch, uint32_t ks, uint32_t ch,
    uint32_t *dma_cnt, bool *dma_inflight
) {
    const uint32_t b_buf  = gch & 1u;
    const uint32_t n0     = ch * c->bn;
    const uint32_t bn_cur = HF_A3F_MIN(c->bn, c->nt - n0);
    const size_t   col_v  = (size_t)c->kt_sub * 1024u;
    const size_t   col_d  = c->w_ksplit_major ? col_v : ((size_t)c->kt * 1024u);
    const uint8_t *w_base = c->w_ksplit_major
                          ? (c->w_i8 + (size_t)ks * (size_t)c->nt * col_v)
                          : (c->w_i8 + (size_t)ks * col_v);

    c->weight_ddr_bytes += (uint64_t)bn_cur * (uint64_t)col_v;
    const bool is_contig = (c->k_splits == 1u) || c->w_ksplit_major;

    if (c->use_hw_dma) {
        hf_a3f_hw_dma_begin(dma_cnt);
        if (is_contig) {
            const uint8_t *src = w_base + (size_t)n0 * col_v;
            hf_a3f_hw_dma_push(c->dma_ring, dma_cnt, c->vb[b_buf], src,
                               (size_t)bn_cur * col_v, 1u, HF_A3F_DMA_RING_CAP);
        } else {
            for (uint32_t j = 0u; j < bn_cur; ++j) {
                const uint32_t rem_cols = bn_cur - j;
                const uint32_t avail    = (HF_A3F_DMA_RING_CAP > *dma_cnt)
                                        ? (HF_A3F_DMA_RING_CAP - *dma_cnt) : 0u;
                const uint32_t budget   = hf_a3f_udiv32(avail, rem_cols);
                const uint8_t *src      = w_base + (size_t)(n0 + j) * col_d;
                uint8_t       *dst      = c->vb[b_buf] + (size_t)j * col_v;
                hf_a3f_hw_dma_push(c->dma_ring, dma_cnt, dst, src, col_v, 1u,
                                   (budget > 0u) ? budget : 1u);
            }
        }
        hf_a3f_hw_dma_commit(c->dma_ring, c->dma_dummy, dma_cnt);
        *dma_inflight = (*dma_cnt > 0u);
        if (!*dma_inflight) {
            hf_a3f_syncht();
            atomic_store_explicit(&c->dma_done_gch, gch + 1u, memory_order_release);
        }
        return;
    }

    if (is_contig) {
        const uint8_t *src = w_base + (size_t)n0 * col_v;
        if (c->env->dma_copy_1d) {
            (void)c->env->dma_copy_1d(c->env, 0u, 1u, c->vb[b_buf], src, (size_t)bn_cur * col_v, false);
        } else {
            memcpy(c->vb[b_buf], src, (size_t)bn_cur * col_v);
        }
    } else {
        for (uint32_t j = 0u; j < bn_cur; ++j) {
            const uint8_t *src = w_base + (size_t)(n0 + j) * col_d;
            uint8_t       *dst = c->vb[b_buf] + (size_t)j * col_v;
            if (c->env->dma_copy_1d) {
                (void)c->env->dma_copy_1d(c->env, 0u, 1u, dst, src, col_v, false);
            } else {
                memcpy(dst, src, col_v);
            }
        }
    }
    hf_a3f_syncht();
    *dma_inflight = false;
    atomic_store_explicit(&c->dma_done_gch, gch + 1u, memory_order_release);
}

static inline void hf_a3f_service_dma_ith0(
    hf_a3f_ctx_t *c, uint32_t *dma_issued_gch, uint32_t *dma_ks, uint32_t *dma_ch,
    bool *dma_inflight, uint32_t *dma_cnt
) {
    if (*dma_inflight) {
        if (hf_a3f_hw_dma_poll_done(c->dma_ring, dma_cnt)) {
            *dma_inflight = false;
            atomic_store_explicit(&c->dma_done_gch, *dma_issued_gch, memory_order_release);
        }
    }
    if (!*dma_inflight && *dma_issued_gch < c->total_gch) {
        const uint32_t next_gch = *dma_issued_gch;
        const bool buf_free = (next_gch < 2u) ||
                              (atomic_load_explicit(&c->hmx_chunk_done, memory_order_acquire) >= (next_gch - 1u));
        if (buf_free) {
            const uint32_t cur_ks = *dma_ks;
            const uint32_t cur_ch = *dma_ch;
            (*dma_issued_gch)++;
            if (++(*dma_ch) == c->n_chunks) {
                *dma_ch = 0u;
                if (++(*dma_ks) == c->k_splits) *dma_ks = 0u;
            }
            hf_a3f_start_chunk_dma_ith0(c, next_gch, cur_ks, cur_ch, dma_cnt, dma_inflight);
        }
    }
}

static inline bool hf_a3f_try_pack_one_unit(hf_a3f_ctx_t *c, uint32_t ith, bool urgent_only) {
    unsigned int u = atomic_load_explicit(&c->next_pack_u, memory_order_acquire);
    if (u >= c->total_pack_u) return false;
    const uint32_t gti = u >> 3;
    const uint32_t s   = (uint32_t)c->ts_s[gti];
    if (urgent_only) {
        const uint32_t cur_s = atomic_load_explicit(&c->hmx_cur_step, memory_order_acquire);
        if (s > cur_s) return false;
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
    hf_a3f_hvx_pack_one_rg(c, ith, s, ks, tile, sl, 2u * pu + 0u);
    hf_a3f_hvx_pack_one_rg(c, ith, s, ks, tile, sl, 2u * pu + 1u);
    hf_a3f_syncht();
    if (atomic_fetch_add_explicit(&c->va_gti_done[gti], 1u, memory_order_acq_rel) + 1u == 8u) {
        atomic_store_explicit(&c->va_ready_step[sl], s + 1u, memory_order_release);
    }
    return true;
}

static __attribute__((noinline)) void hf_a3f_hvx_wave_worker(uint32_t ith, uint32_t nth, void *arg) {
    (void)nth;
    hf_a3f_ctx_t *c = (hf_a3f_ctx_t *)arg;
    const bool do_postnorm_fin = c->is_postnorm && !c->gate_only;
    const bool track_non_pn_y  = (!do_postnorm_fin) && (c->weight_passes > 1u) &&
                                 (c->k_splits > 1u && (c->c_is_f16 || c->c_is_bf16 || c->is_postnorm));
    const uint32_t total_meta_cols = c->k_splits * c->nt;

    uint32_t cur_bgch       = 0u;
    uint32_t cur_bks        = 0u;
    uint32_t cur_bch        = 0u;
    uint32_t dma_issued_gch = 0u;
    uint32_t dma_ks         = 0u;
    uint32_t dma_ch         = 0u;
    uint32_t dma_cnt        = 0u;
    bool     dma_inflight   = false;
    uint32_t fin_hint       = 0u;

    for (;;) {
        bool did_work = false;

        if (ith == 0u) {
            hf_a3f_service_dma_ith0(c, &dma_issued_gch, &dma_ks, &dma_ch, &dma_inflight, &dma_cnt);
        }

        if (c->has_prebaked_meta &&
            atomic_load_explicit(&c->meta_loaded, memory_order_acquire) == 0u) {
            const uint32_t mc = atomic_fetch_add_explicit(&c->meta_next_col, 1u, memory_order_relaxed);
            if (mc < total_meta_cols) {
                uint32_t mks = 0u, mct = mc;
                while (mct >= c->nt) { mct -= c->nt; ++mks; }
                hf_a3f_hvx_copy_meta_col(c, mks, mct);
                hf_a3f_syncht();
                if (atomic_fetch_sub_explicit(&c->meta_rem, 1u, memory_order_acq_rel) == 1u) {
                    atomic_store_explicit(&c->meta_loaded, 1u, memory_order_release);
                }
                continue;
            }
        }

        if (!c->has_prebaked_meta && cur_bgch < c->wave0_bias_gch &&
            atomic_load_explicit(&c->dma_done_gch, memory_order_acquire) > cur_bgch) {
            const uint32_t n0     = cur_bch * c->bn;
            const uint32_t bn_cur = HF_A3F_MIN(c->bn, c->nt - n0);
            const uint32_t j      = atomic_fetch_add_explicit(&c->bias_next_j[cur_bgch], 1u, memory_order_relaxed);
            if (j < bn_cur) {
                hf_a3f_hvx_bake_bias_one_col(c, cur_bks, n0, j, cur_bgch & 1u);
                hf_a3f_syncht();
                if (atomic_fetch_sub_explicit(&c->bias_rem[cur_bgch], 1u, memory_order_acq_rel) == 1u) {
                    atomic_store_explicit(&c->bias_ready[cur_bgch], 1u, memory_order_release);
                }
                continue;
            }
            cur_bgch++;
            if (++cur_bch == c->n_chunks) { cur_bch = 0u; cur_bks++; }
            continue;
        }

        for (uint32_t rb = 0u; rb < 2u; ++rb) {
            hf_a3f_vc_job_t *jb = &c->vc_job[rb];
            unsigned int st = atomic_load_explicit(&jb->state, memory_order_acquire);
            const uint32_t seq = (uint32_t)(st >> 12);
            const uint32_t u   = (uint32_t)(st & 0xFFFu);
            if (seq != 0u && u < jb->nunits) {
                if (atomic_compare_exchange_weak_explicit(
                        &jb->state, &st, st + 1u, memory_order_acq_rel, memory_order_relaxed)) {
                    hf_a3f_hvx_drain_one_unit(c, jb, u);
                    if (atomic_fetch_sub_explicit(&jb->rem, 1u, memory_order_acq_rel) == 1u) {
                        hf_a3f_syncht();
                        if (jb->ks + 1u == c->k_splits && (do_postnorm_fin || track_non_pn_y)) {
                            for (uint32_t k = 0u; k < jb->cnt; ++k) {
                                const uint32_t tile = jb->w_base + jb->pi0 + k;
                                const uint32_t cd = atomic_fetch_add_explicit(&c->tile_ch_done[tile], 1u, memory_order_acq_rel) + 1u;
                                if (cd == c->n_chunks) {
                                    if (do_postnorm_fin) {
                                        atomic_store_explicit(&c->tile_fin_state[tile], 0u, memory_order_release);
                                        atomic_fetch_add_explicit(&c->fin_ready_cnt, 1u, memory_order_release);
                                    } else {
                                        const uint32_t sl = (uint32_t)c->tile_slot_lut[tile];
                                        const uint32_t tw = (uint32_t)c->tile_wave_lut[tile];
                                        atomic_store_explicit(&c->vy_slot_wave[sl], tw + 1u, memory_order_release);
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
                   atomic_load_explicit(&c->tile_fin_done[fin_hint], memory_order_acquire) >= 2u) {
                ++fin_hint;
            }
            for (uint32_t t = fin_hint; t < c->mt32; ++t) {
                unsigned int fs = atomic_load_explicit(&c->tile_fin_state[t], memory_order_acquire);
                if (fs >= 2u) continue;
                if (atomic_compare_exchange_weak_explicit(
                        &c->tile_fin_state[t], &fs, fs + 1u, memory_order_acq_rel, memory_order_relaxed)) {
                    hf_a3f_hvx_postnorm_tile_sub(c, t, fs, 2u);
                    hf_a3f_syncht();
                    if (atomic_fetch_add_explicit(&c->tile_fin_done[t], 1u, memory_order_acq_rel) + 1u == 2u) {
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

        if (hf_a3f_try_pack_one_unit(c, ith, true)) continue;

        if (hf_a3f_try_pack_one_unit(c, ith, false)) continue;

        if (atomic_load_explicit(&c->hmx_all_done, memory_order_acquire) != 0u &&
            atomic_load_explicit(&c->vc_job[0].state, memory_order_acquire) == 0u &&
            atomic_load_explicit(&c->vc_job[1].state, memory_order_acquire) == 0u &&
            (!do_postnorm_fin || atomic_load_explicit(&c->fin_done_cnt, memory_order_acquire) >= c->mt32) &&
            (ith != 0u || (!dma_inflight && dma_issued_gch >= c->total_gch))) {
            break;
        }
        hf_a3f_pause();
    }

    if (ith == 0u && (dma_inflight || dma_cnt > 0u)) {
        hf_a3f_hw_dma_wait(&dma_cnt);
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

static __attribute__((noinline)) void hf_a3f_hmx_exec_microbatch(
    const hf_a3f_ctx_t *c, uint32_t ks, uint32_t n0,
    uint32_t pi0, uint32_t cnt, uint32_t bn_cur, uint32_t b_buf, uint32_t rb
) {
    const size_t   col_b     = (size_t)c->kt_sub * 1024u;
    const uint32_t total_ops = cnt * bn_cur;
    const bool     do_swap   = c->use_swap && (total_ops >= 2u);
    const uint8_t *vh_ks     = c->vh_res[ks];

    if (do_swap) {
        asm volatile("mxclracc\n mxswapacc\n mxclracc\n mxswapacc\n" ::: "memory");
    } else {
        asm volatile("mxclracc\n" ::: "memory");
    }

    for (uint32_t pj = 0u; pj < bn_cur; ++pj) {
        const uint8_t *bp   = c->vb[b_buf] + (size_t)pj * col_b;
        const uint8_t *vh_p = vh_ks + (size_t)(n0 + pj) * 256u;
        for (uint32_t pi_rel = 0u; pi_rel < cnt; ++pi_rel) {
            const uint8_t *ap = c->va + (size_t)(pi0 + pi_rel) * c->va_slot_b;
            uint8_t       *ct = c->vc[rb] + ((size_t)pi_rel * (size_t)bn_cur + (size_t)pj) * 2048u;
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
    if (do_swap && ((total_ops & 1u) != 0u)) {
        asm volatile("mxswapacc\n" ::: "memory");
    }
    hf_a3f_syncht();
}

static __attribute__((noinline)) void hf_a3f_hmx_wave_worker(void *arg) {
    hf_a3f_ctx_t *c = (hf_a3f_ctx_t *)arg;
    const uint32_t n_chunks = c->n_chunks;
    const uint32_t vc_m     = c->vc_m;
    const bool     need_y   = (c->is_postnorm && !c->gate_only) ||
                              (c->k_splits > 1u && (c->c_is_f16 || c->c_is_bf16 || c->is_postnorm));
    const bool     need_vy_guard = need_y && (c->weight_passes > 1u);
    uint32_t gch    = 0u;
    uint32_t vc_seq = 1u;
    uint32_t rb     = 0u;

    for (uint32_t w = 0u; w < c->weight_passes; ++w) {
        const uint32_t w_base  = w * c->slots32;
        const uint32_t n_tiles = HF_A3F_MIN(c->slots32, c->mt32 - w_base);

        for (uint32_t ks = 0u; ks < c->k_splits; ++ks) {
            const uint32_t s = w * c->k_splits + ks;
            atomic_store_explicit(&c->hmx_cur_step, s, memory_order_release);

            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                const uint32_t b_cur  = gch & 1u;
                const uint32_t n0     = ch * c->bn;
                const uint32_t bn_cur = HF_A3F_MIN(c->bn, c->nt - n0);

                if (c->has_prebaked_meta) {
                    while (atomic_load_explicit(&c->dma_done_gch, memory_order_acquire) <= gch ||
                           atomic_load_explicit(&c->meta_loaded, memory_order_acquire) == 0u) {
                        hf_a3f_pause();
                    }
                } else if (w == 0u) {
                    while (atomic_load_explicit(&c->bias_ready[gch], memory_order_acquire) == 0u) {
                        hf_a3f_pause();
                    }
                } else {
                    while (atomic_load_explicit(&c->dma_done_gch, memory_order_acquire) <= gch) {
                        hf_a3f_pause();
                    }
                }

                uint32_t pi0 = 0u;
                while (pi0 < n_tiles) {
                    if (ch == 0u) {
                        while (atomic_load_explicit(&c->va_ready_step[pi0], memory_order_acquire) <= s) {
                            hf_a3f_pause();
                        }
                        if (need_vy_guard && ks == 0u && w > 0u) {
                            while (atomic_load_explicit(&c->vy_slot_wave[pi0], memory_order_acquire) < w) {
                                hf_a3f_pause();
                            }
                        }
                    }

                    const uint32_t max_cnt = (ch == 0u && pi0 == 0u) ? HF_A3F_MIN(2u, vc_m) : vc_m;
                    uint32_t cnt = 1u;
                    while (cnt < max_cnt && (pi0 + cnt) < n_tiles) {
                        if (ch == 0u) {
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

                    hf_a3f_hmx_exec_microbatch(c, ks, n0, pi0, cnt, bn_cur, b_cur, rb);

                    if (ch + 1u == n_chunks) {
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            atomic_store_explicit(&c->va_slot_step[pi0 + k], s + 1u, memory_order_release);
                        }
                    }

                    hf_a3f_vc_job_t *jb = &c->vc_job[rb];
                    jb->s      = s;
                    jb->w      = w;
                    jb->ks     = ks;
                    jb->w_base = w_base;
                    jb->ch     = ch;
                    jb->n0     = n0;
                    jb->bn_cur = bn_cur;
                    jb->pi0    = pi0;
                    jb->cnt    = cnt;
                    jb->rb     = rb;
                    jb->nunits = cnt * 8u;
                    atomic_store_explicit(&jb->rem, jb->nunits, memory_order_relaxed);
                    atomic_store_explicit(&jb->state, ((vc_seq++) << 12), memory_order_release);
                    rb ^= 1u;
                    pi0 += cnt;
                }

                gch++;
                atomic_store_explicit(&c->hmx_chunk_done, gch, memory_order_release);
            }
        }
    }

    atomic_store_explicit(&c->hmx_all_done, 1u, memory_order_release);
}

typedef struct {
    hf_a3f_ctx_t   *c;
    uint32_t        s;
    uint32_t        w;
    uint32_t        ks;
    uint32_t        ch;
    uint32_t        n0;
    uint32_t        bn_cur;
    uint32_t        b_cur;
    uint32_t        pi0;
    uint32_t        cnt;
    uint32_t        rb;
    hf_a3f_vc_job_t jb;
} hf_a3f_coop_arg_t;

static __attribute__((noinline)) void hf_a3f_coop_meta_fn(uint32_t ith, uint32_t nth, void *arg) {
    const hf_a3f_ctx_t *c = (const hf_a3f_ctx_t *)arg;
    const uint32_t total = c->k_splits * c->nt;
    for (uint32_t mc = ith; mc < total; mc += nth) {
        uint32_t mks = 0u, mct = mc;
        while (mct >= c->nt) { mct -= c->nt; ++mks; }
        hf_a3f_hvx_copy_meta_col(c, mks, mct);
    }
    hf_a3f_syncht();
}

static __attribute__((noinline)) void hf_a3f_coop_pack_fn(uint32_t ith, uint32_t nth, void *arg) {
    hf_a3f_coop_arg_t *ca = (hf_a3f_coop_arg_t *)arg;
    const hf_a3f_ctx_t *c = ca->c;
    const uint32_t total_rgs = c->cur_n_tiles * 16u;
    for (uint32_t prg = ith; prg < total_rgs; prg += nth) {
        const uint32_t ti = prg >> 4;
        hf_a3f_hvx_pack_one_rg(c, ith, ca->s, ca->ks, c->cur_w_base + ti, ti, prg & 15u);
    }
    hf_a3f_syncht();
}

static __attribute__((noinline)) void hf_a3f_coop_dma_bias_fn(uint32_t ith, uint32_t nth, void *arg) {
    hf_a3f_coop_arg_t *ca = (hf_a3f_coop_arg_t *)arg;
    if (ith == 0u) {
        uint32_t dma_cnt = 0u;
        bool dma_inflight = false;
        hf_a3f_start_chunk_dma_ith0(ca->c, ca->ch, ca->ks, ca->ch, &dma_cnt, &dma_inflight);
        if (dma_inflight || dma_cnt > 0u) hf_a3f_hw_dma_wait(&dma_cnt);
    }
    if (!ca->c->has_prebaked_meta && ca->w == 0u) {
        if (nth == 1u) {
            for (uint32_t j = 0u; j < ca->bn_cur; ++j) {
                hf_a3f_hvx_bake_bias_one_col(ca->c, ca->ks, ca->n0, j, ca->b_cur);
            }
        } else if (ith == 0u) {
            for (uint32_t j = 0u; j < ca->bn_cur; ++j) {
                hf_a3f_hvx_bake_bias_one_col(ca->c, ca->ks, ca->n0, j, ca->b_cur);
            }
        }
    }
    hf_a3f_syncht();
}

static __attribute__((noinline)) void hf_a3f_coop_hmx_fn(void *arg) {
    const hf_a3f_coop_arg_t *ca = (const hf_a3f_coop_arg_t *)arg;
    hf_a3f_hmx_exec_microbatch(ca->c, ca->ks, ca->n0, ca->pi0, ca->cnt, ca->bn_cur, ca->b_cur, ca->rb);
}

static __attribute__((noinline)) void hf_a3f_coop_drain_fn(uint32_t ith, uint32_t nth, void *arg) {
    const hf_a3f_coop_arg_t *ca = (const hf_a3f_coop_arg_t *)arg;
    for (uint32_t u = ith; u < ca->jb.nunits; u += nth) {
        hf_a3f_hvx_drain_one_unit(ca->c, &ca->jb, u);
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
    if (c->has_prebaked_meta) {
        env->run_hvx(env, hf_a3f_coop_meta_fn, c);
    }
    uint32_t job_idx = 0u;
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
                ca.ch     = ch;
                ca.n0     = ch * c->bn;
                ca.bn_cur = HF_A3F_MIN(c->bn, c->nt - ca.n0);
                ca.b_cur  = ch & 1u;
                env->run_hvx(env, hf_a3f_coop_dma_bias_fn, &ca);
                for (uint32_t pi0 = 0u; pi0 < c->cur_n_tiles; pi0 += c->vc_m) {
                    ca.pi0 = pi0;
                    ca.cnt = HF_A3F_MIN(c->vc_m, c->cur_n_tiles - pi0);
                    ca.rb  = job_idx & 1u;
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
                    ca.jb.ch     = ch;
                    ca.jb.n0     = ca.n0;
                    ca.jb.bn_cur = ca.bn_cur;
                    ca.jb.pi0    = pi0;
                    ca.jb.cnt    = ca.cnt;
                    ca.jb.rb     = ca.rb;
                    ca.jb.nunits = ca.cnt * 8u;
                    env->run_hvx(env, hf_a3f_coop_drain_fn, &ca);
                    job_idx++;
                }
            }
        }
        if (c->is_postnorm && !c->gate_only) {
            env->run_hvx(env, hf_a3f_coop_postnorm_fn, c);
        }
    }
}

static __attribute__((noinline)) int hf_a3_dualu8_fast_run(
    hf_env_t *env, const hf_op_desc_t *op, hf_op_stats_t *st
) {
    if (!env || !op || op->weight_fmt != HF_FMT_HWDEC_DUALU8_CVT2X1) {
        return HF_A3F_DISPATCH_PASSTHROUGH;
    }
    if (op->op_id != HF_OP_GEMM_HETERO &&
        op->op_id != HF_OP_V6X_OUT_RES_FUSED &&
        op->op_id != HF_OP_V6X_W2_POSTNORM_FUSED) {
        return HF_A3F_DISPATCH_PASSTHROUGH;
    }

    const uint32_t M = op->m, N = op->n, K = op->k;
    if (!M || !N || !K || M > HF_A3F_MAX_ROWS || N > HF_A3F_MAX_N || K > HF_A3F_MAX_K) return -230;
    if ((N & 31u) != 0u || (K & 127u) != 0u || !op->va_a || !op->va_b || !op->va_scale || !op->va_c) return -231;
    if (env->n_hvx == 0u || env->n_hvx > HF_A3F_MAX_W) return -237;
    if (hf_a3f_scratch_ensure() != 0) return -234;

    hf_a3f_ctx_t *c = hf_a3f_g_scr.ctx;
    memset(c, 0, sizeof(*c));
    c->env         = env;
    c->op          = op;
    c->M           = M;
    c->N           = N;
    c->K           = K;
    c->mt32        = (M + 31u) >> 5;
    c->nt          = N >> 5;
    c->kt          = K >> 5;
    c->dma_ring    = hf_a3f_g_scr.dma_ring;
    c->dma_dummy   = hf_a3f_g_scr.dma_dummy;
    c->rot_f32     = hf_a3f_g_scr.rot_f32;
    c->row_sa[0]   = hf_a3f_g_scr.row_sa0;
    c->row_sa[1]   = hf_a3f_g_scr.row_sa1;
    c->row_sq_s[0] = hf_a3f_g_scr.row_sq_s0;
    c->row_sq_s[1] = hf_a3f_g_scr.row_sq_s1;
    c->sc_sh       = hf_a3f_g_scr.sc_sh;

    const uint32_t plan_flags = hf_v6x_get_plan_flags(op);
    uint32_t force_slots = hf_v6x_get_force_slots(op);
    uint32_t force_bn    = hf_v6x_get_force_bn(op);
    uint32_t force_vc_m  = 0u;

    uint32_t req_ks = (K > 12288u && (((K >> 1) & 127u) == 0u) && op->param[2] != 1u) ? 2u : 1u;
    if ((plan_flags & HF_V6X_PLAN_KSPLIT2) != 0u && (((K >> 1) & 127u) == 0u)) {
        req_ks = 2u;
    }
    if ((op->param[2] == 1u || op->param[2] == 2u) &&
        ((hf_a3f_udiv32(K, op->param[2]) & 127u) == 0u)) {
        req_ks = op->param[2];
    }

    if (op->va_lut != 0u && op->size_lut >= sizeof(hf_a3_dualu8_meta_t)) {
        hf_a3_dualu8_meta_t am;
        memcpy(&am, (const void *)(uintptr_t)op->va_lut, sizeof(am));
        if (am.magic == HF_A3_ABI_MAGIC && am.version == HF_A3_ABI_VERSION) {
            if (am.k_split == 1u || am.k_split == 2u) {
                const uint32_t kp = hf_a3f_udiv32(K, am.k_split);
                if (kp * am.k_split == K && (kp & 127u) == 0u) req_ks = am.k_split;
            }
            if (am.force_slots > 0u) force_slots = am.force_slots;
            if (am.force_bn    > 0u) force_bn    = am.force_bn;
            if (am.force_vc_m  > 0u) force_vc_m  = am.force_vc_m;
            if ((am.flags & HF_A3_FLAG_W_KSPLIT_MAJOR) != 0u) c->w_ksplit_major = true;
            if (am.va_meta != 0u && am.a3_op == HF_A3_OP_3A1_CVT_2X1) {
                const size_t vh_end = (size_t)am.offset_vh    + (size_t)req_ks * (size_t)c->nt * 256u;
                const size_t sc_end = (size_t)am.offset_sc_sh + (size_t)req_ks * (size_t)N * sizeof(float);
                if ((size_t)am.size_meta >= vh_end && (size_t)am.size_meta >= sc_end) {
                    c->has_prebaked_meta = true;
                    c->meta_from_wcache  = false;
                    c->pre_vh_ddr        = (const uint8_t *)(uintptr_t)(am.va_meta + am.offset_vh);
                    c->pre_sc_sh_ddr     = (const float *)(uintptr_t)(am.va_meta + am.offset_sc_sh);
                }
            }
        }
    }

    c->k_splits = req_ks;
    c->k_sub    = hf_a3f_udiv32(K, req_ks);
    c->kt_sub   = c->k_sub >> 5;

    c->is_postnorm = (op->op_id == HF_OP_V6X_OUT_RES_FUSED || op->op_id == HF_OP_V6X_W2_POSTNORM_FUSED);
    c->gate_only   = c->is_postnorm && ((op->flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u);
    c->a_is_f32    = ((op->flags & HF_FLAG_A_IS_F32) != 0u);
    if (op->op_id == HF_OP_V6X_W2_POSTNORM_FUSED) {
        c->a_is_bf16_rot = (!c->a_is_f32) && ((op->flags & HF_FLAG_A_IS_F16_EXPLICIT) == 0u);
    } else {
        c->a_is_bf16_rot = (!c->a_is_f32) && ((op->flags & HF_FLAG_A_IS_BF16_ROT) != 0u);
    }
    c->x_is_f32  = c->is_postnorm && ((op->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
    c->x_is_bf16 = c->is_postnorm && (!c->x_is_f32) && ((op->flags & HF_FLAG_V6X_X_IS_BF16) != 0u);
    c->c_is_bf16 = (!c->is_postnorm) && ((op->flags & HF_FLAG_EXT_QKV_BF16) != 0u);
    c->c_is_f16  = (!c->is_postnorm) && (!c->c_is_bf16) &&
                   (((op->flags & HF_FLAG_EXT_C_IS_F16) != 0u) || ((op->flags & HF_FLAG_C_IS_F32) == 0u));
    c->use_h32   = (op->rot_mode == HF_ROT_FWHT32) && ((op->flags & HF_FLAG_A_PREROTATED) == 0u);
    c->use_swap  = ((op->flags & HF_FLAG_USE_SWAPACC) != 0u);
#if defined(HF_ON_QURT)
    c->use_hw_dma = ((op->flags & HF_FLAG_USE_DMA_B) != 0u);
#else
    c->use_hw_dma = false;
#endif

    c->w_i8        = (const uint8_t *)(uintptr_t)op->va_b;
    c->col_scale   = (const float *)(uintptr_t)op->va_scale;
    c->eff_wf      = (((op->flags & HF_FLAG_HAS_FOLD) != 0u) && op->va_fold != 0u)
                   ? (const float *)(uintptr_t)op->va_fold : NULL;
    c->y_stage_f16 = (op->va_b2 != 0u) ? (uint16_t *)(uintptr_t)op->va_b2 : NULL;
    if (c->a_is_bf16_rot && hf_desc_get_aux_va1(op) != 0u) {
        c->a_row_minmax = (const float *)(uintptr_t)hf_desc_get_aux_va1(op);
    }
    if (c->is_postnorm) {
        c->post_eff_w = (const float *)(uintptr_t)hf_desc_get_aux_va0(op);
        c->post_eps   = (op->param[0] != 0u) ? hf_a3f_u32_to_f32(op->param[0]) : 1e-5f;
        if (!op->va_b3 || !c->post_eff_w) return -232;
    }

    if (!c->has_prebaked_meta && ((op->flags & HF_FLAG_B_STATIC) != 0u)) {
        bool wc_hit = false;
        hf_a3f_wcache_entry_t *wc = hf_a3f_wcache_lookup_or_alloc(
            c->w_i8, c->col_scale, N, K, c->k_splits, c->w_ksplit_major, &wc_hit
        );
        if (wc != NULL) {
            if (wc_hit) {
                c->has_prebaked_meta = true;
                c->meta_from_wcache  = true;
                c->pre_vh_ddr        = wc->vh_ddr;
                c->pre_sc_sh_ddr     = wc->sc_sh_ddr;
            } else {
                c->wcache_fill = wc;
            }
        }
    }

    const size_t vtcm_avail = (env->vtcm_size > HF_A3F_VTCM_GUARD_B + HF_A3F_VTCM_HEADER_B)
                            ? HF_A3F_MIN((size_t)env->vtcm_size - HF_A3F_VTCM_GUARD_B, (size_t)HF_A3F_VTCM_HARD_CAP_B)
                            : 0u;
    const bool need_y = (c->is_postnorm && !c->gate_only) ||
                        (c->k_splits > 1u && (c->c_is_f16 || c->c_is_bf16 || c->is_postnorm));
    c->va_slot_b = (size_t)c->kt_sub * 2048u;
    c->vy_slot_b = HF_A3F_ALIGN_UP((size_t)32u * (size_t)N * 2u, 2048u);
    const size_t vh_ks_b = HF_A3F_ALIGN_UP((size_t)c->nt * 256u, 2048u);
    const size_t vh_tot  = (size_t)c->k_splits * vh_ks_b;

    const bool caller_y_ok = (c->y_stage_f16 != NULL &&
                              op->va_b2 != op->va_c && op->va_b2 != op->va_b3);
    const bool can_ddr_y   = (!need_y) || ((plan_flags & HF_V6X_PLAN_FORCE_VY_VTCM) == 0u);
    const size_t y_slot_raw = (size_t)32u * (size_t)N * 2u;
    const uint32_t ddr_y_cap_sl = (need_y && caller_y_ok && op->size_b2 != 0u)
                                ? hf_a3f_udiv32(op->size_b2, (uint32_t)y_slot_raw)
                                : HF_A3F_MAX_SLOTS32;

    uint32_t bn_cands[10];
    uint32_t n_cands = 0u;
    if (force_bn > 0u) {
        bn_cands[n_cands++] = HF_A3F_MIN(force_bn, c->nt);
    } else {
        const uint32_t def_cands[6] = { 12u, 10u, 8u, 6u, 4u, 2u };
        for (uint32_t i = 0u; i < 6u; ++i) {
            if (def_cands[i] <= c->nt) bn_cands[n_cands++] = def_cands[i];
        }
        if (n_cands == 0u || (c->nt & 1u) != 0u) bn_cands[n_cands++] = 1u;
    }

    const uint64_t w_pass_bytes = (uint64_t)c->nt * (uint64_t)c->kt_sub * (uint64_t)c->k_splits * 1024ULL;
    const uint64_t hmx_base_us  = ((uint64_t)c->mt32 * (uint64_t)c->nt * (uint64_t)c->kt_sub * (uint64_t)c->k_splits * 15ULL) >> 12;
    const uint64_t wave_ovh_1   = c->a_is_bf16_rot ? 30ULL : 200ULL;
    const uint64_t y_ddr_us     = (((uint64_t)M * (uint64_t)N * 2ULL * 5ULL) >> 17) * (uint64_t)c->k_splits;

    bool     planned    = false;
    uint64_t best_cost  = ~0ULL;
    uint32_t best_waves = 0xFFFFFFFFu;
    uint32_t best_slots = 0u, best_bn = 1u, best_vcm = 1u;
    bool     best_vy    = false;

    for (uint32_t pass_vy = need_y ? 0u : 1u; pass_vy < 2u; ++pass_vy) {
        const bool try_vy = (pass_vy == 0u);
        if (!try_vy && !can_ddr_y) break;
        for (uint32_t ci = 0u; ci < n_cands; ++ci) {
            const uint32_t bn = bn_cands[ci];
            const uint32_t vcm_list[4] = { 8u, 4u, 2u, 1u };
            for (uint32_t vi = 0u; vi < 4u; ++vi) {
                const uint32_t vcm = (force_vc_m > 0u) ? HF_A3F_MIN(force_vc_m, 8u) : vcm_list[vi];
                const size_t vb_one = HF_A3F_ALIGN_UP((size_t)bn * (size_t)c->kt_sub * 1024u, 2048u);
                const size_t vc_one = HF_A3F_ALIGN_UP((size_t)vcm * (size_t)bn * 2048u, 2048u);
                const size_t fixed  = HF_A3F_VTCM_HEADER_B + vh_tot + 2u * (vb_one + vc_one);
                if (fixed >= vtcm_avail) {
                    if (force_vc_m > 0u) break;
                    continue;
                }
                const size_t per_sl = c->va_slot_b + (try_vy ? c->vy_slot_b : 0u);
                uint32_t sl = hf_a3f_udiv32((uint32_t)(vtcm_avail - fixed), (uint32_t)per_sl);
                if (!try_vy && need_y && caller_y_ok && sl > ddr_y_cap_sl) sl = ddr_y_cap_sl;
                if (sl > c->mt32)            sl = c->mt32;
                if (sl > HF_A3F_MAX_SLOTS32) sl = HF_A3F_MAX_SLOTS32;
                if (force_slots > 0u && force_slots < sl) sl = force_slots;
                if (sl == 0u) {
                    if (force_vc_m > 0u) break;
                    continue;
                }
                const uint32_t nw     = hf_a3f_udiv32(c->mt32 + sl - 1u, sl);
                const uint32_t eff_sl = hf_a3f_udiv32(c->mt32 + nw - 1u, nw);
                const uint32_t eff_vm = HF_A3F_MIN(vcm, eff_sl);
                const uint32_t n_ch   = hf_a3f_udiv32(c->nt + bn - 1u, bn);
                if (n_ch * c->k_splits > HF_A3F_MAX_BIAS_CHUNKS) {
                    if (force_vc_m > 0u) break;
                    continue;
                }
                const uint64_t dma_us = ((uint64_t)nw * w_pass_bytes * 7ULL) >> 18;
                const uint64_t body   = (dma_us > hmx_base_us) ? dma_us : hmx_base_us;
                const uint64_t ovh    = (uint64_t)nw * wave_ovh_1
                                      + (uint64_t)nw * (uint64_t)n_ch * (uint64_t)c->k_splits * 2ULL;
                const uint64_t cost   = body + ovh + (try_vy || !need_y ? 0ULL : y_ddr_us);
                const bool bn_ev_cur  = ((bn & 1u) == 0u);
                const bool bn_ev_best = ((best_bn & 1u) == 0u);
                bool better = !planned;
                if (!better) {
                    if (cost < best_cost) {
                        better = true;
                    } else if (cost == best_cost) {
                        if (nw < best_waves) better = true;
                        else if (nw == best_waves && bn_ev_cur && !bn_ev_best) better = true;
                        else if (nw == best_waves && bn_ev_cur == bn_ev_best && bn > best_bn) better = true;
                        else if (nw == best_waves && bn == best_bn && eff_vm > best_vcm) better = true;
                    }
                }
                if (better) {
                    planned    = true;
                    best_cost  = cost;
                    best_waves = nw;
                    best_slots = eff_sl;
                    best_bn    = bn;
                    best_vcm   = eff_vm;
                    best_vy    = try_vy;
                }
                if (force_vc_m > 0u) break;
            }
        }
    }
    if (!planned) return -233;

    if (need_y && !best_vy && !caller_y_ok) {
        c->y_stage_f16 = hf_a3f_ystage_ensure((size_t)best_slots * 32u * (size_t)N * sizeof(uint16_t));
        if (!c->y_stage_f16) return -235;
    }

    c->slots32          = best_slots;
    c->bn               = best_bn;
    c->vc_m             = best_vcm;
    c->n_chunks         = hf_a3f_udiv32(c->nt + best_bn - 1u, best_bn);
    c->weight_passes    = best_waves;
    c->use_vy_vtcm      = best_vy;
    c->n_steps          = c->weight_passes * c->k_splits;
    c->total_gch        = c->n_steps * c->n_chunks;
    c->wave0_bias_gch   = c->k_splits * c->n_chunks;
    c->total_tile_steps = c->mt32 * c->k_splits;
    c->total_pack_u     = c->total_tile_steps * 8u;

    {
        uint32_t gti = 0u;
        for (uint32_t w = 0u; w < c->weight_passes; ++w) {
            const uint32_t w_base  = w * c->slots32;
            const uint32_t n_tiles = HF_A3F_MIN(c->slots32, c->mt32 - w_base);
            for (uint32_t pi = 0u; pi < n_tiles; ++pi) {
                c->tile_slot_lut[w_base + pi] = (uint8_t)pi;
                c->tile_wave_lut[w_base + pi] = (uint8_t)w;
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
    const size_t vc_one = HF_A3F_ALIGN_UP((size_t)c->vc_m * (size_t)c->bn * 2048u, 2048u);
    uint8_t *vbase = (uint8_t *)HF_A3F_ALIGN_UP((uintptr_t)env->vtcm_base, 2048u);
    uint8_t *p     = vbase + HF_A3F_VTCM_HEADER_B;
    c->va = p; p += (size_t)c->slots32 * c->va_slot_b;
    if (c->use_vy_vtcm) { c->vy = p; p += (size_t)c->slots32 * c->vy_slot_b; }
    for (uint32_t ks = 0u; ks < c->k_splits; ++ks) {
        c->vh_res[ks] = p; p += vh_ks_b;
    }
    c->vb[0] = p; p += vb_one;
    c->vb[1] = p; p += vb_one;
    c->vc[0] = p; p += vc_one;
    c->vc[1] = p; p += vc_one;
    c->vtcm_used = (size_t)(p - vbase);
    if (c->vtcm_used > vtcm_avail) return -236;

    if (c->is_postnorm && !c->gate_only) {
        memset(c->row_sq_s[0], 0, (size_t)M * sizeof(float));
        memset(c->row_sq_s[1], 0, (size_t)M * sizeof(float));
    }

#if defined(HF_ON_QURT)
    const bool use_async_3rail = (env->hmx_start != NULL && env->hmx_wait != NULL) &&
                                 ((plan_flags & HF_V6X_PLAN_FORCE_COOP) == 0u);
#else
    const bool use_async_3rail = false;
#endif

    if (use_async_3rail) {
        atomic_store_explicit(&c->dma_done_gch,   0u, memory_order_relaxed);
        atomic_store_explicit(&c->hmx_chunk_done, 0u, memory_order_relaxed);
        atomic_store_explicit(&c->hmx_cur_step,   0u, memory_order_relaxed);
        atomic_store_explicit(&c->hmx_all_done,   0u, memory_order_relaxed);
        atomic_store_explicit(&c->meta_next_col,  0u, memory_order_relaxed);
        atomic_store_explicit(&c->meta_rem,       c->k_splits * c->nt, memory_order_relaxed);
        atomic_store_explicit(&c->meta_loaded,    c->has_prebaked_meta ? 0u : 1u, memory_order_relaxed);
        atomic_store_explicit(&c->next_pack_u,    0u, memory_order_relaxed);
        atomic_store_explicit(&c->fin_ready_cnt,  0u, memory_order_relaxed);
        atomic_store_explicit(&c->fin_done_cnt,   0u, memory_order_relaxed);
        for (uint32_t sl = 0u; sl < c->slots32; ++sl) {
            atomic_store_explicit(&c->va_slot_step[sl],  0u, memory_order_relaxed);
            atomic_store_explicit(&c->va_ready_step[sl], 0u, memory_order_relaxed);
            atomic_store_explicit(&c->vy_slot_wave[sl],  0u, memory_order_relaxed);
        }
        for (uint32_t g = 0u; g < c->total_tile_steps; ++g) {
            atomic_store_explicit(&c->va_gti_done[g], 0u, memory_order_relaxed);
        }
        for (uint32_t t = 0u; t < c->mt32; ++t) {
            atomic_store_explicit(&c->tile_ch_done[t],   0u, memory_order_relaxed);
            atomic_store_explicit(&c->tile_fin_state[t], 2u, memory_order_relaxed);
            atomic_store_explicit(&c->tile_fin_done[t],  0u, memory_order_relaxed);
        }
        if (!c->has_prebaked_meta) {
            uint32_t bg = 0u;
            for (uint32_t ks = 0u; ks < c->k_splits; ++ks) {
                for (uint32_t ch = 0u; ch < c->n_chunks; ++ch) {
                    const uint32_t n0     = ch * c->bn;
                    const uint32_t bn_cur = HF_A3F_MIN(c->bn, c->nt - n0);
                    atomic_store_explicit(&c->bias_next_j[bg], 0u,     memory_order_relaxed);
                    atomic_store_explicit(&c->bias_rem[bg],    bn_cur, memory_order_relaxed);
                    atomic_store_explicit(&c->bias_ready[bg],  0u,     memory_order_relaxed);
                    bg++;
                }
            }
        }
        atomic_store_explicit(&c->vc_job[0].state, 0u, memory_order_relaxed);
        atomic_store_explicit(&c->vc_job[1].state, 0u, memory_order_relaxed);
        hf_a3f_syncht();

        env->hmx_start(env, hf_a3f_hmx_wave_worker, c);
        env->run_hvx(env, hf_a3f_hvx_wave_worker, c);
        env->hmx_wait(env);
    } else {
        hf_a3f_exec_all_coop(c);
    }

    if (c->wcache_fill != NULL) {
        c->wcache_fill->valid = true;
    }

    if (st) {
        st->rc          = 0;
        st->arch_used   = HF_A3F_TARGET_ARCH;
        st->route_taken = op->op_id;
        st->feat_used   = HF_FEAT_V6X_MEGATILE | HF_FEAT_HMX_INT8 | HF_FEAT_V6X_HMX_HW_BIAS |
                          HF_FEAT_HWDEC_FP4_A1A2A3 |
                          (c->use_h32 ? HF_FEAT_HVX_FWHT32_0Q : 0u) |
                          (c->use_swap ? HF_FEAT_HMX_SWAPACC : 0u) |
                          (c->x_is_f32 ? HF_FEAT_V6X_F32_RES : 0u);
        st->ops_done    = 2ULL * (uint64_t)M * (uint64_t)N * (uint64_t)K;
        st->bytes_moved = c->weight_ddr_bytes;
        st->extra[0]    = ((c->slots32 * 32u) & 0xFFFFu) | ((c->bn & 0xFFFFu) << 16);
        st->extra[1]    = (c->weight_passes & 0xFFFFu) | ((c->k_splits & 0xFFFFu) << 16);
        st->extra[2]    = (c->use_vy_vtcm ? 1u : 0u) | ((c->vc_m & 0xFu) << 8) |
                          (c->has_prebaked_meta ? (1u << 12) : 0u);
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
