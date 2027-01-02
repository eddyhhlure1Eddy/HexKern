#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"

#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_dcvs.h>
#include <HAP_farf.h>
#include <HAP_mem.h>
#include <HAP_perf.h>
#include <HAP_power.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_memory.h>
#include <qurt_thread.h>
#include <remote.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define HF_ON_QURT 1
#include "hextriton_gen_policy.h"
#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_v6x_abi_ext.h"
#include "hf_cache_policy.h"
#include "hf_sched_policy.h"
#include "hf_hetero_iface.h"
#include "hf_kernels_front_b.h"
#include "hf_attn_v6_dsp.h"
#include "hf_attn_v7_dsp.h"
#include "hf_attn_v8_dsp.h"
#include "hf_attn_v8b_dsp.h"
#include "hf_vae_dsp.h"
#include "hf_dit_elem_hvx.h"
#include "hf_v6x_dsp_dispatch.h"
#include "hf_sparse_norm_hvx.h"
#include "hf_ext_plugin_abi.h"
#include "hf_plugin_dispatch.h"

_Static_assert(HF_PROD_V2_RING3_ENABLED == 1u, "Must include stage3_silicon_gate v2 hf_kernels_front_a.h");

#define HF_MAX_HVX   8u
#define HF_MAX_DMA   4u
#define HF_STACK_SZ  65536u
#define HF_DMA_SLOTS 256u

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
} hf_dma_t0_t;

typedef union { hf_dma_t0_t t0; uint32_t w[8]; } hf_dma_slot_t;
_Static_assert(sizeof(hf_dma_t0_t) == 16, "16B");
_Static_assert(sizeof(hf_dma_slot_t) == 32, "32B");

static inline uint32_t hf_slot(uint32_t i) { return ((i & 0x3Fu) << 2) | ((i >> 6) & 3u); }
static inline void hf_pause(void) { asm volatile("pause(#16)" ::: "memory"); }
static inline void hf_release_at(void *p) {
    asm volatile(" release(%0):at" :: "r"(p) : "memory");
}
static inline void hf_dmlink(void *c, void *n) {
    asm volatile(" release(%0):at" :: "r"(n) : "memory");
    asm volatile(" dmlink(%0, %1)" :: "r"(c), "r"(n) : "memory");
}
static inline unsigned int hf_dmpoll(void) { unsigned int r = 0; asm volatile(" %0 = dmpoll" : "=r"(r) :: "memory"); return r; }
static inline unsigned int hf_dmwait(void) { unsigned int r = 0; asm volatile(" %0 = dmwait" : "=r"(r) :: "memory"); return r; }

static uint32_t hf_dma_chain(hf_dma_slot_t *ring, const hf_dma_seg_t *segs, uint32_t n_segs,
                             uint32_t csz, uint32_t ith, uint32_t nth) {
    if (!ring || !segs || !n_segs) return 0u;
    if (!csz) csz = 262144u;
    if (n_segs > HF_SCHED_DMA_CHAIN_MAX_SEG) n_segs = HF_SCHED_DMA_CHAIN_MAX_SEG;

    size_t seg_nc[HF_SCHED_DMA_CHAIN_MAX_SEG];
    size_t total_nc = 0u;
    for (uint32_t si = 0u; si < n_segs; ++si) {
        size_t nc = segs[si].bytes ? ((segs[si].bytes + (size_t)csz - 1u) / (size_t)csz) : 0u;
        seg_nc[si] = nc;
        total_nc += nc;
    }
    if (ith >= total_nc) return 0u;

    ring[hf_slot(HF_DMA_SLOTS - 1u)].w[1] = 0x80000000u;
    hf_dma_t0_t *tail = &ring[hf_slot(HF_DMA_SLOTS - 1u)].t0;
    uint32_t push = 0u, pop = 0u;
    uint32_t cur_seg = 0u;
    size_t cur_base = 0u;
    size_t g = ith;

    while (g < total_nc) {
        while ((push - pop) >= 64u) {
            volatile hf_dma_t0_t *old = &ring[hf_slot(pop & (HF_DMA_SLOTS - 1u))].t0;
            while (!old->done) (void)hf_dmpoll();
            pop++;
        }
        hf_dma_t0_t *batch_head = NULL;
        hf_dma_t0_t *batch_prev = NULL;
        uint32_t bcnt = 0u;
        while (g < total_nc && bcnt < 64u && (push - pop) < 128u) {
            while (cur_seg < n_segs && g >= cur_base + seg_nc[cur_seg]) {
                cur_base += seg_nc[cur_seg];
                cur_seg++;
            }
            const size_t local_c = g - cur_base;
            const size_t off = local_c * (size_t)csz;
            const uint32_t len = (uint32_t)HF_MIN((size_t)csz, segs[cur_seg].bytes - off);
            hf_dma_t0_t *cur = &ring[hf_slot(push & (HF_DMA_SLOTS - 1u))].t0;
            cur->next = NULL; cur->length = len; cur->desc_size = 0;
            cur->dst_comp = 0; cur->src_comp = 0; cur->dst_bypass = 0; cur->src_bypass = 1;
            cur->order = 0; cur->done = 0;
            cur->src = (uint32_t)(uintptr_t)(segs[cur_seg].src + off);
            cur->dst = (uint32_t)(uintptr_t)(segs[cur_seg].dst + off);
            if (!batch_head) batch_head = cur;
            else             batch_prev->next = cur;
            batch_prev = cur;
            push++;
            bcnt++;
            g += nth;
        }
        if (batch_head) {

            for (hf_dma_t0_t *nd = batch_head; nd != NULL; nd = (hf_dma_t0_t *)nd->next) {
                hf_release_at(nd);
            }
            asm volatile(" dmlink(%0, %1)" :: "r"(tail), "r"(batch_head) : "memory");
            tail = batch_prev;
        }
    }
    while (pop != push) {
        volatile hf_dma_t0_t *old = &ring[hf_slot(pop & (HF_DMA_SLOTS - 1u))].t0;
        while (!old->done) (void)hf_dmpoll();
        pop++;
    }
    return hf_dmwait() & ~1u;
}

static uint32_t hf_dma_1d(hf_dma_slot_t *ring, uint8_t *dst, const uint8_t *src,
                          size_t total, uint32_t csz, uint32_t ith, uint32_t nth) {
    hf_dma_seg_t seg = { dst, src, total };
    return hf_dma_chain(ring, &seg, 1u, csz, ith, nth);
}

struct hf_ctx;
struct hf_w { struct hf_ctx *ctx; uint32_t ith; qurt_thread_t tid; uint8_t *stack; };

struct hf_ctx {
    hf_arch_profile_t prof;
    hf_env_t          env;
    uint32_t          vtcm_rctx;
    uint8_t          *vtcm_base;
    uint32_t          vtcm_size;
    bool              vtcm_cached;
    bool              power_voted;

    struct hf_w       hvx_w[HF_MAX_HVX];
    hf_dma_slot_t    *dma_r[HF_MAX_HVX];
    atomic_uint       hvx_gen, hvx_done;
    atomic_bool       shutdown;
    atomic_bool       in_exec;
    atomic_uint       hvx_sleeping[HF_MAX_HVX];
    atomic_uint       hmx_sleeping;
    qurt_sem_t        hvx_wake[HF_MAX_HVX], hmx_wake, hvx_all_done;
    bool              hvx_use_sem_done;
    bool              hvx_cur_use_sem;
    atomic_bool       hmx_awake_win;
    hf_hvx_fn         hvx_fn;
    void             *hvx_arg;

    struct hf_w       dma_w[HF_MAX_DMA];
    hf_dma_slot_t    *dma_er[HF_MAX_DMA];
    uint32_t          n_dma;
    bool              dma_use_sem;
    bool              dma_in_flight;
    bool              dma_window_on;
    bool              dma_parked_conf;
    qurt_sem_t        dma_go[HF_MAX_DMA], dma_done;
    bool              sem_ok;
    hf_hvx_fn         dma_fn;
    void             *dma_arg;

    qurt_thread_t     hmx_tid;
    uint8_t          *hmx_stack;
    atomic_uint       hmx_gen, hmx_done;
    hf_hmx_fn         hmx_fn;
    void             *hmx_arg;

    uint8_t                   gov_stage;
    uint8_t                   gov_cool_div;
    HAP_dcvs_voltage_corner_t gov_hot_core;
    uint32_t                  gov_hot_hmx;
    uint64_t                  gov_busy, gov_last, gov_limit;
};

struct hf_handle { struct hf_ctx *ctx; };

static int hf_vote_core(struct hf_ctx *c, HAP_dcvs_voltage_corner_t core_vc) {
    HAP_power_request_t r;
    memset(&r, 0, sizeof(r));
    r.type                              = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable           = TRUE;
    r.dcvs_v3.dcvs_enable               = FALSE;
    r.dcvs_v3.set_bus_params            = TRUE;
    r.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.set_core_params           = TRUE;
    r.dcvs_v3.core_params.min_corner    = core_vc;
    r.dcvs_v3.core_params.max_corner    = core_vc;
    r.dcvs_v3.core_params.target_corner = core_vc;
    r.dcvs_v3.set_sleep_disable         = TRUE;
    r.dcvs_v3.sleep_disable             = TRUE;
#if (__HEXAGON_ARCH__ >= 79)
    HAP_set_dcvs_v3_protected_bus_corners(&r, 1);
#endif
#if (__HEXAGON_ARCH__ >= 81)
    HAP_set_ddr_perf_mode(&r, 1);
#endif
    return HAP_power_set((void *)c, &r);
}

static int hf_vote_hmx(struct hf_ctx *c, uint32_t exp_corner) {
    HAP_power_request_t r;
    memset(&r, 0, sizeof(r));
    r.type                 = HAP_power_set_HMX_v2;
    r.hmx_v2.set_power     = TRUE;
    r.hmx_v2.power_up      = TRUE;
    r.hmx_v2.set_clock     = TRUE;
    r.hmx_v2.min_corner    = (HAP_dcvs_exp_voltage_corner_t)exp_corner;
    r.hmx_v2.max_corner    = (HAP_dcvs_exp_voltage_corner_t)exp_corner;
    r.hmx_v2.target_corner = (HAP_dcvs_exp_voltage_corner_t)exp_corner;
    r.hmx_v2.perf_mode     = HAP_CLK_PERF_HIGH;
    return HAP_power_set((void *)c, &r);
}

static void hf_governor(struct hf_ctx *c, uint64_t now, bool release) {
    if (!c->gov_limit) return;
    const uint64_t idle = (now > c->gov_last) ? (now - c->gov_last) : 0ULL;
    const uint64_t cool = (c->gov_cool_div >= 2u) ? (idle >> 1) : idle;
    c->gov_busy = (cool >= c->gov_busy) ? 0ULL : (c->gov_busy - cool);
    c->gov_last = now;
    uint8_t next_stage = 0u;
    if (!release) {
        const uint64_t s1_up = (c->gov_limit * 166ULL) >> 8;
        const uint64_t s1_dn = (c->gov_limit * 90ULL)  >> 8;
        const uint64_t s2_up = c->gov_limit;
        const uint64_t s2_dn = (c->gov_limit * 141ULL) >> 8;
        if (c->gov_stage == 2u) {
            next_stage = (c->gov_busy > s2_dn) ? 2u : ((c->gov_busy > s1_dn) ? 1u : 0u);
        } else if (c->gov_stage == 1u) {
            next_stage = (c->gov_busy > s2_up) ? 2u : ((c->gov_busy > s1_dn) ? 1u : 0u);
        } else {
            next_stage = (c->gov_busy > s2_up) ? 2u : ((c->gov_busy > s1_up) ? 1u : 0u);
        }
    }
    if (next_stage == c->gov_stage) return;
    HAP_dcvs_voltage_corner_t c_vc = HAP_DCVS_VCORNER_MAX;
    uint32_t h_vc = (uint32_t)HAP_DCVS_EXP_VCORNER_MAX;
    if (next_stage == 1u) {
#if (__HEXAGON_ARCH__ >= 81)
        c_vc = HAP_DCVS_VCORNER_TURBO_L2;
        h_vc = 0x2B0u;
#else
        c_vc = HAP_DCVS_VCORNER_TURBO_PLUS;
        h_vc = 0x280u;
#endif
    } else if (next_stage == 2u) {
        c_vc = c->gov_hot_core;
        h_vc = c->gov_hot_hmx;
    }
    (void)hf_vote_core(c, c_vc);
    (void)hf_vote_hmx(c, h_vc);
    c->gov_stage = next_stage;
}

static void hf_wake_workers(struct hf_ctx *c, bool wake_hmx) {
    if (!c->sem_ok) return;
    for (uint32_t i = 0; i < c->prof.n_hvx_units; ++i) {
        if (atomic_exchange_explicit(&c->hvx_sleeping[i], 0u, memory_order_seq_cst) == 1u) {
            qurt_sem_up(&c->hvx_wake[i]);
        }
    }
    if (wake_hmx && atomic_exchange_explicit(&c->hmx_sleeping, 0u, memory_order_seq_cst) == 1u) {
        qurt_sem_up(&c->hmx_wake);
    }
}

static inline bool hf_op_uses_hmx(uint32_t op_id) {
    return hf_batch_op_uses_hmx(op_id);
}

static void hf_hvx_entry(void *a) {
    struct hf_w *w = (struct hf_w *)a; struct hf_ctx *c = w->ctx; uint32_t lg = 0;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    for (;;) {
        if (atomic_load_explicit(&c->shutdown, memory_order_acquire)) break;
        uint32_t g = atomic_load_explicit(&c->hvx_gen, memory_order_acquire);
        if (g != lg) {
            lg = g;
            if (atomic_load_explicit(&c->shutdown, memory_order_acquire)) break;
            const bool use_sem = c->hvx_cur_use_sem;
            if (c->hvx_fn) c->hvx_fn(w->ith, c->prof.n_hvx_units, c->hvx_arg);

            uint32_t prev = atomic_fetch_add_explicit(&c->hvx_done, 1u, memory_order_acq_rel);
            if (use_sem && (prev + 1u) == c->prof.n_hvx_units) {
                qurt_sem_up(&c->hvx_all_done);
            }
            continue;
        }
        if (atomic_load_explicit(&c->in_exec, memory_order_acquire)) {
            hf_pause();
            continue;
        }

        atomic_store_explicit(&c->hvx_sleeping[w->ith], 1u, memory_order_seq_cst);
        if (atomic_load_explicit(&c->in_exec, memory_order_seq_cst) ||
            atomic_load_explicit(&c->shutdown, memory_order_seq_cst) ||
            atomic_load_explicit(&c->hvx_gen, memory_order_seq_cst) != lg) {
            unsigned int exp = 1u;
            if (!atomic_compare_exchange_strong_explicit(
                    &c->hvx_sleeping[w->ith], &exp, 0u,
                    memory_order_seq_cst, memory_order_seq_cst)) {
                qurt_sem_down(&c->hvx_wake[w->ith]);
            }
            continue;
        }
        qurt_sem_down(&c->hvx_wake[w->ith]);
    }
    qurt_hvx_unlock();
}

static void hf_hmx_entry(void *a) {
    struct hf_ctx *c = (struct hf_ctx *)a; uint32_t lg = 0; bool lk = false;
    for (;;) {
        if (atomic_load_explicit(&c->shutdown, memory_order_acquire)) break;
        uint32_t g = atomic_load_explicit(&c->hmx_gen, memory_order_acquire);
        if (g != lg) {
            lg = g;
            if (atomic_load_explicit(&c->shutdown, memory_order_acquire)) break;
            if (!lk) { HAP_compute_res_hmx_lock(c->vtcm_rctx); lk = true; }
            if (c->hmx_fn) c->hmx_fn(c->hmx_arg);
            atomic_fetch_add_explicit(&c->hmx_done, 1u, memory_order_acq_rel);
            continue;
        }
        if (atomic_load_explicit(&c->in_exec, memory_order_acquire) &&
            atomic_load_explicit(&c->hmx_awake_win, memory_order_acquire)) {
            hf_pause();
            continue;
        }
        atomic_store_explicit(&c->hmx_sleeping, 1u, memory_order_seq_cst);
        if ((atomic_load_explicit(&c->in_exec, memory_order_seq_cst) &&
             atomic_load_explicit(&c->hmx_awake_win, memory_order_seq_cst)) ||
            atomic_load_explicit(&c->shutdown, memory_order_seq_cst) ||
            atomic_load_explicit(&c->hmx_gen, memory_order_seq_cst) != lg) {
            unsigned int exp = 1u;
            if (!atomic_compare_exchange_strong_explicit(
                    &c->hmx_sleeping, &exp, 0u,
                    memory_order_seq_cst, memory_order_seq_cst)) {
                qurt_sem_down(&c->hmx_wake);
            }
            continue;
        }
        qurt_sem_down(&c->hmx_wake);
    }
    if (lk) HAP_compute_res_hmx_unlock(c->vtcm_rctx);
}

static void hf_dma_entry(void *a) {
    struct hf_w *w = (struct hf_w *)a; struct hf_ctx *c = w->ctx;
    for (;;) {
        qurt_sem_down(&c->dma_go[w->ith]);
        if (atomic_load_explicit(&c->shutdown, memory_order_acquire)) break;
        if (c->dma_fn) c->dma_fn(w->ith, c->n_dma, c->dma_arg);
        qurt_sem_up(&c->dma_done);
    }
}

static void q_run_hvx(hf_env_t *e, hf_hvx_fn fn, void *arg) {
    struct hf_ctx *c = (struct hf_ctx *)e->opaque;
    const uint32_t dma_awake = c->dma_in_flight ? c->n_dma : 0u;

    const bool hmx_awake = atomic_load_explicit(&c->hmx_awake_win, memory_order_relaxed) ||
                           (atomic_load_explicit(&c->hmx_sleeping, memory_order_acquire) == 0u);
    const bool use_sem = hf_hvx_needs_sem_done(
        c->prof.n_hw_threads, c->prof.n_hvx_units, hmx_awake, dma_awake);
    c->hvx_fn = fn; c->hvx_arg = arg; c->hvx_cur_use_sem = use_sem;
    atomic_store_explicit(&c->hvx_done, 0u, memory_order_relaxed);
    atomic_fetch_add_explicit(&c->hvx_gen, 1u, memory_order_release);
    if (use_sem) {
        qurt_sem_down(&c->hvx_all_done);
    } else {
        while (atomic_load_explicit(&c->hvx_done, memory_order_acquire) < c->prof.n_hvx_units) hf_pause();
    }
}
static void q_hmx_start(hf_env_t *e, hf_hmx_fn fn, void *arg) {
    struct hf_ctx *c = (struct hf_ctx *)e->opaque;
    if (!atomic_load_explicit(&c->hmx_awake_win, memory_order_relaxed)) {
        atomic_store_explicit(&c->hmx_awake_win, true, memory_order_seq_cst);
        if (c->sem_ok && atomic_exchange_explicit(&c->hmx_sleeping, 0u, memory_order_seq_cst) == 1u) {
            qurt_sem_up(&c->hmx_wake);
        }
    }
    c->hmx_fn = fn; c->hmx_arg = arg;
    atomic_store_explicit(&c->hmx_done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&c->hmx_gen, 1, memory_order_release);
}
static void q_hmx_wait(hf_env_t *e) {
    struct hf_ctx *c = (struct hf_ctx *)e->opaque;
    while (atomic_load_explicit(&c->hmx_done, memory_order_acquire) < 1u) hf_pause();
}
static void q_run_hmx(hf_env_t *e, hf_hmx_fn fn, void *arg) { q_hmx_start(e, fn, arg); q_hmx_wait(e); }
static void q_dma_start(hf_env_t *e, hf_hvx_fn fn, void *arg) {
    struct hf_ctx *c = (struct hf_ctx *)e->opaque;
    if (!c->n_dma) return;
    c->dma_fn = fn; c->dma_arg = arg;
    c->dma_in_flight = true;
    for (uint32_t i = 0; i < c->n_dma; ++i) qurt_sem_up(&c->dma_go[i]);
}
static void q_dma_wait(hf_env_t *e) {
    struct hf_ctx *c = (struct hf_ctx *)e->opaque;
    if (!c->n_dma) return;
    for (uint32_t i = 0; i < c->n_dma; ++i) qurt_sem_down(&c->dma_done);
    c->dma_in_flight = false;
}
static uint32_t q_dma_copy(hf_env_t *e, uint32_t ith, uint32_t nth, uint8_t *dst, const uint8_t *src, size_t tot, bool ex) {
    struct hf_ctx *c = (struct hf_ctx *)e->opaque;
    if (!tot) return 0u;
    const uint32_t nt  = nth ? nth : 1u;
    const uint32_t csz = hf_compute_dma_chunk(tot, nt);
    return hf_dma_1d(ex ? c->dma_er[ith] : c->dma_r[ith], dst, src, tot, csz, ith, nt);
}
static uint32_t q_dma_copy_chain(hf_env_t *e, uint32_t ith, uint32_t nth,
                                 const hf_dma_seg_t *segs, uint32_t n_segs, bool ex) {
    struct hf_ctx *c = (struct hf_ctx *)e->opaque;
    if (!segs || !n_segs) return 0u;
    size_t tot = 0u;
    for (uint32_t i = 0u; i < n_segs; ++i) tot += segs[i].bytes;
    if (!tot) return 0u;
    const uint32_t nt  = nth ? nth : 1u;
    const uint32_t csz = hf_compute_dma_chain_chunk(tot, nt);
    return hf_dma_chain(ex ? c->dma_er[ith] : c->dma_r[ith], segs, n_segs, csz, ith, nt);
}

static uint32_t hf_meas_clk(void) {
    uint64_t t0 = HAP_perf_get_time_us(), c0 = HAP_perf_get_pcycles();
    volatile uint32_t a = 1u; for (uint32_t i = 0; i < 4000000u; ++i) a = a * 1664525u + 1013904223u;
    uint64_t c1 = HAP_perf_get_pcycles(), t1 = HAP_perf_get_time_us();
    uint64_t us = (t1 > t0) ? (t1 - t0) : 1u;
    return (uint32_t)(((c1 - c0) * 10ULL) / us);
}

static uint32_t hf_query_hmx_clk(struct hf_ctx *c) {
    HAP_power_response_t resp; memset(&resp, 0, sizeof(resp));
    resp.type = HAP_power_get_hmx_core_clk_Freq;
    if (HAP_power_get((void *)c, &resp) == 0) return (uint32_t)(resp.clkFreqHz / 100000u);
    return 0u;
}

static void hf_inv(uint64_t va, uint32_t sz) {
    if (va && sz) qurt_mem_cache_clean((qurt_addr_t)va, (qurt_size_t)sz, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
}
static void hf_fls(uint64_t va, uint32_t sz) {
    if (va && sz) qurt_mem_cache_clean((qurt_addr_t)va, (qurt_size_t)sz, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}

static int hf_prod_dispatch(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (d->magic != HF_ABI_MAGIC) return -100;
    {
        const int plug_rc = (d->op_id==HF_OP_ATTN_V9_SPARSE)
            ? hf_op_attn_v9_sparse(env,d,st) : hf_plugin_dispatch_chain(env, d, st);
        if (plug_rc != HTR2_DISPATCH_MISS) {
            if (d->op_id == HF_OP_ATTN_V9_SPARSE &&
                ((d->param[3] & HF_V8B_F_PROF) != 0u) &&
                d->va_scale && d->size_scale >= (uint32_t)sizeof(hf_v9s_prof_t)) {
                hf_fls(d->va_scale, (uint32_t)sizeof(hf_v9s_prof_t));
            }
            return plug_rc;
        }
    }
    if (d->op_id < 64u) {
        return hf_hetero_dispatch(env, d, st);
    }
    switch (d->op_id) {
    case HF_OP_ATTN_V6_LOSSLESS:
        if ((d->flags & HF_FLAG_EXT_ATTN_FORCE_V6) != 0u) {
            return hf_op_attn_v6_lossless(env, d, st);
        }
        if ((d->param[3] & HF_V8B_F_FORCE_V7) != 0u) {
            int r7 = hf_op_attn_v7_lossless(env, d, st);
            if (((d->param[3] & HF_V8B_F_PROF) != 0u) && d->va_scale && d->size_scale >= 128u) hf_fls(d->va_scale, 128u);
            return r7;
        }

        if (((d->param[3] & HF_V8B_F_ENABLE) != 0u) && ((d->param[3] & HF_V8B_F_FORCE_V8) == 0u)) {
            return hf_op_attn_v8b_lossless(env, d, st);
        }
        {
            int r8 = hf_op_attn_v8_lossless(env, d, st);
            if (((d->param[3] & HF_V8B_F_PROF) != 0u) && d->va_scale && d->size_scale >= 128u) hf_fls(d->va_scale, 128u);
            return r8;
        }
    case HF_OP_ATTN_V7_LOSSLESS:
        if ((d->param[3] & HF_V8B_F_FORCE_V7) != 0u) {
            int r7 = hf_op_attn_v7_lossless(env, d, st);
            if (((d->param[3] & HF_V8B_F_PROF) != 0u) && d->va_scale && d->size_scale >= 128u) hf_fls(d->va_scale, 128u);
            return r7;
        }
        if (((d->param[3] & HF_V8B_F_ENABLE) != 0u) && ((d->param[3] & HF_V8B_F_FORCE_V8) == 0u)) {
            return hf_op_attn_v8b_lossless(env, d, st);
        }
        {
            int r8 = hf_op_attn_v8_lossless(env, d, st);
            if (((d->param[3] & HF_V8B_F_PROF) != 0u) && d->va_scale && d->size_scale >= 128u) hf_fls(d->va_scale, 128u);
            return r8;
        }
    case HF_OP_ATTN_FP16_EXACT:
        return hf_op_attn_fp16_exact(env, d, st);
    case HF_OP_VAE_CONV2D_W8A8:
    case HF_OP_VAE_CONV2D_FP16:
        return hf_op_vae_conv2d_fp16(env, d, st);
    case HF_OP_ELEM_GROUPNORM_SILU:
        return hf_op_elem_groupnorm_silu(env, d, st);
    case HF_OP_ELEM_NCHW_TRANSPOSE:
        return hf_op_elem_nchw_transpose(env, d, st);
    case HF_OP_DIT_RMSNORM_MOD:
        return hf_op_dit_rmsnorm_mod(env, d, st);
    case HF_OP_DIT_QKV_NORM_ROPE_F16:
        return hf_op_dit_qkv_norm_rope_f16(env, d, st);
    case HF_OP_DIT_POSTNORM_RES_ADD:
        return hf_op_dit_postnorm_res_add(env, d, st);
    case HF_OP_V6X_QKV_FUSED:
    case HF_OP_V6X_OUT_RES_FUSED:
    case HF_OP_V6X_FFN_SWIGLU_FUSED:
    case HF_OP_V6X_W2_POSTNORM_FUSED:
        return hf_op_v6x_dispatch(env, d, st);
    case HF_OP_SPNORM_VLUT32:
    case HF_OP_SPNORM_SPLIT_GATHER:
    case HF_OP_SPNORM_HOT_FP16_ACC:
    case HF_OP_SPNORM_TILE32_EXP:
    case HF_OP_SPNORM_LINEAR_Q8:
        return hf_op_spnorm_dispatch(env, d, st);
    default:
        return -99;
    }
}

static void hf_cleanup(struct hf_ctx *c) {
    if (!c) return;
    atomic_store_explicit(&c->shutdown, true, memory_order_seq_cst);
    atomic_store_explicit(&c->hmx_awake_win, true, memory_order_seq_cst);
    atomic_store_explicit(&c->in_exec, true, memory_order_seq_cst);
    hf_wake_workers(c, true);
    atomic_fetch_add_explicit(&c->hvx_gen, 1u, memory_order_release);
    if (c->sem_ok) for (uint32_t i = 0; i < HF_MAX_DMA; ++i) if (c->dma_w[i].tid) qurt_sem_up(&c->dma_go[i]);
    atomic_fetch_add_explicit(&c->hmx_gen, 1u, memory_order_release);
    int st = 0;
    for (uint32_t i = 0; i < HF_MAX_HVX; ++i) {
        if (c->hvx_w[i].tid) qurt_thread_join(c->hvx_w[i].tid, &st);
        if (c->hvx_w[i].stack) free(c->hvx_w[i].stack);
        if (c->dma_r[i]) free(c->dma_r[i]);
    }
    for (uint32_t i = 0; i < HF_MAX_DMA; ++i) {
        if (c->dma_w[i].tid) qurt_thread_join(c->dma_w[i].tid, &st);
        if (c->dma_w[i].stack) free(c->dma_w[i].stack);
        if (c->dma_er[i]) free(c->dma_er[i]);
    }
    if (c->hmx_tid) qurt_thread_join(c->hmx_tid, &st);
    if (c->hmx_stack) free(c->hmx_stack);
    if (c->sem_ok) {
        for (uint32_t i = 0; i < HF_MAX_HVX; ++i) qurt_sem_destroy(&c->hvx_wake[i]);
        qurt_sem_destroy(&c->hmx_wake);
        qurt_sem_destroy(&c->hvx_all_done);
        for (uint32_t i = 0; i < HF_MAX_DMA; ++i) qurt_sem_destroy(&c->dma_go[i]);
        qurt_sem_destroy(&c->dma_done); c->sem_ok = false;
    }
    if (c->vtcm_rctx) {
        if (c->vtcm_cached) HAP_compute_res_release_cached(c->vtcm_rctx);
        HAP_compute_res_release(c->vtcm_rctx);
    }
    if (c->power_voted) {
        HAP_power_request_t r; memset(&r, 0, sizeof(r));
        r.type = HAP_power_set_HMX_v2; r.hmx_v2.set_power = TRUE; r.hmx_v2.power_up = FALSE; HAP_power_set((void *)c, &r);
        memset(&r, 0, sizeof(r)); r.type = HAP_power_set_HVX; r.hvx.power_up = FALSE; HAP_power_set((void *)c, &r);
        HAP_power_destroy((void *)c);
    }
    free(c);
}

int hf_hetero_iface_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    struct hf_handle *hh = (struct hf_handle *)calloc(1, sizeof(*hh));
    if (!hh) return AEE_ENOMEMORY;
    *h = (remote_handle64)(uintptr_t)hh;
    return AEE_SUCCESS;
}
int hf_hetero_iface_close(remote_handle64 h) {
    struct hf_handle *hh = (struct hf_handle *)(uintptr_t)h;
    if (hh) { hf_cleanup(hh->ctx); free(hh); }
    return AEE_SUCCESS;
}
AEEResult hf_hetero_iface_close_res(remote_handle64 h) {
    struct hf_handle *hh = (struct hf_handle *)(uintptr_t)h;
    if (hh && hh->ctx) { hf_cleanup(hh->ctx); hh->ctx = NULL; }
    return AEE_SUCCESS;
}

AEEResult hf_hetero_iface_init(remote_handle64 h, uint32_t n_hvx_req, uint8_t *profile_buf, int profile_bufLen) {
    struct hf_handle *hh = (struct hf_handle *)(uintptr_t)h;
    if (!hh || !profile_buf || profile_bufLen < (int)sizeof(hf_arch_profile_t)) return AEE_EBADPARM;
    if (hh->ctx) hf_cleanup(hh->ctx);
    struct hf_ctx *c = (struct hf_ctx *)calloc(1, sizeof(*c));
    if (!c) return AEE_ENOMEMORY;
    hh->ctx = c;

    qurt_sysenv_max_hthreads_t hwt; qurt_sysenv_get_max_hw_threads(&hwt);
    uint32_t hw_nhvx = (qurt_hvx_get_units() >> 8) & 0xFFu;

    static const uint16_t hmx_corner[12] = {
        0xFFFFu, 0x140u, 0x180u, 0x1C0u, 0x200u, 0x240u,
        0x280u,  0x2A0u, 0x2B0u, 0x2C0u, 0x2C4u, 0x2C8u
    };
    const uint32_t gov_ds  = (n_hvx_req >> 24) & 0xFFu;
    const uint32_t vc_raw  = (n_hvx_req >> 8) & 0xFFu;
    const uint32_t hc_raw  = (n_hvx_req >> 16) & 0xFFu;
    const uint32_t vc      = HF_MIN(vc_raw, 11u);
    const uint32_t hc      = HF_MIN(hc_raw, 11u);
    const uint32_t nhvx_lo = n_hvx_req & 0xFFu;
    uint32_t nhvx = nhvx_lo ? HF_MIN(nhvx_lo, hw_nhvx) : hw_nhvx;
    if (nhvx > HF_MAX_HVX) nhvx = HF_MAX_HVX;
    if (!nhvx) nhvx = 4u;

#if (__HEXAGON_ARCH__ >= 81)
    const uint32_t gov_default_ds = 28u;
    c->gov_hot_core = vc ? (HAP_dcvs_voltage_corner_t)vc : HAP_DCVS_VCORNER_TURBO_PLUS;
    c->gov_hot_hmx  = hc ? (uint32_t)hmx_corner[hc] : 0x2A0u;
#else
    const uint32_t gov_default_ds = 20u;
    c->gov_hot_core = vc ? (HAP_dcvs_voltage_corner_t)vc : HAP_DCVS_VCORNER_TURBO;
    c->gov_hot_hmx  = hc ? (uint32_t)hmx_corner[hc] : 0x240u;
#endif
    const uint32_t eff_gov_ds = (gov_ds == 255u) ? 0u : ((gov_ds == 0u) ? gov_default_ds : gov_ds);
    c->gov_limit    = (uint64_t)eff_gov_ds * 100000ULL;
    c->gov_cool_div = 2u;
    c->gov_stage    = 0u;
    c->gov_busy     = 0ULL;
    c->gov_last     = HAP_perf_get_time_us();

    unsigned int vt = 0, va = 0; compute_res_vtcm_page_t tl, al;
    HAP_compute_res_query_VTCM(0, &vt, &tl, &va, &al);
    unsigned int vreq = va ? va : (vt ? vt : (8u * 1024u * 1024u));
    compute_res_attr_t attr; HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_cache_mode(&attr, 1);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, vreq, vreq, HF_MIN(vreq, 4u * 1024u * 1024u));
    HAP_compute_res_attr_set_hmx_param(&attr, 1);
    uint32_t rctx = HAP_compute_res_acquire(&attr, 1000000);
    if (!rctx) { hf_cleanup(c); hh->ctx = NULL; return AEE_ENOMEMORY; }
    void *vp = NULL; unsigned int vgot = 0;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vp, &vgot) != 0) {
        HAP_compute_res_release(rctx); hf_cleanup(c); hh->ctx = NULL; return AEE_ENOMEMORY;
    }
    c->vtcm_rctx = rctx; c->vtcm_base = (uint8_t *)vp; c->vtcm_size = vgot;
    if (HAP_compute_res_acquire_cached(rctx, 10000000u) != 0) { hf_cleanup(c); hh->ctx = NULL; return AEE_ENOMEMORY; }
    c->vtcm_cached = true;

    uint32_t pm = 0; HAP_power_request_t r;
    memset(&r, 0, sizeof(r)); r.type = HAP_power_set_apptype; r.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if (HAP_power_set((void *)c, &r) != 0) pm |= 1u;
    c->power_voted = true;
    if (hf_vote_core(c, HAP_DCVS_VCORNER_MAX) != 0) pm |= 2u;
    memset(&r, 0, sizeof(r)); r.type = HAP_power_set_HVX; r.hvx.power_up = TRUE;
    if (HAP_power_set((void *)c, &r) != 0) pm |= 4u;
    if (hf_vote_hmx(c, (uint32_t)HAP_DCVS_EXP_VCORNER_MAX) != 0) pm |= 8u;

    int cp = qurt_thread_get_priority(qurt_thread_get_id());
    hf_thread_plan_t tplan;
    hf_compute_thread_plan(hwt.max_hthreads, nhvx, cp, &tplan);
    uint32_t ndma = tplan.ndma;
    c->n_dma = ndma;
    c->dma_use_sem = hf_dma_needs_sem_mode(hwt.max_hthreads, nhvx, ndma);
    c->dma_in_flight = false;
    c->dma_window_on = false;
    c->dma_parked_conf = (ndma == 0u);
    c->hvx_use_sem_done = tplan.hvx_use_sem_done;
    c->hvx_cur_use_sem = tplan.hvx_use_sem_done;

    uint32_t fmask = HF_FEAT_HMX_FP16 | HF_FEAT_HMX_INT8 | HF_FEAT_HMX_INT4_1X |
                     HF_FEAT_HMX_INT4_2X | HF_FEAT_HMX_FP8_IN |
                     HF_FEAT_HVX_VLUT32_1LVL | HF_FEAT_HVX_VLUT32_2LVL |
                     HF_FEAT_HVX_FWHT32_0Q | HF_FEAT_HMX_SWAPACC |
                     HF_FEAT_V6X_MEGATILE | HF_FEAT_V6X_F32_RES | HF_FEAT_V6X_HMX_HW_BIAS |
                     HF_FEAT_V6X_NF4_VLUT32 | HF_FEAT_SPARSE_NORM_HVX |
                     HF_FEAT_OP20_INLINE_SPNORM_HOT | HF_FEAT_V6X_QKV_STRIP_OFFSET;
    if (ndma > 0u) fmask |= HF_FEAT_DMA_ASYNC_DB;
#if (__HEXAGON_ARCH__ >= 81)
    fmask |= HF_FEAT_HMX_FP8_OUT_V81 | HF_FEAT_HVX_V81_F8_ENC;
#endif
    fmask |= hf_plugin_extra_feat_mask();

    c->prof.magic         = HF_ABI_MAGIC;
    c->prof.abi_version   = HF_ABI_VERSION;
    c->prof.target_arch   = (uint32_t)__HEXAGON_ARCH__;
    c->prof.hvx_arch      = (uint32_t)__HVX_ARCH__;
    c->prof.hmx_arch      = (uint32_t)__HMX_ARCH__;
    c->prof.feat_mask     = fmask;
    c->prof.reserved[0]  |= (HF_FEAT2_V6X_BF16_RES | HF_FEAT2_V6X_PROTOB_HOT64);
    c->prof.n_hw_threads  = hwt.max_hthreads;
    c->prof.n_hvx_units   = nhvx;
    c->prof.n_dma_workers = ndma;
    c->prof.vtcm_total_kb = vt / 1024u;
    c->prof.vtcm_acq_kb   = vgot / 1024u;
    c->prof.power_rc_mask = pm;
    c->prof.dsp_mhz_x10   = hf_meas_clk();
    c->prof.hmx_mhz_x10   = hf_query_hmx_clk(c);
    c->prof.gpu_slot_id   = 0u;

    int hp = tplan.hmx_prio;
    int wp = tplan.hvx_prio;
    atomic_init(&c->hvx_gen, 0u); atomic_init(&c->hvx_done, 0u);
    atomic_init(&c->hmx_gen, 0u); atomic_init(&c->hmx_done, 0u);
    atomic_init(&c->shutdown, false); atomic_init(&c->in_exec, false);
    atomic_init(&c->hmx_awake_win, false);
    for (uint32_t i = 0; i < HF_MAX_HVX; ++i) {
        atomic_init(&c->hvx_sleeping[i], 0u);
        qurt_sem_init_val(&c->hvx_wake[i], 0);
    }
    atomic_init(&c->hmx_sleeping, 0u);
    qurt_sem_init_val(&c->hmx_wake, 0);
    qurt_sem_init_val(&c->hvx_all_done, 0);
    for (uint32_t i = 0; i < HF_MAX_DMA; ++i) qurt_sem_init_val(&c->dma_go[i], 0);
    qurt_sem_init_val(&c->dma_done, 0); c->sem_ok = true;

    for (uint32_t i = 0; i < nhvx; ++i) {
        c->dma_r[i] = (hf_dma_slot_t *)memalign(128, HF_DMA_SLOTS * sizeof(hf_dma_slot_t));
        c->hvx_w[i].stack = (uint8_t *)memalign(128, HF_STACK_SZ);
        if (!c->dma_r[i] || !c->hvx_w[i].stack) { hf_cleanup(c); hh->ctx = NULL; return AEE_ENOMEMORY; }
        memset(c->dma_r[i], 0, HF_DMA_SLOTS * sizeof(hf_dma_slot_t));
        c->hvx_w[i].ctx = c; c->hvx_w[i].ith = i;
        qurt_thread_attr_t ta; qurt_thread_attr_init(&ta);
        qurt_thread_attr_set_stack_addr(&ta, c->hvx_w[i].stack);
        qurt_thread_attr_set_stack_size(&ta, HF_STACK_SZ);
        qurt_thread_attr_set_priority(&ta, wp);
        char nm[8] = {'h','f','v','0',0}; nm[3] = (char)('0' + i); qurt_thread_attr_set_name(&ta, nm);
        if (qurt_thread_create(&c->hvx_w[i].tid, &ta, hf_hvx_entry, &c->hvx_w[i]) != 0) { hf_cleanup(c); hh->ctx = NULL; return AEE_EFAILED; }
    }
    for (uint32_t i = 0; i < ndma; ++i) {
        c->dma_er[i] = (hf_dma_slot_t *)memalign(128, HF_DMA_SLOTS * sizeof(hf_dma_slot_t));
        c->dma_w[i].stack = (uint8_t *)memalign(128, HF_STACK_SZ);
        if (!c->dma_er[i] || !c->dma_w[i].stack) { hf_cleanup(c); hh->ctx = NULL; return AEE_ENOMEMORY; }
        memset(c->dma_er[i], 0, HF_DMA_SLOTS * sizeof(hf_dma_slot_t));
        c->dma_w[i].ctx = c; c->dma_w[i].ith = i;
        qurt_thread_attr_t ta; qurt_thread_attr_init(&ta);
        qurt_thread_attr_set_stack_addr(&ta, c->dma_w[i].stack);
        qurt_thread_attr_set_stack_size(&ta, HF_STACK_SZ);
        qurt_thread_attr_set_priority(&ta, hp);
        char nm[8] = {'h','f','d','0',0}; nm[3] = (char)('0' + i); qurt_thread_attr_set_name(&ta, nm);
        if (qurt_thread_create(&c->dma_w[i].tid, &ta, hf_dma_entry, &c->dma_w[i]) != 0) { hf_cleanup(c); hh->ctx = NULL; return AEE_EFAILED; }
    }
    c->hmx_stack = (uint8_t *)memalign(128, HF_STACK_SZ);
    if (!c->hmx_stack) { hf_cleanup(c); hh->ctx = NULL; return AEE_ENOMEMORY; }
    {
        qurt_thread_attr_t ta; qurt_thread_attr_init(&ta);
        qurt_thread_attr_set_stack_addr(&ta, c->hmx_stack);
        qurt_thread_attr_set_stack_size(&ta, HF_STACK_SZ);
        qurt_thread_attr_set_priority(&ta, hp);
        qurt_thread_attr_set_name(&ta, "hfmx");
        if (qurt_thread_create(&c->hmx_tid, &ta, hf_hmx_entry, c) != 0) { hf_cleanup(c); hh->ctx = NULL; return AEE_EFAILED; }
    }

    c->env.vtcm_base = c->vtcm_base; c->env.vtcm_size = c->vtcm_size;
    c->env.n_hvx = nhvx; c->env.n_dma = ndma; c->env.feat_mask = fmask; c->env.opaque = c;
    c->env.run_hvx = q_run_hvx; c->env.run_hmx = q_run_hmx;
    c->env.hmx_start = q_hmx_start; c->env.hmx_wait = q_hmx_wait;
    c->env.dma_start = q_dma_start; c->env.dma_wait = q_dma_wait;
    c->env.dma_copy_1d = q_dma_copy;
    c->env.dma_copy_chain = q_dma_copy_chain;

    memcpy(profile_buf, &c->prof, sizeof(c->prof));
    return AEE_SUCCESS;
}

AEEResult hf_hetero_iface_mmap_buf(remote_handle64 h, int32_t fd, uint32_t size, uint64_t *dsp_va) {
    (void)h;
    void *va = HAP_mmap2(NULL, (size_t)size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
    if (va == (void *)-1 || va == NULL) return AEE_EFAILED;
    *dsp_va = (uint64_t)(uintptr_t)va;
    return AEE_SUCCESS;
}
AEEResult hf_hetero_iface_munmap_buf(remote_handle64 h, uint64_t dsp_va, uint32_t size) {
    (void)h;
    if (dsp_va) {
        if (size) hf_fls(dsp_va, size);
        HAP_munmap2((void *)(uintptr_t)dsp_va, (size_t)size);
    }
    return AEE_SUCCESS;
}

AEEResult hf_hetero_iface_exec(remote_handle64 h, const uint8_t *desc_buf, int desc_bufLen,
                               uint8_t *stats_buf, int stats_bufLen) {
    struct hf_handle *hh = (struct hf_handle *)(uintptr_t)h;
    if (!hh || !hh->ctx) return AEE_EBADSTATE;
    const uint32_t dsz = (uint32_t)sizeof(hf_op_desc_t);
    const uint32_t ssz = (uint32_t)sizeof(hf_op_stats_t);
    if (!desc_buf || desc_bufLen < (int)dsz || ((uint32_t)desc_bufLen % dsz) != 0u ||
        !stats_buf || stats_bufLen < (int)ssz) {
        return AEE_EBADPARM;
    }

    const uint32_t n_ops = (uint32_t)desc_bufLen / dsz;
    if (n_ops == 0u || n_ops > HF_MAX_BATCH_OPS) return AEE_EBADPARM;
    const bool per_op_stats = ((uint32_t)stats_bufLen >= n_ops * ssz);

    bool any_non_nop = false;
    bool any_hmx     = false;
    for (uint32_t i = 0u; i < n_ops; ++i) {
        hf_op_desc_t d_peek;
        memcpy(&d_peek, desc_buf + (size_t)i * dsz, dsz);
        if (d_peek.op_id != HF_OP_NOP) {
            any_non_nop = true;
            if (hf_op_uses_hmx(d_peek.op_id)) any_hmx = true;
        }
    }

    uint64_t t_batch0 = 0ULL;
    if (any_non_nop) {
        t_batch0 = HAP_perf_get_time_us();
        hf_governor(hh->ctx, t_batch0, false);

        const bool eager_hmx = any_hmx && (hh->ctx->prof.n_hw_threads > 8u);
        atomic_store_explicit(&hh->ctx->hmx_awake_win, eager_hmx, memory_order_seq_cst);
        atomic_store_explicit(&hh->ctx->in_exec, true, memory_order_seq_cst);
        hf_wake_workers(hh->ctx, eager_hmx);
    }

    hf_op_stats_t agg;
    memset(&agg, 0, sizeof(agg));
    agg.arch_used = (uint32_t)__HEXAGON_ARCH__;
    const uint32_t hmx_clk_init = hh->ctx->prof.hmx_mhz_x10;

    for (uint32_t i = 0u; i < n_ops; ++i) {
        hf_op_desc_t d;
        memcpy(&d, desc_buf + (size_t)i * dsz, dsz);
        hf_op_stats_t st;
        memset(&st, 0, sizeof(st));
        st.arch_used = (uint32_t)__HEXAGON_ARCH__;

        hf_cache_plan_t cplan;
        hf_plan_cache_ops(&d, &cplan);
        if (cplan.inv_a)  hf_inv(d.va_a,  d.size_a);
        if (cplan.inv_b)  hf_inv(d.va_b,  d.size_b);
        if (cplan.inv_b2) hf_inv(d.va_b2, d.size_b2);
        if (cplan.inv_b3) hf_inv(d.va_b3, d.size_b3);
        if (cplan.inv_static_meta) {
            hf_inv(d.va_scale,  d.size_scale);
            hf_inv(d.va_wsum,   d.size_wsum);
            hf_inv(d.va_lut,    d.size_lut);
            hf_inv(d.va_fold,   d.size_fold);
            hf_inv(d.va_scale2, d.size_scale2);
            hf_inv(d.va_scale3, d.size_scale3);
            hf_inv(d.va_fold2,  d.size_fold2);
        }
        if (cplan.inv_aux0) hf_inv(hf_desc_get_aux_va0(&d), hf_desc_get_aux_sz0(&d));
        if (cplan.inv_aux1) hf_inv(hf_desc_get_aux_va1(&d), hf_desc_get_aux_sz1(&d));
        if (d.op_id == HF_OP_SPNORM_HOT_FP16_ACC && (d.flags & HF_FLAG_EXT_RESIDUAL_ADD) != 0u && cplan.inv_a) {
            hf_inv(d.va_c, d.size_c);
        }
        if (d.op_id == HF_OP_V6X_W2_POSTNORM_FUSED && (d.flags & HF_FLAG_V6X_PROTOB_HOT64) != 0u &&
            cplan.inv_a && d.va_scale2 != 0u) {
            hf_inv(d.va_scale2, d.size_scale2);
        }

        uint64_t t0 = HAP_perf_get_time_us(), c0 = HAP_perf_get_pcycles();
        atomic_store_explicit(&l10_invalid_ffn,0u,memory_order_relaxed);
        int rc = hf_prod_dispatch(&hh->ctx->env, &d, &st);
        const uint32_t bad=atomic_load_explicit(&l10_invalid_ffn,memory_order_relaxed);
        if (d.op_id==92 && !rc && bad) {
            const uint32_t row=l10_badrow;
            const uint16_t *pr=(const uint16_t *)(uintptr_t)d.va_c+(size_t)row*d.n;
            uint32_t first=d.n,last=0u,count=0u;
            for (uint32_t k=0;k<d.n;++k) if((pr[k]&0x7f80u)==0x7f80u){
                if (first==d.n)first=k;
                last=k;++count;
            }
            const uint32_t sa=l10_badsa, zp=l10_badzp, lo=l10_badlo, hi=l10_badhi;

            if(d.va_a!=d.va_c && d.weight_fmt==HF_FMT_INT8_HMX){
                hf_op_desc_t replay=d;
                replay.reserved[7]|=HF_V6X_PLAN_NO_STAGGER;
                atomic_store_explicit(&l10_invalid_ffn,0u,memory_order_relaxed);
                rc=hf_prod_dispatch(&hh->ctx->env,&replay,&st);
                if(!rc && atomic_load_explicit(&l10_invalid_ffn,memory_order_relaxed))rc=-291;
                if(!rc)for(uint32_t k=0;k<d.n;++k)if((pr[k]&0x7f80u)==0x7f80u){rc=-292;break;}
            } else rc=-293;
            st.extra[0]=0x7ffd0000u|row;
            st.extra[1]=(bad<<16)|count; st.extra[2]=lo; st.extra[3]=hi;
            st.bytes_moved=(uint64_t)sa<<32|zp;
            st.ops_done=(uint64_t)first<<32|last;
        }
        uint64_t c1 = HAP_perf_get_pcycles(), t1 = HAP_perf_get_time_us();

        if (cplan.fls_b2)   hf_fls(d.va_b2, d.size_b2);
        if (cplan.fls_b3)   hf_fls(d.va_b3, d.size_b3);
        if (cplan.fls_c)    hf_fls(d.va_c,  d.size_c);
        if (cplan.fls_aux1) hf_fls(hf_desc_get_aux_va1(&d), hf_desc_get_aux_sz1(&d));
        if (d.op_id == HF_OP_V6X_FFN_SWIGLU_FUSED && (d.flags & HF_FLAG_V6X_PROTOB_HOT64) != 0u &&
            cplan.fls_c && d.va_scale2 != 0u) {
            hf_fls(d.va_scale2, d.size_scale2);
        }

        st.rc = rc;
        st.us_elapsed  = (t1 > t0) ? (t1 - t0) : 1u;
        st.pcycles     = c1 - c0;
        st.dsp_mhz_x10 = (uint32_t)((st.pcycles * 10ULL) / st.us_elapsed);
        st.hmx_mhz_x10 = hmx_clk_init;
        (void)hf_query_hmx_clk;

        if (per_op_stats) {
            memcpy(stats_buf + (size_t)i * ssz, &st, ssz);
        }
        agg.us_elapsed  += st.us_elapsed;
        agg.pcycles     += st.pcycles;
        agg.ops_done    += st.ops_done;
        agg.bytes_moved += st.bytes_moved;
        agg.route_taken  = st.route_taken;
        agg.feat_used   |= st.feat_used;
        if (st.dsp_mhz_x10 > 0u) agg.dsp_mhz_x10 = st.dsp_mhz_x10;
        if (st.hmx_mhz_x10 > 0u) agg.hmx_mhz_x10 = st.hmx_mhz_x10;

        if (rc != 0) {
            agg.rc = rc;
            agg.extra[0] = i;
            agg.extra[1] = d.op_id;
            break;
        }
    }

    hh->ctx->dma_window_on   = false;
    hh->ctx->dma_parked_conf = (hh->ctx->n_dma == 0u);
    hh->ctx->dma_in_flight   = false;
    if (any_non_nop) {
        atomic_store_explicit(&hh->ctx->hmx_awake_win, false, memory_order_seq_cst);
        atomic_store_explicit(&hh->ctx->in_exec, false, memory_order_seq_cst);
        if (hh->ctx->gov_limit) {
            const uint64_t t_batch1 = HAP_perf_get_time_us();
            const uint64_t dt       = (t_batch1 > t_batch0) ? (t_batch1 - t_batch0) : 0ULL;
            const uint64_t nb       = hh->ctx->gov_busy + dt;
            const uint64_t cap      = hh->ctx->gov_limit + 1500000ULL;
            hh->ctx->gov_busy       = HF_MIN(nb, cap);
            hh->ctx->gov_last       = t_batch1;
        }
    }

    if (!per_op_stats) {
        if (n_ops == 1u) {

        }
        memcpy(stats_buf, &agg, ssz);
    }
    return AEE_SUCCESS;
}
