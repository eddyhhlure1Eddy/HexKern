#ifndef HF_V6X_STREAM_H
#define HF_V6X_STREAM_H

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
#include "hf_hwdec_a2_lockfree.h"
#endif

enum { MT_S_OFF = 0u, MT_S_W2 = 1u, MT_S_QKV = 2u, MT_S_OUT8 = 3u, MT_S_OUT16 = 4u };

#define MT_S_KEY      0x200u
#define MT_S_DOWN     64.0f
#define MT_S_HOT_MAX  8000.0f
#define MT_S_SQ_N     512u
#define MT_S_PEND     8u

static int mt_v6x_run(mt_v6x_env_t *env, const mt_v6x_desc_t *d, mt_v6x_stats_t *st);

#define MT_S_DESCS 4u
#define MT_S_CHAINS (MT_V6X_MAX_W + 2u)
typedef struct __attribute__((aligned(128))) { uint32_t w[32]; } mt_s_desc_t;
static mt_s_desc_t mt_s_desc[MT_S_CHAINS][MT_S_DESCS];
static mt_s_desc_t mt_s_head[MT_S_CHAINS];

static inline void mt_s_dma_put(uint32_t ch, uint32_t *n, void *dst, const void *src, uint32_t width,
                                uint32_t rows, uint32_t sstr, uint32_t byp) {
    uint32_t *d = mt_s_desc[ch][*n].w;
    if (*n != 0u) d[-32] = (uint32_t)(uintptr_t)d;
    ++*n;
    d[0] = 0u;
    d[1] = width | (1u << 24) | (byp << 29);
    d[2] = (uint32_t)(uintptr_t)src;
    d[3] = (uint32_t)(uintptr_t)dst;
    d[4] = 9u;
    d[5] = width | ((rows & 255u) << 24);
    d[6] = (rows >> 8) | (sstr << 8);
    d[7] = 0u;
}

static inline void mt_s_dma_close(uint32_t ch, uint32_t n) {
    mt_s_desc[ch][n - 1u].w[1] |= 1u << 30;
    mt_s_head[ch].w[0] = 0u;
    mt_s_head[ch].w[1] = 0x80000000u;
}

static inline void mt_s_dma_start(uint32_t ch) {
    asm volatile(" release(%0):at" :: "r"(mt_s_desc[ch][0].w) : "memory");
    asm volatile(" dmlink(%0, %1)" :: "r"(mt_s_head[ch].w), "r"(mt_s_desc[ch][0].w) : "memory");
}

static inline void mt_s_dma_go(uint32_t ch, uint32_t n) {
    mt_s_dma_close(ch, n);
    mt_s_dma_start(ch);
}

static inline void mt_s_dma_wait(uint32_t th) {
    uint32_t r = 0u;
    MT_S_TIMED(th, MT_S_T_HDMA, asm volatile(" %0 = dmwait" : "=r"(r) :: "memory"));
    (void)r;
    (void)th;
}

static inline bool mt_s_dma_done(uint32_t ch, uint32_t n) {
    uint32_t r = 0u;
    asm volatile(" %0 = dmpoll" : "=r"(r) :: "memory");
    (void)r;
    return (*(volatile uint32_t *)&mt_s_desc[ch][n - 1u].w[1] >> 31) != 0u;
}

typedef struct mt_s_tab_s {
    const uint8_t *w_ptr;
    void       *raw;
    uint32_t    cap_n;
    HVX_Vector *cz;
    HVX_Vector *cs;
    float       cmax;
    uint32_t    zmax;
    bool        ban;
} mt_s_tab_t;
static mt_s_tab_t mt_s_tab[MT_V6X_WCACHE_SLOTS];

typedef struct {
    uint32_t               kind, mt, tr, stage_b, vy, relax;
    bool                   hit;
    mt_v6x_wcache_entry_t *e;
    mt_s_tab_t            *t;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    size_t                 a2_vnib_b, a2_vsf_b;
    const uint8_t         *a2_vh_src;
    const float           *a2_sc_sh;
    const float           *a2_ws_sc;
    const int32_t         *a2_wsum;
#endif
} mt_s_setup_t;

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
static bool mt_s_a2_redo_4b_flag;
#endif

typedef struct {
    uint32_t z02, z13;
    uint32_t zr;
    uint32_t r02, r13;
} mt_s_rg_t;

static mt_s_rg_t  mt_s_rg[MT_V6X_MAX_ROWS / 4u];
static float      mt_s_eps[MT_V6X_MAX_ROWS] __attribute__((aligned(128)));
static HVX_Vector mt_s_cu[MT_V6X_MAX_N / 32u];
static HVX_Vector mt_s_ew[MT_V6X_MAX_N / 64u];
typedef struct { HVX_Vector k, f; } mt_s_sum_t;
static mt_s_sum_t mt_s_sq[MT_V6X_MAX_VC_DEPTH][MT_S_SQ_N];
static HVX_Vector mt_s_s2[MT_S_SQ_N];
static uint32_t   mt_s_born[MT_V6X_MAX_T32];
static uint32_t   mt_s_lim[MT_V6X_MAX_T32];
static uint8_t    mt_s_again[MT_V6X_MAX_T32];
static uint32_t   mt_s_again_n, mt_s_again_tr;

typedef struct { uint32_t ith, job, hint, np; uint16_t pend[MT_S_PEND]; } mt_s_thr_t;
static bool mt_s_try_drain(mt_v6x_ctx_t *c, mt_s_thr_t *th);
static void mt_s_settle(mt_v6x_ctx_t *c, mt_s_thr_t *th);
static bool mt_s_try_a2_unpack(mt_v6x_ctx_t *c);

static inline uint8_t *mt_s_y_tile(const mt_v6x_ctx_t *c, uint32_t tile) {
    return (uint8_t *)c->d->y_stage_f16 + (size_t)c->vy_slot_lut[tile] * c->s_yb * c->nt;
}

static inline mt_s_sum_t *mt_s_sq_of(const mt_v6x_ctx_t *c, uint32_t rb, uint32_t tile) {
    return &mt_s_sq[rb][(uint32_t)c->vy_slot_lut[tile] * c->s_rgs];
}

#define MT_S_TOO_BIG 983040

static inline __attribute__((always_inline)) HVX_Vector mt_s_sum_sf(mt_s_sum_t *s, HVX_Vector e) {
    const HVX_Vector k = Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(e, mt_v6x_vsplat_f32(0x1p-12f)));
    const HVX_Vector r = Q6_Vsf_vadd_VsfVsf(e, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(k), mt_v6x_vsplat_f32(-4096.0f)));
    const HVX_VectorPred big = Q6_Q_vcmp_gt_VwVw(e, Q6_V_vsplat_R(0x4F6FFFFF));
    const HVX_Vector sk = Q6_Vw_vadd_VwVw_sat(s->k, Q6_V_vmux_QVV(big, Q6_V_vsplat_R(0x3FFFFFFF), k));
    s->f = Q6_Vw_vadd_VwVw(s->f, Q6_Vw_equals_Vsf(Q6_Vsf_vmpy_VsfVsf(r, mt_v6x_vsplat_f32(256.0f))));
    s->k = sk;
    return sk;
}

static inline __attribute__((always_inline)) HVX_Vector mt_s_sum_u32(mt_s_sum_t *s, HVX_Vector u) {
    const HVX_Vector sk = Q6_Vw_vadd_VwVw_sat(s->k, Q6_Vuw_vlsr_VuwR(u, 12));
    s->f = Q6_Vw_vadd_VwVw(s->f, Q6_Vw_vasl_VwR(Q6_V_vand_VV(u, Q6_V_vsplat_R(4095)), 8));
    s->k = sk;
    return sk;
}

static inline void mt_s_retire(HVX_Vector v) {
    uint32_t r;
    asm volatile("%0 = vextract(%1, %2)" : "=r"(r) : "v"(v), "r"(0));
    (void)r;
}

static inline void mt_s_mark_bad(mt_v6x_ctx_t *c, uint32_t tile) {
    atomic_store_explicit(&c->s_bad[tile], 1u, memory_order_release);
}

static inline HVX_Vector mt_s_hf2(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(mt_v6x_sf_to_qf32(b), mt_v6x_sf_to_qf32(a)));
}

static inline HVX_Vector mt_s_rsqrt(HVX_Vector x) {
    const HVX_Vector h = Q6_Vsf_vmpy_VsfVsf(x, mt_v6x_vsplat_f32(0.5f)), t = mt_v6x_vsplat_f32(1.5f);
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5f375a86), Q6_Vw_vasr_VwR(x, 1));
    for (uint32_t i = 0u; i < 3u; ++i) y = Q6_Vsf_vmpy_VsfVsf(y, Q6_Vsf_vsub_VsfVsf(t, Q6_Vsf_vmpy_VsfVsf(h, Q6_Vsf_vmpy_VsfVsf(y, y))));
    return y;
}

static bool mt_s_tab_ensure(mt_s_tab_t *t, uint32_t N) {
    if (t->raw && t->cap_n >= N) return true;
    const size_t one = (size_t)(N >> 5) * 128u;
    void *raw = malloc(2u * one + 128u);
    if (!raw) return false;
    if (t->raw) free(t->raw);
    const uintptr_t b = MT_V6X_ALIGN_UP((uintptr_t)raw, 128u);
    mt_v6x_dccleaninva_range((const void *)b, 2u * one);
    mt_v6x_syncht();
    t->raw = raw;
    t->cz = (HVX_Vector *)b;
    t->cs = (HVX_Vector *)(b + one);
    t->cap_n = N;
    t->w_ptr = NULL;
    return true;
}

typedef struct { HVX_Vector abs, sum, sq, blk; } mt_s_wsum_t;
static void mt_s_scan_weights(const mt_v6x_ctx_t *c, uint32_t ith, uint32_t jt, bool dual, mt_s_wsum_t *r) {
    const uint32_t bytes = c->kt * 1024u, half = (c->s_stage_b >> 1) & ~1023u;
    const uint8_t *w = c->d->w0 + (size_t)jt * bytes;
    uint8_t *st = c->s_stage + (size_t)ith * c->s_stage_b;
    const HVX_Vector ones = Q6_Vb_vsplat_R(1), z = Q6_V_vzero();
    HVX_Vector a = z, s = z, q = z, m = z;
    uint32_t off = 0u, b = 0u, n = 0u;
    mt_s_dma_put(ith, &n, st, w, MT_V6X_MIN(half, bytes), 1u, MT_V6X_MIN(half, bytes), 1u);
    mt_s_dma_go(ith, n);
    while (off < bytes) {
        const uint32_t len = MT_V6X_MIN(half, bytes - off), next = off + len;
        mt_s_dma_wait(ith);
        if (next < bytes) {
            n = 0u;
            mt_s_dma_put(ith, &n, st + (size_t)(b ^ 1u) * half, w + next, MT_V6X_MIN(half, bytes - next), 1u, MT_V6X_MIN(half, bytes - next), 1u);
            mt_s_dma_go(ith, n);
        }
        const HVX_Vector *v = (const HVX_Vector *)(st + (size_t)b * half);
        for (uint32_t i = 0u; i < (len >> 10); ++i, v += 8) {
            HVX_Vector l1 = z;
            for (uint32_t k = 0u; k < 8u; ++k) {
                l1 = Q6_Vuw_vrmpyacc_VuwVubVub(l1, Q6_Vb_vabs_Vb(v[k]), ones);
                if (dual) {
                    q = Q6_Vw_vrmpyacc_VwVbVb(q, v[k], v[k]);
                    s = Q6_Vw_vrmpyacc_VwVbVb(s, v[k], ones);
                }
            }
            a = Q6_Vw_vadd_VwVw(a, l1);
            m = Q6_Vw_vmax_VwVw(m, l1);
        }
        off = next;
        b ^= 1u;
    }
    r->abs = a; r->sum = s; r->sq = q; r->blk = m;
}

static void mt_s_bake_columns(uint32_t ith, uint32_t nth, void *arg) {
    mt_v6x_ctx_t *c = (mt_v6x_ctx_t *)arg;
    const mt_v6x_wcache_entry_t *e = c->wc[0];
    const bool dual = c->s_kind == MT_S_OUT16;
    const HVX_Vector z = Q6_V_vzero(), one = Q6_V_vsplat_R(1), e127 = Q6_V_vsplat_R(127);
    (void)nth;
    for (;;) {
        const uint32_t jt = atomic_fetch_add_explicit(&c->s_claim, 1u, memory_order_relaxed);
        if (jt >= c->nt) break;
        mt_s_wsum_t w;
        mt_s_scan_weights(c, ith, jt, dual, &w);
        const HVX_Vector sc = mt_v6x_load_u(c->d->col_scale0 + (size_t)jt * 32u);
        HVX_Vector s;
        if (dual) {
            const HVX_Vector coh = Q6_Vw_vmax_VwVw(Q6_Vw_vabs_Vw(w.sum), Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(w.blk, 1), w.blk));
            const HVX_Vector sqf = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(w.sq), mt_v6x_vsplat_f32(1.0f));
            const HVX_Vector gaus = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(sqf, mt_s_rsqrt(sqf)), mt_v6x_vsplat_f32(5.5f)), mt_v6x_vsplat_f32(16.0f)));
            const HVX_Vector bound = Q6_Vw_vmin_VwVw(w.abs, Q6_Vw_vmax_VwVw(gaus, coh));
            s = Q6_V_vsplat_R(8);
            for (uint32_t k = 8u; k < 22u; ++k) {
                s = Q6_Vw_vadd_VwVw(s, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(bound, Q6_V_vsplat_R((int32_t)((1u << k) - 1u))), one, z));
            }
            HVX_Vector *vh = (HVX_Vector *)(e->vh_ddr + (size_t)jt * 256u);
            vh[0] = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), s), 10);
            vh[1] = Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(Q6_Vw_vasl_VwVw(one, Q6_Vw_vsub_VwVw(s, Q6_V_vsplat_R(8))), 1), Q6_Vw_vasl_VwR(w.sum, 7));
            c->s_tab->cz[jt] = z;
            ((HVX_Vector *)e->ws_sc)[jt] = z;
        } else {
            const HVX_Vector ws = mt_v6x_load_u(c->d->col_wsum0 + (size_t)jt * 32u), a = w.abs;
            const HVX_VectorPred g32 = Q6_Q_vcmp_gt_VwVw(a, Q6_V_vsplat_R(32768)), g160 = Q6_Q_vcmp_gt_VwVw(a, Q6_V_vsplat_R(163840));
            const HVX_Vector b128 = Q6_Vw_vasl_VwR(a, 7);
            const HVX_Vector safe = c->protob_hot ? b128 : Q6_V_vmux_QVV(g160, Q6_Vw_vmpyie_VwVuh(a, Q6_V_vsplat_R(52)),
                                                           Q6_V_vmux_QVV(g32, Q6_Vw_vmpyie_VwVuh(a, Q6_V_vsplat_R(84)), b128));
            const HVX_Vector dc = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vw_vabs_Vw(ws), 7),
                                                  Q6_V_vmux_QVV(g160, Q6_Vw_vmpyie_VwVuh(a, Q6_V_vsplat_R(24)), Q6_Vw_vasl_VwR(a, 5)));
            const HVX_Vector bound = Q6_Vw_vmax_VwVw(safe, dc);
            s = z;
            for (uint32_t k = 0u; k < 14u; ++k) {
                s = Q6_Vw_vadd_VwVw(s, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(bound, Q6_V_vsplat_R((int32_t)((32768u << k) - 1u))), one, z));
            }
            s = Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(s, Q6_V_vsplat_R((int32_t)c->s_relax)), z);
            const HVX_Vector rnd = Q6_Vuw_vlsr_VuwR(Q6_Vw_vasl_VwVw(one, s), 1);
            const HVX_Vector ws7 = Q6_Vw_vasl_VwR(ws, 7), bias = Q6_Vw_vsub_VwVw(rnd, ws7);
            HVX_Vector *vh = (HVX_Vector *)(e->vh_ddr + (size_t)jt * 512u);
            vh[0] = Q6_V_vor_VV(Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), s), 10), Q6_V_vsplat_R((int32_t)(128u << 23)));
            vh[1] = bias;
            vh[2] = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), s), 10);
            vh[3] = bias;
            ((HVX_Vector *)e->ws_sc)[jt] = Q6_Vsf_vmpy_VsfVsf(sc, Q6_Vsf_equals_Vw(ws));
            HVX_Vector zw = Q6_Vw_vasr_VwVw(Q6_Vw_vadd_VwVw(ws7, rnd), s);
            zw = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(zw, Q6_V_vsplat_R(-32767)), Q6_V_vsplat_R(32767));
            c->s_tab->cz[jt] = Q6_Vh_vshuffe_VhVh(zw, zw);
        }
        ((HVX_Vector *)e->sc_sh)[jt] = Q6_Vsf_vmpy_VsfVsf(sc, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(e127, s), 23));
    }
    mt_v6x_syncht();
}

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)

static void mt_s_bake_a2_columns(uint32_t ith, uint32_t nth, void *arg) {
    mt_v6x_ctx_t *c = (mt_v6x_ctx_t *)arg;
    const mt_v6x_wcache_entry_t *e = c->wc[0];
    const HVX_Vector z = Q6_V_vzero(), one = Q6_V_vsplat_R(1);
    const HVX_Vector v24 = Q6_V_vsplat_R(24), v14 = Q6_V_vsplat_R(14);
    const HVX_Vector vmin_zw = Q6_V_vsplat_R(-32767), vmax_zw = Q6_V_vsplat_R(32767);
    (void)ith;
    (void)nth;
    for (;;) {
        const uint32_t jt = atomic_fetch_add_explicit(&c->s_claim, 1u, memory_order_relaxed);
        if (jt >= c->nt) break;
        const uint8_t *vh_in = c->s_a2_vh_src + (size_t)jt * 512u;
        const HVX_Vector vh0 = mt_v6x_load_u(vh_in + 0u);
        const HVX_Vector vh1 = mt_v6x_load_u(vh_in + 128u);
        const HVX_Vector vh2 = mt_v6x_load_u(vh_in + 256u);
        const HVX_Vector vh3 = mt_v6x_load_u(vh_in + 384u);
        HVX_Vector *vh_out = (HVX_Vector *)(e->vh_ddr + (size_t)jt * 512u);
        vh_out[0] = vh0;
        vh_out[1] = vh1;
        vh_out[2] = vh2;
        vh_out[3] = vh3;
        ((HVX_Vector *)e->sc_sh)[jt] = mt_v6x_load_u(c->s_a2_sc_sh + (size_t)jt * 32u);
        ((HVX_Vector *)e->ws_sc)[jt] = mt_v6x_load_u(c->s_a2_ws_sc + (size_t)jt * 32u);
        const HVX_Vector ws = mt_v6x_load_u(c->s_a2_wsum + (size_t)jt * 32u);
        HVX_Vector s = Q6_Vw_vsub_VwVw(v24, Q6_Vuw_vlsr_VuwR(vh2, 10));
        s = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(s, z), v14);
        const HVX_Vector rnd = Q6_Vuw_vlsr_VuwR(Q6_Vw_vasl_VwVw(one, s), 1);
        const HVX_Vector ws7 = Q6_Vw_vasl_VwR(ws, 7);
        HVX_Vector zw = Q6_Vw_vasr_VwVw(Q6_Vw_vadd_VwVw(ws7, rnd), s);
        zw = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(zw, vmin_zw), vmax_zw);
        c->s_tab->cz[jt] = Q6_Vh_vshuffe_VhVh(zw, zw);
    }
    mt_v6x_syncht();
}
#endif

static void mt_s_bake_steps(uint32_t ith, uint32_t nth, void *arg) {
    mt_v6x_ctx_t *c = (mt_v6x_ctx_t *)arg;
    mt_s_tab_t *t = c->s_tab;
    (void)nth;
    if (ith != 0u) return;
    const HVX_Vector *sc = (const HVX_Vector *)c->wc[0]->sc_sh;
    HVX_Vector m = Q6_V_vzero(), zm = Q6_V_vzero();
    for (uint32_t j = 0u; j < c->nt; ++j) {
        m  = Q6_Vw_vmax_VwVw(m, sc[j]);
        zm = Q6_Vh_vmax_VhVh(zm, Q6_Vh_vabs_Vh(t->cz[j]));
    }
    t->cmax = mt_v6x_bits_to_f32(mt_v6x_hmax_u32(m));
    t->zmax = mt_v6x_hmax_u16(zm);
    const float inv = (t->cmax > 0.0f) ? (1.0f / t->cmax) : 0.0f;
    const bool q15 = c->s_kind == MT_S_QKV || c->s_kind == MT_S_OUT16;
    const HVX_Vector k = mt_v6x_vsplat_f32((c->s_kind == MT_S_QKV) ? inv * 16384.0f : (q15 ? inv * 32767.0f : inv / MT_S_DOWN));
    const HVX_Vector half = mt_v6x_vsplat_f32(0.5f), top = Q6_V_vsplat_R(32767);
    for (uint32_t j = 0u; j < c->nt; ++j) {
        const HVX_Vector r = Q6_Vsf_vmpy_VsfVsf(sc[j], k);
        if (q15) {
            const HVX_Vector q = Q6_Vw_vmin_VwVw(Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(r, half)), top), h = Q6_Vh_vshuffe_VhVh(q, q);
            t->cs[j] = (c->s_kind == MT_S_OUT16) ? Q6_Vh_vdeal_Vh(h) : h;
        } else {
            t->cs[j] = mt_s_hf2(r, r);
        }
    }
    mt_v6x_syncht();
}

static void mt_s_op_tables(mt_v6x_ctx_t *c) {
    const mt_v6x_desc_t *d = c->d;
    if (c->s_kind == MT_S_QKV) {
        const uint32_t h4 = d->n_heads * 4u;
        const HVX_Vector *sc = (const HVX_Vector *)c->wc[0]->sc_sh;
        const float inv = (c->s_tab->cmax > 0.0f) ? (1.0f / c->s_tab->cmax) : 0.0f;
        for (uint32_t j = 0u; j < c->nt; ++j) {
            const uint32_t kind = (j >= 2u * h4) ? 2u : ((j >= h4) ? 1u : 0u);
            HVX_Vector r;
            if (kind < 2u) {
                r = Q6_Vsf_vmpy_VsfVsf(sc[j], mt_v6x_vsplat_f32(inv * (kind == 0u ? d->q_mul : 1.0f) * (1.0f / 16.0f)));
                r = Q6_Vsf_vmpy_VsfVsf(r, mt_v6x_load_u((kind == 0u ? d->qn_w : d->kn_w) + (size_t)(j & 3u) * 32u));
            } else {
                r = Q6_Vsf_vmpy_VsfVsf(sc[j], mt_v6x_vsplat_f32(inv));
            }
            mt_s_cu[j] = mt_s_hf2(r, r);
        }
    } else if (c->s_kind == MT_S_OUT16) {
        const HVX_Vector *sc = (const HVX_Vector *)c->wc[0]->sc_sh, *w = (const HVX_Vector *)d->post_eff_w;
        const HVX_Vector inv = mt_v6x_vsplat_f32((c->s_tab->cmax > 0.0f) ? (1.0f / c->s_tab->cmax) : 0.0f);
        for (uint32_t j = 0u; j < c->nt; ++j) mt_s_cu[j] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(sc[j], inv), w[j]);
        c->s_emax = 1.0f;
    } else {
        const HVX_Vector *w = (const HVX_Vector *)d->post_eff_w;
        HVX_Vector m = Q6_V_vzero();
        for (uint32_t j = 0u; j < c->nt; ++j) m = Q6_Vw_vmax_VwVw(m, Q6_V_vand_VV(w[j], Q6_V_vsplat_R(0x7FFFFFFF)));
        const float em = mt_v6x_bits_to_f32(mt_v6x_hmax_u32(m));
        c->s_emax = (em > 0.0f) ? em : 1.0f;
        const HVX_Vector vi = mt_v6x_vsplat_f32(1.0f / c->s_emax);
        for (uint32_t j = 0u; j < c->nt; j += 2u) {
            mt_s_ew[j >> 1] = Q6_Vh_vdeal_Vh(mt_s_hf2(Q6_Vsf_vmpy_VsfVsf(w[j], vi), Q6_Vsf_vmpy_VsfVsf(w[j + 1u], vi)));
        }
    }
    mt_v6x_syncht();
}

static bool mt_s_plan(const mt_v6x_desc_t *d, uint32_t kind, uint32_t vtcm_size, uint32_t n_hvx, mt_v6x_plan_t *out, mt_s_setup_t *s) {
    static const struct { uint8_t tr, bn, vc_m, read; uint16_t vh; } shape[5] = {
        {0, 0, 0, 0, 0}, {64, 1, 4, 4, 512}, {64, 4, 2, 4, 512}, {64, 2, 4, 4, 512}, {32, 2, 8, 2, 256}};
    const uint32_t bn = shape[kind].bn, vc_m = shape[kind].vc_m, vc_d = MT_V6X_MAX_VC_DEPTH;
    const uint32_t nt = d->N >> 5, kt = d->K >> 5, mt = mt_v6x_udiv32(d->M + shape[kind].tr - 1u, shape[kind].tr);
    const bool     hot = kind == MT_S_W2 && (d->flags & MT_V6X_FLAG_PROTOB_HOT64) != 0u;
    const uint32_t kh  = hot ? ((d->k_hot ? d->k_hot : 64u) >> 5) : 0u, cap = (d->stream_tune >> 16) & 31u;
    const uint32_t stage = (kind == MT_S_W2) ? 20480u : MT_V6X_ALIGN_UP(d->K * 16u, 512u);
    const size_t lim = mt_v6x_safe_vtcm_limit(vtcm_size);
    const size_t va_b = (size_t)kt * 2048u, vb_b = (size_t)bn * kt * 1024u, vh_b = MT_V6X_ALIGN_UP((size_t)nt * shape[kind].vh, 2048u);
    const size_t vc_b = MT_V6X_MAX((size_t)vc_m * bn * shape[kind].read * 1024u, (kind == MT_S_OUT16) ? 0u : (size_t)bn * 8192u);
    const size_t vx_b = (kind == MT_S_QKV) ? 16384u : (size_t)2u * kh * 2048u, vb_hot_b = (size_t)kh * 2048u, vc_hot_b = hot ? 4096u : 0u;
    if (lim == 0u || (vb_b & 2047u) != 0u || (nt & (bn - 1u)) != 0u) return false;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    const bool   a2_on  = (d->w_fmt == MT_V6X_WFMT_A2_0X26);
    const size_t vnib_b = a2_on ? MT_V6X_ALIGN_UP((size_t)bn * kt * 512u, 128u) : 0u;
    const size_t vsf_b  = a2_on ? MT_V6X_ALIGN_UP((size_t)bn * kt * 64u, 128u) : 0u;
#else
    const size_t vnib_b = 0u, vsf_b = 0u;
#endif
    const size_t fixed = MT_V6X_VTCM_HEADER_B + 2u * vb_b + vh_b + (size_t)vc_d * vc_b + 2u * vb_hot_b + (size_t)n_hvx * stage + 2u * (vnib_b + vsf_b);
    for (uint32_t sl = MT_V6X_MIN(mt, cap ? cap : MT_V6X_MAX_SLOTS); sl >= 1u; --sl) {
        const size_t used = fixed + (size_t)sl * (va_b + vx_b + 2u * vc_hot_b);
        if (used > lim) continue;
        memset(out, 0, sizeof(*out));
        out->slots = out->va_slots = sl;
        out->bn = out->vc_bn = bn;
        out->vc_m = vc_m;
        out->vc_depth = vc_d;
        out->n_waves = out->weight_passes = mt_v6x_udiv32(mt + sl - 1u, sl);
        out->n_chunks = mt_v6x_udiv32(nt, bn);
        out->va_slot_b = va_b;
        out->vb_one_b = vb_b;
        out->vh_one_b = vh_b;
        out->vc_one_b = vc_b;
        out->va_hot_slot_b = vx_b;
        out->vb_hot_one_b = vb_hot_b;
        out->vc_hot_one_b = (size_t)sl * vc_hot_b;
        out->vc_hot_cnt = hot ? 2u : 0u;
        out->vtcm_used = used;
        out->vtcm_limit = lim;
        out->use_2bank = out->vh_resident = true;
        out->use_hot_wave = hot;
        s->stage_b = stage;
        s->mt = mt;
        s->tr = shape[kind].tr;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
        s->a2_vnib_b = vnib_b;
        s->a2_vsf_b  = vsf_b;
#endif
        return true;
    }
    return false;
}

static uint32_t mt_s_kind_of(const mt_v6x_env_t *env, const mt_v6x_desc_t *d) {
    const uint32_t must = MT_V6X_FLAG_X_IS_BF16 | MT_V6X_FLAG_USE_SWAPACC | MT_V6X_FLAG_HW_DMA_CHAIN | MT_V6X_FLAG_B_STATIC;
    const uint32_t not = MT_V6X_FLAG_X_IS_F32 | MT_V6X_FLAG_FORCE_VY_VTCM | MT_V6X_FLAG_COOP_SIM | MT_V6X_FLAG_FORCE_4BANK |
                         MT_V6X_FLAG_FORCE_WS1PASS | MT_V6X_FLAG_NO_STAGGER;
    const bool dual = (d->flags & MT_V6X_FLAG_DUAL_U8) != 0u, h32 = (d->flags & MT_V6X_FLAG_USE_H32) != 0u;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    const bool a2_on = (d->w_fmt == MT_V6X_WFMT_A2_0X26);
#else
    const bool a2_on = false;
#endif
    if ((d->w_fmt != MT_V6X_WFMT_INT8 && !a2_on) || (a2_on && (dual || ((uintptr_t)d->w0 & 31u) != 0u)) ||
        (d->flags & must) != must || (d->flags & not) != 0u || (!dual && !a2_on && d->col_wsum0 == NULL) ||
        d->force_slots != 0u || d->force_bn != 0u || (d->stream_tune & 1u) != 0u || ((uintptr_t)d->a_ptr & 127u) != 0u ||
        env->is_sim_single_thread || env->hmx_start == NULL || env->hmx_wait == NULL) return MT_S_OFF;
    if (d->epi_mode == MT_V6X_EPI_POSTNORM_RES_F16) {
        const uintptr_t al = (uintptr_t)d->x_res_f16 | (uintptr_t)d->c_ptr | (uintptr_t)d->post_eff_w | (uintptr_t)d->y_stage_f16;
        const bool hot = (d->flags & MT_V6X_FLAG_PROTOB_HOT64) != 0u;
        if ((al & 127u) != 0u || (d->N & 63u) != 0u || d->y_stage_f16 == NULL) return MT_S_OFF;
        if (d->pro_mode == MT_V6X_PRO_BF16_ROT && !dual && d->a_row_minmax != NULL &&
            (!hot || ((uintptr_t)d->hot_act_f32 & 127u) == 0u)) return MT_S_W2;
        if (d->pro_mode == MT_V6X_PRO_RAW_F16 && h32 && !hot) return dual ? MT_S_OUT16 : MT_S_OUT8;
    }
    if (d->epi_mode == MT_V6X_EPI_QKV_NORM_ROPE_F16 && d->pro_mode == MT_V6X_PRO_FUSED_OP70_BF16 && h32 && !dual) {
        const uintptr_t al = (uintptr_t)d->c_ptr | (uintptr_t)d->k_out_f16 | (uintptr_t)d->v_out_f16 | (uintptr_t)d->pe_cs;
        if ((al & 127u) == 0u && d->head_dim == 128u && d->N == d->n_heads * 384u) return MT_S_QKV;
    }
    return MT_S_OFF;
}

static bool mt_s_accept(const mt_v6x_env_t *env, const mt_v6x_desc_t *d, mt_v6x_plan_t *plan, mt_s_setup_t *s) {
    const uint32_t kind = mt_s_kind_of(env, d);
    if (kind == MT_S_OFF || !mt_s_plan(d, kind, env->vtcm_size, env->n_hvx, plan, s)) return false;
    const int32_t *wsum_key = d->col_wsum0;
    const int8_t  *lut_key  = d->lut16;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    if (d->w_fmt == MT_V6X_WFMT_A2_0X26) {
        hf_a2_prebaked_vh_view_t vhv;
        if (!hf_a2_locate_prebaked_vh(d->w0, HF_FMT_HWDEC_MULSCALE4_G8, d->N, d->K, d->w0_size_bytes, NULL, &vhv) ||
            !vhv.valid || !vhv.vh_full || !vhv.sc_sh_full || !vhv.ws_sc_full || !vhv.wsum_full) {
            return false;
        }
        s->a2_vh_src = vhv.vh_full;
        s->a2_sc_sh  = vhv.sc_sh_full;
        s->a2_ws_sc  = vhv.ws_sc_full;
        s->a2_wsum   = vhv.wsum_full;
        wsum_key     = vhv.wsum_full;
        lut_key      = (const int8_t *)d->a2_lut256;
    }
#endif
    s->kind = kind;
    s->vy = plan->slots;
    if (kind != MT_S_QKV) {
        const uint32_t room = MT_V6X_MIN(mt_v6x_udiv32(d->y_stage_bytes, s->tr * 2u * d->N), mt_v6x_udiv32(MT_S_SQ_N * 4u, s->tr));
        s->vy = MT_V6X_MIN(MT_V6X_MIN(2u * plan->slots, s->mt), MT_V6X_MIN(room, MT_V6X_MAX_VY));
        if (s->vy < MT_V6X_MIN(plan->slots, s->mt)) return false;
    }
    s->relax = (kind == MT_S_OUT16 || d->w_fmt == MT_V6X_WFMT_A2_0X26) ? 0u : ((kind == MT_S_QKV) ? 1u : 2u);
    s->e = mt_v6x_wcache_acquire(0u, d->w0, d->col_scale0, wsum_key, d->N, d->K, (uint32_t)d->w_fmt | MT_S_KEY | (kind << 12),
                                 lut_key, true, NULL, &s->hit);
    if (s->e == NULL || s->e < mt_v6x_wcache || s->e >= mt_v6x_wcache + MT_V6X_WCACHE_SLOTS) return false;
    s->t = &mt_s_tab[s->e - mt_v6x_wcache];
    if (!mt_s_tab_ensure(s->t, d->N)) return false;
    if (!s->e->valid || s->t->w_ptr != d->w0) {
        s->hit = false;
        s->t->ban = false;
    }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    if (mt_s_a2_redo_4b_flag && d->w_fmt == MT_V6X_WFMT_A2_0X26) return true;
#endif
    return !s->t->ban;
}

static void mt_s_setup(const mt_v6x_env_t *env, const mt_v6x_desc_t *d, mt_v6x_plan_t *plan, mt_s_setup_t *s) {
    memset(s, 0, sizeof(*s));
    if (!mt_s_accept(env, d, plan, s)) memset(s, 0, sizeof(*s));
}

static void mt_s_bind(mt_v6x_ctx_t *c, const mt_s_setup_t *s) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t tn = d->stream_tune;
    c->s_kind    = s->kind;
    c->s_tr      = s->tr;
    c->s_rgs     = s->tr >> 2;
    c->s_yb      = s->tr * 64u;
    c->s_stage_b = s->stage_b;
    c->s_tab     = s->t;
    c->s_relax   = s->relax;
    c->s_a_byp   = mt_s_region_has(d->a_ptr, (size_t)d->M * d->K * 2u) ? 1u : 0u;
    c->s_x_byp   = (s->kind != MT_S_QKV && mt_s_region_has(d->x_res_f16, (size_t)d->M * d->N * 2u)) ? 1u : 0u;
    c->s_fin_cap  = ((tn >> 4) & 15u) ? ((tn >> 4) & 15u) : MT_V6X_MAX_W;
    c->s_pack_cap = ((tn >> 8) & 15u) ? ((tn >> 8) & 15u) : MT_V6X_MAX_W;
    c->s_fed      = ((tn >> 12) & 15u) ? ((tn >> 12) & 15u) : MT_V6X_MAX_SLOTS;
    c->s_gap      = ((tn >> 24) & 63u) ? ((tn >> 24) & 63u) - 1u : 0u;
    c->wc[0]        = s->e;
    c->vh_ddr[0]    = s->e->vh_ddr;
    c->col_sc_sh[0] = s->e->sc_sh;
    c->col_ws_sc[0] = s->e->ws_sc;
    c->vh_prebaked  = s->hit;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    c->s_a2_on = (d->w_fmt == MT_V6X_WFMT_A2_0X26);
    c->s_a2_redo_4b = c->s_a2_on && mt_s_a2_redo_4b_flag;
    if (c->s_a2_on) {
        c->s_a2_vh_src = s->a2_vh_src;
        c->s_a2_sc_sh  = s->a2_sc_sh;
        c->s_a2_ws_sc  = s->a2_ws_sc;
        c->s_a2_wsum   = s->a2_wsum;
        if (d->a2_lut256 != NULL) {
            memcpy(c->s_a2_lut, d->a2_lut256, 256u);
        } else {
            hf_nf4_1l_prep_hvx_lut16(c->s_a2_lut, HF_NF4_2L_CANONICAL_CB16);
            hf_hwdec_prep_hvx_scalelut16(c->s_a2_lut + 128u, NULL);
        }
        mt_v6x_dccleaninva_range(c->s_a2_lut, sizeof(c->s_a2_lut));
        mt_v6x_syncht();
        const uint32_t tot_pairs = (c->plan.bn * c->kt) >> 1;
        uint32_t segs = c->env->n_hvx;
        if (segs > tot_pairs) segs = tot_pairs;
        if (segs == 0u) segs = 1u;
        c->s_a2_segs     = segs;
        c->s_a2_seg_base = mt_v6x_udiv32(tot_pairs, segs);
        c->s_a2_seg_rem  = tot_pairs - c->s_a2_seg_base * segs;
        atomic_store_explicit(&c->s_a2_u_state[0], 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&c->s_a2_u_state[1], 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&c->s_a2_u_done[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&c->s_a2_u_done[1], 0u, memory_order_relaxed);
    }
#endif
}

static void mt_s_prepare(mt_v6x_ctx_t *c) {
    mt_s_tab_t *t = c->s_tab;
    if (!c->vh_prebaked) {
        atomic_store_explicit(&c->s_claim, 0u, memory_order_relaxed);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
        c->env->run_hvx(c->env, c->s_a2_on ? mt_s_bake_a2_columns : mt_s_bake_columns, c);
#else
        c->env->run_hvx(c->env, mt_s_bake_columns, c);
#endif
        c->env->run_hvx(c->env, mt_s_bake_steps, c);
        t->w_ptr = c->d->w0;
        c->wc[0]->valid = true;
    }
}

static inline float mt_s_absmax(const float *p, uint32_t n) {
    HVX_Vector m = Q6_V_vzero();
    for (uint32_t k = 0u; k < n; k += 32u) m = Q6_Vw_vmax_VwVw(m, Q6_V_vand_VV(*(const HVX_Vector *)(p + k), Q6_V_vsplat_R(0x7FFFFFFF)));
    return mt_v6x_bits_to_f32(mt_v6x_hmax_u32(m));
}

static inline HVX_Vector *mt_s_hot_rows(const mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg) {
    return (HVX_Vector *)(c->va_hot + ((size_t)c->slot_lut[tile] * 2u + (rg >> 3)) * (size_t)c->kt_hot * 2048u) + (rg & 7u) * 2u;
}

static __attribute__((noinline)) void mt_s_pack_w2(mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg, mt_s_thr_t *th) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t ith = th->ith;
    const uint32_t K = c->K, row0 = tile * 64u + rg * 4u, nv = MT_V6X_MIN(4u, c->M - row0), kh = c->k_hot;
    const float unit1 = c->s_tab->cmax * MT_S_DOWN;
    HVX_Vector mz[4], ib[4], il[4], hk[4];
    bool wide = false;
    for (uint32_t q = 0u; q < 4u; ++q) {
        int32_t zp = 128;
        hk[q] = ib[q] = il[q] = Q6_V_vzero();
        if (q < nv) {
            const uint32_t r = row0 + q;
            float lo = MT_V6X_MIN(d->a_row_minmax[2u * r], 0.0f);
            float rng = MT_V6X_MAX(MT_V6X_MAX(d->a_row_minmax[2u * r + 1u], 0.0f) - lo, 1e-8f);
            if (c->protob_hot) {
                const float need = mt_s_absmax(d->hot_act_f32 + (size_t)r * kh, kh) * (255.0f / MT_S_HOT_MAX) / unit1;
                if (need > rng) { rng = need; lo = -0.5f * need; }
            }
            const float inv = 255.0f / rng, sa = rng * (1.0f / 255.0f);
            const uint32_t up = mt_v6x_f32_to_bits(inv) & 0xFFFF0000u, rest = mt_v6x_f32_to_bits(inv - mt_v6x_bits_to_f32(up)) & 0xFFFF0000u;
            zp = mt_v6x_round_nonneg_i32(-lo * inv);
            if (zp > 255) zp = 255;
            if (K >= 1024u && (zp < 20 || zp > 235)) wide = true;
            mt_v6x_row_sa[r] = sa;
            mt_v6x_row_zp[r] = (uint32_t)zp;
            ib[q] = Q6_V_vsplat_R((int32_t)(up | (up >> 16)));
            il[q] = Q6_V_vsplat_R((int32_t)(rest | (rest >> 16)));
            hk[q] = mt_v6x_vsplat_f32(1.0f / (sa * unit1));
        }
        mz[q] = mt_v6x_vsplat_f32(12582912.0f + (float)zp);
    }
    if (wide) atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
    if (c->protob_hot) {
        HVX_Vector *t = mt_s_hot_rows(c, tile, rg);
        for (uint32_t k = 0u; k < kh; k += 32u, t += 16) {
            HVX_Vector v[4];
            for (uint32_t q = 0u; q < 4u; ++q) {
                v[q] = (q < nv) ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(d->hot_act_f32 + (size_t)(row0 + q) * kh + k), hk[q]) : Q6_V_vzero();
            }
            t[0] = mt_s_hf2(v[0], v[1]);
            t[1] = mt_s_hf2(v[2], v[3]);
        }
    }

    const uint8_t *src = (const uint8_t *)d->a_ptr + (size_t)row0 * K * 2u;
    HVX_Vector *v = (HVX_Vector *)mt_v6x_va_slot_rg(c, tile, rg);
    const uint32_t half = c->s_stage_b >> 1, step = (half >> 3) & ~127u;
    uint8_t *st = c->s_stage + (size_t)ith * c->s_stage_b;
    uint32_t k0 = 0u, b = 0u, n = 0u;
    mt_s_dma_put(ith, &n, st, src, MT_V6X_MIN(step, K) * 2u, nv, K * 2u, c->s_a_byp);
    mt_s_dma_go(ith, n);
    while (k0 < K) {
        const uint32_t kn = MT_V6X_MIN(step, K - k0), k1 = k0 + kn;
        while (mt_s_try_drain(c, th) || mt_s_try_a2_unpack(c)) { }
        mt_s_dma_wait(ith);
        mt_s_settle(c, th);
        if (k1 < K) {
            n = 0u;
            mt_s_dma_put(ith, &n, st + (size_t)(b ^ 1u) * half, src + (size_t)k1 * 2u, MT_V6X_MIN(step, K - k1) * 2u, nv, K * 2u, c->s_a_byp);
            mt_s_dma_go(ith, n);
        }
        const uint8_t *s0 = st + (size_t)b * half;
        const size_t   rs = (size_t)kn * 2u;
        const HVX_Vector *r0 = (const HVX_Vector *)s0;
        const HVX_Vector *r1 = (nv > 1u) ? (const HVX_Vector *)(s0 + rs) : r0;
        const HVX_Vector *r2 = (nv > 2u) ? (const HVX_Vector *)(s0 + 2u * rs) : r0;
        const HVX_Vector *r3 = (nv > 3u) ? (const HVX_Vector *)(s0 + 3u * rs) : r0;

        #define MT_S_Q(X, Q) ({ const HVX_VectorPair _p = Q6_Wsf_vmpyacc_WsfVbfVbf(Q6_Wsf_vmpy_VbfVbf((X), ib[Q]), (X), il[Q]); \
                                Q6_Vh_vshuffe_VhVh(Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(_p), mz[Q]), Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(_p), mz[Q])); })
        for (uint32_t i = 0u; i < (kn >> 6); ++i, v += 32) {
            const HVX_Vector x01 = Q6_Vub_vsat_VhVh(MT_S_Q(r1[i], 1), MT_S_Q(r0[i], 0));
            const HVX_Vector x23 = Q6_Vub_vsat_VhVh(MT_S_Q(r3[i], 3), MT_S_Q(r2[i], 2));
            const HVX_VectorPair w = Q6_W_vshuff_VVR(x23, x01, -2);
            v[0]  = Q6_V_lo_W(w);
            v[16] = Q6_V_hi_W(w);
        }
        #undef MT_S_Q
        k0 = k1;
        b ^= 1u;
    }
}

typedef struct { uint32_t hi, lo; float un; } mt_s_span_t;

static inline __attribute__((always_inline)) void mt_s_fwht(HVX_Vector e, HVX_Vector o, HVX_Vector *ps, HVX_Vector *pd) {
    e = Q6_Vw_equals_Vsf(e);
    o = Q6_Vw_equals_Vsf(o);
    HVX_Vector s = Q6_Vw_vadd_VwVw(e, o), d = Q6_Vw_vsub_VwVw(e, o);
    MT_V6X_F16_ISTAGE(s, d, 4);
    MT_V6X_F16_ISTAGE(s, d, 8);
    MT_V6X_F16_ISTAGE(s, d, 16);
    MT_V6X_F16_ISTAGE(s, d, 32);
    *ps = s;
    *pd = d;
}

static inline __attribute__((always_inline)) void mt_s_fwht_loop(const HVX_Vector *x, uint32_t n64, uint32_t e, const bool f16, HVX_Vector *tmp, mt_s_span_t *sp) {
    const HVX_Vector z = Q6_V_vzero(), *wf = (const HVX_Vector *)mt_v6x_f16_wf, one = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector ve = f16 ? Q6_V_vsplat_R((int32_t)(e << 23)) : Q6_Vh_vsplat_R((int32_t)(e << 7));
    HVX_Vector vn = Q6_V_vsplat_R(0x7FFFFFFF), vx = Q6_V_vsplat_R((int32_t)0x80000000u);
    for (uint32_t i = 0u; i < n64; ++i, wf += 2, tmp += 2) {
        HVX_Vector a, b, s, d;
        if (f16) {
            const HVX_VectorPair p = Q6_Wsf_vmpy_VhfVhf(x[i], one);
            a = Q6_Vw_vadd_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p), wf[0])), ve);
            b = Q6_Vw_vadd_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p), wf[1])), ve);
        } else {
            const HVX_Vector y = Q6_Vh_vadd_VhVh(x[i], ve);
            a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vh_vshuffe_VhVh(y, z), wf[0]));
            b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vh_vshuffo_VhVh(y, z), wf[1]));
        }
        mt_s_fwht(a, b, &s, &d);
        tmp[0] = s;
        tmp[1] = d;
        vn = Q6_Vw_vmin_VwVw(vn, Q6_Vw_vmin_VwVw(s, d));
        vx = Q6_Vw_vmax_VwVw(vx, Q6_Vw_vmax_VwVw(s, d));
    }
    const int32_t mx = (int32_t)mt_v6x_hmax_u32(vx), mn = (int32_t)mt_v6x_hmax_u32(Q6_Vw_vsub_VwVw(z, vn));
    sp->hi = (mx > 0) ? (uint32_t)mx : 0u;
    sp->lo = (mn > 0) ? (uint32_t)mn : 0u;
}

static __attribute__((noinline)) int mt_s_row_bf16(const mt_v6x_ctx_t *c, const HVX_Vector *x, HVX_Vector *tmp, mt_s_span_t *sp) {
    const uint32_t n64 = c->K >> 6;
    const float wfm = mt_v6x_f16_wf_max;
    HVX_VectorPair s0 = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero()), s1 = s0;
    for (uint32_t i = 0u; i < n64; i += 2u) {
        s0 = Q6_Wsf_vmpyacc_WsfVbfVbf(s0, x[i], x[i]);
        s1 = Q6_Wsf_vmpyacc_WsfVbfVbf(s1, x[i + 1u], x[i + 1u]);
    }
    const float sq = mt_v6x_hsum_f32(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(s0), Q6_V_hi_W(s0)),
                                                        Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(s1), Q6_V_hi_W(s1))));
    if (sq == 0.0f) return 0;
    const float mean = sq * (1.0f / (float)c->K);
    if (!mt_v6x_isfinite_f32(mean) || !(mean > 0.0f)) return -1;
    const float inv_rms = mt_v6x_rsqrtf_exact(mean + c->d->op70_eps);
    if (!mt_v6x_isfinite_f32(inv_rms)) return -1;
    const uint32_t eb = (mt_v6x_f32_to_bits(32.0f * wfm * wfm * sq) >> 23) & 0xFFu;
    const int32_t e2 = 184 - (int32_t)eb;
    if (eb == 0u || eb == 0xFFu || e2 < 0 || e2 > 180) return -1;
    const uint32_t e = (uint32_t)e2 >> 1;
    mt_s_fwht_loop(x, n64, e, false, tmp, sp);
    sp->un = mt_v6x_bits_to_f32((127u - e) << 23) * inv_rms;
    return 1;
}

static __attribute__((noinline)) int mt_s_row_f16(const mt_v6x_ctx_t *c, const HVX_Vector *x, HVX_Vector *tmp, mt_s_span_t *sp) {
    const uint32_t n64 = c->K >> 6;
    const HVX_Vector v_abs = Q6_Vh_vsplat_R(0x7FFF);
    HVX_Vector m = Q6_V_vzero();
    for (uint32_t i = 0u; i < n64; ++i) m = Q6_Vh_vmax_VhVh(m, Q6_V_vand_VV(x[i], v_abs));
    const uint32_t xm = mt_v6x_hmax_u16(m);
    if (xm == 0u) return 0;
    if (xm >= 0x7C00u) return -1;
    const uint32_t eb = (mt_v6x_f32_to_bits(32.0f * mt_v6x_f16_wf_max * mt_v6x_f16_bits_to_f32((uint16_t)xm)) >> 23) & 0xFFu;
    const int32_t e = 156 - (int32_t)eb;
    if (eb == 0u || eb == 0xFFu || e < 0 || e > 100) return -1;
    mt_s_fwht_loop(x, n64, (uint32_t)e, true, tmp, sp);
    sp->un = mt_v6x_bits_to_f32((127u - (uint32_t)e) << 23);
    return 1;
}

static bool mt_s_codes_u8(const mt_v6x_ctx_t *c, const HVX_Vector *tmp, const mt_s_span_t *sp, uint32_t r, HVX_Vector *u, bool *wide) {
    const uint32_t am = MT_V6X_MAX(sp->hi, sp->lo);
    if (am == 0u) return false;
    const uint32_t nb = 32u - (uint32_t)__builtin_clz(am), sh = (nb > 15u) ? (nb - 15u) : 0u;
    const float rng = (float)(sp->hi + sp->lo);
    int32_t zp = mt_v6x_round_nonneg_i32((float)sp->lo * (255.0f / rng));
    if (zp > 255) zp = 255;

    const int32_t mul = mt_v6x_round_nonneg_i32(16320.0f * mt_v6x_bits_to_f32((127u + sh + 15u) << 23) / rng);
    if (sh > 15u || mul > 32767) return false;
    mt_v6x_row_sa[r] = rng * (1.0f / 255.0f) * sp->un;
    mt_v6x_row_zp[r] = (uint32_t)zp;
    if (c->K >= 1024u && (zp < 20 || zp > 235)) *wide = true;
    const HVX_Vector zo = Q6_Vh_vsplat_R(zp * 64);
    const int32_t m2 = (int32_t)((uint32_t)mul | ((uint32_t)mul << 16));
    for (uint32_t i = 0u; i < (c->K >> 7); ++i, tmp += 4) {
        const HVX_Vector h0 = Q6_Vh_vasr_VwVwR_rnd_sat(tmp[1], tmp[0], (int32_t)sh), h1 = Q6_Vh_vasr_VwVwR_rnd_sat(tmp[3], tmp[2], (int32_t)sh);
        u[i] = Q6_Vub_vasr_VhVhR_rnd_sat(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhRh_s1_rnd_sat(h1, m2), zo),
                                         Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhRh_s1_rnd_sat(h0, m2), zo), 6);
    }
    return true;
}

static int32_t mt_s_shift_u16(const mt_s_span_t *sp, uint32_t r) {
    const uint32_t am = MT_V6X_MAX(sp->hi, sp->lo);
    if (am == 0u) return -1;
    const uint32_t nb = 32u - (uint32_t)__builtin_clz(am), sh = (nb > 15u) ? (nb - 15u) : 0u;
    if (sh > 15u) return -1;
    mt_v6x_row_sa[r] = (float)(1u << sh) * sp->un;
    mt_v6x_row_zp[r] = 128u;
    return (int32_t)sh;
}

static void mt_s_planes_u16(HVX_Vector *t, const HVX_Vector *a, const HVX_Vector *b, int32_t sa, int32_t sb, uint32_t n64) {
    const HVX_Vector mid = Q6_Vh_vsplat_R(0x8000);
    for (uint32_t i = 0u; i < n64; ++i, a += 2, b += 2, t += 32) {
        const HVX_Vector u = Q6_V_vxor_VV(Q6_Vh_vasr_VwVwR_rnd_sat(a[1], a[0], sa), mid), v = Q6_V_vxor_VV(Q6_Vh_vasr_VwVwR_rnd_sat(b[1], b[0], sb), mid);
        HVX_VectorPair w = Q6_W_vdeal_VVR(v, u, 21);
        w = Q6_W_vdeal_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), 40);
        w = Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), 82);
        t[0]  = Q6_V_lo_W(w);
        t[16] = Q6_V_hi_W(w);
    }
}

static void mt_s_pack_pe(const mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg) {
    const uint32_t row0 = tile * 64u + rg * 4u, nv = MT_V6X_MIN(4u, c->M - row0);
    const float *pe = c->d->pe_cs + (size_t)(c->d->qkv_row_offset + row0) * 128u;
    HVX_Vector *o = (HVX_Vector *)(c->va_hot + (size_t)c->slot_lut[tile] * c->plan.va_hot_slot_b) + (size_t)rg * 8u;
    for (uint32_t h = 0u; h < 2u; ++h) {
        HVX_Vector cs[4], sn[4];
        for (uint32_t q = 0u; q < 4u; ++q) {
            const HVX_Vector *p = (const HVX_Vector *)(pe + (size_t)(q < nv ? q : 0u) * 128u + (size_t)h * 64u);
            const HVX_VectorPair w = Q6_W_vdeal_VVR(p[1], p[0], -4);
            cs[q] = Q6_V_lo_W(w);
            sn[q] = Q6_V_hi_W(w);
        }
        o[h * 4u + 0u] = mt_s_hf2(cs[0], cs[2]);
        o[h * 4u + 1u] = mt_s_hf2(sn[0], sn[2]);
        o[h * 4u + 2u] = mt_s_hf2(cs[1], cs[3]);
        o[h * 4u + 3u] = mt_s_hf2(sn[1], sn[3]);
    }
}

static void mt_s_blank_rows(const mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg) {
    const bool dual = c->s_kind == MT_S_OUT16;
    HVX_Vector *t = (HVX_Vector *)(c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b) + (dual ? 2u * rg : rg);
    const HVX_Vector mid = Q6_Vb_vsplat_R(0x80), v = dual ? Q6_V_lo_W(Q6_W_vshuff_VVR(mid, Q6_V_vzero(), -32)) : mid;
    for (uint32_t k = 0u; k < c->kt; ++k, t += 16) {
        t[0] = v;
        if (dual) t[1] = v;
    }
}

static __attribute__((noinline)) void mt_s_pack_rows(mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg, mt_s_thr_t *th) {
    const bool dual = c->s_kind == MT_S_OUT16, qkv = c->s_kind == MT_S_QKV;
    const uint32_t ith = th->ith, K = c->K, row0 = tile * c->s_tr + rg * 4u, nv = MT_V6X_MIN(4u, c->M - row0), rb = K * 2u, half = K * 4u;
    const uint8_t *src = (const uint8_t *)c->d->a_ptr + (size_t)row0 * rb;
    uint8_t *st = c->s_stage + (size_t)ith * c->s_stage_b;
    HVX_Vector *h0 = (HVX_Vector *)(st + 2u * (size_t)half), *h1 = (HVX_Vector *)(st + 3u * (size_t)half);
    int32_t sh[2] = {0, 0};
    bool wide = false;
    uint32_t n = 0u;
    mt_s_dma_put(ith, &n, st, src, rb, MT_V6X_MIN(nv, 2u), rb, c->s_a_byp);
    mt_s_dma_go(ith, n);
    mt_v6x_f16_wf_ready(c);
    bool ok = mt_v6x_f16_wf_max > 1e-6f && mt_v6x_f16_wf_max < 1e6f;
    if (qkv) mt_s_pack_pe(c, tile, rg);
    for (uint32_t q = 0u; q < 4u; ++q) {
        HVX_Vector *h = (dual && (q & 1u)) ? h1 : h0;
        while ((!qkv && mt_s_try_drain(c, th)) || mt_s_try_a2_unpack(c)) { }
        if (q == 0u || (q == 2u && nv > 2u)) {
            mt_s_dma_wait(ith);
            mt_s_settle(c, th);
        }
        if (q == 0u && nv > 2u) {
            n = 0u;
            mt_s_dma_put(ith, &n, st + half, src + 2u * (size_t)rb, rb, nv - 2u, rb, c->s_a_byp);
            mt_s_dma_go(ith, n);
        }
        mt_s_span_t sp = {0u, 0u, 0.0f};
        int rc = 0;
        if (q < nv) {
            const HVX_Vector *x = (const HVX_Vector *)(st + (size_t)(q >> 1) * half + (size_t)(q & 1u) * rb);
            rc = qkv ? mt_s_row_bf16(c, x, h, &sp) : mt_s_row_f16(c, x, h, &sp);
            if (rc < 0) ok = false;
            if (rc == 0) {
                mt_v6x_row_sa[row0 + q] = 0.0f;
                mt_v6x_row_zp[row0 + q] = 128u;
            }
        }
        if (dual) {
            if (rc > 0) {
                sh[q & 1u] = mt_s_shift_u16(&sp, row0 + q);
                if (sh[q & 1u] < 0) ok = false;
            } else {
                sh[q & 1u] = 0;
                for (uint32_t i = 0u; i < (K >> 5); ++i) h[i] = Q6_V_vzero();
            }
            if ((q & 1u) != 0u && ok) {
                mt_s_planes_u16((HVX_Vector *)(c->va + (size_t)c->slot_lut[tile] * c->plan.va_slot_b) + 2u * rg + (q >> 1), h0, h1, sh[0], sh[1], K >> 6);
            }
        } else {
            HVX_Vector *u = (HVX_Vector *)((uint8_t *)h1 + (size_t)q * K);
            if (rc > 0) ok = mt_s_codes_u8(c, h0, &sp, row0 + q, u, &wide) && ok;
            else        for (uint32_t i = 0u; i < (K >> 7); ++i) u[i] = Q6_Vb_vsplat_R(0x80);
        }
    }
    if (!ok) {
        if (qkv) {
            mt_v6x_pack_op70_bf16_h32_rg(c, tile, rg, ith);
        } else if (!dual) {
            mt_v6x_pack_raw_f16_h32_rg(c, tile, rg, ith);
        } else {
            mt_s_mark_bad(c, tile);
            mt_s_blank_rows(c, tile, rg);
        }
        return;
    }
    if (dual) return;
    if (wide) atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
    const HVX_Vector *u = h1;
    const uint32_t nu = K >> 7;
    HVX_Vector *t = (HVX_Vector *)mt_v6x_va_slot_rg(c, tile, rg);
    for (uint32_t i = 0u; i < nu; ++i, ++u, t += 64) {
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(u[nu], u[0], 1), p23 = Q6_W_vshuff_VVR(u[3u * nu], u[2u * nu], 1);
        const HVX_VectorPair w01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), 66);
        const HVX_VectorPair w23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), 66);
        t[0] = Q6_V_lo_W(w01); t[16] = Q6_V_hi_W(w01); t[32] = Q6_V_lo_W(w23); t[48] = Q6_V_hi_W(w23);
    }
}

static void mt_s_fill_rg(mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg) {
    const uint32_t row0 = tile * c->s_tr + rg * 4u;
    const bool qkv = c->s_kind == MT_S_QKV;
    const float eps = qkv ? 32.0f * c->d->qk_eps : (float)c->N * c->d->post_eps;
    const float cm = (qkv || c->s_kind == MT_S_OUT16) ? c->s_tab->cmax : c->s_tab->cmax * MT_S_DOWN;
    uint32_t z[4] = {0u, 0u, 0u, 0u}, f[4] = {0u, 0u, 0u, 0u}, zr = 0u;
    mt_s_rg_t *g = &mt_s_rg[row0 >> 2];
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = row0 + q;
        mt_s_eps[r] = 1.0f;
        if (r >= c->M || !(mt_v6x_row_sa[r] > 0.0f)) continue;
        const float unit = mt_v6x_row_sa[r] * cm;
        const int32_t zz = 128 - (int32_t)mt_v6x_row_zp[r];
        z[q] = (uint32_t)(MT_V6X_MIN(zz, 127) * 256) & 0xFFFFu;
        zr = MT_V6X_MAX(zr, (uint32_t)((zz < 0) ? -zz : zz));
        mt_s_eps[r] = eps / (unit * unit);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
        const bool skip_u16_guard = c->s_a2_redo_4b;
#else
        const bool skip_u16_guard = false;
#endif
        if (!skip_u16_guard && !(unit > 1e-10f && unit < 1e10f)) mt_s_mark_bad(c, tile);
        if (qkv) {
            if (!skip_u16_guard && !(unit >= 1e-4f && unit * 16384.0f < 65000.0f)) mt_s_mark_bad(c, tile);
            f[q] = mt_v6x_f32_to_f16_bits(unit);
        }
    }
    g->z02 = z[0] | (z[2] << 16); g->z13 = z[1] | (z[3] << 16);
    g->zr = zr;
    g->r02 = f[0] | (f[2] << 16); g->r13 = f[1] | (f[3] << 16);
}

static void mt_s_pack_rg(mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg, mt_s_thr_t *th) {
    if (c->s_kind != MT_S_QKV) {
        for (uint32_t rb = 0u; rb < c->plan.vc_depth; ++rb) mt_s_sq_of(c, rb, tile)[rg].k = mt_s_sq_of(c, rb, tile)[rg].f = Q6_V_vzero();
    }
    if (tile * c->s_tr + rg * 4u >= c->M) {
        mt_s_blank_rows(c, tile, rg);
        if (c->protob_hot) {
            HVX_Vector *t = mt_s_hot_rows(c, tile, rg);
            for (uint32_t k = 0u; k < c->kt_hot; ++k) t[k * 16u] = t[k * 16u + 1u] = Q6_V_vzero();
        }
    } else if (c->s_kind == MT_S_W2) {
        mt_s_pack_w2(c, tile, rg, th);
    } else {
        mt_s_pack_rows(c, tile, rg, th);
    }
    mt_s_fill_rg(c, tile, rg);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    if (c->s_a2_redo_4b) atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
#endif
#ifdef A2_PROF
    if ((c->d->stream_tune & (1u << 22)) != 0u && c->s_kind != MT_S_OUT16 && tile % 3u == 1u) atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
    if ((c->d->stream_tune & (1u << 23)) != 0u && ((tile & 3u) == 2u || tile + 1u == c->mt)) mt_s_mark_bad(c, tile);
#endif
}

#define MT_S_READ16(HI, LO, CZ, Z02, Z13, A02, A13) do { \
        const HVX_Vector _x = Q6_V_vxor_VV((HI), v80); \
        (A02) = Q6_Vh_vadd_VhVh_sat(Q6_Vb_vshuffe_VbVb(_x, (LO)), Q6_Vh_vmpy_VhVh_s1_rnd_sat((CZ), (Z02))); \
        (A13) = Q6_Vh_vadd_VhVh_sat(Q6_Vb_vshuffo_VbVb(_x, (LO)), Q6_Vh_vmpy_VhVh_s1_rnd_sat((CZ), (Z13))); \
    } while (0)

static inline __attribute__((always_inline)) HVX_Vector mt_s_energy(HVX_Vector a, HVX_Vector b) {
    const HVX_VectorPair p = Q6_W_vdeal_VVR(Q6_Vsf_vdmpy_VhfVhf(b, b), Q6_Vsf_vdmpy_VhfVhf(a, a), -4);
    return Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static inline __attribute__((always_inline)) void mt_s_drain_u8_body(mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j, uint32_t pos, uint32_t pj, const bool hot) {
    const uint32_t tile = (uint32_t)j->tile0 + pos, row0 = tile * 64u, nj = (uint32_t)j->n_tile0 + pj;
    const uint32_t nrg = ((MT_V6X_MIN(64u, c->M - row0) + 7u) >> 3) * 2u;
    const HVX_Vector *hi = (const HVX_Vector *)(c->vc[j->ring_b][0] + ((size_t)pos * j->bn_cur + pj) * 4096u), *lo = hi + 16;
    const HVX_Vector *ht = hot ? (const HVX_Vector *)(c->vc_hot[j->hot_b] + (size_t)c->slot_lut[tile] * 4096u) : NULL;
    HVX_Vector *out = (HVX_Vector *)(mt_s_y_tile(c, tile) + (size_t)nj * 4096u);
    mt_s_sum_t *sq = mt_s_sq_of(c, j->ring_b, tile);
    const mt_s_rg_t *g = mt_s_rg + (row0 >> 2);
    const HVX_Vector v80 = Q6_Vb_vsplat_R(0x80), cz = c->s_tab->cz[nj], cs = c->s_tab->cs[nj];
    HVX_Vector top = Q6_V_vzero(), bot = Q6_V_vnot_V(Q6_V_vzero());
    for (uint32_t rg = 0u; rg < nrg; rg += 2u) {
        const HVX_Vector h0 = hi[rg], h1 = hi[rg + 1u], l0 = lo[rg], l1 = lo[rg + 1u];
        HVX_Vector a0, b0, a1, b1;
        MT_S_READ16(h0, l0, cz, Q6_V_vsplat_R((int32_t)g[rg].z02), Q6_V_vsplat_R((int32_t)g[rg].z13), a0, b0);
        MT_S_READ16(h1, l1, cz, Q6_V_vsplat_R((int32_t)g[rg + 1u].z02), Q6_V_vsplat_R((int32_t)g[rg + 1u].z13), a1, b1);
        top = Q6_Vub_vmax_VubVub(top, Q6_Vub_vmax_VubVub(h0, h1));
        bot = Q6_Vub_vmin_VubVub(bot, Q6_Vub_vmin_VubVub(h0, h1));
        a0 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(a0), cs);
        b0 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(b0), cs);
        a1 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(a1), cs);
        b1 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(b1), cs);
        if (hot) {
            const HVX_VectorPair t0 = Q6_Wh_vshuffoe_VhVh(ht[2u * rg + 1u], ht[2u * rg]);
            const HVX_VectorPair t1 = Q6_Wh_vshuffoe_VhVh(ht[2u * rg + 3u], ht[2u * rg + 2u]);
            a0 = Q6_Vqf16_vadd_Vqf16Vhf(a0, Q6_V_lo_W(t0));
            b0 = Q6_Vqf16_vadd_Vqf16Vhf(b0, Q6_V_hi_W(t0));
            a1 = Q6_Vqf16_vadd_Vqf16Vhf(a1, Q6_V_lo_W(t1));
            b1 = Q6_Vqf16_vadd_Vqf16Vhf(b1, Q6_V_hi_W(t1));
        }
        a0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Vqf16(a0));
        b0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Vqf16(b0));
        a1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Vqf16(a1));
        b1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Vqf16(b1));
        out[2u * rg] = a0; out[2u * rg + 1u] = b0; out[2u * rg + 2u] = a1; out[2u * rg + 3u] = b1;
        (void)mt_s_sum_sf(&sq[rg], mt_s_energy(a0, b0));
        (void)mt_s_sum_sf(&sq[rg + 1u], mt_s_energy(a1, b1));
    }
    mt_s_clean(out, nrg * 2u);
    if (mt_v6x_f16_range_verdict(top, bot, mt_s_lim[tile]) != 0u) mt_s_mark_bad(c, tile);
}

static __attribute__((noinline)) void mt_s_drain_u8(mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j, uint32_t pos, uint32_t pj) {
    mt_s_drain_u8_body(c, j, pos, pj, false);
}

static __attribute__((noinline)) void mt_s_drain_u8_hot(mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j, uint32_t pos, uint32_t pj) {
    mt_s_drain_u8_body(c, j, pos, pj, true);
}

static __attribute__((noinline)) void mt_s_drain_u8_wide(mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j, uint32_t pos, uint32_t pj) {
    const uint32_t tile = (uint32_t)j->tile0 + pos, row0 = tile * 64u, nj = (uint32_t)j->n_tile0 + pj;
    const uint32_t nrg = (MT_V6X_MIN(64u, c->M - row0) + 3u) >> 2;
    const uint8_t *cell = c->vc[j->ring_b][0] + ((size_t)pos * j->bn_cur + pj) * 8192u;
    const HVX_Vector *ht = c->protob_hot ? (const HVX_Vector *)(c->vc_hot[j->hot_b] + (size_t)c->slot_lut[tile] * 4096u) : NULL;
    HVX_Vector *out = (HVX_Vector *)(mt_s_y_tile(c, tile) + (size_t)nj * 4096u);
    mt_s_sum_t *sq = mt_s_sq_of(c, j->ring_b, tile);
    const HVX_Vector ws = mt_v6x_load_u(c->d->col_wsum0 + (size_t)nj * 32u);

    const HVX_Vector sc = Q6_Vsf_vmpy_VsfVsf(mt_v6x_load_u(c->d->col_scale0 + (size_t)nj * 32u),
                                             mt_v6x_vsplat_f32(1.0f / (c->s_tab->cmax * MT_S_DOWN)));
    for (uint32_t rg = 0u; rg < nrg; ++rg) {
        HVX_Vector y[4];
        mt_v6x_unpack_tile_rg(cell, rg, true, &y[0], &y[1], &y[2], &y[3]);
        for (uint32_t q = 0u; q < 4u; ++q) {
            const int32_t zp = (row0 + rg * 4u + q < c->M) ? (int32_t)mt_v6x_row_zp[row0 + rg * 4u + q] : 128;
            y[q] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(y[q], Q6_Vw_vmpyie_VwVuh(ws, Q6_V_vsplat_R(zp)))), sc);
            if (ht) {
                const HVX_VectorPair h = mt_v6x_hmx_f16_to_f32pair(ht[2u * rg + (q >> 1)]);
                y[q] = Q6_Vsf_vadd_VsfVsf(y[q], (q & 1u) ? Q6_V_hi_W(h) : Q6_V_lo_W(h));
            }
        }
        const HVX_Vector a = Q6_Vh_vdeal_Vh(mt_s_hf2(y[0], y[2])), b = Q6_Vh_vdeal_Vh(mt_s_hf2(y[1], y[3]));
        out[2u * rg] = a;
        out[2u * rg + 1u] = b;
        (void)mt_s_sum_sf(&sq[rg], mt_s_energy(a, b));
    }
    mt_s_clean(out, nrg * 2u);
    mt_s_retire(sq[nrg - 1u].k);
}

static __attribute__((noinline)) void mt_s_drain_dual(mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j, uint32_t pos, uint32_t pj) {
    const uint32_t tile = (uint32_t)j->tile0 + pos, nj = (uint32_t)j->n_tile0 + pj;
    const uint32_t nrg = ((MT_V6X_MIN(32u, c->M - tile * 32u) + 7u) >> 3) * 2u;
    const HVX_Vector *in = (const HVX_Vector *)(c->vc[j->ring_b][0] + ((size_t)pos * j->bn_cur + pj) * 2048u);
    HVX_Vector *out = (HVX_Vector *)(mt_s_y_tile(c, tile) + (size_t)nj * 2048u);
    mt_s_sum_t *sq = mt_s_sq_of(c, j->ring_b, tile);
    const HVX_Vector cq = c->s_tab->cs[nj];
    HVX_Vector last = cq;
    for (uint32_t rg = 0u; rg < nrg; rg += 2u) {
        const HVX_Vector v0 = in[2u * rg], v1 = in[2u * rg + 1u], v2 = in[2u * rg + 2u], v3 = in[2u * rg + 3u];
        const HVX_VectorPair d0 = Q6_W_vdeal_VVR(v1, v0, -32), d1 = Q6_W_vdeal_VVR(v3, v2, -32);
        const HVX_VectorPair h0 = Q6_W_vshuff_VVR(Q6_V_hi_W(d0), Q6_V_lo_W(d0), -1), h1 = Q6_W_vshuff_VVR(Q6_V_hi_W(d1), Q6_V_lo_W(d1), -1);
        #define MT_S_E(H) ({ const HVX_Vector _q = Q6_Vh_vmpy_VhVh_s1_rnd_sat((H), cq); Q6_Vw_vdmpy_VhVh_sat(_q, _q); })
        const HVX_VectorPair e0 = Q6_W_vdeal_VVR(MT_S_E(Q6_V_hi_W(h0)), MT_S_E(Q6_V_lo_W(h0)), -4);
        const HVX_VectorPair e1 = Q6_W_vdeal_VVR(MT_S_E(Q6_V_hi_W(h1)), MT_S_E(Q6_V_lo_W(h1)), -4);
        #undef MT_S_E
        out[2u * rg] = Q6_V_lo_W(h0); out[2u * rg + 1u] = Q6_V_hi_W(h0); out[2u * rg + 2u] = Q6_V_lo_W(h1); out[2u * rg + 3u] = Q6_V_hi_W(h1);
        (void)mt_s_sum_u32(&sq[rg], Q6_Vw_vadd_VwVw(Q6_V_lo_W(e0), Q6_V_hi_W(e0)));
        last = mt_s_sum_u32(&sq[rg + 1u], Q6_Vw_vadd_VwVw(Q6_V_lo_W(e1), Q6_V_hi_W(e1)));
    }
    mt_s_clean(out, nrg * 2u);
    mt_s_retire(last);
}

static const uint8_t mt_s_lane_id[128] __attribute__((aligned(128))) = {
#define MT_S_ID4(x)  (x), (x), (x), (x)
#define MT_S_ID16(x) MT_S_ID4(x), MT_S_ID4((x) + 4u), MT_S_ID4((x) + 8u), MT_S_ID4((x) + 12u)
    MT_S_ID16(0u), MT_S_ID16(16u), MT_S_ID16(32u), MT_S_ID16(48u), MT_S_ID16(64u), MT_S_ID16(80u), MT_S_ID16(96u), MT_S_ID16(112u)
#undef MT_S_ID16
#undef MT_S_ID4
};

static inline __attribute__((always_inline)) HVX_VectorPair mt_s_rotate(HVX_Vector a, HVX_Vector b, HVX_Vector ca, HVX_Vector cb,
                                                                       HVX_Vector r, HVX_Vector cs, HVX_Vector sn) {
    const HVX_Vector u = Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(a), ca), r);
    const HVX_Vector v = Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(b), cb), r);
    const HVX_VectorPair w = Q6_W_vdeal_VVR(v, u, -4);
    const HVX_Vector e = Q6_V_lo_W(w), o = Q6_V_hi_W(w);
    const HVX_Vector x = Q6_Vqf16_vsub_Vqf16Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(e, cs), Q6_Vqf16_vmpy_Vqf16Vhf(o, sn));
    const HVX_Vector y = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(e, sn), Q6_Vqf16_vmpy_Vqf16Vhf(o, cs));
    return Q6_Wh_vshuffoe_VhVh(Q6_Vhf_equals_Vqf16(y), Q6_Vhf_equals_Vqf16(x));
}

static __attribute__((noinline)) void mt_s_drain_qk(mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j, uint32_t pos, uint16_t *dst, uint32_t ith) {
    const uint32_t tile = (uint32_t)j->tile0 + pos, row0 = tile * 64u, nj = j->n_tile0;
    const uint32_t nr = MT_V6X_MIN(64u, c->M - row0), nrg = (nr + 3u) >> 2;
    HVX_Vector *cell = (HVX_Vector *)(c->vc[j->ring_b][0] + (size_t)pos * 16384u);
    HVX_Vector *e = (HVX_Vector *)(c->s_stage + (size_t)ith * c->s_stage_b);
    const mt_s_rg_t *g = mt_s_rg + (row0 >> 2);
    const HVX_Vector v80 = Q6_Vb_vsplat_R(0x80);
    HVX_Vector top = Q6_V_vzero(), bot = Q6_V_vnot_V(Q6_V_vzero());

    {
        const HVX_Vector *cz = c->s_tab->cz + nj, *cq = c->s_tab->cs + nj;
        const HVX_Vector cz0 = cz[0], cz1 = cz[1], cz2 = cz[2], cz3 = cz[3], cq0 = cq[0], cq1 = cq[1], cq2 = cq[2], cq3 = cq[3];
        for (uint32_t rg = 0u; rg < nrg; ++rg) {
            const HVX_Vector z02 = Q6_V_vsplat_R((int32_t)g[rg].z02), z13 = Q6_V_vsplat_R((int32_t)g[rg].z13);
            HVX_Vector *p = cell + rg;
            const HVX_Vector h0 = p[0], h1 = p[32], h2 = p[64], h3 = p[96], l0 = p[16], l1 = p[48], l2 = p[80], l3 = p[112];
            HVX_Vector a0, a1, a2, a3, b0, b1, b2, b3;
            MT_S_READ16(h0, l0, cz0, z02, z13, a0, b0);
            MT_S_READ16(h1, l1, cz1, z02, z13, a1, b1);
            MT_S_READ16(h2, l2, cz2, z02, z13, a2, b2);
            MT_S_READ16(h3, l3, cz3, z02, z13, a3, b3);
            p[0] = a0; p[16] = b0; p[32] = a1; p[48] = b1; p[64] = a2; p[80] = b2; p[96] = a3; p[112] = b3;
            top = Q6_Vub_vmax_VubVub(top, Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(h0, h1), Q6_Vub_vmax_VubVub(h2, h3)));
            bot = Q6_Vub_vmin_VubVub(bot, Q6_Vub_vmin_VubVub(Q6_Vub_vmin_VubVub(h0, h1), Q6_Vub_vmin_VubVub(h2, h3)));
            a0 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(a0, cq0); b0 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(b0, cq0);
            a1 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(a1, cq1); b1 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(b1, cq1);
            a2 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(a2, cq2); b2 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(b2, cq2);
            a3 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(a3, cq3); b3 = Q6_Vh_vmpy_VhVh_s1_rnd_sat(b3, cq3);
            HVX_VectorPair sa = Q6_Ww_vmpy_VhVh(a0, a0), sb = Q6_Ww_vmpy_VhVh(b0, b0);
            sa = Q6_Ww_vmpyacc_WwVhVh(sa, a1, a1); sb = Q6_Ww_vmpyacc_WwVhVh(sb, b1, b1);
            sa = Q6_Ww_vmpyacc_WwVhVh(sa, a2, a2); sb = Q6_Ww_vmpyacc_WwVhVh(sb, b2, b2);
            sa = Q6_Ww_vmpyacc_WwVhVh(sa, a3, a3); sb = Q6_Ww_vmpyacc_WwVhVh(sb, b3, b3);

            const HVX_VectorPair t0 = Q6_W_vdeal_VVR(Q6_Vsf_equals_Vw(Q6_V_lo_W(sb)), Q6_Vsf_equals_Vw(Q6_V_lo_W(sa)), -4);
            const HVX_VectorPair t1 = Q6_W_vdeal_VVR(Q6_Vsf_equals_Vw(Q6_V_hi_W(sb)), Q6_Vsf_equals_Vw(Q6_V_hi_W(sa)), -4);
            const HVX_VectorPair t2 = Q6_W_vdeal_VVR(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(t1), Q6_V_hi_W(t1)),
                                                     Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(t0), Q6_V_hi_W(t0)), -4);
            e[rg] = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(t2), Q6_V_hi_W(t2));
        }
    }
    if (mt_v6x_f16_range_verdict(top, bot, mt_s_lim[tile]) != 0u) {
        mt_s_mark_bad(c, tile);
        return;
    }
    for (uint32_t rg = nrg; rg < 16u; ++rg) e[rg] = Q6_V_vzero();
    for (uint32_t n = 8u; n >= 2u; n >>= 1) {
        for (uint32_t i = 0u; i < n; ++i) {
            const HVX_VectorPair w = Q6_W_vdeal_VVR(e[2u * i + 1u], e[2u * i], -4);
            e[i] = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(w), Q6_V_hi_W(w));
        }
    }
    const HVX_Vector *ep = (const HVX_Vector *)(mt_s_eps + row0), k = mt_v6x_vsplat_f32(8.0f * 11.313708498984761f);
    HVX_Vector gn;
    {
        const HVX_VectorPair w = Q6_W_vdeal_VVR(Q6_Vsf_vmpy_VsfVsf(mt_s_rsqrt(Q6_Vsf_vadd_VsfVsf(e[1], ep[1])), k),
                                                Q6_Vsf_vmpy_VsfVsf(mt_s_rsqrt(Q6_Vsf_vadd_VsfVsf(e[0], ep[0])), k), -4);
        const HVX_VectorPair x = Q6_W_vdeal_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4);
        gn = mt_s_hf2(Q6_V_lo_W(x), Q6_V_hi_W(x));
    }

    const HVX_Vector id = *(const HVX_Vector *)mt_s_lane_id;
    const HVX_Vector *pe = (const HVX_Vector *)(c->va_hot + (size_t)c->slot_lut[tile] * c->plan.va_hot_slot_b);
    const HVX_Vector cu0 = mt_s_cu[nj], cu1 = mt_s_cu[nj + 1u], cu2 = mt_s_cu[nj + 2u], cu3 = mt_s_cu[nj + 3u];
    HVX_Vector *o = (HVX_Vector *)(dst + (size_t)row0 * 128u), last = id;
    for (uint32_t rg = 0u; rg < nrg; ++rg, pe += 8, o += 8) {
        const HVX_Vector *p = cell + rg;
        const HVX_Vector r02 = Q6_V_vdelta_VV(gn, Q6_V_vxor_VV(id, Q6_Vb_vsplat_R((int32_t)(rg * 4u))));
        const HVX_Vector r13 = Q6_V_vdelta_VV(gn, Q6_V_vxor_VV(id, Q6_Vb_vsplat_R((int32_t)(rg * 4u + 64u))));
        const HVX_VectorPair y0 = mt_s_rotate(p[0],  p[32],  cu0, cu1, r02, pe[0], pe[1]);
        const HVX_VectorPair y1 = mt_s_rotate(p[16], p[48],  cu0, cu1, r13, pe[2], pe[3]);
        const HVX_VectorPair y2 = mt_s_rotate(p[64], p[96],  cu2, cu3, r02, pe[4], pe[5]);
        const HVX_VectorPair y3 = mt_s_rotate(p[80], p[112], cu2, cu3, r13, pe[6], pe[7]);
        HVX_Vector *q = (rg * 4u + 4u <= nr) ? o : e;
        q[0] = Q6_V_lo_W(y0); q[4] = Q6_V_hi_W(y0);
        q[2] = Q6_V_lo_W(y1); q[6] = Q6_V_hi_W(y1);
        q[1] = Q6_V_lo_W(y2); q[5] = Q6_V_hi_W(y2);
        q[3] = Q6_V_lo_W(y3); q[7] = Q6_V_hi_W(y3);
        last = Q6_V_hi_W(y3);
    }
    if ((nr & 3u) != 0u) {
        o -= 8;
        for (uint32_t i = 0u; i < (nr & 3u) * 2u; ++i) o[i] = e[i];
    }
    mt_s_retire(last);
}

static __attribute__((noinline)) void mt_s_drain_v(mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j, uint32_t pos, uint16_t *dst, uint32_t ith) {
    const uint32_t tile = (uint32_t)j->tile0 + pos, row0 = tile * 64u, nj = j->n_tile0;
    const uint32_t nr = MT_V6X_MIN(64u, c->M - row0), nrg = (nr + 3u) >> 2;
    const HVX_Vector *cell = (const HVX_Vector *)(c->vc[j->ring_b][0] + (size_t)pos * 16384u);
    HVX_Vector *e = (HVX_Vector *)(c->s_stage + (size_t)ith * c->s_stage_b), *o = (HVX_Vector *)(dst + (size_t)row0 * 128u);
    const mt_s_rg_t *g = mt_s_rg + (row0 >> 2);
    const HVX_Vector *cz = c->s_tab->cz + nj, *cu = mt_s_cu + nj;
    const HVX_Vector cz0 = cz[0], cz1 = cz[1], cz2 = cz[2], cz3 = cz[3], cu0 = cu[0], cu1 = cu[1], cu2 = cu[2], cu3 = cu[3];
    const HVX_Vector v80 = Q6_Vb_vsplat_R(0x80);
    HVX_Vector top = Q6_V_vzero(), bot = Q6_V_vnot_V(Q6_V_vzero());
    for (uint32_t rg = 0u; rg < nrg; ++rg, o += 8) {
        const HVX_Vector z02 = Q6_V_vsplat_R((int32_t)g[rg].z02), z13 = Q6_V_vsplat_R((int32_t)g[rg].z13);
        const HVX_Vector r02 = Q6_V_vsplat_R((int32_t)g[rg].r02), r13 = Q6_V_vsplat_R((int32_t)g[rg].r13);
        const HVX_Vector *p = cell + rg;
        const HVX_Vector h0 = p[0], h1 = p[32], h2 = p[64], h3 = p[96], l0 = p[16], l1 = p[48], l2 = p[80], l3 = p[112];
        HVX_Vector a0, a1, a2, a3, b0, b1, b2, b3;
        MT_S_READ16(h0, l0, cz0, z02, z13, a0, b0);
        MT_S_READ16(h1, l1, cz1, z02, z13, a1, b1);
        MT_S_READ16(h2, l2, cz2, z02, z13, a2, b2);
        MT_S_READ16(h3, l3, cz3, z02, z13, a3, b3);
        top = Q6_Vub_vmax_VubVub(top, Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(h0, h1), Q6_Vub_vmax_VubVub(h2, h3)));
        bot = Q6_Vub_vmin_VubVub(bot, Q6_Vub_vmin_VubVub(Q6_Vub_vmin_VubVub(h0, h1), Q6_Vub_vmin_VubVub(h2, h3)));
        #define MT_S_V(X, S, R) Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(X), (S)), (R)))
        const HVX_VectorPair y0 = Q6_W_vdeal_VVR(MT_S_V(a1, cu1, r02), MT_S_V(a0, cu0, r02), -2);
        const HVX_VectorPair y1 = Q6_W_vdeal_VVR(MT_S_V(b1, cu1, r13), MT_S_V(b0, cu0, r13), -2);
        const HVX_VectorPair y2 = Q6_W_vdeal_VVR(MT_S_V(a3, cu3, r02), MT_S_V(a2, cu2, r02), -2);
        const HVX_VectorPair y3 = Q6_W_vdeal_VVR(MT_S_V(b3, cu3, r13), MT_S_V(b2, cu2, r13), -2);
        #undef MT_S_V
        HVX_Vector *q = (rg * 4u + 4u <= nr) ? o : e;
        q[0] = Q6_V_lo_W(y0); q[4] = Q6_V_hi_W(y0);
        q[2] = Q6_V_lo_W(y1); q[6] = Q6_V_hi_W(y1);
        q[1] = Q6_V_lo_W(y2); q[5] = Q6_V_hi_W(y2);
        q[3] = Q6_V_lo_W(y3); q[7] = Q6_V_hi_W(y3);
    }
    if ((nr & 3u) != 0u) {
        o -= 8;
        for (uint32_t i = 0u; i < (nr & 3u) * 2u; ++i) o[i] = e[i];
    }
    if (mt_v6x_f16_range_verdict(top, bot, mt_s_lim[tile]) != 0u) mt_s_mark_bad(c, tile);
}

static void mt_s_drain(mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j, uint32_t pos, uint32_t ith) {
    const bool wide = (j->flags & MT_V6X_JOB_IS_4BANK) != 0u;
    if (c->s_kind != MT_S_QKV) {
        for (uint32_t pj = 0u; pj < j->bn_cur; ++pj) {
            if (c->s_kind == MT_S_OUT16) mt_s_drain_dual(c, j, pos, pj);
            else if (wide)               mt_s_drain_u8_wide(c, j, pos, pj);
            else if (c->protob_hot)      mt_s_drain_u8_hot(c, j, pos, pj);
            else                         mt_s_drain_u8(c, j, pos, pj);
        }
        return;
    }
    if (wide) {
        mt_v6x_drain_qkv_4b(c, j, pos, 0u, 16u, 1u);
        mt_v6x_syncht();
        return;
    }
    const mt_v6x_desc_t *d = c->d;
    const uint32_t ha = (uint32_t)j->n_tile0 >> 2, H = d->n_heads, kind = (ha >= 2u * H) ? 2u : ((ha >= H) ? 1u : 0u);
    uint16_t *base = (kind == 0u) ? (uint16_t *)d->c_ptr : ((kind == 1u) ? d->k_out_f16 : d->v_out_f16);
    uint16_t *dst = base + ((size_t)(ha - kind * H) * (d->qkv_m_stride ? d->qkv_m_stride : c->M) + d->qkv_row_offset) * 128u;
    if (kind < 2u) mt_s_drain_qk(c, j, pos, dst, ith);
    else           mt_s_drain_v(c, j, pos, dst, ith);
}

static void mt_s_staged(mt_v6x_ctx_t *c, uint32_t tile) {
    HVX_Vector m = Q6_V_vzero(), *s2 = &mt_s_s2[(uint32_t)c->vy_slot_lut[tile] * c->s_rgs];
    for (uint32_t rg = 0u; rg < c->s_rgs && tile * c->s_tr + rg * 4u < c->M; ++rg) {
        HVX_Vector k = Q6_V_vzero(), f = k;
        for (uint32_t rb = 0u; rb < c->plan.vc_depth; ++rb) {
            k = Q6_Vw_vadd_VwVw_sat(k, mt_s_sq_of(c, rb, tile)[rg].k);
            f = Q6_Vw_vadd_VwVw(f, mt_s_sq_of(c, rb, tile)[rg].f);
        }
        s2[rg] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(k), mt_v6x_vsplat_f32(4096.0f)),
                                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(f), mt_v6x_vsplat_f32(0x1p-8f)));
        m = Q6_Vw_vmax_VwVw(m, k);
    }
    if (c->s_kind != MT_S_OUT16 && mt_v6x_hmax_u32(m) >= MT_S_TOO_BIG) mt_s_mark_bad(c, tile);
    mt_v6x_syncht();
}

static inline float mt_s_lane_f32(HVX_Vector v, uint32_t byte) {
    uint32_t r;
    asm("%0 = vextract(%1, %2)" : "=r"(r) : "v"(v), "r"(byte));
    return mt_v6x_bits_to_f32(r);
}

static void mt_s_fin_load(const mt_v6x_ctx_t *c, uint32_t ith, uint8_t *st, const uint8_t *y, const uint8_t *x,
                          uint32_t j0, uint32_t n, uint32_t nv) {
    uint32_t nd = 0u;
    mt_s_dma_put(ith, &nd, st, y + (size_t)j0 * c->s_yb, 256u, n, c->s_yb, 1u);
    mt_s_dma_put(ith, &nd, st + (size_t)n * 256u, x + (size_t)j0 * 64u, n * 64u, nv, c->N * 2u, c->s_x_byp);
    mt_s_dma_go(ith, nd);
}

#define MT_S_BF16(HI, LO) Q6_Vh_vshuffo_VhVh(Q6_Vw_vadd_VwVw((HI), rnd), Q6_Vw_vadd_VwVw((LO), rnd))

static __attribute__((noinline)) void mt_s_fin_f16(const HVX_Vector *y, const uint8_t *xa, const uint8_t *xb, uint8_t *oa, uint8_t *ob,
                                                   const HVX_Vector *w, HVX_Vector ia, HVX_Vector ib, uint32_t n) {
    const HVX_Vector z = Q6_V_vzero(), rnd = Q6_V_vsplat_R(0x8000), *x0 = (const HVX_Vector *)xa, *x1 = (const HVX_Vector *)xb;
    HVX_Vector *o0 = (HVX_Vector *)oa, *o1 = (HVX_Vector *)ob;
    for (uint32_t i = 0u; i < (n >> 1); ++i, y += 4) {
        const HVX_VectorPair p = Q6_W_vshuff_VVR(y[2], y[0], -64);
        const HVX_VectorPair a = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wh_vshuffoe_VhVh(x0[i], z), Q6_V_lo_W(p), Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w[i], ia)));
        const HVX_VectorPair b = Q6_Wsf_vmpyacc_WsfVhfVhf(Q6_Wh_vshuffoe_VhVh(x1[i], z), Q6_V_hi_W(p), Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w[i], ib)));
        o0[i] = MT_S_BF16(Q6_V_hi_W(a), Q6_V_lo_W(a));
        o1[i] = MT_S_BF16(Q6_V_hi_W(b), Q6_V_lo_W(b));
    }
}

static __attribute__((noinline)) void mt_s_fin_f32(const HVX_Vector *y, const uint8_t *xa, const uint8_t *xb, uint8_t *oa, uint8_t *ob,
                                                   const HVX_Vector *w, HVX_Vector ia, HVX_Vector ib, uint32_t n, bool da, bool db) {
    const HVX_Vector z = Q6_V_vzero(), rnd = Q6_V_vsplat_R(0x8000);
    for (uint32_t i = 0u; i < (n >> 1); ++i, y += 4) {
        const HVX_VectorPair p = Q6_W_vshuff_VVR(y[2], y[0], -64);
        #define MT_S_ROW(Y, X, I) ({ const HVX_VectorPair _x = Q6_Wh_vshuffoe_VhVh((X), z), _u = Q6_Wqf32_vmpy_VhfVhf((Y), w[i]); \
            MT_S_BF16(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(_u), (I)), Q6_V_hi_W(_x))), \
                      Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(_u), (I)), Q6_V_lo_W(_x)))); })
        if (da) ((HVX_Vector *)oa)[i] = MT_S_ROW(Q6_V_lo_W(p), ((const HVX_Vector *)xa)[i], ia);
        if (db) ((HVX_Vector *)ob)[i] = MT_S_ROW(Q6_V_hi_W(p), ((const HVX_Vector *)xb)[i], ib);
        #undef MT_S_ROW
    }
}

static inline __attribute__((always_inline)) HVX_Vector mt_s_row_i16(HVX_Vector y0, HVX_Vector y1, HVX_Vector x, HVX_Vector w0, HVX_Vector w1, HVX_Vector f) {
    const HVX_Vector rnd = Q6_V_vsplat_R(0x8000);
    const HVX_VectorPair xp = Q6_W_vshuff_VVR(x, Q6_V_vzero(), -2);
    const HVX_Vector a = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(y0), w0), f);
    const HVX_Vector b = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(y1), w1), f);
    return Q6_Vh_vpacko_VwVw(Q6_Vw_vadd_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(b, Q6_V_hi_W(xp))), rnd),
                             Q6_Vw_vadd_VwVw(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a, Q6_V_lo_W(xp))), rnd));
}

static __attribute__((noinline)) void mt_s_fin_i16(const HVX_Vector *y, const uint8_t *xa, const uint8_t *xb, uint8_t *oa, uint8_t *ob,
                                                   const HVX_Vector *w, HVX_Vector fa, HVX_Vector fb, uint32_t n, bool da, bool db) {
    const HVX_Vector *x0 = (const HVX_Vector *)xa, *x1 = (const HVX_Vector *)xb;
    HVX_Vector *o0 = (HVX_Vector *)oa, *o1 = (HVX_Vector *)ob;
    if (da && db) {
        for (uint32_t i = 0u; i < (n >> 1); ++i, y += 4, w += 2) {
            const HVX_VectorPair p = Q6_Ww_vunpack_Vh(y[0]), q = Q6_Ww_vunpack_Vh(y[2]);
            const HVX_Vector a = mt_s_row_i16(Q6_V_lo_W(p), Q6_V_lo_W(q), x0[i], w[0], w[1], fa);
            const HVX_Vector b = mt_s_row_i16(Q6_V_hi_W(p), Q6_V_hi_W(q), x1[i], w[0], w[1], fb);
            o0[i] = a;
            o1[i] = b;
        }
        return;
    }
    for (uint32_t i = 0u; i < (n >> 1); ++i, y += 4, w += 2) {
        const HVX_VectorPair p = Q6_Ww_vunpack_Vh(y[0]), q = Q6_Ww_vunpack_Vh(y[2]);
        if (da) o0[i] = mt_s_row_i16(Q6_V_lo_W(p), Q6_V_lo_W(q), x0[i], w[0], w[1], fa);
        if (db) o1[i] = mt_s_row_i16(Q6_V_hi_W(p), Q6_V_hi_W(q), x1[i], w[0], w[1], fb);
    }
}

static __attribute__((noinline)) void mt_s_fin_rg(mt_v6x_ctx_t *c, uint32_t tile, uint32_t rg, mt_s_thr_t *th) {
    static const uint8_t row_of[2][4] = {{0u, 1u, 2u, 3u}, {0u, 2u, 1u, 3u}}, sum_at[4] = {0u, 64u, 32u, 96u};
    const mt_v6x_desc_t *d = c->d;
    const uint32_t ith = th->ith, row0 = tile * c->s_tr + rg * 4u, N = c->N, nt = c->nt;
    if (row0 >= c->M) return;
    const uint32_t nv = MT_V6X_MIN(4u, c->M - row0);
    const uint8_t *rw = row_of[c->s_kind == MT_S_OUT16];
    HVX_Vector s = mt_s_s2[(uint32_t)c->vy_slot_lut[tile] * c->s_rgs + rg], inv[4], ih[4];
    s = Q6_Vsf_vadd_VsfVsf(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vsf_vadd_VsfVsf(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vsf_vadd_VsfVsf(s, Q6_V_vror_VR(s, 4));
    bool fine = nv == 4u;
    for (uint32_t p = 0u; p < 4u; ++p) {
        inv[p] = ih[p] = Q6_V_vzero();
        if (rw[p] >= nv) continue;
        float i = mt_v6x_rsqrtf_exact((mt_s_lane_f32(s, sum_at[p]) + mt_s_eps[row0 + rw[p]]) * (1.0f / (float)N)) * c->s_emax;
        if (!mt_v6x_isfinite_f32(i)) i = 0.0f;
        fine = fine && i >= 0.004f && i <= 1000.0f;
        const HVX_Vector v = mt_v6x_vsplat_f32(i);
        ih[p]  = mt_s_hf2(v, v);
        inv[p] = mt_v6x_sf_to_qf32(v);
    }

    const size_t os = (size_t)N * 2u;
    const uint8_t *y = mt_s_y_tile(c, tile) + (size_t)rg * 256u, *x = (const uint8_t *)d->x_res_f16 + (size_t)row0 * os;
    uint8_t *o = (uint8_t *)d->c_ptr + (size_t)row0 * os;
    const uint32_t half = c->s_stage_b >> 1, step = (half >> 9) & ~1u;
    uint8_t *st = c->s_stage + (size_t)ith * c->s_stage_b;
    uint32_t j0 = 0u, b = 0u;
    mt_s_fin_load(c, ith, st, y, x, 0u, MT_V6X_MIN(step, nt), nv);
    while (j0 < nt) {
        const uint32_t n = MT_V6X_MIN(step, nt - j0), j1 = j0 + n;
        while (mt_s_try_drain(c, th) || mt_s_try_a2_unpack(c)) { }
        mt_s_dma_wait(ith);
        mt_s_settle(c, th);
        if (j1 < nt) mt_s_fin_load(c, ith, st + (size_t)(b ^ 1u) * half, y, x, j1, MT_V6X_MIN(step, nt - j1), nv);
        const HVX_Vector *ys = (const HVX_Vector *)(st + (size_t)b * half);
        const uint8_t    *xs = (const uint8_t *)ys + (size_t)n * 256u;
        const HVX_Vector *ew = mt_s_ew + (j0 >> 1);
        uint8_t *oj = o + (size_t)j0 * 64u;
        const size_t xr = (size_t)n * 64u;
        for (uint32_t v = 0u; v < 2u; ++v) {
            const uint32_t pa = v, pb = v + 2u;
            const size_t xa = rw[pa] * xr, xb = rw[pb] * xr, oa = rw[pa] * os, ob = rw[pb] * os;
            if (c->s_kind == MT_S_OUT16)     mt_s_fin_i16(ys + v, xs + xa, xs + xb, oj + oa, oj + ob, mt_s_cu + j0, inv[pa], inv[pb], n, rw[pa] < nv, rw[pb] < nv);
            else if (fine)                   mt_s_fin_f16(ys + v, xs + xa, xs + xb, oj + oa, oj + ob, ew, ih[pa], ih[pb], n);
            else                             mt_s_fin_f32(ys + v, xs + xa, xs + xb, oj + oa, oj + ob, ew, inv[pa], inv[pb], n, rw[pa] < nv, rw[pb] < nv);
        }
        for (uint32_t q = 0u; q < nv; ++q) mt_s_clean(o + (size_t)q * os + (size_t)j0 * 64u, n >> 1);
        j0 = j1;
        b ^= 1u;
    }
}

static void mt_s_settle(mt_v6x_ctx_t *c, mt_s_thr_t *th) {
    if (th->np == 0u) return;
    mt_v6x_syncht();
    for (uint32_t i = 0u; i < th->np; ++i) {
        const uint32_t tile = th->pend[i];
        if (atomic_fetch_add_explicit(&c->tile_sub_done[tile], 1u, memory_order_acq_rel) + 1u == c->plan.n_chunks) {
            mt_s_staged(c, tile);
            atomic_store_explicit(&c->tile_fin_state[tile], 0u, memory_order_release);
            atomic_fetch_add_explicit(&c->fin_ready_cnt, 1u, memory_order_release);
        }
    }
    th->np = 0u;
}

static bool mt_s_try_drain(mt_v6x_ctx_t *c, mt_s_thr_t *th) {
    const uint32_t ith = th->ith;
    while (th->job < atomic_load_explicit(&c->vc_pub, memory_order_acquire)) {
        mt_v6x_vc_job_t *j = &c->jobs[th->job];
        const uint32_t tot = j->ntiles;
        const uint32_t u = atomic_fetch_add_explicit(&j->taken, 1u, memory_order_relaxed);
        if (u >= tot) { ++th->job; continue; }
        if (th->np == MT_S_PEND) mt_s_settle(c, th);
        MT_S_TIMED(ith, MT_S_T_DRAIN, mt_s_drain(c, j, u, ith));
        const uint32_t tile = (uint32_t)j->tile0 + u;
        if (c->s_kind != MT_S_QKV) {
            th->pend[th->np++] = (uint16_t)tile;
        } else if (atomic_fetch_add_explicit(&c->tile_sub_done[tile], 1u, memory_order_acq_rel) + 1u == c->plan.n_chunks) {

            atomic_store_explicit(&c->va_slot_allowed_tile[c->slot_lut[tile]], tile + c->plan.slots, memory_order_release);
        }
        if (atomic_fetch_add_explicit(&j->done, 1u, memory_order_acq_rel) + 1u == tot) {
            if ((j->flags & MT_V6X_JOB_HOT_WAVE) != 0u) atomic_fetch_sub_explicit(&c->hot_wave_busy[j->hot_b], 1u, memory_order_release);
            atomic_store_explicit(&c->ring_busy[j->ring_b], 0u, memory_order_release);
        }
        return true;
    }
    return false;
}

static inline bool mt_s_try_pack(mt_v6x_ctx_t *c, mt_s_thr_t *th) {
    const uint32_t ith = th->ith, lg = (uint32_t)__builtin_ctz(c->s_rgs);
    unsigned int g = atomic_load_explicit(&c->next_pack_g, memory_order_acquire);
    if (g >= c->mt * c->s_rgs) return false;
    const uint32_t tile = g >> lg;
    if (tile > atomic_load_explicit(&c->va_slot_allowed_tile[c->slot_lut[tile]], memory_order_acquire)) return false;
    if (c->s_kind != MT_S_QKV && tile > atomic_load_explicit(&c->vy_slot_allowed_tile[c->vy_slot_lut[tile]], memory_order_acquire)) return false;
    if (atomic_load_explicit(&c->f16_live, memory_order_relaxed) >= c->s_fed &&
        atomic_load_explicit(&c->s_pack_act, memory_order_relaxed) >= c->s_pack_cap) return false;
    if (atomic_compare_exchange_strong_explicit(&c->next_pack_g, &g, g + 1u, memory_order_acq_rel, memory_order_acquire)) {
        atomic_fetch_add_explicit(&c->s_pack_act, 1u, memory_order_relaxed);
        MT_S_TIMED(ith, MT_S_T_PACK, mt_s_pack_rg(c, g >> lg, g & (c->s_rgs - 1u), th); mt_v6x_syncht());
        atomic_fetch_sub_explicit(&c->s_pack_act, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&c->tile_packed[g >> lg], 1u, memory_order_release);
    }
    return true;
}

static inline bool mt_s_try_fin(mt_v6x_ctx_t *c, mt_s_thr_t *th) {
    const uint32_t ith = th->ith;
    if (atomic_load_explicit(&c->fin_done_cnt, memory_order_acquire) >=
        atomic_load_explicit(&c->fin_ready_cnt, memory_order_acquire)) return false;
    const bool hmx_on = atomic_load_explicit(&c->vc_all_done, memory_order_acquire) == 0xFFFFFFFFu;
    if (hmx_on && atomic_load_explicit(&c->s_fin_act, memory_order_relaxed) >= c->s_fin_cap) return false;
    uint32_t h = th->hint;
    while (h < c->mt && atomic_load_explicit(&c->tile_fin_done[h], memory_order_acquire) >= c->s_rgs) ++h;
    th->hint = h;
    for (uint32_t t = h; t < c->mt; ++t) {
        unsigned int s = atomic_load_explicit(&c->tile_fin_state[t], memory_order_acquire);
        while (s < c->s_rgs) {
            if (!atomic_compare_exchange_weak_explicit(&c->tile_fin_state[t], &s, s + 1u, memory_order_acq_rel, memory_order_acquire)) continue;
            atomic_fetch_add_explicit(&c->s_fin_act, 1u, memory_order_relaxed);
            if (atomic_load_explicit(&c->s_bad[t], memory_order_acquire) == 0u) {
                MT_S_TIMED(ith, MT_S_T_FIN, mt_s_fin_rg(c, t, s, th));
            }
            atomic_fetch_sub_explicit(&c->s_fin_act, 1u, memory_order_relaxed);
            if (atomic_fetch_add_explicit(&c->tile_fin_done[t], 1u, memory_order_acq_rel) + 1u == c->s_rgs) {
                atomic_store_explicit(&c->vy_slot_allowed_tile[c->vy_slot_lut[t]], t + c->vy_slots, memory_order_release);
                atomic_fetch_add_explicit(&c->fin_done_cnt, 1u, memory_order_release);
            }
            return true;
        }
        if (s == 0xFFFFFFFFu) break;
    }
    return false;
}

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
static __attribute__((noinline)) void mt_s_a2_decode_seg(mt_v6x_ctx_t *c, uint32_t slot, uint32_t seg) {
    const uint32_t p0 = seg * c->s_a2_seg_base + ((seg < c->s_a2_seg_rem) ? seg : c->s_a2_seg_rem);
    const uint32_t np = c->s_a2_seg_base + ((seg < c->s_a2_seg_rem) ? 1u : 0u);
    if (np == 0u) return;
    const uint32_t t0 = p0 << 1;
    const uint32_t nt = np << 1;
    const HVX_Vector v_lut      = *(const HVX_Vector *)(c->s_a2_lut + 0u);
    const HVX_Vector v_scalelut = *(const HVX_Vector *)(c->s_a2_lut + 128u);
    hu_hvx_unpack_mulscale4_g8(
        c->vb[slot][0]  + (size_t)t0 * 1024u,
        c->s_vnib[slot] + (size_t)t0 * 512u,
        c->s_vsf[slot]  + (size_t)t0 * 64u,
        nt, v_lut, v_scalelut
    );
}

static inline void mt_s_a2_publish(mt_v6x_ctx_t *c, uint32_t slot, uint32_t gen) {
    atomic_store_explicit(&c->s_a2_u_done[slot], 0u, memory_order_relaxed);
    atomic_store_explicit(&c->s_a2_u_state[slot], ((gen & 0xFFFFFFu) << 8), memory_order_release);
}

static bool mt_s_try_a2_unpack(mt_v6x_ctx_t *c) {
    if (!c->s_a2_on) return false;
    const uint32_t segs = c->s_a2_segs;
    for (uint32_t slot = 0u; slot < 2u; ++slot) {
        unsigned int cur = atomic_load_explicit(&c->s_a2_u_state[slot], memory_order_acquire);
        while (cur != 0xFFFFFFFFu && (cur & 0xFFu) < segs) {
            if (atomic_compare_exchange_weak_explicit(
                    &c->s_a2_u_state[slot], &cur, cur + 1u,
                    memory_order_acq_rel, memory_order_acquire)) {
                mt_s_a2_decode_seg(c, slot, cur & 0xFFu);
                mt_v6x_syncht();
                atomic_fetch_add_explicit(&c->s_a2_u_done[slot], 1u, memory_order_release);
                return true;
            }
        }
    }
    return false;
}
#else
static inline bool mt_s_try_a2_unpack(mt_v6x_ctx_t *c) {
    (void)c;
    return false;
}
#endif

static void mt_s_hvx_main(uint32_t ith, uint32_t nth, void *arg) {
    mt_v6x_ctx_t *c = (mt_v6x_ctx_t *)arg;
    const uint32_t n_fin = (c->s_kind != MT_S_QKV) ? c->mt : 0u;
    mt_s_thr_t th;
    memset(&th, 0, sizeof(th));
    th.ith = ith;
    (void)nth;
    if (ith == 0u) {
        mt_s_op_tables(c);
        atomic_store_explicit(&c->s_tab_done, 1u, memory_order_release);
    }
    for (;;) {
        if (mt_s_try_a2_unpack(c)) continue;
        if (mt_s_try_drain(c, &th)) continue;
        if (mt_s_try_pack(c, &th)) continue;
        mt_s_settle(c, &th);
        if (n_fin != 0u && mt_s_try_fin(c, &th)) continue;
        if (th.job >= atomic_load_explicit(&c->vc_all_done, memory_order_acquire) &&
            atomic_load_explicit(&c->fin_done_cnt, memory_order_acquire) >= n_fin) break;
        MT_S_TIMED(ith, MT_S_T_IDLE, asm volatile("pause(#64)\n" ::: "memory"));
    }
    mt_v6x_syncht();
}

#define MT_S_PAUSE() asm volatile("pause(#16)\n" ::: "memory")

static uint32_t mt_s_weight_chain(mt_v6x_ctx_t *c, uint32_t ch, uint32_t b, bool tables) {
    const uint32_t hb = c->kt_hot * 2048u * c->plan.bn, set = MT_V6X_MAX_W + b;
    const uint32_t vh = (c->s_kind == MT_S_OUT16) ? 256u : 512u;
    uint32_t n = 0u;
    if (tables) mt_s_dma_put(set, &n, c->vh[0][0], c->vh_ddr[0], c->nt * vh, 1u, c->nt * vh, 0u);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    if (c->s_a2_on) {
        const uint32_t nib_b  = c->kt * 512u * c->plan.bn;
        const uint32_t sf_b   = c->kt * 64u  * c->plan.bn;
        const size_t   sf_off = (size_t)c->nt * c->kt * 512u;
        mt_s_dma_put(set, &n, c->s_vnib[b], c->d->w0 + (size_t)ch * nib_b, nib_b, 1u, nib_b, 1u);
        mt_s_dma_put(set, &n, c->s_vsf[b],  c->d->w0 + sf_off + (size_t)ch * sf_b, sf_b, 1u, sf_b, 1u);
    } else
#endif
    {
        const uint32_t bytes = c->kt * 1024u * c->plan.bn;
        mt_s_dma_put(set, &n, c->vb[b][0], c->d->w0 + (size_t)ch * bytes, bytes, 1u, bytes, 1u);
    }
    if (c->protob_hot) mt_s_dma_put(set, &n, c->vb_hot[b], c->d->w_hot_fp16 + (size_t)ch * hb, hb, 1u, hb, 1u);
    mt_s_dma_close(set, n);
    return n;
}

static void mt_s_hmx_dual(const mt_v6x_ctx_t *c, uint32_t b, uint32_t n_tile0, uint32_t t0, uint32_t n, uint32_t rb) {
    const uint32_t bn = c->plan.bn, kt = c->kt;
    asm volatile("mxclracc\n mxswapacc\n mxclracc\n mxswapacc\n");
    for (uint32_t pj = 0u; pj < bn; ++pj) {
        const uint32_t bp = (uint32_t)(uintptr_t)(c->vb[b][0] + (size_t)pj * kt * 1024u);
        const uint32_t hp = (uint32_t)(uintptr_t)(c->vh[0][0] + (size_t)(n_tile0 + pj) * 256u);
        for (uint32_t pi = 0u; pi < n; ++pi) {
            uint32_t a = (uint32_t)(uintptr_t)(c->va + (size_t)c->slot_lut[t0 + pi] * c->plan.va_slot_b), w = bp, rem = kt;
            do {
                const uint32_t m = MT_V6X_MIN(MT_V6X_MIN(rem, 32u), MT_V6X_MIN(mt_v6x_hmx_left(a, 11u), mt_v6x_hmx_left(w, 10u)));
                asm volatile("{\n activation.ub = mxmem(%2, %0):deep:cm\n weight.b = mxmem(%3, %1)\n}\n"
                             :: "r"((m << 11) - 1u), "r"((m << 10) - 1u), "r"(a), "r"(w));
                a += m << 11; w += m << 10; rem -= m;
            } while (rem != 0u);
            if (pi == 0u) asm volatile("bias = mxmem2(%0)\n" :: "r"(hp));
            asm volatile("cvt.uh = acc(%0):2x1\n" :: "r"(0x8022u));
            asm volatile("mxmem(%0, %1):cm = cvt\n" :: "r"((uint32_t)(uintptr_t)(c->vc[rb][0] + ((size_t)pi * bn + pj) * 2048u)), "r"(0));
            asm volatile("mxswapacc\n");
        }
    }
    asm volatile("" ::: "memory");
}

static void mt_s_emit(mt_v6x_ctx_t *c, uint32_t b, uint32_t ch, uint32_t t0, uint32_t n, bool wide, uint32_t hb, uint32_t *p_rb, uint32_t *p_job) {
    const uint32_t rb = *p_rb, bn = c->plan.bn;
    MT_S_TIMED(8, MT_S_T_HRING, while (atomic_load_explicit(&c->ring_busy[rb], memory_order_acquire) != 0u) MT_S_PAUSE());
    MT_S_TIMED(8, MT_S_T_HMX,
               if (c->s_kind == MT_S_OUT16) mt_s_hmx_dual(c, b, ch * bn, t0, n, rb);
               else                         mt_v6x_hmx_exec_microbatch_ex(c, b, ch * bn, 0u, t0, n, bn, rb, wide);
               mt_v6x_syncht());
    if (c->protob_hot) atomic_fetch_add_explicit(&c->hot_wave_busy[hb], 1u, memory_order_acq_rel);
    mt_v6x_vc_job_t *j = &c->jobs[*p_job];
    j->ch = (uint16_t)ch;
    j->n_tile0 = (uint16_t)(ch * bn);
    j->tile0 = (uint16_t)t0;
    j->ntiles = (uint16_t)n;
    j->ring_b = (uint16_t)rb;
    j->bn_cur = (uint16_t)bn;
    j->hold_b = j->w_base = 0u;
    j->hot_b = (uint16_t)hb;
    j->flags = (uint16_t)((wide ? MT_V6X_JOB_IS_4BANK : 0u) | (c->protob_hot ? MT_V6X_JOB_HOT_WAVE : 0u));
    atomic_store_explicit(&j->taken, 0u, memory_order_relaxed);
    atomic_store_explicit(&j->done, 0u, memory_order_relaxed);
    atomic_store_explicit(&c->ring_busy[rb], 1u, memory_order_release);
    atomic_store_explicit(&c->vc_pub, *p_job + 1u, memory_order_release);
    ++*p_job;
    *p_rb = (rb + 1u == c->plan.vc_depth) ? 0u : (rb + 1u);
}

static void mt_s_set_limit(const mt_v6x_ctx_t *c, uint32_t tile) {
    const mt_s_rg_t *g = mt_s_rg + tile * c->s_rgs;
    uint32_t zr = 0u;
    for (uint32_t i = 0u; i < c->s_rgs; ++i) zr = MT_V6X_MAX(zr, g[i].zr);
    const uint32_t zt = ((c->s_tab->zmax * zr) >> 7) + 2u;
    mt_s_lim[tile] = (zt < 32767u) ? ((32767u - zt) >> 8) : 0u;
}

static void mt_s_hmx_main(void *arg) {
    mt_v6x_ctx_t *c = (mt_v6x_ctx_t *)arg;
    const uint32_t C = c->plan.n_chunks, slots = c->plan.slots, vc_m = c->plan.vc_m, mt = c->mt, rgs = c->s_rgs;
    const bool hot = c->protob_hot;
    uint32_t *born = mt_s_born;
    uint32_t job = 0u, rb = 0u, b = 0u, ch = 0u, nd[2];
    uint32_t lo = 0u;
    uint32_t hi = 0u;
    uint32_t open = c->s_gap ? 1u : slots;
    for (uint32_t s = 1u; s < slots; ++s) if (s >= open) atomic_store_explicit(&c->va_slot_allowed_tile[s], 0u, memory_order_release);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    bool a2_pub[2] = { false, false };
#endif
    nd[0] = mt_s_weight_chain(c, 0u, 0u, true);
    mt_s_dma_start(MT_V6X_MAX_W);
    nd[1] = mt_s_weight_chain(c, (C > 1u) ? 1u : 0u, 1u, false);
    MT_S_TIMED(8, MT_S_T_HPACK, while (atomic_load_explicit(&c->s_tab_done, memory_order_acquire) == 0u) MT_S_PAUSE());

    for (uint32_t step = 0u; lo < mt; ++step) {
        const uint32_t next = (ch + 1u < C) ? (ch + 1u) : 0u, hb = step & 1u;
        bool prep = false;

        const bool more = (hi < mt) || (step + 1u - born[mt - 1u] < C);
        mt_s_dma_wait(8u);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
        if (c->s_a2_on && !a2_pub[b]) {
            mt_s_a2_publish(c, b, step);
            a2_pub[b] = true;
        }
#endif
        if (more) mt_s_dma_start(MT_V6X_MAX_W + (b ^ 1u));
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
        c->weight_ddr_bytes += (uint64_t)c->kt * (c->s_a2_on ? 576u : 1024u) * c->plan.bn;
        if (c->s_a2_on) {
            MT_S_TIMED(8, MT_S_T_HPACK,
                while (atomic_load_explicit(&c->s_a2_u_done[b], memory_order_acquire) < c->s_a2_segs) MT_S_PAUSE());
            atomic_store_explicit(&c->s_a2_u_state[b], 0xFFFFFFFFu, memory_order_relaxed);
            a2_pub[b] = false;
        }
#else
        c->weight_ddr_bytes += (uint64_t)c->kt * 1024u * c->plan.bn;
#endif
        if (hot) {
            MT_S_TIMED(8, MT_S_T_HRING, while (atomic_load_explicit(&c->hot_wave_busy[hb], memory_order_acquire) != 0u) MT_S_PAUSE());
            atomic_store_explicit(&c->hot_wave_busy[hb], 1u, memory_order_relaxed);
        }
        atomic_store_explicit(&c->f16_live, hi - lo, memory_order_relaxed);
        while (open < slots && step >= open * c->s_gap) {
            atomic_store_explicit(&c->va_slot_allowed_tile[open], open, memory_order_release);
            ++open;
        }

        uint32_t t = lo, hot_to = lo;
        for (;;) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
            if (c->s_a2_on && more && !a2_pub[b ^ 1u] && mt_s_dma_done(MT_V6X_MAX_W + (b ^ 1u), nd[b ^ 1u])) {
                mt_s_a2_publish(c, b ^ 1u, step + 1u);
                a2_pub[b ^ 1u] = true;
            }
#endif
            while (hi < mt && atomic_load_explicit(&c->tile_packed[hi], memory_order_acquire) >= rgs) {
                if (atomic_load_explicit(&c->tile_exact32[hi], memory_order_acquire) != 0u) ++c->exact32_fallback_tiles;
                mt_s_set_limit(c, hi);
                born[hi++] = step;
            }
            if (t < hi) {
                while (hot && hot_to < hi) {
                    const uint32_t sl = c->slot_lut[hot_to], n = MT_V6X_MIN(hi - hot_to, slots - sl);
                    MT_S_TIMED(8, MT_S_T_HMX, mt_v6x_hmx_exec_hot_f16(c, b, 0u, hot_to, n, 1u, c->vc_hot[hb] + (size_t)sl * 4096u));
                    hot_to += n;
                }
                const bool wide = atomic_load_explicit(&c->tile_exact32[t], memory_order_relaxed) != 0u;
                uint32_t n = wide ? 1u : MT_V6X_MIN(vc_m, hi - t);
                for (uint32_t i = 1u; i < n; ++i) if (atomic_load_explicit(&c->tile_exact32[t + i], memory_order_relaxed) != 0u) n = i;
                mt_s_emit(c, b, ch, t, n, wide, hb, &rb, &job);
                if (!prep && more) {
                    nd[b] = mt_s_weight_chain(c, (next + 1u < C) ? (next + 1u) : 0u, b, false);
                    prep = true;
                }
                for (uint32_t i = t; i < t + n; ++i) {
                    if (step + 1u - born[i] == C && c->s_kind != MT_S_QKV) {
                        atomic_store_explicit(&c->va_slot_allowed_tile[c->slot_lut[i]], i + slots, memory_order_release);
                    }
                }
                t += n;
                continue;
            }

            bool next_wait = false;
            if (hi < mt && more) {
                next_wait = !mt_s_dma_done(MT_V6X_MAX_W + (b ^ 1u), nd[b ^ 1u]);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
                if (!next_wait && c->s_a2_on) {
                    if (!a2_pub[b ^ 1u]) {
                        mt_s_a2_publish(c, b ^ 1u, step + 1u);
                        a2_pub[b ^ 1u] = true;
                    }
                    next_wait = atomic_load_explicit(&c->s_a2_u_done[b ^ 1u], memory_order_acquire) < c->s_a2_segs;
                }
#endif
            }
            if (t == lo || next_wait) {
                MT_S_TIMED(8, MT_S_T_HPACK, MT_S_PAUSE());
                continue;
            }
            break;
        }
        if (hot) atomic_fetch_sub_explicit(&c->hot_wave_busy[hb], 1u, memory_order_release);
        while (lo < hi && step + 1u - born[lo] >= C) ++lo;
        ch = next;
        b ^= 1u;
    }
    atomic_store_explicit(&c->vc_all_done, job, memory_order_release);
}

static uint32_t mt_s_next_again(uint32_t M, uint32_t *tile, uint32_t *row) {
    uint32_t t = *tile;
    while (t < mt_s_again_n && mt_s_again[t] == 0u) ++t;
    uint32_t e = t;
    while (e < mt_s_again_n && mt_s_again[e] != 0u) ++e;
    *tile = e;
    *row  = MT_V6X_MIN(M, t * mt_s_again_tr);
    return MT_V6X_MIN(M, e * mt_s_again_tr) - *row;
}

static int mt_s_finish(mt_v6x_env_t *env, const mt_v6x_desc_t *d, const mt_s_setup_t *s) {
    const mt_v6x_ctx_t *c = &mt_v6x_global_ctx;
    uint32_t bad = 0u, tile = 0u, r0, rows;
    mt_s_again_n = s->mt;
    mt_s_again_tr = s->tr;
    for (uint32_t t = 0u; t < s->mt; ++t) {
        mt_s_again[t] = (uint8_t)atomic_load_explicit(&c->s_bad[t], memory_order_acquire);
        bad += mt_s_again[t];
    }
    if (bad == 0u) {
        if (s->kind != MT_S_QKV) mt_s_region_fresh(d->c_ptr, (size_t)d->M * d->N * 2u);
        return 0;
    }
#ifdef A2_PROF
    if (bad * 8u > s->mt && (d->stream_tune & (1u << 23)) == 0u) s->t->ban = true;
#else
    if (bad * 8u > s->mt) s->t->ban = true;
#endif
    if (s->kind == MT_S_OUT16) return (int)bad;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    if (d->w_fmt == MT_V6X_WFMT_A2_0X26) {
        uint8_t local_again[MT_V6X_MAX_T32];
        const uint32_t n_mt = s->mt;
        const uint32_t tr   = s->tr;
        memcpy(local_again, mt_s_again, n_mt);
        uint32_t t = 0u;
        while (t < n_mt) {
            while (t < n_mt && local_again[t] == 0u) ++t;
            if (t >= n_mt) break;
            uint32_t e = t;
            while (e < n_mt && local_again[e] != 0u) ++e;
            r0   = MT_V6X_MIN(d->M, t * tr);
            rows = MT_V6X_MIN(d->M, e * tr) - r0;
            t    = e;
            if (rows == 0u) continue;
            mt_v6x_desc_t p = *d;
            p.M = rows;
            p.stream_tune = d->stream_tune & ~1u;
            p.a_ptr = (const uint8_t *)d->a_ptr + (size_t)r0 * d->K * 2u;
            if (s->kind == MT_S_QKV) {
                p.qkv_m_stride = d->qkv_m_stride ? d->qkv_m_stride : d->M;
                p.qkv_row_offset = d->qkv_row_offset + r0;
            } else {
                if (d->a_row_minmax) p.a_row_minmax = d->a_row_minmax + 2u * (size_t)r0;
                p.x_res_f16 = d->x_res_f16 + (size_t)r0 * d->N;
                p.c_ptr = (uint16_t *)d->c_ptr + (size_t)r0 * d->N;
                if (d->hot_act_f32) p.hot_act_f32 = d->hot_act_f32 + (size_t)r0 * (d->k_hot ? d->k_hot : 64u);
            }
            mt_s_a2_redo_4b_flag = true;
            const int rc = mt_v6x_run(env, &p, NULL);
            mt_s_a2_redo_4b_flag = false;
            if (rc != 0) return rc;
        }
        return (int)bad;
    }
#endif
    while ((rows = mt_s_next_again(d->M, &tile, &r0)) != 0u) {
        mt_v6x_desc_t p = *d;
        p.M = rows;
        p.stream_tune = 1u;
        p.a_ptr = (const uint8_t *)d->a_ptr + (size_t)r0 * d->K * 2u;
        if (s->kind == MT_S_QKV) {
            p.qkv_m_stride = d->qkv_m_stride ? d->qkv_m_stride : d->M;
            p.qkv_row_offset = d->qkv_row_offset + r0;
        } else {
            if (d->a_row_minmax) p.a_row_minmax = d->a_row_minmax + 2u * (size_t)r0;
            p.x_res_f16 = d->x_res_f16 + (size_t)r0 * d->N;
            p.c_ptr = (uint16_t *)d->c_ptr + (size_t)r0 * d->N;
            if (d->hot_act_f32) p.hot_act_f32 = d->hot_act_f32 + (size_t)r0 * (d->k_hot ? d->k_hot : 64u);
        }
        const int rc = mt_v6x_run(env, &p, NULL);
        if (rc != 0) return rc;
    }
    return (int)bad;
}

#endif
