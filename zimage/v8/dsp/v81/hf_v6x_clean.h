#ifndef HF_V6X_CLEAN_H
#define HF_V6X_CLEAN_H

#define MT_S_REGIONS 16u

typedef struct { uintptr_t lo, hi; } mt_s_range_t;
static mt_s_range_t mt_s_region[MT_S_REGIONS];
static mt_s_range_t mt_s_fresh[4];
static uint32_t     mt_s_fresh_n;

static inline void mt_s_clean(const void *p, uint32_t lines) {
    const uint8_t *q = (const uint8_t *)p;
    for (uint32_t i = 0u; i < lines; ++i) asm volatile("dccleana(%0)" :: "r"(q + (size_t)i * 128u) : "memory");
}

static inline void mt_s_clean_box(const void *p, uint32_t width, uint32_t rows, size_t stride) {
    for (uint32_t r = 0u; r < rows; ++r) {
        const uintptr_t a = (uintptr_t)p + (size_t)r * stride, a0 = a & ~(uintptr_t)127u;
        mt_s_clean((const void *)a0, (uint32_t)(a + width - a0 + 127u) >> 7);
    }
}

static bool mt_s_region_has(const void *p, size_t bytes) {
    const uintptr_t lo = (uintptr_t)p, hi = lo + bytes;
    for (uint32_t i = 0u; i < MT_S_REGIONS; ++i) {
        if (mt_s_region[i].hi != 0u && mt_s_region[i].lo <= lo && hi <= mt_s_region[i].hi) return true;
    }
    return false;
}

static void mt_s_region_fresh(const void *p, size_t bytes) {
    if (mt_s_fresh_n < 4u) {
        mt_s_fresh[mt_s_fresh_n].lo = (uintptr_t)p;
        mt_s_fresh[mt_s_fresh_n].hi = (uintptr_t)p + bytes;
        ++mt_s_fresh_n;
    }
}

static void mt_s_region_drop(uint64_t p, uint64_t bytes) {
    const uint64_t hi = p + bytes;
    if (p == 0u || bytes == 0u) return;
    for (uint32_t i = 0u; i < MT_S_REGIONS; ++i) {
        if (mt_s_region[i].hi != 0u && (uint64_t)mt_s_region[i].lo < hi && p < (uint64_t)mt_s_region[i].hi) {
            mt_s_region[i].lo = mt_s_region[i].hi = 0u;
        }
    }
}

static void mt_s_region_commit(bool ok) {
    for (uint32_t k = 0u; k < mt_s_fresh_n && ok; ++k) {
        static uint32_t turn;
        uint32_t at = MT_S_REGIONS;
        mt_s_region_drop(mt_s_fresh[k].lo, mt_s_fresh[k].hi - mt_s_fresh[k].lo);
        for (uint32_t i = 0u; i < MT_S_REGIONS; ++i) if (mt_s_region[i].hi == 0u) { at = i; break; }
        if (at == MT_S_REGIONS) at = (turn++) & (MT_S_REGIONS - 1u);
        mt_s_region[at] = mt_s_fresh[k];
    }
    mt_s_fresh_n = 0u;
}

#ifdef A2_PROF
enum { MT_S_T_PACK, MT_S_T_DRAIN, MT_S_T_FIN, MT_S_T_IDLE, MT_S_T_HDMA, MT_S_T_HPACK, MT_S_T_HRING, MT_S_T_HMX, MT_S_T_X1, MT_S_T_X2, MT_S_T_X3, MT_S_T_X4, MT_S_T_N };
static uint64_t mt_s_time[9][MT_S_T_N];
static inline uint64_t mt_s_now(void) { uint64_t t; asm volatile("%0 = C31:30" : "=r"(t)); return t; }
#define MT_S_TRACE_N 16383u
static struct { uint32_t n, t0; struct { uint32_t at; uint16_t len; uint16_t what; } e[MT_S_TRACE_N]; } mt_s_trace[9];
static inline void mt_s_note(uint32_t th, uint32_t what, uint64_t t0) {
    const uint32_t d = (uint32_t)(mt_s_now() - t0);
    mt_s_time[th][what] += d;
    if (d == 0u || what == MT_S_T_IDLE || mt_s_trace[th].n >= MT_S_TRACE_N) return;
    const uint32_t i = mt_s_trace[th].n++;
    mt_s_trace[th].e[i].at = (uint32_t)t0;
    mt_s_trace[th].e[i].len = (uint16_t)(d < 65535u ? d : 65535u);
    mt_s_trace[th].e[i].what = (uint16_t)what;
}
static inline void mt_s_trace_begin(void) {
    for (uint32_t i = 0u; i < 9u; ++i) {
        mt_s_trace[i].n = 0u;
        mt_s_trace[i].t0 = (uint32_t)mt_s_now();
        for (uint32_t k = 0u; k < MT_S_T_N; ++k) mt_s_time[i][k] = 0u;
    }
}
#define MT_S_TIMED(th, what, ...) do { const uint64_t _t0 = mt_s_now(); __VA_ARGS__; mt_s_note(th, what, _t0); } while (0)
#else
#define MT_S_TIMED(th, what, ...) do { __VA_ARGS__; } while (0)
#endif

#endif
