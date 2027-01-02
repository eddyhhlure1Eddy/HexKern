#ifndef HF_NF4_MEGATILE_LOCKFREE_H
#define HF_NF4_MEGATILE_LOCKFREE_H

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_v6x_abi_ext.h"
#include "hf_hw_primitives.h"
#include "hf_nf4_2l_tensor_format.h"
#include "hf_hwdec_a2_lockfree.h"

#define HF_A2_LF_TARGET_ARCH        81u
#define HF_A2_LF_OS_RESERVE         0u
#define HF_A2_LF_NHVX               8u
#define HF_A2_LF_MAX_HW_THREADS     12u
#define HF_A2_LF_DMA_CHUNK_B        131072u

#define HF_A2_LF_VTCM_GUARD_B       16384u
#define HF_A2_LF_VTCM_HARD_CAP_B    (8176u * 1024u)
#define HF_A2_LF_VTCM_HEADER_B      4096u
#define HF_A2_LF_MAX_W              8u
#define HF_A2_LF_MAX_ROWS           8192u
#define HF_A2_LF_MAX_TILES          (HF_A2_LF_MAX_ROWS / 64u)
#define HF_A2_LF_MAX_K              12288u
#define HF_A2_LF_MAX_N              16384u
#define HF_A2_LF_MAX_SLOTS          32u
#define HF_A2_LF_MAX_KHOT           128u
#define HF_A2_LF_VC_DEPTH           2u
#define HF_A2_LF_DMA_RING_CAP       512u
#define HF_A2_LF_MAX_DEC_SEGS       192u

#define HF_A2_LF_DISPATCH_OK          0
#define HF_A2_LF_DISPATCH_PASSTHROUGH 1

#define HF_A2_LF_CVT_2B_HI_RETAIN   0x8001u
#define HF_A2_LF_CVT_2B_LO_CLEAR    0x9002u
#define HF_A2_LF_CVT_4B_B0_RETAIN   0x8003u
#define HF_A2_LF_CVT_4B_B1_RETAIN   0x9003u
#define HF_A2_LF_CVT_4B_B2_RETAIN   0xA003u
#define HF_A2_LF_CVT_4B_B3_CLEAR    0xB002u

#define HF_A2_LF_MIN(a, b)          ((a) < (b) ? (a) : (b))
#define HF_A2_LF_MAX(a, b)          ((a) > (b) ? (a) : (b))
#define HF_A2_LF_ALIGN_UP(x, a)     (((x) + ((a) - 1u)) & ~((a) - 1u))

static inline uint32_t hf_a2_lf_udiv32(uint32_t num, uint32_t den) {
    if (den == 0u || num < den) return 0u;
    if (den == 1u) return num;
    if ((den & (den - 1u)) == 0u) return num >> (uint32_t)__builtin_ctz(den);
    uint32_t q = 0u, r = 0u;
    for (int i = 31; i >= 0; --i) {
        r = (r << 1) | ((num >> i) & 1u);
        if (r >= den) { r -= den; q |= (1u << i); }
        asm volatile("" : "+r"(r), "+r"(q));
    }
    return q;
}

static inline uint32_t hf_a2_lf_div_nth(uint32_t x, uint32_t nth) {
    if (nth == 8u) return x >> 3;
    if (nth == 6u) return (uint32_t)(((uint64_t)x * 0xAAAAAAABULL) >> 34);
    if (nth == 4u) return x >> 2;
    if (nth == 2u) return x >> 1;
    if (nth == 1u) return x;
    return hf_a2_lf_udiv32(x, nth);
}

static inline void hf_a2_lf_pause(void) {
    asm volatile("pause(#16)\n" ::: "memory");
}

static inline void hf_a2_lf_syncht(void) {
    asm volatile("syncht\n" ::: "memory");
}

static inline void hf_a2_lf_dccleaninva_range(const void *ptr, size_t bytes) {
    const uintptr_t p0 = (uintptr_t)ptr & ~(uintptr_t)31u;
    const uintptr_t p1 = (uintptr_t)ptr + bytes;
    for (uintptr_t p = p0; p < p1; p += 32u) {
        asm volatile("dccleaninva(%0)\n" :: "r"(p) : "memory");
    }
}

static inline void hf_a2_lf_l2fetch_1d(const void *p, uint32_t bytes) {
    if (!bytes) return;
    const uint32_t w = (bytes > 65535u) ? 65535u : bytes;
    const uint64_t ctl = ((uint64_t)w << 32) | ((uint64_t)w << 16) | 1ULL;
    asm volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctl));
}

static inline uint32_t hf_a2_lf_f32_to_u32(float f) {
    uint32_t u = 0u; memcpy(&u, &f, 4u); return u;
}

static inline float hf_a2_lf_u32_to_f32(uint32_t u) {
    float f = 0.0f; memcpy(&f, &u, 4u); return f;
}

static inline bool hf_a2_lf_isfinite_f32(float f) {
    return (hf_a2_lf_f32_to_u32(f) & 0x7F800000u) != 0x7F800000u;
}

static inline float hf_a2_lf_rcp_pos_f32(float x) {
    uint32_t u = hf_a2_lf_f32_to_u32(x);
    float y = hf_a2_lf_u32_to_f32(0x7EF127EAu - u);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

static inline float hf_a2_lf_rsqrtf_exact(float x) {
    if (x <= 1e-30f) x = 1e-30f;
    uint32_t i = 0x5F375A86u - (hf_a2_lf_f32_to_u32(x) >> 1);
    float y = hf_a2_lf_u32_to_f32(i);
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

static inline uint16_t hf_a2_lf_f32_to_f16_scalar(float f) {
    if (f >  65504.0f) f =  65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    return hf_f32_to_f16_scalar(f);
}

static inline float hf_a2_lf_pow2_hot_scale(float max_abs) {
    if (max_abs <= 512.0f) return 1.0f;
    uint32_t bits = hf_a2_lf_f32_to_u32(max_abs * (1.0f / 512.0f));
    uint32_t exp  = (bits >> 23) & 0xFFu;
    if ((bits & 0x007FFFFFu) != 0u) ++exp;
    if (exp > 250u) exp = 250u;
    return hf_a2_lf_u32_to_f32(exp << 23);
}

static inline uint64_t hf_a2_lf_sim_pcycles(void) {
#if defined(HF_ON_QURT)
    return 0ULL;
#else
    uint64_t c = 0ULL;
    asm volatile("%0 = pcycle" : "=r"(c));
    return c;
#endif
}

typedef struct __attribute__((packed, aligned(4))) {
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
} hf_a2_lf_dma_t0_t;

typedef union __attribute__((aligned(32))) {
    hf_a2_lf_dma_t0_t t0;
    uint32_t          w[8];
} hf_a2_lf_dma_slot_t;

_Static_assert(sizeof(hf_a2_lf_dma_t0_t) == 16u, "DMA T0 desc must be 16B");
_Static_assert(sizeof(hf_a2_lf_dma_slot_t) == 32u, "DMA slot must be 32B");

static hf_a2_lf_dma_slot_t hf_a2_lf_dma_ring[HF_A2_LF_DMA_RING_CAP] __attribute__((aligned(128)));
static hf_a2_lf_dma_slot_t hf_a2_lf_dma_dummy                       __attribute__((aligned(128)));

static inline void hf_a2_lf_hw_dma_begin(uint32_t *cnt) { *cnt = 0u; }

#if defined(HF_ON_QURT)
static inline void hf_a2_lf_hw_dma_commit(uint32_t *cnt) {
    const uint32_t n = *cnt;
    if (!n) return;
    for (uint32_t i = 0u; i + 1u < n; ++i) {
        hf_a2_lf_dma_ring[i].t0.next = &hf_a2_lf_dma_ring[i + 1u].t0;
    }
    hf_a2_lf_dma_ring[n - 1u].t0.order = 1u;
    hf_a2_lf_dma_dummy.t0.next = NULL;
    hf_a2_lf_dma_dummy.w[1] = 0x80000000u;
    asm volatile(" release(%0):at" :: "r"(&hf_a2_lf_dma_dummy) : "memory");
    for (uint32_t i = 0u; i < n; ++i) {
        asm volatile(" release(%0):at" :: "r"(&hf_a2_lf_dma_ring[i]) : "memory");
    }
    asm volatile(" dmlink(%0, %1)" :: "r"(&hf_a2_lf_dma_dummy.t0), "r"(&hf_a2_lf_dma_ring[0].t0) : "memory");
}

static inline void hf_a2_lf_hw_dma_wait(uint32_t *cnt) {
    if (!cnt || !*cnt) return;
    unsigned int r = 0u;
    asm volatile(" %0 = dmwait" : "=r"(r) :: "memory");
    (void)r;
    hf_a2_lf_syncht();
    *cnt = 0u;
}

static inline bool hf_a2_lf_hw_dma_poll_done(uint32_t *cnt) {
    const uint32_t n = *cnt;
    if (!n) return true;
    unsigned int r = 0u;
    asm volatile(" %0 = dmpoll" : "=r"(r) :: "memory");
    (void)r;
    const volatile hf_a2_lf_dma_t0_t *last = &hf_a2_lf_dma_ring[n - 1u].t0;
    if (last->done) {
        hf_a2_lf_hw_dma_wait(cnt);
        return true;
    }
    return false;
}

static inline void hf_a2_lf_hw_dma_push(uint32_t *cnt, uint8_t *vtcm_dst,
                                        const uint8_t *ddr_src, size_t total_bytes,
                                        uint32_t src_bypass) {
    if (!total_bytes) return;
    size_t off = 0u;
    while (off < total_bytes) {
        if (*cnt >= HF_A2_LF_DMA_RING_CAP - 1u) {
            hf_a2_lf_hw_dma_commit(cnt);
            hf_a2_lf_hw_dma_wait(cnt);
        }
        const size_t rem = total_bytes - off;
        const size_t len = HF_A2_LF_MIN((size_t)HF_A2_LF_DMA_CHUNK_B, rem);
        hf_a2_lf_dma_t0_t *cur = &hf_a2_lf_dma_ring[(*cnt)++].t0;
        cur->next       = NULL;
        cur->length     = (uint32_t)len;
        cur->desc_size  = 0u;
        cur->dst_comp   = 0u;
        cur->src_comp   = 0u;
        cur->dst_bypass = 0u;
        cur->src_bypass = src_bypass & 1u;
        cur->order      = 0u;
        cur->done       = 0u;
        cur->src        = (uint32_t)(uintptr_t)(ddr_src + off);
        cur->dst        = (uint32_t)(uintptr_t)(vtcm_dst + off);
        off += len;
    }
}
#else
static inline void hf_a2_lf_hw_dma_push(uint32_t *cnt, uint8_t *vtcm_dst,
                                        const uint8_t *ddr_src, size_t total_bytes,
                                        uint32_t src_bypass) {
    (void)src_bypass;
    (void)hf_a2_lf_dma_ring;
    (void)hf_a2_lf_dma_dummy;
    if (!total_bytes) return;
    memcpy(vtcm_dst, ddr_src, total_bytes);
    if (cnt) (*cnt)++;
}
static inline void hf_a2_lf_hw_dma_commit(uint32_t *cnt) { (void)cnt; }
static inline void hf_a2_lf_hw_dma_wait(uint32_t *cnt) {
    if (cnt && *cnt) { hf_a2_lf_syncht(); *cnt = 0u; }
}
static inline bool hf_a2_lf_hw_dma_poll_done(uint32_t *cnt) {
    hf_a2_lf_hw_dma_wait(cnt);
    return true;
}
#endif

static inline HVX_Vector hf_a2_lf_vsplat_f32(float f) {
    return Q6_V_vsplat_R((int32_t)hf_a2_lf_f32_to_u32(f));
}

static inline HVX_Vector hf_a2_lf_load_u(const void *ptr) {
    const uintptr_t addr = (uintptr_t)ptr;
    const HVX_Vector *p = (const HVX_Vector *)(addr & ~(uintptr_t)127u);
    const unsigned int rem = (unsigned int)(addr & 127u);
    if (rem == 0u) return p[0];
    return Q6_V_valign_VVR(p[1], p[0], rem);
}

static inline void hf_a2_lf_store_u(void *ptr, HVX_Vector v) {
    if (((uintptr_t)ptr & 127u) == 0u) *(HVX_Vector *)ptr = v;
    else                               *(HVX_UVector *)ptr = v;
}

static __attribute__((noinline)) HVX_Vector hf_a2_lf_load64_noplt(const void *src) {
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

static __attribute__((noinline)) void hf_a2_lf_store64_noplt(void *dst, HVX_Vector v) {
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

static inline HVX_Vector hf_a2_lf_load64_hvx(const void *src) {
    const uintptr_t addr = (uintptr_t)src;
    if ((addr & 127u) == 0u)  return *(const HVX_Vector *)addr;
    if ((addr & 127u) == 64u) return Q6_V_vror_VR(*(const HVX_Vector *)(addr - 64u), 64);
    return hf_a2_lf_load64_noplt(src);
}

static inline void hf_a2_lf_store64_hvx(void *dst, HVX_Vector v) {
    const uintptr_t addr = (uintptr_t)dst;
    if ((addr & 127u) == 0u) {
        Q6_vmem_QRIV(Q6_Q_vsetq_R(64), (HVX_Vector *)addr, v);
        return;
    }
    if ((addr & 127u) == 64u) {
        Q6_vmem_QnRIV(Q6_Q_vsetq_R(64), (HVX_Vector *)(addr - 64u), Q6_V_vror_VR(v, 64));
        return;
    }
    hf_a2_lf_store64_noplt(dst, v);
    hf_a2_lf_dccleaninva_range(dst, 64u);
}

static inline HVX_VectorPair hf_a2_lf_seq_f16_to_f32pair(HVX_Vector v_seq) {
    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_seq), Q6_Vh_vsplat_R(0x3C00));
}

static inline HVX_Vector hf_a2_lf_f32pair_to_seq_f16(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector v_max = hf_a2_lf_vsplat_f32(65504.0f);
    const HVX_Vector v_min = hf_a2_lf_vsplat_f32(-65504.0f);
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

static inline HVX_VectorPair hf_a2_lf_seq_bf16_to_f32pair(HVX_Vector v_bf16) {
    return Q6_W_vshuff_VVR(v_bf16, Q6_V_vzero(), -2);
}

static inline HVX_Vector hf_a2_lf_f32pair_to_seq_bf16_rne(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector v_one  = Q6_V_vsplat_R(1);
    const HVX_Vector v_7fff = Q6_V_vsplat_R(0x7FFF);
    HVX_Vector b0 = Q6_Vw_vadd_VwVw(v_7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v0, 16), v_one));
    HVX_Vector b1 = Q6_Vw_vadd_VwVw(v_7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v1, 16), v_one));
    return Q6_Vh_vpacko_VwVw(Q6_Vw_vadd_VwVw(v1, b1), Q6_Vw_vadd_VwVw(v0, b0));
}

static inline float hf_a2_lf_hsum_f32(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return hf_a2_lf_u32_to_f32((uint32_t)Q6_R_vextract_VR(v, 0));
}

static inline float hf_a2_lf_hmin_f32(HVX_Vector v) {
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return hf_a2_lf_u32_to_f32((uint32_t)Q6_R_vextract_VR(v, 0));
}

static inline float hf_a2_lf_hmax_f32(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return hf_a2_lf_u32_to_f32((uint32_t)Q6_R_vextract_VR(v, 0));
}

#define HF_A2_LF_FWHT_STAGE(v0, v1, v2, v3, s_bytes) do {                \
    HVX_VectorPair _e0 = Q6_W_vdeal_VVR((v1), (v0), -(s_bytes));         \
    HVX_VectorPair _e1 = Q6_W_vdeal_VVR((v3), (v2), -(s_bytes));         \
    HVX_Vector _s0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0)); \
    HVX_Vector _d0 = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0)); \
    HVX_Vector _s1 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(_e1), Q6_V_hi_W(_e1)); \
    HVX_Vector _d1 = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(_e1), Q6_V_hi_W(_e1)); \
    HVX_VectorPair _o0 = Q6_W_vshuff_VVR(_d0, _s0, -(s_bytes));          \
    HVX_VectorPair _o1 = Q6_W_vshuff_VVR(_d1, _s1, -(s_bytes));          \
    (v0) = Q6_V_lo_W(_o0); (v1) = Q6_V_hi_W(_o0);                        \
    (v2) = Q6_V_lo_W(_o1); (v3) = Q6_V_hi_W(_o1);                        \
} while (0)

static inline void hf_a2_lf_fwht32_f32_x4(HVX_Vector *v0, HVX_Vector *v1,
                                          HVX_Vector *v2, HVX_Vector *v3) {
    HVX_Vector a0 = *v0, a1 = *v1, a2 = *v2, a3 = *v3;
    HF_A2_LF_FWHT_STAGE(a0, a1, a2, a3,  4);
    HF_A2_LF_FWHT_STAGE(a0, a1, a2, a3,  8);
    HF_A2_LF_FWHT_STAGE(a0, a1, a2, a3, 16);
    HF_A2_LF_FWHT_STAGE(a0, a1, a2, a3, 32);
    HF_A2_LF_FWHT_STAGE(a0, a1, a2, a3, 64);
    *v0 = a0; *v1 = a1; *v2 = a2; *v3 = a3;
}

static inline void hf_a2_lf_silu_f32_x4(HVX_Vector *px0, HVX_Vector *px1,
                                        HVX_Vector *px2, HVX_Vector *px3) {
    const HVX_Vector v_sign  = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_lo    = hf_a2_lf_vsplat_f32(-40.0f);
    const HVX_Vector v_hi    = hf_a2_lf_vsplat_f32(40.0f);
    const HVX_Vector v_log2e = hf_a2_lf_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_ln2   = hf_a2_lf_vsplat_f32(0.6931471805599453f);
    const HVX_Vector v_half  = hf_a2_lf_vsplat_f32(0.5f);
    const HVX_Vector v_one   = hf_a2_lf_vsplat_f32(1.0f);
    const HVX_Vector v_two   = hf_a2_lf_vsplat_f32(2.0f);
    const HVX_Vector v_127   = Q6_V_vsplat_R(127);
    const HVX_Vector v_rcpm  = Q6_V_vsplat_R((int32_t)0x7EF127EAu);
    const HVX_Vector c5      = hf_a2_lf_vsplat_f32(0.0083333333f);
    const HVX_Vector c4      = hf_a2_lf_vsplat_f32(0.0416666667f);
    const HVX_Vector c3      = hf_a2_lf_vsplat_f32(0.1666666667f);

    HVX_Vector x0 = *px0, x1 = *px1, x2 = *px2, x3 = *px3;
    HVX_Vector e0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_V_vxor_VV(x0, v_sign)));
    HVX_Vector e1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_V_vxor_VV(x1, v_sign)));
    HVX_Vector e2 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_V_vxor_VV(x2, v_sign)));
    HVX_Vector e3 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_V_vxor_VV(x3, v_sign)));
    HVX_Vector z0 = Q6_Vsf_vmpy_VsfVsf(e0, v_log2e), z1 = Q6_Vsf_vmpy_VsfVsf(e1, v_log2e);
    HVX_Vector z2 = Q6_Vsf_vmpy_VsfVsf(e2, v_log2e), z3 = Q6_Vsf_vmpy_VsfVsf(e3, v_log2e);
    HVX_Vector n0 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(z0, Q6_V_vor_VV(Q6_V_vand_VV(z0, v_sign), v_half)));
    HVX_Vector n1 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(z1, Q6_V_vor_VV(Q6_V_vand_VV(z1, v_sign), v_half)));
    HVX_Vector n2 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(z2, Q6_V_vor_VV(Q6_V_vand_VV(z2, v_sign), v_half)));
    HVX_Vector n3 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(z3, Q6_V_vor_VV(Q6_V_vand_VV(z3, v_sign), v_half)));
    HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(e0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(n0), v_ln2));
    HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(e1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(n1), v_ln2));
    HVX_Vector r2 = Q6_Vsf_vsub_VsfVsf(e2, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(n2), v_ln2));
    HVX_Vector r3 = Q6_Vsf_vsub_VsfVsf(e3, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(n3), v_ln2));

    HVX_Vector p0 = Q6_Vsf_vadd_VsfVsf(c4, Q6_Vsf_vmpy_VsfVsf(c5, r0));
    HVX_Vector p1 = Q6_Vsf_vadd_VsfVsf(c4, Q6_Vsf_vmpy_VsfVsf(c5, r1));
    HVX_Vector p2 = Q6_Vsf_vadd_VsfVsf(c4, Q6_Vsf_vmpy_VsfVsf(c5, r2));
    HVX_Vector p3 = Q6_Vsf_vadd_VsfVsf(c4, Q6_Vsf_vmpy_VsfVsf(c5, r3));
    p0 = Q6_Vsf_vadd_VsfVsf(c3, Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(c3, Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p2 = Q6_Vsf_vadd_VsfVsf(c3, Q6_Vsf_vmpy_VsfVsf(p2, r2));
    p3 = Q6_Vsf_vadd_VsfVsf(c3, Q6_Vsf_vmpy_VsfVsf(p3, r3));
    p0 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p2 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(p2, r2));
    p3 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(p3, r3));
    p0 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p2 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p2, r2));
    p3 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p3, r3));
    p0 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p2 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p2, r2));
    p3 = Q6_Vsf_vadd_VsfVsf(v_one,  Q6_Vsf_vmpy_VsfVsf(p3, r3));

    HVX_Vector d0 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p0, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n0, v_127), 23)));
    HVX_Vector d1 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p1, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n1, v_127), 23)));
    HVX_Vector d2 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p2, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n2, v_127), 23)));
    HVX_Vector d3 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p3, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n3, v_127), 23)));
    HVX_Vector y0 = Q6_Vw_vsub_VwVw(v_rcpm, d0), y1 = Q6_Vw_vsub_VwVw(v_rcpm, d1);
    HVX_Vector y2 = Q6_Vw_vsub_VwVw(v_rcpm, d2), y3 = Q6_Vw_vsub_VwVw(v_rcpm, d3);
    for (int it = 0; it < 2; ++it) {
        y0 = Q6_Vsf_vmpy_VsfVsf(y0, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d0, y0)));
        y1 = Q6_Vsf_vmpy_VsfVsf(y1, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d1, y1)));
        y2 = Q6_Vsf_vmpy_VsfVsf(y2, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d2, y2)));
        y3 = Q6_Vsf_vmpy_VsfVsf(y3, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d3, y3)));
    }
    *px0 = Q6_Vsf_vmpy_VsfVsf(x0, y0);
    *px1 = Q6_Vsf_vmpy_VsfVsf(x1, y1);
    *px2 = Q6_Vsf_vmpy_VsfVsf(x2, y2);
    *px3 = Q6_Vsf_vmpy_VsfVsf(x3, y3);
}

static inline HVX_Vector hf_a2_lf_quant_4vec_f32_to_u8(
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
    HVX_Vector v_inv, HVX_Vector v_zpp
) {
    const HVX_Vector v_0 = Q6_V_vzero(), v_255 = hf_a2_lf_vsplat_f32(255.0f);
    HVX_Vector q0 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(v_0, Q6_Vsf_vmin_VsfVsf(v_255, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0, v_inv), v_zpp))));
    HVX_Vector q1 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(v_0, Q6_Vsf_vmin_VsfVsf(v_255, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v1, v_inv), v_zpp))));
    HVX_Vector q2 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(v_0, Q6_Vsf_vmin_VsfVsf(v_255, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v2, v_inv), v_zpp))));
    HVX_Vector q3 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(v_0, Q6_Vsf_vmin_VsfVsf(v_255, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v3, v_inv), v_zpp))));
    return Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q3, q2), Q6_Vh_vpack_VwVw_sat(q1, q0));
}

static inline void hf_a2_lf_pack_4rows_u8_k128(
    uint8_t *vtcm_k0, uint32_t rg, HVX_Vector r0, HVX_Vector r1, HVX_Vector r2, HVX_Vector r3
) {
    HVX_VectorPair p01 = Q6_W_vshuff_VVR(r1, r0, -1);
    HVX_VectorPair p23 = Q6_W_vshuff_VVR(r3, r2, -1);
    HVX_VectorPair q0  = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -2);
    HVX_VectorPair q1  = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -2);
    const size_t off = (size_t)rg * 128u;
    *(HVX_Vector *)(vtcm_k0 + 0u * 2048u + off) = Q6_V_lo_W(q0);
    *(HVX_Vector *)(vtcm_k0 + 1u * 2048u + off) = Q6_V_hi_W(q0);
    *(HVX_Vector *)(vtcm_k0 + 2u * 2048u + off) = Q6_V_lo_W(q1);
    *(HVX_Vector *)(vtcm_k0 + 3u * 2048u + off) = Q6_V_hi_W(q1);
}

static inline void hf_a2_lf_unpack_vc_rg(
    const uint8_t *vc_tile, uint32_t rg, bool is_4b, HVX_Vector r_out[4]
) {
    const size_t off = (size_t)rg * 128u;
    if (!is_4b) {
        const HVX_Vector hi_s = Q6_V_vxor_VV(*(const HVX_Vector *)(vc_tile + off), Q6_Vb_vsplat_R((int32_t)0x80u));
        const HVX_Vector lo   = *(const HVX_Vector *)(vc_tile + 2048u + off);
        const HVX_VectorPair p   = Q6_Wb_vshuffoe_VbVb(hi_s, lo);
        const HVX_VectorPair u02 = Q6_Ww_vunpack_Vh(Q6_Vh_vdeal_Vh(Q6_V_lo_W(p)));
        const HVX_VectorPair u13 = Q6_Ww_vunpack_Vh(Q6_Vh_vdeal_Vh(Q6_V_hi_W(p)));
        r_out[0] = Q6_V_lo_W(u02); r_out[2] = Q6_V_hi_W(u02);
        r_out[1] = Q6_V_lo_W(u13); r_out[3] = Q6_V_hi_W(u13);
        return;
    }
    const HVX_Vector vb3 = *(const HVX_Vector *)(vc_tile + 0u    + off);
    const HVX_Vector vb2 = *(const HVX_Vector *)(vc_tile + 2048u + off);
    const HVX_Vector vb1 = *(const HVX_Vector *)(vc_tile + 4096u + off);
    const HVX_Vector vb0 = *(const HVX_Vector *)(vc_tile + 6144u + off);
    const HVX_VectorPair pl  = Q6_W_vshuff_VVR(vb1, vb0, -1);
    const HVX_VectorPair ph  = Q6_W_vshuff_VVR(vb3, vb2, -1);
    const HVX_VectorPair p0  = Q6_W_vshuff_VVR(Q6_V_lo_W(ph), Q6_V_lo_W(pl), -2);
    const HVX_VectorPair p1  = Q6_W_vshuff_VVR(Q6_V_hi_W(ph), Q6_V_hi_W(pl), -2);
    const HVX_VectorPair d0  = Q6_W_vdeal_VVR(Q6_V_hi_W(p0), Q6_V_lo_W(p0), -4);
    const HVX_VectorPair d1  = Q6_W_vdeal_VVR(Q6_V_hi_W(p1), Q6_V_lo_W(p1), -4);
    const HVX_VectorPair r02 = Q6_W_vdeal_VVR(Q6_V_lo_W(d1), Q6_V_lo_W(d0), -4);
    const HVX_VectorPair r13 = Q6_W_vdeal_VVR(Q6_V_hi_W(d1), Q6_V_hi_W(d0), -4);
    r_out[0] = Q6_V_lo_W(r02); r_out[1] = Q6_V_lo_W(r13);
    r_out[2] = Q6_V_hi_W(r02); r_out[3] = Q6_V_hi_W(r13);
}

static inline void hf_a2_lf_apply_rope64(HVX_Vector *x0, HVX_Vector *x1,
                                         HVX_Vector cs0, HVX_Vector cs1) {
    const HVX_VectorPair xp = Q6_W_vdeal_VVR(*x1, *x0, -4);
    const HVX_VectorPair cp = Q6_W_vdeal_VVR(cs1, cs0, -4);
    const HVX_Vector xe = Q6_V_lo_W(xp), xo = Q6_V_hi_W(xp);
    const HVX_Vector cc = Q6_V_lo_W(cp), ss = Q6_V_hi_W(cp);
    const HVX_Vector ye = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xe, cc), Q6_Vsf_vmpy_VsfVsf(xo, ss));
    const HVX_Vector yo = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xe, ss), Q6_Vsf_vmpy_VsfVsf(xo, cc));
    const HVX_VectorPair yp = Q6_W_vshuff_VVR(yo, ye, -4);
    *x0 = Q6_V_lo_W(yp); *x1 = Q6_V_hi_W(yp);
}

static inline HVX_Vector hf_a2_lf_accum_protob_hot_col(
    HVX_Vector y_base_f32, const uint16_t *a_hot_row_f16, float row_hot_sc,
    const uint16_t *w_hot_ntile_hf, const float *hot_col_sc_32, uint32_t k_hot
) {
    if (row_hot_sc == 0.0f || k_hot == 0u) return y_base_f32;
    const HVX_Vector *wp = (const HVX_Vector *)w_hot_ntile_hf;
    const uint32_t pairs = k_hot >> 1;
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    for (uint32_t p = 0u; p < pairs; ++p) {
        const uint32_t ap = (uint32_t)a_hot_row_f16[2u * p]
                          | ((uint32_t)a_hot_row_f16[2u * p + 1u] << 16);
        const HVX_VectorPair pr = Q6_Wsf_vmpy_VhfVhf(wp[p], Q6_V_vsplat_R((int32_t)ap));
        acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_V_lo_W(pr));
        acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_V_hi_W(pr));
    }
    HVX_Vector yh = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(acc0, acc1), hf_a2_lf_vsplat_f32(row_hot_sc));
    if (hot_col_sc_32) yh = Q6_Vsf_vmpy_VsfVsf(yh, hf_a2_lf_load_u(hot_col_sc_32));
    return Q6_Vsf_vadd_VsfVsf(y_base_f32, yh);
}

static __attribute__((noinline)) void hf_a2_lf_hvx_bake_2bank_bias_col(
    const uint8_t *vb_col, uint32_t kt_sub, const float *col_scale_32,
    uint8_t *vh_512b_out, float *sc_sh_32_out, float *ws_sc_32_out, int32_t *wsum_32_out,
    bool is_protob
) {
    const HVX_Vector v_ones = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector acc_abs = v_zero;
    HVX_Vector acc_sum = v_zero;
    const HVX_Vector *vp = (const HVX_Vector *)vb_col;
    const uint32_t nvec = kt_sub * 8u;
    for (uint32_t i = 0u; i < nvec; ++i) {
        const HVX_Vector w     = vp[i];
        const HVX_Vector abs_w = Q6_Vb_vabs_Vb(w);
        acc_abs = Q6_Vuw_vrmpyacc_VuwVubVub(acc_abs, abs_w, v_ones);
        acc_sum = Q6_Vw_vrmpyacc_VwVbVb(acc_sum, w, v_ones);
    }
    const HVX_Vector v_sc    = hf_a2_lf_load_u(col_scale_32);
    const HVX_Vector v_absws = Q6_Vw_vmax_VwVw(acc_sum, Q6_Vw_vsub_VwVw(v_zero, acc_sum));
    const HVX_VectorPred q_gt32k  = Q6_Q_vcmp_gt_VwVw(acc_abs, Q6_V_vsplat_R(32768));
    const HVX_VectorPred q_gt160k = Q6_Q_vcmp_gt_VwVw(acc_abs, Q6_V_vsplat_R(163840));
    const HVX_Vector v_b128  = Q6_Vw_vasl_VwR(acc_abs, 7);
    const HVX_Vector v_bsafe = is_protob ? v_b128 : Q6_V_vmux_QVV(
        q_gt160k, Q6_Vw_vmpyie_VwVuh(acc_abs, Q6_V_vsplat_R(52)),
        Q6_V_vmux_QVV(q_gt32k, Q6_Vw_vmpyie_VwVuh(acc_abs, Q6_V_vsplat_R(84)),
                      v_b128));
    const HVX_Vector v_bdc = Q6_Vw_vadd_VwVw(
        Q6_Vw_vasl_VwR(v_absws, 7),
        Q6_V_vmux_QVV(q_gt160k, Q6_Vw_vmpyie_VwVuh(acc_abs, Q6_V_vsplat_R(24)),
                      Q6_Vw_vasl_VwR(acc_abs, 5)));
    const HVX_Vector v_bound = Q6_Vw_vmax_VwVw(v_bsafe, v_bdc);

    const HVX_Vector v_one = Q6_V_vsplat_R(1);
    HVX_Vector v_s = v_zero, v_rnd = v_zero;
    for (uint32_t k = 0u; k < 14u; ++k) {
        const HVX_VectorPred q_gt = Q6_Q_vcmp_gt_VwVw(v_bound, Q6_V_vsplat_R((int32_t)((32768u << k) - 1u)));
        v_s   = Q6_Vw_vadd_VwVw(v_s, Q6_V_vmux_QVV(q_gt, v_one, v_zero));
        v_rnd = Q6_V_vmux_QVV(q_gt, Q6_V_vsplat_R((int32_t)(1u << k)), v_rnd);
    }
    const HVX_Vector v_pow2s = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(127), v_s), 23);
    const HVX_Vector v_off   = Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(v_zero, Q6_Vw_vasl_VwR(acc_sum, 7)), v_rnd);
    const HVX_Vector v_vh0   = Q6_V_vor_VV(Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_s), 10),
                                           Q6_V_vsplat_R((int32_t)(128u << 23)));
    const HVX_Vector v_vh2   = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_s), 10);

    *(HVX_Vector *)sc_sh_32_out = Q6_Vsf_vmpy_VsfVsf(v_sc, v_pow2s);
    *(HVX_Vector *)ws_sc_32_out = Q6_Vsf_vmpy_VsfVsf(v_sc, Q6_Vsf_equals_Vw(acc_sum));
    if (wsum_32_out) *(HVX_Vector *)wsum_32_out = acc_sum;
    HVX_Vector *vh = (HVX_Vector *)vh_512b_out;
    vh[0] = v_vh0; vh[1] = v_off; vh[2] = v_vh2; vh[3] = v_off;
    hf_a2_lf_syncht();
}

static inline uint32_t hf_a2_lf_hmx_safe_chunk(const void *a_p, const void *b_p, uint32_t rem) {
    uint32_t ch = HF_A2_LF_MIN(rem, 32u);
    const uint32_t a_left = 0x100000u - ((uint32_t)(uintptr_t)a_p & 0xFFFFFu);
    const uint32_t b_left = 0x100000u - ((uint32_t)(uintptr_t)b_p & 0xFFFFFu);
    const uint32_t ca = a_left >> 11;
    const uint32_t cb = b_left >> 10;
    if (ca < ch) ch = ca;
    if (cb < ch) ch = cb;
    return (ch > 0u) ? ch : 1u;
}

static inline void hf_a2_lf_hmx_init_scale_int(uint8_t *scl_256b, uint32_t sh) {
    volatile uint32_t *p = (volatile uint32_t *)scl_256b;
    const uint32_t w = (sh << 10);
    for (uint32_t i = 0u; i < 32u; ++i) { p[i] = w; p[32u + i] = 0u; }
}

static inline void hf_a2_lf_hmx_setup_4bank(const uint8_t *s0, const uint8_t *s1,
                                            const uint8_t *s2, const uint8_t *s3) {
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s0 | 0u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s1 | 1u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s2 | 2u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s3 | 3u) : "memory");
    asm volatile("mxclracc\n" ::: "memory");
}

static inline void hf_a2_lf_hmx_load_bias_2bank(const uint8_t *h_512b) {
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)h_512b | 0u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(h_512b + 256u) | 1u) : "memory");
}

static inline void hf_a2_lf_hmx_kloop_i8(const uint8_t *ap, const uint8_t *bp, uint32_t kt) {
    uint32_t rem = kt;
    while (rem > 0u) {
        const uint32_t ch = hf_a2_lf_hmx_safe_chunk(ap, bp, rem);
        const uint32_t ra = (ch << 11) - 1u;
        const uint32_t rb = (ch << 10) - 1u;
        asm volatile("{\n activation.ub = mxmem(%2, %0):deep\n weight.b = mxmem(%3, %1)\n}\n"
                     :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
        ap += (size_t)ch << 11;
        bp += (size_t)ch << 10;
        rem -= ch;
    }
}

static inline void hf_a2_lf_hmx_drain_2bank(uint8_t *o) {
    const uint32_t r0 = HF_A2_LF_CVT_2B_HI_RETAIN, r1 = HF_A2_LF_CVT_2B_LO_CLEAR, z = 0u;
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r0) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 0u),    "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r1) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 2048u), "r"(z) : "memory");
}

static inline void hf_a2_lf_hmx_drain_4bank(uint8_t *o) {
    const uint32_t r0 = HF_A2_LF_CVT_4B_B0_RETAIN, r1 = HF_A2_LF_CVT_4B_B1_RETAIN;
    const uint32_t r2 = HF_A2_LF_CVT_4B_B2_RETAIN, r3 = HF_A2_LF_CVT_4B_B3_CLEAR, z = 0u;
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r0) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 0u),    "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r1) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 2048u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r2) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 4096u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r3) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 6144u), "r"(z) : "memory");
}

static float    hf_a2_lf_eff_wf[HF_A2_LF_MAX_K]                          __attribute__((aligned(128)));
static float    hf_a2_lf_row_sa[HF_A2_LF_MAX_ROWS]                       __attribute__((aligned(128)));
static uint32_t hf_a2_lf_row_zp[HF_A2_LF_MAX_ROWS]                       __attribute__((aligned(128)));
static float    hf_a2_lf_rot_f32[HF_A2_LF_MAX_W][HF_A2_LF_MAX_K]         __attribute__((aligned(128)));
static uint8_t  hf_a2_lf_u8_rg[HF_A2_LF_MAX_W][4u][HF_A2_LF_MAX_K]       __attribute__((aligned(128)));

static float    hf_a2_lf_row_sq[HF_A2_LF_VC_DEPTH][HF_A2_LF_MAX_ROWS]    __attribute__((aligned(128)));
static float    hf_a2_lf_mm_min[HF_A2_LF_VC_DEPTH][HF_A2_LF_MAX_ROWS]    __attribute__((aligned(128)));
static float    hf_a2_lf_mm_max[HF_A2_LF_VC_DEPTH][HF_A2_LF_MAX_ROWS]    __attribute__((aligned(128)));

static float    hf_a2_lf_fb_sc_sh[2u][HF_A2_LF_MAX_N]                    __attribute__((aligned(128)));
static float    hf_a2_lf_fb_ws_sc[2u][HF_A2_LF_MAX_N]                    __attribute__((aligned(128)));
static int32_t  hf_a2_lf_fb_wsum[2u][HF_A2_LF_MAX_N]                     __attribute__((aligned(128)));

static uint16_t hf_a2_lf_hot_a_f16[HF_A2_LF_MAX_ROWS][HF_A2_LF_MAX_KHOT] __attribute__((aligned(128)));
static float    hf_a2_lf_hot_row_sc[HF_A2_LF_MAX_ROWS]                   __attribute__((aligned(128)));

typedef enum {
    HF_A2_LF_TOPO_QKV_90 = 0u,
    HF_A2_LF_TOPO_OUT_91 = 1u,
    HF_A2_LF_TOPO_FFN_92 = 2u,
    HF_A2_LF_TOPO_W2_93  = 3u,
    HF_A2_LF_TOPO_OP23   = 4u,
    HF_A2_LF_TOPO_OP20   = 5u
} hf_a2_lf_topo_t;

typedef struct {
    uint8_t       *dst_i8;
    const uint8_t *src_nib;
    const uint8_t *src_sf;
    uint32_t       n_tiles;
} hf_a2_lf_dec_seg_t;

typedef struct {
    uint32_t           ch;
    uint32_t           n0;
    uint32_t           bn_cur;
    uint32_t           n_segs;
    bool               need_fallback_bake;
    uint8_t            pad[3];
    hf_a2_lf_dec_seg_t segs[HF_A2_LF_MAX_DEC_SEGS];
    atomic_uint        state;
    atomic_uint        segs_done;
    atomic_uint        bake_state;
    atomic_uint        bake_done;
} hf_a2_lf_dec_job_t;

typedef struct __attribute__((aligned(64))) {
    uint32_t    tile0;
    uint32_t    cnt;
    uint32_t    total_units;
    uint32_t    n0;
    uint32_t    bn_cur;
    uint32_t    rb;
    uint8_t     is_4b;
    uint8_t     pad[3];
    atomic_uint state    __attribute__((aligned(64)));
    atomic_uint rgs_done __attribute__((aligned(64)));
} hf_a2_lf_vc_job_t;

typedef struct {
    uint32_t    tile0;
    uint32_t    n_tiles;
    uint32_t    slot_base;
    uint32_t    total_rgs;
    atomic_uint state;
    atomic_uint rgs_done;
    atomic_uint tile_rgs_done[HF_A2_LF_MAX_SLOTS];
} hf_a2_lf_va_job_t;

typedef struct {
    hf_env_t           *env;
    const hf_op_desc_t *op;
    hf_a2_lf_topo_t     topo;
    uint32_t M, N, K, mt, nt, kt, nw, weight_fmt, sf_b_tile;
    uint32_t k_splits, ks_cur, k_off, k_sub, kt_sub;
    uint32_t slots, va_half, bn, vc_m, n_chunks, n_waves, total_seqs;
    uint32_t run_tile0, run_mt;
    bool     is_2lvl, is_dualplane, is_protob, is_protob_hot64;
    bool     use_h32, use_swap, use_2bank, va_pp;
    bool     do_op70, a_is_f32, a_is_bf16, a_is_bf16_rot;
    bool     x_is_f32, x_is_bf16, gate_only, out_bf16_rot, c_is_f16, c_is_bf16;
    bool     use_vy_vtcm, use_hw_dma, force_coop;
    float    op70_eps, post_eps, q_mul, qk_eps;
    uint32_t n_heads, qkv_stride, qkv_roff;
    const float   *eff_wf, *col_scale[2], *post_eff_w, *inv_fold_w2;
    const float   *qn_w, *kn_w, *pe_cs, *a_row_minmax;
    float         *out_row_minmax;
    const uint8_t *w_src[2];
    uint16_t      *k_out_f16, *v_out_f16, *y_stage_f16;

    hf_a2_prebaked_vh_view_t vh_view[2];
    bool           use_prebaked_vh[2];
    const uint8_t *cur_vh_ddr[2];
    const float   *cur_sc_sh[2];
    const float   *cur_ws_sc[2];
    const int32_t *cur_wsum[2];

    uint32_t        k_hot;
    bool            protob_zero_base;
    const uint16_t *hot_k_idx;
    const float    *hot_col_scale;
    const uint16_t *hot_w_hf;
    float          *hot_act_ext_f32;

    uint8_t  lut_hvx[128]      __attribute__((aligned(128)));
    uint8_t  scalelut_hvx[128] __attribute__((aligned(128)));

    uint8_t *vs0, *vs1, *vs2, *vs3;
    uint8_t *va, *vy;
    uint8_t *vb[2u][2u];
    uint8_t *vsf[2u][2u];
    uint8_t *vh[2u][2u];
    uint8_t *vc[HF_A2_LF_VC_DEPTH][2u];
    size_t   va_slot_b, vy_slot_b, vb_one_b, vsf_one_b, vh_one_b, vc_one_b, vtcm_used;

    atomic_uint        dma_ready_ch      __attribute__((aligned(64)));
    atomic_uint        wb_ready[2]       __attribute__((aligned(64)));
    atomic_uint        hmx_done_seq      __attribute__((aligned(64)));
    atomic_uint        hmx_wave_done     __attribute__((aligned(64)));
    atomic_uint        hmx_all_done      __attribute__((aligned(64)));
    atomic_uint        va_tile_ready[2][HF_A2_LF_MAX_SLOTS];
    atomic_uint        tile_exact32[HF_A2_LF_MAX_TILES];
    atomic_uint        tile_ch_done[HF_A2_LF_MAX_TILES];
    atomic_uint        tile_fin_state[HF_A2_LF_MAX_TILES];
    atomic_uint        tile_fin_done[HF_A2_LF_MAX_TILES];
    atomic_uint        vy_slot_allowed_tile[HF_A2_LF_MAX_SLOTS];
    atomic_uint        fin_ready_cnt     __attribute__((aligned(64)));
    atomic_uint        fin_done_cnt      __attribute__((aligned(64)));
    hf_a2_lf_dec_job_t dec_job[2];
    hf_a2_lf_vc_job_t  vc_ring[HF_A2_LF_VC_DEPTH];
    hf_a2_lf_va_job_t  va_job[2];

    uint32_t cur_w_base, cur_w_end, cur_ch, cur_bn, cur_b_buf, cur_rb, cur_tile;
    bool     cur_is_4b;
    uint8_t  slot_lut[HF_A2_LF_MAX_TILES];
    uint64_t weight_ddr_bytes;
    uint64_t sim_pack_cy, sim_dma_cy, sim_dec_cy, sim_bake_cy, sim_hmx_cy, sim_epi_cy;
} hf_a2_lf_ctx_t;

static hf_a2_lf_ctx_t hf_a2_lf_gctx __attribute__((aligned(128)));

static inline uint32_t hf_a2_lf_dualplane_tile_grp(const hf_a2_lf_ctx_t *c) {
    if (c->weight_fmt == HF_FMT_HWDEC_FREE128_G32) {
        return ((c->kt_sub & 7u) == 0u) ? 8u : 4u;
    }
    return 4u;
}

static inline uint32_t hf_a2_lf_calc_sub_per_col(uint32_t bn_cur, uint32_t u_sub,
                                                 uint32_t nw, uint32_t n_hvx) {
    const uint32_t cols = nw * bn_cur;
    if (cols == 0u || u_sub == 0u) return 1u;
    if (cols >= n_hvx) return 1u;
    uint32_t target = (n_hvx <= 6u) ? 6u : 8u;
    uint32_t sub = hf_a2_lf_udiv32(target + cols - 1u, cols);
    if (sub < 1u) sub = 1u;
    if (sub > 8u) sub = 8u;
    if (sub > u_sub) sub = u_sub;
    while (sub > 1u && (cols * sub) > HF_A2_LF_MAX_DEC_SEGS) --sub;
    return sub;
}

static void hf_a2_lf_dma_kick_chunk(
    hf_a2_lf_ctx_t *c, uint32_t ch, uint32_t b_buf,
    uint32_t *dma_cnt, bool async_hw,
    hf_a2_lf_dec_seg_t *dec_segs, uint32_t *out_n_dec
) {
    const uint32_t n0     = ch * c->bn;
    const uint32_t bn_cur = HF_A2_LF_MIN(c->bn, c->nt - n0);
    const uint32_t kt_off = c->k_off >> 5;
    uint32_t n_dec = 0u;

    if (c->use_hw_dma) hf_a2_lf_hw_dma_begin(dma_cnt);

    if (c->is_dualplane) {
        const uint32_t tgrp    = hf_a2_lf_dualplane_tile_grp(c);
        const uint32_t g_sh    = (tgrp == 8u) ? 3u : 2u;
        const uint32_t u_sub   = c->kt_sub >> g_sh;
        const uint32_t sub_c   = hf_a2_lf_calc_sub_per_col(bn_cur, u_sub, c->nw, c->env->n_hvx);
        const size_t   col_v   = (size_t)c->kt_sub * 1024u;
        const size_t   col_sfv = (size_t)c->kt_sub * (size_t)c->sf_b_tile;
        const size_t   col_nd  = (size_t)c->kt * 512u;
        const size_t   col_sfd = (size_t)c->kt * (size_t)c->sf_b_tile;
        const size_t   sf_off  = (size_t)c->nt * col_nd;

        c->weight_ddr_bytes += (uint64_t)bn_cur * (uint64_t)c->kt_sub
                             * (uint64_t)(512u + c->sf_b_tile) * (uint64_t)c->nw;

        for (uint32_t m = 0u; m < c->nw; ++m) {
            const uint8_t *w_base  = c->w_src[m];
            const uint8_t *sf_base = w_base + sf_off;
            uint8_t       *v_dst   = c->vb[b_buf][m];
            uint8_t       *sf_dst0 = c->vsf[b_buf][m];
            for (uint32_t j = 0u; j < bn_cur; ++j) {
                const uint8_t *snib_col = w_base  + (size_t)(n0 + j) * col_nd  + (size_t)kt_off * 512u;
                const uint8_t *ssf_col  = sf_base + (size_t)(n0 + j) * col_sfd + (size_t)kt_off * c->sf_b_tile;
                uint8_t       *dst_col  = v_dst   + (size_t)j * col_v;
                uint8_t       *dsf_col  = sf_dst0 + (size_t)j * col_sfv;

                if (c->sf_b_tile > 0u) {
                    if (c->use_hw_dma) hf_a2_lf_hw_dma_push(dma_cnt, dsf_col, ssf_col, col_sfv, 1u);
                    else               memcpy(dsf_col, ssf_col, col_sfv);
                }

                for (uint32_t s = 0u; s < sub_c; ++s) {
                    const uint32_t u0   = hf_a2_lf_div_nth(u_sub * s, sub_c);
                    const uint32_t u1   = hf_a2_lf_div_nth(u_sub * (s + 1u), sub_c);
                    const uint32_t cnt  = u1 - u0;
                    if (cnt == 0u) continue;
                    const uint32_t t0   = u0 << g_sh;
                    const uint32_t nt_s = cnt << g_sh;
                    uint8_t       *seg_dst = dst_col + (size_t)t0 * 1024u;
                    uint8_t       *seg_nib = seg_dst + (size_t)nt_s * 512u;
                    const uint8_t *src_nib = snib_col + (size_t)t0 * 512u;
                    const size_t   bnib    = (size_t)nt_s * 512u;
                    if (c->use_hw_dma) hf_a2_lf_hw_dma_push(dma_cnt, seg_nib, src_nib, bnib, 1u);
                    else               memcpy(seg_nib, src_nib, bnib);
                    dec_segs[n_dec].dst_i8  = seg_dst;
                    dec_segs[n_dec].src_nib = seg_nib;
                    dec_segs[n_dec].src_sf  = dsf_col + (size_t)t0 * c->sf_b_tile;
                    dec_segs[n_dec].n_tiles = nt_s;
                    n_dec++;
                }
            }
        }
    } else {
        const uint32_t u_full   = c->is_2lvl ? (c->kt >> 2) : c->kt;
        const uint32_t u_off    = c->is_2lvl ? (c->k_off >> 7) : (c->k_off >> 5);
        const uint32_t u_sub    = c->is_2lvl ? (c->kt_sub >> 2) : c->kt_sub;
        const size_t   u_ddr    = c->is_2lvl ? (size_t)HF_NF4_2L_GROUP4_BYTES : (size_t)HF_NF4_1L_TILE_BYTES;
        const size_t   u_vtcm   = c->is_2lvl ? (size_t)HF_NF4_2L_GROUP4_HMX_BYTES : 1024u;
        const size_t   u_in_off = u_vtcm - u_ddr;
        const uint32_t sub_c    = hf_a2_lf_calc_sub_per_col(bn_cur, u_sub, c->nw, c->env->n_hvx);
        const size_t   col_v    = (size_t)u_sub * u_vtcm;
        const size_t   col_d    = (size_t)u_full * u_ddr;

        c->weight_ddr_bytes += (uint64_t)bn_cur * (uint64_t)u_sub * (uint64_t)u_ddr * (uint64_t)c->nw;

        for (uint32_t m = 0u; m < c->nw; ++m) {
            const uint8_t *w_base = c->w_src[m];
            uint8_t       *v_dst  = c->vb[b_buf][m];
            for (uint32_t j = 0u; j < bn_cur; ++j) {
                const uint8_t *src_col = w_base + (size_t)(n0 + j) * col_d + (size_t)u_off * u_ddr;
                uint8_t       *dst_col = v_dst  + (size_t)j * col_v;
                for (uint32_t s = 0u; s < sub_c; ++s) {
                    const uint32_t u0  = hf_a2_lf_div_nth(u_sub * s, sub_c);
                    const uint32_t u1  = hf_a2_lf_div_nth(u_sub * (s + 1u), sub_c);
                    const uint32_t cnt = u1 - u0;
                    if (cnt == 0u) continue;
                    uint8_t       *seg_dst = dst_col + (size_t)u0 * u_vtcm;
                    uint8_t       *seg_in  = seg_dst + (size_t)cnt * u_in_off;
                    const uint8_t *src_p   = src_col + (size_t)u0 * u_ddr;
                    const size_t   nb      = (size_t)cnt * u_ddr;
                    if (c->use_hw_dma) hf_a2_lf_hw_dma_push(dma_cnt, seg_in, src_p, nb, 1u);
                    else               memcpy(seg_in, src_p, nb);
                    dec_segs[n_dec].dst_i8  = seg_dst;
                    dec_segs[n_dec].src_nib = seg_in;
                    dec_segs[n_dec].src_sf  = NULL;
                    dec_segs[n_dec].n_tiles = c->is_2lvl ? (cnt << 2) : cnt;
                    n_dec++;
                }
            }
        }
    }

    if (c->use_2bank) {
        for (uint32_t m = 0u; m < c->nw; ++m) {
            if (c->use_prebaked_vh[m] && c->cur_vh_ddr[m] != NULL) {
                const uint8_t *vh_src = c->cur_vh_ddr[m] + ((size_t)n0 << 9);
                const size_t   vh_nb  = (size_t)bn_cur << 9;
                if (c->use_hw_dma) hf_a2_lf_hw_dma_push(dma_cnt, c->vh[b_buf][m], vh_src, vh_nb, 1u);
                else               memcpy(c->vh[b_buf][m], vh_src, vh_nb);
            }
        }
    }

    if (c->use_hw_dma) {
        hf_a2_lf_hw_dma_commit(dma_cnt);
        if (!async_hw) hf_a2_lf_hw_dma_wait(dma_cnt);
    }
    *out_n_dec = n_dec;
}

static __attribute__((noinline)) void hf_a2_lf_pack_one_rg(
    hf_a2_lf_ctx_t *c, uint32_t ith, uint32_t slot_idx, uint32_t tile, uint32_t rg
) {
    const uint32_t K       = c->K;
    const uint32_t k_off   = c->k_off;
    const uint32_t k_sub   = c->k_sub;
    const uint32_t kt_sub  = c->kt_sub;
    const uint32_t row0    = (tile << 6) + (rg << 2);
    const float    inv_K   = hf_a2_lf_rcp_pos_f32((float)K);
    const bool     do_npb2 = c->is_protob && (c->ks_cur == 0u) && (c->k_hot > 0u);
    const bool     zero_h  = c->is_protob && c->protob_zero_base && (c->k_hot > 0u);
    const bool     do_ext_hot = c->is_protob_hot64 && (c->ks_cur == 0u) && (c->k_hot > 0u) && (c->hot_act_ext_f32 != NULL);
    const bool     a_al    = (((uintptr_t)c->op->va_a & 127u) == 0u);
    const bool     wf_al   = (c->eff_wf != NULL) && (((uintptr_t)c->eff_wf & 127u) == 0u);
    const bool     fuse_mm = (!do_npb2) && (!zero_h);
    const HVX_Vector v_pinf = hf_a2_lf_vsplat_f32(1e30f);
    const HVX_Vector v_ninf = hf_a2_lf_vsplat_f32(-1e30f);
    float *rf = hf_a2_lf_rot_f32[ith];
    bool tile_hi_dyn = false;

    if (c->a_is_bf16_rot && !do_npb2 && !zero_h && c->a_row_minmax != NULL && c->k_splits == 1u) {
        HVX_Vector v_inv[4], v_zpp[4];
        bool r_valid[4];
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r = row0 + q;
            r_valid[q] = (r < c->M);
            if (!r_valid[q]) {
                v_inv[q] = Q6_V_vzero();
                v_zpp[q] = Q6_V_vzero();
                continue;
            }
            float xmin = c->a_row_minmax[2u * r + 0u];
            float xmax = c->a_row_minmax[2u * r + 1u];
            if (xmin > 0.0f) xmin = 0.0f;
            if (xmax < 0.0f) xmax = 0.0f;
            float rng = xmax - xmin;
            if (rng < 1e-8f) rng = 1e-8f;
            const float inv = 255.0f * hf_a2_lf_rcp_pos_f32(rng);
            int32_t zp = (int32_t)(-xmin * inv + 0.5f);
            if (zp < 0) zp = 0;
            if (zp > 255) zp = 255;
            if (c->use_2bank && (rng > 40000.0f || (k_sub >= 1024u && (zp < 20 || zp > 235)))) {
                tile_hi_dyn = true;
            }
            hf_a2_lf_row_sa[r] = rng * (1.0f / 255.0f);
            hf_a2_lf_row_zp[r] = (uint32_t)zp;
            v_inv[q] = hf_a2_lf_vsplat_f32(inv);
            v_zpp[q] = hf_a2_lf_vsplat_f32((float)zp + 0.5f);
            if (do_ext_hot) {
                const float *ha = c->hot_act_ext_f32 + (size_t)r * c->k_hot;
                float hmax = 0.0f;
                for (uint32_t j = 0u; j < c->k_hot; ++j) {
                    const float av = fabsf(ha[j]);
                    if (av > hmax) hmax = av;
                }
                const float hsc  = hf_a2_lf_pow2_hot_scale(hmax);
                const float hinv = hf_a2_lf_rcp_pos_f32(hsc);
                hf_a2_lf_hot_row_sc[r] = hsc;
                for (uint32_t j = 0u; j < c->k_hot; ++j) {
                    hf_a2_lf_hot_a_f16[r][j] = hf_a2_lf_f32_to_f16_scalar(ha[j] * hinv);
                }
            }
        }
        if (tile_hi_dyn && tile < HF_A2_LF_MAX_TILES) {
            atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
        }
        const uint16_t *xr0 = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)(row0 + 0u) * K;
        const uint16_t *xr1 = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)(row0 + 1u) * K;
        const uint16_t *xr2 = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)(row0 + 2u) * K;
        const uint16_t *xr3 = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)(row0 + 3u) * K;
        const HVX_Vector vz = Q6_V_vzero();
        uint8_t *t_dst = c->va + (size_t)slot_idx * c->va_slot_b;
        for (uint32_t kt0 = 0u; kt0 < kt_sub; kt0 += 4u) {
            const uint32_t k = kt0 << 5;
            HVX_Vector u0 = vz, u1 = vz, u2 = vz, u3 = vz;
            if (r_valid[0]) {
                if (k + 256u < k_sub) hf_a2_lf_l2fetch_1d(xr0 + k + 256u, 256u);
                const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr0 + k +  0u) : hf_a2_lf_load_u(xr0 + k +  0u);
                const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr0 + k + 64u) : hf_a2_lf_load_u(xr0 + k + 64u);
                HVX_VectorPair p01 = hf_a2_lf_seq_bf16_to_f32pair(a0);
                HVX_VectorPair p23 = hf_a2_lf_seq_bf16_to_f32pair(a1);
                u0 = hf_a2_lf_quant_4vec_f32_to_u8(Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23), v_inv[0], v_zpp[0]);
            }
            if (r_valid[1]) {
                if (k + 256u < k_sub) hf_a2_lf_l2fetch_1d(xr1 + k + 256u, 256u);
                const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr1 + k +  0u) : hf_a2_lf_load_u(xr1 + k +  0u);
                const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr1 + k + 64u) : hf_a2_lf_load_u(xr1 + k + 64u);
                HVX_VectorPair p01 = hf_a2_lf_seq_bf16_to_f32pair(a0);
                HVX_VectorPair p23 = hf_a2_lf_seq_bf16_to_f32pair(a1);
                u1 = hf_a2_lf_quant_4vec_f32_to_u8(Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23), v_inv[1], v_zpp[1]);
            }
            if (r_valid[2]) {
                if (k + 256u < k_sub) hf_a2_lf_l2fetch_1d(xr2 + k + 256u, 256u);
                const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr2 + k +  0u) : hf_a2_lf_load_u(xr2 + k +  0u);
                const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr2 + k + 64u) : hf_a2_lf_load_u(xr2 + k + 64u);
                HVX_VectorPair p01 = hf_a2_lf_seq_bf16_to_f32pair(a0);
                HVX_VectorPair p23 = hf_a2_lf_seq_bf16_to_f32pair(a1);
                u2 = hf_a2_lf_quant_4vec_f32_to_u8(Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23), v_inv[2], v_zpp[2]);
            }
            if (r_valid[3]) {
                if (k + 256u < k_sub) hf_a2_lf_l2fetch_1d(xr3 + k + 256u, 256u);
                const HVX_Vector a0 = a_al ? *(const HVX_Vector *)(xr3 + k +  0u) : hf_a2_lf_load_u(xr3 + k +  0u);
                const HVX_Vector a1 = a_al ? *(const HVX_Vector *)(xr3 + k + 64u) : hf_a2_lf_load_u(xr3 + k + 64u);
                HVX_VectorPair p01 = hf_a2_lf_seq_bf16_to_f32pair(a0);
                HVX_VectorPair p23 = hf_a2_lf_seq_bf16_to_f32pair(a1);
                u3 = hf_a2_lf_quant_4vec_f32_to_u8(Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23), v_inv[3], v_zpp[3]);
            }
            hf_a2_lf_pack_4rows_u8_k128(t_dst + ((size_t)kt0 << 11), rg, u0, u1, u2, u3);
        }
        return;
    }

    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = row0 + q;
        uint8_t *u8_r = hf_a2_lf_u8_rg[ith][q];
        if (r >= c->M) {
            const HVX_Vector vz = Q6_V_vzero();
            for (uint32_t k = 0u; k < k_sub; k += 128u) *(HVX_Vector *)(u8_r + k) = vz;
            continue;
        }

        if (do_ext_hot) {
            const float *ha = c->hot_act_ext_f32 + (size_t)r * c->k_hot;
            float hmax = 0.0f;
            for (uint32_t j = 0u; j < c->k_hot; ++j) {
                const float av = fabsf(ha[j]);
                if (av > hmax) hmax = av;
            }
            const float hsc  = hf_a2_lf_pow2_hot_scale(hmax);
            const float hinv = hf_a2_lf_rcp_pos_f32(hsc);
            hf_a2_lf_hot_row_sc[r] = hsc;
            for (uint32_t j = 0u; j < c->k_hot; ++j) {
                hf_a2_lf_hot_a_f16[r][j] = hf_a2_lf_f32_to_f16_scalar(ha[j] * hinv);
            }
        }

        if (c->a_is_bf16_rot && !do_npb2 && !zero_h && c->a_row_minmax != NULL && c->k_splits == 1u) {
            float xmin = c->a_row_minmax[2u * r + 0u];
            float xmax = c->a_row_minmax[2u * r + 1u];
            if (xmin > 0.0f) xmin = 0.0f;
            if (xmax < 0.0f) xmax = 0.0f;
            float rng = xmax - xmin;
            if (rng < 1e-8f) rng = 1e-8f;
            const float inv = 255.0f * hf_a2_lf_rcp_pos_f32(rng);
            int32_t zp = (int32_t)(-xmin * inv + 0.5f);
            if (zp < 0) zp = 0;
            if (zp > 255) zp = 255;
            if (c->use_2bank && (rng > 40000.0f || (k_sub >= 1024u && (zp < 20 || zp > 235)))) {
                tile_hi_dyn = true;
            }
            hf_a2_lf_row_sa[r] = rng * (1.0f / 255.0f);
            hf_a2_lf_row_zp[r] = (uint32_t)zp;
            const HVX_Vector v_inv = hf_a2_lf_vsplat_f32(inv);
            const HVX_Vector v_zpp = hf_a2_lf_vsplat_f32((float)zp + 0.5f);
            const uint16_t *xr_row = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)r * K;
            for (uint32_t k = 0u; k < k_sub; k += 128u) {
                if (k + 256u < k_sub) hf_a2_lf_l2fetch_1d(xr_row + k + 256u, 256u);
                const HVX_Vector v0 = a_al ? *(const HVX_Vector *)(xr_row + k +  0u) : hf_a2_lf_load_u(xr_row + k +  0u);
                const HVX_Vector v1 = a_al ? *(const HVX_Vector *)(xr_row + k + 64u) : hf_a2_lf_load_u(xr_row + k + 64u);
                HVX_VectorPair p01 = hf_a2_lf_seq_bf16_to_f32pair(v0);
                HVX_VectorPair p23 = hf_a2_lf_seq_bf16_to_f32pair(v1);
                *(HVX_Vector *)(u8_r + k) = hf_a2_lf_quant_4vec_f32_to_u8(
                    Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23), v_inv, v_zpp);
            }
            continue;
        }

        float inv_rms = 1.0f;
        if (c->do_op70) {
            HVX_Vector vsq = Q6_V_vzero();
            for (uint32_t k = 0u; k < K; k += 128u) {
                HVX_Vector x0, x1, x2, x3;
                if (c->a_is_f32) {
                    const float *xr = (const float *)(uintptr_t)c->op->va_a + (size_t)r * K + k;
                    if (a_al) {
                        x0 = *(const HVX_Vector *)(xr +  0u); x1 = *(const HVX_Vector *)(xr + 32u);
                        x2 = *(const HVX_Vector *)(xr + 64u); x3 = *(const HVX_Vector *)(xr + 96u);
                    } else {
                        x0 = hf_a2_lf_load_u(xr +  0u); x1 = hf_a2_lf_load_u(xr + 32u);
                        x2 = hf_a2_lf_load_u(xr + 64u); x3 = hf_a2_lf_load_u(xr + 96u);
                    }
                } else if (c->a_is_bf16) {
                    const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)r * K + k;
                    const HVX_Vector v0 = a_al ? *(const HVX_Vector *)(xr +  0u) : hf_a2_lf_load_u(xr +  0u);
                    const HVX_Vector v1 = a_al ? *(const HVX_Vector *)(xr + 64u) : hf_a2_lf_load_u(xr + 64u);
                    HVX_VectorPair p01 = hf_a2_lf_seq_bf16_to_f32pair(v0);
                    HVX_VectorPair p23 = hf_a2_lf_seq_bf16_to_f32pair(v1);
                    x0 = Q6_V_lo_W(p01); x1 = Q6_V_hi_W(p01);
                    x2 = Q6_V_lo_W(p23); x3 = Q6_V_hi_W(p23);
                } else {
                    const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)r * K + k;
                    const HVX_Vector v0 = a_al ? *(const HVX_Vector *)(xr +  0u) : hf_a2_lf_load_u(xr +  0u);
                    const HVX_Vector v1 = a_al ? *(const HVX_Vector *)(xr + 64u) : hf_a2_lf_load_u(xr + 64u);
                    HVX_VectorPair p01 = hf_a2_lf_seq_f16_to_f32pair(v0);
                    HVX_VectorPair p23 = hf_a2_lf_seq_f16_to_f32pair(v1);
                    x0 = Q6_V_lo_W(p01); x1 = Q6_V_hi_W(p01);
                    x2 = Q6_V_lo_W(p23); x3 = Q6_V_hi_W(p23);
                }
                vsq = Q6_Vsf_vadd_VsfVsf(vsq, Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, x0), Q6_Vsf_vmpy_VsfVsf(x1, x1)),
                    Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, x2), Q6_Vsf_vmpy_VsfVsf(x3, x3))));
            }
            inv_rms = hf_a2_lf_rsqrtf_exact(hf_a2_lf_hsum_f32(vsq) * inv_K + c->op70_eps);
        }

        const HVX_Vector v_ir = hf_a2_lf_vsplat_f32(inv_rms);
        const uint32_t k_load0 = do_npb2 ? 0u : k_off;
        const uint32_t k_load1 = do_npb2 ? K  : (k_off + k_sub);
        HVX_Vector vn = v_pinf, vx = v_ninf;
        for (uint32_t k = k_load0; k < k_load1; k += 128u) {
            HVX_Vector x0, x1, x2, x3;
            if (c->a_is_bf16_rot || c->a_is_bf16) {
                const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)r * K + k;
                if (k + 256u < k_load1) hf_a2_lf_l2fetch_1d(xr + 256u, 256u);
                const HVX_Vector v0 = a_al ? *(const HVX_Vector *)(xr +  0u) : hf_a2_lf_load_u(xr +  0u);
                const HVX_Vector v1 = a_al ? *(const HVX_Vector *)(xr + 64u) : hf_a2_lf_load_u(xr + 64u);
                HVX_VectorPair p01 = hf_a2_lf_seq_bf16_to_f32pair(v0);
                HVX_VectorPair p23 = hf_a2_lf_seq_bf16_to_f32pair(v1);
                x0 = Q6_V_lo_W(p01); x1 = Q6_V_hi_W(p01);
                x2 = Q6_V_lo_W(p23); x3 = Q6_V_hi_W(p23);
            } else if (c->a_is_f32) {
                const float *xr = (const float *)(uintptr_t)c->op->va_a + (size_t)r * K + k;
                if (k + 256u < k_load1) hf_a2_lf_l2fetch_1d(xr + 256u, 512u);
                if (a_al) {
                    x0 = *(const HVX_Vector *)(xr +  0u); x1 = *(const HVX_Vector *)(xr + 32u);
                    x2 = *(const HVX_Vector *)(xr + 64u); x3 = *(const HVX_Vector *)(xr + 96u);
                } else {
                    x0 = hf_a2_lf_load_u(xr +  0u); x1 = hf_a2_lf_load_u(xr + 32u);
                    x2 = hf_a2_lf_load_u(xr + 64u); x3 = hf_a2_lf_load_u(xr + 96u);
                }
            } else {
                const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_a + (size_t)r * K + k;
                if (k + 256u < k_load1) hf_a2_lf_l2fetch_1d(xr + 256u, 256u);
                const HVX_Vector v0 = a_al ? *(const HVX_Vector *)(xr +  0u) : hf_a2_lf_load_u(xr +  0u);
                const HVX_Vector v1 = a_al ? *(const HVX_Vector *)(xr + 64u) : hf_a2_lf_load_u(xr + 64u);
                HVX_VectorPair p01 = hf_a2_lf_seq_f16_to_f32pair(v0);
                HVX_VectorPair p23 = hf_a2_lf_seq_f16_to_f32pair(v1);
                x0 = Q6_V_lo_W(p01); x1 = Q6_V_hi_W(p01);
                x2 = Q6_V_lo_W(p23); x3 = Q6_V_hi_W(p23);
            }
            if (c->do_op70) {
                x0 = Q6_Vsf_vmpy_VsfVsf(x0, v_ir); x1 = Q6_Vsf_vmpy_VsfVsf(x1, v_ir);
                x2 = Q6_Vsf_vmpy_VsfVsf(x2, v_ir); x3 = Q6_Vsf_vmpy_VsfVsf(x3, v_ir);
            }
            if (c->eff_wf && !c->a_is_bf16_rot) {
                if (wf_al) {
                    x0 = Q6_Vsf_vmpy_VsfVsf(x0, *(const HVX_Vector *)(c->eff_wf + k +  0u));
                    x1 = Q6_Vsf_vmpy_VsfVsf(x1, *(const HVX_Vector *)(c->eff_wf + k + 32u));
                    x2 = Q6_Vsf_vmpy_VsfVsf(x2, *(const HVX_Vector *)(c->eff_wf + k + 64u));
                    x3 = Q6_Vsf_vmpy_VsfVsf(x3, *(const HVX_Vector *)(c->eff_wf + k + 96u));
                } else {
                    x0 = Q6_Vsf_vmpy_VsfVsf(x0, hf_a2_lf_load_u(c->eff_wf + k +  0u));
                    x1 = Q6_Vsf_vmpy_VsfVsf(x1, hf_a2_lf_load_u(c->eff_wf + k + 32u));
                    x2 = Q6_Vsf_vmpy_VsfVsf(x2, hf_a2_lf_load_u(c->eff_wf + k + 64u));
                    x3 = Q6_Vsf_vmpy_VsfVsf(x3, hf_a2_lf_load_u(c->eff_wf + k + 96u));
                }
            }
            if (c->use_h32 && !c->a_is_bf16_rot) hf_a2_lf_fwht32_f32_x4(&x0, &x1, &x2, &x3);
            if (fuse_mm) {
                vn = Q6_Vsf_vmin_VsfVsf(vn, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(x0, x1), Q6_Vsf_vmin_VsfVsf(x2, x3)));
                vx = Q6_Vsf_vmax_VsfVsf(vx, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, x1), Q6_Vsf_vmax_VsfVsf(x2, x3)));
            }
            *(HVX_Vector *)(rf + k +  0u) = x0; *(HVX_Vector *)(rf + k + 32u) = x1;
            *(HVX_Vector *)(rf + k + 64u) = x2; *(HVX_Vector *)(rf + k + 96u) = x3;
        }
        if (do_npb2) {
            float hmax = 0.0f;
            for (uint32_t j = 0u; j < c->k_hot; ++j) {
                const float av = fabsf(rf[c->hot_k_idx[j]]);
                if (av > hmax) hmax = av;
            }
            const float hsc  = hf_a2_lf_pow2_hot_scale(hmax);
            const float hinv = hf_a2_lf_rcp_pos_f32(hsc);
            hf_a2_lf_hot_row_sc[r] = hsc;
            for (uint32_t j = 0u; j < c->k_hot; ++j) {
                hf_a2_lf_hot_a_f16[r][j] = hf_a2_lf_f32_to_f16_scalar(rf[c->hot_k_idx[j]] * hinv);
            }
        }
        if (zero_h) {
            for (uint32_t j = 0u; j < c->k_hot; ++j) {
                const uint32_t hk = c->hot_k_idx[j];
                if (hk >= k_off && hk < k_off + k_sub) rf[hk] = 0.0f;
            }
        }
        if (!fuse_mm) {
            for (uint32_t k = k_off; k < k_off + k_sub; k += 128u) {
                HVX_Vector x0 = *(const HVX_Vector *)(rf + k +  0u);
                HVX_Vector x1 = *(const HVX_Vector *)(rf + k + 32u);
                HVX_Vector x2 = *(const HVX_Vector *)(rf + k + 64u);
                HVX_Vector x3 = *(const HVX_Vector *)(rf + k + 96u);
                vn = Q6_Vsf_vmin_VsfVsf(vn, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(x0, x1), Q6_Vsf_vmin_VsfVsf(x2, x3)));
                vx = Q6_Vsf_vmax_VsfVsf(vx, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, x1), Q6_Vsf_vmax_VsfVsf(x2, x3)));
            }
        }
        float xmin = hf_a2_lf_hmin_f32(vn), xmax = hf_a2_lf_hmax_f32(vx);
        if (xmin > 0.0f) xmin = 0.0f;
        if (xmax < 0.0f) xmax = 0.0f;
        float rng = xmax - xmin;
        if (rng < 1e-8f) rng = 1e-8f;
        const float inv = 255.0f * hf_a2_lf_rcp_pos_f32(rng);
        int32_t zp = (int32_t)(-xmin * inv + 0.5f);
        if (zp < 0) zp = 0;
        if (zp > 255) zp = 255;
        if (c->use_2bank && (rng > 40000.0f || (k_sub >= 1024u && (zp < 20 || zp > 235)))) {
            tile_hi_dyn = true;
        }
        hf_a2_lf_row_sa[r] = rng * (1.0f / 255.0f);
        hf_a2_lf_row_zp[r] = (uint32_t)zp;
        const HVX_Vector v_inv = hf_a2_lf_vsplat_f32(inv);
        const HVX_Vector v_zpp = hf_a2_lf_vsplat_f32((float)zp + 0.5f);
        for (uint32_t k = 0u; k < k_sub; k += 128u) {
            const uint32_t kk = k_off + k;
            *(HVX_Vector *)(u8_r + k) = hf_a2_lf_quant_4vec_f32_to_u8(
                *(const HVX_Vector *)(rf + kk + 0u),  *(const HVX_Vector *)(rf + kk + 32u),
                *(const HVX_Vector *)(rf + kk + 64u), *(const HVX_Vector *)(rf + kk + 96u),
                v_inv, v_zpp);
        }
    }
    if (tile_hi_dyn && tile < HF_A2_LF_MAX_TILES) {
        atomic_store_explicit(&c->tile_exact32[tile], 1u, memory_order_relaxed);
    }

    uint8_t *t_dst = c->va + (size_t)slot_idx * c->va_slot_b;
    for (uint32_t kt0 = 0u; kt0 < kt_sub; kt0 += 4u) {
        const uint32_t k0 = kt0 << 5;
        hf_a2_lf_pack_4rows_u8_k128(
            t_dst + ((size_t)kt0 << 11), rg,
            *(const HVX_Vector *)(hf_a2_lf_u8_rg[ith][0] + k0),
            *(const HVX_Vector *)(hf_a2_lf_u8_rg[ith][1] + k0),
            *(const HVX_Vector *)(hf_a2_lf_u8_rg[ith][2] + k0),
            *(const HVX_Vector *)(hf_a2_lf_u8_rg[ith][3] + k0));
    }
}

static inline __attribute__((always_inline)) void hf_a2_lf_load_col_meta(
    const hf_a2_lf_ctx_t *c, uint32_t m_idx, uint32_t col0, bool is_4b,
    HVX_Vector *vsc_out, HVX_Vector *vws_out
) {
    if (!is_4b) {
        const float *ps = c->cur_sc_sh[m_idx] + col0;
        const float *pw = c->cur_ws_sc[m_idx] + col0;
        *vsc_out = (((uintptr_t)ps & 127u) == 0u) ? *(const HVX_Vector *)ps : hf_a2_lf_load_u(ps);
        *vws_out = (((uintptr_t)pw & 127u) == 0u) ? *(const HVX_Vector *)pw : hf_a2_lf_load_u(pw);
        return;
    }
    const float   *ps = c->col_scale[m_idx] + col0;
    const int32_t *pw = c->cur_wsum[m_idx]  + col0;
    *vsc_out = (((uintptr_t)ps & 127u) == 0u) ? *(const HVX_Vector *)ps : hf_a2_lf_load_u(ps);
    *vws_out = (((uintptr_t)pw & 127u) == 0u) ? *(const HVX_Vector *)pw : hf_a2_lf_load_u(pw);
}

static inline __attribute__((always_inline)) HVX_Vector hf_a2_lf_dequant_preloaded(
    HVX_Vector q_i32, HVX_Vector vsc, HVX_Vector vws,
    HVX_Vector vsa, HVX_Vector vdz_or_zp, bool is_4b
) {
    if (!is_4b) {
        const HVX_Vector qf = Q6_Vsf_equals_Vw(q_i32);
        return Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qf, Q6_Vsf_vmpy_VsfVsf(vsa, vsc)),
                                  Q6_Vsf_vmpy_VsfVsf(vdz_or_zp, vws));
    }
    const HVX_Vector vc = Q6_Vw_vsub_VwVw(q_i32, Q6_Vw_vmpyie_VwVuh(vws, vdz_or_zp));
    return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vc), Q6_Vsf_vmpy_VsfVsf(vsa, vsc));
}

static inline uint16_t *hf_a2_lf_ystage_tile_ptr(const hf_a2_lf_ctx_t *c, uint32_t tile) {
    const uint32_t sl = (uint32_t)c->slot_lut[tile];
    if (c->use_vy_vtcm) return (uint16_t *)(c->vy + (size_t)sl * c->vy_slot_b);
    return c->y_stage_f16 + (size_t)sl * 64u * (size_t)c->N;
}

static inline __attribute__((always_inline)) void hf_a2_lf_drain_qkv_impl(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step, bool is_4b
) {
    const size_t   tb      = is_4b ? 8192u : 4096u;
    const uint8_t *vc0     = c->vc[rb][0] + (size_t)tile_rel * (size_t)bn * tb;
    const uint32_t H       = c->n_heads;
    const float    inv_128 = 1.0f / 128.0f;
    const HVX_Vector v_qmul = hf_a2_lf_vsplat_f32(c->q_mul);
    uint16_t *q_out        = (uint16_t *)(uintptr_t)c->op->va_c;
    const bool pe_al       = (((uintptr_t)c->pe_cs & 127u) == 0u);

    for (uint32_t rg = rg0; rg < rg1; rg += rg_step) {
        const uint32_t rm0 = (tile << 6) + (rg << 2);
        if (rm0 >= c->M) break;
        const uint32_t nv = HF_A2_LF_MIN(4u, c->M - rm0);
        float sa_r[4];
        uint32_t dz_bits[4];
        {
            const uint32_t r0i = rm0 + 0u, r1i = (nv > 1u) ? (rm0 + 1u) : rm0;
            const uint32_t r2i = (nv > 2u) ? (rm0 + 2u) : rm0, r3i = (nv > 3u) ? (rm0 + 3u) : rm0;
            sa_r[0] = hf_a2_lf_row_sa[r0i]; sa_r[1] = hf_a2_lf_row_sa[r1i];
            sa_r[2] = hf_a2_lf_row_sa[r2i]; sa_r[3] = hf_a2_lf_row_sa[r3i];
            const int32_t z0i = (int32_t)hf_a2_lf_row_zp[r0i], z1i = (int32_t)hf_a2_lf_row_zp[r1i];
            const int32_t z2i = (int32_t)hf_a2_lf_row_zp[r2i], z3i = (int32_t)hf_a2_lf_row_zp[r3i];
            dz_bits[0] = is_4b ? (uint32_t)z0i : hf_a2_lf_f32_to_u32(sa_r[0] * (float)(128 - z0i));
            dz_bits[1] = is_4b ? (uint32_t)z1i : hf_a2_lf_f32_to_u32(sa_r[1] * (float)(128 - z1i));
            dz_bits[2] = is_4b ? (uint32_t)z2i : hf_a2_lf_f32_to_u32(sa_r[2] * (float)(128 - z2i));
            dz_bits[3] = is_4b ? (uint32_t)z3i : hf_a2_lf_f32_to_u32(sa_r[3] * (float)(128 - z3i));
        }

        for (uint32_t hb = 0u; hb < (bn >> 2); ++hb) {
            const uint32_t ha = (n0 >> 2) + hb;
            uint32_t kind = 0u, h = ha;
            if (h >= H) { h -= H; kind = 1u; }
            if (h >= H) { h -= H; kind = 2u; }
            const uint32_t col0 = (n0 + hb * 4u) << 5;
            HVX_Vector r0[4], r1[4], r2[4], r3[4];
            hf_a2_lf_unpack_vc_rg(vc0 + (size_t)(hb * 4u + 0u) * tb, rg, is_4b, r0);
            hf_a2_lf_unpack_vc_rg(vc0 + (size_t)(hb * 4u + 1u) * tb, rg, is_4b, r1);
            hf_a2_lf_unpack_vc_rg(vc0 + (size_t)(hb * 4u + 2u) * tb, rg, is_4b, r2);
            hf_a2_lf_unpack_vc_rg(vc0 + (size_t)(hb * 4u + 3u) * tb, rg, is_4b, r3);
            HVX_Vector sc0, ws0, sc1, ws1, sc2, ws2, sc3, ws3;
            hf_a2_lf_load_col_meta(c, 0u, col0 +  0u, is_4b, &sc0, &ws0);
            hf_a2_lf_load_col_meta(c, 0u, col0 + 32u, is_4b, &sc1, &ws1);
            hf_a2_lf_load_col_meta(c, 0u, col0 + 64u, is_4b, &sc2, &ws2);
            hf_a2_lf_load_col_meta(c, 0u, col0 + 96u, is_4b, &sc3, &ws3);
            uint16_t *base_out = (kind == 0u) ? q_out : ((kind == 1u) ? c->k_out_f16 : c->v_out_f16);
            const bool out_al  = (((uintptr_t)base_out & 127u) == 0u);
            const float *nw_p  = (kind == 0u) ? c->qn_w : c->kn_w;
            const HVX_Vector nw0 = (kind < 2u) ? hf_a2_lf_load_u(nw_p +  0u) : Q6_V_vzero();
            const HVX_Vector nw1 = (kind < 2u) ? hf_a2_lf_load_u(nw_p + 32u) : Q6_V_vzero();
            const HVX_Vector nw2 = (kind < 2u) ? hf_a2_lf_load_u(nw_p + 64u) : Q6_V_vzero();
            const HVX_Vector nw3 = (kind < 2u) ? hf_a2_lf_load_u(nw_p + 96u) : Q6_V_vzero();
            for (uint32_t q = 0u; q < nv; ++q) {
                const uint32_t r     = rm0 + q;
                const HVX_Vector vsa = hf_a2_lf_vsplat_f32(sa_r[q]);
                const HVX_Vector vdz = Q6_V_vsplat_R((int32_t)dz_bits[q]);
                HVX_Vector y0 = hf_a2_lf_dequant_preloaded(r0[q], sc0, ws0, vsa, vdz, is_4b);
                HVX_Vector y1 = hf_a2_lf_dequant_preloaded(r1[q], sc1, ws1, vsa, vdz, is_4b);
                HVX_Vector y2 = hf_a2_lf_dequant_preloaded(r2[q], sc2, ws2, vsa, vdz, is_4b);
                HVX_Vector y3 = hf_a2_lf_dequant_preloaded(r3[q], sc3, ws3, vsa, vdz, is_4b);
                if (kind < 2u) {
                    const HVX_Vector vsq = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, y0), Q6_Vsf_vmpy_VsfVsf(y1, y1)),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y2, y2), Q6_Vsf_vmpy_VsfVsf(y3, y3)));
                    const HVX_Vector vir = hf_a2_lf_vsplat_f32(hf_a2_lf_rsqrtf_exact(hf_a2_lf_hsum_f32(vsq) * inv_128 + c->qk_eps));
                    y0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, vir), nw0);
                    y1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y1, vir), nw1);
                    y2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y2, vir), nw2);
                    y3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y3, vir), nw3);
                    const float *pe = c->pe_cs + (size_t)(c->qkv_roff + r) * 128u;
                    if (pe_al) {
                        hf_a2_lf_apply_rope64(&y0, &y1, *(const HVX_Vector *)(pe +  0u), *(const HVX_Vector *)(pe + 32u));
                        hf_a2_lf_apply_rope64(&y2, &y3, *(const HVX_Vector *)(pe + 64u), *(const HVX_Vector *)(pe + 96u));
                    } else {
                        hf_a2_lf_apply_rope64(&y0, &y1, hf_a2_lf_load_u(pe +  0u), hf_a2_lf_load_u(pe + 32u));
                        hf_a2_lf_apply_rope64(&y2, &y3, hf_a2_lf_load_u(pe + 64u), hf_a2_lf_load_u(pe + 96u));
                    }
                    if (kind == 0u) {
                        y0 = Q6_Vsf_vmpy_VsfVsf(y0, v_qmul); y1 = Q6_Vsf_vmpy_VsfVsf(y1, v_qmul);
                        y2 = Q6_Vsf_vmpy_VsfVsf(y2, v_qmul); y3 = Q6_Vsf_vmpy_VsfVsf(y3, v_qmul);
                    }
                }
                uint16_t *dst = base_out + ((size_t)h * c->qkv_stride + (c->qkv_roff + r)) * 128u;
                const HVX_Vector oh0 = hf_a2_lf_f32pair_to_seq_f16(y0, y1);
                const HVX_Vector oh1 = hf_a2_lf_f32pair_to_seq_f16(y2, y3);
                if (out_al) {
                    *(HVX_Vector *)(dst +  0u) = oh0;
                    *(HVX_Vector *)(dst + 64u) = oh1;
                } else {
                    hf_a2_lf_store_u(dst +  0u, oh0);
                    hf_a2_lf_store_u(dst + 64u, oh1);
                }
            }
        }
    }
}

static inline __attribute__((always_inline)) void hf_a2_lf_drain_ffn_impl(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step, bool is_4b
) {
    const size_t   tb     = is_4b ? 8192u : 4096u;
    const size_t   voff   = (size_t)tile_rel * (size_t)bn * tb;
    const uint8_t *vc0    = c->vc[rb][0] + voff;
    const uint8_t *vc1    = c->vc[rb][1] + voff;
    const bool     pb_hot = c->is_protob_hot64 && (c->hot_act_ext_f32 != NULL);
    const uint32_t hot_c0 = pb_hot ? (c->N - c->k_hot) : c->N;
    const bool     hot_al = pb_hot && (((uintptr_t)c->hot_act_ext_f32 & 127u) == 0u);
    uint16_t      *c_u16  = (uint16_t *)(uintptr_t)c->op->va_c;
    const bool     c16_al = (((uintptr_t)c_u16 & 127u) == 0u) && ((c->N & 63u) == 0u) && ((n0 & 1u) == 0u);
    const bool     c32_al = (((uintptr_t)c->op->va_c & 127u) == 0u);
    const bool     fw2_al = (c->inv_fold_w2 != NULL) && (((uintptr_t)c->inv_fold_w2 & 127u) == 0u);
    const HVX_Vector vz   = Q6_V_vzero();
    const HVX_Vector v_pinf = hf_a2_lf_vsplat_f32(1e30f);
    const HVX_Vector v_ninf = hf_a2_lf_vsplat_f32(-1e30f);

    for (uint32_t rg = rg0; rg < rg1; rg += rg_step) {
        const uint32_t rm0 = (tile << 6) + (rg << 2);
        if (rm0 >= c->M) break;
        const uint32_t nv = HF_A2_LF_MIN(4u, c->M - rm0);
        float sa_r[4];
        uint32_t dz_bits[4];
        HVX_Vector vmin[4], vmax[4];
        {
            const uint32_t r0i = rm0 + 0u, r1i = (nv > 1u) ? (rm0 + 1u) : rm0;
            const uint32_t r2i = (nv > 2u) ? (rm0 + 2u) : rm0, r3i = (nv > 3u) ? (rm0 + 3u) : rm0;
            sa_r[0] = hf_a2_lf_row_sa[r0i]; sa_r[1] = (nv > 1u) ? hf_a2_lf_row_sa[r1i] : 0.0f;
            sa_r[2] = (nv > 2u) ? hf_a2_lf_row_sa[r2i] : 0.0f; sa_r[3] = (nv > 3u) ? hf_a2_lf_row_sa[r3i] : 0.0f;
            const int32_t z0i = (int32_t)hf_a2_lf_row_zp[r0i], z1i = (int32_t)hf_a2_lf_row_zp[r1i];
            const int32_t z2i = (int32_t)hf_a2_lf_row_zp[r2i], z3i = (int32_t)hf_a2_lf_row_zp[r3i];
            dz_bits[0] = is_4b ? (uint32_t)z0i : hf_a2_lf_f32_to_u32(sa_r[0] * (float)(128 - z0i));
            dz_bits[1] = (nv > 1u) ? (is_4b ? (uint32_t)z1i : hf_a2_lf_f32_to_u32(sa_r[1] * (float)(128 - z1i))) : 0u;
            dz_bits[2] = (nv > 2u) ? (is_4b ? (uint32_t)z2i : hf_a2_lf_f32_to_u32(sa_r[2] * (float)(128 - z2i))) : 0u;
            dz_bits[3] = (nv > 3u) ? (is_4b ? (uint32_t)z3i : hf_a2_lf_f32_to_u32(sa_r[3] * (float)(128 - z3i))) : 0u;
            if (c->out_bf16_rot) {
                vmin[0] = hf_a2_lf_vsplat_f32(hf_a2_lf_mm_min[rb][r0i]);
                vmax[0] = hf_a2_lf_vsplat_f32(hf_a2_lf_mm_max[rb][r0i]);
                vmin[1] = (nv > 1u) ? hf_a2_lf_vsplat_f32(hf_a2_lf_mm_min[rb][r1i]) : v_pinf;
                vmax[1] = (nv > 1u) ? hf_a2_lf_vsplat_f32(hf_a2_lf_mm_max[rb][r1i]) : v_ninf;
                vmin[2] = (nv > 2u) ? hf_a2_lf_vsplat_f32(hf_a2_lf_mm_min[rb][r2i]) : v_pinf;
                vmax[2] = (nv > 2u) ? hf_a2_lf_vsplat_f32(hf_a2_lf_mm_max[rb][r2i]) : v_ninf;
                vmin[3] = (nv > 3u) ? hf_a2_lf_vsplat_f32(hf_a2_lf_mm_min[rb][r3i]) : v_pinf;
                vmax[3] = (nv > 3u) ? hf_a2_lf_vsplat_f32(hf_a2_lf_mm_max[rb][r3i]) : v_ninf;
            } else {
                vmin[0] = v_pinf; vmin[1] = v_pinf; vmin[2] = v_pinf; vmin[3] = v_pinf;
                vmax[0] = v_ninf; vmax[1] = v_ninf; vmax[2] = v_ninf; vmax[3] = v_ninf;
            }
        }

        for (uint32_t bj = 0u; bj < bn; bj += 2u) {
            const uint32_t col0  = (n0 + bj) << 5;
            const uint32_t col1  = col0 + 32u;
            const bool     has_b = (bj + 1u < bn);
            HVX_Vector ya[4];
            {
                HVX_Vector r1a[4], u1a[4], sc0a, ws0a;
                hf_a2_lf_unpack_vc_rg(vc0 + (size_t)bj * tb, rg, is_4b, r1a);
                hf_a2_lf_load_col_meta(c, 0u, col0, is_4b, &sc0a, &ws0a);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    if (q < nv) {
                        u1a[q] = hf_a2_lf_dequant_preloaded(
                            r1a[q], sc0a, ws0a, hf_a2_lf_vsplat_f32(sa_r[q]), Q6_V_vsplat_R((int32_t)dz_bits[q]), is_4b);
                    } else {
                        u1a[q] = vz;
                    }
                }
                hf_a2_lf_silu_f32_x4(&u1a[0], &u1a[1], &u1a[2], &u1a[3]);

                HVX_Vector r3a[4], sc1a, ws1a;
                hf_a2_lf_unpack_vc_rg(vc1 + (size_t)bj * tb, rg, is_4b, r3a);
                hf_a2_lf_load_col_meta(c, 1u, col0, is_4b, &sc1a, &ws1a);
                for (uint32_t q = 0u; q < 4u; ++q) {
                    if (q < nv) {
                        const HVX_Vector u3q = hf_a2_lf_dequant_preloaded(
                            r3a[q], sc1a, ws1a, hf_a2_lf_vsplat_f32(sa_r[q]), Q6_V_vsplat_R((int32_t)dz_bits[q]), is_4b);
                        ya[q] = Q6_Vsf_vmpy_VsfVsf(u1a[q], u3q);
                    } else {
                        ya[q] = vz;
                    }
                }
            }
            if (pb_hot && col0 >= hot_c0) {
                const uint32_t h_off = col0 - hot_c0;
                for (uint32_t q = 0u; q < nv; ++q) {
                    float *hd = c->hot_act_ext_f32 + (size_t)(rm0 + q) * c->k_hot + h_off;
                    if (hot_al) *(HVX_Vector *)hd = ya[q];
                    else        hf_a2_lf_store_u(hd, ya[q]);
                    ya[q] = vz;
                    if (c->out_bf16_rot) {
                        vmin[q] = Q6_Vsf_vmin_VsfVsf(vmin[q], vz);
                        vmax[q] = Q6_Vsf_vmax_VsfVsf(vmax[q], vz);
                    }
                }
            } else if (c->out_bf16_rot) {
                if (c->inv_fold_w2) {
                    const HVX_Vector vf0 = fw2_al ? *(const HVX_Vector *)(c->inv_fold_w2 + col0)
                                                  : hf_a2_lf_load_u(c->inv_fold_w2 + col0);
                    for (uint32_t q = 0u; q < 4u; ++q) ya[q] = Q6_Vsf_vmpy_VsfVsf(ya[q], vf0);
                }
                hf_a2_lf_fwht32_f32_x4(&ya[0], &ya[1], &ya[2], &ya[3]);
                for (uint32_t q = 0u; q < nv; ++q) {
                    vmin[q] = Q6_Vsf_vmin_VsfVsf(vmin[q], ya[q]);
                    vmax[q] = Q6_Vsf_vmax_VsfVsf(vmax[q], ya[q]);
                }
            }

            if (has_b) {
                HVX_Vector yb[4];
                {
                    HVX_Vector r1b[4], u1b[4], sc0b, ws0b;
                    hf_a2_lf_unpack_vc_rg(vc0 + (size_t)(bj + 1u) * tb, rg, is_4b, r1b);
                    hf_a2_lf_load_col_meta(c, 0u, col1, is_4b, &sc0b, &ws0b);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        if (q < nv) {
                            u1b[q] = hf_a2_lf_dequant_preloaded(
                                r1b[q], sc0b, ws0b, hf_a2_lf_vsplat_f32(sa_r[q]), Q6_V_vsplat_R((int32_t)dz_bits[q]), is_4b);
                        } else {
                            u1b[q] = vz;
                        }
                    }
                    hf_a2_lf_silu_f32_x4(&u1b[0], &u1b[1], &u1b[2], &u1b[3]);

                    HVX_Vector r3b[4], sc1b, ws1b;
                    hf_a2_lf_unpack_vc_rg(vc1 + (size_t)(bj + 1u) * tb, rg, is_4b, r3b);
                    hf_a2_lf_load_col_meta(c, 1u, col1, is_4b, &sc1b, &ws1b);
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        if (q < nv) {
                            const HVX_Vector u3q = hf_a2_lf_dequant_preloaded(
                                r3b[q], sc1b, ws1b, hf_a2_lf_vsplat_f32(sa_r[q]), Q6_V_vsplat_R((int32_t)dz_bits[q]), is_4b);
                            yb[q] = Q6_Vsf_vmpy_VsfVsf(u1b[q], u3q);
                        } else {
                            yb[q] = vz;
                        }
                    }
                }
                if (pb_hot && col1 >= hot_c0) {
                    const uint32_t h_off = col1 - hot_c0;
                    for (uint32_t q = 0u; q < nv; ++q) {
                        float *hd = c->hot_act_ext_f32 + (size_t)(rm0 + q) * c->k_hot + h_off;
                        if (hot_al) *(HVX_Vector *)hd = yb[q];
                        else        hf_a2_lf_store_u(hd, yb[q]);
                        yb[q] = vz;
                        if (c->out_bf16_rot) {
                            vmin[q] = Q6_Vsf_vmin_VsfVsf(vmin[q], vz);
                            vmax[q] = Q6_Vsf_vmax_VsfVsf(vmax[q], vz);
                        }
                    }
                } else if (c->out_bf16_rot) {
                    if (c->inv_fold_w2) {
                        const HVX_Vector vf1 = fw2_al ? *(const HVX_Vector *)(c->inv_fold_w2 + col1)
                                                      : hf_a2_lf_load_u(c->inv_fold_w2 + col1);
                        for (uint32_t q = 0u; q < 4u; ++q) yb[q] = Q6_Vsf_vmpy_VsfVsf(yb[q], vf1);
                    }
                    hf_a2_lf_fwht32_f32_x4(&yb[0], &yb[1], &yb[2], &yb[3]);
                    for (uint32_t q = 0u; q < nv; ++q) {
                        vmin[q] = Q6_Vsf_vmin_VsfVsf(vmin[q], yb[q]);
                        vmax[q] = Q6_Vsf_vmax_VsfVsf(vmax[q], yb[q]);
                    }
                }

                if (c->out_bf16_rot) {
                    for (uint32_t q = 0u; q < nv; ++q) {
                        uint16_t *dst = c_u16 + (size_t)(rm0 + q) * c->N + col0;
                        const HVX_Vector ob = hf_a2_lf_f32pair_to_seq_bf16_rne(ya[q], yb[q]);
                        if (c16_al) *(HVX_Vector *)dst = ob;
                        else        hf_a2_lf_store_u(dst, ob);
                    }
                } else if (c->c_is_f16) {
                    for (uint32_t q = 0u; q < nv; ++q) {
                        uint16_t *dst = c_u16 + (size_t)(rm0 + q) * c->N + col0;
                        const HVX_Vector oh = hf_a2_lf_f32pair_to_seq_f16(ya[q], yb[q]);
                        if (c16_al) *(HVX_Vector *)dst = oh;
                        else        hf_a2_lf_store_u(dst, oh);
                    }
                } else {
                    for (uint32_t q = 0u; q < nv; ++q) {
                        float *dst = (float *)(uintptr_t)c->op->va_c + (size_t)(rm0 + q) * c->N + col0;
                        if (c32_al) {
                            *(HVX_Vector *)(dst +  0u) = ya[q];
                            *(HVX_Vector *)(dst + 32u) = yb[q];
                        } else {
                            hf_a2_lf_store_u(dst +  0u, ya[q]);
                            hf_a2_lf_store_u(dst + 32u, yb[q]);
                        }
                    }
                }
            } else {

                if (c->out_bf16_rot) {
                    for (uint32_t q = 0u; q < nv; ++q) {
                        uint16_t *dst = c_u16 + (size_t)(rm0 + q) * c->N + col0;
                        hf_a2_lf_store64_hvx(dst, hf_a2_lf_f32pair_to_seq_bf16_rne(ya[q], vz));
                    }
                } else if (c->c_is_f16) {
                    for (uint32_t q = 0u; q < nv; ++q) {
                        uint16_t *dst = c_u16 + (size_t)(rm0 + q) * c->N + col0;
                        hf_a2_lf_store64_hvx(dst, hf_a2_lf_f32pair_to_seq_f16(ya[q], vz));
                    }
                } else {
                    for (uint32_t q = 0u; q < nv; ++q) {
                        float *dst = (float *)(uintptr_t)c->op->va_c + (size_t)(rm0 + q) * c->N + col0;
                        if (c32_al) *(HVX_Vector *)dst = ya[q];
                        else        hf_a2_lf_store_u(dst, ya[q]);
                    }
                }
            }
        }
        if (c->out_bf16_rot) {
            for (uint32_t q = 0u; q < nv; ++q) {
                hf_a2_lf_mm_min[rb][rm0 + q] = hf_a2_lf_hmin_f32(vmin[q]);
                hf_a2_lf_mm_max[rb][rm0 + q] = hf_a2_lf_hmax_f32(vmax[q]);
            }
        }
    }
}

static inline __attribute__((always_inline)) void hf_a2_lf_drain_op20_impl(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step, bool is_4b
) {
    const bool     is_first = (c->ks_cur == 0u);
    const bool     is_final = (c->ks_cur + 1u == c->k_splits);
    const bool     add_pb   = is_final && (c->is_protob || c->is_protob_hot64) && (c->k_hot > 0u) && (c->hot_w_hf != NULL);
    const size_t   tb       = is_4b ? 8192u : 4096u;
    const uint8_t *vc0      = c->vc[rb][0] + (size_t)tile_rel * (size_t)bn * tb;
    uint16_t      *y_tile   = (c->k_splits > 1u) ? hf_a2_lf_ystage_tile_ptr(c, tile) : NULL;
    const size_t   whf_col  = (size_t)(c->k_hot >> 5) * 1024u;
    const bool     yst_al   = (y_tile != NULL) && (((uintptr_t)y_tile & 127u) == 0u) && ((c->N & 63u) == 0u) && ((n0 & 1u) == 0u);
    const bool     c16_al   = (((uintptr_t)c->op->va_c & 127u) == 0u) && ((c->N & 63u) == 0u) && ((n0 & 1u) == 0u);
    const bool     c32_al   = (((uintptr_t)c->op->va_c & 127u) == 0u);
    const HVX_Vector vz     = Q6_V_vzero();

    for (uint32_t rg = rg0; rg < rg1; rg += rg_step) {
        const uint32_t rm0 = (tile << 6) + (rg << 2);
        if (rm0 >= c->M) break;
        const uint32_t nv = HF_A2_LF_MIN(4u, c->M - rm0);
        float sa_r[4];
        uint32_t dz_bits[4];
        {
            const uint32_t r0i = rm0 + 0u, r1i = (nv > 1u) ? (rm0 + 1u) : rm0;
            const uint32_t r2i = (nv > 2u) ? (rm0 + 2u) : rm0, r3i = (nv > 3u) ? (rm0 + 3u) : rm0;
            sa_r[0] = hf_a2_lf_row_sa[r0i]; sa_r[1] = hf_a2_lf_row_sa[r1i];
            sa_r[2] = hf_a2_lf_row_sa[r2i]; sa_r[3] = hf_a2_lf_row_sa[r3i];
            const int32_t z0i = (int32_t)hf_a2_lf_row_zp[r0i], z1i = (int32_t)hf_a2_lf_row_zp[r1i];
            const int32_t z2i = (int32_t)hf_a2_lf_row_zp[r2i], z3i = (int32_t)hf_a2_lf_row_zp[r3i];
            dz_bits[0] = is_4b ? (uint32_t)z0i : hf_a2_lf_f32_to_u32(sa_r[0] * (float)(128 - z0i));
            dz_bits[1] = is_4b ? (uint32_t)z1i : hf_a2_lf_f32_to_u32(sa_r[1] * (float)(128 - z1i));
            dz_bits[2] = is_4b ? (uint32_t)z2i : hf_a2_lf_f32_to_u32(sa_r[2] * (float)(128 - z2i));
            dz_bits[3] = is_4b ? (uint32_t)z3i : hf_a2_lf_f32_to_u32(sa_r[3] * (float)(128 - z3i));
        }

        for (uint32_t bj = 0u; bj < bn; bj += 2u) {
            const bool has_b    = (bj + 1u < bn);
            const uint32_t na   = n0 + bj, nb = na + 1u;
            const uint32_t col0 = na << 5, col1 = nb << 5;
            HVX_Vector ra[4], rbv[4] = { vz, vz, vz, vz };
            HVX_Vector sca, wsa, scb = vz, wsb = vz;
            hf_a2_lf_unpack_vc_rg(vc0 + (size_t)bj * tb, rg, is_4b, ra);
            hf_a2_lf_load_col_meta(c, 0u, col0, is_4b, &sca, &wsa);
            if (has_b) {
                hf_a2_lf_unpack_vc_rg(vc0 + (size_t)(bj + 1u) * tb, rg, is_4b, rbv);
                hf_a2_lf_load_col_meta(c, 0u, col1, is_4b, &scb, &wsb);
            }

            for (uint32_t q = 0u; q < nv; ++q) {
                const uint32_t r     = rm0 + q;
                const HVX_Vector vsa = hf_a2_lf_vsplat_f32(sa_r[q]);
                const HVX_Vector vdz = Q6_V_vsplat_R((int32_t)dz_bits[q]);
                HVX_Vector ya = hf_a2_lf_dequant_preloaded(ra[q], sca, wsa, vsa, vdz, is_4b);
                HVX_Vector yb = has_b ? hf_a2_lf_dequant_preloaded(rbv[q], scb, wsb, vsa, vdz, is_4b) : vz;
                uint16_t *dy = y_tile ? (y_tile + (size_t)(rg * 4u + q) * c->N + col0) : NULL;
                if (!is_first && dy) {
                    if (has_b) {
                        const HVX_Vector pv = yst_al ? *(const HVX_Vector *)dy : hf_a2_lf_load_u(dy);
                        HVX_VectorPair prev = hf_a2_lf_seq_bf16_to_f32pair(pv);
                        ya = Q6_Vsf_vadd_VsfVsf(ya, Q6_V_lo_W(prev));
                        yb = Q6_Vsf_vadd_VsfVsf(yb, Q6_V_hi_W(prev));
                    } else {
                        HVX_VectorPair prev = hf_a2_lf_seq_bf16_to_f32pair(hf_a2_lf_load64_hvx(dy));
                        ya = Q6_Vsf_vadd_VsfVsf(ya, Q6_V_lo_W(prev));
                    }
                }
                if (add_pb) {
                    const uint16_t *ah = hf_a2_lf_hot_a_f16[r];
                    const float hsc    = hf_a2_lf_hot_row_sc[r];
                    ya = hf_a2_lf_accum_protob_hot_col(
                        ya, ah, hsc, c->hot_w_hf + (size_t)na * whf_col,
                        c->hot_col_scale ? (c->hot_col_scale + col0) : NULL, c->k_hot);
                    if (has_b) {
                        yb = hf_a2_lf_accum_protob_hot_col(
                            yb, ah, hsc, c->hot_w_hf + (size_t)nb * whf_col,
                            c->hot_col_scale ? (c->hot_col_scale + col1) : NULL, c->k_hot);
                    }
                }
                if (!is_final && dy) {
                    if (has_b) {
                        const HVX_Vector ob = hf_a2_lf_f32pair_to_seq_bf16_rne(ya, yb);
                        if (yst_al) *(HVX_Vector *)dy = ob;
                        else        hf_a2_lf_store_u(dy, ob);
                    } else {
                        hf_a2_lf_store64_hvx(dy, hf_a2_lf_f32pair_to_seq_bf16_rne(ya, vz));
                    }
                } else if (c->c_is_bf16) {
                    uint16_t *xo = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * c->N + col0;
                    if (has_b) {
                        const HVX_Vector ob = hf_a2_lf_f32pair_to_seq_bf16_rne(ya, yb);
                        if (c16_al) *(HVX_Vector *)xo = ob;
                        else        hf_a2_lf_store_u(xo, ob);
                    } else {
                        hf_a2_lf_store64_hvx(xo, hf_a2_lf_f32pair_to_seq_bf16_rne(ya, vz));
                    }
                } else if (c->c_is_f16) {
                    uint16_t *xo = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * c->N + col0;
                    if (has_b) {
                        const HVX_Vector oh = hf_a2_lf_f32pair_to_seq_f16(ya, yb);
                        if (c16_al) *(HVX_Vector *)xo = oh;
                        else        hf_a2_lf_store_u(xo, oh);
                    } else {
                        hf_a2_lf_store64_hvx(xo, hf_a2_lf_f32pair_to_seq_f16(ya, vz));
                    }
                } else {
                    float *xo = (float *)(uintptr_t)c->op->va_c + (size_t)r * c->N + col0;
                    if (c32_al) {
                        *(HVX_Vector *)(xo +  0u) = ya;
                        if (has_b) *(HVX_Vector *)(xo + 32u) = yb;
                    } else {
                        hf_a2_lf_store_u(xo, ya);
                        if (has_b) hf_a2_lf_store_u(xo + 32u, yb);
                    }
                }
            }
        }
    }
}

static inline __attribute__((always_inline)) void hf_a2_lf_drain_out_w2_impl(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step, bool is_4b
) {
    const bool     is_first = (c->ks_cur == 0u);
    const bool     is_final = (c->ks_cur + 1u == c->k_splits);
    const bool     add_pb   = is_final && (c->is_protob || c->is_protob_hot64) && (c->k_hot > 0u) && (c->hot_w_hf != NULL);
    const size_t   tb       = is_4b ? 8192u : 4096u;
    const uint8_t *vc0      = c->vc[rb][0] + (size_t)tile_rel * (size_t)bn * tb;
    uint16_t      *y_tile   = (!c->gate_only || c->k_splits > 1u) ? hf_a2_lf_ystage_tile_ptr(c, tile) : NULL;
    const size_t   whf_col  = (size_t)(c->k_hot >> 5) * 1024u;
    const bool     yst_al   = (y_tile != NULL) && (((uintptr_t)y_tile & 127u) == 0u) && ((c->N & 63u) == 0u) && ((n0 & 1u) == 0u);
    const bool     c16_al   = (((uintptr_t)c->op->va_c & 127u) == 0u) && ((c->N & 63u) == 0u) && ((n0 & 1u) == 0u);
    const bool     xr16_al  = (((uintptr_t)c->op->va_b3 & 127u) == 0u) && ((c->N & 63u) == 0u) && ((n0 & 1u) == 0u);
    const bool     c32_al   = (((uintptr_t)c->op->va_c & 127u) == 0u);
    const bool     xr32_al  = (((uintptr_t)c->op->va_b3 & 127u) == 0u);
    const HVX_Vector vz     = Q6_V_vzero();

    for (uint32_t rg = rg0; rg < rg1; rg += rg_step) {
        const uint32_t rm0 = (tile << 6) + (rg << 2);
        if (rm0 >= c->M) break;
        const uint32_t nv = HF_A2_LF_MIN(4u, c->M - rm0);
        HVX_Vector vsa_r[4], vdz_r[4];
        {
            const uint32_t r0i = rm0 + 0u, r1i = (nv > 1u) ? (rm0 + 1u) : rm0;
            const uint32_t r2i = (nv > 2u) ? (rm0 + 2u) : rm0, r3i = (nv > 3u) ? (rm0 + 3u) : rm0;
            const float sa0 = hf_a2_lf_row_sa[r0i], sa1 = hf_a2_lf_row_sa[r1i];
            const float sa2 = hf_a2_lf_row_sa[r2i], sa3 = hf_a2_lf_row_sa[r3i];
            vsa_r[0] = hf_a2_lf_vsplat_f32(sa0); vsa_r[1] = hf_a2_lf_vsplat_f32(sa1);
            vsa_r[2] = hf_a2_lf_vsplat_f32(sa2); vsa_r[3] = hf_a2_lf_vsplat_f32(sa3);
            const int32_t z0i = (int32_t)hf_a2_lf_row_zp[r0i], z1i = (int32_t)hf_a2_lf_row_zp[r1i];
            const int32_t z2i = (int32_t)hf_a2_lf_row_zp[r2i], z3i = (int32_t)hf_a2_lf_row_zp[r3i];
            vdz_r[0] = Q6_V_vsplat_R((int32_t)(is_4b ? (uint32_t)z0i : hf_a2_lf_f32_to_u32(sa0 * (float)(128 - z0i))));
            vdz_r[1] = Q6_V_vsplat_R((int32_t)(is_4b ? (uint32_t)z1i : hf_a2_lf_f32_to_u32(sa1 * (float)(128 - z1i))));
            vdz_r[2] = Q6_V_vsplat_R((int32_t)(is_4b ? (uint32_t)z2i : hf_a2_lf_f32_to_u32(sa2 * (float)(128 - z2i))));
            vdz_r[3] = Q6_V_vsplat_R((int32_t)(is_4b ? (uint32_t)z3i : hf_a2_lf_f32_to_u32(sa3 * (float)(128 - z3i))));
        }
        HVX_Vector sq_s[4] = { vz, vz, vz, vz };

        for (uint32_t bj = 0u; bj < bn; bj += 2u) {
            const bool has_b    = (bj + 1u < bn);
            const uint32_t na   = n0 + bj, nb = na + 1u;
            const uint32_t col0 = na << 5, col1 = nb << 5;
            HVX_Vector ra[4], rbv[4] = { vz, vz, vz, vz };
            HVX_Vector sca, wsa, scb = vz, wsb = vz;
            hf_a2_lf_unpack_vc_rg(vc0 + (size_t)bj * tb, rg, is_4b, ra);
            hf_a2_lf_load_col_meta(c, 0u, col0, is_4b, &sca, &wsa);
            if (has_b) {
                hf_a2_lf_unpack_vc_rg(vc0 + (size_t)(bj + 1u) * tb, rg, is_4b, rbv);
                hf_a2_lf_load_col_meta(c, 0u, col1, is_4b, &scb, &wsb);
            }
            const HVX_Vector ga = (c->gate_only && is_final) ? hf_a2_lf_load_u(c->post_eff_w + col0) : vz;
            const HVX_Vector gb = (c->gate_only && is_final && has_b) ? hf_a2_lf_load_u(c->post_eff_w + col1) : vz;

            for (uint32_t q = 0u; q < nv; ++q) {
                const uint32_t r     = rm0 + q;
                const HVX_Vector vsa = vsa_r[q];
                const HVX_Vector vdz = vdz_r[q];
                HVX_Vector ya = hf_a2_lf_dequant_preloaded(ra[q], sca, wsa, vsa, vdz, is_4b);
                HVX_Vector yb = has_b ? hf_a2_lf_dequant_preloaded(rbv[q], scb, wsb, vsa, vdz, is_4b) : vz;
                uint16_t *dy = y_tile ? (y_tile + (size_t)(rg * 4u + q) * c->N + col0) : NULL;
                if (!is_first && dy) {
                    if (has_b) {
                        const HVX_Vector pv = yst_al ? *(const HVX_Vector *)dy : hf_a2_lf_load_u(dy);
                        HVX_VectorPair prev = hf_a2_lf_seq_bf16_to_f32pair(pv);
                        ya = Q6_Vsf_vadd_VsfVsf(ya, Q6_V_lo_W(prev));
                        yb = Q6_Vsf_vadd_VsfVsf(yb, Q6_V_hi_W(prev));
                    } else {
                        HVX_VectorPair prev = hf_a2_lf_seq_bf16_to_f32pair(hf_a2_lf_load64_hvx(dy));
                        ya = Q6_Vsf_vadd_VsfVsf(ya, Q6_V_lo_W(prev));
                    }
                }
                if (add_pb) {
                    const uint16_t *ah = hf_a2_lf_hot_a_f16[r];
                    const float hsc    = hf_a2_lf_hot_row_sc[r];
                    ya = hf_a2_lf_accum_protob_hot_col(
                        ya, ah, hsc, c->hot_w_hf + (size_t)na * whf_col,
                        c->hot_col_scale ? (c->hot_col_scale + col0) : NULL, c->k_hot);
                    if (has_b) {
                        yb = hf_a2_lf_accum_protob_hot_col(
                            yb, ah, hsc, c->hot_w_hf + (size_t)nb * whf_col,
                            c->hot_col_scale ? (c->hot_col_scale + col1) : NULL, c->k_hot);
                    }
                }
                if (c->gate_only && is_final) {
                    if (c->x_is_f32) {
                        const float *xr = (const float *)(uintptr_t)c->op->va_b3 + (size_t)r * c->N + col0;
                        float       *xo = (float *)(uintptr_t)c->op->va_c + (size_t)r * c->N + col0;
                        const HVX_Vector x0 = xr32_al ? *(const HVX_Vector *)(xr + 0u) : hf_a2_lf_load_u(xr + 0u);
                        const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(ga, ya));
                        if (c32_al) *(HVX_Vector *)(xo + 0u) = o0;
                        else        hf_a2_lf_store_u(xo + 0u, o0);
                        if (has_b) {
                            const HVX_Vector x1 = xr32_al ? *(const HVX_Vector *)(xr + 32u) : hf_a2_lf_load_u(xr + 32u);
                            const HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(x1, Q6_Vsf_vmpy_VsfVsf(gb, yb));
                            if (c32_al) *(HVX_Vector *)(xo + 32u) = o1;
                            else        hf_a2_lf_store_u(xo + 32u, o1);
                        }
                    } else if (c->x_is_bf16) {
                        const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * c->N + col0;
                        uint16_t       *xo = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * c->N + col0;
                        if (has_b) {
                            const HVX_Vector xv = xr16_al ? *(const HVX_Vector *)xr : hf_a2_lf_load_u(xr);
                            HVX_VectorPair xp = hf_a2_lf_seq_bf16_to_f32pair(xv);
                            HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya));
                            HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(gb, yb));
                            const HVX_Vector ob = hf_a2_lf_f32pair_to_seq_bf16_rne(o0, o1);
                            if (c16_al) *(HVX_Vector *)xo = ob;
                            else        hf_a2_lf_store_u(xo, ob);
                        } else {
                            HVX_VectorPair xp = hf_a2_lf_seq_bf16_to_f32pair(hf_a2_lf_load64_hvx(xr));
                            HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya));
                            hf_a2_lf_store64_hvx(xo, hf_a2_lf_f32pair_to_seq_bf16_rne(o0, vz));
                        }
                    } else {
                        const uint16_t *xr = (const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * c->N + col0;
                        uint16_t       *xo = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * c->N + col0;
                        if (has_b) {
                            const HVX_Vector xv = xr16_al ? *(const HVX_Vector *)xr : hf_a2_lf_load_u(xr);
                            HVX_VectorPair xp = hf_a2_lf_seq_f16_to_f32pair(xv);
                            HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya));
                            HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(gb, yb));
                            const HVX_Vector oh = hf_a2_lf_f32pair_to_seq_f16(o0, o1);
                            if (c16_al) *(HVX_Vector *)xo = oh;
                            else        hf_a2_lf_store_u(xo, oh);
                        } else {
                            HVX_VectorPair xp = hf_a2_lf_seq_f16_to_f32pair(hf_a2_lf_load64_hvx(xr));
                            HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, ya));
                            hf_a2_lf_store64_hvx(xo, hf_a2_lf_f32pair_to_seq_f16(o0, vz));
                        }
                    }
                } else if (dy) {
                    if (is_final) {
                        HVX_Vector p2 = Q6_Vsf_vmpy_VsfVsf(ya, ya);
                        if (has_b) p2 = Q6_Vsf_vadd_VsfVsf(p2, Q6_Vsf_vmpy_VsfVsf(yb, yb));
                        sq_s[q] = Q6_Vsf_vadd_VsfVsf(sq_s[q], p2);
                    }
                    if (has_b) {
                        const HVX_Vector ob = hf_a2_lf_f32pair_to_seq_bf16_rne(ya, yb);
                        if (yst_al) *(HVX_Vector *)dy = ob;
                        else        hf_a2_lf_store_u(dy, ob);
                    } else {
                        hf_a2_lf_store64_hvx(dy, hf_a2_lf_f32pair_to_seq_bf16_rne(ya, vz));
                    }
                }
            }
        }
        if (is_final && !c->gate_only) {
            for (uint32_t q = 0u; q < nv; ++q) {
                hf_a2_lf_row_sq[rb][rm0 + q] += hf_a2_lf_hsum_f32(sq_s[q]);
            }
        }
    }
}

static __attribute__((noinline)) void hf_a2_lf_drain_qkv_2b(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step
) { hf_a2_lf_drain_qkv_impl(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step, false); }

static __attribute__((noinline)) void hf_a2_lf_drain_qkv_4b(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step
) { hf_a2_lf_drain_qkv_impl(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step, true); }

static __attribute__((noinline)) void hf_a2_lf_drain_ffn_2b(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step
) { hf_a2_lf_drain_ffn_impl(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step, false); }

static __attribute__((noinline)) void hf_a2_lf_drain_ffn_4b(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step
) { hf_a2_lf_drain_ffn_impl(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step, true); }

static __attribute__((noinline)) void hf_a2_lf_drain_op20_2b(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step
) { hf_a2_lf_drain_op20_impl(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step, false); }

static __attribute__((noinline)) void hf_a2_lf_drain_op20_4b(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step
) { hf_a2_lf_drain_op20_impl(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step, true); }

static __attribute__((noinline)) void hf_a2_lf_drain_out_w2_2b(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step
) { hf_a2_lf_drain_out_w2_impl(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step, false); }

static __attribute__((noinline)) void hf_a2_lf_drain_out_w2_4b(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, uint32_t rg0, uint32_t rg1, uint32_t rg_step
) { hf_a2_lf_drain_out_w2_impl(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step, true); }

static inline void hf_a2_lf_drain_dispatch_rgs(
    const hf_a2_lf_ctx_t *c, uint32_t n0, uint32_t bn, uint32_t tile, uint32_t tile_rel,
    uint32_t rb, bool is_4b, uint32_t rg0, uint32_t rg1, uint32_t rg_step
) {
    if (!is_4b) {
        if (c->topo == HF_A2_LF_TOPO_QKV_90) {
            hf_a2_lf_drain_qkv_2b(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step);
        } else if (c->topo == HF_A2_LF_TOPO_FFN_92 || c->topo == HF_A2_LF_TOPO_OP23) {
            hf_a2_lf_drain_ffn_2b(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step);
        } else if (c->topo == HF_A2_LF_TOPO_OP20) {
            hf_a2_lf_drain_op20_2b(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step);
        } else {
            hf_a2_lf_drain_out_w2_2b(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step);
        }
        return;
    }
    if (c->topo == HF_A2_LF_TOPO_QKV_90) {
        hf_a2_lf_drain_qkv_4b(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step);
    } else if (c->topo == HF_A2_LF_TOPO_FFN_92 || c->topo == HF_A2_LF_TOPO_OP23) {
        hf_a2_lf_drain_ffn_4b(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step);
    } else if (c->topo == HF_A2_LF_TOPO_OP20) {
        hf_a2_lf_drain_op20_4b(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step);
    } else {
        hf_a2_lf_drain_out_w2_4b(c, n0, bn, tile, tile_rel, rb, rg0, rg1, rg_step);
    }
}

static __attribute__((noinline)) void hf_a2_lf_postnorm_finalize_tile_sub(
    const hf_a2_lf_ctx_t *c, uint32_t tile, uint32_t sub, uint32_t n_sub
) {
    const uint32_t N       = c->N;
    const float    inv_N   = hf_a2_lf_rcp_pos_f32((float)N);
    const float   *ew      = c->post_eff_w;
    const uint32_t row0    = tile << 6;
    const uint32_t nr      = HF_A2_LF_MIN(64u, c->M - row0);
    const uint16_t *y_tile = hf_a2_lf_ystage_tile_ptr(c, tile);
    const bool     yr_al   = (((uintptr_t)y_tile & 127u) == 0u) && ((N & 63u) == 0u);
    const bool     ew_al   = (((uintptr_t)ew & 127u) == 0u);
    const bool     rr32_al = (((uintptr_t)c->op->va_b3 & 127u) == 0u);
    const bool     dr32_al = (((uintptr_t)c->op->va_c & 127u) == 0u);
    const bool     rr16_al = rr32_al && ((N & 63u) == 0u);
    const bool     dr16_al = dr32_al && ((N & 63u) == 0u);
    const HVX_Vector vz    = Q6_V_vzero();

    for (uint32_t r_loc = sub; r_loc < nr; r_loc += n_sub) {
        const uint32_t r = row0 + r_loc;
        float sq_sum = 0.0f;
        for (uint32_t rb = 0u; rb < HF_A2_LF_VC_DEPTH; ++rb) sq_sum += hf_a2_lf_row_sq[rb][r];
        float inv_y = 0.0f;
        if (hf_a2_lf_isfinite_f32(sq_sum) && sq_sum >= 0.0f) {
            inv_y = hf_a2_lf_rsqrtf_exact(sq_sum * inv_N + c->post_eps);
            if (!hf_a2_lf_isfinite_f32(inv_y)) inv_y = 0.0f;
        }
        const HVX_Vector v_iy = hf_a2_lf_vsplat_f32(inv_y);
        const uint16_t *yr    = y_tile + (size_t)r_loc * N;
        if (r_loc + n_sub < nr) {
            if (!c->use_vy_vtcm) hf_a2_lf_l2fetch_1d(y_tile + (size_t)(r_loc + n_sub) * N, N * 2u);
            hf_a2_lf_l2fetch_1d((const uint8_t *)(uintptr_t)c->op->va_b3
                                + (size_t)(r + n_sub) * N * (c->x_is_f32 ? 4u : 2u),
                                N * (c->x_is_f32 ? 4u : 2u));
        }

        if (c->x_is_f32) {
            const float *rr = (const float *)(uintptr_t)c->op->va_b3 + (size_t)r * N;
            float       *dr = (float *)(uintptr_t)c->op->va_c + (size_t)r * N;
            uint32_t col = 0u;
            for (; col + 64u <= N; col += 64u) {
                const HVX_Vector yv = yr_al ? *(const HVX_Vector *)(yr + col) : hf_a2_lf_load_u(yr + col);
                HVX_VectorPair yp   = hf_a2_lf_seq_bf16_to_f32pair(yv);
                const HVX_Vector r0 = rr32_al ? *(const HVX_Vector *)(rr + col +  0u) : hf_a2_lf_load_u(rr + col +  0u);
                const HVX_Vector r1 = rr32_al ? *(const HVX_Vector *)(rr + col + 32u) : hf_a2_lf_load_u(rr + col + 32u);
                const HVX_Vector e0 = ew_al   ? *(const HVX_Vector *)(ew + col +  0u) : hf_a2_lf_load_u(ew + col +  0u);
                const HVX_Vector e1 = ew_al   ? *(const HVX_Vector *)(ew + col + 32u) : hf_a2_lf_load_u(ew + col + 32u);
                HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(r0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(r1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(yp), v_iy), e1));
                if (dr32_al) {
                    *(HVX_Vector *)(dr + col +  0u) = o0;
                    *(HVX_Vector *)(dr + col + 32u) = o1;
                } else {
                    hf_a2_lf_store_u(dr + col +  0u, o0);
                    hf_a2_lf_store_u(dr + col + 32u, o1);
                }
            }
            if (col < N) {
                HVX_VectorPair yp   = hf_a2_lf_seq_bf16_to_f32pair(hf_a2_lf_load64_hvx(yr + col));
                const HVX_Vector r0 = rr32_al ? *(const HVX_Vector *)(rr + col) : hf_a2_lf_load_u(rr + col);
                const HVX_Vector e0 = ew_al   ? *(const HVX_Vector *)(ew + col) : hf_a2_lf_load_u(ew + col);
                HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(r0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                if (dr32_al) *(HVX_Vector *)(dr + col) = o0;
                else         hf_a2_lf_store_u(dr + col, o0);
            }
        } else if (c->x_is_bf16) {
            const uint16_t *rr = (const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * N;
            uint16_t       *dr = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N;
            uint32_t col = 0u;
            for (; col + 64u <= N; col += 64u) {
                const HVX_Vector yv  = yr_al   ? *(const HVX_Vector *)(yr + col) : hf_a2_lf_load_u(yr + col);
                const HVX_Vector xrv = rr16_al ? *(const HVX_Vector *)(rr + col) : hf_a2_lf_load_u(rr + col);
                HVX_VectorPair yp    = hf_a2_lf_seq_bf16_to_f32pair(yv);
                HVX_VectorPair xp    = hf_a2_lf_seq_bf16_to_f32pair(xrv);
                const HVX_Vector e0  = ew_al ? *(const HVX_Vector *)(ew + col +  0u) : hf_a2_lf_load_u(ew + col +  0u);
                const HVX_Vector e1  = ew_al ? *(const HVX_Vector *)(ew + col + 32u) : hf_a2_lf_load_u(ew + col + 32u);
                HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(yp), v_iy), e1));
                const HVX_Vector ob = hf_a2_lf_f32pair_to_seq_bf16_rne(o0, o1);
                if (dr16_al) *(HVX_Vector *)(dr + col) = ob;
                else         hf_a2_lf_store_u(dr + col, ob);
            }
            if (col < N) {
                HVX_VectorPair yp   = hf_a2_lf_seq_bf16_to_f32pair(hf_a2_lf_load64_hvx(yr + col));
                HVX_VectorPair xp   = hf_a2_lf_seq_bf16_to_f32pair(hf_a2_lf_load64_hvx(rr + col));
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col) : hf_a2_lf_load_u(ew + col);
                HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                hf_a2_lf_store64_hvx(dr + col, hf_a2_lf_f32pair_to_seq_bf16_rne(o0, vz));
            }
        } else {
            const uint16_t *rr = (const uint16_t *)(uintptr_t)c->op->va_b3 + (size_t)r * N;
            uint16_t       *dr = (uint16_t *)(uintptr_t)c->op->va_c + (size_t)r * N;
            uint32_t col = 0u;
            for (; col + 64u <= N; col += 64u) {
                const HVX_Vector yv  = yr_al   ? *(const HVX_Vector *)(yr + col) : hf_a2_lf_load_u(yr + col);
                const HVX_Vector xrv = rr16_al ? *(const HVX_Vector *)(rr + col) : hf_a2_lf_load_u(rr + col);
                HVX_VectorPair yp    = hf_a2_lf_seq_bf16_to_f32pair(yv);
                HVX_VectorPair xp    = hf_a2_lf_seq_f16_to_f32pair(xrv);
                const HVX_Vector e0  = ew_al ? *(const HVX_Vector *)(ew + col +  0u) : hf_a2_lf_load_u(ew + col +  0u);
                const HVX_Vector e1  = ew_al ? *(const HVX_Vector *)(ew + col + 32u) : hf_a2_lf_load_u(ew + col + 32u);
                HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(yp), v_iy), e1));
                const HVX_Vector oh = hf_a2_lf_f32pair_to_seq_f16(o0, o1);
                if (dr16_al) *(HVX_Vector *)(dr + col) = oh;
                else         hf_a2_lf_store_u(dr + col, oh);
            }
            if (col < N) {
                HVX_VectorPair yp   = hf_a2_lf_seq_bf16_to_f32pair(hf_a2_lf_load64_hvx(yr + col));
                HVX_VectorPair xp   = hf_a2_lf_seq_f16_to_f32pair(hf_a2_lf_load64_hvx(rr + col));
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col) : hf_a2_lf_load_u(ew + col);
                HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                hf_a2_lf_store64_hvx(dr + col, hf_a2_lf_f32pair_to_seq_f16(o0, vz));
            }
        }
    }
}

static inline void hf_a2_lf_hmx_exec_microbatch(
    const hf_a2_lf_ctx_t *c, uint32_t slot_base, uint32_t cnt, uint32_t bn,
    uint32_t b_buf, uint32_t rb, bool is_4b
) {
    const size_t   col_b = (size_t)c->kt_sub << 10;
    const uint32_t total = c->nw * bn * cnt;

    if (!is_4b) {

        if (c->use_swap && total >= 2u) {
            asm volatile("mxclracc\n" ::: "memory");
            asm volatile("mxswapacc\n" ::: "memory");
            asm volatile("mxclracc\n" ::: "memory");
            asm volatile("mxswapacc\n" ::: "memory");
            for (uint32_t m = 0u; m < c->nw; ++m) {
                for (uint32_t j = 0u; j < bn; ++j) {
                    const uint8_t *bp = c->vb[b_buf][m] + (size_t)j * col_b;
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        const uint8_t *ap = c->va + (size_t)(slot_base + k) * c->va_slot_b;
                        uint8_t *ct = c->vc[rb][m] + (((size_t)k * (size_t)bn + (size_t)j) << 12);
                        hf_a2_lf_hmx_kloop_i8(ap, bp, c->kt_sub);
                        if (k == 0u) {
                            hf_a2_lf_hmx_load_bias_2bank(c->vh[b_buf][m] + ((size_t)j << 9));
                        }
                        hf_a2_lf_hmx_drain_2bank(ct);
                        asm volatile("mxswapacc\n" ::: "memory");
                    }
                }
            }
            if ((total & 1u) != 0u) asm volatile("mxswapacc\n" ::: "memory");
            return;
        }
        asm volatile("mxclracc\n" ::: "memory");
        for (uint32_t m = 0u; m < c->nw; ++m) {
            for (uint32_t j = 0u; j < bn; ++j) {
                const uint8_t *bp = c->vb[b_buf][m] + (size_t)j * col_b;
                hf_a2_lf_hmx_load_bias_2bank(c->vh[b_buf][m] + ((size_t)j << 9));
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint8_t *ap = c->va + (size_t)(slot_base + k) * c->va_slot_b;
                    uint8_t *ct = c->vc[rb][m] + (((size_t)k * (size_t)bn + (size_t)j) << 12);
                    hf_a2_lf_hmx_kloop_i8(ap, bp, c->kt_sub);
                    hf_a2_lf_hmx_drain_2bank(ct);
                }
            }
        }
        return;
    }

    hf_a2_lf_hmx_setup_4bank(c->vs0, c->vs1, c->vs2, c->vs3);
    if (c->use_swap && total >= 2u) {
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        asm volatile("mxswapacc\n" ::: "memory");
        for (uint32_t m = 0u; m < c->nw; ++m) {
            for (uint32_t j = 0u; j < bn; ++j) {
                const uint8_t *bp = c->vb[b_buf][m] + (size_t)j * col_b;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint8_t *ap = c->va + (size_t)(slot_base + k) * c->va_slot_b;
                    uint8_t *ct = c->vc[rb][m] + (((size_t)k * (size_t)bn + (size_t)j) << 13);
                    hf_a2_lf_hmx_kloop_i8(ap, bp, c->kt_sub);
                    hf_a2_lf_hmx_drain_4bank(ct);
                    asm volatile("mxswapacc\n" ::: "memory");
                }
            }
        }
        if ((total & 1u) != 0u) asm volatile("mxswapacc\n" ::: "memory");
        return;
    }
    for (uint32_t m = 0u; m < c->nw; ++m) {
        for (uint32_t j = 0u; j < bn; ++j) {
            const uint8_t *bp = c->vb[b_buf][m] + (size_t)j * col_b;
            for (uint32_t k = 0u; k < cnt; ++k) {
                const uint8_t *ap = c->va + (size_t)(slot_base + k) * c->va_slot_b;
                uint8_t *ct = c->vc[rb][m] + (((size_t)k * (size_t)bn + (size_t)j) << 13);
                hf_a2_lf_hmx_kloop_i8(ap, bp, c->kt_sub);
                hf_a2_lf_hmx_drain_4bank(ct);
            }
        }
    }
}

static inline void hf_a2_lf_hmx_exec_tile(
    const hf_a2_lf_ctx_t *c, uint32_t slot_idx, uint32_t bn, uint32_t b_buf, uint32_t rb, bool is_4b
) {
    hf_a2_lf_hmx_exec_microbatch(c, slot_idx, 1u, bn, b_buf, rb, is_4b);
}

static void hf_a2_lf_async_hvx_worker(uint32_t ith, uint32_t nth, void *arg) {
    (void)nth;
    hf_a2_lf_ctx_t *c = (hf_a2_lf_ctx_t *)arg;
    const HVX_Vector v_lut      = *(const HVX_Vector *)c->lut_hvx;
    const HVX_Vector v_scalelut = *(const HVX_Vector *)c->scalelut_hvx;
    const bool do_postnorm_fin  = (c->ks_cur + 1u == c->k_splits) &&
                                  (c->topo == HF_A2_LF_TOPO_OUT_91 || c->topo == HF_A2_LF_TOPO_W2_93) &&
                                  (!c->gate_only);
    const bool do_bf16_mm       = (c->topo == HF_A2_LF_TOPO_FFN_92 || c->topo == HF_A2_LF_TOPO_OP23) &&
                                  c->out_bf16_rot && (c->out_row_minmax != NULL);
    const bool need_fb_bake     = (!c->use_prebaked_vh[0] && (c->use_2bank || c->cur_wsum[0] == hf_a2_lf_fb_wsum[0]))
                               || (c->nw == 2u && !c->use_prebaked_vh[1] && (c->use_2bank || c->cur_wsum[1] == hf_a2_lf_fb_wsum[1]));

    uint32_t dma_cnt       = 0u;
    bool     dma_inflight  = false;
    uint32_t dma_cur_seq   = 0u;
    uint32_t dma_cur_ch    = 0u;
    uint32_t dma_cur_bb    = 0u;
    uint32_t dma_cur_ndec  = 0u;
    uint32_t dma_next_seq  = 1u;
    uint32_t fin_hint      = 0u;

    for (;;) {
        bool did_work = false;

        if (ith == 0u) {
            if (dma_inflight) {
                if (hf_a2_lf_hw_dma_poll_done(&dma_cnt)) {
                    dma_inflight = false;
                    atomic_store_explicit(&c->dma_ready_ch, dma_cur_seq, memory_order_release);
                    hf_a2_lf_dec_job_t *dj = &c->dec_job[dma_cur_bb];
                    dj->ch                 = dma_cur_ch;
                    dj->n0                 = dma_cur_ch * c->bn;
                    dj->bn_cur             = HF_A2_LF_MIN(c->bn, c->nt - dj->n0);
                    dj->n_segs             = dma_cur_ndec;
                    dj->need_fallback_bake = need_fb_bake;
                    atomic_store_explicit(&dj->segs_done,  0u, memory_order_relaxed);
                    atomic_store_explicit(&dj->bake_done,  0u, memory_order_relaxed);
                    atomic_store_explicit(&dj->bake_state, 0u, memory_order_relaxed);
                    atomic_store_explicit(&dj->state, (dma_cur_seq << 12), memory_order_release);
                    did_work = true;
                }
            }
            if (!dma_inflight && dma_next_seq <= c->total_seqs) {
                const uint32_t bb = (dma_next_seq - 1u) & 1u;
                const bool vb_free = (dma_next_seq <= 2u) ||
                                     (atomic_load_explicit(&c->hmx_done_seq, memory_order_acquire) >= dma_next_seq - 2u);
                const bool dj_idle = (atomic_load_explicit(&c->dec_job[bb].state, memory_order_acquire) == 0u) &&
                                     (atomic_load_explicit(&c->dec_job[bb].bake_state, memory_order_acquire) == 0u);
                if (vb_free && dj_idle) {
                    const uint32_t seq0 = dma_next_seq - 1u;
                    const uint32_t w_i  = hf_a2_lf_udiv32(seq0, c->n_chunks);
                    const uint32_t ch   = seq0 - w_i * c->n_chunks;
                    dma_cur_seq = dma_next_seq++;
                    dma_cur_ch  = ch;
                    dma_cur_bb  = bb;
                    hf_a2_lf_dma_kick_chunk(c, ch, bb, &dma_cnt, true,
                                            c->dec_job[bb].segs, &dma_cur_ndec);
                    dma_inflight = true;
                    did_work = true;
                    if (!c->use_hw_dma) continue;
                }
            }
        }

        for (uint32_t bb = 0u; bb < 2u; ++bb) {
            hf_a2_lf_dec_job_t *dj = &c->dec_job[bb];
            unsigned int st = atomic_load_explicit(&dj->state, memory_order_acquire);
            const uint32_t seq = (uint32_t)(st >> 12);
            const uint32_t idx = (uint32_t)(st & 0xFFFu);
            if (seq != 0u && idx < dj->n_segs) {
                if (atomic_compare_exchange_weak_explicit(
                        &dj->state, &st, st + 1u,
                        memory_order_acq_rel, memory_order_relaxed)) {
                    const hf_a2_lf_dec_seg_t *s = &dj->segs[idx];
                    hf_a2_lf_decode_segment(c->weight_fmt, s->dst_i8, s->src_nib, s->src_sf,
                                            s->n_tiles, v_lut, v_scalelut);
                    const uint32_t prev = atomic_fetch_add_explicit(&dj->segs_done, 1u, memory_order_acq_rel);
                    if (prev + 1u == dj->n_segs) {
                        hf_a2_lf_syncht();
                        if (dj->need_fallback_bake) {
                            atomic_store_explicit(&dj->bake_state, (seq << 12), memory_order_release);
                            atomic_store_explicit(&dj->state, 0u, memory_order_release);
                        } else {

                            atomic_store_explicit(&dj->state, 0u, memory_order_release);
                            atomic_store_explicit(&c->wb_ready[bb], seq, memory_order_release);
                        }
                    }
                    did_work = true;
                    break;
                }
            }

            unsigned int bst = atomic_load_explicit(&dj->bake_state, memory_order_acquire);
            const uint32_t bseq = (uint32_t)(bst >> 12);
            const uint32_t bu   = (uint32_t)(bst & 0xFFFu);
            const uint32_t btot = c->nw * dj->bn_cur;
            if (bseq != 0u && bu < btot) {
                if (atomic_compare_exchange_weak_explicit(
                        &dj->bake_state, &bst, bst + 1u,
                        memory_order_acq_rel, memory_order_relaxed)) {
                    const uint32_t m_idx = (c->nw == 2u && bu >= dj->bn_cur) ? 1u : 0u;
                    const uint32_t j     = bu - m_idx * dj->bn_cur;
                    if (!c->use_prebaked_vh[m_idx]) {
                        const uint32_t col0 = (dj->n0 + j) << 5;
                        hf_a2_lf_hvx_bake_2bank_bias_col(
                            c->vb[bb][m_idx] + (size_t)j * ((size_t)c->kt_sub << 10),
                            c->kt_sub, c->col_scale[m_idx] + col0,
                            c->vh[bb][m_idx] + ((size_t)j << 9),
                            hf_a2_lf_fb_sc_sh[m_idx] + col0,
                            hf_a2_lf_fb_ws_sc[m_idx] + col0,
                            hf_a2_lf_fb_wsum[m_idx]  + col0,
                            (c->is_protob || c->is_protob_hot64));
                    }
                    const uint32_t bprev = atomic_fetch_add_explicit(&dj->bake_done, 1u, memory_order_acq_rel);
                    if (bprev + 1u == btot) {
                        hf_a2_lf_syncht();
                        atomic_store_explicit(&dj->bake_state, 0u, memory_order_release);
                        atomic_store_explicit(&c->wb_ready[bb], bseq, memory_order_release);
                    }
                    did_work = true;
                    break;
                }
            }
        }
        if (did_work) continue;

        for (uint32_t rb = 0u; rb < HF_A2_LF_VC_DEPTH; ++rb) {
            hf_a2_lf_vc_job_t *vj = &c->vc_ring[rb];
            unsigned int st = atomic_load_explicit(&vj->state, memory_order_acquire);
            const uint32_t seq = (uint32_t)(st >> 12);
            const uint32_t u   = (uint32_t)(st & 0xFFFu);
            if (seq != 0u && u < vj->total_units) {
                if (atomic_compare_exchange_weak_explicit(
                        &vj->state, &st, st + 1u,
                        memory_order_acq_rel, memory_order_relaxed)) {
                    const uint32_t tile_rel = u >> 3;
                    const uint32_t rg0      = (u & 7u) << 1;
                    const uint32_t tile     = vj->tile0 + tile_rel;
                    hf_a2_lf_drain_dispatch_rgs(c, vj->n0, vj->bn_cur, tile, tile_rel, rb,
                                                (vj->is_4b != 0u), rg0, rg0 + 2u, 1u);
                    const uint32_t done = atomic_fetch_add_explicit(&vj->rgs_done, 1u, memory_order_acq_rel);
                    if (done + 1u == vj->total_units) {
                        hf_a2_lf_syncht();
                        for (uint32_t k = 0u; k < vj->cnt; ++k) {
                            const uint32_t t = vj->tile0 + k;
                            const uint32_t cd = atomic_fetch_add_explicit(&c->tile_ch_done[t], 1u, memory_order_acq_rel) + 1u;
                            if (cd == c->n_chunks) {
                                if (do_postnorm_fin) {
                                    atomic_store_explicit(&c->tile_fin_state[t], 0u, memory_order_release);
                                    atomic_fetch_add_explicit(&c->fin_ready_cnt, 1u, memory_order_release);
                                } else if (do_bf16_mm) {
                                    const uint32_t r0 = t << 6;
                                    const uint32_t nr = HF_A2_LF_MIN(64u, c->M - r0);
                                    for (uint32_t q = 0u; q < nr; ++q) {
                                        const uint32_t r = r0 + q;
                                        float mn = hf_a2_lf_mm_min[0][r], mx = hf_a2_lf_mm_max[0][r];
                                        for (uint32_t b = 1u; b < HF_A2_LF_VC_DEPTH; ++b) {
                                            if (hf_a2_lf_mm_min[b][r] < mn) mn = hf_a2_lf_mm_min[b][r];
                                            if (hf_a2_lf_mm_max[b][r] > mx) mx = hf_a2_lf_mm_max[b][r];
                                        }
                                        c->out_row_minmax[2u * r + 0u] = mn;
                                        c->out_row_minmax[2u * r + 1u] = mx;
                                    }
                                    hf_a2_lf_syncht();
                                }
                            }
                        }
                        atomic_store_explicit(&vj->state, 0u, memory_order_release);
                    }
                    did_work = true;
                    break;
                }
            }
        }
        if (did_work) continue;

        for (uint32_t ab = 0u; ab < 2u; ++ab) {
            hf_a2_lf_va_job_t *aj = &c->va_job[ab];
            unsigned int st = atomic_load_explicit(&aj->state, memory_order_acquire);
            const uint32_t seq = (uint32_t)(st >> 12);
            const uint32_t u   = (uint32_t)(st & 0xFFFu);
            const uint32_t lim = HF_A2_LF_MIN(32u, aj->total_rgs);
            if (seq != 0u && u < lim) {
                if (atomic_compare_exchange_weak_explicit(
                        &aj->state, &st, st + 1u,
                        memory_order_acq_rel, memory_order_relaxed)) {
                    const uint32_t pi   = u >> 4;
                    const uint32_t rg   = u & 15u;
                    const uint32_t tile = aj->tile0 + pi;
                    hf_a2_lf_pack_one_rg(c, ith, aj->slot_base + pi, tile, rg);
                    const uint32_t td = atomic_fetch_add_explicit(&aj->tile_rgs_done[pi], 1u, memory_order_acq_rel);
                    if (td + 1u == 16u) {
                        hf_a2_lf_syncht();
                        atomic_store_explicit(&c->va_tile_ready[ab][pi], 1u, memory_order_release);
                    }
                    const uint32_t gd = atomic_fetch_add_explicit(&aj->rgs_done, 1u, memory_order_acq_rel);
                    if (gd + 1u == aj->total_rgs) {
                        atomic_store_explicit(&aj->state, 0u, memory_order_release);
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
            const uint32_t t_end = c->run_tile0 + c->run_mt;
            if (fin_hint < c->run_tile0) fin_hint = c->run_tile0;
            while (fin_hint < t_end &&
                   atomic_load_explicit(&c->tile_fin_done[fin_hint], memory_order_acquire) >= 4u) {
                ++fin_hint;
            }
            for (uint32_t t = fin_hint; t < t_end; ++t) {
                unsigned int fs = atomic_load_explicit(&c->tile_fin_state[t], memory_order_acquire);
                if (fs >= 4u) continue;
                if (atomic_compare_exchange_weak_explicit(
                        &c->tile_fin_state[t], &fs, fs + 1u,
                        memory_order_acq_rel, memory_order_relaxed)) {
                    hf_a2_lf_postnorm_finalize_tile_sub(c, t, fs, 4u);
                    hf_a2_lf_syncht();
                    const uint32_t fd = atomic_fetch_add_explicit(&c->tile_fin_done[t], 1u, memory_order_acq_rel) + 1u;
                    if (fd == 4u) {
                        const uint32_t sl = (uint32_t)c->slot_lut[t];
                        atomic_store_explicit(&c->vy_slot_allowed_tile[sl], t + c->slots, memory_order_release);
                        atomic_fetch_add_explicit(&c->fin_done_cnt, 1u, memory_order_acq_rel);
                    }
                    did_work = true;
                    break;
                }
            }
            if (did_work) continue;
        }

        for (uint32_t ab = 0u; ab < 2u; ++ab) {
            hf_a2_lf_va_job_t *aj = &c->va_job[ab];
            unsigned int st = atomic_load_explicit(&aj->state, memory_order_acquire);
            const uint32_t seq = (uint32_t)(st >> 12);
            const uint32_t u   = (uint32_t)(st & 0xFFFu);
            if (seq != 0u && u < aj->total_rgs) {
                if (atomic_compare_exchange_weak_explicit(
                        &aj->state, &st, st + 1u,
                        memory_order_acq_rel, memory_order_relaxed)) {
                    const uint32_t pi   = u >> 4;
                    const uint32_t rg   = u & 15u;
                    const uint32_t tile = aj->tile0 + pi;
                    hf_a2_lf_pack_one_rg(c, ith, aj->slot_base + pi, tile, rg);
                    const uint32_t td = atomic_fetch_add_explicit(&aj->tile_rgs_done[pi], 1u, memory_order_acq_rel);
                    if (td + 1u == 16u) {
                        hf_a2_lf_syncht();
                        atomic_store_explicit(&c->va_tile_ready[ab][pi], 1u, memory_order_release);
                    }
                    const uint32_t gd = atomic_fetch_add_explicit(&aj->rgs_done, 1u, memory_order_acq_rel);
                    if (gd + 1u == aj->total_rgs) {
                        atomic_store_explicit(&aj->state, 0u, memory_order_release);
                    }
                    did_work = true;
                    break;
                }
            }
        }
        if (did_work) continue;

        if (atomic_load_explicit(&c->hmx_all_done, memory_order_acquire) != 0u &&
            atomic_load_explicit(&c->vc_ring[0].state, memory_order_acquire) == 0u &&
            atomic_load_explicit(&c->vc_ring[1].state, memory_order_acquire) == 0u &&
            (!do_postnorm_fin || atomic_load_explicit(&c->fin_done_cnt, memory_order_acquire) >= c->run_mt) &&
            (ith != 0u || (!dma_inflight && dma_next_seq > c->total_seqs))) {
            break;
        }
        hf_a2_lf_pause();
    }

    if (ith == 0u && c->use_hw_dma && dma_cnt > 0u) {
        hf_a2_lf_hw_dma_wait(&dma_cnt);
    }
}

static inline void hf_a2_lf_kick_va_wave(
    hf_a2_lf_ctx_t *c, uint32_t ab, uint32_t tile0, uint32_t n_wt, uint32_t slot_base, uint32_t va_seq
) {
    hf_a2_lf_va_job_t *aj = &c->va_job[ab];
    while (atomic_load_explicit(&aj->state, memory_order_acquire) != 0u) hf_a2_lf_pause();
    for (uint32_t pi = 0u; pi < n_wt; ++pi) {
        atomic_store_explicit(&c->va_tile_ready[ab][pi], 0u, memory_order_relaxed);
        atomic_store_explicit(&aj->tile_rgs_done[pi], 0u, memory_order_relaxed);
    }
    aj->tile0     = tile0;
    aj->n_tiles   = n_wt;
    aj->slot_base = slot_base;
    aj->total_rgs = n_wt << 4;
    atomic_store_explicit(&aj->rgs_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&aj->state, (va_seq << 12), memory_order_release);
}

static void hf_a2_lf_async_hmx_worker(void *arg) {
    hf_a2_lf_ctx_t *c = (hf_a2_lf_ctx_t *)arg;
    const uint32_t base_t  = c->run_tile0;
    const uint32_t run_mt  = c->run_mt;
    const uint32_t n_waves = c->n_waves;
    const uint32_t n_ch    = c->n_chunks;
    const bool     va_pp   = c->va_pp;
    const uint32_t va_half = c->va_half;
    const bool     need_vy_guard = (c->ks_cur + 1u == c->k_splits) &&
                                   (c->topo == HF_A2_LF_TOPO_OUT_91 || c->topo == HF_A2_LF_TOPO_W2_93) &&
                                   (!c->gate_only) && (run_mt > c->slots);
    uint32_t seq    = 1u;
    uint32_t va_seq = 1u;
    uint32_t vc_seq = 1u;
    uint32_t rb     = 0u;

    {
        const uint32_t w0_n = HF_A2_LF_MIN(va_half, run_mt);
        hf_a2_lf_kick_va_wave(c, 0u, base_t, w0_n, 0u, va_seq++);
    }

    for (uint32_t w = 0u; w < n_waves; ++w) {
        const uint32_t tile0     = base_t + w * va_half;
        const uint32_t tile1     = HF_A2_LF_MIN(tile0 + va_half, base_t + run_mt);
        const uint32_t n_wt      = tile1 - tile0;
        const uint32_t cur_ab    = va_pp ? (w & 1u) : 0u;
        const uint32_t slot_base = cur_ab ? va_half : 0u;
        bool next_va_kicked      = false;

        if (!va_pp && w > 0u) {
            hf_a2_lf_kick_va_wave(c, 0u, tile0, n_wt, 0u, va_seq++);
        }

        for (uint32_t ch = 0u; ch < n_ch; ++ch) {
            const uint32_t n0      = ch * c->bn;
            const uint32_t bn_cur  = HF_A2_LF_MIN(c->bn, c->nt - n0);
            const uint32_t cur_seq = seq++;
            const uint32_t bb      = (cur_seq - 1u) & 1u;

            if (va_pp && !next_va_kicked && (w + 1u < n_waves) &&
                atomic_load_explicit(&c->va_job[cur_ab].state, memory_order_acquire) == 0u) {
                const uint32_t nt0 = base_t + (w + 1u) * va_half;
                const uint32_t nt1 = HF_A2_LF_MIN(nt0 + va_half, base_t + run_mt);
                const uint32_t nab = cur_ab ^ 1u;
                hf_a2_lf_kick_va_wave(c, nab, nt0, nt1 - nt0, nab ? va_half : 0u, va_seq++);
                next_va_kicked = true;
            }

            while (atomic_load_explicit(&c->wb_ready[bb], memory_order_acquire) != cur_seq) {
                hf_a2_lf_pause();
            }

            uint32_t pi = 0u;
            while (pi < n_wt) {
                const uint32_t tile_mb = tile0 + pi;
                if (ch == 0u) {
                    while (atomic_load_explicit(&c->va_tile_ready[cur_ab][pi], memory_order_acquire) == 0u) {
                        hf_a2_lf_pause();
                    }
                    if (need_vy_guard) {
                        const uint32_t sl = (uint32_t)c->slot_lut[tile_mb];
                        while (tile_mb > atomic_load_explicit(&c->vy_slot_allowed_tile[sl], memory_order_acquire)) {
                            hf_a2_lf_pause();
                        }
                    }
                }
                const bool is_4b = (!c->use_2bank) ||
                                   (atomic_load_explicit(&c->tile_exact32[tile_mb], memory_order_relaxed) != 0u);
                const uint32_t max_cnt = (ch == 0u && pi == 0u) ? HF_A2_LF_MIN(2u, c->vc_m) : c->vc_m;
                uint32_t cnt = 1u;
                while (cnt < max_cnt && (pi + cnt) < n_wt) {
                    const uint32_t t_next = tile0 + pi + cnt;
                    if (ch == 0u) {
                        if (atomic_load_explicit(&c->va_tile_ready[cur_ab][pi + cnt], memory_order_acquire) == 0u) {
                            break;
                        }
                        if (need_vy_guard) {
                            const uint32_t sl_n = (uint32_t)c->slot_lut[t_next];
                            if (t_next > atomic_load_explicit(&c->vy_slot_allowed_tile[sl_n], memory_order_acquire)) {
                                break;
                            }
                        }
                    }
                    const bool next_4b = (!c->use_2bank) ||
                                         (atomic_load_explicit(&c->tile_exact32[t_next], memory_order_relaxed) != 0u);
                    if (next_4b != is_4b) break;
                    cnt++;
                }

                while (atomic_load_explicit(&c->vc_ring[rb].state, memory_order_acquire) != 0u) {
                    hf_a2_lf_pause();
                }

                hf_a2_lf_hmx_exec_microbatch(c, slot_base + pi, cnt, bn_cur, bb, rb, is_4b);
                hf_a2_lf_syncht();

                hf_a2_lf_vc_job_t *vj = &c->vc_ring[rb];
                vj->tile0       = tile_mb;
                vj->cnt         = cnt;
                vj->total_units = cnt * 8u;
                vj->n0          = n0;
                vj->bn_cur      = bn_cur;
                vj->rb          = rb;
                vj->is_4b       = is_4b ? 1u : 0u;
                atomic_store_explicit(&vj->rgs_done, 0u, memory_order_relaxed);
                atomic_store_explicit(&vj->state, ((vc_seq++) << 12), memory_order_release);
                rb ^= 1u;
                pi += cnt;
            }

            atomic_store_explicit(&c->hmx_done_seq, cur_seq, memory_order_release);
        }

        if (va_pp && !next_va_kicked && (w + 1u < n_waves)) {
            const uint32_t nt0 = base_t + (w + 1u) * va_half;
            const uint32_t nt1 = HF_A2_LF_MIN(nt0 + va_half, base_t + run_mt);
            const uint32_t nab = cur_ab ^ 1u;
            hf_a2_lf_kick_va_wave(c, nab, nt0, nt1 - nt0, nab ? va_half : 0u, va_seq++);
        }
        atomic_store_explicit(&c->hmx_wave_done, w + 1u, memory_order_release);
    }

    atomic_store_explicit(&c->hmx_all_done, 1u, memory_order_release);
}

static void hf_a2_lf_coop_pack_wave(uint32_t ith, uint32_t nth, void *arg) {
    hf_a2_lf_ctx_t *c = (hf_a2_lf_ctx_t *)arg;
    const uint32_t n_tiles = c->cur_w_end - c->cur_w_base;
    const uint32_t n_rgs   = n_tiles << 4;
    for (uint32_t u = ith; u < n_rgs; u += nth) {
        const uint32_t pi = u >> 4;
        const uint32_t rg = u & 15u;
        hf_a2_lf_pack_one_rg(c, ith, pi, c->cur_w_base + pi, rg);
    }
    hf_a2_lf_syncht();
}

static void hf_a2_lf_coop_decode_chunk(uint32_t ith, uint32_t nth, void *arg) {
    const hf_a2_lf_ctx_t *c = (const hf_a2_lf_ctx_t *)arg;
    const hf_a2_lf_dec_job_t *dj = &c->dec_job[c->cur_b_buf];
    const HVX_Vector v_lut      = *(const HVX_Vector *)c->lut_hvx;
    const HVX_Vector v_scalelut = *(const HVX_Vector *)c->scalelut_hvx;
    for (uint32_t i = ith; i < dj->n_segs; i += nth) {
        const hf_a2_lf_dec_seg_t *s = &dj->segs[i];
        hf_a2_lf_decode_segment(c->weight_fmt, s->dst_i8, s->src_nib, s->src_sf,
                                s->n_tiles, v_lut, v_scalelut);
    }
    hf_a2_lf_syncht();
}

static void hf_a2_lf_coop_bake_chunk(uint32_t ith, uint32_t nth, void *arg) {
    const hf_a2_lf_ctx_t *c = (const hf_a2_lf_ctx_t *)arg;
    const uint32_t n0  = c->cur_ch * c->bn;
    const uint32_t bn  = c->cur_bn;
    const uint32_t tot = c->nw * bn;
    for (uint32_t u = ith; u < tot; u += nth) {
        const uint32_t m_idx = (c->nw == 2u && u >= bn) ? 1u : 0u;
        const uint32_t j     = u - m_idx * bn;
        if (!c->use_prebaked_vh[m_idx]) {
            const uint32_t col0 = (n0 + j) << 5;
            hf_a2_lf_hvx_bake_2bank_bias_col(
                c->vb[c->cur_b_buf][m_idx] + (size_t)j * ((size_t)c->kt_sub << 10),
                c->kt_sub, c->col_scale[m_idx] + col0,
                c->vh[c->cur_b_buf][m_idx] + ((size_t)j << 9),
                hf_a2_lf_fb_sc_sh[m_idx] + col0,
                hf_a2_lf_fb_ws_sc[m_idx] + col0,
                hf_a2_lf_fb_wsum[m_idx]  + col0,
                (c->is_protob || c->is_protob_hot64));
        }
    }
}

static void hf_a2_lf_coop_hmx_tile(void *arg) {
    const hf_a2_lf_ctx_t *c = (const hf_a2_lf_ctx_t *)arg;
    hf_a2_lf_hmx_exec_tile(c, c->cur_tile - c->cur_w_base, c->cur_bn,
                           c->cur_b_buf, c->cur_rb, c->cur_is_4b);
}

static void hf_a2_lf_coop_drain_tile(uint32_t ith, uint32_t nth, void *arg) {
    const hf_a2_lf_ctx_t *c = (const hf_a2_lf_ctx_t *)arg;
    const uint32_t n0 = c->cur_ch * c->bn;
    hf_a2_lf_drain_dispatch_rgs(c, n0, c->cur_bn, c->cur_tile, 0u, c->cur_rb, c->cur_is_4b, ith, 16u, nth);
    hf_a2_lf_syncht();
}

static void hf_a2_lf_coop_postnorm_wave(uint32_t ith, uint32_t nth, void *arg) {
    const hf_a2_lf_ctx_t *c = (const hf_a2_lf_ctx_t *)arg;
    for (uint32_t t = c->cur_w_base; t < c->cur_w_end; ++t) {
        hf_a2_lf_postnorm_finalize_tile_sub(c, t, ith, nth);
    }
    hf_a2_lf_syncht();
}

static bool hf_a2_lf_plan_vtcm(hf_a2_lf_ctx_t *c) {
    const size_t vtcm_avail = (c->env->vtcm_size > HF_A2_LF_VTCM_GUARD_B + HF_A2_LF_VTCM_HEADER_B)
                            ? HF_A2_LF_MIN((size_t)c->env->vtcm_size - HF_A2_LF_VTCM_GUARD_B,
                                           (size_t)HF_A2_LF_VTCM_HARD_CAP_B)
                            : 0u;
    if (vtcm_avail <= HF_A2_LF_VTCM_HEADER_B) return false;

    const bool is_qkv       = (c->topo == HF_A2_LF_TOPO_QKV_90);
    const bool is_postnorm  = ((c->topo == HF_A2_LF_TOPO_OUT_91 || c->topo == HF_A2_LF_TOPO_W2_93) && !c->gate_only);
    const bool need_y       = is_postnorm || (c->k_splits > 1u);
    const uint32_t pflags   = hf_v6x_get_plan_flags(c->op);
    const uint32_t f_slots  = hf_v6x_get_force_slots(c->op);
    const uint32_t f_bn     = hf_v6x_get_force_bn(c->op);
    const uint32_t bn_cap   = (c->nw == 2u) ? (HF_A2_LF_MAX_DEC_SEGS >> 1) : HF_A2_LF_MAX_DEC_SEGS;
    const size_t va_slot_b  = (size_t)c->kt_sub << 11;
    const size_t vy_slot_b  = HF_A2_LF_ALIGN_UP((size_t)64u * (size_t)c->N * 2u, 2048u);
    const bool can_ddr_y    = (!need_y) ||
                              (c->y_stage_f16 != NULL &&
                               ((pflags & HF_V6X_PLAN_FORCE_VY_VTCM) == 0u) &&
                               c->op->va_b2 != c->op->va_c &&
                               c->op->va_b2 != c->op->va_b3);
    const size_t y_slot_raw = (size_t)64u * (size_t)c->N * 2u;
    const uint32_t ddr_y_max_sl = (need_y && c->op->size_b2 != 0u)
                                ? hf_a2_lf_udiv32(c->op->size_b2, (uint32_t)y_slot_raw)
                                : HF_A2_LF_MAX_SLOTS;

    uint32_t bn_cands[8];
    uint32_t n_cands = 0u;
    if (f_bn != 0u) {
        uint32_t b = HF_A2_LF_MIN(c->nt, HF_A2_LF_MIN(f_bn, bn_cap));
        if (is_qkv) b &= ~3u;
        if (b >= (is_qkv ? 4u : 1u)) bn_cands[n_cands++] = b;
    } else if (is_qkv) {
        const uint32_t qc[2] = { 8u, 4u };
        for (uint32_t i = 0u; i < 2u; ++i) {
            if (qc[i] <= c->nt && qc[i] <= bn_cap) bn_cands[n_cands++] = qc[i];
        }
    } else if (c->nw == 2u) {
        const uint32_t fc[3] = { 4u, 2u, 1u };
        for (uint32_t i = 0u; i < 3u; ++i) {
            if (fc[i] <= c->nt && fc[i] <= bn_cap) bn_cands[n_cands++] = fc[i];
        }
    } else {
        const uint32_t dc[6] = { 12u, 10u, 8u, 6u, 4u, 2u };
        for (uint32_t i = 0u; i < 6u; ++i) {
            if (dc[i] <= c->nt && dc[i] <= bn_cap) bn_cands[n_cands++] = dc[i];
        }
        if (n_cands == 0u || (c->nt & 1u) != 0u) {
            bn_cands[n_cands++] = 1u;
        }
    }
    if (n_cands == 0u) bn_cands[n_cands++] = HF_A2_LF_MIN(c->nt, bn_cap);

    const uint64_t hmx_us     = ((uint64_t)c->mt * (uint64_t)c->nt * (uint64_t)c->kt_sub * (uint64_t)c->nw * 17ULL) >> 12;
    const uint64_t dec_scale  = (HF_A2_LF_NHVX < 8u) ? 36ULL : 28ULL;
    const uint64_t dec_w_us   = ((uint64_t)c->nt * (uint64_t)c->kt_sub * (uint64_t)c->nw * dec_scale) >> 10;
    const uint64_t y_ddr_us   = ((uint64_t)c->M * (uint64_t)c->N * 2ULL * 3ULL) >> 17;

    bool     best_ok    = false;
    uint64_t best_cost  = ~0ULL;
    uint32_t best_waves = 0xFFFFFFFFu;
    uint32_t best_sl    = 0u, best_bn = 1u, best_vcm = 1u;
    bool     best_vy    = false;
    size_t   best_vb = 0u, best_vsf = 0u, best_vh = 0u, best_vc = 0u;

    for (uint32_t vy_try = need_y ? 1u : 0u; ; ) {
        const bool use_vy = (vy_try != 0u);
        for (uint32_t ci = 0u; ci < n_cands; ++ci) {
            const uint32_t bn = bn_cands[ci];
            const size_t vb_one  = HF_A2_LF_ALIGN_UP((size_t)bn * (size_t)c->kt_sub * 1024u, 2048u);
            const size_t vsf_one = c->is_dualplane
                                 ? HF_A2_LF_ALIGN_UP((size_t)bn * (size_t)c->kt_sub * (size_t)c->sf_b_tile, 2048u)
                                 : 0u;
            const size_t vh_one  = HF_A2_LF_ALIGN_UP((size_t)bn * 512u, 2048u);
            const uint32_t vcm_cands[3] = { 4u, 2u, 1u };
            for (uint32_t vi = 0u; vi < 3u; ++vi) {
                const uint32_t vcm    = vcm_cands[vi];
                const size_t   vc_one = HF_A2_LF_ALIGN_UP((size_t)vcm * (size_t)bn * 8192u, 2048u);
                const size_t   fixed  = HF_A2_LF_VTCM_HEADER_B
                                      + 2u * (size_t)c->nw * (vb_one + vsf_one + vh_one)
                                      + (size_t)HF_A2_LF_VC_DEPTH * (size_t)c->nw * vc_one;
                if (fixed >= vtcm_avail) continue;
                const size_t per_sl = va_slot_b + (use_vy ? vy_slot_b : 0u);
                uint32_t sl = hf_a2_lf_udiv32((uint32_t)(vtcm_avail - fixed), (uint32_t)per_sl);
                if (!use_vy && need_y && sl > ddr_y_max_sl) sl = ddr_y_max_sl;
                if (f_slots != 0u && sl > f_slots) sl = f_slots;
                if (sl > c->mt) sl = c->mt;
                if (sl > HF_A2_LF_MAX_SLOTS) sl = HF_A2_LF_MAX_SLOTS;
                if (sl < 1u) continue;

                const uint32_t nw     = hf_a2_lf_udiv32(c->mt + sl - 1u, sl);
                const uint32_t eff_sl = hf_a2_lf_udiv32(c->mt + nw - 1u, nw);
                const uint32_t eff_vm = HF_A2_LF_MIN(vcm, eff_sl);
                const uint32_t n_ch   = hf_a2_lf_udiv32(c->nt + bn - 1u, bn);
                const uint64_t dec_us = (uint64_t)nw * dec_w_us;
                const uint64_t body   = (dec_us > hmx_us) ? dec_us : hmx_us;
                const uint64_t ch_ovh = (uint64_t)nw * (uint64_t)n_ch * ((bn < 4u) ? 6ULL : 3ULL);
                const uint64_t vm_pen = (eff_vm == 1u && eff_sl > 1u) ? 400ULL : 0ULL;
                const uint64_t cost   = body + ch_ovh + vm_pen + (use_vy || !need_y ? 0ULL : y_ddr_us);
                const bool bn_ev_cur  = ((bn & 1u) == 0u);
                const bool bn_ev_best = ((best_bn & 1u) == 0u);

                bool better = !best_ok;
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
                    best_ok    = true;
                    best_cost  = cost;
                    best_waves = nw;
                    best_sl    = eff_sl;
                    best_bn    = bn;
                    best_vcm   = eff_vm;
                    best_vy    = use_vy;
                    best_vb    = vb_one;
                    best_vsf   = vsf_one;
                    best_vh    = vh_one;
                    best_vc    = HF_A2_LF_ALIGN_UP((size_t)eff_vm * (size_t)bn * 8192u, 2048u);
                }
            }
        }
        if (vy_try == 0u || !can_ddr_y) break;
        vy_try = 0u;
    }

    if (!best_ok) return false;

    c->slots       = best_sl;
    c->bn          = best_bn;
    c->vc_m        = best_vcm;
    c->n_chunks    = hf_a2_lf_udiv32(c->nt + best_bn - 1u, best_bn);
    c->va_pp       = false;
    c->va_half     = best_sl;
    c->n_waves     = best_waves;
    c->total_seqs  = c->n_waves * c->n_chunks;
    c->use_vy_vtcm = best_vy;
    c->va_slot_b   = va_slot_b;
    c->vy_slot_b   = vy_slot_b;
    c->vb_one_b    = best_vb;
    c->vsf_one_b   = best_vsf;
    c->vh_one_b    = best_vh;
    c->vc_one_b    = best_vc;

    uint8_t *vtcm = (uint8_t *)HF_A2_LF_ALIGN_UP((uintptr_t)c->env->vtcm_base, 2048u);
    c->vs0 = vtcm; c->vs1 = vtcm + 256u; c->vs2 = vtcm + 512u; c->vs3 = vtcm + 768u;
    uint8_t *p = vtcm + HF_A2_LF_VTCM_HEADER_B;
    c->va = p; p += (size_t)best_sl * va_slot_b;
    if (c->use_vy_vtcm) { c->vy = p; p += (size_t)best_sl * vy_slot_b; }
    for (uint32_t b = 0u; b < 2u; ++b)
        for (uint32_t m = 0u; m < c->nw; ++m) { c->vb[b][m] = p; p += best_vb; }
    if (best_vsf != 0u) {
        for (uint32_t b = 0u; b < 2u; ++b)
            for (uint32_t m = 0u; m < c->nw; ++m) { c->vsf[b][m] = p; p += best_vsf; }
    }
    for (uint32_t b = 0u; b < 2u; ++b)
        for (uint32_t m = 0u; m < c->nw; ++m) { c->vh[b][m] = p; p += best_vh; }
    for (uint32_t b = 0u; b < HF_A2_LF_VC_DEPTH; ++b)
        for (uint32_t m = 0u; m < c->nw; ++m) { c->vc[b][m] = p; p += best_vc; }
    c->vtcm_used = (size_t)(p - vtcm);
    {
        uint32_t cur_sl = 0u;
        for (uint32_t t = 0u; t < c->mt; ++t) {
            c->slot_lut[t] = (uint8_t)cur_sl;
            if (++cur_sl == best_sl) cur_sl = 0u;
        }
    }
    return (c->vtcm_used <= vtcm_avail && c->vtcm_used <= HF_A2_LF_VTCM_HARD_CAP_B);
}

static inline void hf_a2_lf_select_ks_vh_ptrs(hf_a2_lf_ctx_t *c, uint32_t ks) {
    const bool need_pb128 = (c->is_protob || c->is_protob_hot64);
    for (uint32_t m = 0u; m < c->nw; ++m) {
        const bool vh_ok = c->vh_view[m].valid && (!need_pb128 || c->vh_view[m].protob_safe128);
        if (c->k_splits == 1u && vh_ok) {
            c->use_prebaked_vh[m] = true;
            c->cur_vh_ddr[m]      = c->vh_view[m].vh_full;
            c->cur_sc_sh[m]       = c->vh_view[m].sc_sh_full;
            c->cur_ws_sc[m]       = c->vh_view[m].ws_sc_full;
            c->cur_wsum[m]        = c->vh_view[m].wsum_full;
        } else if (c->k_splits == 2u && vh_ok && c->vh_view[m].has_ksplit2) {
            c->use_prebaked_vh[m] = true;
            c->cur_vh_ddr[m]      = c->vh_view[m].vh_ks[ks];
            c->cur_sc_sh[m]       = c->vh_view[m].sc_sh_ks[ks];
            c->cur_ws_sc[m]       = c->vh_view[m].ws_sc_ks[ks];
            c->cur_wsum[m]        = c->vh_view[m].wsum_ks[ks];
        } else {
            c->use_prebaked_vh[m] = false;
            c->cur_vh_ddr[m]      = NULL;
            c->cur_sc_sh[m]       = hf_a2_lf_fb_sc_sh[m];
            c->cur_ws_sc[m]       = hf_a2_lf_fb_ws_sc[m];
            if (c->k_splits == 1u && m == 0u && c->op->va_wsum != 0u) {
                c->cur_wsum[m] = (const int32_t *)(uintptr_t)c->op->va_wsum;
            } else if (c->k_splits == 1u && m == 1u && c->op->va_b2 != 0u &&
                       (c->topo == HF_A2_LF_TOPO_FFN_92 || c->topo == HF_A2_LF_TOPO_OP23)) {
                c->cur_wsum[m] = (const int32_t *)(uintptr_t)c->op->va_b2;
            } else {
                c->cur_wsum[m] = hf_a2_lf_fb_wsum[m];
            }
        }
    }
}

static int hf_a2_lf_run_megatile(hf_a2_lf_ctx_t *c, hf_op_stats_t *st) {
    if (!hf_a2_lf_plan_vtcm(c)) return -210;
    hf_a2_lf_hmx_init_scale_int(c->vs0, 0u);
    hf_a2_lf_hmx_init_scale_int(c->vs1, 8u);
    hf_a2_lf_hmx_init_scale_int(c->vs2, 16u);
    hf_a2_lf_hmx_init_scale_int(c->vs3, 24u);
    hf_a2_lf_dccleaninva_range(c->vs0, 1024u);
    hf_a2_lf_dccleaninva_range(c->lut_hvx, sizeof(c->lut_hvx));
    hf_a2_lf_dccleaninva_range(c->scalelut_hvx, sizeof(c->scalelut_hvx));
    hf_a2_lf_syncht();

    for (uint32_t t = 0u; t < c->mt; ++t) {
        atomic_store_explicit(&c->tile_exact32[t], 0u, memory_order_relaxed);
    }
    if ((c->topo == HF_A2_LF_TOPO_OUT_91 || c->topo == HF_A2_LF_TOPO_W2_93) && !c->gate_only) {
        for (uint32_t b = 0u; b < HF_A2_LF_VC_DEPTH; ++b) {
            memset(hf_a2_lf_row_sq[b], 0, (size_t)c->M * sizeof(float));
        }
    }
    if ((c->topo == HF_A2_LF_TOPO_FFN_92 || c->topo == HF_A2_LF_TOPO_OP23) && c->out_bf16_rot) {
        for (uint32_t b = 0u; b < HF_A2_LF_VC_DEPTH; ++b) {
            for (uint32_t r = 0u; r < c->M; ++r) {
                hf_a2_lf_mm_min[b][r] =  1e30f;
                hf_a2_lf_mm_max[b][r] = -1e30f;
            }
        }
    }

#if defined(HF_ON_QURT)
    const bool run_async_3rail = (!c->force_coop) &&
                                 (c->env->hmx_start != NULL) &&
                                 (c->env->hmx_wait  != NULL);
#else
    const bool run_async_3rail = false;
#endif

    if (run_async_3rail) {
        const uint32_t outer_step = (c->k_splits > 1u) ? c->slots : c->mt;
        for (uint32_t t_base = 0u; t_base < c->mt; t_base += outer_step) {
            const uint32_t t_cnt = HF_A2_LF_MIN(outer_step, c->mt - t_base);
            c->run_tile0  = t_base;
            c->run_mt     = t_cnt;
            c->n_waves    = hf_a2_lf_udiv32(t_cnt + c->va_half - 1u, c->va_half);
            c->total_seqs = c->n_waves * c->n_chunks;
            for (uint32_t ks = 0u; ks < c->k_splits; ++ks) {
                c->ks_cur = ks;
                c->k_off  = ks * c->k_sub;
                hf_a2_lf_select_ks_vh_ptrs(c, ks);

                atomic_store_explicit(&c->dma_ready_ch,  0u, memory_order_relaxed);
                atomic_store_explicit(&c->wb_ready[0],   0u, memory_order_relaxed);
                atomic_store_explicit(&c->wb_ready[1],   0u, memory_order_relaxed);
                atomic_store_explicit(&c->hmx_done_seq,  0u, memory_order_relaxed);
                atomic_store_explicit(&c->hmx_wave_done, 0u, memory_order_relaxed);
                atomic_store_explicit(&c->hmx_all_done,  0u, memory_order_relaxed);
                atomic_store_explicit(&c->fin_ready_cnt, 0u, memory_order_relaxed);
                atomic_store_explicit(&c->fin_done_cnt,  0u, memory_order_relaxed);
                for (uint32_t b = 0u; b < 2u; ++b) {
                    atomic_store_explicit(&c->dec_job[b].state,      0u, memory_order_relaxed);
                    atomic_store_explicit(&c->dec_job[b].bake_state, 0u, memory_order_relaxed);
                    atomic_store_explicit(&c->va_job[b].state,       0u, memory_order_relaxed);
                }
                for (uint32_t rb = 0u; rb < HF_A2_LF_VC_DEPTH; ++rb) {
                    atomic_store_explicit(&c->vc_ring[rb].state, 0u, memory_order_relaxed);
                }
                for (uint32_t sl = 0u; sl < c->slots; ++sl) {
                    atomic_store_explicit(&c->vy_slot_allowed_tile[sl], t_base + sl, memory_order_relaxed);
                }
                for (uint32_t t = t_base; t < t_base + t_cnt; ++t) {
                    atomic_store_explicit(&c->tile_ch_done[t],   0u, memory_order_relaxed);
                    atomic_store_explicit(&c->tile_fin_state[t], 4u, memory_order_relaxed);
                    atomic_store_explicit(&c->tile_fin_done[t],  0u, memory_order_relaxed);
                }
                hf_a2_lf_syncht();

                c->env->hmx_start(c->env, hf_a2_lf_async_hmx_worker, c);
                c->env->run_hvx(c->env, hf_a2_lf_async_hvx_worker, c);
                c->env->hmx_wait(c->env);
            }
        }
    } else {

        for (uint32_t w_base = 0u; w_base < c->mt; w_base += c->slots) {
            c->cur_w_base = w_base;
            c->cur_w_end  = HF_A2_LF_MIN(w_base + c->slots, c->mt);
            for (uint32_t ks = 0u; ks < c->k_splits; ++ks) {
                c->ks_cur = ks;
                c->k_off  = ks * c->k_sub;
                hf_a2_lf_select_ks_vh_ptrs(c, ks);

                uint64_t tp0 = hf_a2_lf_sim_pcycles();
                c->env->run_hvx(c->env, hf_a2_lf_coop_pack_wave, c);
                c->sim_pack_cy += (hf_a2_lf_sim_pcycles() - tp0);

                for (uint32_t ch = 0u; ch < c->n_chunks; ++ch) {
                    const uint32_t b_cur  = ch & 1u;
                    const uint32_t bn_cur = HF_A2_LF_MIN(c->bn, c->nt - ch * c->bn);
                    c->cur_ch    = ch;
                    c->cur_bn    = bn_cur;
                    c->cur_b_buf = b_cur;

                    uint32_t dma_cnt = 0u, n_dec = 0u;
                    uint64_t td0 = hf_a2_lf_sim_pcycles();
                    hf_a2_lf_dma_kick_chunk(c, ch, b_cur, &dma_cnt, false, c->dec_job[b_cur].segs, &n_dec);
                    c->sim_dma_cy += (hf_a2_lf_sim_pcycles() - td0);
                    c->dec_job[b_cur].n_segs = n_dec;

                    uint64_t tdec0 = hf_a2_lf_sim_pcycles();
                    c->env->run_hvx(c->env, hf_a2_lf_coop_decode_chunk, c);
                    c->sim_dec_cy += (hf_a2_lf_sim_pcycles() - tdec0);

                    if (c->use_2bank && ((!c->use_prebaked_vh[0]) || (c->nw == 2u && !c->use_prebaked_vh[1]))) {
                        uint64_t tb0 = hf_a2_lf_sim_pcycles();
                        c->env->run_hvx(c->env, hf_a2_lf_coop_bake_chunk, c);
                        c->sim_bake_cy += (hf_a2_lf_sim_pcycles() - tb0);
                    } else if (!c->use_2bank &&
                               ((!c->use_prebaked_vh[0] && c->cur_wsum[0] == hf_a2_lf_fb_wsum[0]) ||
                                (c->nw == 2u && !c->use_prebaked_vh[1] && c->cur_wsum[1] == hf_a2_lf_fb_wsum[1]))) {
                        uint64_t tb0 = hf_a2_lf_sim_pcycles();
                        c->env->run_hvx(c->env, hf_a2_lf_coop_bake_chunk, c);
                        c->sim_bake_cy += (hf_a2_lf_sim_pcycles() - tb0);
                    }

                    for (uint32_t tile = c->cur_w_base; tile < c->cur_w_end; ++tile) {
                        c->cur_tile  = tile;
                        c->cur_rb    = tile & 1u;
                        c->cur_is_4b = (!c->use_2bank) ||
                                       (atomic_load_explicit(&c->tile_exact32[tile], memory_order_relaxed) != 0u);
                        uint64_t th0 = hf_a2_lf_sim_pcycles();
                        if (c->env->run_hmx) c->env->run_hmx(c->env, hf_a2_lf_coop_hmx_tile, c);
                        else                 hf_a2_lf_coop_hmx_tile(c);
                        c->sim_hmx_cy += (hf_a2_lf_sim_pcycles() - th0);

                        uint64_t te0 = hf_a2_lf_sim_pcycles();
                        c->env->run_hvx(c->env, hf_a2_lf_coop_drain_tile, c);
                        c->sim_epi_cy += (hf_a2_lf_sim_pcycles() - te0);
                    }
                }
            }
            if ((c->topo == HF_A2_LF_TOPO_OUT_91 || c->topo == HF_A2_LF_TOPO_W2_93) && !c->gate_only) {
                uint64_t tf0 = hf_a2_lf_sim_pcycles();
                c->env->run_hvx(c->env, hf_a2_lf_coop_postnorm_wave, c);
                c->sim_epi_cy += (hf_a2_lf_sim_pcycles() - tf0);
            }
        }
        if ((c->topo == HF_A2_LF_TOPO_FFN_92 || c->topo == HF_A2_LF_TOPO_OP23) &&
            c->out_bf16_rot && c->out_row_minmax) {
            for (uint32_t r = 0u; r < c->M; ++r) {
                float mn = hf_a2_lf_mm_min[0][r], mx = hf_a2_lf_mm_max[0][r];
                for (uint32_t b = 1u; b < HF_A2_LF_VC_DEPTH; ++b) {
                    if (hf_a2_lf_mm_min[b][r] < mn) mn = hf_a2_lf_mm_min[b][r];
                    if (hf_a2_lf_mm_max[b][r] > mx) mx = hf_a2_lf_mm_max[b][r];
                }
                c->out_row_minmax[2u * r + 0u] = mn;
                c->out_row_minmax[2u * r + 1u] = mx;
            }
        }
    }

    if (st) {
        st->rc          = 0;
        st->arch_used   = HF_A2_LF_TARGET_ARCH;
        st->route_taken = c->op->op_id;
        st->feat_used   = HF_FEAT_V6X_MEGATILE | HF_FEAT_HMX_INT8 | HF_FEAT_HVX_FWHT32_0Q
                        | ((c->is_2lvl || c->is_dualplane) ? (HF_FEAT_NF4_2L_KH32 | HF_FEAT_HVX_VLUT32_2LVL)
                                                           : (HF_FEAT_V6X_NF4_VLUT32 | HF_FEAT_HVX_VLUT32_1LVL))
                        | (c->is_dualplane ? HF_FEAT_HWDEC_FP4_A1A2A3 : 0u)
                        | ((c->is_protob || c->is_protob_hot64) ? HF_FEAT_NF4_2L_PROTOB : 0u)
                        | (c->use_2bank ? HF_FEAT_V6X_HMX_HW_BIAS : 0u);
        st->ops_done    = 2ULL * (uint64_t)c->M * (uint64_t)c->N * (uint64_t)c->K * (uint64_t)c->nw
                        + ((c->is_protob || c->is_protob_hot64)
                           ? (2ULL * (uint64_t)c->M * (uint64_t)c->N * (uint64_t)c->k_hot) : 0ULL);
        st->bytes_moved = c->weight_ddr_bytes;
        st->extra[0]    = ((c->slots * 64u) & 0xFFFFu) | ((c->bn & 0xFFFFu) << 16);
        st->extra[1]    = (c->n_waves & 0xFFFFu) | ((c->k_splits & 0xFFFFu) << 16);
        st->extra[2]    = (c->use_vy_vtcm ? 1u : 0u)
                        | (c->use_prebaked_vh[0] ? (1u << 1) : 0u)
                        | (c->use_2bank ? (1u << 12) : 0u)
                        | ((c->k_hot & 0xFFu) << 16);
        st->extra[3]    = (uint32_t)c->vtcm_used;
    }
    return HF_A2_LF_DISPATCH_OK;
}

static inline bool hf_a2_lf_is_preswizzled_lut256(const uint8_t *p, uint32_t sz) {
    if (!p || sz < 256u) return false;
    if (sz == 256u) return true;
    uint32_t nz_even = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        if (p[128u + 2u * i] != 0u) ++nz_even;
        if (p[128u + 2u * i + 1u] != 0u) return false;
    }
    for (uint32_t i = 32u; i < 128u; ++i) {
        if (p[128u + i] != 0u) return false;
    }
    return (nz_even >= 8u);
}

static inline bool hf_a2_lf_can_handle_op(const hf_op_desc_t *op) {
    if (!op || !hf_nf4_is_any_fmt(op->weight_fmt)) return false;
    return hf_op_is_v6x(op->op_id)
        || (op->op_id == HF_OP_FFN_GATE_UP_FUSED)
        || (op->op_id == HF_OP_GEMM_HETERO);
}

static int hf_a2_lf_try_v6x_dispatch_stats(hf_env_t *env, const hf_op_desc_t *op, hf_op_stats_t *st) {
    if (!env || !op) return -200;
    if (!hf_a2_lf_can_handle_op(op)) return HF_A2_LF_DISPATCH_PASSTHROUGH;
    if (!env->vtcm_base || !env->run_hvx || env->n_hvx == 0u || env->n_hvx > HF_A2_LF_MAX_W) return -201;

    const bool is_op23 = (op->op_id == HF_OP_FFN_GATE_UP_FUSED);
    const uint32_t M   = op->m;
    const uint32_t N   = (is_op23 && op->h_mid != 0u) ? op->h_mid : op->n;
    const uint32_t K   = op->k;
    if (!M || !N || !K || M > HF_A2_LF_MAX_ROWS || N > HF_A2_LF_MAX_N || K > HF_A2_LF_MAX_K) return -202;
    if ((N & 31u) != 0u || (K & 127u) != 0u) return -203;
    if (!op->va_a || !op->va_b || !op->va_scale || !op->va_c) return -204;

    hf_a2_lf_ctx_t *c = &hf_a2_lf_gctx;
    memset(c, 0, sizeof(*c));
    c->env          = env;
    c->op           = op;
    c->M            = M;
    c->N            = N;
    c->K            = K;
    c->mt           = (M + 63u) >> 6;
    c->nt           = N >> 5;
    c->kt           = K >> 5;
    c->nw           = 1u;
    c->k_splits     = 1u;
    c->weight_fmt   = op->weight_fmt;
    c->is_dualplane = hf_hwdec_is_dualplane_fmt(op->weight_fmt);
    c->sf_b_tile    = hf_hwdec_sf_bytes_per_tile(op->weight_fmt);
    c->is_protob    = hf_nf4_is_protob_fmt(op->weight_fmt);
    c->is_2lvl      = c->is_protob || hf_nf4_is_2lvl_fmt(op->weight_fmt);
    c->use_h32      = (op->rot_mode == HF_ROT_FWHT32);
    c->use_swap     = ((op->flags & HF_FLAG_USE_SWAPACC) != 0u);
    c->use_2bank    = ((hf_v6x_get_plan_flags(op) & HF_V6X_PLAN_FORCE_4BANK) == 0u);
    c->force_coop   = ((hf_v6x_get_plan_flags(op) & HF_V6X_PLAN_FORCE_COOP) != 0u);
    c->a_is_f32     = ((op->flags & HF_FLAG_A_IS_F32) != 0u);
#if defined(HF_ON_QURT)
    c->use_hw_dma   = ((op->flags & HF_FLAG_USE_DMA_B) != 0u);
#else
    c->use_hw_dma   = false;
#endif
    c->w_src[0]     = (const uint8_t *)(uintptr_t)op->va_b;
    c->col_scale[0] = (const float *)(uintptr_t)op->va_scale;

    hf_hwdec_prep_hvx_scalelut16(c->scalelut_hvx, NULL);
    if (op->va_lut != 0u &&
        hf_a2_lf_is_preswizzled_lut256((const uint8_t *)(uintptr_t)op->va_lut, op->size_lut)) {
        memcpy(c->lut_hvx,      (const void *)(uintptr_t)op->va_lut, 128u);
        memcpy(c->scalelut_hvx, (const uint8_t *)(uintptr_t)op->va_lut + 128u, 128u);
    } else if (c->is_2lvl || hf_hwdec_is_free128_dualplane(op->weight_fmt)) {
        const int8_t *cb128 = (op->va_lut != 0u && (op->size_lut == 0u || op->size_lut >= 128u))
                            ? (const int8_t *)(uintptr_t)op->va_lut : NULL;
        hf_nf4_2l_prep_hvx_lut128(c->lut_hvx, cb128);
    } else if (hf_hwdec_is_mulscale_dualplane(op->weight_fmt)) {
        const int8_t *def_cb16 = (op->weight_fmt == HF_FMT_HWDEC_MULSCALE4_G8)
                               ? HF_NF4_2L_CANONICAL_CB16 : HF_NVFP4_E2M1_CANONICAL_CB16;
        const int8_t *cb16 = (op->va_lut != 0u && (op->size_lut == 16u || op->size_lut == 32u))
                           ? (const int8_t *)(uintptr_t)op->va_lut : def_cb16;
        hf_nf4_1l_prep_hvx_lut16(c->lut_hvx, cb16);
        if (op->va_lut != 0u && op->size_lut == 32u) {
            hf_hwdec_prep_hvx_scalelut16(c->scalelut_hvx, (const uint8_t *)(uintptr_t)op->va_lut + 16u);
        }
    } else {
        const int8_t *cb16 = (op->va_lut != 0u) ? (const int8_t *)(uintptr_t)op->va_lut : NULL;
        hf_nf4_1l_prep_hvx_lut16(c->lut_hvx, cb16);
    }

    const uint64_t aux0      = hf_desc_get_aux_va0(op);
    const uint64_t aux1      = hf_desc_get_aux_va1(op);
    const bool     x_is_bf16 = ((op->flags & HF_FLAG_V6X_X_IS_BF16) != 0u);
    const bool     pb_hot64  = ((op->flags & HF_FLAG_V6X_PROTOB_HOT64) != 0u);
    const float   *inv_fold  = (((op->flags & HF_FLAG_HAS_FOLD) != 0u) && op->va_fold != 0u)
                             ? (const float *)(uintptr_t)op->va_fold : NULL;
    const float   *op70_w    = NULL;

    switch (op->op_id) {
    case HF_OP_V6X_QKV_FUSED:
        c->topo       = HF_A2_LF_TOPO_QKV_90;
        c->a_is_bf16  = (!c->a_is_f32) && x_is_bf16;
        c->do_op70    = (aux0 != 0u);
        op70_w        = (const float *)(uintptr_t)aux0;
        c->op70_eps   = (op->reserved[6] != 0u) ? hf_a2_lf_u32_to_f32(op->reserved[6]) : 1e-5f;
        c->n_heads    = op->param[0];
        c->q_mul      = (op->param[2] != 0u) ? hf_a2_lf_u32_to_f32(op->param[2]) : 1.0f;
        c->qk_eps     = (op->param[3] != 0u) ? hf_a2_lf_u32_to_f32(op->param[3]) : 1e-6f;
        c->qn_w       = (const float *)(uintptr_t)op->va_scale2;
        c->kn_w       = (const float *)(uintptr_t)op->va_scale3;
        c->pe_cs      = (const float *)(uintptr_t)op->va_fold2;
        c->k_out_f16  = (uint16_t *)(uintptr_t)op->va_b2;
        c->v_out_f16  = (uint16_t *)(uintptr_t)op->va_b3;
        c->qkv_stride = (op->h_mid != 0u) ? op->h_mid : M;
        c->qkv_roff   = hf_desc_get_aux_sz1(op);
        if (!c->n_heads || op->param[1] != 128u || N != 3u * c->n_heads * 128u ||
            !c->qn_w || !c->kn_w || !c->pe_cs || !c->k_out_f16 || !c->v_out_f16) return -205;
        break;

    case HF_OP_V6X_OUT_RES_FUSED:
        c->topo        = HF_A2_LF_TOPO_OUT_91;
        c->gate_only   = ((op->flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u);
        c->x_is_f32    = ((op->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
        c->x_is_bf16   = (!c->x_is_f32) && x_is_bf16;
        c->post_eff_w  = (const float *)(uintptr_t)aux0;
        c->post_eps    = (op->param[0] != 0u) ? hf_a2_lf_u32_to_f32(op->param[0]) : 1e-5f;
        c->y_stage_f16 = (op->va_b2 != 0u) ? (uint16_t *)(uintptr_t)op->va_b2 : NULL;
        if (!op->va_b3 || !c->post_eff_w) return -206;
        break;

    case HF_OP_V6X_FFN_SWIGLU_FUSED:
        c->topo           = HF_A2_LF_TOPO_FFN_92;
        c->nw             = 2u;
        c->a_is_bf16      = (!c->a_is_f32) && x_is_bf16;
        c->do_op70        = (aux0 != 0u);
        op70_w            = (const float *)(uintptr_t)aux0;
        c->op70_eps       = (op->param[0] != 0u) ? hf_a2_lf_u32_to_f32(op->param[0]) : 1e-5f;
        c->w_src[1]       = (const uint8_t *)(uintptr_t)op->va_b3;
        c->col_scale[1]   = (const float *)(uintptr_t)op->va_scale3;
        c->inv_fold_w2    = (op->va_fold2 != 0u) ? (const float *)(uintptr_t)op->va_fold2 : NULL;
        c->out_row_minmax = (aux1 != 0u) ? (float *)(uintptr_t)aux1 : NULL;
        c->out_bf16_rot   = !(((op->flags & HF_FLAG_EXT_C_IS_F16) != 0u) &&
                              ((op->flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) == 0u));
        c->c_is_f16       = !c->out_bf16_rot;
        if (pb_hot64 && op->va_scale2 != 0u) {
            c->is_protob_hot64 = true;
            c->hot_act_ext_f32 = (float *)(uintptr_t)op->va_scale2;
            c->k_hot           = (op->param[1] != 0u) ? op->param[1] : 64u;
            if (c->k_hot > HF_A2_LF_MAX_KHOT || (c->k_hot & 31u) != 0u) return -212;
        }
        if (!c->w_src[1] || !c->col_scale[1]) return -207;
        break;

    case HF_OP_V6X_W2_POSTNORM_FUSED:
        c->topo          = HF_A2_LF_TOPO_W2_93;
        c->a_is_bf16_rot = (!c->a_is_f32) && ((op->flags & HF_FLAG_A_IS_F16_EXPLICIT) == 0u);
        c->a_row_minmax  = (aux1 != 0u) ? (const float *)(uintptr_t)aux1 : NULL;
        c->gate_only     = ((op->flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u);
        c->x_is_f32      = ((op->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
        c->x_is_bf16     = (!c->x_is_f32) && x_is_bf16;
        c->post_eff_w    = (const float *)(uintptr_t)aux0;
        c->post_eps      = (op->param[0] != 0u) ? hf_a2_lf_u32_to_f32(op->param[0]) : 1e-5f;
        c->y_stage_f16   = (op->va_b2 != 0u) ? (uint16_t *)(uintptr_t)op->va_b2 : NULL;
        if (op->param[2] == 2u && (((K >> 1) & 127u) == 0u)) {
            c->k_splits = 2u;
        } else if (op->param[2] == 1u) {
            c->k_splits = 1u;
        } else {
            c->k_splits = 1u;
        }
        if (pb_hot64 && op->va_scale2 != 0u && op->va_scale3 != 0u) {
            c->is_protob_hot64 = true;
            c->hot_act_ext_f32 = (float *)(uintptr_t)op->va_scale2;
            c->hot_w_hf        = (const uint16_t *)(uintptr_t)op->va_scale3;
            c->k_hot           = (op->param[1] != 0u) ? op->param[1] : 64u;
            if (c->k_hot > HF_A2_LF_MAX_KHOT || (c->k_hot & 31u) != 0u) return -213;
        }
        if (!op->va_b3 || !c->post_eff_w) return -208;
        break;

    case HF_OP_FFN_GATE_UP_FUSED:
        c->topo           = HF_A2_LF_TOPO_OP23;
        c->nw             = 2u;
        c->w_src[1]       = (const uint8_t *)(uintptr_t)op->va_b3;
        c->col_scale[1]   = (const float *)(uintptr_t)op->va_scale3;
        c->out_bf16_rot   = ((op->flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) != 0u);
        c->c_is_f16       = (!c->out_bf16_rot) && (((op->flags & HF_FLAG_EXT_C_IS_F16) != 0u) ||
                                                   ((op->flags & HF_FLAG_C_IS_F32) == 0u));
        c->inv_fold_w2    = (aux0 != 0u) ? (const float *)(uintptr_t)aux0 : NULL;
        c->out_row_minmax = (aux1 != 0u) ? (float *)(uintptr_t)aux1 : NULL;
        if (!c->w_src[1] || !c->col_scale[1]) return -209;
        break;

    case HF_OP_GEMM_HETERO:
        c->topo          = HF_A2_LF_TOPO_OP20;
        c->a_is_bf16_rot = ((op->flags & HF_FLAG_A_IS_BF16_ROT) != 0u);
        c->a_row_minmax  = (aux1 != 0u) ? (const float *)(uintptr_t)aux1 : NULL;
        c->c_is_bf16     = ((op->flags & HF_FLAG_C_IS_F32) == 0u) && x_is_bf16;
        c->c_is_f16      = (!c->c_is_bf16) && (((op->flags & HF_FLAG_EXT_C_IS_F16) != 0u) ||
                                               ((op->flags & HF_FLAG_C_IS_F32) == 0u));
        c->y_stage_f16   = (op->va_b2 != 0u) ? (uint16_t *)(uintptr_t)op->va_b2 : NULL;
        if (op->param[2] == 2u && (((K >> 1) & 127u) == 0u)) {
            c->k_splits = 2u;
        }
        break;

    default:
        return HF_A2_LF_DISPATCH_PASSTHROUGH;
    }

    c->k_sub  = (c->k_splits == 2u) ? (K >> 1) : K;
    c->kt_sub = c->k_sub >> 5;

    if (c->do_op70 && op70_w) {
        if (inv_fold) {
            for (uint32_t k = 0u; k < K; ++k) hf_a2_lf_eff_wf[k] = op70_w[k] * inv_fold[k];
            hf_a2_lf_dccleaninva_range(hf_a2_lf_eff_wf, (size_t)K * sizeof(float));
            c->eff_wf = hf_a2_lf_eff_wf;
        } else {
            c->eff_wf = op70_w;
        }
    } else {
        c->eff_wf = inv_fold;
    }

    const hf_nf4_2l_protob_tail_t *pb_tail0 = NULL;
    if (c->nw == 1u && c->topo != HF_A2_LF_TOPO_QKV_90) {
        pb_tail0 = hf_nf4_get_protob_tail_any(c->w_src[0], op->weight_fmt, N, K, op->size_b);
        if (c->is_protob && (!pb_tail0 || pb_tail0->k_hot > HF_A2_LF_MAX_KHOT)) return -211;
        if (pb_tail0 && pb_tail0->k_hot <= HF_A2_LF_MAX_KHOT) {
            const uint8_t *tbase = (const uint8_t *)pb_tail0;
            c->is_protob        = true;
            c->is_protob_hot64  = false;
            c->k_hot            = pb_tail0->k_hot;
            c->protob_zero_base = ((pb_tail0->flags & HF_NF4_PROTOB_F_ZERO_BASE) != 0u);
            c->hot_k_idx        = (const uint16_t *)(tbase + pb_tail0->off_hot_idx);
            c->hot_col_scale    = ((pb_tail0->flags & HF_NF4_PROTOB_F_HAS_COL_SCALE) != 0u && pb_tail0->off_hot_scale != 0u)
                                ? (const float *)(tbase + pb_tail0->off_hot_scale) : NULL;
            c->hot_w_hf         = (const uint16_t *)(tbase + pb_tail0->off_hot_w_hf);
        }
    } else if (c->is_protob) {
        return -211;
    }

    (void)hf_a2_locate_prebaked_vh(c->w_src[0], op->weight_fmt, N, K, op->size_b, pb_tail0, &c->vh_view[0]);
    if (c->nw == 2u) {
        (void)hf_a2_locate_prebaked_vh(c->w_src[1], op->weight_fmt, N, K, op->size_b3, NULL, &c->vh_view[1]);
    }

    return hf_a2_lf_run_megatile(c, st);
}

static inline int hf_a2_lf_try_v6x_dispatch(hf_env_t *env, const hf_op_desc_t *op) {
    return hf_a2_lf_try_v6x_dispatch_stats(env, op, NULL);
}

static inline int hf_a2_lf_try_op23_dispatch(hf_env_t *env, const hf_op_desc_t *op, hf_op_stats_t *st) {
    if (!op || (op->op_id != HF_OP_FFN_GATE_UP_FUSED && op->op_id != HF_OP_GEMM_HETERO)) {
        return HF_A2_LF_DISPATCH_PASSTHROUGH;
    }
    return hf_a2_lf_try_v6x_dispatch_stats(env, op, st);
}

#if defined(HF_A2_LF_PROVIDE_LEGACY_ALIASES) && !defined(HF_NF4_MEGATILE_KERNELS_H)
#define HF_NF4_DISPATCH_OK          HF_A2_LF_DISPATCH_OK
#define HF_NF4_DISPATCH_PASSTHROUGH HF_A2_LF_DISPATCH_PASSTHROUGH
static inline bool hf_nf4_can_handle_op(const hf_op_desc_t *op) {
    return hf_a2_lf_can_handle_op(op);
}
static inline int hf_nf4_try_v6x_dispatch_stats(hf_env_t *env, const hf_op_desc_t *op, hf_op_stats_t *st) {
    return hf_a2_lf_try_v6x_dispatch_stats(env, op, st);
}
static inline int hf_nf4_try_v6x_dispatch(hf_env_t *env, const hf_op_desc_t *op) {
    return hf_a2_lf_try_v6x_dispatch(env, op);
}
static inline int hf_nf4_try_op23_dispatch(hf_env_t *env, const hf_op_desc_t *op, hf_op_stats_t *st) {
    return hf_a2_lf_try_op23_dispatch(env, op, st);
}
#endif

#endif
