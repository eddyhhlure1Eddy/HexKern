#ifndef HF_HWDEC_A1_ZEROBARRIER_H
#define HF_HWDEC_A1_ZEROBARRIER_H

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
#include "hf_ext_plugin_abi.h"
#include "hf_hw_primitives.h"

#define HF_A1ZB_TARGET_ARCH        81u
#define HF_A1ZB_NHVX               8u
#define HF_A1ZB_DMA_CHUNK_B        524288u
#define HF_A1ZB_DMA_RING_CAP       512u

#define HF_A1ZB_VTCM_GUARD_B       16384u
#define HF_A1ZB_VTCM_HARD_CAP_B    (8176u * 1024u)
#define HF_A1ZB_MAX_W              8u
#define HF_A1ZB_MAX_ROWS           8192u
#define HF_A1ZB_MAX_TILES          (HF_A1ZB_MAX_ROWS / 64u)
#define HF_A1ZB_MAX_K              12288u
#define HF_A1ZB_MAX_N              16384u
#define HF_A1ZB_MAX_SLOTS          32u
#define HF_A1ZB_MAX_VC_DEPTH       4u
#define HF_A1ZB_MAX_SEGS           256u
#define HF_A1ZB_JOB_RING_SZ        64u
#define HF_A1ZB_JOB_RING_MASK      (HF_A1ZB_JOB_RING_SZ - 1u)
#define HF_A1ZB_U8_STRIDE          (HF_A1ZB_MAX_K + 128u)

#define HF_A1ZB_DISPATCH_OK          0
#define HF_A1ZB_DISPATCH_PASSTHROUGH 1

#ifndef HF_HWDEC_A1_MAGIC
#define HF_HWDEC_A1_MAGIC          0x4E345748u
#define HF_HWDEC_A1_VER            1u
#endif

#define HF_A1ZB_MIN(a, b)          ((a) < (b) ? (a) : (b))
#define HF_A1ZB_MAX(a, b)          ((a) > (b) ? (a) : (b))
#define HF_A1ZB_ALIGN_UP(x, a)     (((x) + ((a) - 1u)) & ~((a) - 1u))

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t version;
    uint32_t is_2x;
    uint32_t N;
    uint32_t K;
    uint32_t seg_k;
    uint32_t nseg;
    uint32_t off_w;
    uint32_t off_vh;
    uint32_t off_seg_sf16;
    uint32_t off_super_sc;
    uint32_t off_weff_sum;
    uint32_t total_bytes;
    uint32_t reserved[19];
} hf_a1zb_payload_hdr_t;

#if defined(__cplusplus)
static_assert(sizeof(hf_a1zb_payload_hdr_t) == 128u, "hf_a1zb_payload_hdr_t must be 128B");
#else
_Static_assert(sizeof(hf_a1zb_payload_hdr_t) == 128u, "hf_a1zb_payload_hdr_t must be 128B");
#endif

static inline void hf_a1zb_syncht(void) {
    asm volatile("syncht\n" ::: "memory");
}

static inline void hf_a1zb_pause(void) {
    asm volatile("pause(#16)" ::: "memory");
}

static inline void hf_a1zb_pause64(void) {
    asm volatile("pause(#64)" ::: "memory");
}

static inline void hf_a1zb_dccleaninva_range(const void *ptr, size_t bytes) {
    const uintptr_t p0 = (uintptr_t)ptr & ~(uintptr_t)31u;
    const uintptr_t p1 = (uintptr_t)ptr + bytes;
    for (uintptr_t p = p0; p < p1; p += 32u) {
        asm volatile("dccleaninva(%0)\n" :: "r"(p) : "memory");
    }
}

static inline void hf_a1zb_l2fetch_1d(const void *p, uint32_t bytes) {
    if (!bytes) return;
    const uint32_t w = (bytes > 65535u) ? 65535u : bytes;
    const uint64_t ctl = ((uint64_t)w << 32) | ((uint64_t)w << 16) | 1ULL;
    asm volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctl));
}

static inline uint32_t hf_a1zb_f32_to_u32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    return u;
}

static inline float hf_a1zb_u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline bool hf_a1zb_isfinite_f32(float x) {
    return (hf_a1zb_f32_to_u32(x) & 0x7F800000u) != 0x7F800000u;
}

static inline float hf_a1zb_rcp_pos_f32(float x) {
    uint32_t u = hf_a1zb_f32_to_u32(x);
    float y = hf_a1zb_u32_to_f32(0x7EF127EAu - u);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

static inline __attribute__((always_inline)) float hf_a1zb_rsqrtf_exact(float x) {
    if (x <= 1e-30f) x = 1e-30f;
    uint32_t i = 0x5F375A86u - (hf_a1zb_f32_to_u32(x) >> 1);
    float y = hf_a1zb_u32_to_f32(i);
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

static inline uint32_t hf_a1zb_udiv32(uint32_t num, uint32_t den) {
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

static inline uint32_t hf_a1zb_umod32(uint32_t num, uint32_t den) {
    if (den == 0u) return 0u;
    if ((den & (den - 1u)) == 0u) return num & (den - 1u);
    return num - hf_a1zb_udiv32(num, den) * den;
}

typedef struct __attribute__((packed, aligned(4))) {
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
} hf_a1zb_dma_t0_t;

typedef union __attribute__((aligned(32))) {
    hf_a1zb_dma_t0_t t0;
    uint32_t         w[4];
} hf_a1zb_dma_slot_t;

#if defined(__cplusplus)
static_assert(sizeof(hf_a1zb_dma_t0_t) == 16u, "hf_a1zb_dma_t0_t must be 16B");
static_assert(sizeof(hf_a1zb_dma_slot_t) == 32u, "hf_a1zb_dma_slot_t must be 32B");
#else
_Static_assert(sizeof(hf_a1zb_dma_t0_t) == 16u, "hf_a1zb_dma_t0_t must be 16B");
_Static_assert(sizeof(hf_a1zb_dma_slot_t) == 32u, "hf_a1zb_dma_slot_t must be 32B");
#endif

static hf_a1zb_dma_slot_t hf_a1zb_dma_ring[HF_A1ZB_DMA_RING_CAP] __attribute__((aligned(64)));
static hf_a1zb_dma_slot_t hf_a1zb_dma_dummy                      __attribute__((aligned(64)));

static inline void hf_a1zb_hw_dma_begin(uint32_t *cnt) { *cnt = 0u; }

#if defined(HF_ON_QURT)
static inline void hf_a1zb_hw_dma_push(uint32_t *cnt, uint8_t *vtcm_dst,
                                       const uint8_t *ddr_src, size_t total_bytes,
                                       uint32_t src_bypass) {
    if (!total_bytes || *cnt >= HF_A1ZB_DMA_RING_CAP) return;
    size_t burst = (total_bytes >= (size_t)HF_A1ZB_DMA_CHUNK_B)
                 ? (size_t)HF_A1ZB_DMA_CHUNK_B : total_bytes;
    const uint32_t avail = HF_A1ZB_DMA_RING_CAP - *cnt;
    if (total_bytes > burst * (size_t)avail) {
        burst = HF_A1ZB_ALIGN_UP((size_t)hf_a1zb_udiv32((uint32_t)(total_bytes + avail - 1u), avail), 4096u);
        if (burst > 0xFFFF00u) burst = 0xFFFF00u;
    }
    for (size_t off = 0u; off < total_bytes && *cnt < HF_A1ZB_DMA_RING_CAP; off += burst) {
        hf_a1zb_dma_t0_t *cur = &hf_a1zb_dma_ring[(*cnt)++].t0;
        cur->next       = NULL;
        cur->length     = (uint32_t)HF_A1ZB_MIN(burst, total_bytes - off);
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

static inline void hf_a1zb_hw_dma_commit(uint32_t *cnt) {
    const uint32_t n = *cnt;
    if (!n) return;
    for (uint32_t i = 0u; i + 1u < n; ++i) {
        hf_a1zb_dma_ring[i].t0.next = &hf_a1zb_dma_ring[i + 1u].t0;
    }
    hf_a1zb_dma_ring[n - 1u].t0.order = 1u;
    hf_a1zb_dma_dummy.t0.next = NULL;
    hf_a1zb_dma_dummy.w[1] = 0x80000000u;
    asm volatile(" release(%0):at" :: "r"(&hf_a1zb_dma_dummy) : "memory");
    for (uint32_t i = 0u; i < n; ++i) {
        asm volatile(" release(%0):at" :: "r"(&hf_a1zb_dma_ring[i]) : "memory");
    }
    asm volatile(" dmlink(%0, %1)" :: "r"(&hf_a1zb_dma_dummy.t0), "r"(&hf_a1zb_dma_ring[0].t0) : "memory");
}

static inline void hf_a1zb_hw_dma_wait(uint32_t *cnt) {
    if (!*cnt) return;
    unsigned int r = 0u;
    asm volatile(" %0 = dmwait" : "=r"(r) :: "memory");
    (void)r;
    hf_a1zb_syncht();
    *cnt = 0u;
}
#else
static inline void hf_a1zb_hw_dma_push(uint32_t *cnt, uint8_t *vtcm_dst,
                                       const uint8_t *ddr_src, size_t total_bytes,
                                       uint32_t src_bypass) {
    (void)src_bypass;
    (void)hf_a1zb_dma_ring;
    (void)hf_a1zb_dma_dummy;
    if (!total_bytes) return;
    memcpy(vtcm_dst, ddr_src, total_bytes);
    if (cnt) (*cnt)++;
}

static inline void hf_a1zb_hw_dma_commit(uint32_t *cnt) { (void)cnt; }

static inline void hf_a1zb_hw_dma_wait(uint32_t *cnt) {
    if (cnt && *cnt) {
        hf_a1zb_syncht();
        *cnt = 0u;
    }
}
#endif

static float    hf_a1zb_eff_wf[HF_A1ZB_MAX_K]                                      __attribute__((aligned(128)));
static float    hf_a1zb_row_sa[HF_A1ZB_MAX_ROWS]                                   __attribute__((aligned(128)));
static float    hf_a1zb_row_zpm128[HF_A1ZB_MAX_ROWS]                               __attribute__((aligned(128)));
static float    hf_a1zb_row_sq_s[HF_A1ZB_MAX_VC_DEPTH][HF_A1ZB_MAX_ROWS]           __attribute__((aligned(128)));
static float    hf_a1zb_mm_min_s[HF_A1ZB_MAX_VC_DEPTH][HF_A1ZB_MAX_ROWS]           __attribute__((aligned(128)));
static float    hf_a1zb_mm_max_s[HF_A1ZB_MAX_VC_DEPTH][HF_A1ZB_MAX_ROWS]           __attribute__((aligned(128)));
static float    hf_a1zb_rot_f32[HF_A1ZB_MAX_W][HF_A1ZB_MAX_K]                      __attribute__((aligned(128)));
static uint8_t  hf_a1zb_u8_rg[HF_A1ZB_MAX_W][4u][HF_A1ZB_U8_STRIDE]                __attribute__((aligned(128)));

static inline HVX_Vector hf_a1zb_vsplat_f32(float f) {
    return Q6_V_vsplat_R((int32_t)hf_a1zb_f32_to_u32(f));
}

static inline HVX_Vector hf_a1zb_load_u(const void *ptr) {
    const uintptr_t addr = (uintptr_t)ptr;
    const HVX_Vector *p = (const HVX_Vector *)(addr & ~(uintptr_t)127u);
    const unsigned int rem = (unsigned int)(addr & 127u);
    if (rem == 0u) return p[0];
    return Q6_V_valign_VVR(p[1], p[0], rem);
}

static inline void hf_a1zb_store_u(void *ptr, HVX_Vector v) {
    if (((uintptr_t)ptr & 127u) == 0u) {
        *(HVX_Vector *)ptr = v;
    } else {
        *(HVX_UVector *)ptr = v;
    }
}

static inline void hf_a1zb_store_nt_aligned(void *ptr, HVX_Vector v) {
    asm volatile("vmem(%0):nt = %1\n" :: "r"(ptr), "v"(v) : "memory");
}

static inline HVX_VectorPair hf_a1zb_seq_f16_to_f32pair(HVX_Vector v_seq) {
    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_seq), Q6_Vh_vsplat_R(0x3C00));
}

static inline HVX_Vector hf_a1zb_f32pair_to_seq_f16(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector v_max = hf_a1zb_vsplat_f32(65504.0f);
    const HVX_Vector v_min = hf_a1zb_vsplat_f32(-65504.0f);
    v0 = Q6_Vsf_vmax_VsfVsf(v_min, Q6_Vsf_vmin_VsfVsf(v_max, v0));
    v1 = Q6_Vsf_vmax_VsfVsf(v_min, Q6_Vsf_vmin_VsfVsf(v_max, v1));
#if (__HVX_ARCH__ >= 81)
    HVX_Vector q0 = Q6_Vqf32_equals_Vsf(v0);
    HVX_Vector q1 = Q6_Vqf32_equals_Vsf(v1);
    return Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));
#else
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v0, z);
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v1, z);
    return Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));
#endif
}

static inline HVX_VectorPair hf_a1zb_seq_bf16_to_f32pair(HVX_Vector v_bf16) {
    return Q6_W_vshuff_VVR(v_bf16, Q6_V_vzero(), -2);
}

static inline HVX_Vector hf_a1zb_f32pair_to_seq_bf16_rne(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector v_one  = Q6_V_vsplat_R(1);
    const HVX_Vector v_7fff = Q6_V_vsplat_R(0x7FFF);
    HVX_Vector b0 = Q6_Vw_vadd_VwVw(v_7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v0, 16), v_one));
    HVX_Vector b1 = Q6_Vw_vadd_VwVw(v_7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v1, 16), v_one));
    return Q6_Vh_vpacko_VwVw(Q6_Vw_vadd_VwVw(v1, b1), Q6_Vw_vadd_VwVw(v0, b0));
}

static inline float hf_a1zb_hsum_f32(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return hf_a1zb_u32_to_f32((uint32_t)Q6_R_vextract_VR(v, 0));
}

static inline void hf_a1zb_hsum4_f32(HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
                                     float *s0, float *s1, float *s2, float *s3) {
    v0 = Q6_Vsf_vadd_VsfVsf(v0, Q6_V_vror_VR(v0, 64));
    v1 = Q6_Vsf_vadd_VsfVsf(v1, Q6_V_vror_VR(v1, 64));
    v2 = Q6_Vsf_vadd_VsfVsf(v2, Q6_V_vror_VR(v2, 64));
    v3 = Q6_Vsf_vadd_VsfVsf(v3, Q6_V_vror_VR(v3, 64));
    v0 = Q6_Vsf_vadd_VsfVsf(v0, Q6_V_vror_VR(v0, 32));
    v1 = Q6_Vsf_vadd_VsfVsf(v1, Q6_V_vror_VR(v1, 32));
    v2 = Q6_Vsf_vadd_VsfVsf(v2, Q6_V_vror_VR(v2, 32));
    v3 = Q6_Vsf_vadd_VsfVsf(v3, Q6_V_vror_VR(v3, 32));
    v0 = Q6_Vsf_vadd_VsfVsf(v0, Q6_V_vror_VR(v0, 16));
    v1 = Q6_Vsf_vadd_VsfVsf(v1, Q6_V_vror_VR(v1, 16));
    v2 = Q6_Vsf_vadd_VsfVsf(v2, Q6_V_vror_VR(v2, 16));
    v3 = Q6_Vsf_vadd_VsfVsf(v3, Q6_V_vror_VR(v3, 16));
    v0 = Q6_Vsf_vadd_VsfVsf(v0, Q6_V_vror_VR(v0,  8));
    v1 = Q6_Vsf_vadd_VsfVsf(v1, Q6_V_vror_VR(v1,  8));
    v2 = Q6_Vsf_vadd_VsfVsf(v2, Q6_V_vror_VR(v2,  8));
    v3 = Q6_Vsf_vadd_VsfVsf(v3, Q6_V_vror_VR(v3,  8));
    v0 = Q6_Vsf_vadd_VsfVsf(v0, Q6_V_vror_VR(v0,  4));
    v1 = Q6_Vsf_vadd_VsfVsf(v1, Q6_V_vror_VR(v1,  4));
    v2 = Q6_Vsf_vadd_VsfVsf(v2, Q6_V_vror_VR(v2,  4));
    v3 = Q6_Vsf_vadd_VsfVsf(v3, Q6_V_vror_VR(v3,  4));
    *s0 = hf_a1zb_u32_to_f32((uint32_t)Q6_R_vextract_VR(v0, 0));
    *s1 = hf_a1zb_u32_to_f32((uint32_t)Q6_R_vextract_VR(v1, 0));
    *s2 = hf_a1zb_u32_to_f32((uint32_t)Q6_R_vextract_VR(v2, 0));
    *s3 = hf_a1zb_u32_to_f32((uint32_t)Q6_R_vextract_VR(v3, 0));
}

static inline float hf_a1zb_hmin_f32(HVX_Vector v) {
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return hf_a1zb_u32_to_f32((uint32_t)Q6_R_vextract_VR(v, 0));
}

static inline float hf_a1zb_hmax_f32(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v,  8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v,  4));
    return hf_a1zb_u32_to_f32((uint32_t)Q6_R_vextract_VR(v, 0));
}

#define HF_A1ZB_FWHT32_QF32_STAGE(v0, v1, v2, v3, s_bytes) do {                   \
    HVX_VectorPair _e0 = Q6_W_vdeal_VVR((v1), (v0), -(s_bytes));                  \
    HVX_VectorPair _e1 = Q6_W_vdeal_VVR((v3), (v2), -(s_bytes));                  \
    HVX_Vector _s0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0));    \
    HVX_Vector _d0 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0));    \
    HVX_Vector _s1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(_e1), Q6_V_hi_W(_e1));    \
    HVX_Vector _d1 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(_e1), Q6_V_hi_W(_e1));    \
    HVX_VectorPair _o0 = Q6_W_vshuff_VVR(_d0, _s0, -(s_bytes));                   \
    HVX_VectorPair _o1 = Q6_W_vshuff_VVR(_d1, _s1, -(s_bytes));                   \
    (v0) = Q6_V_lo_W(_o0); (v1) = Q6_V_hi_W(_o0);                                 \
    (v2) = Q6_V_lo_W(_o1); (v3) = Q6_V_hi_W(_o1);                                 \
} while (0)

static inline void hf_a1zb_fwht32_qf32_x4(HVX_Vector *v0, HVX_Vector *v1,
                                          HVX_Vector *v2, HVX_Vector *v3) {
    HVX_Vector a0 = *v0, a1 = *v1, a2 = *v2, a3 = *v3;
    HF_A1ZB_FWHT32_QF32_STAGE(a0, a1, a2, a3,  4);
    HF_A1ZB_FWHT32_QF32_STAGE(a0, a1, a2, a3,  8);
    HF_A1ZB_FWHT32_QF32_STAGE(a0, a1, a2, a3, 16);
    HF_A1ZB_FWHT32_QF32_STAGE(a0, a1, a2, a3, 32);
    HF_A1ZB_FWHT32_QF32_STAGE(a0, a1, a2, a3, 64);
    *v0 = Q6_Vsf_equals_Vqf32(a0);
    *v1 = Q6_Vsf_equals_Vqf32(a1);
    *v2 = Q6_Vsf_equals_Vqf32(a2);
    *v3 = Q6_Vsf_equals_Vqf32(a3);
}

static inline void hf_a1zb_fwht32_f32_x4(HVX_Vector *v0, HVX_Vector *v1,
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
    HF_A1ZB_FWHT32_QF32_STAGE(a0, a1, a2, a3,  8);
    HF_A1ZB_FWHT32_QF32_STAGE(a0, a1, a2, a3, 16);
    HF_A1ZB_FWHT32_QF32_STAGE(a0, a1, a2, a3, 32);
    HF_A1ZB_FWHT32_QF32_STAGE(a0, a1, a2, a3, 64);
    *v0 = Q6_Vsf_equals_Vqf32(a0);
    *v1 = Q6_Vsf_equals_Vqf32(a1);
    *v2 = Q6_Vsf_equals_Vqf32(a2);
    *v3 = Q6_Vsf_equals_Vqf32(a3);
}

static inline HVX_Vector hf_a1zb_quant_4vec_u8(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_invs, HVX_Vector v_zpp
) {

    const HVX_Vector q0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x0, v_invs), v_zpp)));
    const HVX_Vector q1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x1, v_invs), v_zpp)));
    const HVX_Vector q2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x2, v_invs), v_zpp)));
    const HVX_Vector q3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x3, v_invs), v_zpp)));
    return Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q3, q2), Q6_Vh_vpack_VwVw_sat(q1, q0));
}

static inline void hf_a1zb_silu_f32_x4(HVX_Vector *px0, HVX_Vector *px1,
                                       HVX_Vector *px2, HVX_Vector *px3) {
    const HVX_Vector v_sign  = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_lo    = hf_a1zb_vsplat_f32(-40.0f);
    const HVX_Vector v_hi    = hf_a1zb_vsplat_f32(40.0f);
    const HVX_Vector v_log2e = hf_a1zb_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_ln2   = hf_a1zb_vsplat_f32(0.6931471805599453f);
    const HVX_Vector v_half  = hf_a1zb_vsplat_f32(0.5f);
    const HVX_Vector v_one   = hf_a1zb_vsplat_f32(1.0f);
    const HVX_Vector v_two   = hf_a1zb_vsplat_f32(2.0f);
    const HVX_Vector v_127   = Q6_V_vsplat_R(127);
    const HVX_Vector v_rcpm  = Q6_V_vsplat_R((int32_t)0x7EF127EAu);
    const HVX_Vector c5      = hf_a1zb_vsplat_f32(0.0083333333f);
    const HVX_Vector c4      = hf_a1zb_vsplat_f32(0.0416666667f);
    const HVX_Vector c3      = hf_a1zb_vsplat_f32(0.1666666667f);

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
    p0 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p2 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p2, r2));
    p3 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p3, r3));
    p0 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p2 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p2, r2));
    p3 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p3, r3));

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

static inline uint32_t hf_a1zb_hmx_safe_chunk(const void *a_p, const void *b_p,
                                              uint32_t b_shift, uint32_t rem) {
    uint32_t ch = HF_A1ZB_MIN(rem, 32u);
    const uint32_t a_left = 0x100000u - ((uint32_t)(uintptr_t)a_p & 0xFFFFFu);
    const uint32_t b_left = 0x100000u - ((uint32_t)(uintptr_t)b_p & 0xFFFFFu);
    const uint32_t ca = a_left >> 11;
    const uint32_t cb = b_left >> b_shift;
    if (ca < ch) ch = ca;
    if (cb < ch) ch = cb;
    return ch ? ch : 1u;
}

static inline void hf_a1zb_hmx_load_bias2(const uint8_t *h512) {
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(h512 + 0u)   | 0u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(h512 + 256u) | 1u) : "memory");
}

static inline void hf_a1zb_hmx_load_bias4(const uint8_t *h1024) {
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(h1024 + 0u)   | 0u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(h1024 + 256u) | 1u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(h1024 + 512u) | 2u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)(h1024 + 768u) | 3u) : "memory");
}

static inline void hf_a1zb_hmx_mpy_cm_i4_1x(const uint8_t *ap, const uint8_t *bp, uint32_t nt) {
    uint32_t rem = nt;
    while (rem > 0u) {
        const uint32_t ch = hf_a1zb_hmx_safe_chunk(ap, bp, 9u, rem);
        const uint32_t ra = (ch << 11) - 1u;
        const uint32_t rb = (ch << 9) - 1u;
        asm volatile("{\n activation.ub = mxmem(%2, %0):deep:cm\n weight.n = mxmem(%3, %1)\n}\n"
                     :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
        ap += (size_t)ch << 11;
        bp += (size_t)ch << 9;
        rem -= ch;
    }
}

static inline void hf_a1zb_hmx_mpy_cm_i4_2x(const uint8_t *ap, const uint8_t *bp, uint32_t nt) {
    uint32_t rem = nt;
    while (rem > 0u) {
        const uint32_t ch = hf_a1zb_hmx_safe_chunk(ap, bp, 10u, rem);
        const uint32_t ra = (ch << 11) - 1u;
        const uint32_t rb = (ch << 10) - 1u;
        asm volatile("{\n activation.ub = mxmem(%2, %0):deep:cm\n weight.n = mxmem(%3, %1):2x\n}\n"
                     :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
        ap += (size_t)ch << 11;
        bp += (size_t)ch << 10;
        rem -= ch;
    }
}

static inline void hf_a1zb_hmx_drain_2b_cm_32(uint8_t *out4k) {
    const uint32_t r0 = 0x8001u, r1 = 0x9002u, z = 0u;
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r0) : "memory");
    asm volatile("mxmem(%0, %1):cm = cvt\n" :: "r"(out4k + 0u),    "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r1) : "memory");
    asm volatile("mxmem(%0, %1):cm = cvt\n" :: "r"(out4k + 2048u), "r"(z) : "memory");
}

static inline void hf_a1zb_hmx_drain_2b_cm_64(uint8_t *out8k) {
    const uint32_t r0 = 0x8001u, r1 = 0x9003u, r2 = 0xA001u, r3 = 0xB002u, z = 0u;
    asm volatile("cvt.ub = acc(%0):sc0\n" :: "r"(r0) : "memory");
    asm volatile("mxmem(%0, %1):cm = cvt\n" :: "r"(out8k + 0u),    "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0):sc0\n" :: "r"(r1) : "memory");
    asm volatile("mxmem(%0, %1):cm = cvt\n" :: "r"(out8k + 2048u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0):sc1\n" :: "r"(r2) : "memory");
    asm volatile("mxmem(%0, %1):cm = cvt\n" :: "r"(out8k + 4096u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0):sc1\n" :: "r"(r3) : "memory");
    asm volatile("mxmem(%0, %1):cm = cvt\n" :: "r"(out8k + 6144u), "r"(z) : "memory");
}

typedef enum {
    HF_A1ZB_TOPO_OP20   = 0u,
    HF_A1ZB_TOPO_QKV_90 = 1u,
    HF_A1ZB_TOPO_OUT_91 = 2u,
    HF_A1ZB_TOPO_FFN_92 = 3u,
    HF_A1ZB_TOPO_W2_93  = 4u
} hf_a1zb_topo_t;

typedef struct {
    bool            is_2x;
    uint32_t        seg_k;
    uint32_t        nseg;
    uint32_t        force_bm;
    uint32_t        force_bn64;
    const uint8_t  *w_ddr;
    const uint8_t  *vh_ddr;
    const uint16_t *seg_sf16_ddr;
    const float    *super_sc_ddr;
    const float    *weff_sum_ddr;
} hf_a1zb_weight_view_t;

typedef struct __attribute__((aligned(64))) {
    uint16_t    tile0;
    uint16_t    n0;
    uint16_t    e0;
    uint16_t    ne;
    uint8_t     ntiles;
    uint8_t     bn_cur;
    uint8_t     ring_b;
    uint8_t     flags;
    uint32_t    tot_units;
    atomic_uint state;
    atomic_uint done;
    atomic_uint slot_busy;
} hf_a1zb_vc_job_t;

#define HF_A1ZB_JOB_FLAG_LAST_BI 1u

typedef struct {
    hf_env_t           *env;
    const hf_op_desc_t *op;
    hf_a1zb_topo_t      topo;

    uint32_t M, N, K, mt, nt64, kt, nw;
    uint32_t segt, nseg, seg_batch, n_batches;
    uint32_t slots, vy_slots, bn_cap, vc_bn, vc_m, vc_depth;
    uint32_t n_chunks, n_emit_chunks, weight_passes;
    bool     is_2x, full_vc_resident, weight_res;

    bool     do_op70, use_h32, use_hw_dma, use_vy_vtcm;
    bool     a_is_f32, a_is_bf16, a_is_bf16_rot;
    bool     x_is_f32, x_is_bf16, gate_only;
    bool     out_bf16_rot, c_is_f16, c_is_bf16;
    float    op70_eps, post_eps, q_mul, qk_eps;
    uint32_t n_heads, qkv_stride, qkv_roff;

    const float    *eff_wf;
    const float    *post_eff_w;
    const float    *inv_fold_w2;
    const float    *qn_w, *kn_w, *pe_cs;
    const float    *a_row_minmax;
    float          *out_row_minmax;
    uint16_t       *k_out_f16, *v_out_f16, *y_stage_f16;
    hf_a1zb_weight_view_t wv[2];

    uint8_t  *vtcm_a;
    uint8_t  *vtcm_vy;
    uint8_t  *vtcm_b[2u][2u];
    uint8_t  *vtcm_vh[2u][2u];
    uint8_t  *vtcm_vc[HF_A1ZB_MAX_VC_DEPTH][2u];
    uint8_t  *vtcm_acc[2u];
    size_t    va_slot_b, vy_slot_b, vtcm_used;
    uint8_t   slot_lut[HF_A1ZB_MAX_TILES];
    uint8_t   vy_slot_lut[HF_A1ZB_MAX_TILES];

    uint32_t  coop_w0, coop_w1, coop_b_buf, coop_pj0, coop_n0, coop_bn;
    uint32_t  coop_t0, coop_ntiles, coop_rb, coop_e0, coop_ne;
    bool      coop_is_last_bi;
    uint64_t  weight_ddr_bytes;

    atomic_uint next_pack_g                               __attribute__((aligned(64)));
    atomic_uint vc_pub                                    __attribute__((aligned(64)));
    atomic_uint vc_all_done                               __attribute__((aligned(64)));
    atomic_uint fin_ready_cnt                             __attribute__((aligned(64)));
    atomic_uint fin_done_cnt                              __attribute__((aligned(64)));
    atomic_uint ring_busy[HF_A1ZB_MAX_VC_DEPTH]           __attribute__((aligned(64)));
    atomic_uint va_slot_allowed_tile[HF_A1ZB_MAX_SLOTS]   __attribute__((aligned(64)));
    atomic_uint vy_slot_allowed_tile[HF_A1ZB_MAX_TILES]   __attribute__((aligned(64)));
    atomic_uint tile_packed[HF_A1ZB_MAX_TILES]            __attribute__((aligned(64)));
    atomic_uint tile_sub_done[HF_A1ZB_MAX_TILES]          __attribute__((aligned(64)));
    atomic_uint tile_fin_state[HF_A1ZB_MAX_TILES]         __attribute__((aligned(64)));
    atomic_uint tile_fin_done[HF_A1ZB_MAX_TILES]          __attribute__((aligned(64)));
    hf_a1zb_vc_job_t jobs[HF_A1ZB_JOB_RING_SZ];
} hf_a1zb_ctx_t;

static hf_a1zb_ctx_t hf_a1zb_global_ctx __attribute__((aligned(128)));

static __attribute__((noinline)) void hf_a1zb_pack_one_rg(hf_a1zb_ctx_t *s, uint32_t g, uint32_t ith) {
    const uint32_t tile = g >> 4;
    const uint32_t rg   = g & 15u;
    const uint32_t row0 = (tile << 6) + (rg << 2);
    const uint32_t K    = s->K;
    const uint32_t sl   = (uint32_t)s->slot_lut[tile];
    const HVX_Vector v_x80 = Q6_Vb_vsplat_R((int32_t)0x80u);
    const bool a_aligned = (((uintptr_t)s->op->va_a & 127u) == 0u);
    uint8_t *t_base = s->vtcm_a + (size_t)sl * s->va_slot_b + ((size_t)rg << 7);

    if (s->a_is_bf16_rot && s->a_row_minmax != NULL) {
        const uint16_t *a_bf16 = (const uint16_t *)(uintptr_t)s->op->va_a;
        const uint16_t *rp0 = NULL, *rp1 = NULL, *rp2 = NULL, *rp3 = NULL;
        HVX_Vector vi0 = Q6_V_vzero(), vi1 = Q6_V_vzero(), vi2 = Q6_V_vzero(), vi3 = Q6_V_vzero();
        HVX_Vector vz0 = Q6_V_vzero(), vz1 = Q6_V_vzero(), vz2 = Q6_V_vzero(), vz3 = Q6_V_vzero();

#define HF_A1ZB_PREP_BF16_ROW(Q_IDX, RP_VAR, VI_VAR, VZ_VAR) do {                           \
    const uint32_t _r = row0 + (Q_IDX);                                                     \
    if (_r < s->M) {                                                                        \
        (RP_VAR) = a_bf16 + (size_t)_r * K;                                                 \
        if (_r + 4u < s->M) hf_a1zb_l2fetch_1d(a_bf16 + (size_t)(_r + 4u) * K, K << 1);     \
        float _mn = s->a_row_minmax[2u * _r + 0u];                                          \
        float _mx = s->a_row_minmax[2u * _r + 1u];                                          \
        if (_mn > 0.0f) _mn = 0.0f;                                                         \
        if (_mx < 0.0f) _mx = 0.0f;                                                         \
        float _rng = _mx - _mn;                                                             \
        if (_rng < 1e-8f) _rng = 1e-8f;                                                     \
        const float _inv = 255.0f * hf_a1zb_rcp_pos_f32(_rng);                              \
        int32_t _zp = (int32_t)(-_mn * _inv + 0.5f);                                        \
        if (_zp < 0) _zp = 0;                                                               \
        if (_zp > 255) _zp = 255;                                                           \
        hf_a1zb_row_sa[_r]     = _rng * (1.0f / 255.0f);                                    \
        hf_a1zb_row_zpm128[_r] = (float)(_zp - 128);                                        \
        (VI_VAR) = hf_a1zb_vsplat_f32(_inv);                                                \
        (VZ_VAR) = hf_a1zb_vsplat_f32((float)_zp + 0.5f);                                   \
    }                                                                                       \
} while (0)

        HF_A1ZB_PREP_BF16_ROW(0u, rp0, vi0, vz0);
        HF_A1ZB_PREP_BF16_ROW(1u, rp1, vi1, vz1);
        HF_A1ZB_PREP_BF16_ROW(2u, rp2, vi2, vz2);
        HF_A1ZB_PREP_BF16_ROW(3u, rp3, vi3, vz3);
#undef HF_A1ZB_PREP_BF16_ROW

        if (a_aligned && row0 + 3u < s->M) {

            for (uint32_t k = 0u; k < K; k += 128u) {
                const HVX_VectorPair p0a = hf_a1zb_seq_bf16_to_f32pair(*(const HVX_Vector *)(rp0 + k +  0u));
                const HVX_VectorPair p0b = hf_a1zb_seq_bf16_to_f32pair(*(const HVX_Vector *)(rp0 + k + 64u));
                const HVX_Vector u0 = hf_a1zb_quant_4vec_u8(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a),
                                                            Q6_V_lo_W(p0b), Q6_V_hi_W(p0b), vi0, vz0);
                const HVX_VectorPair p1a = hf_a1zb_seq_bf16_to_f32pair(*(const HVX_Vector *)(rp1 + k +  0u));
                const HVX_VectorPair p1b = hf_a1zb_seq_bf16_to_f32pair(*(const HVX_Vector *)(rp1 + k + 64u));
                const HVX_Vector u1 = hf_a1zb_quant_4vec_u8(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a),
                                                            Q6_V_lo_W(p1b), Q6_V_hi_W(p1b), vi1, vz1);
                const HVX_VectorPair p2a = hf_a1zb_seq_bf16_to_f32pair(*(const HVX_Vector *)(rp2 + k +  0u));
                const HVX_VectorPair p2b = hf_a1zb_seq_bf16_to_f32pair(*(const HVX_Vector *)(rp2 + k + 64u));
                const HVX_Vector u2 = hf_a1zb_quant_4vec_u8(Q6_V_lo_W(p2a), Q6_V_hi_W(p2a),
                                                            Q6_V_lo_W(p2b), Q6_V_hi_W(p2b), vi2, vz2);
                const HVX_VectorPair p3a = hf_a1zb_seq_bf16_to_f32pair(*(const HVX_Vector *)(rp3 + k +  0u));
                const HVX_VectorPair p3b = hf_a1zb_seq_bf16_to_f32pair(*(const HVX_Vector *)(rp3 + k + 64u));
                const HVX_Vector u3 = hf_a1zb_quant_4vec_u8(Q6_V_lo_W(p3a), Q6_V_hi_W(p3a),
                                                            Q6_V_lo_W(p3b), Q6_V_hi_W(p3b), vi3, vz3);
                const HVX_VectorPair p01 = Q6_W_vshuff_VVR(u1, u0, -32);
                const HVX_VectorPair p23 = Q6_W_vshuff_VVR(u3, u2, -32);
                const HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -64);
                const HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -64);
                uint8_t *d4 = t_base + ((size_t)(k >> 5) << 11);
                *(HVX_Vector *)(d4 + 0u)    = Q6_V_lo_W(q01);
                *(HVX_Vector *)(d4 + 2048u) = Q6_V_hi_W(q01);
                *(HVX_Vector *)(d4 + 4096u) = Q6_V_lo_W(q23);
                *(HVX_Vector *)(d4 + 6144u) = Q6_V_hi_W(q23);
            }
        } else {
            for (uint32_t k = 0u; k < K; k += 128u) {
                HVX_Vector u0 = v_x80, u1 = v_x80, u2 = v_x80, u3 = v_x80;
#define HF_A1ZB_QUANT_BF16_K128(RP_VAR, VI_VAR, VZ_VAR, U_OUT) do {                         \
    if ((RP_VAR) != NULL) {                                                                 \
        const HVX_Vector _b0 = a_aligned ? *(const HVX_Vector *)((RP_VAR) + k +  0u)        \
                                         : hf_a1zb_load_u((RP_VAR) + k +  0u);              \
        const HVX_Vector _b1 = a_aligned ? *(const HVX_Vector *)((RP_VAR) + k + 64u)        \
                                         : hf_a1zb_load_u((RP_VAR) + k + 64u);              \
        const HVX_VectorPair _p01 = hf_a1zb_seq_bf16_to_f32pair(_b0);                       \
        const HVX_VectorPair _p23 = hf_a1zb_seq_bf16_to_f32pair(_b1);                       \
        (U_OUT) = hf_a1zb_quant_4vec_u8(Q6_V_lo_W(_p01), Q6_V_hi_W(_p01),                   \
                                        Q6_V_lo_W(_p23), Q6_V_hi_W(_p23),                   \
                                        (VI_VAR), (VZ_VAR));                                \
    }                                                                                       \
} while (0)
                HF_A1ZB_QUANT_BF16_K128(rp0, vi0, vz0, u0);
                HF_A1ZB_QUANT_BF16_K128(rp1, vi1, vz1, u1);
                HF_A1ZB_QUANT_BF16_K128(rp2, vi2, vz2, u2);
                HF_A1ZB_QUANT_BF16_K128(rp3, vi3, vz3, u3);
#undef HF_A1ZB_QUANT_BF16_K128
                const HVX_VectorPair p01 = Q6_W_vshuff_VVR(u1, u0, -32);
                const HVX_VectorPair p23 = Q6_W_vshuff_VVR(u3, u2, -32);
                const HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -64);
                const HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -64);
                uint8_t *d4 = t_base + ((size_t)(k >> 5) << 11);
                *(HVX_Vector *)(d4 + 0u)    = Q6_V_lo_W(q01);
                *(HVX_Vector *)(d4 + 2048u) = Q6_V_hi_W(q01);
                *(HVX_Vector *)(d4 + 4096u) = Q6_V_lo_W(q23);
                *(HVX_Vector *)(d4 + 6144u) = Q6_V_hi_W(q23);
            }
        }
        return;
    }

    const bool in_bf16 = s->a_is_bf16 || s->a_is_bf16_rot;
    const bool in_f32  = s->a_is_f32;
    const uint16_t *a16 = (const uint16_t *)(uintptr_t)s->op->va_a;
    const float    *a32 = (const float *)(uintptr_t)s->op->va_a;
    const float inv_K   = hf_a1zb_rcp_pos_f32((float)K);
    const HVX_Vector v_pinf = hf_a1zb_vsplat_f32(1e30f);
    const HVX_Vector v_ninf = hf_a1zb_vsplat_f32(-1e30f);
    const bool wf_al   = (s->eff_wf != NULL) && (((uintptr_t)s->eff_wf & 127u) == 0u);
    float *rf          = hf_a1zb_rot_f32[ith];

    if (!in_f32 && !in_bf16 && !s->do_op70 && s->eff_wf != NULL && s->use_h32 && a_aligned && wf_al) {
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r = row0 + q;
            if (r >= s->M) {
                if (r < HF_A1ZB_MAX_ROWS) {
                    hf_a1zb_row_sa[r] = 0.0f;
                    hf_a1zb_row_zpm128[r] = 0.0f;
                }
                if (q < 3u) {
                    uint8_t *dst_u8 = hf_a1zb_u8_rg[ith][q];
                    for (uint32_t k = 0u; k < K; k += 128u) *(HVX_Vector *)(dst_u8 + k) = v_x80;
                } else {
                    for (uint32_t k = 0u; k < K; k += 128u) {
                        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(*(const HVX_Vector *)(hf_a1zb_u8_rg[ith][1] + k),
                                                                   *(const HVX_Vector *)(hf_a1zb_u8_rg[ith][0] + k), -32);
                        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(v_x80,
                                                                   *(const HVX_Vector *)(hf_a1zb_u8_rg[ith][2] + k), -32);
                        const HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -64);
                        const HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -64);
                        uint8_t *d4 = t_base + ((size_t)(k >> 5) << 11);
                        *(HVX_Vector *)(d4 + 0u)    = Q6_V_lo_W(q01);
                        *(HVX_Vector *)(d4 + 2048u) = Q6_V_hi_W(q01);
                        *(HVX_Vector *)(d4 + 4096u) = Q6_V_lo_W(q23);
                        *(HVX_Vector *)(d4 + 6144u) = Q6_V_hi_W(q23);
                    }
                }
                continue;
            }
            if (q < 3u && r + 1u < s->M) {
                hf_a1zb_l2fetch_1d(a16 + (size_t)(r + 1u) * K, K << 1);
            } else if (q == 3u && row0 + 4u < s->M) {
                hf_a1zb_l2fetch_1d(a16 + (size_t)(row0 + 4u) * K, K << 1);
            }
            const uint16_t *xr = a16 + (size_t)r * K;
            const HVX_Vector *wfv = (const HVX_Vector *)s->eff_wf;
            HVX_Vector vmin = v_pinf, vmax = v_ninf;
            for (uint32_t k = 0u; k < K; k += 128u) {
                const HVX_VectorPair p01 = hf_a1zb_seq_f16_to_f32pair(*(const HVX_Vector *)(xr + k +  0u));
                const HVX_VectorPair p23 = hf_a1zb_seq_f16_to_f32pair(*(const HVX_Vector *)(xr + k + 64u));
                const HVX_Vector *wp = wfv + (k >> 5);
                HVX_Vector x0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p01), wp[0]);
                HVX_Vector x1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p01), wp[1]);
                HVX_Vector x2 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p23), wp[2]);
                HVX_Vector x3 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p23), wp[3]);
                hf_a1zb_fwht32_qf32_x4(&x0, &x1, &x2, &x3);
                HVX_Vector *dp = (HVX_Vector *)(rf + k);
                dp[0] = x0; dp[1] = x1; dp[2] = x2; dp[3] = x3;
                vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(x0, x1),
                                                                   Q6_Vsf_vmin_VsfVsf(x2, x3)));
                vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, x1),
                                                                   Q6_Vsf_vmax_VsfVsf(x2, x3)));
            }
            float mn = hf_a1zb_hmin_f32(vmin);
            float mx = hf_a1zb_hmax_f32(vmax);
            if (mn > 0.0f) mn = 0.0f;
            if (mx < 0.0f) mx = 0.0f;
            float rng = mx - mn;
            if (rng < 1e-8f) rng = 1e-8f;
            const float inv = 255.0f * hf_a1zb_rcp_pos_f32(rng);
            int32_t zp = (int32_t)(-mn * inv + 0.5f);
            if (zp < 0) zp = 0;
            if (zp > 255) zp = 255;
            hf_a1zb_row_sa[r]     = rng * (1.0f / 255.0f);
            hf_a1zb_row_zpm128[r] = (float)(zp - 128);
            const HVX_Vector v_inv = hf_a1zb_vsplat_f32(inv);
            const HVX_Vector v_zpp = hf_a1zb_vsplat_f32((float)zp + 0.5f);
            if (q < 3u) {
                uint8_t *dst_u8 = hf_a1zb_u8_rg[ith][q];
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_Vector *xp = (const HVX_Vector *)(rf + k);
                    *(HVX_Vector *)(dst_u8 + k) = hf_a1zb_quant_4vec_u8(xp[0], xp[1], xp[2], xp[3], v_inv, v_zpp);
                }
            } else {
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_Vector *xp = (const HVX_Vector *)(rf + k);
                    const HVX_Vector u3 = hf_a1zb_quant_4vec_u8(xp[0], xp[1], xp[2], xp[3], v_inv, v_zpp);
                    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(*(const HVX_Vector *)(hf_a1zb_u8_rg[ith][1] + k),
                                                               *(const HVX_Vector *)(hf_a1zb_u8_rg[ith][0] + k), -32);
                    const HVX_VectorPair p23 = Q6_W_vshuff_VVR(u3,
                                                               *(const HVX_Vector *)(hf_a1zb_u8_rg[ith][2] + k), -32);
                    const HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -64);
                    const HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -64);
                    uint8_t *d4 = t_base + ((size_t)(k >> 5) << 11);
                    *(HVX_Vector *)(d4 + 0u)    = Q6_V_lo_W(q01);
                    *(HVX_Vector *)(d4 + 2048u) = Q6_V_hi_W(q01);
                    *(HVX_Vector *)(d4 + 4096u) = Q6_V_lo_W(q23);
                    *(HVX_Vector *)(d4 + 6144u) = Q6_V_hi_W(q23);
                }
            }
        }
        return;
    }

    const uint32_t row_b = in_f32 ? (K << 2) : (K << 1);

    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = row0 + q;
        uint8_t *dst_u8 = hf_a1zb_u8_rg[ith][q];
        if (r >= s->M) {
            for (uint32_t k = 0u; k < K; k += 128u) *(HVX_Vector *)(dst_u8 + k) = v_x80;
            if (r < HF_A1ZB_MAX_ROWS) {
                hf_a1zb_row_sa[r] = 0.0f;
                hf_a1zb_row_zpm128[r] = 0.0f;
            }
            continue;
        }
        if (q < 3u && r + 1u < s->M) {
            const void *nxt = in_f32 ? (const void *)(a32 + (size_t)(r + 1u) * K)
                                     : (const void *)(a16 + (size_t)(r + 1u) * K);
            hf_a1zb_l2fetch_1d(nxt, row_b);
        }

        float inv_rms = 1.0f;
        if (s->do_op70) {
            HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
            if (in_bf16) {
                const uint16_t *xr = a16 + (size_t)r * K;
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_VectorPair p01 = hf_a1zb_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(xr + k +  0u) : hf_a1zb_load_u(xr + k +  0u));
                    const HVX_VectorPair p23 = hf_a1zb_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(xr + k + 64u) : hf_a1zb_load_u(xr + k + 64u));
                    const HVX_Vector x0 = Q6_V_lo_W(p01), x1 = Q6_V_hi_W(p01);
                    const HVX_Vector x2 = Q6_V_lo_W(p23), x3 = Q6_V_hi_W(p23);
                    s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, x0), Q6_Vsf_vmpy_VsfVsf(x1, x1)));
                    s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, x2), Q6_Vsf_vmpy_VsfVsf(x3, x3)));
                }
            } else if (!in_f32) {
                const uint16_t *xr = a16 + (size_t)r * K;
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_Vector h0 = a_aligned ? *(const HVX_Vector *)(xr + k +  0u) : hf_a1zb_load_u(xr + k +  0u);
                    const HVX_Vector h1 = a_aligned ? *(const HVX_Vector *)(xr + k + 64u) : hf_a1zb_load_u(xr + k + 64u);
                    const HVX_VectorPair sq0 = Q6_Wsf_vmpy_VhfVhf(h0, h0);
                    const HVX_VectorPair sq1 = Q6_Wsf_vmpy_VhfVhf(h1, h1);
                    s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq0), Q6_V_hi_W(sq0)));
                    s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(sq1), Q6_V_hi_W(sq1)));
                }
            } else {
                const float *xr = a32 + (size_t)r * K;
                for (uint32_t k = 0u; k < K; k += 128u) {
                    const HVX_Vector x0 = a_aligned ? *(const HVX_Vector *)(xr + k +  0u) : hf_a1zb_load_u(xr + k +  0u);
                    const HVX_Vector x1 = a_aligned ? *(const HVX_Vector *)(xr + k + 32u) : hf_a1zb_load_u(xr + k + 32u);
                    const HVX_Vector x2 = a_aligned ? *(const HVX_Vector *)(xr + k + 64u) : hf_a1zb_load_u(xr + k + 64u);
                    const HVX_Vector x3 = a_aligned ? *(const HVX_Vector *)(xr + k + 96u) : hf_a1zb_load_u(xr + k + 96u);
                    s0 = Q6_Vsf_vadd_VsfVsf(s0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, x0), Q6_Vsf_vmpy_VsfVsf(x1, x1)));
                    s1 = Q6_Vsf_vadd_VsfVsf(s1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, x2), Q6_Vsf_vmpy_VsfVsf(x3, x3)));
                }
            }
            const float mean = hf_a1zb_hsum_f32(Q6_Vsf_vadd_VsfVsf(s0, s1)) * inv_K;
            inv_rms = (hf_a1zb_isfinite_f32(mean) && mean >= 0.0f)
                    ? hf_a1zb_rsqrtf_exact(mean + s->op70_eps) : 0.0f;
            if (!hf_a1zb_isfinite_f32(inv_rms)) inv_rms = 0.0f;
        }

        const HVX_Vector v_ir = hf_a1zb_vsplat_f32(inv_rms);
        HVX_Vector vmin = v_pinf, vmax = v_ninf;
        for (uint32_t k = 0u; k < K; k += 128u) {
            HVX_Vector x0, x1, x2, x3;
            if (in_bf16) {
                const uint16_t *xr = a16 + (size_t)r * K + k;
                const HVX_VectorPair p01 = hf_a1zb_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(xr +  0u) : hf_a1zb_load_u(xr +  0u));
                const HVX_VectorPair p23 = hf_a1zb_seq_bf16_to_f32pair(a_aligned ? *(const HVX_Vector *)(xr + 64u) : hf_a1zb_load_u(xr + 64u));
                x0 = Q6_V_lo_W(p01); x1 = Q6_V_hi_W(p01); x2 = Q6_V_lo_W(p23); x3 = Q6_V_hi_W(p23);
            } else if (!in_f32) {
                const uint16_t *xr = a16 + (size_t)r * K + k;
                const HVX_VectorPair p01 = hf_a1zb_seq_f16_to_f32pair(a_aligned ? *(const HVX_Vector *)(xr +  0u) : hf_a1zb_load_u(xr +  0u));
                const HVX_VectorPair p23 = hf_a1zb_seq_f16_to_f32pair(a_aligned ? *(const HVX_Vector *)(xr + 64u) : hf_a1zb_load_u(xr + 64u));
                x0 = Q6_V_lo_W(p01); x1 = Q6_V_hi_W(p01); x2 = Q6_V_lo_W(p23); x3 = Q6_V_hi_W(p23);
            } else {
                const float *xr = a32 + (size_t)r * K + k;
                x0 = a_aligned ? *(const HVX_Vector *)(xr +  0u) : hf_a1zb_load_u(xr +  0u);
                x1 = a_aligned ? *(const HVX_Vector *)(xr + 32u) : hf_a1zb_load_u(xr + 32u);
                x2 = a_aligned ? *(const HVX_Vector *)(xr + 64u) : hf_a1zb_load_u(xr + 64u);
                x3 = a_aligned ? *(const HVX_Vector *)(xr + 96u) : hf_a1zb_load_u(xr + 96u);
            }
            if (s->do_op70) {
                x0 = Q6_Vsf_vmpy_VsfVsf(x0, v_ir); x1 = Q6_Vsf_vmpy_VsfVsf(x1, v_ir);
                x2 = Q6_Vsf_vmpy_VsfVsf(x2, v_ir); x3 = Q6_Vsf_vmpy_VsfVsf(x3, v_ir);
            }
            if (s->eff_wf && !s->a_is_bf16_rot) {
                const float *wf = s->eff_wf + k;
                x0 = Q6_Vsf_vmpy_VsfVsf(x0, wf_al ? *(const HVX_Vector *)(wf +  0u) : hf_a1zb_load_u(wf +  0u));
                x1 = Q6_Vsf_vmpy_VsfVsf(x1, wf_al ? *(const HVX_Vector *)(wf + 32u) : hf_a1zb_load_u(wf + 32u));
                x2 = Q6_Vsf_vmpy_VsfVsf(x2, wf_al ? *(const HVX_Vector *)(wf + 64u) : hf_a1zb_load_u(wf + 64u));
                x3 = Q6_Vsf_vmpy_VsfVsf(x3, wf_al ? *(const HVX_Vector *)(wf + 96u) : hf_a1zb_load_u(wf + 96u));
            }
            if (s->use_h32 && !s->a_is_bf16_rot) hf_a1zb_fwht32_f32_x4(&x0, &x1, &x2, &x3);
            HVX_Vector *dp = (HVX_Vector *)(rf + k);
            dp[0] = x0; dp[1] = x1; dp[2] = x2; dp[3] = x3;
            vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(x0, x1), Q6_Vsf_vmin_VsfVsf(x2, x3)));
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, x1), Q6_Vsf_vmax_VsfVsf(x2, x3)));
        }

        float mn = hf_a1zb_hmin_f32(vmin);
        float mx = hf_a1zb_hmax_f32(vmax);
        if (mn > 0.0f) mn = 0.0f;
        if (mx < 0.0f) mx = 0.0f;
        float rng = mx - mn;
        if (rng < 1e-8f) rng = 1e-8f;
        const float inv = 255.0f * hf_a1zb_rcp_pos_f32(rng);
        int32_t zp = (int32_t)(-mn * inv + 0.5f);
        if (zp < 0) zp = 0;
        if (zp > 255) zp = 255;
        hf_a1zb_row_sa[r]     = rng * (1.0f / 255.0f);
        hf_a1zb_row_zpm128[r] = (float)(zp - 128);

        const HVX_Vector v_inv = hf_a1zb_vsplat_f32(inv);
        const HVX_Vector v_zpp = hf_a1zb_vsplat_f32((float)zp + 0.5f);
        for (uint32_t k = 0u; k < K; k += 128u) {
            const HVX_Vector *xp = (const HVX_Vector *)(rf + k);
            *(HVX_Vector *)(dst_u8 + k) = hf_a1zb_quant_4vec_u8(xp[0], xp[1], xp[2], xp[3], v_inv, v_zpp);
        }
    }

    for (uint32_t k = 0u; k < K; k += 128u) {
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(*(const HVX_Vector *)(hf_a1zb_u8_rg[ith][1] + k),
                                                   *(const HVX_Vector *)(hf_a1zb_u8_rg[ith][0] + k), -32);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(*(const HVX_Vector *)(hf_a1zb_u8_rg[ith][3] + k),
                                                   *(const HVX_Vector *)(hf_a1zb_u8_rg[ith][2] + k), -32);
        const HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -64);
        const HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -64);
        uint8_t *d4 = t_base + ((size_t)(k >> 5) << 11);
        *(HVX_Vector *)(d4 + 0u)    = Q6_V_lo_W(q01);
        *(HVX_Vector *)(d4 + 2048u) = Q6_V_hi_W(q01);
        *(HVX_Vector *)(d4 + 4096u) = Q6_V_lo_W(q23);
        *(HVX_Vector *)(d4 + 6144u) = Q6_V_hi_W(q23);
    }
}

static __attribute__((noinline)) void hf_a1zb_coop_pack_wave(uint32_t ith, uint32_t nth, void *arg) {
    hf_a1zb_ctx_t *s = (hf_a1zb_ctx_t *)arg;
    const uint32_t g0 = s->coop_w0 << 4;
    const uint32_t g1 = s->coop_w1 << 4;
    for (uint32_t g = g0 + ith; g < g1; g += nth) {
        hf_a1zb_pack_one_rg(s, g, ith);
    }
}

static __attribute__((noinline)) void hf_a1zb_dma_load_range(
    hf_a1zb_ctx_t *s, uint32_t n0, uint32_t bn_cur, uint32_t b_slot, uint32_t dst_pair_off,
    uint32_t *dma_cnt, bool async_hw
) {
    const size_t pair_w = (size_t)s->kt << 10;
    const size_t pair_h = (size_t)s->nseg << 10;
    const size_t wb     = (size_t)bn_cur * pair_w;
    const size_t hb     = (size_t)bn_cur * pair_h;

    s->weight_ddr_bytes += (uint64_t)(wb + hb) * (uint64_t)s->nw;

    if (s->use_hw_dma) hf_a1zb_hw_dma_begin(dma_cnt);
    for (uint32_t m_idx = 0u; m_idx < s->nw; ++m_idx) {
        const uint8_t *sw = s->wv[m_idx].w_ddr  + (size_t)n0 * pair_w;
        const uint8_t *sh = s->wv[m_idx].vh_ddr + (size_t)n0 * pair_h;
        uint8_t       *dw = s->vtcm_b[b_slot][m_idx]  + (size_t)dst_pair_off * pair_w;
        uint8_t       *dh = s->vtcm_vh[b_slot][m_idx] + (size_t)dst_pair_off * pair_h;

        if (s->use_hw_dma) {
            hf_a1zb_hw_dma_push(dma_cnt, dw, sw, wb, 1u);
            hf_a1zb_hw_dma_push(dma_cnt, dh, sh, hb, 0u);
        } else if (s->env->dma_copy_1d) {
            (void)s->env->dma_copy_1d(s->env, 0u, 1u, dw, sw, wb, false);
            (void)s->env->dma_copy_1d(s->env, 0u, 1u, dh, sh, hb, false);
        } else {
            memcpy(dw, sw, wb);
            memcpy(dh, sh, hb);
        }
    }
    if (s->use_hw_dma) {
        hf_a1zb_hw_dma_commit(dma_cnt);
        if (!async_hw) hf_a1zb_hw_dma_wait(dma_cnt);
    } else {
        hf_a1zb_syncht();
    }
}

static __attribute__((noinline)) void hf_a1zb_hmx_exec_microbatch(
    const hf_a1zb_ctx_t *s, uint32_t b_slot, uint32_t pj0, uint32_t bn_sub,
    uint32_t tile0, uint32_t ntiles, uint32_t rb, uint32_t e0, uint32_t ne
) {
    const uint32_t kt   = s->kt;
    const uint32_t segt = s->segt;
    const size_t   a_row_stride   = s->va_slot_b;
    const size_t   pair_wb        = (size_t)kt << 10;
    const size_t   pair_hb        = (size_t)s->nseg << 10;
    const size_t   vc_pair_stride = (size_t)ne << 13;

    asm volatile("mxclracc\n" ::: "memory");

    for (uint32_t m_idx = 0u; m_idx < s->nw; ++m_idx) {
        const uint8_t *vb = s->vtcm_b[b_slot][m_idx];
        const uint8_t *vh = s->vtcm_vh[b_slot][m_idx];
        uint8_t       *vc = s->vtcm_vc[rb][m_idx];
        const bool is_2x  = s->wv[m_idx].is_2x;

        if (is_2x) {

            const uint32_t a_seg_bytes = segt << 11;
            const uint32_t ra_full     = a_seg_bytes - 1u;
            const uint32_t rb_full     = (segt << 10) - 1u;
            const size_t   dst_step    = (size_t)bn_sub * vc_pair_stride;
            for (uint32_t j = 0u; j < bn_sub; ++j) {
                const uint8_t *vb_p = vb + (size_t)(pj0 + j) * pair_wb;
                const uint8_t *vh_p = vh + (size_t)(pj0 + j) * pair_hb;
                uint8_t *vc_j       = vc + (size_t)j * vc_pair_stride;
                for (uint32_t le = 0u; le < ne; ++le) {
                    const uint32_t e = e0 + le;
                    const uint32_t seg_k0 = e * segt;
                    const size_t a_seg_off = (size_t)seg_k0 << 11;
                    const uint8_t *bp = vb_p + ((size_t)seg_k0 << 10);
                    const uint32_t b_left = 0x100000u - ((uint32_t)(uintptr_t)bp & 0xFFFFFu);
                    const bool fast_b = (segt <= 32u) && ((segt << 10) <= b_left);
                    hf_a1zb_hmx_load_bias4(vh_p + ((size_t)e << 10));
                    uint8_t *dst = vc_j + ((size_t)le << 13);
                    const uint8_t *a_base = s->vtcm_a + a_seg_off;
                    if (fast_b) {
                        for (uint32_t i = 0u; i < ntiles; ++i) {
                            const uint8_t *ap = a_base + (size_t)s->slot_lut[tile0 + i] * a_row_stride;
                            if (((uint32_t)(uintptr_t)ap & 0xFFFFFu) + a_seg_bytes <= 0x100000u) {
                                asm volatile("{\n activation.ub = mxmem(%2, %0):deep:cm\n weight.n = mxmem(%3, %1):2x\n}\n"
                                             :: "r"(ra_full), "r"(rb_full), "r"(ap), "r"(bp) : "memory");
                            } else {
                                hf_a1zb_hmx_mpy_cm_i4_2x(ap, bp, segt);
                            }
                            hf_a1zb_hmx_drain_2b_cm_64(dst);
                            dst += dst_step;
                        }
                    } else {
                        for (uint32_t i = 0u; i < ntiles; ++i) {
                            const uint8_t *ap = a_base + (size_t)s->slot_lut[tile0 + i] * a_row_stride;
                            hf_a1zb_hmx_mpy_cm_i4_2x(ap, bp, segt);
                            hf_a1zb_hmx_drain_2b_cm_64(dst);
                            dst += dst_step;
                        }
                    }
                }
            }
        } else {

            const size_t half_stride = (size_t)kt << 9;
            for (uint32_t j = 0u; j < bn_sub; ++j) {
                const uint8_t *vb_p = vb + (size_t)(pj0 + j) * pair_wb;
                const uint8_t *vh_p = vh + (size_t)(pj0 + j) * pair_hb;
                for (uint32_t le = 0u; le < ne; ++le) {
                    const uint32_t e = e0 + le;
                    const uint32_t seg_k0 = e * segt;
                    const size_t a_seg_off = (size_t)seg_k0 << 11;
                    const size_t w_seg_off = (size_t)seg_k0 << 9;
                    const uint8_t *vh_e = vh_p + ((size_t)e << 10);
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        const uint8_t *bp = vb_p + (size_t)h * half_stride + w_seg_off;
                        hf_a1zb_hmx_load_bias2(vh_e + (h << 9));
                        for (uint32_t i = 0u; i < ntiles; ++i) {
                            const uint32_t sl = (uint32_t)s->slot_lut[tile0 + i];
                            hf_a1zb_hmx_mpy_cm_i4_1x(s->vtcm_a + (size_t)sl * a_row_stride + a_seg_off, bp, segt);
                            uint8_t *dst = vc + ((size_t)i * bn_sub + j) * vc_pair_stride + ((size_t)le << 13) + (h << 12);
                            hf_a1zb_hmx_drain_2b_cm_32(dst);
                        }
                    }
                }
            }
        }
    }
    hf_a1zb_syncht();
}

static __attribute__((noinline)) void hf_a1zb_hmx_coop_fn(void *arg) {
    const hf_a1zb_ctx_t *s = (const hf_a1zb_ctx_t *)arg;
    hf_a1zb_hmx_exec_microbatch(s, s->coop_b_buf, s->coop_pj0, s->coop_bn,
                                s->coop_t0, s->coop_ntiles, s->coop_rb, s->coop_e0, s->coop_ne);
}

static inline uint16_t *hf_a1zb_ystage_tile_ptr(const hf_a1zb_ctx_t *s, uint32_t tile) {
    const uint32_t vsl = (uint32_t)s->vy_slot_lut[tile];
    if (s->use_vy_vtcm) return (uint16_t *)(s->vtcm_vy + (size_t)vsl * s->vy_slot_b);
    return s->y_stage_f16 + (size_t)vsl * ((size_t)64u * s->N);
}

static inline __attribute__((always_inline)) void hf_a1zb_qmul4(
    HVX_Vector h0, HVX_Vector h1, HVX_Vector h2, HVX_Vector h3, HVX_Vector vsf,
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3
) {
    HVX_Vector r0, r1, r2, r3;
    __asm__(
        "%0.qf16 = vmpy(%4.hf,%8.hf)\n"
        "%1.qf16 = vmpy(%5.hf,%8.hf)\n"
        "%2.qf16 = vmpy(%6.hf,%8.hf)\n"
        "%3.qf16 = vmpy(%7.hf,%8.hf)\n"
        : "=&v"(r0), "=&v"(r1), "=&v"(r2), "=&v"(r3)
        : "v"(h0), "v"(h1), "v"(h2), "v"(h3), "v"(vsf)
    );
    *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3;
}

static inline __attribute__((always_inline)) void hf_a1zb_qmuladd4(
    HVX_Vector h0, HVX_Vector h1, HVX_Vector h2, HVX_Vector h3, HVX_Vector vsf,
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3
) {
    HVX_Vector p0, p1, p2, p3;
    HVX_Vector r0 = *a0, r1 = *a1, r2 = *a2, r3 = *a3;
    __asm__(
        "%0.qf16 = vmpy(%8.hf,%12.hf)\n"
        "%1.qf16 = vmpy(%9.hf,%12.hf)\n"
        "{\n %2.qf16 = vmpy(%10.hf,%12.hf)\n %4.qf16 = vadd(%4.qf16,%0.qf16)\n}\n"
        "{\n %3.qf16 = vmpy(%11.hf,%12.hf)\n %5.qf16 = vadd(%5.qf16,%1.qf16)\n}\n"
        "%6.qf16 = vadd(%6.qf16,%2.qf16)\n"
        "%7.qf16 = vadd(%7.qf16,%3.qf16)\n"
        : "=&v"(p0), "=&v"(p1), "=&v"(p2), "=&v"(p3),
          "+v"(r0), "+v"(r1), "+v"(r2), "+v"(r3)
        : "v"(h0), "v"(h1), "v"(h2), "v"(h3), "v"(vsf)
    );
    *a0 = r0; *a1 = r1; *a2 = r2; *a3 = r3;
}

static inline __attribute__((always_inline)) HVX_Vector hf_a1zb_qtoh(HVX_Vector a) {
    HVX_Vector r;
    __asm__("%0.hf = %1.qf16" : "=v"(r) : "v"(a));
    return r;
}

static inline __attribute__((always_inline)) void hf_a1zb_qtoh4(
    HVX_Vector a0, HVX_Vector a1, HVX_Vector a2, HVX_Vector a3,
    HVX_Vector *h0, HVX_Vector *h1, HVX_Vector *h2, HVX_Vector *h3
) {
    HVX_Vector r0, r1, r2, r3;
    __asm__(
        "%0.hf = %4.qf16\n"
        "%1.hf = %5.qf16\n"
        "%2.hf = %6.qf16\n"
        "%3.hf = %7.qf16\n"
        : "=&v"(r0), "=&v"(r1), "=&v"(r2), "=&v"(r3)
        : "v"(a0), "v"(a1), "v"(a2), "v"(a3)
    );
    *h0 = r0; *h1 = r1; *h2 = r2; *h3 = r3;
}

static inline __attribute__((always_inline)) void hf_a1zb_pipe_load_seg(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    const uint16_t *sfp, HVX_Vector vsign,
    HVX_Vector *u0_o, HVX_Vector *u1_o, HVX_Vector *u2_o, HVX_Vector *u3_o, HVX_Vector *vsf_o
) {
    HVX_Vector u0, u1, u2, u3, rsf;
    int32_t m1 = -1, m64 = -64;
    __asm__(
        "%[u0] = vmem(%[p0]+#0)\n"
        "%[u1] = vmem(%[p1]+#0)\n"
        "{\n vshuff(%[u0],%[u1],%[m1])\n %[u2] = vmem(%[p2]+#0)\n}\n"
        "%[u3] = vmem(%[p3]+#0)\n"
        "{\n vshuff(%[u2],%[u3],%[m1])\n %[sf] = vmem(%[sfp]+#0)\n}\n"
        "vshuff(%[u3],%[u1],%[m64])\n"
        "{\n vshuff(%[u2],%[u0],%[m64])\n %[u1] = vxor(%[u1],%[vs])\n %[u3] = vxor(%[u3],%[vs])\n}\n"
        "{\n %[u1].hf = %[u1].h\n %[u3].hf = %[u3].h\n %[u0] = vxor(%[u0],%[vs])\n %[u2] = vxor(%[u2],%[vs])\n}\n"
        "{\n %[u0].hf = %[u0].h\n %[u2].hf = %[u2].h\n}\n"
        : [u0]"=&v"(u0), [u1]"=&v"(u1), [u2]"=&v"(u2), [u3]"=&v"(u3), [sf]"=&v"(rsf)
        : [p0]"r"(p0), [p1]"r"(p1), [p2]"r"(p2), [p3]"r"(p3), [sfp]"r"(sfp),
          [vs]"v"(vsign), [m1]"r"(m1), [m64]"r"(m64)
        : "memory"
    );
    *u0_o = u0; *u1_o = u1; *u2_o = u2; *u3_o = u3; *vsf_o = rsf;
}

static inline __attribute__((always_inline)) void hf_a1zb_pipe_mul_load(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    const uint16_t *sfp, HVX_Vector vsign,
    HVX_Vector *out0, HVX_Vector *out1, HVX_Vector *out2, HVX_Vector *out3,
    HVX_Vector *u0_io, HVX_Vector *u1_io, HVX_Vector *u2_io, HVX_Vector *u3_io, HVX_Vector *vsf_io
) {
    HVX_Vector r0, r1, r2, r3;
    HVX_Vector u0 = *u0_io, u1 = *u1_io, u2 = *u2_io, u3 = *u3_io, rsf = *vsf_io;
    int32_t m1 = -1, m64 = -64;
    __asm__(
        "{\n %[r2].qf16 = vmpy(%[u0].hf,%[sf].hf)\n %[u0] = vmem(%[p0]+#0)\n}\n"
        "{\n %[r0].qf16 = vmpy(%[u1].hf,%[sf].hf)\n %[u1] = vmem(%[p1]+#0)\n}\n"
        "{\n %[r3].qf16 = vmpy(%[u2].hf,%[sf].hf)\n %[u2] = vmem(%[p2]+#0)\n}\n"
        "{\n %[r1].qf16 = vmpy(%[u3].hf,%[sf].hf)\n %[u3] = vmem(%[p3]+#0)\n}\n"
        "{\n vshuff(%[u0],%[u1],%[m1])\n %[sf] = vmem(%[sfp]+#0)\n}\n"
        "vshuff(%[u2],%[u3],%[m1])\n"
        "vshuff(%[u3],%[u1],%[m64])\n"
        "{\n vshuff(%[u2],%[u0],%[m64])\n %[u1] = vxor(%[u1],%[vs])\n %[u3] = vxor(%[u3],%[vs])\n}\n"
        "{\n %[u1].hf = %[u1].h\n %[u3].hf = %[u3].h\n %[u0] = vxor(%[u0],%[vs])\n %[u2] = vxor(%[u2],%[vs])\n}\n"
        "{\n %[u0].hf = %[u0].h\n %[u2].hf = %[u2].h\n}\n"
        : [r0]"=&v"(r0), [r1]"=&v"(r1), [r2]"=&v"(r2), [r3]"=&v"(r3),
          [u0]"+v"(u0), [u1]"+v"(u1), [u2]"+v"(u2), [u3]"+v"(u3), [sf]"+v"(rsf)
        : [p0]"r"(p0), [p1]"r"(p1), [p2]"r"(p2), [p3]"r"(p3), [sfp]"r"(sfp),
          [vs]"v"(vsign), [m1]"r"(m1), [m64]"r"(m64)
        : "memory"
    );
    *out0 = r0; *out1 = r1; *out2 = r2; *out3 = r3;
    *u0_io = u0; *u1_io = u1; *u2_io = u2; *u3_io = u3; *vsf_io = rsf;
}

static inline __attribute__((always_inline)) void hf_a1zb_pipe_madd_load(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    const uint16_t *sfp, HVX_Vector vsign,
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    HVX_Vector *t0, HVX_Vector *t1, HVX_Vector *t2, HVX_Vector *t3,
    HVX_Vector *u0_io, HVX_Vector *u1_io, HVX_Vector *u2_io, HVX_Vector *u3_io, HVX_Vector *vsf_io
) {
    HVX_Vector ra0 = *a0, ra1 = *a1, ra2 = *a2, ra3 = *a3;
    HVX_Vector rt0 = *t0, rt1 = *t1, rt2 = *t2, rt3 = *t3;
    HVX_Vector u0 = *u0_io, u1 = *u1_io, u2 = *u2_io, u3 = *u3_io, rsf = *vsf_io;
    int32_t m1 = -1, m64 = -64;
    __asm__(
        "{\n %[a2].qf16 = vadd(%[a2].qf16,%[t2].qf16)\n %[t2].qf16 = vmpy(%[u0].hf,%[sf].hf)\n %[u0] = vmem(%[p0]+#0)\n}\n"
        "{\n %[a0].qf16 = vadd(%[a0].qf16,%[t0].qf16)\n %[t0].qf16 = vmpy(%[u1].hf,%[sf].hf)\n %[u1] = vmem(%[p1]+#0)\n}\n"
        "{\n %[a3].qf16 = vadd(%[a3].qf16,%[t3].qf16)\n %[t3].qf16 = vmpy(%[u2].hf,%[sf].hf)\n %[u2] = vmem(%[p2]+#0)\n}\n"
        "{\n %[a1].qf16 = vadd(%[a1].qf16,%[t1].qf16)\n %[t1].qf16 = vmpy(%[u3].hf,%[sf].hf)\n %[u3] = vmem(%[p3]+#0)\n}\n"
        "{\n vshuff(%[u0],%[u1],%[m1])\n %[sf] = vmem(%[sfp]+#0)\n}\n"
        "vshuff(%[u2],%[u3],%[m1])\n"
        "vshuff(%[u3],%[u1],%[m64])\n"
        "{\n vshuff(%[u2],%[u0],%[m64])\n %[u1] = vxor(%[u1],%[vs])\n %[u3] = vxor(%[u3],%[vs])\n}\n"
        "{\n %[u1].hf = %[u1].h\n %[u3].hf = %[u3].h\n %[u0] = vxor(%[u0],%[vs])\n %[u2] = vxor(%[u2],%[vs])\n}\n"
        "{\n %[u0].hf = %[u0].h\n %[u2].hf = %[u2].h\n}\n"
        : [a0]"+v"(ra0), [a1]"+v"(ra1), [a2]"+v"(ra2), [a3]"+v"(ra3),
          [t0]"+v"(rt0), [t1]"+v"(rt1), [t2]"+v"(rt2), [t3]"+v"(rt3),
          [u0]"+v"(u0), [u1]"+v"(u1), [u2]"+v"(u2), [u3]"+v"(u3), [sf]"+v"(rsf)
        : [p0]"r"(p0), [p1]"r"(p1), [p2]"r"(p2), [p3]"r"(p3), [sfp]"r"(sfp),
          [vs]"v"(vsign), [m1]"r"(m1), [m64]"r"(m64)
        : "memory"
    );
    *a0 = ra0; *a1 = ra1; *a2 = ra2; *a3 = ra3;
    *t0 = rt0; *t1 = rt1; *t2 = rt2; *t3 = rt3;
    *u0_io = u0; *u1_io = u1; *u2_io = u2; *u3_io = u3; *vsf_io = rsf;
}

static inline __attribute__((always_inline)) void hf_a1zb_pipe_drain_final(
    HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3,
    HVX_Vector t0, HVX_Vector t1, HVX_Vector t2, HVX_Vector t3,
    HVX_Vector h0, HVX_Vector h1, HVX_Vector h2, HVX_Vector h3, HVX_Vector vsf
) {
    HVX_Vector ra0 = *a0, ra1 = *a1, ra2 = *a2, ra3 = *a3;
    HVX_Vector rt0 = t0, rt1 = t1, rt2 = t2, rt3 = t3;
    __asm__(
        "{\n %[a0].qf16 = vadd(%[a0].qf16,%[t0].qf16)\n %[t0].qf16 = vmpy(%[h0].hf,%[sf].hf)\n}\n"
        "{\n %[a1].qf16 = vadd(%[a1].qf16,%[t1].qf16)\n %[t1].qf16 = vmpy(%[h1].hf,%[sf].hf)\n}\n"
        "{\n %[a2].qf16 = vadd(%[a2].qf16,%[t2].qf16)\n %[t2].qf16 = vmpy(%[h2].hf,%[sf].hf)\n}\n"
        "{\n %[a3].qf16 = vadd(%[a3].qf16,%[t3].qf16)\n %[t3].qf16 = vmpy(%[h3].hf,%[sf].hf)\n}\n"
        "%[a0].qf16 = vadd(%[a0].qf16,%[t0].qf16)\n"
        "%[a1].qf16 = vadd(%[a1].qf16,%[t1].qf16)\n"
        "%[a2].qf16 = vadd(%[a2].qf16,%[t2].qf16)\n"
        "%[a3].qf16 = vadd(%[a3].qf16,%[t3].qf16)\n"
        : [a0]"+v"(ra0), [a1]"+v"(ra1), [a2]"+v"(ra2), [a3]"+v"(ra3),
          [t0]"+v"(rt0), [t1]"+v"(rt1), [t2]"+v"(rt2), [t3]"+v"(rt3)
        : [h0]"v"(h0), [h1]"v"(h1), [h2]"v"(h2), [h3]"v"(h3), [sf]"v"(vsf)
    );
    *a0 = ra0; *a1 = ra1; *a2 = ra2; *a3 = ra3;
}

static inline __attribute__((always_inline)) void hf_a1zb_accum_qf16_piped_aligned(
    const uint8_t *vc_pair, const uint16_t *sf_p, uint32_t rg, uint32_t ne, bool is_first,
    HVX_Vector v_sign, HVX_Vector *a0, HVX_Vector *a1, HVX_Vector *a2, HVX_Vector *a3
) {
    const uint8_t *p0 = vc_pair + ((size_t)rg << 7);
    const uint8_t *p1 = p0 + 0x0800u;
    const uint8_t *p2 = p0 + 0x1000u;
    const uint8_t *p3 = p0 + 0x1800u;
    const uint16_t *sfp = sf_p;
    HVX_Vector u0, u1, u2, u3, vsf, t0, t1, t2, t3;
    hf_a1zb_pipe_load_seg(p0, p1, p2, p3, sfp, v_sign, &u0, &u1, &u2, &u3, &vsf);
    p0 += 0x2000u; p1 += 0x2000u; p2 += 0x2000u; p3 += 0x2000u; sfp += 64u;
    if (is_first) {
        hf_a1zb_pipe_mul_load(p0, p1, p2, p3, sfp, v_sign, a0, a1, a2, a3, &u0, &u1, &u2, &u3, &vsf);
        p0 += 0x2000u; p1 += 0x2000u; p2 += 0x2000u; p3 += 0x2000u; sfp += 64u;
        if (ne == 2u) {
            hf_a1zb_qmuladd4(u1, u3, u0, u2, vsf, a0, a1, a2, a3);
            return;
        }
        hf_a1zb_pipe_mul_load(p0, p1, p2, p3, sfp, v_sign, &t0, &t1, &t2, &t3, &u0, &u1, &u2, &u3, &vsf);
        p0 += 0x2000u; p1 += 0x2000u; p2 += 0x2000u; p3 += 0x2000u; sfp += 64u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = 2u; k + 1u < ne; ++k) {
            hf_a1zb_pipe_madd_load(p0, p1, p2, p3, sfp, v_sign,
                                   a0, a1, a2, a3, &t0, &t1, &t2, &t3, &u0, &u1, &u2, &u3, &vsf);
            p0 += 0x2000u; p1 += 0x2000u; p2 += 0x2000u; p3 += 0x2000u; sfp += 64u;
        }
        hf_a1zb_pipe_drain_final(a0, a1, a2, a3, t0, t1, t2, t3, u1, u3, u0, u2, vsf);
    } else {
        hf_a1zb_pipe_mul_load(p0, p1, p2, p3, sfp, v_sign, &t0, &t1, &t2, &t3, &u0, &u1, &u2, &u3, &vsf);
        p0 += 0x2000u; p1 += 0x2000u; p2 += 0x2000u; p3 += 0x2000u; sfp += 64u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t k = 1u; k + 1u < ne; ++k) {
            hf_a1zb_pipe_madd_load(p0, p1, p2, p3, sfp, v_sign,
                                   a0, a1, a2, a3, &t0, &t1, &t2, &t3, &u0, &u1, &u2, &u3, &vsf);
            p0 += 0x2000u; p1 += 0x2000u; p2 += 0x2000u; p3 += 0x2000u; sfp += 64u;
        }
        hf_a1zb_pipe_drain_final(a0, a1, a2, a3, t0, t1, t2, t3, u1, u3, u0, u2, vsf);
    }
}

#define HF_A1ZB_ACCUM_QF16_64_BODY(VC_PAIR, SF_U16_PTR, LOAD_SF_EXPR, RG, NE, IS_FIRST, ACC0, ACC1, ACC2, ACC3, V_SIGN) do { \
    uint32_t _le0 = 0u;                                                                                                       \
    if ((IS_FIRST) && (NE) > 0u) {                                                                                            \
        const HVX_Vector *_o = (const HVX_Vector *)(VC_PAIR) + (RG);                                                          \
        const uint16_t *_sp = (SF_U16_PTR);                                                                                   \
        const HVX_Vector _vsf = (LOAD_SF_EXPR);                                                                               \
        const HVX_VectorPair _a   = Q6_W_vshuff_VVR(_o[0],  _o[16], -1);                                                      \
        const HVX_VectorPair _b   = Q6_W_vshuff_VVR(_o[32], _o[48], -1);                                                      \
        const HVX_VectorPair _r01 = Q6_W_vshuff_VVR(Q6_V_lo_W(_b), Q6_V_lo_W(_a), -64);                                       \
        const HVX_VectorPair _r23 = Q6_W_vshuff_VVR(Q6_V_hi_W(_b), Q6_V_hi_W(_a), -64);                                       \
        const HVX_Vector _h0 = Q6_Vhf_equals_Vh(Q6_V_vxor_VV(Q6_V_lo_W(_r01), (V_SIGN)));                                     \
        const HVX_Vector _h1 = Q6_Vhf_equals_Vh(Q6_V_vxor_VV(Q6_V_hi_W(_r01), (V_SIGN)));                                     \
        const HVX_Vector _h2 = Q6_Vhf_equals_Vh(Q6_V_vxor_VV(Q6_V_lo_W(_r23), (V_SIGN)));                                     \
        const HVX_Vector _h3 = Q6_Vhf_equals_Vh(Q6_V_vxor_VV(Q6_V_hi_W(_r23), (V_SIGN)));                                     \
        hf_a1zb_qmul4(_h0, _h1, _h2, _h3, _vsf, &(ACC0), &(ACC1), &(ACC2), &(ACC3));                                          \
        _le0 = 1u;                                                                                                            \
    }                                                                                                                         \
    for (uint32_t _le = _le0; _le < (NE); ++_le) {                                                                            \
        const HVX_Vector *_o = (const HVX_Vector *)((VC_PAIR) + ((size_t)_le << 13)) + (RG);                                  \
        const uint16_t *_sp = (SF_U16_PTR) + ((size_t)_le << 6);                                                              \
        const HVX_Vector _vsf = (LOAD_SF_EXPR);                                                                               \
        const HVX_VectorPair _a   = Q6_W_vshuff_VVR(_o[0],  _o[16], -1);                                                      \
        const HVX_VectorPair _b   = Q6_W_vshuff_VVR(_o[32], _o[48], -1);                                                      \
        const HVX_VectorPair _r01 = Q6_W_vshuff_VVR(Q6_V_lo_W(_b), Q6_V_lo_W(_a), -64);                                       \
        const HVX_VectorPair _r23 = Q6_W_vshuff_VVR(Q6_V_hi_W(_b), Q6_V_hi_W(_a), -64);                                       \
        const HVX_Vector _h0 = Q6_Vhf_equals_Vh(Q6_V_vxor_VV(Q6_V_lo_W(_r01), (V_SIGN)));                                     \
        const HVX_Vector _h1 = Q6_Vhf_equals_Vh(Q6_V_vxor_VV(Q6_V_hi_W(_r01), (V_SIGN)));                                     \
        const HVX_Vector _h2 = Q6_Vhf_equals_Vh(Q6_V_vxor_VV(Q6_V_lo_W(_r23), (V_SIGN)));                                     \
        const HVX_Vector _h3 = Q6_Vhf_equals_Vh(Q6_V_vxor_VV(Q6_V_hi_W(_r23), (V_SIGN)));                                     \
        hf_a1zb_qmuladd4(_h0, _h1, _h2, _h3, _vsf, &(ACC0), &(ACC1), &(ACC2), &(ACC3));                                       \
    }                                                                                                                         \
} while (0)

#define HF_A1ZB_ACCUM_QF16_64(VC_PAIR, SF_U16_PTR, SF_AL, RG, NE, IS_FIRST, ACC0, ACC1, ACC2, ACC3, V_SIGN) do {              \
    if ((SF_AL) && (NE) >= 2u) {                                                                                              \
        hf_a1zb_accum_qf16_piped_aligned((VC_PAIR), (SF_U16_PTR), (RG), (NE), (IS_FIRST), (V_SIGN),                           \
                                         &(ACC0), &(ACC1), &(ACC2), &(ACC3));                                                 \
    } else if ((SF_AL)) {                                                                                                     \
        HF_A1ZB_ACCUM_QF16_64_BODY((VC_PAIR), (SF_U16_PTR), *(const HVX_Vector *)_sp, (RG), (NE), (IS_FIRST),                 \
                                   (ACC0), (ACC1), (ACC2), (ACC3), (V_SIGN));                                                 \
    } else {                                                                                                                  \
        HF_A1ZB_ACCUM_QF16_64_BODY((VC_PAIR), (SF_U16_PTR), hf_a1zb_load_u(_sp), (RG), (NE), (IS_FIRST),                      \
                                   (ACC0), (ACC1), (ACC2), (ACC3), (V_SIGN));                                                 \
    }                                                                                                                         \
} while (0)

#define HF_A1ZB_UNPACK_NSEG1_64(VC_PAIR, RG, R0, R1, R2, R3, V_SIGN) do {                            \
    const HVX_Vector *_o = (const HVX_Vector *)(VC_PAIR) + (RG);                                     \
    const HVX_VectorPair _a   = Q6_W_vshuff_VVR(_o[0],  _o[16], -1);                                 \
    const HVX_VectorPair _b   = Q6_W_vshuff_VVR(_o[32], _o[48], -1);                                 \
    const HVX_VectorPair _r01 = Q6_W_vshuff_VVR(Q6_V_lo_W(_b), Q6_V_lo_W(_a), -64);                  \
    const HVX_VectorPair _r23 = Q6_W_vshuff_VVR(Q6_V_hi_W(_b), Q6_V_hi_W(_a), -64);                  \
    (R0) = Q6_V_vxor_VV(Q6_V_lo_W(_r01), (V_SIGN));                                                  \
    (R1) = Q6_V_vxor_VV(Q6_V_hi_W(_r01), (V_SIGN));                                                  \
    (R2) = Q6_V_vxor_VV(Q6_V_lo_W(_r23), (V_SIGN));                                                  \
    (R3) = Q6_V_vxor_VV(Q6_V_hi_W(_r23), (V_SIGN));                                                  \
} while (0)

#define HF_A1ZB_DEQUANT_QF16_ROW(ACC, ROW_IDX, SC0, SC1, WS0, WS1, ONE_H, Y0_OUT, Y1_OUT) do {       \
    const HVX_Vector _vsa  = hf_a1zb_vsplat_f32(hf_a1zb_row_sa[(ROW_IDX)]);                          \
    const HVX_Vector _vzpm = hf_a1zb_vsplat_f32(hf_a1zb_row_zpm128[(ROW_IDX)]);                      \
    const HVX_Vector _vhf  = hf_a1zb_qtoh((ACC));                                                    \
    const HVX_VectorPair _f = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(_vhf), (ONE_H));                    \
    (Y0_OUT) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(                                                \
        Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(_f), (SC0)), Q6_Vsf_vmpy_VsfVsf(_vzpm, (WS0))), _vsa);          \
    (Y1_OUT) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(                                                \
        Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(_f), (SC1)), Q6_Vsf_vmpy_VsfVsf(_vzpm, (WS1))), _vsa);          \
} while (0)

#define HF_A1ZB_DEQUANT_S16_ROW(S16V, ROW_IDX, SC0, SC1, WS0, WS1, Y0_OUT, Y1_OUT) do {              \
    const HVX_Vector _vsa  = hf_a1zb_vsplat_f32(hf_a1zb_row_sa[(ROW_IDX)]);                          \
    const HVX_Vector _vzpm = hf_a1zb_vsplat_f32(hf_a1zb_row_zpm128[(ROW_IDX)]);                      \
    const HVX_VectorPair _i = Q6_Ww_vunpack_Vh((S16V));                                              \
    (Y0_OUT) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(                                                \
        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(_i)), (SC0)), Q6_Vsf_vmpy_VsfVsf(_vzpm, (WS0))), _vsa); \
    (Y1_OUT) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(                                                \
        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(_i)), (SC1)), Q6_Vsf_vmpy_VsfVsf(_vzpm, (WS1))), _vsa); \
} while (0)

static __attribute__((noinline)) void hf_a1zb_hvx_accum_nonfinal_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t e0, uint32_t ne, uint32_t rg_start, uint32_t rg_step
) {
    const uint32_t nseg     = s->nseg;
    const bool is_first     = (e0 == 0u);
    const HVX_Vector v_sign = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const size_t vc_pair_stride = (size_t)ne << 13;

    for (uint32_t rg = rg_start; rg < 16u; rg += rg_step) {
        const uint32_t r0 = (tile << 6) + (rg << 2);
        if (r0 >= s->M) break;

        for (uint32_t m_idx = 0u; m_idx < s->nw; ++m_idx) {
            const uint8_t  *vc_base = s->vtcm_vc[rb][m_idx];
            const uint16_t *sf_ddr  = s->wv[m_idx].seg_sf16_ddr;
            const bool sf_al        = (((uintptr_t)sf_ddr & 127u) == 0u);
            for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
                const size_t u = ((size_t)pos * bn_cur + bj) * 16u + rg;
                HVX_Vector *acc_p = (HVX_Vector *)(s->vtcm_acc[m_idx] + (u << 9));
                HVX_Vector acc0, acc1, acc2, acc3;
                if (!is_first) {
                    acc0 = acc_p[0]; acc1 = acc_p[1]; acc2 = acc_p[2]; acc3 = acc_p[3];
                } else {
                    acc0 = Q6_V_vzero(); acc1 = Q6_V_vzero(); acc2 = Q6_V_vzero(); acc3 = Q6_V_vzero();
                }
                const uint8_t  *vc_pair = vc_base + ((size_t)pos * bn_cur + bj) * vc_pair_stride;
                const uint16_t *sf_p    = sf_ddr + (((size_t)(n0 + bj) * nseg + e0) << 6);
                HF_A1ZB_ACCUM_QF16_64(vc_pair, sf_p, sf_al, rg, ne, is_first, acc0, acc1, acc2, acc3, v_sign);
                acc_p[0] = acc0; acc_p[1] = acc1; acc_p[2] = acc2; acc_p[3] = acc3;
            }
        }
    }
}

static inline __attribute__((always_inline)) void hf_a1zb_emit_op20_row64(
    const hf_a1zb_ctx_t *s, uint32_t r, uint32_t col0, uint32_t n0_32,
    HVX_Vector y0, HVX_Vector y1
) {
    const bool col_al = ((col0 & 63u) == 0u) && ((n0_32 & 1u) == 0u) && ((s->N & 63u) == 0u);
    if (s->c_is_bf16) {
        uint16_t *dst = (uint16_t *)(uintptr_t)s->op->va_c + (size_t)r * s->N + col0;
        const HVX_Vector ob = hf_a1zb_f32pair_to_seq_bf16_rne(y0, y1);
        if (col_al && (((uintptr_t)dst & 127u) == 0u)) hf_a1zb_store_nt_aligned(dst, ob);
        else hf_a1zb_store_u(dst, ob);
    } else if (s->c_is_f16) {
        uint16_t *dst = (uint16_t *)(uintptr_t)s->op->va_c + (size_t)r * s->N + col0;
        const HVX_Vector oh = hf_a1zb_f32pair_to_seq_f16(y0, y1);
        if (col_al && (((uintptr_t)dst & 127u) == 0u)) hf_a1zb_store_nt_aligned(dst, oh);
        else hf_a1zb_store_u(dst, oh);
    } else {
        float *dst = (float *)(uintptr_t)s->op->va_c + (size_t)r * s->N + col0;
        if (col_al && (((uintptr_t)dst & 127u) == 0u)) {
            hf_a1zb_store_nt_aligned(dst +  0u, y0);
            hf_a1zb_store_nt_aligned(dst + 32u, y1);
        } else {
            hf_a1zb_store_u(dst +  0u, y0);
            hf_a1zb_store_u(dst + 32u, y1);
        }
    }
}

static inline __attribute__((always_inline)) void hf_a1zb_emit_postnorm_row64(
    uint32_t N, uint32_t r_in_tile, uint32_t col0,
    uint16_t *y_tile, bool y_al, HVX_Vector y0, HVX_Vector y1, HVX_Vector *vsq_qf_io
) {
    const HVX_Vector sq_pair = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(y0, y0), Q6_Vqf32_vmpy_VsfVsf(y1, y1));
    *vsq_qf_io = Q6_Vqf32_vadd_Vqf32Vqf32(*vsq_qf_io, sq_pair);
    uint16_t *dy = y_tile + (size_t)r_in_tile * N + col0;
    const HVX_Vector ob = hf_a1zb_f32pair_to_seq_bf16_rne(y0, y1);
    if (y_al) *(HVX_Vector *)dy = ob;
    else      hf_a1zb_store_u(dy, ob);
}

static inline __attribute__((always_inline)) void hf_a1zb_emit_gateres_row64(
    const hf_a1zb_ctx_t *s, uint32_t r, uint32_t col0, uint32_t n0_32,
    HVX_Vector y0, HVX_Vector y1
) {
    const bool col_al = ((col0 & 63u) == 0u) && ((n0_32 & 1u) == 0u) && ((s->N & 63u) == 0u);
    const HVX_Vector ga = hf_a1zb_load_u(s->post_eff_w + col0 +  0u);
    const HVX_Vector gb = hf_a1zb_load_u(s->post_eff_w + col0 + 32u);
    if (s->x_is_f32) {
        const float *xr = (const float *)(uintptr_t)s->op->va_b3 + (size_t)r * s->N + col0;
        float       *xo = (float *)(uintptr_t)s->op->va_c + (size_t)r * s->N + col0;
        hf_a1zb_store_u(xo +  0u, Q6_Vsf_vadd_VsfVsf(hf_a1zb_load_u(xr +  0u), Q6_Vsf_vmpy_VsfVsf(ga, y0)));
        hf_a1zb_store_u(xo + 32u, Q6_Vsf_vadd_VsfVsf(hf_a1zb_load_u(xr + 32u), Q6_Vsf_vmpy_VsfVsf(gb, y1)));
    } else if (s->x_is_bf16) {
        const uint16_t *xr = (const uint16_t *)(uintptr_t)s->op->va_b3 + (size_t)r * s->N + col0;
        uint16_t       *xo = (uint16_t *)(uintptr_t)s->op->va_c + (size_t)r * s->N + col0;
        const HVX_VectorPair xp = hf_a1zb_seq_bf16_to_f32pair(hf_a1zb_load_u(xr));
        const HVX_Vector ob = hf_a1zb_f32pair_to_seq_bf16_rne(
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, y0)),
            Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(gb, y1)));
        if (col_al && (((uintptr_t)xo & 127u) == 0u)) *(HVX_Vector *)xo = ob;
        else hf_a1zb_store_u(xo, ob);
    } else {
        const uint16_t *xr = (const uint16_t *)(uintptr_t)s->op->va_b3 + (size_t)r * s->N + col0;
        uint16_t       *xo = (uint16_t *)(uintptr_t)s->op->va_c + (size_t)r * s->N + col0;
        const HVX_VectorPair xp = hf_a1zb_seq_f16_to_f32pair(hf_a1zb_load_u(xr));
        const HVX_Vector oh = hf_a1zb_f32pair_to_seq_f16(
            Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(ga, y0)),
            Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(gb, y1)));
        if (col_al && (((uintptr_t)xo & 127u) == 0u)) *(HVX_Vector *)xo = oh;
        else hf_a1zb_store_u(xo, oh);
    }
}

static __attribute__((noinline)) void hf_a1zb_hvx_epilogue_op20_nseg1_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t rg_start, uint32_t rg_step
) {
    const uint32_t n0_32  = n0 << 1;
    const HVX_Vector v_sign = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const uint8_t *vc_base  = s->vtcm_vc[rb][0];
    const float   *sup_ddr  = s->wv[0].super_sc_ddr;
    const float   *weff_ddr = s->wv[0].weff_sum_ddr;
    const bool sup_al  = (((uintptr_t)sup_ddr  & 127u) == 0u);
    const bool weff_al = (((uintptr_t)weff_ddr & 127u) == 0u);

    for (uint32_t rg = rg_start; rg < 16u; rg += rg_step) {
        const uint32_t r0 = (tile << 6) + (rg << 2);
        if (r0 >= s->M) break;
        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t col0 = (n0 + bj) << 6;
            const uint8_t *vc_pair = vc_base + (((size_t)pos * bn_cur + bj) << 13);
            HVX_Vector s0, s1, s2, s3;
            HF_A1ZB_UNPACK_NSEG1_64(vc_pair, rg, s0, s1, s2, s3, v_sign);
            const HVX_Vector sc0 = sup_al  ? *(const HVX_Vector *)(sup_ddr  + col0 +  0u) : hf_a1zb_load_u(sup_ddr  + col0 +  0u);
            const HVX_Vector sc1 = sup_al  ? *(const HVX_Vector *)(sup_ddr  + col0 + 32u) : hf_a1zb_load_u(sup_ddr  + col0 + 32u);
            const HVX_Vector ws0 = weff_al ? *(const HVX_Vector *)(weff_ddr + col0 +  0u) : hf_a1zb_load_u(weff_ddr + col0 +  0u);
            const HVX_Vector ws1 = weff_al ? *(const HVX_Vector *)(weff_ddr + col0 + 32u) : hf_a1zb_load_u(weff_ddr + col0 + 32u);
            HVX_Vector y0, y1;
            if (r0 + 0u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(s0, r0 + 0u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_op20_row64(s, r0 + 0u, col0, n0_32, y0, y1); }
            if (r0 + 1u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(s1, r0 + 1u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_op20_row64(s, r0 + 1u, col0, n0_32, y0, y1); }
            if (r0 + 2u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(s2, r0 + 2u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_op20_row64(s, r0 + 2u, col0, n0_32, y0, y1); }
            if (r0 + 3u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(s3, r0 + 3u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_op20_row64(s, r0 + 3u, col0, n0_32, y0, y1); }
        }
    }
}

static __attribute__((noinline)) void hf_a1zb_hvx_epilogue_op20_qf16_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t e0, uint32_t ne, uint32_t rg_start, uint32_t rg_step
) {
    const uint32_t nseg   = s->nseg;
    const bool is_first   = (e0 == 0u);
    const uint32_t n0_32  = n0 << 1;
    const HVX_Vector v_sign  = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const HVX_Vector v_one_h = Q6_Vh_vsplat_R(0x3C00);
    const uint8_t  *vc_base  = s->vtcm_vc[rb][0];
    const uint16_t *sf_ddr   = s->wv[0].seg_sf16_ddr;
    const float    *sup_ddr  = s->wv[0].super_sc_ddr;
    const float    *weff_ddr = s->wv[0].weff_sum_ddr;
    const bool sf_al   = (((uintptr_t)sf_ddr   & 127u) == 0u);
    const bool sup_al  = (((uintptr_t)sup_ddr  & 127u) == 0u);
    const bool weff_al = (((uintptr_t)weff_ddr & 127u) == 0u);
    const size_t vc_pair_stride = (size_t)ne << 13;

    for (uint32_t rg = rg_start; rg < 16u; rg += rg_step) {
        const uint32_t r0 = (tile << 6) + (rg << 2);
        if (r0 >= s->M) break;
        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t p_idx = n0 + bj;
            const uint32_t col0  = p_idx << 6;
            HVX_Vector acc0, acc1, acc2, acc3;
            if (!is_first && s->vtcm_acc[0]) {
                const size_t u = ((size_t)pos * bn_cur + bj) * 16u + rg;
                const HVX_Vector *ap = (const HVX_Vector *)(s->vtcm_acc[0] + (u << 9));
                acc0 = ap[0]; acc1 = ap[1]; acc2 = ap[2]; acc3 = ap[3];
            } else {
                acc0 = Q6_V_vzero(); acc1 = Q6_V_vzero(); acc2 = Q6_V_vzero(); acc3 = Q6_V_vzero();
            }
            const uint8_t  *vc_pair = vc_base + ((size_t)pos * bn_cur + bj) * vc_pair_stride;
            const uint16_t *sf_p    = sf_ddr + (((size_t)p_idx * nseg + e0) << 6);
            HF_A1ZB_ACCUM_QF16_64(vc_pair, sf_p, sf_al, rg, ne, is_first, acc0, acc1, acc2, acc3, v_sign);

            const HVX_Vector sc0 = sup_al  ? *(const HVX_Vector *)(sup_ddr  + col0 +  0u) : hf_a1zb_load_u(sup_ddr  + col0 +  0u);
            const HVX_Vector sc1 = sup_al  ? *(const HVX_Vector *)(sup_ddr  + col0 + 32u) : hf_a1zb_load_u(sup_ddr  + col0 + 32u);
            const HVX_Vector ws0 = weff_al ? *(const HVX_Vector *)(weff_ddr + col0 +  0u) : hf_a1zb_load_u(weff_ddr + col0 +  0u);
            const HVX_Vector ws1 = weff_al ? *(const HVX_Vector *)(weff_ddr + col0 + 32u) : hf_a1zb_load_u(weff_ddr + col0 + 32u);
            HVX_Vector y0, y1;
            if (r0 + 0u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(acc0, r0 + 0u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); hf_a1zb_emit_op20_row64(s, r0 + 0u, col0, n0_32, y0, y1); }
            if (r0 + 1u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(acc1, r0 + 1u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); hf_a1zb_emit_op20_row64(s, r0 + 1u, col0, n0_32, y0, y1); }
            if (r0 + 2u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(acc2, r0 + 2u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); hf_a1zb_emit_op20_row64(s, r0 + 2u, col0, n0_32, y0, y1); }
            if (r0 + 3u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(acc3, r0 + 3u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); hf_a1zb_emit_op20_row64(s, r0 + 3u, col0, n0_32, y0, y1); }
        }
    }
}

static __attribute__((noinline)) void hf_a1zb_hvx_epilogue_post_nseg1_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t rg_start, uint32_t rg_step
) {
    const uint32_t n0_32    = n0 << 1;
    const HVX_Vector v_sign = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const uint8_t *vc_base  = s->vtcm_vc[rb][0];
    const float   *sup_ddr  = s->wv[0].super_sc_ddr;
    const float   *weff_ddr = s->wv[0].weff_sum_ddr;
    const bool sup_al  = (((uintptr_t)sup_ddr  & 127u) == 0u);
    const bool weff_al = (((uintptr_t)weff_ddr & 127u) == 0u);
    uint16_t *y_tile   = s->gate_only ? NULL : hf_a1zb_ystage_tile_ptr(s, tile);
    const bool y_al    = (y_tile != NULL) && (((uintptr_t)y_tile & 127u) == 0u) && ((s->N & 63u) == 0u);

    for (uint32_t rg = rg_start; rg < 16u; rg += rg_step) {
        const uint32_t r0 = (tile << 6) + (rg << 2);
        if (r0 >= s->M) break;
        HVX_Vector vsq0 = Q6_V_vzero(), vsq1 = Q6_V_vzero(), vsq2 = Q6_V_vzero(), vsq3 = Q6_V_vzero();

        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t col0 = (n0 + bj) << 6;
            const uint8_t *vc_pair = vc_base + (((size_t)pos * bn_cur + bj) << 13);
            HVX_Vector s0, s1, s2, s3;
            HF_A1ZB_UNPACK_NSEG1_64(vc_pair, rg, s0, s1, s2, s3, v_sign);
            const HVX_Vector sc0 = sup_al  ? *(const HVX_Vector *)(sup_ddr  + col0 +  0u) : hf_a1zb_load_u(sup_ddr  + col0 +  0u);
            const HVX_Vector sc1 = sup_al  ? *(const HVX_Vector *)(sup_ddr  + col0 + 32u) : hf_a1zb_load_u(sup_ddr  + col0 + 32u);
            const HVX_Vector ws0 = weff_al ? *(const HVX_Vector *)(weff_ddr + col0 +  0u) : hf_a1zb_load_u(weff_ddr + col0 +  0u);
            const HVX_Vector ws1 = weff_al ? *(const HVX_Vector *)(weff_ddr + col0 + 32u) : hf_a1zb_load_u(weff_ddr + col0 + 32u);
            HVX_Vector y0, y1;
            if (!s->gate_only) {

#define HF_A1ZB_DEQUANT_S16_U_ROW(S16V, ROW_IDX, SC0, SC1, WS0, WS1, U0_OUT, U1_OUT) do {            \
    const HVX_Vector _vzpm = hf_a1zb_vsplat_f32(hf_a1zb_row_zpm128[(ROW_IDX)]);                      \
    const HVX_VectorPair _i = Q6_Ww_vunpack_Vh((S16V));                                              \
    (U0_OUT) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(                                         \
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(_i)), (SC0)), Q6_Vqf32_vmpy_VsfVsf(_vzpm, (WS0)))); \
    (U1_OUT) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(                                         \
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(_i)), (SC1)), Q6_Vqf32_vmpy_VsfVsf(_vzpm, (WS1)))); \
} while (0)
                if (r0 + 0u < s->M) { HF_A1ZB_DEQUANT_S16_U_ROW(s0, r0 + 0u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_postnorm_row64(s->N, (rg << 2) + 0u, col0, y_tile, y_al, y0, y1, &vsq0); }
                if (r0 + 1u < s->M) { HF_A1ZB_DEQUANT_S16_U_ROW(s1, r0 + 1u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_postnorm_row64(s->N, (rg << 2) + 1u, col0, y_tile, y_al, y0, y1, &vsq1); }
                if (r0 + 2u < s->M) { HF_A1ZB_DEQUANT_S16_U_ROW(s2, r0 + 2u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_postnorm_row64(s->N, (rg << 2) + 2u, col0, y_tile, y_al, y0, y1, &vsq2); }
                if (r0 + 3u < s->M) { HF_A1ZB_DEQUANT_S16_U_ROW(s3, r0 + 3u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_postnorm_row64(s->N, (rg << 2) + 3u, col0, y_tile, y_al, y0, y1, &vsq3); }
#undef HF_A1ZB_DEQUANT_S16_U_ROW
            } else {
                if (r0 + 0u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(s0, r0 + 0u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_gateres_row64(s, r0 + 0u, col0, n0_32, y0, y1); }
                if (r0 + 1u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(s1, r0 + 1u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_gateres_row64(s, r0 + 1u, col0, n0_32, y0, y1); }
                if (r0 + 2u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(s2, r0 + 2u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_gateres_row64(s, r0 + 2u, col0, n0_32, y0, y1); }
                if (r0 + 3u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(s3, r0 + 3u, sc0, sc1, ws0, ws1, y0, y1); hf_a1zb_emit_gateres_row64(s, r0 + 3u, col0, n0_32, y0, y1); }
            }
        }
        if (!s->gate_only) {
            float rsq0, rsq1, rsq2, rsq3;
            hf_a1zb_hsum4_f32(Q6_Vsf_equals_Vqf32(vsq0), Q6_Vsf_equals_Vqf32(vsq1),
                              Q6_Vsf_equals_Vqf32(vsq2), Q6_Vsf_equals_Vqf32(vsq3),
                              &rsq0, &rsq1, &rsq2, &rsq3);
            if (r0 + 0u < s->M) hf_a1zb_row_sq_s[rb][r0 + 0u] += rsq0;
            if (r0 + 1u < s->M) hf_a1zb_row_sq_s[rb][r0 + 1u] += rsq1;
            if (r0 + 2u < s->M) hf_a1zb_row_sq_s[rb][r0 + 2u] += rsq2;
            if (r0 + 3u < s->M) hf_a1zb_row_sq_s[rb][r0 + 3u] += rsq3;
        }
    }
}

#define HF_A1ZB_DEQUANT_HF_ROW_S(VHF, SA_F, ZPM_F, SC0, SC1, WS0, WS1, ONE_H, Y0_OUT, Y1_OUT) do {  \
    const HVX_Vector _vsa  = hf_a1zb_vsplat_f32((SA_F));                                             \
    const HVX_Vector _vzpm = hf_a1zb_vsplat_f32((ZPM_F));                                            \
    const HVX_VectorPair _f = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh((VHF)), (ONE_H));                   \
    const HVX_Vector _d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(                             \
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(_f), (SC0)), Q6_Vqf32_vmpy_VsfVsf(_vzpm, (WS0))));            \
    const HVX_Vector _d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(                             \
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(_f), (SC1)), Q6_Vqf32_vmpy_VsfVsf(_vzpm, (WS1))));            \
    (Y0_OUT) = Q6_Vsf_vmpy_VsfVsf(_d0, _vsa);                                                        \
    (Y1_OUT) = Q6_Vsf_vmpy_VsfVsf(_d1, _vsa);                                                        \
} while (0)

#define HF_A1ZB_DEQUANT_HF_ROW(VHF, ROW_IDX, SC0, SC1, WS0, WS1, ONE_H, Y0_OUT, Y1_OUT)              \
    HF_A1ZB_DEQUANT_HF_ROW_S((VHF), hf_a1zb_row_sa[(ROW_IDX)], hf_a1zb_row_zpm128[(ROW_IDX)],        \
                             (SC0), (SC1), (WS0), (WS1), (ONE_H), (Y0_OUT), (Y1_OUT))

static inline __attribute__((always_inline)) void hf_a1zb_deq_emit_postnorm_2row_al(
    HVX_Vector h0, HVX_Vector h1,
    HVX_Vector sc0, HVX_Vector sc1, HVX_Vector ws0, HVX_Vector ws1,
    HVX_Vector vz0, HVX_Vector vz1, HVX_Vector one_h,
    HVX_Vector *vsq0, HVX_Vector *vsq1, uint16_t *dy0, uint16_t *dy1
) {
    const HVX_VectorPair f0 = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(h0), one_h);
    const HVX_VectorPair f1 = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(h1), one_h);
    const HVX_Vector u0a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(f0), sc0), Q6_Vqf32_vmpy_VsfVsf(vz0, ws0)));
    const HVX_Vector u0b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(f0), sc1), Q6_Vqf32_vmpy_VsfVsf(vz0, ws1)));
    const HVX_Vector u1a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(f1), sc0), Q6_Vqf32_vmpy_VsfVsf(vz1, ws0)));
    const HVX_Vector u1b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(f1), sc1), Q6_Vqf32_vmpy_VsfVsf(vz1, ws1)));
    *vsq0 = Q6_Vqf32_vadd_Vqf32Vqf32(*vsq0, Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(u0a, u0a), Q6_Vqf32_vmpy_VsfVsf(u0b, u0b)));
    *vsq1 = Q6_Vqf32_vadd_Vqf32Vqf32(*vsq1, Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(u1a, u1a), Q6_Vqf32_vmpy_VsfVsf(u1b, u1b)));
    *(HVX_Vector *)dy0 = hf_a1zb_f32pair_to_seq_bf16_rne(u0a, u0b);
    *(HVX_Vector *)dy1 = hf_a1zb_f32pair_to_seq_bf16_rne(u1a, u1b);
}

static __attribute__((noinline)) void hf_a1zb_hvx_epilogue_postnorm_qf16_slow_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t e0, uint32_t ne, uint32_t rg_start, uint32_t rg_step
) {
    const uint32_t N         = s->N;
    const uint32_t M         = s->M;
    const uint32_t nseg      = s->nseg;
    const bool is_first      = (e0 == 0u);
    const HVX_Vector v_sign  = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const HVX_Vector v_one_h = Q6_Vh_vsplat_R(0x3C00);
    const uint8_t  *vc_base  = s->vtcm_vc[rb][0];
    const uint16_t *sf_ddr   = s->wv[0].seg_sf16_ddr;
    const float    *sup_ddr  = s->wv[0].super_sc_ddr;
    const float    *weff_ddr = s->wv[0].weff_sum_ddr;
    const bool sf_al   = (((uintptr_t)sf_ddr   & 127u) == 0u);
    const bool sup_al  = (((uintptr_t)sup_ddr  & 127u) == 0u);
    const bool weff_al = (((uintptr_t)weff_ddr & 127u) == 0u);
    const size_t vc_pair_stride = (size_t)ne << 13;
    uint16_t *y_tile   = hf_a1zb_ystage_tile_ptr(s, tile);
    const bool y_al    = (((uintptr_t)y_tile & 127u) == 0u) && ((N & 63u) == 0u);

    for (uint32_t rg = rg_start; rg < 16u; rg += rg_step) {
        const uint32_t r0 = (tile << 6) + (rg << 2);
        if (r0 >= M) break;
        HVX_Vector vsq0 = Q6_V_vzero(), vsq1 = Q6_V_vzero(), vsq2 = Q6_V_vzero(), vsq3 = Q6_V_vzero();

        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t p_idx = n0 + bj;
            const uint32_t col0  = p_idx << 6;
            HVX_Vector acc0, acc1, acc2, acc3;
            if (!is_first && s->vtcm_acc[0]) {
                const size_t u = ((size_t)pos * bn_cur + bj) * 16u + rg;
                const HVX_Vector *ap = (const HVX_Vector *)(s->vtcm_acc[0] + (u << 9));
                acc0 = ap[0]; acc1 = ap[1]; acc2 = ap[2]; acc3 = ap[3];
            } else {
                acc0 = Q6_V_vzero(); acc1 = Q6_V_vzero(); acc2 = Q6_V_vzero(); acc3 = Q6_V_vzero();
            }
            const uint8_t  *vc_pair = vc_base + ((size_t)pos * bn_cur + bj) * vc_pair_stride;
            const uint16_t *sf_p    = sf_ddr + (((size_t)p_idx * nseg + e0) << 6);
            HF_A1ZB_ACCUM_QF16_64(vc_pair, sf_p, sf_al, rg, ne, is_first, acc0, acc1, acc2, acc3, v_sign);
            HVX_Vector h0, h1, h2, h3;
            hf_a1zb_qtoh4(acc0, acc1, acc2, acc3, &h0, &h1, &h2, &h3);
            const HVX_Vector sc0 = sup_al  ? *(const HVX_Vector *)(sup_ddr  + col0 +  0u) : hf_a1zb_load_u(sup_ddr  + col0 +  0u);
            const HVX_Vector sc1 = sup_al  ? *(const HVX_Vector *)(sup_ddr  + col0 + 32u) : hf_a1zb_load_u(sup_ddr  + col0 + 32u);
            const HVX_Vector ws0 = weff_al ? *(const HVX_Vector *)(weff_ddr + col0 +  0u) : hf_a1zb_load_u(weff_ddr + col0 +  0u);
            const HVX_Vector ws1 = weff_al ? *(const HVX_Vector *)(weff_ddr + col0 + 32u) : hf_a1zb_load_u(weff_ddr + col0 + 32u);
#define HF_A1ZB_DEQ_U_ONE(VHF, Q_OFF, VSQ) do {                                                     \
    if (r0 + (Q_OFF) < M) {                                                                         \
        const HVX_Vector _vz = hf_a1zb_vsplat_f32(hf_a1zb_row_zpm128[r0 + (Q_OFF)]);                \
        const HVX_VectorPair _f = Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh((VHF)), v_one_h);              \
        const HVX_Vector _u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(                        \
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(_f), sc0), Q6_Vqf32_vmpy_VsfVsf(_vz, ws0)));             \
        const HVX_Vector _u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(                        \
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(_f), sc1), Q6_Vqf32_vmpy_VsfVsf(_vz, ws1)));             \
        hf_a1zb_emit_postnorm_row64(N, (rg << 2) + (Q_OFF), col0, y_tile, y_al, _u0, _u1, &(VSQ));  \
    }                                                                                               \
} while (0)
            HF_A1ZB_DEQ_U_ONE(h0, 0u, vsq0);
            HF_A1ZB_DEQ_U_ONE(h1, 1u, vsq1);
            HF_A1ZB_DEQ_U_ONE(h2, 2u, vsq2);
            HF_A1ZB_DEQ_U_ONE(h3, 3u, vsq3);
#undef HF_A1ZB_DEQ_U_ONE
        }
        float rsq0, rsq1, rsq2, rsq3;
        hf_a1zb_hsum4_f32(Q6_Vsf_equals_Vqf32(vsq0), Q6_Vsf_equals_Vqf32(vsq1),
                          Q6_Vsf_equals_Vqf32(vsq2), Q6_Vsf_equals_Vqf32(vsq3),
                          &rsq0, &rsq1, &rsq2, &rsq3);
        if (r0 + 0u < M) hf_a1zb_row_sq_s[rb][r0 + 0u] += rsq0;
        if (r0 + 1u < M) hf_a1zb_row_sq_s[rb][r0 + 1u] += rsq1;
        if (r0 + 2u < M) hf_a1zb_row_sq_s[rb][r0 + 2u] += rsq2;
        if (r0 + 3u < M) hf_a1zb_row_sq_s[rb][r0 + 3u] += rsq3;
    }
}

static __attribute__((noinline)) void hf_a1zb_hvx_epilogue_postnorm_qf16_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t e0, uint32_t ne, uint32_t rg_start, uint32_t rg_step
) {
    const uint32_t N         = s->N;
    const uint32_t M         = s->M;
    const uint32_t nseg      = s->nseg;
    const uint8_t  *vc_base  = s->vtcm_vc[rb][0];
    const uint16_t *sf_ddr   = s->wv[0].seg_sf16_ddr;
    const float    *sup_ddr  = s->wv[0].super_sc_ddr;
    const float    *weff_ddr = s->wv[0].weff_sum_ddr;
    uint16_t *y_tile         = hf_a1zb_ystage_tile_ptr(s, tile);
    const bool all_al = (((uintptr_t)sf_ddr   & 127u) == 0u) &&
                        (((uintptr_t)sup_ddr  & 127u) == 0u) &&
                        (((uintptr_t)weff_ddr & 127u) == 0u) &&
                        (((uintptr_t)y_tile   & 127u) == 0u) &&
                        ((N & 63u) == 0u) && (ne >= 2u) &&
                        (e0 == 0u || s->vtcm_acc[0] == NULL) &&
                        (((tile << 6) + 63u) < M);
    if (!all_al) {
        hf_a1zb_hvx_epilogue_postnorm_qf16_slow_tile(s, pos, tile, n0, bn_cur, rb, e0, ne, rg_start, rg_step);
        return;
    }

    const HVX_Vector v_sign  = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const HVX_Vector v_one_h = Q6_Vh_vsplat_R(0x3C00);
    const size_t vc_pair_stride = (size_t)ne << 13;

    for (uint32_t rg = rg_start; rg < 16u; rg += rg_step) {
        const uint32_t r0 = (tile << 6) + (rg << 2);
        const float zp0 = hf_a1zb_row_zpm128[r0 + 0u];
        const float zp1 = hf_a1zb_row_zpm128[r0 + 1u];
        const float zp2 = hf_a1zb_row_zpm128[r0 + 2u];
        const float zp3 = hf_a1zb_row_zpm128[r0 + 3u];
        uint16_t *y_r0  = y_tile + (size_t)((rg << 2) + 0u) * N;
        uint16_t *y_r1  = y_r0 + N;
        uint16_t *y_r2  = y_r1 + N;
        uint16_t *y_r3  = y_r2 + N;
        HVX_Vector vsq0 = Q6_V_vzero(), vsq1 = Q6_V_vzero(), vsq2 = Q6_V_vzero(), vsq3 = Q6_V_vzero();

        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t p_idx = n0 + bj;
            const uint32_t col0  = p_idx << 6;
            const uint8_t  *vc_pair = vc_base + ((size_t)pos * bn_cur + bj) * vc_pair_stride;
            const uint16_t *sf_p    = sf_ddr + (((size_t)p_idx * nseg + e0) << 6);
            HVX_Vector acc0, acc1, acc2, acc3;
            hf_a1zb_accum_qf16_piped_aligned(vc_pair, sf_p, rg, ne, true, v_sign,
                                             &acc0, &acc1, &acc2, &acc3);
            HVX_Vector h0, h1, h2, h3;
            hf_a1zb_qtoh4(acc0, acc1, acc2, acc3, &h0, &h1, &h2, &h3);

            const HVX_Vector sc0 = *(const HVX_Vector *)(sup_ddr  + col0 +  0u);
            const HVX_Vector sc1 = *(const HVX_Vector *)(sup_ddr  + col0 + 32u);
            const HVX_Vector ws0 = *(const HVX_Vector *)(weff_ddr + col0 +  0u);
            const HVX_Vector ws1 = *(const HVX_Vector *)(weff_ddr + col0 + 32u);
            hf_a1zb_deq_emit_postnorm_2row_al(h0, h1, sc0, sc1, ws0, ws1,
                                              hf_a1zb_vsplat_f32(zp0), hf_a1zb_vsplat_f32(zp1),
                                              v_one_h, &vsq0, &vsq1, y_r0 + col0, y_r1 + col0);
            hf_a1zb_deq_emit_postnorm_2row_al(h2, h3, sc0, sc1, ws0, ws1,
                                              hf_a1zb_vsplat_f32(zp2), hf_a1zb_vsplat_f32(zp3),
                                              v_one_h, &vsq2, &vsq3, y_r2 + col0, y_r3 + col0);
        }
        float rsq0, rsq1, rsq2, rsq3;
        hf_a1zb_hsum4_f32(Q6_Vsf_equals_Vqf32(vsq0), Q6_Vsf_equals_Vqf32(vsq1),
                          Q6_Vsf_equals_Vqf32(vsq2), Q6_Vsf_equals_Vqf32(vsq3),
                          &rsq0, &rsq1, &rsq2, &rsq3);
        hf_a1zb_row_sq_s[rb][r0 + 0u] += rsq0;
        hf_a1zb_row_sq_s[rb][r0 + 1u] += rsq1;
        hf_a1zb_row_sq_s[rb][r0 + 2u] += rsq2;
        hf_a1zb_row_sq_s[rb][r0 + 3u] += rsq3;
    }
}

static __attribute__((noinline)) void hf_a1zb_hvx_epilogue_gateres_qf16_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t e0, uint32_t ne, uint32_t rg_start, uint32_t rg_step
) {
    const uint32_t nseg      = s->nseg;
    const bool is_first      = (e0 == 0u);
    const uint32_t n0_32     = n0 << 1;
    const HVX_Vector v_sign  = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const HVX_Vector v_one_h = Q6_Vh_vsplat_R(0x3C00);
    const uint8_t  *vc_base  = s->vtcm_vc[rb][0];
    const uint16_t *sf_ddr   = s->wv[0].seg_sf16_ddr;
    const float    *sup_ddr  = s->wv[0].super_sc_ddr;
    const float    *weff_ddr = s->wv[0].weff_sum_ddr;
    const bool sf_al   = (((uintptr_t)sf_ddr   & 127u) == 0u);
    const bool sup_al  = (((uintptr_t)sup_ddr  & 127u) == 0u);
    const bool weff_al = (((uintptr_t)weff_ddr & 127u) == 0u);
    const size_t vc_pair_stride = (size_t)ne << 13;

    for (uint32_t rg = rg_start; rg < 16u; rg += rg_step) {
        const uint32_t r0 = (tile << 6) + (rg << 2);
        if (r0 >= s->M) break;
        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t p_idx = n0 + bj;
            const uint32_t col0  = p_idx << 6;
            HVX_Vector acc0, acc1, acc2, acc3;
            if (!is_first && s->vtcm_acc[0]) {
                const size_t u = ((size_t)pos * bn_cur + bj) * 16u + rg;
                const HVX_Vector *ap = (const HVX_Vector *)(s->vtcm_acc[0] + (u << 9));
                acc0 = ap[0]; acc1 = ap[1]; acc2 = ap[2]; acc3 = ap[3];
            } else {
                acc0 = Q6_V_vzero(); acc1 = Q6_V_vzero(); acc2 = Q6_V_vzero(); acc3 = Q6_V_vzero();
            }
            const uint8_t  *vc_pair = vc_base + ((size_t)pos * bn_cur + bj) * vc_pair_stride;
            const uint16_t *sf_p    = sf_ddr + (((size_t)p_idx * nseg + e0) << 6);
            HF_A1ZB_ACCUM_QF16_64(vc_pair, sf_p, sf_al, rg, ne, is_first, acc0, acc1, acc2, acc3, v_sign);

            HVX_Vector h0, h1, h2, h3;
            hf_a1zb_qtoh4(acc0, acc1, acc2, acc3, &h0, &h1, &h2, &h3);
            const HVX_Vector sc0 = sup_al  ? *(const HVX_Vector *)(sup_ddr  + col0 +  0u) : hf_a1zb_load_u(sup_ddr  + col0 +  0u);
            const HVX_Vector sc1 = sup_al  ? *(const HVX_Vector *)(sup_ddr  + col0 + 32u) : hf_a1zb_load_u(sup_ddr  + col0 + 32u);
            const HVX_Vector ws0 = weff_al ? *(const HVX_Vector *)(weff_ddr + col0 +  0u) : hf_a1zb_load_u(weff_ddr + col0 +  0u);
            const HVX_Vector ws1 = weff_al ? *(const HVX_Vector *)(weff_ddr + col0 + 32u) : hf_a1zb_load_u(weff_ddr + col0 + 32u);
            HVX_Vector y0, y1;
            if (r0 + 0u < s->M) { HF_A1ZB_DEQUANT_HF_ROW(h0, r0 + 0u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); hf_a1zb_emit_gateres_row64(s, r0 + 0u, col0, n0_32, y0, y1); }
            if (r0 + 1u < s->M) { HF_A1ZB_DEQUANT_HF_ROW(h1, r0 + 1u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); hf_a1zb_emit_gateres_row64(s, r0 + 1u, col0, n0_32, y0, y1); }
            if (r0 + 2u < s->M) { HF_A1ZB_DEQUANT_HF_ROW(h2, r0 + 2u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); hf_a1zb_emit_gateres_row64(s, r0 + 2u, col0, n0_32, y0, y1); }
            if (r0 + 3u < s->M) { HF_A1ZB_DEQUANT_HF_ROW(h3, r0 + 3u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); hf_a1zb_emit_gateres_row64(s, r0 + 3u, col0, n0_32, y0, y1); }
        }
    }
}

static inline void hf_a1zb_hvx_apply_rope64(HVX_Vector *x0, HVX_Vector *x1,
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

static __attribute__((noinline)) void hf_a1zb_emit_qkv_head_row(
    const hf_a1zb_ctx_t *s, uint32_t r, uint32_t kind, uint32_t h,
    HVX_Vector y0, HVX_Vector y1, HVX_Vector y2, HVX_Vector y3,
    const float *nw_p, uint16_t *base_out
) {
    if (kind < 2u) {
        const float inv_128 = 1.0f / 128.0f;
        const HVX_Vector vsq = Q6_Vsf_vadd_VsfVsf(
            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, y0), Q6_Vsf_vmpy_VsfVsf(y1, y1)),
            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y2, y2), Q6_Vsf_vmpy_VsfVsf(y3, y3)));
        const float scale = ((kind == 0u) ? s->q_mul : 1.0f)
                          * hf_a1zb_rsqrtf_exact(hf_a1zb_hsum_f32(vsq) * inv_128 + s->qk_eps);
        const HVX_Vector vir = hf_a1zb_vsplat_f32(scale);
        y0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y0, vir), hf_a1zb_load_u(nw_p +  0u));
        y1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y1, vir), hf_a1zb_load_u(nw_p + 32u));
        y2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y2, vir), hf_a1zb_load_u(nw_p + 64u));
        y3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(y3, vir), hf_a1zb_load_u(nw_p + 96u));
        const float *pe = s->pe_cs + (size_t)(s->qkv_roff + r) * 128u;
        hf_a1zb_hvx_apply_rope64(&y0, &y1, hf_a1zb_load_u(pe +  0u), hf_a1zb_load_u(pe + 32u));
        hf_a1zb_hvx_apply_rope64(&y2, &y3, hf_a1zb_load_u(pe + 64u), hf_a1zb_load_u(pe + 96u));
    }
    uint16_t *dst = base_out + ((size_t)h * s->qkv_stride + (s->qkv_roff + r)) * 128u;
    hf_a1zb_store_u(dst +  0u, hf_a1zb_f32pair_to_seq_f16(y0, y1));
    hf_a1zb_store_u(dst + 64u, hf_a1zb_f32pair_to_seq_f16(y2, y3));
}

static __attribute__((noinline)) void hf_a1zb_hvx_epilogue_qkv_nseg1_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t rg_start, uint32_t rg_step
) {
    const uint32_t H        = s->n_heads;
    const HVX_Vector v_sign = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const uint8_t *vc_base  = s->vtcm_vc[rb][0];
    const float   *sup_ddr  = s->wv[0].super_sc_ddr;
    const float   *weff_ddr = s->wv[0].weff_sum_ddr;
    uint16_t      *q_out    = (uint16_t *)(uintptr_t)s->op->va_c;

    for (uint32_t rg = rg_start; rg < 16u; rg += rg_step) {
        const uint32_t r0 = (tile << 6) + (rg << 2);
        if (r0 >= s->M) break;

        for (uint32_t bj = 0u; bj + 1u < bn_cur; bj += 2u) {
            const uint32_t pL   = n0 + bj;
            const uint32_t pR   = pL + 1u;
            const uint32_t ha   = pL >> 1;
            uint32_t kind = 0u, h = ha;
            if (h >= H) { h -= H; kind = 1u; }
            if (h >= H) { h -= H; kind = 2u; }
            uint16_t *base_out = (kind == 0u) ? q_out : ((kind == 1u) ? s->k_out_f16 : s->v_out_f16);
            const float *nw_p  = (kind == 0u) ? s->qn_w : s->kn_w;
            const uint32_t colL = pL << 6;
            const uint32_t colR = pR << 6;
            const uint8_t *vcL = vc_base + (((size_t)pos * bn_cur + bj) << 13);
            const uint8_t *vcR = vcL + 8192u;

            HVX_Vector aL0, aL1, aL2, aL3, aR0, aR1, aR2, aR3;
            HF_A1ZB_UNPACK_NSEG1_64(vcL, rg, aL0, aL1, aL2, aL3, v_sign);
            HF_A1ZB_UNPACK_NSEG1_64(vcR, rg, aR0, aR1, aR2, aR3, v_sign);

            const HVX_Vector sc0 = hf_a1zb_load_u(sup_ddr  + colL +  0u);
            const HVX_Vector sc1 = hf_a1zb_load_u(sup_ddr  + colL + 32u);
            const HVX_Vector sc2 = hf_a1zb_load_u(sup_ddr  + colR +  0u);
            const HVX_Vector sc3 = hf_a1zb_load_u(sup_ddr  + colR + 32u);
            const HVX_Vector ws0 = hf_a1zb_load_u(weff_ddr + colL +  0u);
            const HVX_Vector ws1 = hf_a1zb_load_u(weff_ddr + colL + 32u);
            const HVX_Vector ws2 = hf_a1zb_load_u(weff_ddr + colR +  0u);
            const HVX_Vector ws3 = hf_a1zb_load_u(weff_ddr + colR + 32u);

            HVX_Vector y0, y1, y2, y3;
            if (r0 + 0u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(aL0, r0 + 0u, sc0, sc1, ws0, ws1, y0, y1); HF_A1ZB_DEQUANT_S16_ROW(aR0, r0 + 0u, sc2, sc3, ws2, ws3, y2, y3); hf_a1zb_emit_qkv_head_row(s, r0 + 0u, kind, h, y0, y1, y2, y3, nw_p, base_out); }
            if (r0 + 1u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(aL1, r0 + 1u, sc0, sc1, ws0, ws1, y0, y1); HF_A1ZB_DEQUANT_S16_ROW(aR1, r0 + 1u, sc2, sc3, ws2, ws3, y2, y3); hf_a1zb_emit_qkv_head_row(s, r0 + 1u, kind, h, y0, y1, y2, y3, nw_p, base_out); }
            if (r0 + 2u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(aL2, r0 + 2u, sc0, sc1, ws0, ws1, y0, y1); HF_A1ZB_DEQUANT_S16_ROW(aR2, r0 + 2u, sc2, sc3, ws2, ws3, y2, y3); hf_a1zb_emit_qkv_head_row(s, r0 + 2u, kind, h, y0, y1, y2, y3, nw_p, base_out); }
            if (r0 + 3u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(aL3, r0 + 3u, sc0, sc1, ws0, ws1, y0, y1); HF_A1ZB_DEQUANT_S16_ROW(aR3, r0 + 3u, sc2, sc3, ws2, ws3, y2, y3); hf_a1zb_emit_qkv_head_row(s, r0 + 3u, kind, h, y0, y1, y2, y3, nw_p, base_out); }
        }
    }
}

static __attribute__((noinline)) void hf_a1zb_hvx_epilogue_qkv_qf16_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t e0, uint32_t ne, uint32_t rg_start, uint32_t rg_step
) {
    const uint32_t nseg      = s->nseg;
    const bool is_first      = (e0 == 0u);
    const uint32_t H         = s->n_heads;
    const HVX_Vector v_sign  = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const HVX_Vector v_one_h = Q6_Vh_vsplat_R(0x3C00);
    const uint8_t  *vc_base  = s->vtcm_vc[rb][0];
    const uint16_t *sf_ddr   = s->wv[0].seg_sf16_ddr;
    const bool sf_al         = (((uintptr_t)sf_ddr & 127u) == 0u);
    const float    *sup_ddr  = s->wv[0].super_sc_ddr;
    const float    *weff_ddr = s->wv[0].weff_sum_ddr;
    uint16_t       *q_out    = (uint16_t *)(uintptr_t)s->op->va_c;
    const size_t vc_pair_stride = (size_t)ne << 13;

    for (uint32_t rg = rg_start; rg < 16u; rg += rg_step) {
        const uint32_t r0 = (tile << 6) + (rg << 2);
        if (r0 >= s->M) break;

        for (uint32_t bj = 0u; bj + 1u < bn_cur; bj += 2u) {
            const uint32_t pL   = n0 + bj;
            const uint32_t pR   = pL + 1u;
            const uint32_t ha   = pL >> 1;
            uint32_t kind = 0u, h = ha;
            if (h >= H) { h -= H; kind = 1u; }
            if (h >= H) { h -= H; kind = 2u; }
            uint16_t *base_out = (kind == 0u) ? q_out : ((kind == 1u) ? s->k_out_f16 : s->v_out_f16);
            const float *nw_p  = (kind == 0u) ? s->qn_w : s->kn_w;
            const uint32_t colL = pL << 6;
            const uint32_t colR = pR << 6;
            const uint8_t *vcL = vc_base + ((size_t)pos * bn_cur + bj) * vc_pair_stride;
            const uint8_t *vcR = vcL + vc_pair_stride;

            HVX_Vector aL0, aL1, aL2, aL3, aR0, aR1, aR2, aR3;
            if (!is_first && s->vtcm_acc[0]) {
                const size_t uL = ((size_t)pos * bn_cur + bj) * 16u + rg;
                const size_t uR = ((size_t)pos * bn_cur + bj + 1u) * 16u + rg;
                const HVX_Vector *p0 = (const HVX_Vector *)(s->vtcm_acc[0] + (uL << 9));
                const HVX_Vector *p1 = (const HVX_Vector *)(s->vtcm_acc[0] + (uR << 9));
                aL0 = p0[0]; aL1 = p0[1]; aL2 = p0[2]; aL3 = p0[3];
                aR0 = p1[0]; aR1 = p1[1]; aR2 = p1[2]; aR3 = p1[3];
            } else {
                aL0 = Q6_V_vzero(); aL1 = Q6_V_vzero(); aL2 = Q6_V_vzero(); aL3 = Q6_V_vzero();
                aR0 = Q6_V_vzero(); aR1 = Q6_V_vzero(); aR2 = Q6_V_vzero(); aR3 = Q6_V_vzero();
            }
            const uint16_t *sfL = sf_ddr + (((size_t)pL * nseg + e0) << 6);
            const uint16_t *sfR = sf_ddr + (((size_t)pR * nseg + e0) << 6);
            HF_A1ZB_ACCUM_QF16_64(vcL, sfL, sf_al, rg, ne, is_first, aL0, aL1, aL2, aL3, v_sign);
            HF_A1ZB_ACCUM_QF16_64(vcR, sfR, sf_al, rg, ne, is_first, aR0, aR1, aR2, aR3, v_sign);

            const HVX_Vector sc0 = hf_a1zb_load_u(sup_ddr  + colL +  0u);
            const HVX_Vector sc1 = hf_a1zb_load_u(sup_ddr  + colL + 32u);
            const HVX_Vector sc2 = hf_a1zb_load_u(sup_ddr  + colR +  0u);
            const HVX_Vector sc3 = hf_a1zb_load_u(sup_ddr  + colR + 32u);
            const HVX_Vector ws0 = hf_a1zb_load_u(weff_ddr + colL +  0u);
            const HVX_Vector ws1 = hf_a1zb_load_u(weff_ddr + colL + 32u);
            const HVX_Vector ws2 = hf_a1zb_load_u(weff_ddr + colR +  0u);
            const HVX_Vector ws3 = hf_a1zb_load_u(weff_ddr + colR + 32u);

            HVX_Vector y0, y1, y2, y3;
            if (r0 + 0u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(aL0, r0 + 0u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); HF_A1ZB_DEQUANT_QF16_ROW(aR0, r0 + 0u, sc2, sc3, ws2, ws3, v_one_h, y2, y3); hf_a1zb_emit_qkv_head_row(s, r0 + 0u, kind, h, y0, y1, y2, y3, nw_p, base_out); }
            if (r0 + 1u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(aL1, r0 + 1u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); HF_A1ZB_DEQUANT_QF16_ROW(aR1, r0 + 1u, sc2, sc3, ws2, ws3, v_one_h, y2, y3); hf_a1zb_emit_qkv_head_row(s, r0 + 1u, kind, h, y0, y1, y2, y3, nw_p, base_out); }
            if (r0 + 2u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(aL2, r0 + 2u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); HF_A1ZB_DEQUANT_QF16_ROW(aR2, r0 + 2u, sc2, sc3, ws2, ws3, v_one_h, y2, y3); hf_a1zb_emit_qkv_head_row(s, r0 + 2u, kind, h, y0, y1, y2, y3, nw_p, base_out); }
            if (r0 + 3u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(aL3, r0 + 3u, sc0, sc1, ws0, ws1, v_one_h, y0, y1); HF_A1ZB_DEQUANT_QF16_ROW(aR3, r0 + 3u, sc2, sc3, ws2, ws3, v_one_h, y2, y3); hf_a1zb_emit_qkv_head_row(s, r0 + 3u, kind, h, y0, y1, y2, y3, nw_p, base_out); }
        }
    }
}

static __attribute__((noinline)) void hf_a1zb_emit_ffn_64x4(
    const hf_a1zb_ctx_t *s, uint32_t r0, uint32_t col0, bool col_al_ok,
    HVX_Vector g0_0, HVX_Vector g0_1, HVX_Vector g0_2, HVX_Vector g0_3,
    HVX_Vector g1_0, HVX_Vector g1_1, HVX_Vector g1_2, HVX_Vector g1_3,
    float *rmin_io, float *rmax_io
) {
    if (s->out_bf16_rot) {
        if (s->inv_fold_w2) {
            const HVX_Vector vf0 = hf_a1zb_load_u(s->inv_fold_w2 + col0 +  0u);
            const HVX_Vector vf1 = hf_a1zb_load_u(s->inv_fold_w2 + col0 + 32u);
            g0_0 = Q6_Vsf_vmpy_VsfVsf(g0_0, vf0); g0_1 = Q6_Vsf_vmpy_VsfVsf(g0_1, vf0);
            g0_2 = Q6_Vsf_vmpy_VsfVsf(g0_2, vf0); g0_3 = Q6_Vsf_vmpy_VsfVsf(g0_3, vf0);
            g1_0 = Q6_Vsf_vmpy_VsfVsf(g1_0, vf1); g1_1 = Q6_Vsf_vmpy_VsfVsf(g1_1, vf1);
            g1_2 = Q6_Vsf_vmpy_VsfVsf(g1_2, vf1); g1_3 = Q6_Vsf_vmpy_VsfVsf(g1_3, vf1);
        }
        hf_a1zb_fwht32_f32_x4(&g0_0, &g0_1, &g0_2, &g0_3);
        hf_a1zb_fwht32_f32_x4(&g1_0, &g1_1, &g1_2, &g1_3);
#define HF_A1ZB_EMIT_FFN_BF16_ROW(Q_OFF, V0, V1) do {                                               \
    if (r0 + (Q_OFF) < s->M) {                                                                      \
        const float _mn = hf_a1zb_hmin_f32(Q6_Vsf_vmin_VsfVsf((V0), (V1)));                         \
        const float _mx = hf_a1zb_hmax_f32(Q6_Vsf_vmax_VsfVsf((V0), (V1)));                         \
        if (_mn < rmin_io[(Q_OFF)]) rmin_io[(Q_OFF)] = _mn;                                         \
        if (_mx > rmax_io[(Q_OFF)]) rmax_io[(Q_OFF)] = _mx;                                         \
        uint16_t *_dp = (uint16_t *)(uintptr_t)s->op->va_c + (size_t)(r0 + (Q_OFF)) * s->N + col0;  \
        const HVX_Vector _ob = hf_a1zb_f32pair_to_seq_bf16_rne((V0), (V1));                         \
        if (col_al_ok && (((uintptr_t)_dp & 127u) == 0u)) *(HVX_Vector *)_dp = _ob;                 \
        else hf_a1zb_store_u(_dp, _ob);                                                             \
    }                                                                                               \
} while (0)
        HF_A1ZB_EMIT_FFN_BF16_ROW(0u, g0_0, g1_0);
        HF_A1ZB_EMIT_FFN_BF16_ROW(1u, g0_1, g1_1);
        HF_A1ZB_EMIT_FFN_BF16_ROW(2u, g0_2, g1_2);
        HF_A1ZB_EMIT_FFN_BF16_ROW(3u, g0_3, g1_3);
#undef HF_A1ZB_EMIT_FFN_BF16_ROW
    } else if (s->c_is_f16) {
#define HF_A1ZB_EMIT_FFN_F16_ROW(Q_OFF, V0, V1) do {                                                \
    if (r0 + (Q_OFF) < s->M) {                                                                      \
        uint16_t *_dp = (uint16_t *)(uintptr_t)s->op->va_c + (size_t)(r0 + (Q_OFF)) * s->N + col0;  \
        const HVX_Vector _oh = hf_a1zb_f32pair_to_seq_f16((V0), (V1));                              \
        if (col_al_ok && (((uintptr_t)_dp & 127u) == 0u)) *(HVX_Vector *)_dp = _oh;                 \
        else hf_a1zb_store_u(_dp, _oh);                                                             \
    }                                                                                               \
} while (0)
        HF_A1ZB_EMIT_FFN_F16_ROW(0u, g0_0, g1_0);
        HF_A1ZB_EMIT_FFN_F16_ROW(1u, g0_1, g1_1);
        HF_A1ZB_EMIT_FFN_F16_ROW(2u, g0_2, g1_2);
        HF_A1ZB_EMIT_FFN_F16_ROW(3u, g0_3, g1_3);
#undef HF_A1ZB_EMIT_FFN_F16_ROW
    } else {
#define HF_A1ZB_EMIT_FFN_F32_ROW(Q_OFF, V0, V1) do {                                                \
    if (r0 + (Q_OFF) < s->M) {                                                                      \
        float *_dp = (float *)(uintptr_t)s->op->va_c + (size_t)(r0 + (Q_OFF)) * s->N + col0;        \
        hf_a1zb_store_u(_dp +  0u, (V0));                                                           \
        hf_a1zb_store_u(_dp + 32u, (V1));                                                           \
    }                                                                                               \
} while (0)
        HF_A1ZB_EMIT_FFN_F32_ROW(0u, g0_0, g1_0);
        HF_A1ZB_EMIT_FFN_F32_ROW(1u, g0_1, g1_1);
        HF_A1ZB_EMIT_FFN_F32_ROW(2u, g0_2, g1_2);
        HF_A1ZB_EMIT_FFN_F32_ROW(3u, g0_3, g1_3);
#undef HF_A1ZB_EMIT_FFN_F32_ROW
    }
}

static __attribute__((noinline)) void hf_a1zb_hvx_epilogue_ffn_nseg1_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t rg_start, uint32_t rg_step
) {
    const uint32_t n0_32    = n0 << 1;
    const bool col_al_ok    = ((n0_32 & 1u) == 0u) && ((s->N & 63u) == 0u);
    const HVX_Vector v_sign = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const uint8_t *vc0_base = s->vtcm_vc[rb][0];
    const uint8_t *vc1_base = s->vtcm_vc[rb][1];

    for (uint32_t rg = rg_start; rg < 16u; rg += rg_step) {
        const uint32_t r0 = (tile << 6) + (rg << 2);
        if (r0 >= s->M) break;
        float rmin[4] = { 1e30f, 1e30f, 1e30f, 1e30f };
        float rmax[4] = { -1e30f, -1e30f, -1e30f, -1e30f };

        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t col0  = (n0 + bj) << 6;
            const uint8_t *vc0_p = vc0_base + (((size_t)pos * bn_cur + bj) << 13);
            const uint8_t *vc1_p = vc1_base + (((size_t)pos * bn_cur + bj) << 13);
            HVX_Vector g0_0 = Q6_V_vzero(), g0_1 = Q6_V_vzero(), g0_2 = Q6_V_vzero(), g0_3 = Q6_V_vzero();
            HVX_Vector g1_0 = Q6_V_vzero(), g1_1 = Q6_V_vzero(), g1_2 = Q6_V_vzero(), g1_3 = Q6_V_vzero();
            {
                HVX_Vector a0, a1, a2, a3;
                HF_A1ZB_UNPACK_NSEG1_64(vc0_p, rg, a0, a1, a2, a3, v_sign);
                const HVX_Vector sc0 = hf_a1zb_load_u(s->wv[0].super_sc_ddr + col0 +  0u);
                const HVX_Vector sc1 = hf_a1zb_load_u(s->wv[0].super_sc_ddr + col0 + 32u);
                const HVX_Vector ws0 = hf_a1zb_load_u(s->wv[0].weff_sum_ddr + col0 +  0u);
                const HVX_Vector ws1 = hf_a1zb_load_u(s->wv[0].weff_sum_ddr + col0 + 32u);
                if (r0 + 0u < s->M) HF_A1ZB_DEQUANT_S16_ROW(a0, r0 + 0u, sc0, sc1, ws0, ws1, g0_0, g1_0);
                if (r0 + 1u < s->M) HF_A1ZB_DEQUANT_S16_ROW(a1, r0 + 1u, sc0, sc1, ws0, ws1, g0_1, g1_1);
                if (r0 + 2u < s->M) HF_A1ZB_DEQUANT_S16_ROW(a2, r0 + 2u, sc0, sc1, ws0, ws1, g0_2, g1_2);
                if (r0 + 3u < s->M) HF_A1ZB_DEQUANT_S16_ROW(a3, r0 + 3u, sc0, sc1, ws0, ws1, g0_3, g1_3);
                hf_a1zb_silu_f32_x4(&g0_0, &g0_1, &g0_2, &g0_3);
                hf_a1zb_silu_f32_x4(&g1_0, &g1_1, &g1_2, &g1_3);
            }
            {
                HVX_Vector b0, b1, b2, b3, u0, u1;
                HF_A1ZB_UNPACK_NSEG1_64(vc1_p, rg, b0, b1, b2, b3, v_sign);
                const HVX_Vector sc0 = hf_a1zb_load_u(s->wv[1].super_sc_ddr + col0 +  0u);
                const HVX_Vector sc1 = hf_a1zb_load_u(s->wv[1].super_sc_ddr + col0 + 32u);
                const HVX_Vector ws0 = hf_a1zb_load_u(s->wv[1].weff_sum_ddr + col0 +  0u);
                const HVX_Vector ws1 = hf_a1zb_load_u(s->wv[1].weff_sum_ddr + col0 + 32u);
                if (r0 + 0u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(b0, r0 + 0u, sc0, sc1, ws0, ws1, u0, u1); g0_0 = Q6_Vsf_vmpy_VsfVsf(g0_0, u0); g1_0 = Q6_Vsf_vmpy_VsfVsf(g1_0, u1); }
                if (r0 + 1u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(b1, r0 + 1u, sc0, sc1, ws0, ws1, u0, u1); g0_1 = Q6_Vsf_vmpy_VsfVsf(g0_1, u0); g1_1 = Q6_Vsf_vmpy_VsfVsf(g1_1, u1); }
                if (r0 + 2u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(b2, r0 + 2u, sc0, sc1, ws0, ws1, u0, u1); g0_2 = Q6_Vsf_vmpy_VsfVsf(g0_2, u0); g1_2 = Q6_Vsf_vmpy_VsfVsf(g1_2, u1); }
                if (r0 + 3u < s->M) { HF_A1ZB_DEQUANT_S16_ROW(b3, r0 + 3u, sc0, sc1, ws0, ws1, u0, u1); g0_3 = Q6_Vsf_vmpy_VsfVsf(g0_3, u0); g1_3 = Q6_Vsf_vmpy_VsfVsf(g1_3, u1); }
            }
            hf_a1zb_emit_ffn_64x4(s, r0, col0, col_al_ok, g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3, rmin, rmax);
        }
        if (s->out_bf16_rot) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                if (r0 + q < s->M) {
                    if (rmin[q] < hf_a1zb_mm_min_s[rb][r0 + q]) hf_a1zb_mm_min_s[rb][r0 + q] = rmin[q];
                    if (rmax[q] > hf_a1zb_mm_max_s[rb][r0 + q]) hf_a1zb_mm_max_s[rb][r0 + q] = rmax[q];
                }
            }
        }
    }
}

static __attribute__((noinline)) void hf_a1zb_hvx_epilogue_ffn_qf16_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t e0, uint32_t ne, uint32_t rg_start, uint32_t rg_step
) {
    const uint32_t nseg      = s->nseg;
    const bool is_first      = (e0 == 0u);
    const uint32_t n0_32     = n0 << 1;
    const bool col_al_ok     = ((n0_32 & 1u) == 0u) && ((s->N & 63u) == 0u);
    const HVX_Vector v_sign  = Q6_Vh_vsplat_R((int32_t)0x8000u);
    const HVX_Vector v_one_h = Q6_Vh_vsplat_R(0x3C00);
    const uint8_t  *vc0_base = s->vtcm_vc[rb][0];
    const uint8_t  *vc1_base = s->vtcm_vc[rb][1];
    const uint16_t *sf0_ddr  = s->wv[0].seg_sf16_ddr;
    const uint16_t *sf1_ddr  = s->wv[1].seg_sf16_ddr;
    const bool sf0_al = (((uintptr_t)sf0_ddr & 127u) == 0u);
    const bool sf1_al = (((uintptr_t)sf1_ddr & 127u) == 0u);
    const size_t vc_pair_stride = (size_t)ne << 13;

    for (uint32_t rg = rg_start; rg < 16u; rg += rg_step) {
        const uint32_t r0 = (tile << 6) + (rg << 2);
        if (r0 >= s->M) break;
        float rmin[4] = { 1e30f, 1e30f, 1e30f, 1e30f };
        float rmax[4] = { -1e30f, -1e30f, -1e30f, -1e30f };

        for (uint32_t bj = 0u; bj < bn_cur; ++bj) {
            const uint32_t p_idx = n0 + bj;
            const uint32_t col0  = p_idx << 6;
            const uint8_t *vc0_p = vc0_base + ((size_t)pos * bn_cur + bj) * vc_pair_stride;
            const uint8_t *vc1_p = vc1_base + ((size_t)pos * bn_cur + bj) * vc_pair_stride;

            HVX_Vector g0_0 = Q6_V_vzero(), g0_1 = Q6_V_vzero(), g0_2 = Q6_V_vzero(), g0_3 = Q6_V_vzero();
            HVX_Vector g1_0 = Q6_V_vzero(), g1_1 = Q6_V_vzero(), g1_2 = Q6_V_vzero(), g1_3 = Q6_V_vzero();
            {
                HVX_Vector a0, a1, a2, a3;
                if (!is_first && s->vtcm_acc[0]) {
                    const size_t u = ((size_t)pos * bn_cur + bj) * 16u + rg;
                    const HVX_Vector *ap = (const HVX_Vector *)(s->vtcm_acc[0] + (u << 9));
                    a0 = ap[0]; a1 = ap[1]; a2 = ap[2]; a3 = ap[3];
                } else {
                    a0 = Q6_V_vzero(); a1 = Q6_V_vzero(); a2 = Q6_V_vzero(); a3 = Q6_V_vzero();
                }
                const uint16_t *sf_p = sf0_ddr + (((size_t)p_idx * nseg + e0) << 6);
                HF_A1ZB_ACCUM_QF16_64(vc0_p, sf_p, sf0_al, rg, ne, is_first, a0, a1, a2, a3, v_sign);
                const HVX_Vector sc0 = hf_a1zb_load_u(s->wv[0].super_sc_ddr + col0 +  0u);
                const HVX_Vector sc1 = hf_a1zb_load_u(s->wv[0].super_sc_ddr + col0 + 32u);
                const HVX_Vector ws0 = hf_a1zb_load_u(s->wv[0].weff_sum_ddr + col0 +  0u);
                const HVX_Vector ws1 = hf_a1zb_load_u(s->wv[0].weff_sum_ddr + col0 + 32u);
                if (r0 + 0u < s->M) HF_A1ZB_DEQUANT_QF16_ROW(a0, r0 + 0u, sc0, sc1, ws0, ws1, v_one_h, g0_0, g1_0);
                if (r0 + 1u < s->M) HF_A1ZB_DEQUANT_QF16_ROW(a1, r0 + 1u, sc0, sc1, ws0, ws1, v_one_h, g0_1, g1_1);
                if (r0 + 2u < s->M) HF_A1ZB_DEQUANT_QF16_ROW(a2, r0 + 2u, sc0, sc1, ws0, ws1, v_one_h, g0_2, g1_2);
                if (r0 + 3u < s->M) HF_A1ZB_DEQUANT_QF16_ROW(a3, r0 + 3u, sc0, sc1, ws0, ws1, v_one_h, g0_3, g1_3);
                hf_a1zb_silu_f32_x4(&g0_0, &g0_1, &g0_2, &g0_3);
                hf_a1zb_silu_f32_x4(&g1_0, &g1_1, &g1_2, &g1_3);
            }
            {
                HVX_Vector b0, b1, b2, b3, u0, u1;
                if (!is_first && s->vtcm_acc[1]) {
                    const size_t u = ((size_t)pos * bn_cur + bj) * 16u + rg;
                    const HVX_Vector *ap = (const HVX_Vector *)(s->vtcm_acc[1] + (u << 9));
                    b0 = ap[0]; b1 = ap[1]; b2 = ap[2]; b3 = ap[3];
                } else {
                    b0 = Q6_V_vzero(); b1 = Q6_V_vzero(); b2 = Q6_V_vzero(); b3 = Q6_V_vzero();
                }
                const uint16_t *sf_p = sf1_ddr + (((size_t)p_idx * nseg + e0) << 6);
                HF_A1ZB_ACCUM_QF16_64(vc1_p, sf_p, sf1_al, rg, ne, is_first, b0, b1, b2, b3, v_sign);
                const HVX_Vector sc0 = hf_a1zb_load_u(s->wv[1].super_sc_ddr + col0 +  0u);
                const HVX_Vector sc1 = hf_a1zb_load_u(s->wv[1].super_sc_ddr + col0 + 32u);
                const HVX_Vector ws0 = hf_a1zb_load_u(s->wv[1].weff_sum_ddr + col0 +  0u);
                const HVX_Vector ws1 = hf_a1zb_load_u(s->wv[1].weff_sum_ddr + col0 + 32u);
                if (r0 + 0u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(b0, r0 + 0u, sc0, sc1, ws0, ws1, v_one_h, u0, u1); g0_0 = Q6_Vsf_vmpy_VsfVsf(g0_0, u0); g1_0 = Q6_Vsf_vmpy_VsfVsf(g1_0, u1); }
                if (r0 + 1u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(b1, r0 + 1u, sc0, sc1, ws0, ws1, v_one_h, u0, u1); g0_1 = Q6_Vsf_vmpy_VsfVsf(g0_1, u0); g1_1 = Q6_Vsf_vmpy_VsfVsf(g1_1, u1); }
                if (r0 + 2u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(b2, r0 + 2u, sc0, sc1, ws0, ws1, v_one_h, u0, u1); g0_2 = Q6_Vsf_vmpy_VsfVsf(g0_2, u0); g1_2 = Q6_Vsf_vmpy_VsfVsf(g1_2, u1); }
                if (r0 + 3u < s->M) { HF_A1ZB_DEQUANT_QF16_ROW(b3, r0 + 3u, sc0, sc1, ws0, ws1, v_one_h, u0, u1); g0_3 = Q6_Vsf_vmpy_VsfVsf(g0_3, u0); g1_3 = Q6_Vsf_vmpy_VsfVsf(g1_3, u1); }
            }
            hf_a1zb_emit_ffn_64x4(s, r0, col0, col_al_ok, g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3, rmin, rmax);
        }
        if (s->out_bf16_rot) {
            for (uint32_t q = 0u; q < 4u; ++q) {
                if (r0 + q < s->M) {
                    if (rmin[q] < hf_a1zb_mm_min_s[rb][r0 + q]) hf_a1zb_mm_min_s[rb][r0 + q] = rmin[q];
                    if (rmax[q] > hf_a1zb_mm_max_s[rb][r0 + q]) hf_a1zb_mm_max_s[rb][r0 + q] = rmax[q];
                }
            }
        }
    }
}

static inline void hf_a1zb_drain_vc_tile(
    const hf_a1zb_ctx_t *s, uint32_t pos, uint32_t tile, uint32_t n0, uint32_t bn_cur,
    uint32_t rb, uint32_t e0, uint32_t ne, bool is_last_bi, uint32_t rg_start, uint32_t rg_step
) {
    if (!is_last_bi) {
        hf_a1zb_hvx_accum_nonfinal_tile(s, pos, tile, n0, bn_cur, rb, e0, ne, rg_start, rg_step);
        return;
    }
    const bool is_nseg1 = (s->nseg == 1u);
    if (s->topo == HF_A1ZB_TOPO_OP20) {
        if (is_nseg1) hf_a1zb_hvx_epilogue_op20_nseg1_tile(s, pos, tile, n0, bn_cur, rb, rg_start, rg_step);
        else          hf_a1zb_hvx_epilogue_op20_qf16_tile(s, pos, tile, n0, bn_cur, rb, e0, ne, rg_start, rg_step);
    } else if (s->topo == HF_A1ZB_TOPO_QKV_90) {
        if (is_nseg1) hf_a1zb_hvx_epilogue_qkv_nseg1_tile(s, pos, tile, n0, bn_cur, rb, rg_start, rg_step);
        else          hf_a1zb_hvx_epilogue_qkv_qf16_tile(s, pos, tile, n0, bn_cur, rb, e0, ne, rg_start, rg_step);
    } else if (s->topo == HF_A1ZB_TOPO_FFN_92) {
        if (is_nseg1) hf_a1zb_hvx_epilogue_ffn_nseg1_tile(s, pos, tile, n0, bn_cur, rb, rg_start, rg_step);
        else          hf_a1zb_hvx_epilogue_ffn_qf16_tile(s, pos, tile, n0, bn_cur, rb, e0, ne, rg_start, rg_step);
    } else {
        if (is_nseg1) hf_a1zb_hvx_epilogue_post_nseg1_tile(s, pos, tile, n0, bn_cur, rb, rg_start, rg_step);
        else if (!s->gate_only) hf_a1zb_hvx_epilogue_postnorm_qf16_tile(s, pos, tile, n0, bn_cur, rb, e0, ne, rg_start, rg_step);
        else hf_a1zb_hvx_epilogue_gateres_qf16_tile(s, pos, tile, n0, bn_cur, rb, e0, ne, rg_start, rg_step);
    }
}

static inline __attribute__((always_inline)) float hf_a1zb_postnorm_row_eff_scale(uint32_t r, uint32_t vc_d, float inv_N, float post_eps) {
    const float sa = hf_a1zb_row_sa[r];
    float usq = 0.0f;
    for (uint32_t rb = 0u; rb < vc_d; ++rb) usq += hf_a1zb_row_sq_s[rb][r];
    const float sq = (sa * sa) * usq;
    if (hf_a1zb_isfinite_f32(sq) && sq >= 0.0f) {
        const float inv_y = hf_a1zb_rsqrtf_exact(sq * inv_N + post_eps);
        if (hf_a1zb_isfinite_f32(inv_y)) return sa * inv_y;
    }
    return 0.0f;
}

static __attribute__((noinline)) void hf_a1zb_postnorm_finalize_tile(
    const hf_a1zb_ctx_t *s, uint32_t tile, uint32_t sub, uint32_t nsub
) {
    const uint32_t N       = s->N;
    const float    inv_N   = hf_a1zb_rcp_pos_f32((float)N);
    const float   *ew      = s->post_eff_w;
    const uint32_t row0    = tile << 6;
    const uint32_t nr      = HF_A1ZB_MIN(64u, s->M - row0);
    const bool     ew_al   = (((uintptr_t)ew & 127u) == 0u);
    const uint16_t *y_tile = hf_a1zb_ystage_tile_ptr(s, tile);
    const uint32_t vc_d    = s->vc_depth;

    if (!s->x_is_f32 && s->x_is_bf16 && ew_al && ((N & 63u) == 0u) &&
        (((uintptr_t)y_tile & 127u) == 0u) &&
        (((uintptr_t)s->op->va_b3 & 127u) == 0u) &&
        (((uintptr_t)s->op->va_c & 127u) == 0u)) {

        const uint16_t *x_res = (const uint16_t *)(uintptr_t)s->op->va_b3;
        uint16_t       *x_out = (uint16_t *)(uintptr_t)s->op->va_c;
        const HVX_Vector v_z  = Q6_V_vzero();
        const uint32_t step2  = nsub << 1;
        uint32_t r_loc = sub;
        for (; r_loc + nsub < nr; r_loc += step2) {
            const uint32_t ra = row0 + r_loc;
            const uint32_t rb = ra + nsub;
            const HVX_Vector v_ia = hf_a1zb_vsplat_f32(hf_a1zb_postnorm_row_eff_scale(ra, vc_d, inv_N, s->post_eps));
            const HVX_Vector v_ib = hf_a1zb_vsplat_f32(hf_a1zb_postnorm_row_eff_scale(rb, vc_d, inv_N, s->post_eps));
            const uint16_t *yra = y_tile + (size_t)r_loc * N;
            const uint16_t *yrb = yra + (size_t)nsub * N;
            const uint16_t *rra = x_res + (size_t)ra * N;
            const uint16_t *rrb = x_res + (size_t)rb * N;
            uint16_t       *dra = x_out + (size_t)ra * N;
            uint16_t       *drb = x_out + (size_t)rb * N;
            if (r_loc + step2 < nr) {
                if (!s->use_vy_vtcm) {
                    hf_a1zb_l2fetch_1d(y_tile + (size_t)(r_loc + step2) * N, N << 1);
                    if (r_loc + step2 + nsub < nr)
                        hf_a1zb_l2fetch_1d(y_tile + (size_t)(r_loc + step2 + nsub) * N, N << 1);
                }
                hf_a1zb_l2fetch_1d(x_res + (size_t)(ra + step2) * N, N << 1);
                if (r_loc + step2 + nsub < nr)
                    hf_a1zb_l2fetch_1d(x_res + (size_t)(rb + step2) * N, N << 1);
            }
            for (uint32_t col = 0u; col < N; col += 64u) {
                const HVX_Vector e0 = *(const HVX_Vector *)(ew + col +  0u);
                const HVX_Vector e1 = *(const HVX_Vector *)(ew + col + 32u);
                const HVX_VectorPair ypa = Q6_W_vshuff_VVR(*(const HVX_Vector *)(yra + col), v_z, -2);
                const HVX_VectorPair ypb = Q6_W_vshuff_VVR(*(const HVX_Vector *)(yrb + col), v_z, -2);
                const HVX_VectorPair xpa = Q6_W_vshuff_VVR(*(const HVX_Vector *)(rra + col), v_z, -2);
                const HVX_VectorPair xpb = Q6_W_vshuff_VVR(*(const HVX_Vector *)(rrb + col), v_z, -2);
                const HVX_Vector ma0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(ypa), v_ia));
                const HVX_Vector ma1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(ypa), v_ia));
                const HVX_Vector mb0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(ypb), v_ib));
                const HVX_Vector mb1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(ypb), v_ib));
                const HVX_Vector oa0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ma0, e0), Q6_V_lo_W(xpa)));
                const HVX_Vector oa1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ma1, e1), Q6_V_hi_W(xpa)));
                const HVX_Vector ob0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(mb0, e0), Q6_V_lo_W(xpb)));
                const HVX_Vector ob1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(mb1, e1), Q6_V_hi_W(xpb)));
                *(HVX_Vector *)(dra + col) = hf_a1zb_f32pair_to_seq_bf16_rne(oa0, oa1);
                *(HVX_Vector *)(drb + col) = hf_a1zb_f32pair_to_seq_bf16_rne(ob0, ob1);
            }
        }
        if (r_loc < nr) {
            const uint32_t ra = row0 + r_loc;
            const HVX_Vector v_ia = hf_a1zb_vsplat_f32(hf_a1zb_postnorm_row_eff_scale(ra, vc_d, inv_N, s->post_eps));
            const uint16_t *yra = y_tile + (size_t)r_loc * N;
            const uint16_t *rra = x_res + (size_t)ra * N;
            uint16_t       *dra = x_out + (size_t)ra * N;
            for (uint32_t col = 0u; col < N; col += 64u) {
                const HVX_Vector e0 = *(const HVX_Vector *)(ew + col +  0u);
                const HVX_Vector e1 = *(const HVX_Vector *)(ew + col + 32u);
                const HVX_VectorPair ypa = Q6_W_vshuff_VVR(*(const HVX_Vector *)(yra + col), v_z, -2);
                const HVX_VectorPair xpa = Q6_W_vshuff_VVR(*(const HVX_Vector *)(rra + col), v_z, -2);
                const HVX_Vector ma0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(ypa), v_ia));
                const HVX_Vector ma1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(ypa), v_ia));
                const HVX_Vector oa0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ma0, e0), Q6_V_lo_W(xpa)));
                const HVX_Vector oa1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(ma1, e1), Q6_V_hi_W(xpa)));
                *(HVX_Vector *)(dra + col) = hf_a1zb_f32pair_to_seq_bf16_rne(oa0, oa1);
            }
        }
        return;
    }

    for (uint32_t r_loc = sub; r_loc < nr; r_loc += nsub) {
        const uint32_t r = row0 + r_loc;
        const HVX_Vector v_iy = hf_a1zb_vsplat_f32(hf_a1zb_postnorm_row_eff_scale(r, vc_d, inv_N, s->post_eps));
        const uint16_t *yr    = y_tile + (size_t)r_loc * N;

        if (r_loc + nsub < nr) {
            if (!s->use_vy_vtcm) hf_a1zb_l2fetch_1d(y_tile + (size_t)(r_loc + nsub) * N, N << 1);
            hf_a1zb_l2fetch_1d((const uint8_t *)(uintptr_t)s->op->va_b3
                               + (size_t)(r + nsub) * N * (s->x_is_f32 ? 4u : 2u),
                               N * (s->x_is_f32 ? 4u : 2u));
        }

        if (s->x_is_f32) {
            const float *rr = (const float *)(uintptr_t)s->op->va_b3 + (size_t)r * N;
            float       *dr = (float *)(uintptr_t)s->op->va_c + (size_t)r * N;
            const bool yr_al = (((uintptr_t)yr & 127u) == 0u);
            for (uint32_t col = 0u; col < N; col += 64u) {
                const HVX_VectorPair yp = hf_a1zb_seq_bf16_to_f32pair(yr_al ? *(const HVX_Vector *)(yr + col) : hf_a1zb_load_u(yr + col));
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col +  0u) : hf_a1zb_load_u(ew + col +  0u);
                const HVX_Vector e1 = ew_al ? *(const HVX_Vector *)(ew + col + 32u) : hf_a1zb_load_u(ew + col + 32u);
                const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(hf_a1zb_load_u(rr + col +  0u), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                const HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(hf_a1zb_load_u(rr + col + 32u), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(yp), v_iy), e1));
                hf_a1zb_store_u(dr + col +  0u, o0);
                hf_a1zb_store_u(dr + col + 32u, o1);
            }
        } else {
            const uint16_t *rr = (const uint16_t *)(uintptr_t)s->op->va_b3 + (size_t)r * N;
            uint16_t       *dr = (uint16_t *)(uintptr_t)s->op->va_c + (size_t)r * N;
            const bool xr_al = (((uintptr_t)rr & 127u) == 0u);
            const bool xo_al = (((uintptr_t)dr & 127u) == 0u);
            const bool yr_al = (((uintptr_t)yr & 127u) == 0u);
            for (uint32_t col = 0u; col < N; col += 64u) {
                const HVX_VectorPair yp = hf_a1zb_seq_bf16_to_f32pair(yr_al ? *(const HVX_Vector *)(yr + col) : hf_a1zb_load_u(yr + col));
                const HVX_Vector xrv = xr_al ? *(const HVX_Vector *)(rr + col) : hf_a1zb_load_u(rr + col);
                const HVX_VectorPair xp = s->x_is_bf16 ? hf_a1zb_seq_bf16_to_f32pair(xrv) : hf_a1zb_seq_f16_to_f32pair(xrv);
                const HVX_Vector e0 = ew_al ? *(const HVX_Vector *)(ew + col +  0u) : hf_a1zb_load_u(ew + col +  0u);
                const HVX_Vector e1 = ew_al ? *(const HVX_Vector *)(ew + col + 32u) : hf_a1zb_load_u(ew + col + 32u);
                const HVX_Vector o0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(yp), v_iy), e0));
                const HVX_Vector o1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(xp), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(yp), v_iy), e1));
                const HVX_Vector ov = s->x_is_bf16 ? hf_a1zb_f32pair_to_seq_bf16_rne(o0, o1)
                                                   : hf_a1zb_f32pair_to_seq_f16(o0, o1);
                if (xo_al) *(HVX_Vector *)(dr + col) = ov;
                else       hf_a1zb_store_u(dr + col, ov);
            }
        }
    }
}

static inline void hf_a1zb_ffn_finalize_minmax_tile(const hf_a1zb_ctx_t *s, uint32_t tile) {
    if (!s->out_row_minmax) return;
    const uint32_t row0 = tile << 6;
    const uint32_t nr   = HF_A1ZB_MIN(64u, s->M - row0);
    const uint32_t vc_d = s->vc_depth;
    for (uint32_t q = 0u; q < nr; ++q) {
        const uint32_t r = row0 + q;
        float mn = 1e30f, mx = -1e30f;
        for (uint32_t rb = 0u; rb < vc_d; ++rb) {
            if (hf_a1zb_mm_min_s[rb][r] < mn) mn = hf_a1zb_mm_min_s[rb][r];
            if (hf_a1zb_mm_max_s[rb][r] > mx) mx = hf_a1zb_mm_max_s[rb][r];
        }
        s->out_row_minmax[2u * r + 0u] = mn;
        s->out_row_minmax[2u * r + 1u] = mx;
    }
}

static __attribute__((noinline)) void hf_a1zb_coop_epi_fn(uint32_t ith, uint32_t nth, void *arg) {
    const hf_a1zb_ctx_t *s = (const hf_a1zb_ctx_t *)arg;
    const uint32_t tot_u = s->coop_ntiles * 4u;
    for (uint32_t u = ith; u < tot_u; u += nth) {
        const uint32_t pos = u >> 2;
        const uint32_t sub = u & 3u;
        hf_a1zb_drain_vc_tile(s, pos, s->coop_t0 + pos, s->coop_n0, s->coop_bn,
                              s->coop_rb, s->coop_e0, s->coop_ne, s->coop_is_last_bi, sub, 4u);
    }
}

static __attribute__((noinline)) void hf_a1zb_coop_postnorm_fn(uint32_t ith, uint32_t nth, void *arg) {
    const hf_a1zb_ctx_t *s = (const hf_a1zb_ctx_t *)arg;
    const uint32_t ntiles = s->coop_w1 - s->coop_w0;
    const uint32_t tot_u  = ntiles * 4u;
    for (uint32_t u = ith; u < tot_u; u += nth) {
        hf_a1zb_postnorm_finalize_tile(s, s->coop_w0 + (u >> 2), u & 3u, 4u);
    }
}

static inline void hf_a1zb_hmx_publish_job(
    hf_a1zb_ctx_t *s, uint32_t active_b, uint32_t pj0, uint32_t n0, uint32_t bn_sub,
    uint32_t t0, uint32_t ntiles, uint32_t nb, uint32_t vc_d,
    uint32_t *p_rb, uint32_t *p_prev_rb, uint32_t *p_job_seq
) {
    uint32_t rb      = *p_rb;
    uint32_t prev_rb = *p_prev_rb;
    uint32_t job_seq = *p_job_seq;
    for (uint32_t bi = 0u; bi < nb; ++bi) {
        const uint32_t e0 = bi * s->seg_batch;
        const uint32_t ne = HF_A1ZB_MIN(s->seg_batch, s->nseg - e0);
        const uint32_t js = job_seq & HF_A1ZB_JOB_RING_MASK;

        while (atomic_load_explicit(&s->ring_busy[rb], memory_order_acquire) != 0u) {
            hf_a1zb_pause();
        }
        while (atomic_load_explicit(&s->jobs[js].slot_busy, memory_order_acquire) != 0u) {
            hf_a1zb_pause();
        }

        hf_a1zb_hmx_exec_microbatch(s, active_b, pj0, bn_sub, t0, ntiles, rb, e0, ne);

        if (nb > 1u && job_seq > 0u) {
            while (atomic_load_explicit(&s->ring_busy[prev_rb], memory_order_acquire) != 0u) {
                hf_a1zb_pause();
            }
        }

        hf_a1zb_vc_job_t *j = &s->jobs[js];
        j->tile0     = (uint16_t)t0;
        j->n0        = (uint16_t)n0;
        j->e0        = (uint16_t)e0;
        j->ne        = (uint16_t)ne;
        j->ntiles    = (uint8_t)ntiles;
        j->bn_cur    = (uint8_t)bn_sub;
        j->ring_b    = (uint8_t)rb;
        j->flags     = (uint8_t)((bi + 1u == nb) ? HF_A1ZB_JOB_FLAG_LAST_BI : 0u);
        j->tot_units = ntiles * 4u;
        atomic_store_explicit(&j->done,      0u, memory_order_relaxed);
        atomic_store_explicit(&j->slot_busy, 1u, memory_order_relaxed);
        atomic_store_explicit(&s->ring_busy[rb], 1u, memory_order_relaxed);
        atomic_store_explicit(&j->state, job_seq << 8, memory_order_release);
        ++job_seq;
        atomic_store_explicit(&s->vc_pub, job_seq, memory_order_release);

        prev_rb = rb;
        rb = (rb + 1u == vc_d) ? 0u : (rb + 1u);
    }
    *p_rb      = rb;
    *p_prev_rb = prev_rb;
    *p_job_seq = job_seq;
}

static __attribute__((noinline)) void hf_a1zb_async_hmx_main(void *arg) {
    hf_a1zb_ctx_t *s = (hf_a1zb_ctx_t *)arg;
    const uint32_t C      = s->n_chunks;
    const uint32_t slots  = s->slots;
    const uint32_t vc_m   = s->vc_m;
    const uint32_t vc_bn  = s->vc_bn;
    const uint32_t vc_d   = s->vc_depth;
    const uint32_t nb     = s->n_batches;
    const bool w_res      = s->weight_res;

    uint32_t dma_cnt      = 0u;
    uint32_t job_seq      = 0u;
    uint32_t rb           = 0u;
    uint32_t prev_rb      = 0u;
    uint32_t b_cur        = 0u;

    if (w_res) {

        const uint32_t nt64  = s->nt64;
        const uint32_t n_sub = hf_a1zb_udiv32(nt64 + vc_bn - 1u, vc_bn);
        const uint32_t bn0   = HF_A1ZB_MIN(vc_bn, nt64);
        hf_a1zb_dma_load_range(s, 0u, bn0, 0u, 0u, &dma_cnt, true);

        for (uint32_t t0 = 0u; t0 < s->mt; t0 += vc_m) {
            const uint32_t ntiles = HF_A1ZB_MIN(vc_m, s->mt - t0);
            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                while (atomic_load_explicit(&s->tile_packed[t0 + ti], memory_order_acquire) < 16u) {
                    hf_a1zb_pause();
                }
            }
            for (uint32_t sub_j = 0u; sub_j < n_sub; ++sub_j) {
                const uint32_t pj0    = sub_j * vc_bn;
                const uint32_t bn_sub = HF_A1ZB_MIN(vc_bn, nt64 - pj0);
                if (t0 == 0u) {
                    if (s->use_hw_dma) hf_a1zb_hw_dma_wait(&dma_cnt);
                    if (sub_j + 1u < n_sub) {
                        const uint32_t nxt_pj0 = (sub_j + 1u) * vc_bn;
                        const uint32_t nxt_bn  = HF_A1ZB_MIN(vc_bn, nt64 - nxt_pj0);
                        hf_a1zb_dma_load_range(s, nxt_pj0, nxt_bn, 0u, nxt_pj0, &dma_cnt, true);
                    }
                }
                hf_a1zb_hmx_publish_job(s, 0u, pj0, pj0, bn_sub, t0, ntiles, nb, vc_d,
                                        &rb, &prev_rb, &job_seq);
            }

            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                const uint32_t tile = t0 + ti;
                atomic_store_explicit(&s->va_slot_allowed_tile[s->slot_lut[tile]],
                                      tile + slots, memory_order_release);
            }
        }
    } else {

        const uint32_t bn0 = HF_A1ZB_MIN(s->bn_cap, s->nt64);
        hf_a1zb_dma_load_range(s, 0u, bn0, 0u, 0u, &dma_cnt, true);

        for (uint32_t w_base = 0u; w_base < s->mt; w_base += slots) {
            const uint32_t w_end = HF_A1ZB_MIN(w_base + slots, s->mt);

            for (uint32_t ch = 0u; ch < C; ++ch) {
                const uint32_t n_ch_base = ch * s->bn_cap;
                const uint32_t bn_ch     = HF_A1ZB_MIN(s->bn_cap, s->nt64 - n_ch_base);
                const bool is_last_step  = (w_end >= s->mt) && (ch + 1u >= C);

                if (s->use_hw_dma) hf_a1zb_hw_dma_wait(&dma_cnt);
                if (!is_last_step) {
                    const uint32_t next_ch = (ch + 1u < C) ? (ch + 1u) : 0u;
                    const uint32_t next_n0 = next_ch * s->bn_cap;
                    const uint32_t next_bn = HF_A1ZB_MIN(s->bn_cap, s->nt64 - next_n0);
                    hf_a1zb_dma_load_range(s, next_n0, next_bn, b_cur ^ 1u, 0u, &dma_cnt, true);
                }

                const uint32_t n_sub = hf_a1zb_udiv32(bn_ch + vc_bn - 1u, vc_bn);
                for (uint32_t sub_j = 0u; sub_j < n_sub; ++sub_j) {
                    const uint32_t pj0    = sub_j * vc_bn;
                    const uint32_t n0     = n_ch_base + pj0;
                    const uint32_t bn_sub = HF_A1ZB_MIN(vc_bn, bn_ch - pj0);
                    const bool is_first_col = (ch == 0u && sub_j == 0u);
                    const bool is_last_col  = (ch + 1u == C) && (sub_j + 1u == n_sub);

                    const uint32_t m_step = (is_first_col && !is_last_col && vc_m > 2u) ? 2u : vc_m;

                    for (uint32_t t0 = w_base; t0 < w_end; t0 += m_step) {
                        const uint32_t ntiles = HF_A1ZB_MIN(m_step, w_end - t0);
                        if (is_first_col) {
                            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                while (atomic_load_explicit(&s->tile_packed[t0 + ti], memory_order_acquire) < 16u) {
                                    hf_a1zb_pause();
                                }
                            }
                        }
                        hf_a1zb_hmx_publish_job(s, b_cur, pj0, n0, bn_sub, t0, ntiles, nb, vc_d,
                                                &rb, &prev_rb, &job_seq);

                        if (is_last_col) {
                            for (uint32_t ti = 0u; ti < ntiles; ++ti) {
                                const uint32_t tile = t0 + ti;
                                atomic_store_explicit(&s->va_slot_allowed_tile[s->slot_lut[tile]],
                                                      tile + slots, memory_order_release);
                            }
                        }
                    }
                }
                b_cur ^= 1u;
            }
        }
    }

    if (s->use_hw_dma && dma_cnt > 0u) {
        hf_a1zb_hw_dma_wait(&dma_cnt);
    }
    atomic_store_explicit(&s->vc_all_done, job_seq, memory_order_release);
}

static inline bool hf_a1zb_try_pack_one_async(hf_a1zb_ctx_t *s, uint32_t ith) {
    const uint32_t G = s->mt << 4;
    unsigned int g = atomic_load_explicit(&s->next_pack_g, memory_order_acquire);
    if (g >= G) return false;
    const uint32_t tile = g >> 4;
    const uint32_t sl   = (uint32_t)s->slot_lut[tile];
    if (tile > atomic_load_explicit(&s->va_slot_allowed_tile[sl], memory_order_acquire)) {
        return false;
    }
    if (atomic_compare_exchange_strong_explicit(&s->next_pack_g, &g, g + 1u,
                                                memory_order_acq_rel, memory_order_acquire)) {
        hf_a1zb_pack_one_rg(s, g, ith);
        hf_a1zb_syncht();
        atomic_fetch_add_explicit(&s->tile_packed[g >> 4], 1u, memory_order_release);
        return true;
    }
    return false;
}

static inline bool hf_a1zb_try_fin_one_async(hf_a1zb_ctx_t *s, uint32_t *p_hint) {
    if (atomic_load_explicit(&s->fin_done_cnt, memory_order_acquire) >=
        atomic_load_explicit(&s->fin_ready_cnt, memory_order_acquire)) {
        return false;
    }
    uint32_t h = *p_hint;
    while (h < s->mt && atomic_load_explicit(&s->tile_fin_done[h], memory_order_acquire) >= 4u) {
        ++h;
    }
    *p_hint = h;
    for (uint32_t t = h; t < s->mt; ++t) {
        unsigned int st = atomic_load_explicit(&s->tile_fin_state[t], memory_order_acquire);
        if (st >= 4u) continue;
        if (atomic_compare_exchange_strong_explicit(&s->tile_fin_state[t], &st, st + 1u,
                                                    memory_order_acq_rel, memory_order_acquire)) {
            hf_a1zb_postnorm_finalize_tile(s, t, st, 4u);
            hf_a1zb_syncht();
            const uint32_t dn = atomic_fetch_add_explicit(&s->tile_fin_done[t], 1u, memory_order_acq_rel) + 1u;
            if (dn == 4u) {
                atomic_store_explicit(&s->vy_slot_allowed_tile[s->vy_slot_lut[t]],
                                      t + s->vy_slots, memory_order_release);
                atomic_fetch_add_explicit(&s->fin_done_cnt, 1u, memory_order_release);
            }
            return true;
        }
    }
    return false;
}

static __attribute__((noinline)) void hf_a1zb_async_hvx_main(uint32_t ith, uint32_t nth, void *arg) {
    hf_a1zb_ctx_t *s = (hf_a1zb_ctx_t *)arg;
    const uint32_t n_emit        = s->n_emit_chunks;
    const uint32_t pack_prio_nth = (nth >= 8u) ? 3u : ((nth >= 4u) ? 2u : (nth > 1u ? 1u : 0u));
    const bool is_postnorm       = (s->topo == HF_A1ZB_TOPO_OUT_91 || s->topo == HF_A1ZB_TOPO_W2_93) && !s->gate_only;
    const bool is_ffn_rot        = (s->topo == HF_A1ZB_TOPO_FFN_92) && s->out_bf16_rot;
    uint32_t cur_job  = 0u;
    uint32_t fin_hint = 0u;

    for (;;) {
        const uint32_t pub = atomic_load_explicit(&s->vc_pub, memory_order_acquire);
        if (ith < pack_prio_nth && (pub + 1u) < (cur_job + s->vc_depth)) {
            if (hf_a1zb_try_pack_one_async(s, ith)) continue;
        }
        if (is_postnorm && hf_a1zb_try_fin_one_async(s, &fin_hint)) continue;

        bool did_vc = false;
        while (cur_job < atomic_load_explicit(&s->vc_pub, memory_order_acquire)) {
            hf_a1zb_vc_job_t *j = &s->jobs[cur_job & HF_A1ZB_JOB_RING_MASK];
            unsigned int st = atomic_load_explicit(&j->state, memory_order_acquire);
            if ((st >> 8) != cur_job) {
                ++cur_job;
                continue;
            }
            const uint32_t u = st & 0xFFu;
            const uint32_t tot_units = j->tot_units;
            if (u >= tot_units) {
                ++cur_job;
                continue;
            }
            if (!atomic_compare_exchange_strong_explicit(&j->state, &st, st + 1u,
                                                         memory_order_acq_rel, memory_order_acquire)) {
                continue;
            }

            const uint32_t pos    = u >> 2;
            const uint32_t sub    = u & 3u;
            const uint32_t tile   = (uint32_t)j->tile0 + pos;
            const uint32_t n0     = (uint32_t)j->n0;
            const uint32_t bn_cur = (uint32_t)j->bn_cur;
            const uint32_t rb     = (uint32_t)j->ring_b;
            const uint32_t e0     = (uint32_t)j->e0;
            const uint32_t ne     = (uint32_t)j->ne;
            const bool is_last_bi = ((j->flags & HF_A1ZB_JOB_FLAG_LAST_BI) != 0u);

            if (is_postnorm && is_last_bi) {
                const uint32_t vsl = (uint32_t)s->vy_slot_lut[tile];
                while (tile > atomic_load_explicit(&s->vy_slot_allowed_tile[vsl], memory_order_acquire)) {
                    if (!hf_a1zb_try_fin_one_async(s, &fin_hint)) {
                        hf_a1zb_pause();
                    }
                }
            }

            hf_a1zb_drain_vc_tile(s, pos, tile, n0, bn_cur, rb, e0, ne, is_last_bi, sub, 4u);
            hf_a1zb_syncht();

            const uint32_t done_now = atomic_fetch_add_explicit(&j->done, 1u, memory_order_acq_rel) + 1u;
            if (done_now == tot_units) {
                atomic_store_explicit(&s->ring_busy[rb], 0u, memory_order_release);
                atomic_store_explicit(&j->slot_busy,     0u, memory_order_release);
            }

            if (is_last_bi && (is_postnorm || is_ffn_rot)) {
                const uint32_t cd = atomic_fetch_add_explicit(&s->tile_sub_done[tile], 1u, memory_order_acq_rel) + 1u;
                if (cd == 4u * n_emit) {
                    if (is_postnorm) {
                        atomic_store_explicit(&s->tile_fin_state[tile], 0u, memory_order_release);
                        atomic_fetch_add_explicit(&s->fin_ready_cnt, 1u, memory_order_release);
                    } else if (is_ffn_rot) {
                        hf_a1zb_ffn_finalize_minmax_tile(s, tile);
                        hf_a1zb_syncht();
                    }
                }
            }
            did_vc = true;
            break;
        }
        if (did_vc) continue;
        if (hf_a1zb_try_pack_one_async(s, ith)) continue;

        if (cur_job >= atomic_load_explicit(&s->vc_all_done, memory_order_acquire) &&
            (!is_postnorm || atomic_load_explicit(&s->fin_done_cnt, memory_order_acquire) >= s->mt)) {
            break;
        }
        hf_a1zb_pause64();
    }
}

static __attribute__((noinline)) bool hf_a1zb_parse_weight_view(
    uint64_t va_w, uint64_t va_scale, uint64_t va_meta_cand0, uint32_t sz_meta0,
    uint64_t va_meta_cand1, uint32_t sz_meta1, uint32_t weight_fmt, uint32_t N, uint32_t K,
    hf_a1zb_weight_view_t *out
) {
    if (!va_w || !out) return false;
    memset(out, 0, sizeof(*out));
    const uint8_t *base = (const uint8_t *)(uintptr_t)va_w;

    const hf_a1_weightn_2l_meta_t *m_ext = NULL;
    if (va_meta_cand0 != 0u && sz_meta0 >= sizeof(hf_a1_weightn_2l_meta_t)) {
        const hf_a1_weightn_2l_meta_t *c0 = (const hf_a1_weightn_2l_meta_t *)(uintptr_t)va_meta_cand0;
        if (c0->magic == HF_A1_ABI_MAGIC && c0->version == HF_A1_ABI_VERSION) m_ext = c0;
    }
    if (!m_ext && va_meta_cand1 != 0u && sz_meta1 >= sizeof(hf_a1_weightn_2l_meta_t)) {
        const hf_a1_weightn_2l_meta_t *c1 = (const hf_a1_weightn_2l_meta_t *)(uintptr_t)va_meta_cand1;
        if (c1->magic == HF_A1_ABI_MAGIC && c1->version == HF_A1_ABI_VERSION) m_ext = c1;
    }

    if (m_ext != NULL) {

        out->seg_k        = m_ext->seg_k ? m_ext->seg_k : K;
        out->nseg         = m_ext->nseg ? m_ext->nseg : hf_a1zb_udiv32(K, out->seg_k);
        out->is_2x        = (m_ext->op_mode != HF_A1_OP_INT4_1X_2L) && (weight_fmt != HF_FMT_HWDEC_WEIGHTN_1X_2L);
        out->force_bm     = m_ext->force_bm;
        out->force_bn64   = m_ext->force_bn64;
        out->w_ddr        = base;
        out->vh_ddr       = (const uint8_t *)(uintptr_t)m_ext->va_vh;
        out->seg_sf16_ddr = (const uint16_t *)(uintptr_t)m_ext->va_seg_sf16;
        out->super_sc_ddr = (m_ext->va_super_sc != 0u) ? (const float *)(uintptr_t)m_ext->va_super_sc
                                                       : (const float *)(uintptr_t)va_scale;
        out->weff_sum_ddr = (const float *)(uintptr_t)m_ext->va_weff_sum;
        if (!out->vh_ddr || !out->super_sc_ddr || !out->weff_sum_ddr) return false;
        if (out->nseg > 1u && !out->seg_sf16_ddr) return false;
    } else {

        hf_a1zb_payload_hdr_t hdr;
        memcpy(&hdr, base, sizeof(hdr));
        if (hdr.magic != HF_HWDEC_A1_MAGIC || hdr.version != HF_HWDEC_A1_VER || hdr.N != N || hdr.K != K) {
            return false;
        }
        out->seg_k        = hdr.seg_k;
        out->nseg         = hdr.nseg;
        out->is_2x        = (hdr.is_2x != 0u);
        out->w_ddr        = base + hdr.off_w;
        out->vh_ddr       = base + hdr.off_vh;
        out->seg_sf16_ddr = (const uint16_t *)(base + hdr.off_seg_sf16);
        out->super_sc_ddr = (const float *)(base + hdr.off_super_sc);
        out->weff_sum_ddr = (const float *)(base + hdr.off_weff_sum);
    }

    if (out->seg_k == 0u || (out->seg_k & 31u) != 0u || out->nseg == 0u ||
        out->nseg > HF_A1ZB_MAX_SEGS || out->seg_k * out->nseg != K) {
        return false;
    }
    return true;
}

typedef struct {
    bool     valid;
    bool     full_vc;
    bool     use_vy;
    bool     w_res;
    uint32_t slots;
    uint32_t vy_slots;
    uint32_t bn;
    uint32_t vc_bn;
    uint32_t vc_m;
    uint32_t vc_d;
    uint32_t sb;
    uint32_t passes;
    int64_t  score;
    size_t   used;
} hf_a1zb_plan_cand_t;

static inline bool hf_a1zb_plan_better(const hf_a1zb_plan_cand_t *a, const hf_a1zb_plan_cand_t *b, uint32_t nt64) {
    if (!b->valid) return true;
    if (a->score != b->score) return (a->score < b->score);
    if (a->passes != b->passes) return (a->passes < b->passes);
    if (a->vc_m != b->vc_m) return (a->vc_m > b->vc_m);
    if (a->bn != b->bn) {
        const bool da = (hf_a1zb_umod32(nt64, a->bn) == 0u);
        const bool db = (hf_a1zb_umod32(nt64, b->bn) == 0u);
        if (da != db) return da;
        return (a->bn > b->bn);
    }
    return (a->used < b->used);
}

static __attribute__((noinline)) bool hf_a1zb_plan_vtcm(hf_a1zb_ctx_t *s, uint32_t force_bm, uint32_t force_bn64) {
    const size_t vtcm_avail = (s->env->vtcm_size > HF_A1ZB_VTCM_GUARD_B + 4096u)
                            ? HF_A1ZB_MIN((size_t)s->env->vtcm_size - HF_A1ZB_VTCM_GUARD_B,
                                          (size_t)HF_A1ZB_VTCM_HARD_CAP_B)
                            : 0u;
    if (vtcm_avail <= 4096u) return false;

    const bool is_qkv      = (s->topo == HF_A1ZB_TOPO_QKV_90);
    const bool is_postnorm = (s->topo == HF_A1ZB_TOPO_OUT_91 || s->topo == HF_A1ZB_TOPO_W2_93) && !s->gate_only;
    const bool force_vy    = is_postnorm && ((s->y_stage_f16 == NULL) ||
                             ((hf_v6x_get_plan_flags(s->op) & HF_V6X_PLAN_FORCE_VY_VTCM) != 0u));
    const size_t va_slot_b = (size_t)s->kt * 2048u;
    const size_t vy_slot_b = HF_A1ZB_ALIGN_UP((size_t)64u * (size_t)s->N * 2u, 2048u);
    const uint32_t nw      = s->nw;
    const uint32_t nt64    = s->nt64;
    const uint32_t mt      = s->mt;

    uint32_t ddr_vy_slots = 0u;
    if (is_postnorm && s->y_stage_f16 != NULL && s->op->size_b2 >= (uint32_t)vy_slot_b) {
        ddr_vy_slots = hf_a1zb_udiv32(s->op->size_b2, (uint32_t)(64u * s->N * 2u));
        if (ddr_vy_slots > mt) ddr_vy_slots = mt;
    }

    uint32_t bn_cands[8];
    uint32_t n_bn_c = 0u;
    if (force_bn64 != 0u) {
        uint32_t fb = HF_A1ZB_MIN(force_bn64, nt64);
        if (is_qkv) fb &= ~1u;
        if (fb > 0u) bn_cands[n_bn_c++] = fb;
    } else if (is_qkv) {
        static const uint32_t kQkvBn[4] = { 2u, 4u, 6u, 8u };
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (kQkvBn[i] <= nt64) bn_cands[n_bn_c++] = kQkvBn[i];
        }
        if ((nt64 & 1u) == 0u && nt64 > 8u) bn_cands[n_bn_c++] = nt64;
    } else {
        static const uint32_t kGenBn[6] = { 1u, 2u, 3u, 4u, 6u, 8u };
        for (uint32_t i = 0u; i < 6u; ++i) {
            if (kGenBn[i] <= nt64) bn_cands[n_bn_c++] = kGenBn[i];
        }
        if (nw == 1u && nt64 > 8u) bn_cands[n_bn_c++] = nt64;
    }

    uint32_t sb_cands[6];
    uint32_t n_sb_c = 0u;
    sb_cands[n_sb_c++] = s->nseg;
    static const uint32_t kSbFall[5] = { 16u, 12u, 8u, 4u, 2u };
    for (uint32_t i = 0u; i < 5u; ++i) {
        if (kSbFall[i] < s->nseg) sb_cands[n_sb_c++] = kSbFall[i];
    }

    const uint32_t vy_lo = (is_postnorm && force_vy) ? 1u : 0u;
    const uint32_t vy_hi = is_postnorm ? 1u : 0u;

    hf_a1zb_plan_cand_t best;
    memset(&best, 0, sizeof(best));

    for (uint32_t vy_try = vy_lo; vy_try <= vy_hi; ++vy_try) {
        const bool use_vy = is_postnorm && (vy_try != 0u);
        if (is_postnorm && !use_vy && ddr_vy_slots == 0u) continue;
        const size_t per_slot = va_slot_b + (use_vy ? vy_slot_b : 0u);
        uint32_t sl_lim = HF_A1ZB_MIN(HF_A1ZB_MAX_SLOTS, mt);
        if (is_postnorm && !use_vy && ddr_vy_slots < sl_lim) sl_lim = ddr_vy_slots;

        for (uint32_t sbi = 0u; sbi < n_sb_c; ++sbi) {
            const uint32_t sb = sb_cands[sbi];
            const bool full_vc = (sb == s->nseg);

            if (!full_vc && best.valid && best.full_vc && s->nseg <= 20u) continue;

            for (uint32_t bi = 0u; bi < n_bn_c; ++bi) {
                const uint32_t bn = bn_cands[bi];
                const bool w_res = (bn == nt64) && (nw == 1u);
                const uint32_t w_copies = w_res ? 1u : 2u;

                uint32_t vcbn_list[3];
                uint32_t n_vcbn = 0u;
                if (w_res) {
                    if (is_qkv) {
                        vcbn_list[n_vcbn++] = HF_A1ZB_MIN(4u, bn);
                        if (bn >= 2u) vcbn_list[n_vcbn++] = 2u;
                    } else {
                        if (bn >= 4u) vcbn_list[n_vcbn++] = 4u;
                        if (bn >= 2u) vcbn_list[n_vcbn++] = 2u;
                        vcbn_list[n_vcbn++] = 1u;
                    }
                } else {
                    vcbn_list[n_vcbn++] = bn;
                    if (!is_qkv && bn > 2u) vcbn_list[n_vcbn++] = 2u;
                    if (!is_qkv && bn > 1u) vcbn_list[n_vcbn++] = 1u;
                }

                const size_t sz_b1  = HF_A1ZB_ALIGN_UP((size_t)bn * s->kt * 1024u, 2048u);
                const size_t sz_vh1 = HF_A1ZB_ALIGN_UP((size_t)bn * s->nseg * 1024u, 2048u);

                for (uint32_t vi = 0u; vi < n_vcbn; ++vi) {
                    const uint32_t vc_bn = vcbn_list[vi];
                    if (is_qkv && ((vc_bn & 1u) != 0u || vc_bn == 0u)) continue;

                    for (uint32_t vc_d = 3u; vc_d >= 2u; --vc_d) {
                        static const uint32_t kVcmCands[12] = { 16u, 13u, 12u, 11u, 10u, 9u, 8u, 6u, 4u, 3u, 2u, 1u };
                        for (uint32_t mi = 0u; mi < 12u; ++mi) {
                            const uint32_t vc_m = kVcmCands[mi];
                            const size_t sz_vc1 = HF_A1ZB_ALIGN_UP((size_t)vc_m * vc_bn * sb * 8192u, 2048u);
                            const size_t sz_acc = full_vc ? 0u : HF_A1ZB_ALIGN_UP((size_t)vc_m * vc_bn * 8192u, 2048u);
                            const size_t fixed  = (size_t)nw * ((size_t)w_copies * (sz_b1 + sz_vh1) + (size_t)vc_d * sz_vc1 + sz_acc);
                            if (fixed >= vtcm_avail) continue;

                            uint32_t max_sl = hf_a1zb_udiv32((uint32_t)(vtcm_avail - fixed), (uint32_t)per_slot);
                            if (max_sl > sl_lim) max_sl = sl_lim;
                            if (force_bm != 0u) {
                                if (force_bm > max_sl) continue;
                                max_sl = force_bm;
                            }
                            if (max_sl == 0u) continue;

                            if (w_res && mt >= 4u && max_sl < 4u) continue;

                            const uint32_t p0 = w_res ? 1u : hf_a1zb_udiv32(mt + max_sl - 1u, max_sl);
                            const uint32_t p_hi = (!w_res && !force_bm && max_sl > 2u) ? (p0 + 1u) : p0;
                            for (uint32_t passes = p0; passes <= p_hi; ++passes) {
                                uint32_t eff_sl = (!w_res && !force_bm)
                                                ? hf_a1zb_udiv32(mt + passes - 1u, passes)
                                                : max_sl;
                                if (eff_sl == 0u || eff_sl > max_sl) continue;

                                uint32_t eff_vcm = HF_A1ZB_MIN(vc_m, eff_sl);
                                if (w_res && eff_sl >= 4u && eff_vcm > (eff_sl >> 1)) eff_vcm = eff_sl >> 1;
                                if (!w_res && eff_vcm > 1u) {

                                    const uint32_t n_mb = hf_a1zb_udiv32(eff_sl + eff_vcm - 1u, eff_vcm);
                                    eff_vcm = hf_a1zb_udiv32(eff_sl + n_mb - 1u, n_mb);
                                    if (eff_vcm > vc_m) eff_vcm = vc_m;
                                }
                                if (eff_vcm == 0u) eff_vcm = 1u;

                                const size_t eff_vc1 = HF_A1ZB_ALIGN_UP((size_t)eff_vcm * vc_bn * sb * 8192u, 2048u);
                                const size_t eff_acc = full_vc ? 0u : HF_A1ZB_ALIGN_UP((size_t)eff_vcm * vc_bn * 8192u, 2048u);
                                const size_t sz_a    = HF_A1ZB_ALIGN_UP((size_t)eff_sl * va_slot_b, 2048u);
                                const size_t sz_vy   = use_vy ? ((size_t)eff_sl * vy_slot_b) : 0u;
                                const size_t used    = sz_a + sz_vy
                                                     + (size_t)nw * ((size_t)w_copies * (sz_b1 + sz_vh1) + (size_t)vc_d * eff_vc1 + eff_acc);
                                if (used > vtcm_avail) continue;

                                uint32_t m_batches = 0u;
                                if (w_res) {
                                    m_batches = hf_a1zb_udiv32(mt + eff_vcm - 1u, eff_vcm);
                                } else {
                                    const uint32_t fw = hf_a1zb_udiv32(mt, eff_sl);
                                    const uint32_t rw = mt - fw * eff_sl;
                                    m_batches = fw * hf_a1zb_udiv32(eff_sl + eff_vcm - 1u, eff_vcm)
                                              + (rw ? hf_a1zb_udiv32(rw + eff_vcm - 1u, eff_vcm) : 0u);
                                }
                                const uint32_t n_ch = hf_a1zb_udiv32(nt64 + bn - 1u, bn);
                                const uint32_t full_ch = hf_a1zb_udiv32(nt64, bn);
                                const uint32_t rem_bn  = nt64 - full_ch * bn;
                                const uint32_t n_emit_c = full_ch * hf_a1zb_udiv32(bn + vc_bn - 1u, vc_bn)
                                                        + (rem_bn ? hf_a1zb_udiv32(rem_bn + vc_bn - 1u, vc_bn) : 0u);
                                const uint32_t n_bat = hf_a1zb_udiv32(s->nseg + sb - 1u, sb);
                                const uint32_t jobs  = m_batches * n_emit_c * n_bat;
                                const uint32_t bias  = m_batches * nt64 * s->nseg * nw;
                                const uint32_t w_kb  = passes * nw * (nt64 * s->kt + nt64 * s->nseg);
                                const uint32_t vy_kb = (is_postnorm && !use_vy) ? (mt * (s->N >> 2)) : 0u;
                                const uint32_t tot_u = eff_vcm * 4u;
                                const uint32_t hvx_w = hf_a1zb_udiv32(tot_u + HF_A1ZB_NHVX - 1u, HF_A1ZB_NHVX);
                                const uint32_t u_waste = hvx_w * HF_A1ZB_NHVX - tot_u;

                                int64_t score = (int64_t)((w_kb * 11u) >> 5)
                                              + (int64_t)((vy_kb * 11u) >> 5)
                                              + (int64_t)(bias >> 2)
                                              + (int64_t)jobs * 4LL
                                              + (int64_t)(jobs * u_waste) * 2LL
                                              + (w_res ? 0LL : (int64_t)passes * 1000LL)
                                              + ((!w_res && bn == 1u) ? 3000LL : 0LL)
                                              + (full_vc ? 0LL : 30000LL)
                                              - ((vc_d >= 3u) ? 5000LL : 0LL)
                                              - ((hf_a1zb_umod32(nt64, bn) == 0u) ? 500LL : 0LL);
                                (void)n_ch;

                                hf_a1zb_plan_cand_t cand;
                                cand.valid    = true;
                                cand.full_vc  = full_vc;
                                cand.use_vy   = use_vy;
                                cand.w_res    = w_res;
                                cand.slots    = eff_sl;
                                cand.vy_slots = is_postnorm ? (use_vy ? eff_sl : ddr_vy_slots) : eff_sl;
                                cand.bn       = bn;
                                cand.vc_bn    = vc_bn;
                                cand.vc_m     = eff_vcm;
                                cand.vc_d     = vc_d;
                                cand.sb       = sb;
                                cand.passes   = passes;
                                cand.score    = score;
                                cand.used     = used;

                                if (hf_a1zb_plan_better(&cand, &best, nt64)) {
                                    best = cand;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (!best.valid) return false;

    s->slots            = best.slots;
    s->vy_slots         = best.vy_slots;
    s->bn_cap           = best.bn;
    s->vc_bn            = best.vc_bn;
    s->vc_m             = best.vc_m;
    s->vc_depth         = best.vc_d;
    s->seg_batch        = best.sb;
    s->n_batches        = hf_a1zb_udiv32(s->nseg + best.sb - 1u, best.sb);
    s->n_chunks         = hf_a1zb_udiv32(nt64 + best.bn - 1u, best.bn);
    s->weight_passes    = best.passes;
    s->full_vc_resident = best.full_vc;
    s->use_vy_vtcm      = best.use_vy;
    s->weight_res       = best.w_res;
    s->va_slot_b        = va_slot_b;
    s->vy_slot_b        = vy_slot_b;

    uint32_t n_emit = 0u;
    for (uint32_t ch = 0u; ch < s->n_chunks; ++ch) {
        const uint32_t bn_ch = HF_A1ZB_MIN(s->bn_cap, nt64 - ch * s->bn_cap);
        n_emit += hf_a1zb_udiv32(bn_ch + s->vc_bn - 1u, s->vc_bn);
    }
    s->n_emit_chunks = n_emit;

    for (uint32_t t = 0u; t < mt; ++t) {
        s->slot_lut[t]    = (uint8_t)hf_a1zb_umod32(t, s->slots);
        s->vy_slot_lut[t] = (uint8_t)hf_a1zb_umod32(t, s->vy_slots);
    }

    uint8_t *vtcm = (uint8_t *)HF_A1ZB_ALIGN_UP((uintptr_t)s->env->vtcm_base, 2048u);
    uint8_t *vp   = vtcm;
    const uint32_t w_copies = s->weight_res ? 1u : 2u;
    const size_t sz_a   = HF_A1ZB_ALIGN_UP((size_t)s->slots * va_slot_b, 2048u);
    const size_t sz_vy  = s->use_vy_vtcm ? ((size_t)s->slots * vy_slot_b) : 0u;
    const size_t sz_b1  = HF_A1ZB_ALIGN_UP((size_t)s->bn_cap * s->kt * 1024u, 2048u);
    const size_t sz_vh1 = HF_A1ZB_ALIGN_UP((size_t)s->bn_cap * s->nseg * 1024u, 2048u);
    const size_t sz_vc1 = HF_A1ZB_ALIGN_UP((size_t)s->vc_m * s->vc_bn * s->seg_batch * 8192u, 2048u);
    const size_t sz_acc = s->full_vc_resident ? 0u : HF_A1ZB_ALIGN_UP((size_t)s->vc_m * s->vc_bn * 8192u, 2048u);

    s->vtcm_a  = vp; vp += sz_a;
    s->vtcm_vy = s->use_vy_vtcm ? vp : NULL; vp += sz_vy;
    for (uint32_t b = 0u; b < w_copies; ++b) {
        for (uint32_t m = 0u; m < nw; ++m) { s->vtcm_b[b][m] = vp; vp += sz_b1; }
    }
    if (w_copies == 1u) {
        for (uint32_t m = 0u; m < nw; ++m) s->vtcm_b[1u][m] = s->vtcm_b[0u][m];
    }
    for (uint32_t b = 0u; b < w_copies; ++b) {
        for (uint32_t m = 0u; m < nw; ++m) { s->vtcm_vh[b][m] = vp; vp += sz_vh1; }
    }
    if (w_copies == 1u) {
        for (uint32_t m = 0u; m < nw; ++m) s->vtcm_vh[1u][m] = s->vtcm_vh[0u][m];
    }
    for (uint32_t c = 0u; c < s->vc_depth; ++c) {
        for (uint32_t m = 0u; m < nw; ++m) { s->vtcm_vc[c][m] = vp; vp += sz_vc1; }
    }
    for (uint32_t m = 0u; m < nw; ++m) {
        s->vtcm_acc[m] = s->full_vc_resident ? NULL : vp; vp += sz_acc;
    }

    s->vtcm_used = (size_t)(vp - vtcm);
    return (s->vtcm_used <= vtcm_avail && s->vtcm_used <= HF_A1ZB_VTCM_HARD_CAP_B);
}

static inline bool hf_a1zb_can_handle_op(const hf_op_desc_t *op) {
    if (!op) return false;
    if (op->weight_fmt != HF_FMT_HWDEC_WEIGHTN_1X_2L &&
        op->weight_fmt != HF_FMT_HWDEC_WEIGHTN_2X_2L) {
        return false;
    }
    return (op->op_id == HF_OP_GEMM_HETERO)
        || (op->op_id == HF_OP_V6X_QKV_FUSED)
        || (op->op_id == HF_OP_V6X_OUT_RES_FUSED)
        || (op->op_id == HF_OP_V6X_FFN_SWIGLU_FUSED)
        || (op->op_id == HF_OP_V6X_W2_POSTNORM_FUSED);
}

static __attribute__((noinline)) int hf_hwdec_run_a1_zerobarrier(
    hf_env_t *env, const hf_op_desc_t *op, hf_op_stats_t *st
) {
    if (!env || !op) return HF_A1ZB_DISPATCH_PASSTHROUGH;
    if (!hf_a1zb_can_handle_op(op)) return HF_A1ZB_DISPATCH_PASSTHROUGH;
    if (!env->vtcm_base || !env->run_hvx || env->n_hvx == 0u || env->n_hvx > HF_A1ZB_MAX_W) return -240;

    const uint32_t M = op->m, N = op->n, K = op->k;
    if (!M || !N || !K || M > HF_A1ZB_MAX_ROWS || N > HF_A1ZB_MAX_N || K > HF_A1ZB_MAX_K) return -241;
    if ((N & 63u) != 0u || (K & 127u) != 0u || !op->va_a || !op->va_b || !op->va_c) return -242;

    hf_a1zb_ctx_t *s = &hf_a1zb_global_ctx;
    memset(s, 0, sizeof(*s));
    s->env  = env;
    s->op   = op;
    s->M    = M;
    s->N    = N;
    s->K    = K;
    s->mt   = (M + 63u) >> 6;
    s->nt64 = N >> 6;
    s->kt   = K >> 5;
    s->nw   = (op->op_id == HF_OP_V6X_FFN_SWIGLU_FUSED) ? 2u : 1u;

    if (!hf_a1zb_parse_weight_view(op->va_b, op->va_scale, op->va_lut, op->size_lut,
                                   op->va_wsum, op->size_wsum, op->weight_fmt, N, K, &s->wv[0])) {
        return -243;
    }
    if (s->nw == 2u) {
        const uint64_t lut_hi_va = (op->va_lut != 0u && op->size_lut >= 2u * sizeof(hf_a1_weightn_2l_meta_t))
                                 ? (op->va_lut + sizeof(hf_a1_weightn_2l_meta_t)) : 0u;
        const uint32_t lut_hi_sz = lut_hi_va ? (uint32_t)sizeof(hf_a1_weightn_2l_meta_t) : 0u;
        if (!hf_a1zb_parse_weight_view(op->va_b3, op->va_scale3, op->va_b2, op->size_b2,
                                       lut_hi_va, lut_hi_sz, op->weight_fmt, N, K, &s->wv[1])) {
            return -244;
        }
        if (s->wv[1].seg_k != s->wv[0].seg_k || s->wv[1].nseg != s->wv[0].nseg) return -245;
    }

    s->segt  = s->wv[0].seg_k >> 5;
    s->nseg  = s->wv[0].nseg;
    s->is_2x = s->wv[0].is_2x;
    s->use_h32  = (op->rot_mode == HF_ROT_FWHT32);
    s->a_is_f32 = ((op->flags & HF_FLAG_A_IS_F32) != 0u);
#if defined(HF_ON_QURT)
    s->use_hw_dma = ((op->flags & HF_FLAG_USE_DMA_B) != 0u);
#else
    s->use_hw_dma = false;
#endif

    const uint64_t aux0   = hf_desc_get_aux_va0(op);
    const uint64_t aux1   = hf_desc_get_aux_va1(op);
    const bool flag_xbf16 = ((op->flags & HF_FLAG_V6X_X_IS_BF16) != 0u);
    const float *inv_fold = (((op->flags & HF_FLAG_HAS_FOLD) != 0u) && op->va_fold != 0u)
                          ? (const float *)(uintptr_t)op->va_fold : NULL;
    const float *op70_w   = NULL;

    switch (op->op_id) {
    case HF_OP_GEMM_HETERO:
        s->topo          = HF_A1ZB_TOPO_OP20;
        s->a_is_bf16_rot = (!s->a_is_f32) && ((op->flags & (HF_FLAG_A_IS_BF16_ROT | HF_FLAG_EXT_F23_OUT_BF16_ROT)) != 0u);
        s->a_is_bf16     = (!s->a_is_f32) && (!s->a_is_bf16_rot) && flag_xbf16;
        s->a_row_minmax  = (s->a_is_bf16_rot && aux1 != 0u) ? (const float *)(uintptr_t)aux1 : NULL;
        s->c_is_bf16     = flag_xbf16 && ((op->flags & HF_FLAG_C_IS_F32) == 0u);
        s->c_is_f16      = (!s->c_is_bf16) && ((op->flags & HF_FLAG_C_IS_F32) == 0u);
        break;

    case HF_OP_V6X_QKV_FUSED:
        s->topo       = HF_A1ZB_TOPO_QKV_90;
        s->a_is_bf16  = (!s->a_is_f32) && flag_xbf16;
        s->do_op70    = (aux0 != 0u);
        op70_w        = (const float *)(uintptr_t)aux0;
        s->op70_eps   = (op->reserved[6] != 0u) ? hf_a1zb_u32_to_f32(op->reserved[6]) : 1e-5f;
        s->n_heads    = op->param[0];
        s->q_mul      = (op->param[2] != 0u) ? hf_a1zb_u32_to_f32(op->param[2]) : 1.0f;
        s->qk_eps     = (op->param[3] != 0u) ? hf_a1zb_u32_to_f32(op->param[3]) : 1e-6f;
        s->qn_w       = (const float *)(uintptr_t)op->va_scale2;
        s->kn_w       = (const float *)(uintptr_t)op->va_scale3;
        s->pe_cs      = (const float *)(uintptr_t)op->va_fold2;
        s->k_out_f16  = (uint16_t *)(uintptr_t)op->va_b2;
        s->v_out_f16  = (uint16_t *)(uintptr_t)op->va_b3;
        s->qkv_stride = (op->h_mid != 0u) ? op->h_mid : M;
        s->qkv_roff   = hf_desc_get_aux_sz1(op);
        if (!s->n_heads || op->param[1] != 128u || N != 3u * s->n_heads * 128u ||
            !s->qn_w || !s->kn_w || !s->pe_cs || !s->k_out_f16 || !s->v_out_f16) {
            return -246;
        }
        break;

    case HF_OP_V6X_OUT_RES_FUSED:
        s->topo        = HF_A1ZB_TOPO_OUT_91;
        s->gate_only   = ((op->flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u);
        s->x_is_f32    = ((op->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
        s->x_is_bf16   = (!s->x_is_f32) && flag_xbf16;
        s->post_eff_w  = (const float *)(uintptr_t)aux0;
        s->post_eps    = (op->param[0] != 0u) ? hf_a1zb_u32_to_f32(op->param[0]) : 1e-5f;
        s->y_stage_f16 = (op->va_b2 && op->va_b2 != op->va_c && op->va_b2 != op->va_b3 &&
                             op->size_b2 >= 64u * N * 2u)
                            ? (uint16_t *)(uintptr_t)op->va_b2 : NULL;
        if (!op->va_b3 || !s->post_eff_w) return -247;
        break;

    case HF_OP_V6X_FFN_SWIGLU_FUSED:
        s->topo           = HF_A1ZB_TOPO_FFN_92;
        s->a_is_bf16      = (!s->a_is_f32) && flag_xbf16;
        s->do_op70        = (aux0 != 0u);
        op70_w            = (const float *)(uintptr_t)aux0;
        s->op70_eps       = (op->param[0] != 0u) ? hf_a1zb_u32_to_f32(op->param[0]) : 1e-5f;
        s->inv_fold_w2    = (op->va_fold2 != 0u) ? (const float *)(uintptr_t)op->va_fold2 : NULL;
        s->out_row_minmax = (aux1 != 0u) ? (float *)(uintptr_t)aux1 : NULL;
        s->out_bf16_rot   = !(((op->flags & HF_FLAG_EXT_C_IS_F16) != 0u) &&
                              ((op->flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) == 0u));
        s->c_is_f16       = (!s->out_bf16_rot) && ((op->flags & HF_FLAG_C_IS_F32) == 0u);
        break;

    case HF_OP_V6X_W2_POSTNORM_FUSED:
        s->topo          = HF_A1ZB_TOPO_W2_93;
        s->a_is_bf16_rot = (!s->a_is_f32) && ((op->flags & HF_FLAG_A_IS_F16_EXPLICIT) == 0u);
        s->a_row_minmax  = (s->a_is_bf16_rot && aux1 != 0u) ? (const float *)(uintptr_t)aux1 : NULL;
        s->gate_only     = ((op->flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u);
        s->x_is_f32      = ((op->flags & HF_FLAG_V6X_X_IS_F32) != 0u);
        s->x_is_bf16     = (!s->x_is_f32) && flag_xbf16;
        s->post_eff_w    = (const float *)(uintptr_t)aux0;
        s->post_eps      = (op->param[0] != 0u) ? hf_a1zb_u32_to_f32(op->param[0]) : 1e-5f;
        s->y_stage_f16   = (op->va_b2 && op->va_b2 != op->va_c && op->va_b2 != op->va_b3 &&
                             op->size_b2 >= 64u * N * 2u)
                            ? (uint16_t *)(uintptr_t)op->va_b2 : NULL;
        if (!op->va_b3 || !s->post_eff_w) return -248;
        break;

    default:
        return HF_A1ZB_DISPATCH_PASSTHROUGH;
    }

    s->eff_wf = (s->do_op70 && op70_w)
              ? (inv_fold ? hf_a1zb_eff_wf : op70_w)
              : inv_fold;
    if (s->do_op70 && op70_w && inv_fold) {
        for (uint32_t k = 0u; k < K; ++k) hf_a1zb_eff_wf[k] = op70_w[k] * inv_fold[k];
        hf_a1zb_dccleaninva_range(hf_a1zb_eff_wf, (size_t)K * sizeof(float));
        hf_a1zb_syncht();
    }

    uint32_t f_bm = s->wv[0].force_bm ? s->wv[0].force_bm : hf_v6x_get_force_slots(op);
    uint32_t f_bn = s->wv[0].force_bn64 ? s->wv[0].force_bn64 : hf_v6x_get_force_bn(op);
    if (!hf_a1zb_plan_vtcm(s, f_bm, f_bn)) return -249;

    const bool is_postnorm = (s->topo == HF_A1ZB_TOPO_OUT_91 || s->topo == HF_A1ZB_TOPO_W2_93) && !s->gate_only;
    if (is_postnorm) {
        for (uint32_t rb = 0u; rb < s->vc_depth; ++rb) {
            memset(hf_a1zb_row_sq_s[rb], 0, (size_t)M * sizeof(float));
        }
    }
    if (s->topo == HF_A1ZB_TOPO_FFN_92 && s->out_bf16_rot) {
        for (uint32_t rb = 0u; rb < s->vc_depth; ++rb) {
            for (uint32_t r = 0u; r < M; ++r) {
                hf_a1zb_mm_min_s[rb][r] =  1e30f;
                hf_a1zb_mm_max_s[rb][r] = -1e30f;
            }
        }
    }

#if defined(HF_ON_QURT)
    const bool use_persistent = (env->hmx_start != NULL && env->hmx_wait != NULL) &&
                                ((hf_v6x_get_plan_flags(op) & HF_V6X_PLAN_FORCE_COOP) == 0u);
#else
    const bool use_persistent = false;
#endif

    if (use_persistent) {

        atomic_store_explicit(&s->next_pack_g,   0u,          memory_order_relaxed);
        atomic_store_explicit(&s->vc_pub,        0u,          memory_order_relaxed);
        atomic_store_explicit(&s->vc_all_done,   0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&s->fin_ready_cnt, 0u,          memory_order_relaxed);
        atomic_store_explicit(&s->fin_done_cnt,  0u,          memory_order_relaxed);
        for (uint32_t rb = 0u; rb < s->vc_depth; ++rb) {
            atomic_store_explicit(&s->ring_busy[rb], 0u, memory_order_relaxed);
        }
        for (uint32_t sl = 0u; sl < s->slots; ++sl) {
            atomic_store_explicit(&s->va_slot_allowed_tile[sl], sl, memory_order_relaxed);
        }
        for (uint32_t vsl = 0u; vsl < s->vy_slots; ++vsl) {
            atomic_store_explicit(&s->vy_slot_allowed_tile[vsl], vsl, memory_order_relaxed);
        }
        for (uint32_t t = 0u; t < s->mt; ++t) {
            atomic_store_explicit(&s->tile_packed[t],    0u,   memory_order_relaxed);
            atomic_store_explicit(&s->tile_sub_done[t],  0u,   memory_order_relaxed);
            atomic_store_explicit(&s->tile_fin_state[t], 0xFFu, memory_order_relaxed);
            atomic_store_explicit(&s->tile_fin_done[t],  0u,   memory_order_relaxed);
        }
        for (uint32_t ji = 0u; ji < HF_A1ZB_JOB_RING_SZ; ++ji) {
            atomic_store_explicit(&s->jobs[ji].state,     0xFFFFFFFFu, memory_order_relaxed);
            atomic_store_explicit(&s->jobs[ji].done,      0u,          memory_order_relaxed);
            atomic_store_explicit(&s->jobs[ji].slot_busy, 0u,          memory_order_relaxed);
        }
        hf_a1zb_syncht();

        env->hmx_start(env, hf_a1zb_async_hmx_main, s);
        env->run_hvx(env, hf_a1zb_async_hvx_main, s);
        env->hmx_wait(env);
    } else {

        uint32_t dma_cnt = 0u;
        bool w_loaded = false;
        for (uint32_t w0 = 0u; w0 < s->mt; w0 += s->slots) {
            const uint32_t w1 = HF_A1ZB_MIN(w0 + s->slots, s->mt);
            s->coop_w0 = w0;
            s->coop_w1 = w1;
            env->run_hvx(env, hf_a1zb_coop_pack_wave, s);

            for (uint32_t ch = 0u; ch < s->n_chunks; ++ch) {
                const uint32_t n_ch_base = ch * s->bn_cap;
                const uint32_t bn_ch     = HF_A1ZB_MIN(s->bn_cap, s->nt64 - n_ch_base);
                const uint32_t b_slot    = s->weight_res ? 0u : (ch & 1u);
                if (!s->weight_res || !w_loaded) {
                    hf_a1zb_dma_load_range(s, n_ch_base, bn_ch, b_slot, 0u, &dma_cnt, false);
                    if (s->weight_res) w_loaded = true;
                }
                const uint32_t n_sub = hf_a1zb_udiv32(bn_ch + s->vc_bn - 1u, s->vc_bn);
                for (uint32_t sub_j = 0u; sub_j < n_sub; ++sub_j) {
                    const uint32_t pj0    = sub_j * s->vc_bn;
                    const uint32_t n0     = n_ch_base + pj0;
                    const uint32_t bn_sub = HF_A1ZB_MIN(s->vc_bn, bn_ch - pj0);
                    for (uint32_t t0 = w0; t0 < w1; t0 += s->vc_m) {
                        const uint32_t ntiles = HF_A1ZB_MIN(s->vc_m, w1 - t0);
                        for (uint32_t bi = 0u; bi < s->n_batches; ++bi) {
                            const uint32_t e0 = bi * s->seg_batch;
                            const uint32_t ne = HF_A1ZB_MIN(s->seg_batch, s->nseg - e0);
                            s->coop_b_buf      = b_slot;
                            s->coop_pj0        = pj0;
                            s->coop_n0         = n0;
                            s->coop_bn         = bn_sub;
                            s->coop_t0         = t0;
                            s->coop_ntiles     = ntiles;
                            s->coop_rb         = bi & 1u;
                            s->coop_e0         = e0;
                            s->coop_ne         = ne;
                            s->coop_is_last_bi = (bi + 1u == s->n_batches);
                            if (env->run_hmx) env->run_hmx(env, hf_a1zb_hmx_coop_fn, s);
                            else              hf_a1zb_hmx_coop_fn(s);
                            env->run_hvx(env, hf_a1zb_coop_epi_fn, s);
                        }
                    }
                }
            }
            if (is_postnorm) {
                env->run_hvx(env, hf_a1zb_coop_postnorm_fn, s);
            }
        }
        if (s->topo == HF_A1ZB_TOPO_FFN_92 && s->out_bf16_rot && s->out_row_minmax) {
            for (uint32_t t = 0u; t < s->mt; ++t) hf_a1zb_ffn_finalize_minmax_tile(s, t);
        }
        if (dma_cnt > 0u) hf_a1zb_hw_dma_wait(&dma_cnt);
    }

    if (st) {
        st->rc          = 0;
        st->arch_used   = HF_A1ZB_TARGET_ARCH;
        st->route_taken = op->op_id;
        st->feat_used   = HF_FEAT_V6X_MEGATILE
                        | (s->is_2x ? HF_FEAT_HMX_INT4_2X : HF_FEAT_HMX_INT4_1X)
                        | HF_FEAT_V6X_HMX_HW_BIAS
                        | HF_FEAT_HWDEC_FP4_A1A2A3
                        | (s->use_h32 ? HF_FEAT_HVX_FWHT32_0Q : 0u)
                        | (s->x_is_f32 ? HF_FEAT_V6X_F32_RES : 0u);
        st->ops_done    = 2ULL * (uint64_t)M * (uint64_t)N * (uint64_t)K * (uint64_t)s->nw;
        st->bytes_moved = s->weight_ddr_bytes;
        st->extra[0]    = ((s->slots * 64u) & 0xFFFFu) | (((s->bn_cap * 2u) & 0xFFFFu) << 16);
        st->extra[1]    = (s->weight_passes & 0xFFFFu) | ((s->nseg & 0xFFFFu) << 16);
        st->extra[2]    = (s->full_vc_resident ? 1u : 0u)
                        | (s->use_vy_vtcm ? 2u : 0u)
                        | (s->weight_res ? 4u : 0u)
                        | ((s->vc_m & 0xFu) << 4)
                        | ((s->seg_batch & 0xFFu) << 8);
        st->extra[3]    = (uint32_t)s->vtcm_used;
    }
    return HF_A1ZB_DISPATCH_OK;
}

static inline int hf_hwdec_try_a1_zerobarrier_dispatch(hf_env_t *env, const hf_op_desc_t *op,
                                                       hf_op_stats_t *st) {
    if (!hf_a1zb_can_handle_op(op)) return HF_A1ZB_DISPATCH_PASSTHROUGH;
    return hf_hwdec_run_a1_zerobarrier(env, op, st);
}

#endif
