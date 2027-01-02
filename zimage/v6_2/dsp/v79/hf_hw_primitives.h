#ifndef HF_HW_PRIMITIVES_H
#define HF_HW_PRIMITIVES_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#define HF_MIN(a, b)      ((a) < (b) ? (a) : (b))
#define HF_MAX(a, b)      ((a) > (b) ? (a) : (b))
#define HF_ALIGN_UP(x, a) (((x) + ((a) - 1u)) & ~((a) - 1u))

#define HF_CVT_B0_RETAIN  0x8003u
#define HF_CVT_B1_RETAIN  0x9003u
#define HF_CVT_B2_RETAIN  0xA003u
#define HF_CVT_B3_RETAIN  0xB003u
#define HF_CVT_B3_CLEAR   0xB002u

typedef struct {
    uint8_t       *dst;
    const uint8_t *src;
    size_t         bytes;
} hf_dma_seg_t;

struct hf_env_s;
typedef void (*hf_hvx_fn)(uint32_t ith, uint32_t nth, void *arg);
typedef void (*hf_hmx_fn)(void *arg);

typedef struct hf_env_s {
    uint8_t  *vtcm_base;
    uint32_t  vtcm_size;
    uint32_t  n_hvx;
    uint32_t  n_dma;
    uint32_t  feat_mask;
    void     *opaque;
    void (*run_hvx)(struct hf_env_s *env, hf_hvx_fn fn, void *arg);
    void (*run_hmx)(struct hf_env_s *env, hf_hmx_fn fn, void *arg);
    void (*hmx_start)(struct hf_env_s *env, hf_hmx_fn fn, void *arg);
    void (*hmx_wait)(struct hf_env_s *env);
    void (*dma_start)(struct hf_env_s *env, hf_hvx_fn fn, void *arg);
    void (*dma_wait)(struct hf_env_s *env);
    uint32_t (*dma_copy_1d)(struct hf_env_s *env, uint32_t ith, uint32_t nth,
                            uint8_t *vtcm_dst, const uint8_t *ddr_src, size_t total_bytes,
                            bool use_extra_ring);

    uint32_t (*dma_copy_chain)(struct hf_env_s *env, uint32_t ith, uint32_t nth,
                               const hf_dma_seg_t *segs, uint32_t n_segs,
                               bool use_extra_ring);
} hf_env_t;

static inline uint32_t hf_hmx_safe_chunk(const void *a_p, uint32_t a_tb,
                                         const void *b_p, uint32_t b_tb,
                                         uint32_t rem) {
    uint32_t ch = HF_MIN(rem, 32u);
    uint32_t a_left = 0x100000u - ((uint32_t)(uintptr_t)a_p & 0xFFFFFu);
    uint32_t b_left = 0x100000u - ((uint32_t)(uintptr_t)b_p & 0xFFFFFu);
    uint32_t ca = a_left >> __builtin_ctz(a_tb);
    uint32_t cb = b_left >> __builtin_ctz(b_tb);
    if (ca < ch) ch = ca;
    if (cb < ch) ch = cb;
    return (ch > 0u) ? ch : 1u;
}

static inline uint32_t hf_f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline HVX_Vector hf_vsplat_f32(float f) { return Q6_V_vsplat_R(hf_f32_bits(f)); }

static inline uint16_t hf_f32_to_f16_scalar(float f) {
    uint32_t x = 0u;
    memcpy(&x, &f, 4u);
    const uint32_t sign  = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7FFFFFFFu;
    if (abs_x >= 0x7F800000u) {
        if (abs_x > 0x7F800000u) return (uint16_t)(sign | 0x7E00u | ((abs_x >> 13) & 0x03FFu));
        return (uint16_t)(sign | 0x7C00u);
    }
    if (abs_x >= 0x47800000u) return (uint16_t)(sign | 0x7C00u);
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

#ifdef HF_SIM_BOUNDS_AUDIT
extern int  g_hf_sim_guard_active;
extern void hf_sim_audit_load(uintptr_t lo, uintptr_t hi);
#endif

static inline HVX_Vector hf_load_u(const void *ptr) {
    const uintptr_t addr = (uintptr_t)ptr;
    const HVX_Vector *p = (const HVX_Vector *)(addr & ~(uintptr_t)127);
    const unsigned int rem = (unsigned int)(addr & 127u);
#ifdef HF_SIM_BOUNDS_AUDIT
    if (__builtin_expect(g_hf_sim_guard_active != 0, 0)) {
        hf_sim_audit_load((uintptr_t)p, (rem == 0u) ? ((uintptr_t)p + 128u) : ((uintptr_t)p + 256u));
    }
#endif
    if (rem == 0u) return p[0];
    return Q6_V_valign_VVR(p[1], p[0], rem);
}

static inline bool hf_load_u_in_bounds(const void *ptr, const void *start_ptr, const void *end_ptr) {
    const uintptr_t addr     = (uintptr_t)ptr;
    const uintptr_t lo       = (uintptr_t)start_ptr;
    const uintptr_t hi       = (uintptr_t)end_ptr;
    const uintptr_t base     = addr & ~(uintptr_t)127u;
    const uintptr_t need_end = ((addr & 127u) == 0u) ? (addr + 128u) : (base + 256u);
    return (addr >= lo) && (base >= lo) && (addr < hi) && (need_end <= hi);
}

static inline HVX_Vector hf_load_u_bounded(const void *ptr, size_t want_bytes,
                                           const void *start_ptr, const void *end_ptr) {
    if (hf_load_u_in_bounds(ptr, start_ptr, end_ptr)) return hf_load_u(ptr);
    uint8_t tmp[128] __attribute__((aligned(128)));
    memset(tmp, 0, sizeof(tmp));
    const uintptr_t addr = (uintptr_t)ptr;
    const uintptr_t lo   = (uintptr_t)start_ptr;
    const uintptr_t hi   = (uintptr_t)end_ptr;
    if (addr >= lo && addr < hi) {
        size_t avail = (size_t)(hi - addr);
        if (avail > want_bytes) avail = want_bytes;
        if (avail > 128u) avail = 128u;
        memcpy(tmp, ptr, avail);
    }
    return *(const HVX_Vector *)tmp;
}

static inline void hf_store_u(void *ptr, HVX_Vector v) {
    const uintptr_t addr = (uintptr_t)ptr;
    if ((addr & 127u) == 0u) {
        *(HVX_Vector *)ptr = v;
    } else {
        *(HVX_UVector *)ptr = v;
    }
}

static const int8_t hf_default_nf4_cb[16] = {
    -127, -88, -67, -50, -36, -23, -12, 0,
      10,  21,  31,  43,  56,  71,  92, 127
};

static inline void hf_prep_vlut32_1lvl(uint8_t lut_bytes[128], const int8_t *cb16) {
    memset(lut_bytes, 0, 128u);
    const int8_t *src = cb16 ? cb16 : hf_default_nf4_cb;
    for (uint32_t i = 0; i < 16u; ++i) lut_bytes[2u * i] = (uint8_t)src[i];
}

static inline void hf_prep_vlut32_2lvl_128(uint8_t lut_bytes[128], const int8_t *cb128) {
    memset(lut_bytes, 0, 128u);
    if (!cb128) {

        static const float fg[8] = { 0.10f, 0.16f, 0.24f, 0.34f, 0.46f, 0.61f, 0.79f, 1.00f };
        for (uint32_t l = 0; l < 8u; ++l) {
            for (uint32_t q = 0; q < 16u; ++q) {
                const float fv = fg[l] * (float)hf_default_nf4_cb[q];
                int v = (int)((fv >= 0.0f) ? (fv + 0.5f) : (fv - 0.5f));
                if (v < -127) v = -127;
                if (v > 127) v = 127;
                uint32_t idx = (l << 4) | q;
                uint32_t bank = idx >> 5, pos = idx & 31u;
                lut_bytes[((bank & 1u) << 6) + (pos << 1) + (bank >> 1)] = (uint8_t)(int8_t)v;
            }
        }
        return;
    }
    for (uint32_t idx = 0; idx < 128u; ++idx) {
        uint32_t bank = idx >> 5, pos = idx & 31u;
        lut_bytes[((bank & 1u) << 6) + (pos << 1) + (bank >> 1)] = (uint8_t)cb128[idx];
    }
}

static inline void hf_hw_unpack_vlut4_1lvl(
    uint8_t * __restrict dst_hmx_i8,
    const uint8_t * __restrict src_512b,
    size_t n_tiles,
    HVX_Vector v_lut,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_mask0f = Q6_Vb_vsplat_R(0x0F);
    const size_t total_pvecs = n_tiles * 4u;
    const HVX_Vector * __restrict p_in = (const HVX_Vector *)src_512b;
    HVX_Vector * __restrict w_out = (HVX_Vector *)dst_hmx_i8;
    for (size_t i = ith; i < total_pvecs; i += nth) {
        HVX_Vector vp  = p_in[i];
        HVX_Vector vlo = Q6_V_vand_VV(vp, v_mask0f);
        HVX_Vector vhi = Q6_Vub_vlsr_VubR(vp, 4);
        w_out[2u * i + 0u] = Q6_Vb_vlut32_VbVbI(vlo, v_lut, 0);
        w_out[2u * i + 1u] = Q6_Vb_vlut32_VbVbI(vhi, v_lut, 0);
    }
}

static inline void hf_hw_unpack_vlut4_2lvl(
    uint8_t * __restrict dst_hmx_i8,
    const uint8_t * __restrict src_interleaved,
    size_t n_groups4,
    HVX_Vector v_lut,
    bool two_segs_64,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_mask0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_mask70 = Q6_Vb_vsplat_R(two_segs_64 ? 0x30 : 0x70);
    const HVX_Vector * __restrict p_base = (const HVX_Vector *)src_interleaved;
    HVX_Vector * __restrict w_base = (HVX_Vector *)dst_hmx_i8;

    for (size_t g = ith; g < n_groups4; g += nth) {
        const HVX_Vector * __restrict sg = p_base + g * 17u;
        HVX_Vector * __restrict wg = w_base + g * 32u;

        HVX_Vector v_sf_raw = sg[16];
        HVX_VectorPair p2  = Q6_W_vshuff_VVR(v_sf_raw, v_sf_raw, -1);
        HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        HVX_VectorPair p4b = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p2), -2);
        HVX_Vector v_sf_tile[4] = {
            Q6_V_lo_W(p4a), Q6_V_hi_W(p4a), Q6_V_lo_W(p4b), Q6_V_hi_W(p4b)
        };

        for (uint32_t t = 0; t < 4u; ++t) {
            HVX_Vector vs_both = v_sf_tile[t];

            HVX_Vector v_sf1 = Q6_V_vand_VV(vs_both, v_mask70);
            HVX_Vector v_sf0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs_both, 4), v_mask70);

            const HVX_Vector * __restrict pt = sg + t * 4u;
            HVX_Vector * __restrict wt = wg + t * 8u;

            for (uint32_t p = 0; p < 4u; ++p) {
                HVX_Vector vs  = (p < 2u) ? v_sf0 : v_sf1;
                HVX_Vector vp  = pt[p];
                HVX_Vector vlo = Q6_V_vor_VV(Q6_V_vand_VV(vp, v_mask0f), vs);
                HVX_Vector vhi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vp, 4),    vs);

                HVX_Vector w0 = Q6_Vb_vlut32_VbVbI(vlo, v_lut, 0);
                w0            = Q6_Vb_vlut32or_VbVbVbI(w0, vlo, v_lut, 1);
                HVX_Vector w1 = Q6_Vb_vlut32_VbVbI(vhi, v_lut, 0);
                w1            = Q6_Vb_vlut32or_VbVbVbI(w1, vhi, v_lut, 1);
                if (!two_segs_64) {
                    w0 = Q6_Vb_vlut32or_VbVbVbI(w0, vlo, v_lut, 2);
                    w0 = Q6_Vb_vlut32or_VbVbVbI(w0, vlo, v_lut, 3);
                    w1 = Q6_Vb_vlut32or_VbVbVbI(w1, vhi, v_lut, 2);
                    w1 = Q6_Vb_vlut32or_VbVbVbI(w1, vhi, v_lut, 3);
                }
                wt[2u * p + 0u] = w0;
                wt[2u * p + 1u] = w1;
            }
        }
    }
}

#define HF_FWHT_QUAD_STAGE(v0, v1, v2, v3, s_bytes) do {                            \
    HVX_VectorPair _e0 = Q6_W_vdeal_VVR((v1), (v0), -(s_bytes));                    \
    HVX_VectorPair _e1 = Q6_W_vdeal_VVR((v3), (v2), -(s_bytes));                    \
    HVX_Vector _s0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0));            \
    HVX_Vector _d0 = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(_e0), Q6_V_hi_W(_e0));            \
    HVX_Vector _s1 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(_e1), Q6_V_hi_W(_e1));            \
    HVX_Vector _d1 = Q6_Vsf_vsub_VsfVsf(Q6_V_lo_W(_e1), Q6_V_hi_W(_e1));            \
    HVX_VectorPair _o0 = Q6_W_vshuff_VVR(_d0, _s0, -(s_bytes));                     \
    HVX_VectorPair _o1 = Q6_W_vshuff_VVR(_d1, _s1, -(s_bytes));                     \
    (v0) = Q6_V_lo_W(_o0); (v1) = Q6_V_hi_W(_o0);                                   \
    (v2) = Q6_V_lo_W(_o1); (v3) = Q6_V_hi_W(_o1);                                   \
} while (0)

static inline void hf_hw_fwht32_quad(HVX_Vector *v0, HVX_Vector *v1, HVX_Vector *v2, HVX_Vector *v3) {
    HVX_Vector a0 = *v0, a1 = *v1, a2 = *v2, a3 = *v3;
    HF_FWHT_QUAD_STAGE(a0, a1, a2, a3, 4);
    HF_FWHT_QUAD_STAGE(a0, a1, a2, a3, 8);
    HF_FWHT_QUAD_STAGE(a0, a1, a2, a3, 16);
    HF_FWHT_QUAD_STAGE(a0, a1, a2, a3, 32);
    HF_FWHT_QUAD_STAGE(a0, a1, a2, a3, 64);
    *v0 = a0; *v1 = a1; *v2 = a2; *v3 = a3;
}

static inline HVX_Vector hf_f32pair_to_hmx_f16(HVX_Vector v_even, HVX_Vector v_odd) {
#if (__HVX_ARCH__ >= 81)
    HVX_Vector q0 = Q6_Vqf32_equals_Vsf(v_even);
    HVX_Vector q1 = Q6_Vqf32_equals_Vsf(v_odd);
#else
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v_even, zero);
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v_odd, zero);
#endif
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
}

static inline HVX_VectorPair hf_hmx_f16_to_f32pair(HVX_Vector v_tile) {
    return Q6_Wsf_vmpy_VhfVhf(v_tile, Q6_Vh_vsplat_R(0x3C00));
}

static inline HVX_VectorPair hf_seq_f16_to_f32pair(HVX_Vector v_seq) {
    return Q6_Wsf_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v_seq), Q6_Vh_vsplat_R(0x3C00));
}

static inline HVX_Vector hf_f32pair_to_seq_f16(HVX_Vector v0, HVX_Vector v1) {
    return Q6_Vh_vdeal_Vh(hf_f32pair_to_hmx_f16(v0, v1));
}

static inline HVX_Vector hf_f32pair_to_seq_bf16_rne(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector v_one  = Q6_V_vsplat_R(1);
    const HVX_Vector v_7fff = Q6_V_vsplat_R(0x7FFF);
    HVX_Vector b0 = Q6_Vw_vadd_VwVw(v_7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v0, 16), v_one));
    HVX_Vector b1 = Q6_Vw_vadd_VwVw(v_7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v1, 16), v_one));
    HVX_Vector r0 = Q6_Vw_vadd_VwVw(v0, b0);
    HVX_Vector r1 = Q6_Vw_vadd_VwVw(v1, b1);
    return Q6_Vh_vpacko_VwVw(r1, r0);
}

static inline HVX_VectorPair hf_seq_bf16_to_f32pair(HVX_Vector v_bf16) {
    return Q6_W_vshuff_VVR(v_bf16, Q6_V_vzero(), -2);
}

static inline float hf_pow2_scale_ge1(float amax, float target_max) {
    if (amax <= target_max) return 1.0f;
    float s = 1.0f;
    while (amax > target_max * s && s < 1e20f) s *= 2.0f;
    return s;
}

static inline float hf_hvx_hsum_f32(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    uint32_t u = (uint32_t)Q6_R_vextract_VR(v, 0);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline void hf_l2fetch_1d(const void *p, uint32_t bytes) {
    if (!bytes) return;
    const uint32_t w = (bytes > 65535u) ? 65535u : bytes;
    const uint64_t ctl = ((uint64_t)w << 32) | ((uint64_t)w << 16) | 1ULL;
    asm volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctl));
}

static inline void hf_l2fetch_2d(const void *p, uint32_t width, uint32_t stride, uint32_t height) {
    if (!width || !height) return;
    const uint32_t w = (width > 65535u) ? 65535u : width;
    const uint32_t s = (stride > 65535u) ? 65535u : stride;
    const uint32_t h = (height > 255u) ? 255u : height;
    const uint64_t ctl = ((uint64_t)s << 32) | ((uint64_t)w << 16) | (uint64_t)h;
    asm volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctl));
}

static inline HVX_VectorPair hf_fp8_even_to_f32pair(HVX_Vector v_f8) {
    const HVX_Vector v_bmask = Q6_Vh_vsplat_R(0x00FF);
    const HVX_Vector v_nan   = Q6_Vh_vsplat_R(0x0080);
    const HVX_Vector v_z     = Q6_V_vzero();
    HVX_Vector b = Q6_V_vand_VV(v_f8, v_bmask);
    b = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(b, v_nan), v_z, b);
    HVX_Vector sg = Q6_Vh_vasl_VhR(Q6_V_vand_VV(b, v_nan), 8);
    HVX_Vector mg = Q6_Vh_vasl_VhR(Q6_V_vand_VV(b, Q6_Vh_vsplat_R(0x007F)), 7);
    HVX_Vector v_hf_scaled = Q6_V_vor_VV(sg, mg);

    return Q6_Wsf_vmpy_VhfVhf(v_hf_scaled, Q6_Vh_vsplat_R(0x5C00));
}

static inline HVX_Vector hf_f16_to_fp8_even(HVX_Vector v_hf) {
#if (__HVX_ARCH__ >= 81)
    HVX_Vector f8 = Q6_V_equals_Vqf16(Q6_Vqf16_equals_Vhf(v_hf));
    const HVX_Vector v_bmask = Q6_Vh_vsplat_R(0x00FF);
    const HVX_Vector v_nan   = Q6_Vh_vsplat_R(0x0080);
    f8 = Q6_V_vand_VV(f8, v_bmask);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(f8, v_nan), Q6_V_vzero(), f8);
#else
    const HVX_Vector sm = Q6_Vh_vsplat_R(0x8000), am = Q6_Vh_vsplat_R(0x7FFF), mx = Q6_Vh_vsplat_R(0x007F), z = Q6_V_vzero();
    HVX_Vector sg = Q6_Vuh_vlsr_VuhR(Q6_V_vand_VV(v_hf, sm), 8);
    HVX_Vector ab = Q6_V_vand_VV(v_hf, am);
    HVX_Vector nm = Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(ab, Q6_Vh_vsplat_R(0x2000)), Q6_Vh_vsplat_R(0x0040)), 7);
    HVX_VectorPred q_nm  = Q6_Q_vcmp_gt_VuhVuh(ab, Q6_Vh_vsplat_R(0x23FF));
    HVX_VectorPred q_sub = Q6_Q_vcmp_gt_VuhVuh(ab, Q6_Vh_vsplat_R(0x1400));
    HVX_VectorPred q_sat = Q6_Q_vcmp_gt_VuhVuh(ab, Q6_Vh_vsplat_R(0x5F7F));
    HVX_VectorPred q_e8  = Q6_Q_vcmp_gt_VuhVuh(ab, Q6_Vh_vsplat_R(0x1FFF));
    HVX_VectorPred q_e7  = Q6_Q_vcmp_gt_VuhVuh(ab, Q6_Vh_vsplat_R(0x1BFF));
    HVX_VectorPred q_e6  = Q6_Q_vcmp_gt_VuhVuh(ab, Q6_Vh_vsplat_R(0x17FF));
    HVX_Vector m10 = Q6_V_vand_VV(ab, Q6_Vh_vsplat_R(0x03FF));
    HVX_Vector s8 = Q6_Vh_vadd_VhVh(Q6_Vh_vsplat_R(4), Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(m10, Q6_Vh_vsplat_R(0x80)),  8));
    HVX_Vector s7 = Q6_Vh_vadd_VhVh(Q6_Vh_vsplat_R(2), Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(m10, Q6_Vh_vsplat_R(0x100)), 9));
    HVX_Vector s6 = Q6_Vh_vadd_VhVh(Q6_Vh_vsplat_R(1), Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(m10, Q6_Vh_vsplat_R(0x200)), 10));
    HVX_Vector sub = Q6_V_vmux_QVV(q_e8, s8, Q6_V_vmux_QVV(q_e7, s7, Q6_V_vmux_QVV(q_e6, s6, Q6_Vh_vsplat_R(1))));
    HVX_Vector mag = Q6_V_vmux_QVV(q_sat, mx, Q6_V_vmux_QVV(q_nm, nm, Q6_V_vmux_QVV(q_sub, sub, z)));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuhVuh(mag, z), Q6_V_vor_VV(sg, mag), z);
#endif
}

static inline HVX_Vector hf_hvx_rcp_pos_f32(HVX_Vector x) {
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF127EAu), x);
    const HVX_Vector v2 = hf_vsplat_f32(2.0f);
    y = Q6_Vsf_vmpy_VsfVsf(y, Q6_Vsf_vsub_VsfVsf(v2, Q6_Vsf_vmpy_VsfVsf(x, y)));
    y = Q6_Vsf_vmpy_VsfVsf(y, Q6_Vsf_vsub_VsfVsf(v2, Q6_Vsf_vmpy_VsfVsf(x, y)));
    y = Q6_Vsf_vmpy_VsfVsf(y, Q6_Vsf_vsub_VsfVsf(v2, Q6_Vsf_vmpy_VsfVsf(x, y)));
    return y;
}

static inline float hf_rcp_pos_f32_exact(float x) {
    uint32_t u;
    memcpy(&u, &x, 4u);
    uint32_t yu = 0x7EF127EAu - u;
    float y;
    memcpy(&y, &yu, 4u);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

static inline HVX_Vector hf_hvx_exp_f32(HVX_Vector x) {
    const HVX_Vector v_lo    = hf_vsplat_f32(-40.0f);
    const HVX_Vector v_hi    = hf_vsplat_f32(40.0f);
    const HVX_Vector v_log2e = hf_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_ln2   = hf_vsplat_f32(0.6931471805599453f);
    const HVX_Vector v_half  = hf_vsplat_f32(0.5f);
    const HVX_Vector v_sign  = Q6_V_vsplat_R(0x80000000u);
    const HVX_Vector v_127   = Q6_V_vsplat_R(127);

    x = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, x));
    HVX_Vector z = Q6_Vsf_vmpy_VsfVsf(x, v_log2e);

    HVX_Vector z_rnd = Q6_Vsf_vadd_VsfVsf(z, Q6_V_vor_VV(Q6_V_vand_VV(z, v_sign), v_half));
    HVX_Vector ni    = Q6_Vw_equals_Vsf(z_rnd);
    HVX_Vector nf    = Q6_Vsf_equals_Vw(ni);
    HVX_Vector r     = Q6_Vsf_vsub_VsfVsf(x, Q6_Vsf_vmpy_VsfVsf(nf, v_ln2));

    HVX_Vector p = hf_vsplat_f32(0.0083333333f);
    p = Q6_Vsf_vadd_VsfVsf(hf_vsplat_f32(0.0416666667f), Q6_Vsf_vmpy_VsfVsf(p, r));
    p = Q6_Vsf_vadd_VsfVsf(hf_vsplat_f32(0.1666666667f), Q6_Vsf_vmpy_VsfVsf(p, r));
    p = Q6_Vsf_vadd_VsfVsf(v_half,                      Q6_Vsf_vmpy_VsfVsf(p, r));
    p = Q6_Vsf_vadd_VsfVsf(hf_vsplat_f32(1.0f),         Q6_Vsf_vmpy_VsfVsf(p, r));
    p = Q6_Vsf_vadd_VsfVsf(hf_vsplat_f32(1.0f),         Q6_Vsf_vmpy_VsfVsf(p, r));

    HVX_Vector pow2n = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ni, v_127), 23);
    return Q6_Vsf_vmpy_VsfVsf(p, pow2n);
}

static inline HVX_Vector hf_hvx_silu_f32(HVX_Vector x) {
    const HVX_Vector v_sign = Q6_V_vsplat_R(0x80000000u);
    const HVX_Vector v_one  = hf_vsplat_f32(1.0f);
    HVX_Vector neg_x = Q6_V_vxor_VV(x, v_sign);
    HVX_Vector denom = Q6_Vsf_vadd_VsfVsf(v_one, hf_hvx_exp_f32(neg_x));
    return Q6_Vsf_vmpy_VsfVsf(x, hf_hvx_rcp_pos_f32(denom));
}

static inline void hf_hvx_silu_f32_x4(HVX_Vector *px0, HVX_Vector *px1, HVX_Vector *px2, HVX_Vector *px3) {
    const HVX_Vector v_sign  = Q6_V_vsplat_R(0x80000000u);
    const HVX_Vector v_lo    = hf_vsplat_f32(-40.0f);
    const HVX_Vector v_hi    = hf_vsplat_f32(40.0f);
    const HVX_Vector v_log2e = hf_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_ln2   = hf_vsplat_f32(0.6931471805599453f);
    const HVX_Vector v_half  = hf_vsplat_f32(0.5f);
    const HVX_Vector v_one   = hf_vsplat_f32(1.0f);
    const HVX_Vector v_two   = hf_vsplat_f32(2.0f);
    const HVX_Vector v_127   = Q6_V_vsplat_R(127);
    const HVX_Vector v_rcpm  = Q6_V_vsplat_R(0x7EF127EAu);
    const HVX_Vector c5      = hf_vsplat_f32(0.0083333333f);
    const HVX_Vector c4      = hf_vsplat_f32(0.0416666667f);
    const HVX_Vector c3      = hf_vsplat_f32(0.1666666667f);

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

    p0 = Q6_Vsf_vadd_VsfVsf(c3,     Q6_Vsf_vmpy_VsfVsf(p0, r0));
    p1 = Q6_Vsf_vadd_VsfVsf(c3,     Q6_Vsf_vmpy_VsfVsf(p1, r1));
    p2 = Q6_Vsf_vadd_VsfVsf(c3,     Q6_Vsf_vmpy_VsfVsf(p2, r2));
    p3 = Q6_Vsf_vadd_VsfVsf(c3,     Q6_Vsf_vmpy_VsfVsf(p3, r3));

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
    for (int it = 0; it < 3; ++it) {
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

static inline void hf_hvx_silu_f32_x4_fast16(HVX_Vector *px0, HVX_Vector *px1, HVX_Vector *px2, HVX_Vector *px3) {
    const HVX_Vector v_sign  = Q6_V_vsplat_R(0x80000000u);
    const HVX_Vector v_lo    = hf_vsplat_f32(-40.0f);
    const HVX_Vector v_hi    = hf_vsplat_f32(40.0f);
    const HVX_Vector v_log2e = hf_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_ln2   = hf_vsplat_f32(0.6931471805599453f);
    const HVX_Vector v_half  = hf_vsplat_f32(0.5f);
    const HVX_Vector v_one   = hf_vsplat_f32(1.0f);
    const HVX_Vector v_two   = hf_vsplat_f32(2.0f);
    const HVX_Vector v_127   = Q6_V_vsplat_R(127);
    const HVX_Vector v_rcpm  = Q6_V_vsplat_R(0x7EF127EAu);
    const HVX_Vector c4      = hf_vsplat_f32(0.0416666667f);
    const HVX_Vector c3      = hf_vsplat_f32(0.1666666667f);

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

    HVX_Vector p0 = Q6_Vsf_vadd_VsfVsf(c3, Q6_Vsf_vmpy_VsfVsf(c4, r0));
    HVX_Vector p1 = Q6_Vsf_vadd_VsfVsf(c3, Q6_Vsf_vmpy_VsfVsf(c4, r1));
    HVX_Vector p2 = Q6_Vsf_vadd_VsfVsf(c3, Q6_Vsf_vmpy_VsfVsf(c4, r2));
    HVX_Vector p3 = Q6_Vsf_vadd_VsfVsf(c3, Q6_Vsf_vmpy_VsfVsf(c4, r3));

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

static inline void hf_hvx_two_sqr_acc(HVX_Vector v, HVX_Vector *s, HVX_Vector *c) {
    const HVX_Vector v_split = hf_vsplat_f32(4097.0f);
    HVX_Vector sp  = Q6_Vsf_vmpy_VsfVsf(v, v_split);
    HVX_Vector vhi = Q6_Vsf_vsub_VsfVsf(sp, Q6_Vsf_vsub_VsfVsf(sp, v));
    HVX_Vector vlo = Q6_Vsf_vsub_VsfVsf(v, vhi);
    HVX_Vector p   = Q6_Vsf_vmpy_VsfVsf(v, v);
    HVX_Vector vhl = Q6_Vsf_vmpy_VsfVsf(vhi, vlo);
    HVX_Vector pe  = Q6_Vsf_vadd_VsfVsf(
        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vhi, vhi), p), Q6_Vsf_vadd_VsfVsf(vhl, vhl)),
        Q6_Vsf_vmpy_VsfVsf(vlo, vlo));

    HVX_Vector t  = Q6_Vsf_vadd_VsfVsf(*s, p);
    HVX_Vector bp = Q6_Vsf_vsub_VsfVsf(t, *s);
    HVX_Vector se = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vsub_VsfVsf(*s, Q6_Vsf_vsub_VsfVsf(t, bp)),
                                       Q6_Vsf_vsub_VsfVsf(p, bp));
    *s = t;
    *c = Q6_Vsf_vadd_VsfVsf(*c, Q6_Vsf_vadd_VsfVsf(se, pe));
}

static inline void hf_hvx_twosum_vv(HVX_Vector a, HVX_Vector b, HVX_Vector *s, HVX_Vector *e) {
    HVX_Vector t  = Q6_Vsf_vadd_VsfVsf(a, b);
    HVX_Vector bp = Q6_Vsf_vsub_VsfVsf(t, a);
    *e = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vsub_VsfVsf(a, Q6_Vsf_vsub_VsfVsf(t, bp)),
                            Q6_Vsf_vsub_VsfVsf(b, bp));
    *s = t;
}

static inline void hf_hvx_twosum_acc(HVX_Vector x, HVX_Vector *s, HVX_Vector *c) {
    HVX_Vector t  = Q6_Vsf_vadd_VsfVsf(*s, x);
    HVX_Vector bp = Q6_Vsf_vsub_VsfVsf(t, *s);
    HVX_Vector e  = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vsub_VsfVsf(*s, Q6_Vsf_vsub_VsfVsf(t, bp)),
                                       Q6_Vsf_vsub_VsfVsf(x, bp));
    *s = t;
    *c = Q6_Vsf_vadd_VsfVsf(*c, e);
}

static inline float hf_hvx_hsum_dd_f32(HVX_Vector s, HVX_Vector c) {
    HVX_Vector e;
    hf_hvx_twosum_vv(s, Q6_V_vror_VR(s, 64), &s, &e);
    c = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c, Q6_V_vror_VR(c, 64)), e);
    hf_hvx_twosum_vv(s, Q6_V_vror_VR(s, 32), &s, &e);
    c = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c, Q6_V_vror_VR(c, 32)), e);
    hf_hvx_twosum_vv(s, Q6_V_vror_VR(s, 16), &s, &e);
    c = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c, Q6_V_vror_VR(c, 16)), e);
    hf_hvx_twosum_vv(s, Q6_V_vror_VR(s,  8), &s, &e);
    c = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c, Q6_V_vror_VR(c,  8)), e);
    hf_hvx_twosum_vv(s, Q6_V_vror_VR(s,  4), &s, &e);
    c = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c, Q6_V_vror_VR(c,  4)), e);
    HVX_Vector tot = Q6_Vsf_vadd_VsfVsf(s, c);
    uint32_t u = (uint32_t)Q6_R_vextract_VR(tot, 0);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float hf_hvx_hsum_dd_mean_f32(HVX_Vector s, HVX_Vector c, uint32_t denom) {
    HVX_Vector e;
    hf_hvx_twosum_vv(s, Q6_V_vror_VR(s, 64), &s, &e);
    c = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c, Q6_V_vror_VR(c, 64)), e);
    hf_hvx_twosum_vv(s, Q6_V_vror_VR(s, 32), &s, &e);
    c = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c, Q6_V_vror_VR(c, 32)), e);
    hf_hvx_twosum_vv(s, Q6_V_vror_VR(s, 16), &s, &e);
    c = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c, Q6_V_vror_VR(c, 16)), e);
    hf_hvx_twosum_vv(s, Q6_V_vror_VR(s,  8), &s, &e);
    c = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c, Q6_V_vror_VR(c,  8)), e);
    hf_hvx_twosum_vv(s, Q6_V_vror_VR(s,  4), &s, &e);
    c = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c, Q6_V_vror_VR(c,  4)), e);
    uint32_t us = (uint32_t)Q6_R_vextract_VR(s, 0);
    uint32_t uc = (uint32_t)Q6_R_vextract_VR(c, 0);
    float sf, cf;
    memcpy(&sf, &us, 4);
    memcpy(&cf, &uc, 4);
    return (float)(((double)sf + (double)cf) / (double)denom);
}

static inline float hf_hvx_hsum_dd2_mean_f32(
    HVX_Vector s0, HVX_Vector c0, HVX_Vector s1, HVX_Vector c1, uint32_t denom
) {
    HVX_Vector st, et;
    hf_hvx_twosum_vv(s0, s1, &st, &et);
    HVX_Vector ct = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c0, c1), et);
    return hf_hvx_hsum_dd_mean_f32(st, ct, denom);
}

static inline float hf_hvx_hsum_dd4_f32(
    HVX_Vector s0, HVX_Vector c0, HVX_Vector s1, HVX_Vector c1,
    HVX_Vector s2, HVX_Vector c2, HVX_Vector s3, HVX_Vector c3
) {
    HVX_Vector sa, ea, sb, eb, st, et;
    hf_hvx_twosum_vv(s0, s1, &sa, &ea);
    HVX_Vector ca = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c0, c1), ea);
    hf_hvx_twosum_vv(s2, s3, &sb, &eb);
    HVX_Vector cb = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(c2, c3), eb);
    hf_hvx_twosum_vv(sa, sb, &st, &et);
    HVX_Vector ct = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(ca, cb), et);
    return hf_hvx_hsum_dd_f32(st, ct);
}

static inline float hf_hvx_hmax_f32(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    uint32_t u = (uint32_t)Q6_R_vextract_VR(v, 0);
    float f; memcpy(&f, &u, 4); return f;
}

static inline float hf_hvx_hmin_f32(HVX_Vector v) {
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vmin_VsfVsf(v, Q6_V_vror_VR(v, 4));
    uint32_t u = (uint32_t)Q6_R_vextract_VR(v, 0);
    float f; memcpy(&f, &u, 4); return f;
}

static inline HVX_Vector hf_quant_4vec_to_u8(
    HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
    HVX_Vector v_invs, HVX_Vector v_zpp
) {
    const HVX_Vector vz = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, v_invs), v_zpp)));
    HVX_Vector q1 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, v_invs), v_zpp)));
    HVX_Vector q2 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, v_invs), v_zpp)));
    HVX_Vector q3 = Q6_Vw_equals_Vsf(Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x3, v_invs), v_zpp)));
    return Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q3, q2), Q6_Vh_vpack_VwVw_sat(q1, q0));
}

static inline void hf_hmx_init_scale_f16_uniform(uint8_t *scl_256b, uint16_t f16_val) {
    volatile uint32_t *p = (volatile uint32_t *)scl_256b;
    for (uint32_t i = 0; i < 32u; ++i) { p[i] = (uint32_t)f16_val; p[32u + i] = 0u; }
}

static inline void hf_hmx_init_scale_f16_percol(uint8_t *scl_256b, const float *col_s, uint32_t n_valid, float mul) {
    volatile uint32_t *p = (volatile uint32_t *)scl_256b;
    for (uint32_t i = 0; i < 32u; ++i) {
        float v = (i < n_valid) ? (col_s[i] * mul) : 0.0f;
        if (v > 65504.0f) v = 65504.0f;
        if (v < -65504.0f) v = -65504.0f;
        p[i] = (uint32_t)hf_f32_to_f16_scalar(v);
        p[32u + i] = 0u;
    }
}

static inline void hf_hmx_init_scale_int_zb(uint8_t *scl_256b, uint32_t sh) {
    volatile uint32_t *p = (volatile uint32_t *)scl_256b;
    const uint32_t w = (sh << 10);
    for (uint32_t i = 0; i < 32u; ++i) { p[i] = w; p[32u + i] = 0u; }
}

static inline void hf_hmx_setup_4bank_int(
    const uint8_t *s0, const uint8_t *s1, const uint8_t *s2, const uint8_t *s3
) {
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s0 | 0u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s1 | 1u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s2 | 2u) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"((uintptr_t)s3 | 3u) : "memory");
    asm volatile("mxclracc\n" ::: "memory");
}

static inline void hf_hmx_drain_4bank_int(uint8_t *o0, uint8_t *o1, uint8_t *o2, uint8_t *o3) {
    const uint32_t r0 = HF_CVT_B0_RETAIN, r1 = HF_CVT_B1_RETAIN, r2 = HF_CVT_B2_RETAIN, r3 = HF_CVT_B3_CLEAR, z = 0u;
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r0) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o0), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r1) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o1), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r2) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o2), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(r3) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o3), "r"(z) : "memory");
}

static inline void hf_hmx_drain_4bank_int_2x(uint8_t *c_sc0, uint8_t *c_sc1) {
    const uint32_t r0 = HF_CVT_B0_RETAIN, r1 = HF_CVT_B1_RETAIN, r2 = HF_CVT_B2_RETAIN;
    const uint32_t r3_ret = HF_CVT_B3_RETAIN, r3_clr = HF_CVT_B3_CLEAR, z = 0u;
    asm volatile("cvt.ub = acc(%0):sc0\n" :: "r"(r0) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(c_sc0 + 0u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0):sc0\n" :: "r"(r1) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(c_sc0 + 2048u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0):sc0\n" :: "r"(r2) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(c_sc0 + 4096u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0):sc0\n" :: "r"(r3_ret) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(c_sc0 + 6144u), "r"(z) : "memory");

    asm volatile("cvt.ub = acc(%0):sc1\n" :: "r"(r0) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(c_sc1 + 0u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0):sc1\n" :: "r"(r1) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(c_sc1 + 2048u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0):sc1\n" :: "r"(r2) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(c_sc1 + 4096u), "r"(z) : "memory");
    asm volatile("cvt.ub = acc(%0):sc1\n" :: "r"(r3_clr) : "memory");
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(c_sc1 + 6144u), "r"(z) : "memory");
}

static inline void hf_hvx_unpack_4bank_rg(
    HVX_Vector vb3, HVX_Vector vb2, HVX_Vector vb1, HVX_Vector vb0,
    HVX_Vector *r0, HVX_Vector *r1, HVX_Vector *r2, HVX_Vector *r3
) {
    HVX_VectorPair pl = Q6_W_vshuff_VVR(vb1, vb0, -1);
    HVX_VectorPair ph = Q6_W_vshuff_VVR(vb3, vb2, -1);
    HVX_VectorPair w01 = Q6_W_vshuff_VVR(Q6_V_lo_W(ph), Q6_V_lo_W(pl), -2);
    HVX_VectorPair w23 = Q6_W_vshuff_VVR(Q6_V_hi_W(ph), Q6_V_hi_W(pl), -2);
    HVX_VectorPair d01 = Q6_W_vdeal_VVR(Q6_V_hi_W(w01), Q6_V_lo_W(w01), -4);
    HVX_VectorPair d23 = Q6_W_vdeal_VVR(Q6_V_hi_W(w23), Q6_V_lo_W(w23), -4);
    HVX_VectorPair r02 = Q6_W_vdeal_VVR(Q6_V_lo_W(d23), Q6_V_lo_W(d01), -4);
    HVX_VectorPair r13 = Q6_W_vdeal_VVR(Q6_V_hi_W(d23), Q6_V_hi_W(d01), -4);
    *r0 = Q6_V_lo_W(r02); *r1 = Q6_V_lo_W(r13);
    *r2 = Q6_V_hi_W(r02); *r3 = Q6_V_hi_W(r13);
}

static inline void hf_hvx_pack_4rows_u8_k128(
    uint8_t *dst_4tiles, uint32_t rg,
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
}

static inline void hf_hvx_pack_4rows_u8_cm_k128(
    uint8_t *dst_4tiles, uint32_t rg,
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3
) {
    HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -32);
    HVX_VectorPair p23 = Q6_W_vshuff_VVR(v3, v2, -32);
    HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -64);
    HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -64);
    const size_t off = (size_t)rg * 128u;
    *(HVX_Vector *)(dst_4tiles + 0u * 2048u + off) = Q6_V_lo_W(q01);
    *(HVX_Vector *)(dst_4tiles + 1u * 2048u + off) = Q6_V_hi_W(q01);
    *(HVX_Vector *)(dst_4tiles + 2u * 2048u + off) = Q6_V_lo_W(q23);
    *(HVX_Vector *)(dst_4tiles + 3u * 2048u + off) = Q6_V_hi_W(q23);
}

#endif
