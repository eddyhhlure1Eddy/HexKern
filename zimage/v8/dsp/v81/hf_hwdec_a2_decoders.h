#ifndef HF_HWDEC_A2_DECODERS_H
#define HF_HWDEC_A2_DECODERS_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#include "hf_nf4_2l_tensor_format.h"
#include "hex_unpack_core.h"

static inline __attribute__((always_inline)) void hf_hwdec_tile_nf4_ld(
    HVX_Vector *wo, const HVX_Vector *pn, HVX_Vector v_m0f, HVX_Vector v_lut
) {
    const HVX_Vector p0 = pn[0], p1 = pn[1], p2 = pn[2], p3 = pn[3];
    asm volatile("" ::: "memory");
    wo[0] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(p0, v_m0f), v_lut, 0);
    wo[1] = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(p0, 4), v_lut, 0);
    wo[2] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(p1, v_m0f), v_lut, 0);
    wo[3] = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(p1, 4), v_lut, 0);
    wo[4] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(p2, v_m0f), v_lut, 0);
    wo[5] = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(p2, 4), v_lut, 0);
    wo[6] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(p3, v_m0f), v_lut, 0);
    wo[7] = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(p3, 4), v_lut, 0);
}

static inline __attribute__((always_inline)) void hf_hwdec_vlut128_pair(
    HVX_Vector *wo, HVX_Vector vp, HVX_Vector sf, HVX_Vector v_m0f, HVX_Vector v_lut
) {
    const HVX_Vector i0 = Q6_V_vor_VV(Q6_V_vand_VV(vp, v_m0f), sf);
    const HVX_Vector i1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(vp, 4), sf);
    HVX_Vector w0 = Q6_Vb_vlut32_VbVbI(i0, v_lut, 0);
    HVX_Vector w1 = Q6_Vb_vlut32_VbVbI(i1, v_lut, 0);
    w0 = Q6_Vb_vlut32or_VbVbVbI(w0, i0, v_lut, 1);
    w1 = Q6_Vb_vlut32or_VbVbVbI(w1, i1, v_lut, 1);
    w0 = Q6_Vb_vlut32or_VbVbVbI(w0, i0, v_lut, 2);
    w1 = Q6_Vb_vlut32or_VbVbVbI(w1, i1, v_lut, 2);
    wo[0] = Q6_Vb_vlut32or_VbVbVbI(w0, i0, v_lut, 3);
    wo[1] = Q6_Vb_vlut32or_VbVbVbI(w1, i1, v_lut, 3);
}

static inline __attribute__((always_inline)) void hf_hwdec_tile_vlut128_ld(
    HVX_Vector *wo, const HVX_Vector *pn,
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    HVX_Vector v_m0f, HVX_Vector v_lut
) {
    const HVX_Vector p0 = pn[0], p1 = pn[1], p2 = pn[2], p3 = pn[3];
    asm volatile("" ::: "memory");
    hf_hwdec_vlut128_pair(wo + 0u, p0, s0, v_m0f, v_lut);
    hf_hwdec_vlut128_pair(wo + 2u, p1, s1, v_m0f, v_lut);
    hf_hwdec_vlut128_pair(wo + 4u, p2, s2, v_m0f, v_lut);
    hf_hwdec_vlut128_pair(wo + 6u, p3, s3, v_m0f, v_lut);
}

static inline __attribute__((always_inline)) void hf_hwdec_tile_mulscale_ld(
    HVX_Vector *wo, const HVX_Vector *pn,
    HVX_Vector u0, HVX_Vector u1, HVX_Vector u2, HVX_Vector u3,
    HVX_Vector v_m0f, HVX_Vector v_lut16
) {
    const HVX_Vector vp0 = pn[0], vp1 = pn[1], vp2 = pn[2], vp3 = pn[3];
    asm volatile("" ::: "memory");
    const HVX_Vector b0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp0, v_m0f), v_lut16, 0);
    const HVX_Vector b1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp0, 4), v_lut16, 0);
    const HVX_Vector b2 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp1, v_m0f), v_lut16, 0);
    const HVX_Vector b3 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp1, 4), v_lut16, 0);
    const HVX_VectorPair q0 = Q6_Wh_vmpy_VubVb(u0, b0);
    const HVX_Vector b4 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp2, v_m0f), v_lut16, 0);
    const HVX_VectorPair q1 = Q6_Wh_vmpy_VubVb(u0, b1);
    const HVX_Vector b5 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp2, 4), v_lut16, 0);
    const HVX_VectorPair q2 = Q6_Wh_vmpy_VubVb(u1, b2);
    const HVX_Vector b6 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp3, v_m0f), v_lut16, 0);
    const HVX_VectorPair q3 = Q6_Wh_vmpy_VubVb(u1, b3);
    const HVX_Vector b7 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp3, 4), v_lut16, 0);
    wo[0] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(q0), Q6_V_lo_W(q0));
    const HVX_VectorPair q4 = Q6_Wh_vmpy_VubVb(u2, b4);
    wo[1] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(q1), Q6_V_lo_W(q1));
    const HVX_VectorPair q5 = Q6_Wh_vmpy_VubVb(u2, b5);
    wo[2] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(q2), Q6_V_lo_W(q2));
    const HVX_VectorPair q6 = Q6_Wh_vmpy_VubVb(u3, b6);
    wo[3] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(q3), Q6_V_lo_W(q3));
    const HVX_VectorPair q7 = Q6_Wh_vmpy_VubVb(u3, b7);
    wo[4] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(q4), Q6_V_lo_W(q4));
    wo[5] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(q5), Q6_V_lo_W(q5));
    wo[6] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(q6), Q6_V_lo_W(q6));
    wo[7] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(q7), Q6_V_lo_W(q7));
}

static inline HVX_Vector hf_hwdec_ld_u(const uint8_t *p, uint32_t nbytes) {
    const uintptr_t a = (uintptr_t)p;
    const HVX_Vector lo = *(const HVX_Vector *)(a & ~(uintptr_t)127u);
    const HVX_Vector hi = *(const HVX_Vector *)((a + nbytes - 1u) & ~(uintptr_t)127u);
    return Q6_V_valign_VVR(hi, lo, (int)(a & 127u));
}

static inline __attribute__((always_inline)) void hf_hwdec_f128g32_two(
    HVX_Vector *wo, const HVX_Vector *pn, HVX_Vector r,
    HVX_Vector v_m0f, HVX_Vector v_m70, HVX_Vector v_lut
) {
    const HVX_Vector se = Q6_V_vand_VV(Q6_Vh_vasl_VhR(r, 4), v_m70);
    const HVX_Vector so = Q6_V_vand_VV(r, v_m70);
    hf_hwdec_tile_vlut128_ld(wo + 0u, pn + 0u, se, se, se, se, v_m0f, v_lut);
    hf_hwdec_tile_vlut128_ld(wo + 8u, pn + 4u, so, so, so, so, v_m0f, v_lut);
}

static __attribute__((noinline)) void hf_hwdec_seg_free128_g32(
    uint8_t *dst_hmx_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, HVX_Vector v_lut
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m70 = Q6_Vb_vsplat_R(0x70);
    const uint32_t n_grp8 = n_tiles >> 3;
    const HVX_Vector *pn = (const HVX_Vector *)src_nib;
    const uint8_t *psf = src_sf;
    HVX_Vector *wo = (HVX_Vector *)dst_hmx_i8;

    for (uint32_t g = 0u; g < n_grp8; ++g) {
        const HVX_Vector v_sf = hf_hwdec_ld_u(psf, 128u);
        const HVX_VectorPair p2 = Q6_W_vshuff_VVR(v_sf, v_sf, -1);
        psf += 128u;
        const HVX_Vector p2_hi = Q6_V_hi_W(p2);
        const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        hf_hwdec_f128g32_two(wo +  0u, pn +  0u, Q6_V_lo_W(p4a), v_m0f, v_m70, v_lut);
        hf_hwdec_f128g32_two(wo + 16u, pn +  8u, Q6_V_hi_W(p4a), v_m0f, v_m70, v_lut);
        const HVX_VectorPair p4b = Q6_W_vshuff_VVR(p2_hi, p2_hi, -2);
        hf_hwdec_f128g32_two(wo + 32u, pn + 16u, Q6_V_lo_W(p4b), v_m0f, v_m70, v_lut);
        hf_hwdec_f128g32_two(wo + 48u, pn + 24u, Q6_V_hi_W(p4b), v_m0f, v_m70, v_lut);
        pn += 32u;
        wo += 64u;
    }
    if ((n_tiles & 4u) != 0u) {

        const HVX_Vector v_sf = hf_hwdec_ld_u(psf, 64u);
        const HVX_VectorPair p2 = Q6_W_vshuff_VVR(v_sf, v_sf, -1);
        const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        hf_hwdec_f128g32_two(wo +  0u, pn + 0u, Q6_V_lo_W(p4a), v_m0f, v_m70, v_lut);
        hf_hwdec_f128g32_two(wo + 16u, pn + 8u, Q6_V_hi_W(p4a), v_m0f, v_m70, v_lut);
    }
}

static __attribute__((noinline)) void hf_hwdec_seg_free128_g8(
    uint8_t *dst_hmx_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, HVX_Vector v_lut
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m70 = Q6_Vb_vsplat_R(0x70);
    const uint32_t n_grp2 = n_tiles >> 1;
    const HVX_Vector *pn = (const HVX_Vector *)src_nib;
    const HVX_Vector *ps = (const HVX_Vector *)src_sf;
    HVX_Vector *wo = (HVX_Vector *)dst_hmx_i8;

    for (uint32_t g = 0u; g < n_grp2; ++g) {
        const HVX_Vector v_sf = *ps++;
        const HVX_VectorPair p2 = Q6_W_vshuff_VVR(v_sf, v_sf, -1);
        const HVX_Vector p2_hi = Q6_V_hi_W(p2);
        const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        const HVX_Vector s0 = Q6_V_lo_W(p4a), s1 = Q6_V_hi_W(p4a);
        hf_hwdec_tile_vlut128_ld(wo, pn,
                                 Q6_V_vand_VV(Q6_Vh_vasl_VhR(s0, 4), v_m70), Q6_V_vand_VV(s0, v_m70),
                                 Q6_V_vand_VV(Q6_Vh_vasl_VhR(s1, 4), v_m70), Q6_V_vand_VV(s1, v_m70),
                                 v_m0f, v_lut);
        pn += 4u; wo += 8u;
        const HVX_VectorPair p4b = Q6_W_vshuff_VVR(p2_hi, p2_hi, -2);
        const HVX_Vector s2 = Q6_V_lo_W(p4b), s3 = Q6_V_hi_W(p4b);
        hf_hwdec_tile_vlut128_ld(wo, pn,
                                 Q6_V_vand_VV(Q6_Vh_vasl_VhR(s2, 4), v_m70), Q6_V_vand_VV(s2, v_m70),
                                 Q6_V_vand_VV(Q6_Vh_vasl_VhR(s3, 4), v_m70), Q6_V_vand_VV(s3, v_m70),
                                 v_m0f, v_lut);
        pn += 4u; wo += 8u;
    }
}

static inline __attribute__((always_inline)) void hf_hwdec_a2_hu_run(
    uint32_t weight_fmt, uint8_t *dst, const uint8_t *nib, const uint8_t *sf,
    uint32_t n_tiles, const HVX_Vector *lut_p, const HVX_Vector *scalelut_p
) {
    const HVX_Vector v_lut = *lut_p;
    switch (weight_fmt) {
    case HF_FMT_NF4_VLUT32:
    case 5u:
        hu_hvx_unpack_nf4_1l(dst, nib, n_tiles, v_lut);
        break;
    case HF_FMT_HWDEC_FREE128_G16:
        hu_hvx_unpack_free128_g16(dst, nib, sf, n_tiles, v_lut);
        break;
    case HF_FMT_HWDEC_MULSCALE8_G32:
        hu_hvx_unpack_mulscale8_g32(dst, nib, sf, n_tiles, v_lut);
        break;
    case HF_FMT_HWDEC_MULSCALE8_G16:
        hu_hvx_unpack_mulscale8_g16(dst, nib, sf, n_tiles, v_lut);
        break;
    case HF_FMT_HWDEC_MULSCALE4_G8:
        hu_hvx_unpack_mulscale4_g8(dst, nib, sf, n_tiles, v_lut, *scalelut_p);
        break;
    default:
        break;
    }
}

static __attribute__((noinline)) void hf_hwdec_a2_grp_local(
    uint32_t weight_fmt, uint8_t *dst, const uint8_t *nib, const uint8_t *sf,
    const HVX_Vector *lut_p, const HVX_Vector *scalelut_p
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_lut = *lut_p;
    const HVX_Vector *pn = (const HVX_Vector *)nib;
    HVX_Vector *wo = (HVX_Vector *)dst;

    switch (weight_fmt) {
    case HF_FMT_NF4_VLUT32:
    case 5u:
        hf_hwdec_tile_nf4_ld(wo, pn, v_m0f, v_lut);
        break;
    case HF_FMT_HWDEC_FREE128_G16: {
        const HVX_Vector v_m70 = Q6_Vb_vsplat_R(0x70);
        const HVX_Vector v_sf = *(const HVX_Vector *)sf;
        const HVX_VectorPair p2 = Q6_W_vshuff_VVR(v_sf, v_sf, -1);
        const HVX_Vector p2_hi = Q6_V_hi_W(p2);
        const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        for (uint32_t k = 0u; k < 2u; ++k) {
            const HVX_Vector s = (k == 0u) ? Q6_V_lo_W(p4a) : Q6_V_hi_W(p4a);
            const HVX_Vector lo = Q6_V_vand_VV(Q6_Vh_vasl_VhR(s, 4), v_m70), hi = Q6_V_vand_VV(s, v_m70);
            hf_hwdec_tile_vlut128_ld(wo, pn, lo, lo, hi, hi, v_m0f, v_lut);
            pn += 4u; wo += 8u;
        }
        const HVX_VectorPair p4b = Q6_W_vshuff_VVR(p2_hi, p2_hi, -2);
        for (uint32_t k = 0u; k < 2u; ++k) {
            const HVX_Vector s = (k == 0u) ? Q6_V_lo_W(p4b) : Q6_V_hi_W(p4b);
            const HVX_Vector lo = Q6_V_vand_VV(Q6_Vh_vasl_VhR(s, 4), v_m70), hi = Q6_V_vand_VV(s, v_m70);
            hf_hwdec_tile_vlut128_ld(wo, pn, lo, lo, hi, hi, v_m0f, v_lut);
            pn += 4u; wo += 8u;
        }
        break;
    }
    case HF_FMT_HWDEC_MULSCALE8_G32: {
        const HVX_Vector v_sf = *(const HVX_Vector *)sf;
        const HVX_VectorPair p2 = Q6_W_vshuff_VVR(v_sf, v_sf, -1);
        const HVX_Vector p2_hi = Q6_V_hi_W(p2);
        const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        const HVX_Vector u0 = Q6_V_lo_W(p4a), u1 = Q6_V_hi_W(p4a);
        hf_hwdec_tile_mulscale_ld(wo + 0u, pn + 0u, u0, u0, u0, u0, v_m0f, v_lut);
        hf_hwdec_tile_mulscale_ld(wo + 8u, pn + 4u, u1, u1, u1, u1, v_m0f, v_lut);
        const HVX_VectorPair p4b = Q6_W_vshuff_VVR(p2_hi, p2_hi, -2);
        const HVX_Vector u2 = Q6_V_lo_W(p4b), u3 = Q6_V_hi_W(p4b);
        hf_hwdec_tile_mulscale_ld(wo + 16u, pn +  8u, u2, u2, u2, u2, v_m0f, v_lut);
        hf_hwdec_tile_mulscale_ld(wo + 24u, pn + 12u, u3, u3, u3, u3, v_m0f, v_lut);
        break;
    }
    case HF_FMT_HWDEC_MULSCALE8_G16: {
        const HVX_Vector v_sf = *(const HVX_Vector *)sf;
        const HVX_VectorPair p2 = Q6_W_vshuff_VVR(v_sf, v_sf, -1);
        const HVX_Vector p2_hi = Q6_V_hi_W(p2);
        const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        hf_hwdec_tile_mulscale_ld(wo + 0u, pn + 0u, Q6_V_lo_W(p4a), Q6_V_lo_W(p4a),
                                  Q6_V_hi_W(p4a), Q6_V_hi_W(p4a), v_m0f, v_lut);
        const HVX_VectorPair p4b = Q6_W_vshuff_VVR(p2_hi, p2_hi, -2);
        hf_hwdec_tile_mulscale_ld(wo + 8u, pn + 4u, Q6_V_lo_W(p4b), Q6_V_lo_W(p4b),
                                  Q6_V_hi_W(p4b), Q6_V_hi_W(p4b), v_m0f, v_lut);
        break;
    }
    case HF_FMT_HWDEC_MULSCALE4_G8: {
        const HVX_Vector v_slut = *scalelut_p;
        const HVX_Vector v_raw = *(const HVX_Vector *)sf;
        const HVX_Vector vu_ev = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_raw, v_m0f), v_slut, 0);
        const HVX_Vector vu_od = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_raw, 4), v_slut, 0);
        const HVX_VectorPair pe2 = Q6_W_vshuff_VVR(vu_ev, vu_ev, -1);
        const HVX_VectorPair po2 = Q6_W_vshuff_VVR(vu_od, vu_od, -1);
        const HVX_Vector pe2_hi = Q6_V_hi_W(pe2), po2_hi = Q6_V_hi_W(po2);
        const HVX_VectorPair pea = Q6_W_vshuff_VVR(Q6_V_lo_W(pe2), Q6_V_lo_W(pe2), -2);
        const HVX_VectorPair poa = Q6_W_vshuff_VVR(Q6_V_lo_W(po2), Q6_V_lo_W(po2), -2);
        hf_hwdec_tile_mulscale_ld(wo + 0u, pn + 0u, Q6_V_lo_W(pea), Q6_V_lo_W(poa),
                                  Q6_V_hi_W(pea), Q6_V_hi_W(poa), v_m0f, v_lut);
        const HVX_VectorPair peb = Q6_W_vshuff_VVR(pe2_hi, pe2_hi, -2);
        const HVX_VectorPair pob = Q6_W_vshuff_VVR(po2_hi, po2_hi, -2);
        hf_hwdec_tile_mulscale_ld(wo + 8u, pn + 4u, Q6_V_lo_W(peb), Q6_V_lo_W(pob),
                                  Q6_V_hi_W(peb), Q6_V_hi_W(pob), v_m0f, v_lut);
        break;
    }
    default:
        break;
    }
}

static inline __attribute__((always_inline)) void hf_hwdec_a2_seg_hu(
    uint32_t weight_fmt, uint32_t lg, uint8_t *dst, const uint8_t *nib, const uint8_t *sf,
    uint32_t n_tiles, const HVX_Vector *lut_p, const HVX_Vector *scalelut_p
) {
    const uint32_t g = 1u << lg;
    const uint32_t n = n_tiles & ~(g - 1u);
    if (n == 0u) return;
    const uintptr_t d0 = (uintptr_t)dst, s0 = (uintptr_t)nib;
    const uintptr_t d1 = d0 + (uintptr_t)n * 1024u, s1 = s0 + (uintptr_t)n * 512u;
    if (s1 <= d0 || d1 <= s0) {
        hf_hwdec_a2_hu_run(weight_fmt, dst, nib, sf, n, lut_p, scalelut_p);
        return;
    }
    if (s0 < d0 + (uintptr_t)n * 512u) return;
    const uintptr_t off = s0 - d0;
    uint32_t t0 = 0u;
    size_t sfo = 0u;
    while (n - t0 > g) {
        uint32_t c = (uint32_t)((off - (uintptr_t)t0 * 512u) >> 10);
        if (c > n - t0) c = n - t0;
        c &= ~(g - 1u);
        if (c == 0u) break;
        hf_hwdec_a2_hu_run(weight_fmt, dst + (size_t)t0 * 1024u, nib + (size_t)t0 * 512u,
                           (sf != NULL) ? sf + sfo : sf, c, lut_p, scalelut_p);
        t0 += c;
        sfo += (size_t)(c >> lg) * 128u;
    }
    while (t0 < n) {
        hf_hwdec_a2_grp_local(weight_fmt, dst + (size_t)t0 * 1024u, nib + (size_t)t0 * 512u,
                              (sf != NULL) ? sf + sfo : sf, lut_p, scalelut_p);
        t0 += g;
        sfo += 128u;
    }
}

static inline void hf_hwdec_decode_segment(
    uint32_t weight_fmt, uint8_t *dst_hmx_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, const HVX_Vector *lut_p, const HVX_Vector *scalelut_p
) {
    switch (weight_fmt) {
    case HF_FMT_NF4_VLUT32:
    case 5u:
        hf_hwdec_a2_seg_hu(weight_fmt, 0u, dst_hmx_i8, src_nib, src_sf, n_tiles, lut_p, scalelut_p);
        break;
    case HF_FMT_HWDEC_MULSCALE8_G16:
    case HF_FMT_HWDEC_MULSCALE4_G8:
        hf_hwdec_a2_seg_hu(weight_fmt, 1u, dst_hmx_i8, src_nib, src_sf, n_tiles, lut_p, scalelut_p);
        break;
    case HF_FMT_HWDEC_FREE128_G16:
    case HF_FMT_HWDEC_MULSCALE8_G32:
        hf_hwdec_a2_seg_hu(weight_fmt, 2u, dst_hmx_i8, src_nib, src_sf, n_tiles, lut_p, scalelut_p);
        break;
    case HF_FMT_HWDEC_FREE128_G32:
        hf_hwdec_seg_free128_g32(dst_hmx_i8, src_nib, src_sf, n_tiles, *lut_p);
        break;
    case HF_FMT_HWDEC_FREE128_G8:
        hf_hwdec_seg_free128_g8(dst_hmx_i8, src_nib, src_sf, n_tiles, *lut_p);
        break;
    default:
        break;
    }
}

#endif
