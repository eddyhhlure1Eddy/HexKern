#ifndef HEX_UNPACK_CORE_H
#define HEX_UNPACK_CORE_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "hex_unpack_abi.h"

static inline void hu_prep_hvx_lut128(uint8_t hvx_lut[128], const uint8_t raw128[128]) {
    memset(hvx_lut, 0, 128u);
    for (uint32_t idx = 0u; idx < 128u; ++idx) {
        const uint32_t bank = idx >> 5;
        const uint32_t pos  = idx & 31u;
        hvx_lut[((bank & 1u) << 6) + (pos << 1) + (bank >> 1)] = raw128[idx];
    }
}

static inline void hu_prep_hvx_lut16(uint8_t hvx_lut[128], const uint8_t raw16[16]) {
    memset(hvx_lut, 0, 128u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        hvx_lut[2u * i] = raw16[i];
    }
}

static inline int8_t hu_ref_mulscale_round(uint8_t u, int8_t b) {
    int32_t prod = (int32_t)u * (int32_t)b;
    int32_t r = (prod + 128) >> 8;
    if (r > 127) r = 127;
    if (r < -128) r = -128;
    return (int8_t)r;
}

static inline void hu_ref_spread_sf4(const uint8_t in[128], uint8_t out[4][128]) {
    for (uint32_t k = 0u; k < 4u; ++k) {
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint8_t v = in[k * 32u + j];
            out[k][j * 4u + 0u] = v;
            out[k][j * 4u + 1u] = v;
            out[k][j * 4u + 2u] = v;
            out[k][j * 4u + 3u] = v;
        }
    }
}

static inline void hu_ref_unpack_tiles(
    uint32_t fmt, uint8_t *dst_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, const uint8_t lut128[128], const uint8_t scalelut128[128]
) {
    if (fmt == HU_FMT_INT8_REF) {
        memcpy(dst_i8, src_nib, (size_t)n_tiles * 1024u);
        return;
    }

    if (fmt == HU_FMT_NF4_1L) {
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            const uint8_t *pn = src_nib + (size_t)t * 512u;
            uint8_t *wo = dst_i8 + (size_t)t * 1024u;
            for (uint32_t v = 0u; v < 4u; ++v) {
                for (uint32_t i = 0u; i < 128u; ++i) {
                    const uint8_t b = pn[v * 128u + i];
                    wo[(2u * v + 0u) * 128u + i] = lut128[b & 0x0Fu];
                    wo[(2u * v + 1u) * 128u + i] = lut128[b >> 4];
                }
            }
        }
        return;
    }

    if (fmt == HU_FMT_MULSCALE8_G32) {
        const uint32_t n_grp4 = n_tiles >> 2;
        for (uint32_t g = 0u; g < n_grp4; ++g) {
            uint8_t u[4][128];
            hu_ref_spread_sf4(src_sf + (size_t)g * 128u, u);
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint8_t *pn = src_nib + ((size_t)g * 4u + k) * 512u;
                uint8_t *wo = dst_i8 + ((size_t)g * 4u + k) * 1024u;
                for (uint32_t v = 0u; v < 4u; ++v) {
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        const uint8_t b = pn[v * 128u + i];
                        const int8_t b0 = (int8_t)lut128[b & 0x0Fu];
                        const int8_t b1 = (int8_t)lut128[b >> 4];
                        wo[(2u * v + 0u) * 128u + i] = (uint8_t)hu_ref_mulscale_round(u[k][i], b0);
                        wo[(2u * v + 1u) * 128u + i] = (uint8_t)hu_ref_mulscale_round(u[k][i], b1);
                    }
                }
            }
        }
        return;
    }

    if (fmt == HU_FMT_MULSCALE8_G16) {
        const uint32_t n_grp2 = n_tiles >> 1;
        for (uint32_t g = 0u; g < n_grp2; ++g) {
            uint8_t u[4][128];
            hu_ref_spread_sf4(src_sf + (size_t)g * 128u, u);
            for (uint32_t k = 0u; k < 2u; ++k) {
                const uint8_t *pn = src_nib + ((size_t)g * 2u + k) * 512u;
                uint8_t *wo = dst_i8 + ((size_t)g * 2u + k) * 1024u;
                const uint8_t *ua = u[2u * k + 0u];
                const uint8_t *ub = u[2u * k + 1u];
                for (uint32_t v = 0u; v < 4u; ++v) {
                    const uint8_t *uv = (v < 2u) ? ua : ub;
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        const uint8_t b = pn[v * 128u + i];
                        const int8_t b0 = (int8_t)lut128[b & 0x0Fu];
                        const int8_t b1 = (int8_t)lut128[b >> 4];
                        wo[(2u * v + 0u) * 128u + i] = (uint8_t)hu_ref_mulscale_round(uv[i], b0);
                        wo[(2u * v + 1u) * 128u + i] = (uint8_t)hu_ref_mulscale_round(uv[i], b1);
                    }
                }
            }
        }
        return;
    }

    if (fmt == HU_FMT_MULSCALE4_G8) {
        const uint32_t n_grp2 = n_tiles >> 1;
        for (uint32_t g = 0u; g < n_grp2; ++g) {
            const uint8_t *ps = src_sf + (size_t)g * 128u;
            uint8_t ev_raw[128], od_raw[128];
            for (uint32_t i = 0u; i < 128u; ++i) {
                ev_raw[i] = scalelut128[ps[i] & 0x0Fu];
                od_raw[i] = scalelut128[ps[i] >> 4];
            }
            uint8_t e[4][128], o[4][128];
            hu_ref_spread_sf4(ev_raw, e);
            hu_ref_spread_sf4(od_raw, o);
            for (uint32_t k = 0u; k < 2u; ++k) {
                const uint8_t *pn = src_nib + ((size_t)g * 2u + k) * 512u;
                uint8_t *wo = dst_i8 + ((size_t)g * 2u + k) * 1024u;
                const uint8_t *us[4] = {
                    e[2u * k + 0u], o[2u * k + 0u],
                    e[2u * k + 1u], o[2u * k + 1u]
                };
                for (uint32_t v = 0u; v < 4u; ++v) {
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        const uint8_t b = pn[v * 128u + i];
                        const int8_t b0 = (int8_t)lut128[b & 0x0Fu];
                        const int8_t b1 = (int8_t)lut128[b >> 4];
                        wo[(2u * v + 0u) * 128u + i] = (uint8_t)hu_ref_mulscale_round(us[v][i], b0);
                        wo[(2u * v + 1u) * 128u + i] = (uint8_t)hu_ref_mulscale_round(us[v][i], b1);
                    }
                }
            }
        }
        return;
    }

    if (fmt == HU_FMT_FREE128_G16) {
        const uint32_t n_grp4 = n_tiles >> 2;
        for (uint32_t g = 0u; g < n_grp4; ++g) {
            uint8_t s[4][128];
            hu_ref_spread_sf4(src_sf + (size_t)g * 128u, s);
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint8_t *pn = src_nib + ((size_t)g * 4u + k) * 512u;
                uint8_t *wo = dst_i8 + ((size_t)g * 4u + k) * 1024u;
                for (uint32_t v = 0u; v < 4u; ++v) {
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        const uint8_t b = pn[v * 128u + i];
                        const uint8_t sv = s[k][i];
                        const uint8_t hi_bits = (v < 2u) ? ((sv << 4) & 0x70u) : (sv & 0x70u);
                        wo[(2u * v + 0u) * 128u + i] = lut128[hi_bits | (b & 0x0Fu)];
                        wo[(2u * v + 1u) * 128u + i] = lut128[hi_bits | (b >> 4)];
                    }
                }
            }
        }
        return;
    }

    if (fmt == HU_FMT_INT4_BQ_S8_G32) {
        const uint32_t n_grp4 = n_tiles >> 2;
        for (uint32_t g = 0u; g < n_grp4; ++g) {
            uint8_t u[4][128];
            hu_ref_spread_sf4(src_sf + (size_t)g * 128u, u);
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint8_t *pn = src_nib + ((size_t)g * 4u + k) * 512u;
                uint8_t *wo = dst_i8 + ((size_t)g * 4u + k) * 1024u;
                for (uint32_t v = 0u; v < 4u; ++v) {
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        const uint8_t b = pn[v * 128u + i];
                        const int8_t q0 = (int8_t)((b << 4) & 0xF0u);
                        const int8_t q1 = (int8_t)(b & 0xF0u);
                        wo[(2u * v + 0u) * 128u + i] = (uint8_t)hu_ref_mulscale_round(u[k][i], q0);
                        wo[(2u * v + 1u) * 128u + i] = (uint8_t)hu_ref_mulscale_round(u[k][i], q1);
                    }
                }
            }
        }
        return;
    }

    if (fmt == HU_FMT_INT4_BQ_S8_G16) {
        const uint32_t n_grp2 = n_tiles >> 1;
        for (uint32_t g = 0u; g < n_grp2; ++g) {
            uint8_t u[4][128];
            hu_ref_spread_sf4(src_sf + (size_t)g * 128u, u);
            for (uint32_t k = 0u; k < 2u; ++k) {
                const uint8_t *pn = src_nib + ((size_t)g * 2u + k) * 512u;
                uint8_t *wo = dst_i8 + ((size_t)g * 2u + k) * 1024u;
                const uint8_t *ua = u[2u * k + 0u];
                const uint8_t *ub = u[2u * k + 1u];
                for (uint32_t v = 0u; v < 4u; ++v) {
                    const uint8_t *uv = (v < 2u) ? ua : ub;
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        const uint8_t b = pn[v * 128u + i];
                        const int8_t q0 = (int8_t)((b << 4) & 0xF0u);
                        const int8_t q1 = (int8_t)(b & 0xF0u);
                        wo[(2u * v + 0u) * 128u + i] = (uint8_t)hu_ref_mulscale_round(uv[i], q0);
                        wo[(2u * v + 1u) * 128u + i] = (uint8_t)hu_ref_mulscale_round(uv[i], q1);
                    }
                }
            }
        }
        return;
    }
}

#if defined(__hexagon__)

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

static inline void hu_spread_sf4_full(
    HVX_Vector v_sf, HVX_Vector *r0, HVX_Vector *r1, HVX_Vector *r2, HVX_Vector *r3
) {
    const HVX_VectorPair p2  = Q6_W_vshuff_VVR(v_sf, v_sf, -1);
    const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
    const HVX_VectorPair p4b = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p2), -2);
    *r0 = Q6_V_lo_W(p4a);
    *r1 = Q6_V_hi_W(p4a);
    *r2 = Q6_V_lo_W(p4b);
    *r3 = Q6_V_hi_W(p4b);
}

static inline __attribute__((always_inline)) void hu_tile_mulscale_4u(
    HVX_Vector * __restrict wt,
    HVX_Vector vp0, HVX_Vector vp1, HVX_Vector vp2, HVX_Vector vp3,
    HVX_Vector u0, HVX_Vector u1, HVX_Vector u2, HVX_Vector u3,
    HVX_Vector v_m0f, HVX_Vector v_lut16
) {
    const HVX_Vector b0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp0, v_m0f), v_lut16, 0);
    const HVX_Vector b1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp0, 4), v_lut16, 0);
    const HVX_Vector b2 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp1, v_m0f), v_lut16, 0);
    const HVX_Vector b3 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp1, 4), v_lut16, 0);

    const HVX_VectorPair p0 = Q6_Wh_vmpy_VubVb(u0, b0);
    const HVX_Vector b4 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp2, v_m0f), v_lut16, 0);
    const HVX_VectorPair p1 = Q6_Wh_vmpy_VubVb(u0, b1);
    const HVX_Vector b5 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp2, 4), v_lut16, 0);
    const HVX_VectorPair p2 = Q6_Wh_vmpy_VubVb(u1, b2);
    const HVX_Vector b6 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp3, v_m0f), v_lut16, 0);
    const HVX_VectorPair p3 = Q6_Wh_vmpy_VubVb(u1, b3);
    const HVX_Vector b7 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp3, 4), v_lut16, 0);

    wt[0] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p0), Q6_V_lo_W(p0));
    const HVX_VectorPair p4 = Q6_Wh_vmpy_VubVb(u2, b4);
    wt[1] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p1), Q6_V_lo_W(p1));
    const HVX_VectorPair p5 = Q6_Wh_vmpy_VubVb(u2, b5);
    wt[2] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p2), Q6_V_lo_W(p2));
    const HVX_VectorPair p6 = Q6_Wh_vmpy_VubVb(u3, b6);
    wt[3] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p3), Q6_V_lo_W(p3));
    const HVX_VectorPair p7 = Q6_Wh_vmpy_VubVb(u3, b7);

    wt[4] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p4), Q6_V_lo_W(p4));
    wt[5] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p5), Q6_V_lo_W(p5));
    wt[6] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p6), Q6_V_lo_W(p6));
    wt[7] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p7), Q6_V_lo_W(p7));
}

static inline __attribute__((always_inline)) void hu_tile_bqs8_4u(
    HVX_Vector * __restrict wt,
    HVX_Vector vp0, HVX_Vector vp1, HVX_Vector vp2, HVX_Vector vp3,
    HVX_Vector u0, HVX_Vector u1, HVX_Vector u2, HVX_Vector u3,
    HVX_Vector v_mf0
) {
    const HVX_Vector q0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(vp0, 4), v_mf0);
    const HVX_Vector q1 = Q6_V_vand_VV(vp0, v_mf0);
    const HVX_Vector q2 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(vp1, 4), v_mf0);
    const HVX_Vector q3 = Q6_V_vand_VV(vp1, v_mf0);

    const HVX_VectorPair p0 = Q6_Wh_vmpy_VubVb(u0, q0);
    const HVX_Vector q4 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(vp2, 4), v_mf0);
    const HVX_VectorPair p1 = Q6_Wh_vmpy_VubVb(u0, q1);
    const HVX_Vector q5 = Q6_V_vand_VV(vp2, v_mf0);
    const HVX_VectorPair p2 = Q6_Wh_vmpy_VubVb(u1, q2);
    const HVX_Vector q6 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(vp3, 4), v_mf0);
    const HVX_VectorPair p3 = Q6_Wh_vmpy_VubVb(u1, q3);
    const HVX_Vector q7 = Q6_V_vand_VV(vp3, v_mf0);

    wt[0] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p0), Q6_V_lo_W(p0));
    const HVX_VectorPair p4 = Q6_Wh_vmpy_VubVb(u2, q4);
    wt[1] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p1), Q6_V_lo_W(p1));
    const HVX_VectorPair p5 = Q6_Wh_vmpy_VubVb(u2, q5);
    wt[2] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p2), Q6_V_lo_W(p2));
    const HVX_VectorPair p6 = Q6_Wh_vmpy_VubVb(u3, q6);
    wt[3] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p3), Q6_V_lo_W(p3));
    const HVX_VectorPair p7 = Q6_Wh_vmpy_VubVb(u3, q7);

    wt[4] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p4), Q6_V_lo_W(p4));
    wt[5] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p5), Q6_V_lo_W(p5));
    wt[6] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p6), Q6_V_lo_W(p6));
    wt[7] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p7), Q6_V_lo_W(p7));
}

static __attribute__((noinline)) void hu_hvx_unpack_nf4_1l(
    uint8_t * __restrict dst_i8, const uint8_t * __restrict src_nib,
    uint32_t n_tiles, HVX_Vector v_lut
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_i8;
    for (uint32_t t = 0u; t < n_tiles; ++t) {
        const HVX_Vector p0 = pn[0];
        const HVX_Vector p1 = pn[1];
        const HVX_Vector p2 = pn[2];
        const HVX_Vector p3 = pn[3];
        pn += 4u;
        const HVX_Vector i0 = Q6_V_vand_VV(p0, v_m0f);
        const HVX_Vector i1 = Q6_Vub_vlsr_VubR(p0, 4);
        const HVX_Vector i2 = Q6_V_vand_VV(p1, v_m0f);
        const HVX_Vector i3 = Q6_Vub_vlsr_VubR(p1, 4);
        wo[0] = Q6_Vb_vlut32_VbVbI(i0, v_lut, 0);
        const HVX_Vector i4 = Q6_V_vand_VV(p2, v_m0f);
        wo[1] = Q6_Vb_vlut32_VbVbI(i1, v_lut, 0);
        const HVX_Vector i5 = Q6_Vub_vlsr_VubR(p2, 4);
        wo[2] = Q6_Vb_vlut32_VbVbI(i2, v_lut, 0);
        const HVX_Vector i6 = Q6_V_vand_VV(p3, v_m0f);
        wo[3] = Q6_Vb_vlut32_VbVbI(i3, v_lut, 0);
        const HVX_Vector i7 = Q6_Vub_vlsr_VubR(p3, 4);
        wo[4] = Q6_Vb_vlut32_VbVbI(i4, v_lut, 0);
        wo[5] = Q6_Vb_vlut32_VbVbI(i5, v_lut, 0);
        wo[6] = Q6_Vb_vlut32_VbVbI(i6, v_lut, 0);
        wo[7] = Q6_Vb_vlut32_VbVbI(i7, v_lut, 0);
        wo += 8u;
    }
}

static __attribute__((noinline)) void hu_hvx_unpack_mulscale8_g32(
    uint8_t * __restrict dst_i8, const uint8_t * __restrict src_nib,
    const uint8_t * __restrict src_sf, uint32_t n_tiles, HVX_Vector v_lut
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const uint32_t n_grp4 = n_tiles >> 2;
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib;
    const HVX_Vector * __restrict ps = (const HVX_Vector *)src_sf;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_i8;

    for (uint32_t g = 0u; g < n_grp4; ++g) {
        const HVX_VectorPair p2  = Q6_W_vshuff_VVR(*ps, *ps, -1);
        ps++;
        const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        const HVX_Vector u0 = Q6_V_lo_W(p4a);
        const HVX_Vector u1 = Q6_V_hi_W(p4a);
        const HVX_Vector p2_hi = Q6_V_hi_W(p2);

        hu_tile_mulscale_4u(wo, pn[0], pn[1], pn[2], pn[3], u0, u0, u0, u0, v_m0f, v_lut);
        pn += 4u; wo += 8u;
        hu_tile_mulscale_4u(wo, pn[0], pn[1], pn[2], pn[3], u1, u1, u1, u1, v_m0f, v_lut);
        pn += 4u; wo += 8u;

        const HVX_VectorPair p4b = Q6_W_vshuff_VVR(p2_hi, p2_hi, -2);
        const HVX_Vector u2 = Q6_V_lo_W(p4b);
        const HVX_Vector u3 = Q6_V_hi_W(p4b);

        hu_tile_mulscale_4u(wo, pn[0], pn[1], pn[2], pn[3], u2, u2, u2, u2, v_m0f, v_lut);
        pn += 4u; wo += 8u;
        hu_tile_mulscale_4u(wo, pn[0], pn[1], pn[2], pn[3], u3, u3, u3, u3, v_m0f, v_lut);
        pn += 4u; wo += 8u;
    }
}

static __attribute__((noinline)) void hu_hvx_unpack_mulscale8_g16(
    uint8_t * __restrict dst_i8, const uint8_t * __restrict src_nib,
    const uint8_t * __restrict src_sf, uint32_t n_tiles, HVX_Vector v_lut
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const uint32_t n_grp2 = n_tiles >> 1;
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib;
    const HVX_Vector * __restrict ps = (const HVX_Vector *)src_sf;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_i8;

    for (uint32_t g = 0u; g < n_grp2; ++g) {
        const HVX_VectorPair p2  = Q6_W_vshuff_VVR(*ps, *ps, -1);
        ps++;
        const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        const HVX_Vector p2_hi = Q6_V_hi_W(p2);

        hu_tile_mulscale_4u(wo, pn[0], pn[1], pn[2], pn[3],
                            Q6_V_lo_W(p4a), Q6_V_lo_W(p4a), Q6_V_hi_W(p4a), Q6_V_hi_W(p4a),
                            v_m0f, v_lut);
        pn += 4u; wo += 8u;

        const HVX_VectorPair p4b = Q6_W_vshuff_VVR(p2_hi, p2_hi, -2);
        hu_tile_mulscale_4u(wo, pn[0], pn[1], pn[2], pn[3],
                            Q6_V_lo_W(p4b), Q6_V_lo_W(p4b), Q6_V_hi_W(p4b), Q6_V_hi_W(p4b),
                            v_m0f, v_lut);
        pn += 4u; wo += 8u;
    }
}

static __attribute__((noinline)) void hu_hvx_unpack_mulscale4_g8(
    uint8_t * __restrict dst_i8, const uint8_t * __restrict src_nib,
    const uint8_t * __restrict src_sf, uint32_t n_tiles,
    HVX_Vector v_lut, HVX_Vector v_scalelut
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const uint32_t n_grp2 = n_tiles >> 1;
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib;
    const HVX_Vector * __restrict ps = (const HVX_Vector *)src_sf;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_i8;

    for (uint32_t g = 0u; g < n_grp2; ++g) {
        const HVX_Vector v_raw = *ps++;
        const HVX_Vector vu_ev = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_raw, v_m0f), v_scalelut, 0);
        const HVX_Vector vu_od = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_raw, 4), v_scalelut, 0);

        const HVX_VectorPair pe2 = Q6_W_vshuff_VVR(vu_ev, vu_ev, -1);
        const HVX_VectorPair po2 = Q6_W_vshuff_VVR(vu_od, vu_od, -1);
        const HVX_Vector pe2_hi  = Q6_V_hi_W(pe2);
        const HVX_Vector po2_hi  = Q6_V_hi_W(po2);

        const HVX_VectorPair pea = Q6_W_vshuff_VVR(Q6_V_lo_W(pe2), Q6_V_lo_W(pe2), -2);
        const HVX_VectorPair poa = Q6_W_vshuff_VVR(Q6_V_lo_W(po2), Q6_V_lo_W(po2), -2);
        hu_tile_mulscale_4u(wo, pn[0], pn[1], pn[2], pn[3],
                            Q6_V_lo_W(pea), Q6_V_lo_W(poa), Q6_V_hi_W(pea), Q6_V_hi_W(poa),
                            v_m0f, v_lut);
        pn += 4u; wo += 8u;

        const HVX_VectorPair peb = Q6_W_vshuff_VVR(pe2_hi, pe2_hi, -2);
        const HVX_VectorPair pob = Q6_W_vshuff_VVR(po2_hi, po2_hi, -2);
        hu_tile_mulscale_4u(wo, pn[0], pn[1], pn[2], pn[3],
                            Q6_V_lo_W(peb), Q6_V_lo_W(pob), Q6_V_hi_W(peb), Q6_V_hi_W(pob),
                            v_m0f, v_lut);
        pn += 4u; wo += 8u;
    }
}

static inline __attribute__((always_inline)) void hu_vlut128_vec_pair(
    HVX_Vector * __restrict wo, HVX_Vector vp, HVX_Vector sf,
    HVX_Vector v_m0f, HVX_Vector v_lut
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

static inline __attribute__((always_inline)) void hu_vlut128_tile(
    HVX_Vector * __restrict wo, const HVX_Vector * __restrict pn,
    HVX_Vector s_tile, HVX_Vector v_m0f, HVX_Vector v_m70, HVX_Vector v_lut
) {
    const HVX_Vector sf_lo = Q6_V_vand_VV(Q6_Vh_vasl_VhR(s_tile, 4), v_m70);
    const HVX_Vector sf_hi = Q6_V_vand_VV(s_tile, v_m70);
    hu_vlut128_vec_pair(wo + 0u, pn[0], sf_lo, v_m0f, v_lut);
    hu_vlut128_vec_pair(wo + 2u, pn[1], sf_lo, v_m0f, v_lut);
    hu_vlut128_vec_pair(wo + 4u, pn[2], sf_hi, v_m0f, v_lut);
    hu_vlut128_vec_pair(wo + 6u, pn[3], sf_hi, v_m0f, v_lut);
    asm volatile("" ::: "memory");
}

static __attribute__((noinline)) void hu_hvx_unpack_free128_g16(
    uint8_t * __restrict dst_i8, const uint8_t * __restrict src_nib,
    const uint8_t * __restrict src_sf, uint32_t n_tiles, HVX_Vector v_lut
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m70 = Q6_Vb_vsplat_R(0x70);
    const uint32_t n_grp4 = n_tiles >> 2;
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib;
    const HVX_Vector * __restrict ps = (const HVX_Vector *)src_sf;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_i8;

    for (uint32_t g = 0u; g < n_grp4; ++g) {
        const HVX_VectorPair p2  = Q6_W_vshuff_VVR(*ps, *ps, -1);
        ps++;
        const HVX_Vector p2_hi   = Q6_V_hi_W(p2);
        const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        hu_vlut128_tile(wo +  0u, pn +  0u, Q6_V_lo_W(p4a), v_m0f, v_m70, v_lut);
        hu_vlut128_tile(wo +  8u, pn +  4u, Q6_V_hi_W(p4a), v_m0f, v_m70, v_lut);
        const HVX_VectorPair p4b = Q6_W_vshuff_VVR(p2_hi, p2_hi, -2);
        hu_vlut128_tile(wo + 16u, pn +  8u, Q6_V_lo_W(p4b), v_m0f, v_m70, v_lut);
        hu_vlut128_tile(wo + 24u, pn + 12u, Q6_V_hi_W(p4b), v_m0f, v_m70, v_lut);
        pn += 16u;
        wo += 32u;
    }
}

static __attribute__((noinline)) void hu_hvx_unpack_bqs8_g32(
    uint8_t * __restrict dst_i8, const uint8_t * __restrict src_nib,
    const uint8_t * __restrict src_sf, uint32_t n_tiles
) {
    const HVX_Vector v_mf0 = Q6_Vb_vsplat_R((int8_t)0xF0);
    const uint32_t n_grp4 = n_tiles >> 2;
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib;
    const HVX_Vector * __restrict ps = (const HVX_Vector *)src_sf;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_i8;

    for (uint32_t g = 0u; g < n_grp4; ++g) {
        const HVX_VectorPair p2  = Q6_W_vshuff_VVR(*ps, *ps, -1);
        ps++;
        const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        const HVX_Vector u0 = Q6_V_lo_W(p4a);
        const HVX_Vector u1 = Q6_V_hi_W(p4a);
        const HVX_Vector p2_hi = Q6_V_hi_W(p2);

        hu_tile_bqs8_4u(wo, pn[0], pn[1], pn[2], pn[3], u0, u0, u0, u0, v_mf0);
        pn += 4u; wo += 8u;
        hu_tile_bqs8_4u(wo, pn[0], pn[1], pn[2], pn[3], u1, u1, u1, u1, v_mf0);
        pn += 4u; wo += 8u;

        const HVX_VectorPair p4b = Q6_W_vshuff_VVR(p2_hi, p2_hi, -2);
        const HVX_Vector u2 = Q6_V_lo_W(p4b);
        const HVX_Vector u3 = Q6_V_hi_W(p4b);

        hu_tile_bqs8_4u(wo, pn[0], pn[1], pn[2], pn[3], u2, u2, u2, u2, v_mf0);
        pn += 4u; wo += 8u;
        hu_tile_bqs8_4u(wo, pn[0], pn[1], pn[2], pn[3], u3, u3, u3, u3, v_mf0);
        pn += 4u; wo += 8u;
    }
}

static __attribute__((noinline)) void hu_hvx_unpack_bqs8_g16(
    uint8_t * __restrict dst_i8, const uint8_t * __restrict src_nib,
    const uint8_t * __restrict src_sf, uint32_t n_tiles
) {
    const HVX_Vector v_mf0 = Q6_Vb_vsplat_R((int8_t)0xF0);
    const uint32_t n_grp2 = n_tiles >> 1;
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib;
    const HVX_Vector * __restrict ps = (const HVX_Vector *)src_sf;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_i8;

    for (uint32_t g = 0u; g < n_grp2; ++g) {
        const HVX_VectorPair p2  = Q6_W_vshuff_VVR(*ps, *ps, -1);
        ps++;
        const HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        const HVX_Vector p2_hi = Q6_V_hi_W(p2);

        hu_tile_bqs8_4u(wo, pn[0], pn[1], pn[2], pn[3],
                        Q6_V_lo_W(p4a), Q6_V_lo_W(p4a), Q6_V_hi_W(p4a), Q6_V_hi_W(p4a), v_mf0);
        pn += 4u; wo += 8u;

        const HVX_VectorPair p4b = Q6_W_vshuff_VVR(p2_hi, p2_hi, -2);
        hu_tile_bqs8_4u(wo, pn[0], pn[1], pn[2], pn[3],
                        Q6_V_lo_W(p4b), Q6_V_lo_W(p4b), Q6_V_hi_W(p4b), Q6_V_hi_W(p4b), v_mf0);
        pn += 4u; wo += 8u;
    }
}

static inline void hu_hvx_unpack_tiles(
    uint32_t fmt, uint8_t *dst_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, HVX_Vector v_lut, HVX_Vector v_scalelut
) {
    switch (fmt) {
    case HU_FMT_NF4_1L:
        hu_hvx_unpack_nf4_1l(dst_i8, src_nib, n_tiles, v_lut);
        break;
    case HU_FMT_MULSCALE8_G32:
        hu_hvx_unpack_mulscale8_g32(dst_i8, src_nib, src_sf, n_tiles, v_lut);
        break;
    case HU_FMT_MULSCALE8_G16:
        hu_hvx_unpack_mulscale8_g16(dst_i8, src_nib, src_sf, n_tiles, v_lut);
        break;
    case HU_FMT_MULSCALE4_G8:
        hu_hvx_unpack_mulscale4_g8(dst_i8, src_nib, src_sf, n_tiles, v_lut, v_scalelut);
        break;
    case HU_FMT_FREE128_G16:
        hu_hvx_unpack_free128_g16(dst_i8, src_nib, src_sf, n_tiles, v_lut);
        break;
    case HU_FMT_INT4_BQ_S8_G32:
        hu_hvx_unpack_bqs8_g32(dst_i8, src_nib, src_sf, n_tiles);
        break;
    case HU_FMT_INT4_BQ_S8_G16:
        hu_hvx_unpack_bqs8_g16(dst_i8, src_nib, src_sf, n_tiles);
        break;
    default:
        break;
    }
}

#endif
#endif
