#ifndef HF_LUT_V2_PROTO_H
#define HF_LUT_V2_PROTO_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

static inline void hf_lut_v2_prep_cb128(uint8_t lut_bytes[128], const int8_t cb128[128]) {
    memset(lut_bytes, 0, 128u);
    for (uint32_t idx = 0; idx < 128u; ++idx) {
        uint32_t bank = idx >> 5, pos = idx & 31u;
        lut_bytes[((bank & 1u) << 6) + (pos << 1) + (bank >> 1)] = (uint8_t)cb128[idx];
    }
}

static inline void hf_lut_v2_prep_cb64(uint8_t lut_bytes[128], const int8_t cb64[64]) {
    memset(lut_bytes, 0, 128u);
    for (uint32_t idx = 0; idx < 64u; ++idx) {
        uint32_t bank = idx >> 5, pos = idx & 31u;
        lut_bytes[((bank & 1u) << 6) + (pos << 1)] = (uint8_t)cb64[idx];
    }
}

static inline void hf_lut_v2_prep_cb16(uint8_t lut_bytes[128], const uint8_t cb16[16]) {
    memset(lut_bytes, 0, 128u);
    for (uint32_t i = 0; i < 16u; ++i) {
        lut_bytes[2u * i] = cb16[i];
    }
}

static inline void hf_lut_v2_prep_vlut16_64(uint8_t lut_bytes[128], const uint16_t cb64_h[64]) {
    uint16_t *h = (uint16_t *)lut_bytes;
    memset(lut_bytes, 0, 128u);
    for (uint32_t idx = 0; idx < 64u; ++idx) {
        uint32_t bank = idx >> 4, pos = idx & 15u;
        h[((bank & 1u) << 5) + (pos << 1) + (bank >> 1)] = cb64_h[idx];
    }
}

static inline void hf_lut_v2_repack_2176_to_splitplane(
    uint8_t * __restrict dst_nib_plane,
    uint8_t * __restrict dst_sf_plane,
    const uint8_t * __restrict src_2176,
    size_t n_groups4
) {
    for (size_t g = 0; g < n_groups4; ++g) {
        const uint8_t *sg = src_2176 + g * 2176u;
        memcpy(dst_nib_plane + g * 2048u, sg, 2048u);
        memcpy(dst_sf_plane  + g * 128u,  sg + 2048u, 128u);
    }
}

static inline int8_t hf_mulscale_ref_i8(uint8_t u_scale, int8_t w_base) {
    int32_t prod = (int32_t)u_scale * (int32_t)w_base;
    int32_t q = (prod + 128) >> 8;
    if (q < -128) q = -128;
    if (q > 127)  q = 127;
    return (int8_t)q;
}

static inline void hf_hw_unpack_vlut4_1lvl_v2(
    uint8_t * __restrict dst_hmx_i8,
    const uint8_t * __restrict src_512b,
    size_t n_tiles,
    HVX_Vector v_lut,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const size_t total_pvecs = n_tiles * 4u;
    const size_t base = (total_pvecs * ith) / nth;
    const size_t end  = (total_pvecs * (ith + 1u)) / nth;
    const HVX_Vector * __restrict p_in  = (const HVX_Vector *)src_512b + base;
    HVX_Vector       * __restrict w_out = (HVX_Vector *)dst_hmx_i8 + base * 2u;
    const size_t cnt = end - base;

    for (size_t i = 0; i < cnt; ++i) {
        HVX_Vector vp  = p_in[i];
        HVX_Vector vlo = Q6_V_vand_VV(vp, v_m0f);
        HVX_Vector vhi = Q6_Vub_vlsr_VubR(vp, 4);
        w_out[2u * i + 0u] = Q6_Vb_vlut32_VbVbI(vlo, v_lut, 0);
        w_out[2u * i + 1u] = Q6_Vb_vlut32_VbVbI(vhi, v_lut, 0);
    }
}

#define HF_VLUT64_K4_HALF(pt_base, wt_base, v_sf, v_m0f, v_lut) do { \
    HVX_Vector _vp0 = (pt_base)[0], _vp1 = (pt_base)[1]; \
    HVX_Vector _i0 = Q6_V_vor_VV(Q6_V_vand_VV(_vp0, (v_m0f)), (v_sf)); \
    HVX_Vector _i1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(_vp0, 4),   (v_sf)); \
    HVX_Vector _i2 = Q6_V_vor_VV(Q6_V_vand_VV(_vp1, (v_m0f)), (v_sf)); \
    HVX_Vector _i3 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(_vp1, 4),   (v_sf)); \
    HVX_Vector _w0 = Q6_Vb_vlut32_VbVbI(_i0, (v_lut), 0); \
    HVX_Vector _w1 = Q6_Vb_vlut32_VbVbI(_i1, (v_lut), 0); \
    HVX_Vector _w2 = Q6_Vb_vlut32_VbVbI(_i2, (v_lut), 0); \
    HVX_Vector _w3 = Q6_Vb_vlut32_VbVbI(_i3, (v_lut), 0); \
    (wt_base)[0] = Q6_Vb_vlut32or_VbVbVbI(_w0, _i0, (v_lut), 1); \
    (wt_base)[1] = Q6_Vb_vlut32or_VbVbVbI(_w1, _i1, (v_lut), 1); \
    (wt_base)[2] = Q6_Vb_vlut32or_VbVbVbI(_w2, _i2, (v_lut), 1); \
    (wt_base)[3] = Q6_Vb_vlut32or_VbVbVbI(_w3, _i3, (v_lut), 1); \
} while (0)

#define HF_VLUT128_K4_HALF(pt_base, wt_base, v_sf, v_m0f, v_lut) do { \
    HVX_Vector _vp0 = (pt_base)[0], _vp1 = (pt_base)[1]; \
    HVX_Vector _i0 = Q6_V_vor_VV(Q6_V_vand_VV(_vp0, (v_m0f)), (v_sf)); \
    HVX_Vector _i1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(_vp0, 4),   (v_sf)); \
    HVX_Vector _i2 = Q6_V_vor_VV(Q6_V_vand_VV(_vp1, (v_m0f)), (v_sf)); \
    HVX_Vector _i3 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(_vp1, 4),   (v_sf)); \
    HVX_Vector _w0 = Q6_Vb_vlut32_VbVbI(_i0, (v_lut), 0); \
    HVX_Vector _w1 = Q6_Vb_vlut32_VbVbI(_i1, (v_lut), 0); \
    HVX_Vector _w2 = Q6_Vb_vlut32_VbVbI(_i2, (v_lut), 0); \
    HVX_Vector _w3 = Q6_Vb_vlut32_VbVbI(_i3, (v_lut), 0); \
    _w0 = Q6_Vb_vlut32or_VbVbVbI(_w0, _i0, (v_lut), 1); \
    _w1 = Q6_Vb_vlut32or_VbVbVbI(_w1, _i1, (v_lut), 1); \
    _w2 = Q6_Vb_vlut32or_VbVbVbI(_w2, _i2, (v_lut), 1); \
    _w3 = Q6_Vb_vlut32or_VbVbVbI(_w3, _i3, (v_lut), 1); \
    _w0 = Q6_Vb_vlut32or_VbVbVbI(_w0, _i0, (v_lut), 2); \
    _w1 = Q6_Vb_vlut32or_VbVbVbI(_w1, _i1, (v_lut), 2); \
    _w2 = Q6_Vb_vlut32or_VbVbVbI(_w2, _i2, (v_lut), 2); \
    _w3 = Q6_Vb_vlut32or_VbVbVbI(_w3, _i3, (v_lut), 2); \
    (wt_base)[0] = Q6_Vb_vlut32or_VbVbVbI(_w0, _i0, (v_lut), 3); \
    (wt_base)[1] = Q6_Vb_vlut32or_VbVbVbI(_w1, _i1, (v_lut), 3); \
    (wt_base)[2] = Q6_Vb_vlut32or_VbVbVbI(_w2, _i2, (v_lut), 3); \
    (wt_base)[3] = Q6_Vb_vlut32or_VbVbVbI(_w3, _i3, (v_lut), 3); \
} while (0)

static inline void hf_tile_vlut64_k4(
    HVX_Vector * __restrict wt, const HVX_Vector * __restrict pt,
    HVX_Vector sf0, HVX_Vector sf1, HVX_Vector v_m0f, HVX_Vector v_lut
) {
    HF_VLUT64_K4_HALF(pt + 0u, wt + 0u, sf0, v_m0f, v_lut);
    HF_VLUT64_K4_HALF(pt + 2u, wt + 4u, sf1, v_m0f, v_lut);
}

static inline void hf_tile_vlut128_k4(
    HVX_Vector * __restrict wt, const HVX_Vector * __restrict pt,
    HVX_Vector sf0, HVX_Vector sf1, HVX_Vector v_m0f, HVX_Vector v_lut
) {
    HF_VLUT128_K4_HALF(pt + 0u, wt + 0u, sf0, v_m0f, v_lut);
    HF_VLUT128_K4_HALF(pt + 2u, wt + 4u, sf1, v_m0f, v_lut);
}

static inline void hf_tile_mulscale_g16(
    HVX_Vector * __restrict wt, const HVX_Vector * __restrict pt,
    HVX_Vector us0, HVX_Vector us1, HVX_Vector v_m0f, HVX_Vector v_lut16
) {

    HVX_Vector vp0 = pt[0], vp1 = pt[1];
    HVX_Vector b0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp0, v_m0f), v_lut16, 0);
    HVX_Vector b1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp0, 4), v_lut16, 0);
    HVX_Vector b2 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp1, v_m0f), v_lut16, 0);
    HVX_Vector b3 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp1, 4), v_lut16, 0);

    HVX_Vector vp2 = pt[2], vp3 = pt[3];
    HVX_VectorPair p0 = Q6_Wh_vmpy_VubVb(us0, b0);
    HVX_Vector b4 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp2, v_m0f), v_lut16, 0);
    HVX_VectorPair p1 = Q6_Wh_vmpy_VubVb(us0, b1);
    HVX_Vector b5 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp2, 4), v_lut16, 0);
    HVX_VectorPair p2 = Q6_Wh_vmpy_VubVb(us0, b2);
    HVX_Vector b6 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp3, v_m0f), v_lut16, 0);
    HVX_VectorPair p3 = Q6_Wh_vmpy_VubVb(us0, b3);
    HVX_Vector b7 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp3, 4), v_lut16, 0);

    wt[0] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p0), Q6_V_lo_W(p0));
    HVX_VectorPair p4 = Q6_Wh_vmpy_VubVb(us1, b4);
    wt[1] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p1), Q6_V_lo_W(p1));
    HVX_VectorPair p5 = Q6_Wh_vmpy_VubVb(us1, b5);
    wt[2] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p2), Q6_V_lo_W(p2));
    HVX_VectorPair p6 = Q6_Wh_vmpy_VubVb(us1, b6);
    wt[3] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p3), Q6_V_lo_W(p3));
    HVX_VectorPair p7 = Q6_Wh_vmpy_VubVb(us1, b7);

    wt[4] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p4), Q6_V_lo_W(p4));
    wt[5] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p5), Q6_V_lo_W(p5));
    wt[6] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p6), Q6_V_lo_W(p6));
    wt[7] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p7), Q6_V_lo_W(p7));
}

static inline void hf_hw_unpack_vlut4_2lvl_64_compat_v2(
    uint8_t * __restrict dst_hmx_i8,
    const uint8_t * __restrict src_2176,
    size_t n_groups4,
    HVX_Vector v_lut,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m30 = Q6_Vb_vsplat_R(0x30);
    const size_t g_beg = (n_groups4 * ith) / nth;
    const size_t g_end = (n_groups4 * (ith + 1u)) / nth;
    const HVX_Vector * __restrict sg = (const HVX_Vector *)src_2176 + g_beg * 17u;
    HVX_Vector       * __restrict wg = (HVX_Vector *)dst_hmx_i8 + g_beg * 32u;

    for (size_t g = g_beg; g < g_end; ++g) {
        HVX_Vector v_sf_raw = sg[16];
        HVX_VectorPair p2  = Q6_W_vshuff_VVR(v_sf_raw, v_sf_raw, -1);
        HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        HVX_VectorPair p4b = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p2), -2);

        HVX_Vector vs0 = Q6_V_lo_W(p4a);
        hf_tile_vlut64_k4(wg, sg, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs0, 4), v_m30), Q6_V_vand_VV(vs0, v_m30), v_m0f, v_lut);
        sg += 4u; wg += 8u;

        HVX_Vector vs1 = Q6_V_hi_W(p4a);
        hf_tile_vlut64_k4(wg, sg, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs1, 4), v_m30), Q6_V_vand_VV(vs1, v_m30), v_m0f, v_lut);
        sg += 4u; wg += 8u;

        HVX_Vector vs2 = Q6_V_lo_W(p4b);
        hf_tile_vlut64_k4(wg, sg, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs2, 4), v_m30), Q6_V_vand_VV(vs2, v_m30), v_m0f, v_lut);
        sg += 4u; wg += 8u;

        HVX_Vector vs3 = Q6_V_hi_W(p4b);
        hf_tile_vlut64_k4(wg, sg, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs3, 4), v_m30), Q6_V_vand_VV(vs3, v_m30), v_m0f, v_lut);
        sg += 5u; wg += 8u;
    }
}

static inline void hf_hw_unpack_vlut4_2lvl_128_compat_v2(
    uint8_t * __restrict dst_hmx_i8,
    const uint8_t * __restrict src_2176,
    size_t n_groups4,
    HVX_Vector v_lut,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m70 = Q6_Vb_vsplat_R(0x70);
    const size_t g_beg = (n_groups4 * ith) / nth;
    const size_t g_end = (n_groups4 * (ith + 1u)) / nth;
    const HVX_Vector * __restrict sg = (const HVX_Vector *)src_2176 + g_beg * 17u;
    HVX_Vector       * __restrict wg = (HVX_Vector *)dst_hmx_i8 + g_beg * 32u;

    for (size_t g = g_beg; g < g_end; ++g) {
        HVX_Vector v_sf_raw = sg[16];
        HVX_VectorPair p2  = Q6_W_vshuff_VVR(v_sf_raw, v_sf_raw, -1);
        HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        HVX_VectorPair p4b = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p2), -2);

        HVX_Vector vs0 = Q6_V_lo_W(p4a);
        hf_tile_vlut128_k4(wg, sg, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs0, 4), v_m70), Q6_V_vand_VV(vs0, v_m70), v_m0f, v_lut);
        sg += 4u; wg += 8u;

        HVX_Vector vs1 = Q6_V_hi_W(p4a);
        hf_tile_vlut128_k4(wg, sg, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs1, 4), v_m70), Q6_V_vand_VV(vs1, v_m70), v_m0f, v_lut);
        sg += 4u; wg += 8u;

        HVX_Vector vs2 = Q6_V_lo_W(p4b);
        hf_tile_vlut128_k4(wg, sg, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs2, 4), v_m70), Q6_V_vand_VV(vs2, v_m70), v_m0f, v_lut);
        sg += 4u; wg += 8u;

        HVX_Vector vs3 = Q6_V_hi_W(p4b);
        hf_tile_vlut128_k4(wg, sg, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs3, 4), v_m70), Q6_V_vand_VV(vs3, v_m70), v_m0f, v_lut);
        sg += 5u; wg += 8u;
    }
}

static inline void hf_hw_unpack_vlut4_2lvl_64_v2(
    uint8_t * __restrict dst_hmx_i8,
    const uint8_t * __restrict src_nib_plane,
    const uint8_t * __restrict src_sf_plane,
    size_t n_groups4,
    HVX_Vector v_lut,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m30 = Q6_Vb_vsplat_R(0x30);
    const size_t g_beg = (n_groups4 * ith) / nth;
    const size_t g_end = (n_groups4 * (ith + 1u)) / nth;
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib_plane + (g_beg << 4);
    const HVX_Vector * __restrict ps = (const HVX_Vector *)src_sf_plane  + g_beg;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_hmx_i8          + (g_beg << 5);

    for (size_t g = g_beg; g < g_end; ++g) {
        HVX_Vector v_sf_raw = *ps++;
        HVX_VectorPair p2  = Q6_W_vshuff_VVR(v_sf_raw, v_sf_raw, -1);
        HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        HVX_VectorPair p4b = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p2), -2);

        HVX_Vector vs0 = Q6_V_lo_W(p4a);
        hf_tile_vlut64_k4(wo, pn, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs0, 4), v_m30), Q6_V_vand_VV(vs0, v_m30), v_m0f, v_lut);
        pn += 4u; wo += 8u;

        HVX_Vector vs1 = Q6_V_hi_W(p4a);
        hf_tile_vlut64_k4(wo, pn, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs1, 4), v_m30), Q6_V_vand_VV(vs1, v_m30), v_m0f, v_lut);
        pn += 4u; wo += 8u;

        HVX_Vector vs2 = Q6_V_lo_W(p4b);
        hf_tile_vlut64_k4(wo, pn, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs2, 4), v_m30), Q6_V_vand_VV(vs2, v_m30), v_m0f, v_lut);
        pn += 4u; wo += 8u;

        HVX_Vector vs3 = Q6_V_hi_W(p4b);
        hf_tile_vlut64_k4(wo, pn, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs3, 4), v_m30), Q6_V_vand_VV(vs3, v_m30), v_m0f, v_lut);
        pn += 4u; wo += 8u;
    }
}

static inline void hf_hw_unpack_vlut4_2lvl_128_v2(
    uint8_t * __restrict dst_hmx_i8,
    const uint8_t * __restrict src_nib_plane,
    const uint8_t * __restrict src_sf_plane,
    size_t n_groups4,
    HVX_Vector v_lut,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m70 = Q6_Vb_vsplat_R(0x70);
    const size_t g_beg = (n_groups4 * ith) / nth;
    const size_t g_end = (n_groups4 * (ith + 1u)) / nth;
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib_plane + (g_beg << 4);
    const HVX_Vector * __restrict ps = (const HVX_Vector *)src_sf_plane  + g_beg;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_hmx_i8          + (g_beg << 5);

    for (size_t g = g_beg; g < g_end; ++g) {
        HVX_Vector v_sf_raw = *ps++;
        HVX_VectorPair p2  = Q6_W_vshuff_VVR(v_sf_raw, v_sf_raw, -1);
        HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        HVX_VectorPair p4b = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p2), -2);

        HVX_Vector vs0 = Q6_V_lo_W(p4a);
        hf_tile_vlut128_k4(wo, pn, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs0, 4), v_m70), Q6_V_vand_VV(vs0, v_m70), v_m0f, v_lut);
        pn += 4u; wo += 8u;

        HVX_Vector vs1 = Q6_V_hi_W(p4a);
        hf_tile_vlut128_k4(wo, pn, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs1, 4), v_m70), Q6_V_vand_VV(vs1, v_m70), v_m0f, v_lut);
        pn += 4u; wo += 8u;

        HVX_Vector vs2 = Q6_V_lo_W(p4b);
        hf_tile_vlut128_k4(wo, pn, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs2, 4), v_m70), Q6_V_vand_VV(vs2, v_m70), v_m0f, v_lut);
        pn += 4u; wo += 8u;

        HVX_Vector vs3 = Q6_V_hi_W(p4b);
        hf_tile_vlut128_k4(wo, pn, Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs3, 4), v_m70), Q6_V_vand_VV(vs3, v_m70), v_m0f, v_lut);
        pn += 4u; wo += 8u;
    }
}

static inline void hf_hw_unpack_vlut4_2lvl_128_g32_v2(
    uint8_t * __restrict dst_hmx_i8,
    const uint8_t * __restrict src_nib_plane,
    const uint8_t * __restrict src_sf_plane,
    size_t n_groups8,
    HVX_Vector v_lut,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m70 = Q6_Vb_vsplat_R(0x70);
    const size_t g_beg = (n_groups8 * ith) / nth;
    const size_t g_end = (n_groups8 * (ith + 1u)) / nth;
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib_plane + (g_beg << 5);
    const HVX_Vector * __restrict ps = (const HVX_Vector *)src_sf_plane  + g_beg;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_hmx_i8          + (g_beg << 6);

    for (size_t g = g_beg; g < g_end; ++g) {
        HVX_Vector v_sf_raw = *ps++;
        HVX_VectorPair p2  = Q6_W_vshuff_VVR(v_sf_raw, v_sf_raw, -1);
        HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        HVX_VectorPair p4b = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p2), -2);
        HVX_Vector vp_pair[4] = { Q6_V_lo_W(p4a), Q6_V_hi_W(p4a), Q6_V_lo_W(p4b), Q6_V_hi_W(p4b) };
        for (uint32_t pr = 0; pr < 4u; ++pr) {
            HVX_Vector se = Q6_V_vand_VV(Q6_Vh_vasl_VhR(vp_pair[pr], 4), v_m70);
            HVX_Vector so = Q6_V_vand_VV(vp_pair[pr], v_m70);
            hf_tile_vlut128_k4(wo, pn, se, se, v_m0f, v_lut);
            pn += 4u; wo += 8u;
            hf_tile_vlut128_k4(wo, pn, so, so, v_m0f, v_lut);
            pn += 4u; wo += 8u;
        }
    }
}

static inline void hf_hw_unpack_vlut4_mulscale_m4_v2(
    uint8_t * __restrict dst_hmx_i8,
    const uint8_t * __restrict src_nib_plane,
    const uint8_t * __restrict src_sf_plane,
    size_t n_groups4,
    HVX_Vector v_lut16,
    HVX_Vector v_scalelut16,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const size_t g_beg = (n_groups4 * ith) / nth;
    const size_t g_end = (n_groups4 * (ith + 1u)) / nth;
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib_plane + (g_beg << 4);
    const HVX_Vector * __restrict ps = (const HVX_Vector *)src_sf_plane  + g_beg;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_hmx_i8          + (g_beg << 5);

    for (size_t g = g_beg; g < g_end; ++g) {
        HVX_Vector v_sf_raw = *ps++;

        HVX_Vector vu0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_sf_raw, v_m0f), v_scalelut16, 0);
        HVX_Vector vu1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_sf_raw, 4), v_scalelut16, 0);

        HVX_VectorPair a2  = Q6_W_vshuff_VVR(vu0, vu0, -1);
        HVX_VectorPair a4a = Q6_W_vshuff_VVR(Q6_V_lo_W(a2), Q6_V_lo_W(a2), -2);
        HVX_VectorPair a4b = Q6_W_vshuff_VVR(Q6_V_hi_W(a2), Q6_V_hi_W(a2), -2);

        HVX_VectorPair b2  = Q6_W_vshuff_VVR(vu1, vu1, -1);
        HVX_VectorPair b4a = Q6_W_vshuff_VVR(Q6_V_lo_W(b2), Q6_V_lo_W(b2), -2);
        HVX_VectorPair b4b = Q6_W_vshuff_VVR(Q6_V_hi_W(b2), Q6_V_hi_W(b2), -2);

        hf_tile_mulscale_g16(wo, pn, Q6_V_lo_W(a4a), Q6_V_lo_W(b4a), v_m0f, v_lut16); pn += 4u; wo += 8u;
        hf_tile_mulscale_g16(wo, pn, Q6_V_hi_W(a4a), Q6_V_hi_W(b4a), v_m0f, v_lut16); pn += 4u; wo += 8u;
        hf_tile_mulscale_g16(wo, pn, Q6_V_lo_W(a4b), Q6_V_lo_W(b4b), v_m0f, v_lut16); pn += 4u; wo += 8u;
        hf_tile_mulscale_g16(wo, pn, Q6_V_hi_W(a4b), Q6_V_hi_W(b4b), v_m0f, v_lut16); pn += 4u; wo += 8u;
    }
}

static inline void hf_hw_unpack_vlut4_mulscale_m8_g32_v2(
    uint8_t * __restrict dst_hmx_i8,
    const uint8_t * __restrict src_nib_plane,
    const uint8_t * __restrict src_sf_plane,
    size_t n_groups4,
    HVX_Vector v_lut16,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const size_t g_beg = (n_groups4 * ith) / nth;
    const size_t g_end = (n_groups4 * (ith + 1u)) / nth;
    const HVX_Vector * __restrict pn = (const HVX_Vector *)src_nib_plane + (g_beg << 4);
    const HVX_Vector * __restrict ps = (const HVX_Vector *)src_sf_plane  + g_beg;
    HVX_Vector       * __restrict wo = (HVX_Vector *)dst_hmx_i8          + (g_beg << 5);

    for (size_t g = g_beg; g < g_end; ++g) {

        HVX_Vector vu = *ps++;
        HVX_VectorPair p2  = Q6_W_vshuff_VVR(vu, vu, -1);
        HVX_VectorPair p4a = Q6_W_vshuff_VVR(Q6_V_lo_W(p2), Q6_V_lo_W(p2), -2);
        HVX_VectorPair p4b = Q6_W_vshuff_VVR(Q6_V_hi_W(p2), Q6_V_hi_W(p2), -2);

        HVX_Vector u0 = Q6_V_lo_W(p4a);
        hf_tile_mulscale_g16(wo, pn, u0, u0, v_m0f, v_lut16); pn += 4u; wo += 8u;
        HVX_Vector u1 = Q6_V_hi_W(p4a);
        hf_tile_mulscale_g16(wo, pn, u1, u1, v_m0f, v_lut16); pn += 4u; wo += 8u;
        HVX_Vector u2 = Q6_V_lo_W(p4b);
        hf_tile_mulscale_g16(wo, pn, u2, u2, v_m0f, v_lut16); pn += 4u; wo += 8u;
        HVX_Vector u3 = Q6_V_hi_W(p4b);
        hf_tile_mulscale_g16(wo, pn, u3, u3, v_m0f, v_lut16); pn += 4u; wo += 8u;
    }
}

static inline void hf_hw_unpack_vlut16_64_v2(
    uint8_t * __restrict dst_256b_pairs,
    const uint8_t * __restrict src_idx6b,
    size_t n_in_vecs,
    HVX_Vector v_lut16h,
    uint32_t ith,
    uint32_t nth
) {
    const size_t n_pairs = n_in_vecs >> 1;
    const size_t p_beg = (n_pairs * ith) / nth;
    const size_t p_end = (n_pairs * (ith + 1u)) / nth;
    const HVX_Vector * __restrict pin  = (const HVX_Vector *)src_idx6b + p_beg * 2u;
    HVX_Vector       * __restrict pout = (HVX_Vector *)dst_256b_pairs + p_beg * 4u;
    const size_t cnt = p_end - p_beg;

    for (size_t i = 0; i < cnt; ++i) {
        HVX_Vector x0 = pin[2u * i + 0u];
        HVX_Vector x1 = pin[2u * i + 1u];
        HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhI(x0, v_lut16h, 0);
        HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhI(x1, v_lut16h, 0);
        p0 = Q6_Wh_vlut16or_WhVbVhI(p0, x0, v_lut16h, 1);
        p1 = Q6_Wh_vlut16or_WhVbVhI(p1, x1, v_lut16h, 1);
        p0 = Q6_Wh_vlut16or_WhVbVhI(p0, x0, v_lut16h, 2);
        p1 = Q6_Wh_vlut16or_WhVbVhI(p1, x1, v_lut16h, 2);
        p0 = Q6_Wh_vlut16or_WhVbVhI(p0, x0, v_lut16h, 3);
        p1 = Q6_Wh_vlut16or_WhVbVhI(p1, x1, v_lut16h, 3);
        pout[4u * i + 0u] = Q6_V_lo_W(p0);
        pout[4u * i + 1u] = Q6_V_hi_W(p0);
        pout[4u * i + 2u] = Q6_V_lo_W(p1);
        pout[4u * i + 3u] = Q6_V_hi_W(p1);
    }
}

static inline void hf_hw_merge_dual4_to_n2x_v2(
    uint8_t * __restrict dst_hmx_n2x,
    const uint8_t * __restrict src_hi_512b,
    const uint8_t * __restrict src_lo_512b,
    size_t n_tiles,
    uint32_t ith,
    uint32_t nth
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_mf0 = Q6_Vb_vsplat_R(0xF0);
    const size_t n_pairs = n_tiles * 2u;
    const size_t base = (n_pairs * ith) / nth;
    const size_t end  = (n_pairs * (ith + 1u)) / nth;
    const HVX_Vector * __restrict phi  = (const HVX_Vector *)src_hi_512b + base * 2u;
    const HVX_Vector * __restrict plo  = (const HVX_Vector *)src_lo_512b + base * 2u;
    HVX_Vector       * __restrict pout = (HVX_Vector *)dst_hmx_n2x      + base * 4u;
    const size_t cnt = end - base;

    for (size_t i = 0; i < cnt; ++i) {
        HVX_Vector vh0 = phi[2u * i + 0u], vl0 = plo[2u * i + 0u];
        HVX_Vector vh1 = phi[2u * i + 1u], vl1 = plo[2u * i + 1u];
        pout[4u * i + 0u] = Q6_V_vor_VV(Q6_Vh_vasl_VhR(Q6_V_vand_VV(vh0, v_m0f), 4), Q6_V_vand_VV(vl0, v_m0f));
        pout[4u * i + 1u] = Q6_V_vor_VV(Q6_V_vand_VV(vh0, v_mf0), Q6_Vub_vlsr_VubR(vl0, 4));
        pout[4u * i + 2u] = Q6_V_vor_VV(Q6_Vh_vasl_VhR(Q6_V_vand_VV(vh1, v_m0f), 4), Q6_V_vand_VV(vl1, v_m0f));
        pout[4u * i + 3u] = Q6_V_vor_VV(Q6_V_vand_VV(vh1, v_mf0), Q6_Vub_vlsr_VubR(vl1, 4));
    }
}

#endif
