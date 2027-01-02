#ifndef HF_HWDEC_A2_LOCKFREE_H
#define HF_HWDEC_A2_LOCKFREE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "hf_nf4_2l_tensor_format.h"

#if defined(__hexagon__)
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifndef HF_A2_LOCKFREE_TARGET_ARCH
#define HF_A2_LOCKFREE_TARGET_ARCH 79u
#endif

#ifndef HF_A2_PREBAKED_VH_MAGIC
#define HF_A2_PREBAKED_VH_MAGIC    0x48563241u
#define HF_A2_PREBAKED_VH_VERSION  1u
#define HF_A2_F_PREBAKED_VH        (1u << 3)
#define HF_A2_VH_F_HAS_FULL        (1u << 0)
#define HF_A2_VH_F_HAS_KSPLIT2     (1u << 1)
#define HF_A2_VH_F_HAS_SC_WS       (1u << 2)
#define HF_A2_VH_F_PROTOB_SAFE128  (1u << 4)
#endif

#ifndef HF_A2_PREBAKED_VH_HDR_T_DEFINED
#define HF_A2_PREBAKED_VH_HDR_T_DEFINED 1
typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t version;
    uint32_t weight_fmt;
    uint32_t flags;
    uint32_t N;
    uint32_t K;
    uint32_t payload_offset;
    uint32_t total_bytes;

    uint32_t off_vh_full;
    uint32_t off_sc_sh_full;
    uint32_t off_ws_sc_full;
    uint32_t off_wsum_full;

    uint32_t off_vh_ks0;
    uint32_t off_sc_sh_ks0;
    uint32_t off_ws_sc_ks0;
    uint32_t off_wsum_ks0;
    uint32_t off_vh_ks1;
    uint32_t off_sc_sh_ks1;
    uint32_t off_ws_sc_ks1;
    uint32_t off_wsum_ks1;
    uint32_t reserved[12];
} hf_a2_prebaked_vh_hdr_t;
#endif

#if defined(__cplusplus)
static_assert(sizeof(hf_a2_prebaked_vh_hdr_t) == 128u, "hf_a2_prebaked_vh_hdr_t must be 128B");
#else
_Static_assert(sizeof(hf_a2_prebaked_vh_hdr_t) == 128u, "hf_a2_prebaked_vh_hdr_t must be 128B");
#endif

typedef struct {
    bool           valid;
    bool           has_ksplit2;
    bool           protob_safe128;
    const uint8_t *vh_full;
    const float   *sc_sh_full;
    const float   *ws_sc_full;
    const int32_t *wsum_full;
    const uint8_t *vh_ks[2];
    const float   *sc_sh_ks[2];
    const float   *ws_sc_ks[2];
    const int32_t *wsum_ks[2];
    uint32_t       hdr_offset;
    uint32_t       total_bytes;
} hf_a2_prebaked_vh_view_t;

static inline size_t hf_a2_align_up_256(size_t x) {
    return (x + 255u) & ~(size_t)255u;
}

static inline size_t hf_a2_body_bytes_any(uint32_t weight_fmt, uint32_t N, uint32_t K) {
    if (hf_hwdec_is_dualplane_fmt(weight_fmt)) return hf_hwdec_dualplane_body_bytes(weight_fmt, N, K);
    if (hf_nf4_is_1lvl_fmt(weight_fmt))        return hf_nf4_1l_body_bytes(N, K);
    return hf_nf4_2l_body_bytes(N, K);
}

static inline size_t hf_a2_prebaked_vh_trailer_bytes(uint32_t N, bool include_ksplit2) {
    const size_t vh_b = (size_t)(N >> 5) * 512u;
    const size_t fl_b = hf_nf4_align_up_128((size_t)N * sizeof(float));
    const size_t one  = hf_a2_align_up_256(vh_b) + 3u * fl_b;
    return 256u + one + (include_ksplit2 ? (2u * one) : 0u);
}

static inline int8_t hf_a2_mulscale_round_half_up(uint8_t u_scale, int8_t w_base) {
    const int32_t prod = (int32_t)u_scale * (int32_t)w_base;
    int32_t q = (prod + 128) >> 8;
    if (q < -128) q = -128;
    if (q >  127) q =  127;
    return (int8_t)q;
}

static inline bool hf_a2_locate_prebaked_vh(
    const uint8_t *va_b, uint32_t weight_fmt, uint32_t N, uint32_t K, uint32_t size_b,
    const hf_nf4_2l_protob_tail_t *opt_pb_tail, hf_a2_prebaked_vh_view_t *out
) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!va_b || (N & 31u) != 0u || (K & 127u) != 0u) return false;

    const size_t body = hf_a2_body_bytes_any(weight_fmt, N, K);
    size_t hdr_off = 0u;
    bool hinted = false;
    if (opt_pb_tail != NULL) {
        if (((opt_pb_tail->flags & HF_A2_F_PREBAKED_VH) != 0u) && opt_pb_tail->reserved[0] != 0u) {
            hdr_off = body + (size_t)opt_pb_tail->reserved[0];
            hinted  = true;
        } else {
            hdr_off = hf_nf4_align_up_128((size_t)opt_pb_tail->total_bytes);
        }
    } else {
        hdr_off = hf_nf4_align_up_128(body);
    }

    if (size_b == 0u) {
        if (!hinted) return false;
    } else if ((size_t)size_b < hdr_off + sizeof(hf_a2_prebaked_vh_hdr_t)) {
        return false;
    }

    hf_a2_prebaked_vh_hdr_t hdr;
    memcpy(&hdr, va_b + hdr_off, sizeof(hdr));
    if (hdr.magic != HF_A2_PREBAKED_VH_MAGIC || hdr.version != HF_A2_PREBAKED_VH_VERSION) return false;
    if ((hdr.flags & HF_A2_F_PREBAKED_VH) == 0u) return false;
    if (hdr.N != N || hdr.K != K) return false;
    if (hdr.payload_offset != (uint32_t)hdr_off) return false;
    if (size_b != 0u && hdr.total_bytes > size_b) return false;
    if ((hdr.flags & HF_A2_VH_F_HAS_FULL) == 0u || hdr.off_vh_full == 0u) return false;

    const uint8_t *base = va_b + hdr_off;
    const size_t nt_vh  = (size_t)(N >> 5) * 512u;
    const size_t n_f32  = (size_t)N * sizeof(float);
    const size_t avail  = (size_t)hdr.total_bytes - hdr_off;
    if ((size_t)hdr.off_vh_full + nt_vh > avail) return false;
    if (hdr.off_sc_sh_full == 0u || (size_t)hdr.off_sc_sh_full + n_f32 > avail) return false;
    if (hdr.off_ws_sc_full == 0u || (size_t)hdr.off_ws_sc_full + n_f32 > avail) return false;
    if (hdr.off_wsum_full  == 0u || (size_t)hdr.off_wsum_full  + n_f32 > avail) return false;

    out->valid          = true;
    out->protob_safe128 = ((hdr.flags & HF_A2_VH_F_PROTOB_SAFE128) != 0u);
    out->hdr_offset     = (uint32_t)hdr_off;
    out->total_bytes = hdr.total_bytes;
    out->vh_full     = base + hdr.off_vh_full;
    out->sc_sh_full  = (const float *)(base + hdr.off_sc_sh_full);
    out->ws_sc_full  = (const float *)(base + hdr.off_ws_sc_full);
    out->wsum_full   = (const int32_t *)(base + hdr.off_wsum_full);

    if (((hdr.flags & HF_A2_VH_F_HAS_KSPLIT2) != 0u) &&
        hdr.off_vh_ks0 != 0u && hdr.off_vh_ks1 != 0u &&
        (size_t)hdr.off_vh_ks0 + nt_vh <= avail &&
        (size_t)hdr.off_vh_ks1 + nt_vh <= avail &&
        hdr.off_sc_sh_ks0 != 0u && (size_t)hdr.off_sc_sh_ks0 + n_f32 <= avail &&
        hdr.off_ws_sc_ks0 != 0u && (size_t)hdr.off_ws_sc_ks0 + n_f32 <= avail &&
        hdr.off_wsum_ks0  != 0u && (size_t)hdr.off_wsum_ks0  + n_f32 <= avail &&
        hdr.off_sc_sh_ks1 != 0u && (size_t)hdr.off_sc_sh_ks1 + n_f32 <= avail &&
        hdr.off_ws_sc_ks1 != 0u && (size_t)hdr.off_ws_sc_ks1 + n_f32 <= avail &&
        hdr.off_wsum_ks1  != 0u && (size_t)hdr.off_wsum_ks1  + n_f32 <= avail) {
        out->has_ksplit2 = true;
        out->vh_ks[0]    = base + hdr.off_vh_ks0;
        out->sc_sh_ks[0] = (const float *)(base + hdr.off_sc_sh_ks0);
        out->ws_sc_ks[0] = (const float *)(base + hdr.off_ws_sc_ks0);
        out->wsum_ks[0]  = (const int32_t *)(base + hdr.off_wsum_ks0);
        out->vh_ks[1]    = base + hdr.off_vh_ks1;
        out->sc_sh_ks[1] = (const float *)(base + hdr.off_sc_sh_ks1);
        out->ws_sc_ks[1] = (const float *)(base + hdr.off_ws_sc_ks1);
        out->wsum_ks[1]  = (const int32_t *)(base + hdr.off_wsum_ks1);
    }
    return true;
}

#if defined(__hexagon__)

#define HF_A2_LF_VLUT128_K4_HALF(vp0, vp1, wt_base, sf0, sf1, v_m0f, v_lut) do { \
    const HVX_Vector _i0 = Q6_V_vor_VV(Q6_V_vand_VV((vp0), (v_m0f)), (sf0)); \
    const HVX_Vector _i1 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((vp0), 4),   (sf0)); \
    const HVX_Vector _i2 = Q6_V_vor_VV(Q6_V_vand_VV((vp1), (v_m0f)), (sf1)); \
    const HVX_Vector _i3 = Q6_V_vor_VV(Q6_Vub_vlsr_VubR((vp1), 4),   (sf1)); \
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

static inline void hf_a2_lf_tile_vlut128_4sf(
    HVX_Vector *wt, HVX_Vector vp0, HVX_Vector vp1, HVX_Vector vp2, HVX_Vector vp3,
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3,
    HVX_Vector v_m0f, HVX_Vector v_lut
) {
    HF_A2_LF_VLUT128_K4_HALF(vp0, vp1, wt + 0u, s0, s1, v_m0f, v_lut);
    HF_A2_LF_VLUT128_K4_HALF(vp2, vp3, wt + 4u, s2, s3, v_m0f, v_lut);
}

static inline void hf_a2_lf_tile_mulscale_4u(
    HVX_Vector * __restrict wt, HVX_Vector vp0, HVX_Vector vp1, HVX_Vector vp2, HVX_Vector vp3,
    HVX_Vector u0, HVX_Vector u1, HVX_Vector u2, HVX_Vector u3,
    HVX_Vector v_m0f, HVX_Vector v_lut16
) {
    const HVX_Vector b0 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp0, v_m0f), v_lut16, 0);
    const HVX_Vector b1 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp0, 4), v_lut16, 0);
    const HVX_VectorPair p0 = Q6_Wh_vmpy_VubVb(u0, b0);
    const HVX_Vector b2 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp1, v_m0f), v_lut16, 0);
    const HVX_VectorPair p1 = Q6_Wh_vmpy_VubVb(u0, b1);
    const HVX_Vector b3 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp1, 4), v_lut16, 0);

    wt[0] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p0), Q6_V_lo_W(p0));
    const HVX_VectorPair p2 = Q6_Wh_vmpy_VubVb(u1, b2);
    const HVX_Vector b4 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp2, v_m0f), v_lut16, 0);
    wt[1] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p1), Q6_V_lo_W(p1));
    const HVX_VectorPair p3 = Q6_Wh_vmpy_VubVb(u1, b3);
    const HVX_Vector b5 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp2, 4), v_lut16, 0);

    wt[2] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p2), Q6_V_lo_W(p2));
    const HVX_VectorPair p4 = Q6_Wh_vmpy_VubVb(u2, b4);
    const HVX_Vector b6 = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp3, v_m0f), v_lut16, 0);
    wt[3] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p3), Q6_V_lo_W(p3));
    const HVX_VectorPair p5 = Q6_Wh_vmpy_VubVb(u2, b5);
    const HVX_Vector b7 = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp3, 4), v_lut16, 0);

    wt[4] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p4), Q6_V_lo_W(p4));
    const HVX_VectorPair p6 = Q6_Wh_vmpy_VubVb(u3, b6);
    wt[5] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p5), Q6_V_lo_W(p5));
    const HVX_VectorPair p7 = Q6_Wh_vmpy_VubVb(u3, b7);

    wt[6] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p6), Q6_V_lo_W(p6));
    wt[7] = Q6_Vb_vround_VhVh_sat(Q6_V_hi_W(p7), Q6_V_lo_W(p7));
}

static inline void hf_a2_lf_spread_sf4(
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

static __attribute__((noinline)) void hf_a2_lf_dec_seg_nf4_1lvl(
    uint8_t *dst_hmx_i8, const uint8_t *src_nib, uint32_t n_tiles, HVX_Vector v_lut
) {
    if (n_tiles == 0u) return;
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const uint32_t n_pvecs = n_tiles * 4u;
    const uint32_t main_cnt = n_pvecs - 4u;
    const HVX_Vector *pn = (const HVX_Vector *)src_nib;
    HVX_Vector       *wo = (HVX_Vector *)dst_hmx_i8;
    for (uint32_t i = 0u; i < main_cnt; i += 2u) {
        const HVX_Vector vp0 = pn[i + 0u];
        const HVX_Vector vp1 = pn[i + 1u];
        wo[2u * i + 0u] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp0, v_m0f), v_lut, 0);
        wo[2u * i + 1u] = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp0, 4), v_lut, 0);
        wo[2u * i + 2u] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vp1, v_m0f), v_lut, 0);
        wo[2u * i + 3u] = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(vp1, 4), v_lut, 0);
    }
    const HVX_Vector p0 = pn[main_cnt + 0u], p1 = pn[main_cnt + 1u];
    const HVX_Vector p2 = pn[main_cnt + 2u], p3 = pn[main_cnt + 3u];
    asm volatile("" ::: "memory");
    HVX_Vector *wt = wo + 2u * main_cnt;
    wt[0] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(p0, v_m0f), v_lut, 0);
    wt[1] = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(p0, 4), v_lut, 0);
    wt[2] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(p1, v_m0f), v_lut, 0);
    wt[3] = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(p1, 4), v_lut, 0);
    wt[4] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(p2, v_m0f), v_lut, 0);
    wt[5] = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(p2, 4), v_lut, 0);
    wt[6] = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(p3, v_m0f), v_lut, 0);
    wt[7] = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(p3, 4), v_lut, 0);
}

static inline void hf_a2_lf_tile_2l_safe(
    HVX_Vector *wt, const HVX_Vector *pt,
    HVX_Vector vs_tile, HVX_Vector v_m0f, HVX_Vector v_m70, HVX_Vector v_lut
) {
    const HVX_Vector sf0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(vs_tile, 4), v_m70);
    const HVX_Vector sf1 = Q6_V_vand_VV(vs_tile, v_m70);
    const HVX_Vector p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
    asm volatile("" ::: "memory");
    HF_A2_LF_VLUT128_K4_HALF(p0, p1, wt + 0u, sf0, sf0, v_m0f, v_lut);
    HF_A2_LF_VLUT128_K4_HALF(p2, p3, wt + 4u, sf1, sf1, v_m0f, v_lut);
}

static __attribute__((noinline)) void hf_a2_lf_dec_seg_nf4_2l_inplace(
    uint8_t *vb_slice, uint32_t n_groups4, HVX_Vector v_lut
) {
    if (n_groups4 == 0u) return;
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m70 = Q6_Vb_vsplat_R(0x70);
    const HVX_Vector *sg = (const HVX_Vector *)(vb_slice + (size_t)n_groups4 * HF_NF4_2L_GROUP4_INPLACE_OFF);
    HVX_Vector       *wg = (HVX_Vector *)vb_slice;
    uint32_t g = 0u;
    for (; g + 5u <= n_groups4; g += 2u) {
        HVX_Vector a0, a1, a2, a3, b0, b1, b2, b3;
        hf_a2_lf_spread_sf4(sg[16], &a0, &a1, &a2, &a3);
        hf_a2_lf_spread_sf4(sg[33], &b0, &b1, &b2, &b3);
        hf_a2_lf_tile_2l_safe(wg +  0u, sg +  0u, a0, v_m0f, v_m70, v_lut);
        hf_a2_lf_tile_2l_safe(wg +  8u, sg +  4u, a1, v_m0f, v_m70, v_lut);
        hf_a2_lf_tile_2l_safe(wg + 16u, sg +  8u, a2, v_m0f, v_m70, v_lut);
        hf_a2_lf_tile_2l_safe(wg + 24u, sg + 12u, a3, v_m0f, v_m70, v_lut);
        hf_a2_lf_tile_2l_safe(wg + 32u, sg + 17u, b0, v_m0f, v_m70, v_lut);
        hf_a2_lf_tile_2l_safe(wg + 40u, sg + 21u, b1, v_m0f, v_m70, v_lut);
        hf_a2_lf_tile_2l_safe(wg + 48u, sg + 25u, b2, v_m0f, v_m70, v_lut);
        hf_a2_lf_tile_2l_safe(wg + 56u, sg + 29u, b3, v_m0f, v_m70, v_lut);
        sg += 34u; wg += 64u;
    }
    for (; g < n_groups4; ++g) {
        HVX_Vector a0, a1, a2, a3;
        hf_a2_lf_spread_sf4(sg[16], &a0, &a1, &a2, &a3);
        hf_a2_lf_tile_2l_safe(wg +  0u, sg +  0u, a0, v_m0f, v_m70, v_lut);
        hf_a2_lf_tile_2l_safe(wg +  8u, sg +  4u, a1, v_m0f, v_m70, v_lut);
        hf_a2_lf_tile_2l_safe(wg + 16u, sg +  8u, a2, v_m0f, v_m70, v_lut);
        hf_a2_lf_tile_2l_safe(wg + 24u, sg + 12u, a3, v_m0f, v_m70, v_lut);
        sg += 17u; wg += 32u;
    }
}

static __attribute__((noinline)) void hf_a2_lf_dec_seg_free128_g32(
    uint8_t *dst_hmx_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, HVX_Vector v_lut
) {
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m70 = Q6_Vb_vsplat_R(0x70);
    const uint32_t n_grp8 = n_tiles >> 3;
    const uint32_t rem4   = (n_tiles & 4u);
    const HVX_Vector *pn  = (const HVX_Vector *)src_nib;
    const uint8_t    *psf = src_sf;
    HVX_Vector       *wo  = (HVX_Vector *)dst_hmx_i8;

    const uint32_t main_g = (rem4 == 0u && n_grp8 > 0u) ? (n_grp8 - 1u) : n_grp8;
    for (uint32_t g = 0u; g < main_g; ++g) {
        HVX_Vector v_sf;
        memcpy(&v_sf, psf, 128u);
        psf += 128u;
        HVX_Vector rv[4];
        hf_a2_lf_spread_sf4(v_sf, &rv[0], &rv[1], &rv[2], &rv[3]);
        for (uint32_t pr = 0u; pr < 4u; ++pr) {
            const HVX_Vector se = Q6_V_vand_VV(Q6_Vh_vasl_VhR(rv[pr], 4), v_m70);
            const HVX_Vector so = Q6_V_vand_VV(rv[pr], v_m70);
            hf_a2_lf_tile_vlut128_4sf(wo, pn[0], pn[1], pn[2], pn[3], se, se, se, se, v_m0f, v_lut);
            pn += 4u; wo += 8u;
            hf_a2_lf_tile_vlut128_4sf(wo, pn[0], pn[1], pn[2], pn[3], so, so, so, so, v_m0f, v_lut);
            pn += 4u; wo += 8u;
        }
    }
    if (rem4 == 0u && n_grp8 > 0u) {
        HVX_Vector v_sf;
        memcpy(&v_sf, psf, 128u);
        HVX_Vector rv[4];
        hf_a2_lf_spread_sf4(v_sf, &rv[0], &rv[1], &rv[2], &rv[3]);
        for (uint32_t pr = 0u; pr < 3u; ++pr) {
            const HVX_Vector se = Q6_V_vand_VV(Q6_Vh_vasl_VhR(rv[pr], 4), v_m70);
            const HVX_Vector so = Q6_V_vand_VV(rv[pr], v_m70);
            hf_a2_lf_tile_vlut128_4sf(wo, pn[0], pn[1], pn[2], pn[3], se, se, se, se, v_m0f, v_lut);
            pn += 4u; wo += 8u;
            hf_a2_lf_tile_vlut128_4sf(wo, pn[0], pn[1], pn[2], pn[3], so, so, so, so, v_m0f, v_lut);
            pn += 4u; wo += 8u;
        }
        const HVX_Vector se = Q6_V_vand_VV(Q6_Vh_vasl_VhR(rv[3], 4), v_m70);
        const HVX_Vector so = Q6_V_vand_VV(rv[3], v_m70);
        hf_a2_lf_tile_vlut128_4sf(wo, pn[0], pn[1], pn[2], pn[3], se, se, se, se, v_m0f, v_lut);
        pn += 4u; wo += 8u;
        const HVX_Vector p0 = pn[0], p1 = pn[1], p2 = pn[2], p3 = pn[3];
        asm volatile("" ::: "memory");
        hf_a2_lf_tile_vlut128_4sf(wo, p0, p1, p2, p3, so, so, so, so, v_m0f, v_lut);
    } else if (rem4 != 0u) {
        uint8_t sf_pad[128] __attribute__((aligned(128)));
        memset(sf_pad, 0, 128u);
        memcpy(sf_pad, psf, 64u);
        HVX_Vector rv[4];
        hf_a2_lf_spread_sf4(*(const HVX_Vector *)sf_pad, &rv[0], &rv[1], &rv[2], &rv[3]);
        const HVX_Vector se0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(rv[0], 4), v_m70);
        const HVX_Vector so0 = Q6_V_vand_VV(rv[0], v_m70);
        hf_a2_lf_tile_vlut128_4sf(wo, pn[0], pn[1], pn[2], pn[3], se0, se0, se0, se0, v_m0f, v_lut);
        pn += 4u; wo += 8u;
        hf_a2_lf_tile_vlut128_4sf(wo, pn[0], pn[1], pn[2], pn[3], so0, so0, so0, so0, v_m0f, v_lut);
        pn += 4u; wo += 8u;
        const HVX_Vector se1 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(rv[1], 4), v_m70);
        const HVX_Vector so1 = Q6_V_vand_VV(rv[1], v_m70);
        hf_a2_lf_tile_vlut128_4sf(wo, pn[0], pn[1], pn[2], pn[3], se1, se1, se1, se1, v_m0f, v_lut);
        pn += 4u; wo += 8u;
        const HVX_Vector p0 = pn[0], p1 = pn[1], p2 = pn[2], p3 = pn[3];
        asm volatile("" ::: "memory");
        hf_a2_lf_tile_vlut128_4sf(wo, p0, p1, p2, p3, so1, so1, so1, so1, v_m0f, v_lut);
    }
}

static __attribute__((noinline)) void hf_a2_lf_dec_seg_free128_g16(
    uint8_t *dst_hmx_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, HVX_Vector v_lut
) {
    const uint32_t n_grp4 = n_tiles >> 2;
    if (n_grp4 == 0u) return;
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m70 = Q6_Vb_vsplat_R(0x70);
    const HVX_Vector *pn = (const HVX_Vector *)src_nib;
    const HVX_Vector *ps = (const HVX_Vector *)src_sf;
    HVX_Vector       *wo = (HVX_Vector *)dst_hmx_i8;

    for (uint32_t g = 0u; g + 1u < n_grp4; ++g) {
        HVX_Vector s0, s1, s2, s3;
        hf_a2_lf_spread_sf4(*ps++, &s0, &s1, &s2, &s3);
        const HVX_Vector a0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(s0, 4), v_m70), a1 = Q6_V_vand_VV(s0, v_m70);
        const HVX_Vector b0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(s1, 4), v_m70), b1 = Q6_V_vand_VV(s1, v_m70);
        const HVX_Vector c0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(s2, 4), v_m70), c1 = Q6_V_vand_VV(s2, v_m70);
        const HVX_Vector d0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(s3, 4), v_m70), d1 = Q6_V_vand_VV(s3, v_m70);
        hf_a2_lf_tile_vlut128_4sf(wo +  0u, pn[ 0], pn[ 1], pn[ 2], pn[ 3], a0, a0, a1, a1, v_m0f, v_lut);
        hf_a2_lf_tile_vlut128_4sf(wo +  8u, pn[ 4], pn[ 5], pn[ 6], pn[ 7], b0, b0, b1, b1, v_m0f, v_lut);
        hf_a2_lf_tile_vlut128_4sf(wo + 16u, pn[ 8], pn[ 9], pn[10], pn[11], c0, c0, c1, c1, v_m0f, v_lut);
        hf_a2_lf_tile_vlut128_4sf(wo + 24u, pn[12], pn[13], pn[14], pn[15], d0, d0, d1, d1, v_m0f, v_lut);
        pn += 16u; wo += 32u;
    }
    HVX_Vector s0, s1, s2, s3;
    hf_a2_lf_spread_sf4(*ps, &s0, &s1, &s2, &s3);
    const HVX_Vector a0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(s0, 4), v_m70), a1 = Q6_V_vand_VV(s0, v_m70);
    const HVX_Vector b0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(s1, 4), v_m70), b1 = Q6_V_vand_VV(s1, v_m70);
    const HVX_Vector c0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(s2, 4), v_m70), c1 = Q6_V_vand_VV(s2, v_m70);
    const HVX_Vector d0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(s3, 4), v_m70), d1 = Q6_V_vand_VV(s3, v_m70);
    hf_a2_lf_tile_vlut128_4sf(wo +  0u, pn[ 0], pn[ 1], pn[ 2], pn[ 3], a0, a0, a1, a1, v_m0f, v_lut);
    hf_a2_lf_tile_vlut128_4sf(wo +  8u, pn[ 4], pn[ 5], pn[ 6], pn[ 7], b0, b0, b1, b1, v_m0f, v_lut);
    hf_a2_lf_tile_vlut128_4sf(wo + 16u, pn[ 8], pn[ 9], pn[10], pn[11], c0, c0, c1, c1, v_m0f, v_lut);
    const HVX_Vector p0 = pn[12], p1 = pn[13], p2 = pn[14], p3 = pn[15];
    asm volatile("" ::: "memory");
    hf_a2_lf_tile_vlut128_4sf(wo + 24u, p0, p1, p2, p3, d0, d0, d1, d1, v_m0f, v_lut);
}

static __attribute__((noinline)) void hf_a2_lf_dec_seg_free128_g8(
    uint8_t *dst_hmx_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, HVX_Vector v_lut
) {
    const uint32_t n_grp2 = n_tiles >> 1;
    if (n_grp2 == 0u) return;
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v_m70 = Q6_Vb_vsplat_R(0x70);
    const HVX_Vector *pn = (const HVX_Vector *)src_nib;
    const HVX_Vector *ps = (const HVX_Vector *)src_sf;
    HVX_Vector       *wo = (HVX_Vector *)dst_hmx_i8;

    for (uint32_t g = 0u; g + 1u < n_grp2; ++g) {
        HVX_Vector s0, s1, s2, s3;
        hf_a2_lf_spread_sf4(*ps++, &s0, &s1, &s2, &s3);
        hf_a2_lf_tile_vlut128_4sf(wo + 0u, pn[0], pn[1], pn[2], pn[3],
                                  Q6_V_vand_VV(Q6_Vh_vasl_VhR(s0, 4), v_m70), Q6_V_vand_VV(s0, v_m70),
                                  Q6_V_vand_VV(Q6_Vh_vasl_VhR(s1, 4), v_m70), Q6_V_vand_VV(s1, v_m70),
                                  v_m0f, v_lut);
        hf_a2_lf_tile_vlut128_4sf(wo + 8u, pn[4], pn[5], pn[6], pn[7],
                                  Q6_V_vand_VV(Q6_Vh_vasl_VhR(s2, 4), v_m70), Q6_V_vand_VV(s2, v_m70),
                                  Q6_V_vand_VV(Q6_Vh_vasl_VhR(s3, 4), v_m70), Q6_V_vand_VV(s3, v_m70),
                                  v_m0f, v_lut);
        pn += 8u; wo += 16u;
    }
    HVX_Vector s0, s1, s2, s3;
    hf_a2_lf_spread_sf4(*ps, &s0, &s1, &s2, &s3);
    hf_a2_lf_tile_vlut128_4sf(wo + 0u, pn[0], pn[1], pn[2], pn[3],
                              Q6_V_vand_VV(Q6_Vh_vasl_VhR(s0, 4), v_m70), Q6_V_vand_VV(s0, v_m70),
                              Q6_V_vand_VV(Q6_Vh_vasl_VhR(s1, 4), v_m70), Q6_V_vand_VV(s1, v_m70),
                              v_m0f, v_lut);
    const HVX_Vector p0 = pn[4], p1 = pn[5], p2 = pn[6], p3 = pn[7];
    asm volatile("" ::: "memory");
    hf_a2_lf_tile_vlut128_4sf(wo + 8u, p0, p1, p2, p3,
                              Q6_V_vand_VV(Q6_Vh_vasl_VhR(s2, 4), v_m70), Q6_V_vand_VV(s2, v_m70),
                              Q6_V_vand_VV(Q6_Vh_vasl_VhR(s3, 4), v_m70), Q6_V_vand_VV(s3, v_m70),
                              v_m0f, v_lut);
}

static __attribute__((noinline)) void hf_a2_lf_dec_seg_mulscale8_g32(
    uint8_t *dst_hmx_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, HVX_Vector v_lut16
) {
    const uint32_t n_grp4 = n_tiles >> 2;
    if (n_grp4 == 0u) return;
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector *pn = (const HVX_Vector *)src_nib;
    const HVX_Vector *ps = (const HVX_Vector *)src_sf;
    HVX_Vector       *wo = (HVX_Vector *)dst_hmx_i8;

    for (uint32_t g = 0u; g + 1u < n_grp4; ++g) {
        HVX_Vector u0, u1, u2, u3;
        hf_a2_lf_spread_sf4(*ps++, &u0, &u1, &u2, &u3);
        hf_a2_lf_tile_mulscale_4u(wo +  0u, pn[ 0], pn[ 1], pn[ 2], pn[ 3], u0, u0, u0, u0, v_m0f, v_lut16);
        hf_a2_lf_tile_mulscale_4u(wo +  8u, pn[ 4], pn[ 5], pn[ 6], pn[ 7], u1, u1, u1, u1, v_m0f, v_lut16);
        hf_a2_lf_tile_mulscale_4u(wo + 16u, pn[ 8], pn[ 9], pn[10], pn[11], u2, u2, u2, u2, v_m0f, v_lut16);
        hf_a2_lf_tile_mulscale_4u(wo + 24u, pn[12], pn[13], pn[14], pn[15], u3, u3, u3, u3, v_m0f, v_lut16);
        pn += 16u; wo += 32u;
    }
    HVX_Vector u0, u1, u2, u3;
    hf_a2_lf_spread_sf4(*ps, &u0, &u1, &u2, &u3);
    hf_a2_lf_tile_mulscale_4u(wo +  0u, pn[ 0], pn[ 1], pn[ 2], pn[ 3], u0, u0, u0, u0, v_m0f, v_lut16);
    hf_a2_lf_tile_mulscale_4u(wo +  8u, pn[ 4], pn[ 5], pn[ 6], pn[ 7], u1, u1, u1, u1, v_m0f, v_lut16);
    hf_a2_lf_tile_mulscale_4u(wo + 16u, pn[ 8], pn[ 9], pn[10], pn[11], u2, u2, u2, u2, v_m0f, v_lut16);
    const HVX_Vector p0 = pn[12], p1 = pn[13], p2 = pn[14], p3 = pn[15];
    asm volatile("" ::: "memory");
    hf_a2_lf_tile_mulscale_4u(wo + 24u, p0, p1, p2, p3, u3, u3, u3, u3, v_m0f, v_lut16);
}

static __attribute__((noinline)) void hf_a2_lf_dec_seg_mulscale8_g16(
    uint8_t *dst_hmx_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, HVX_Vector v_lut16
) {
    const uint32_t n_grp2 = n_tiles >> 1;
    if (n_grp2 == 0u) return;
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector *pn = (const HVX_Vector *)src_nib;
    const HVX_Vector *ps = (const HVX_Vector *)src_sf;
    HVX_Vector       *wo = (HVX_Vector *)dst_hmx_i8;

    for (uint32_t g = 0u; g + 1u < n_grp2; ++g) {
        HVX_Vector u0, u1, u2, u3;
        hf_a2_lf_spread_sf4(*ps++, &u0, &u1, &u2, &u3);
        hf_a2_lf_tile_mulscale_4u(wo + 0u, pn[0], pn[1], pn[2], pn[3], u0, u0, u1, u1, v_m0f, v_lut16);
        hf_a2_lf_tile_mulscale_4u(wo + 8u, pn[4], pn[5], pn[6], pn[7], u2, u2, u3, u3, v_m0f, v_lut16);
        pn += 8u; wo += 16u;
    }
    HVX_Vector u0, u1, u2, u3;
    hf_a2_lf_spread_sf4(*ps, &u0, &u1, &u2, &u3);
    hf_a2_lf_tile_mulscale_4u(wo + 0u, pn[0], pn[1], pn[2], pn[3], u0, u0, u1, u1, v_m0f, v_lut16);
    const HVX_Vector p0 = pn[4], p1 = pn[5], p2 = pn[6], p3 = pn[7];
    asm volatile("" ::: "memory");
    hf_a2_lf_tile_mulscale_4u(wo + 8u, p0, p1, p2, p3, u2, u2, u3, u3, v_m0f, v_lut16);
}

static inline void hf_a2_lf_dec_mulscale4_g8_main(
    HVX_Vector * __restrict wo, const HVX_Vector * __restrict pn,
    const HVX_Vector * __restrict ps, uint32_t main_g,
    HVX_Vector v_m0f, HVX_Vector v_lut16, HVX_Vector v_scalelut16
) {
    for (uint32_t g = 0u; g < main_g; ++g) {
        const HVX_Vector v_raw = ps[g];
        const HVX_Vector vu_ev = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_raw, v_m0f), v_scalelut16, 0);
        const HVX_Vector vu_od = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_raw, 4), v_scalelut16, 0);
        HVX_Vector e0, e1, e2, e3, o0, o1, o2, o3;
        hf_a2_lf_spread_sf4(vu_ev, &e0, &e1, &e2, &e3);
        hf_a2_lf_spread_sf4(vu_od, &o0, &o1, &o2, &o3);
        hf_a2_lf_tile_mulscale_4u(wo + 0u, pn[0], pn[1], pn[2], pn[3], e0, o0, e1, o1, v_m0f, v_lut16);
        hf_a2_lf_tile_mulscale_4u(wo + 8u, pn[4], pn[5], pn[6], pn[7], e2, o2, e3, o3, v_m0f, v_lut16);
        pn += 8u; wo += 16u;
    }
}

static __attribute__((noinline)) void hf_a2_lf_dec_seg_mulscale4_g8(
    uint8_t *dst_hmx_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, HVX_Vector v_lut16, HVX_Vector v_scalelut16
) {
    const uint32_t n_grp2 = n_tiles >> 1;
    if (n_grp2 == 0u) return;
    const HVX_Vector v_m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector *pn = (const HVX_Vector *)src_nib;
    const HVX_Vector *ps = (const HVX_Vector *)src_sf;
    HVX_Vector       *wo = (HVX_Vector *)dst_hmx_i8;
    const uint32_t main_g = n_grp2 - 1u;

    if (main_g > 0u) {
        hf_a2_lf_dec_mulscale4_g8_main(wo, pn, ps, main_g, v_m0f, v_lut16, v_scalelut16);
        pn += (size_t)main_g * 8u;
        ps += main_g;
        wo += (size_t)main_g * 16u;
    }
    const HVX_Vector v_raw = *ps;
    const HVX_Vector vu_ev = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(v_raw, v_m0f), v_scalelut16, 0);
    const HVX_Vector vu_od = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(v_raw, 4), v_scalelut16, 0);
    HVX_Vector e0, e1, e2, e3, o0, o1, o2, o3;
    hf_a2_lf_spread_sf4(vu_ev, &e0, &e1, &e2, &e3);
    hf_a2_lf_spread_sf4(vu_od, &o0, &o1, &o2, &o3);
    hf_a2_lf_tile_mulscale_4u(wo + 0u, pn[0], pn[1], pn[2], pn[3], e0, o0, e1, o1, v_m0f, v_lut16);
    const HVX_Vector p0 = pn[4], p1 = pn[5], p2 = pn[6], p3 = pn[7];
    asm volatile("" ::: "memory");
    hf_a2_lf_tile_mulscale_4u(wo + 8u, p0, p1, p2, p3, e2, o2, e3, o3, v_m0f, v_lut16);
}

static inline void hf_a2_lf_decode_segment(
    uint32_t weight_fmt, uint8_t *dst_hmx_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, HVX_Vector v_lut, HVX_Vector v_scalelut
) {
    switch (weight_fmt) {
    case HF_FMT_NF4_VLUT32:
    case 5u:
        hf_a2_lf_dec_seg_nf4_1lvl(dst_hmx_i8, src_nib, n_tiles, v_lut);
        break;
    case HF_FMT_NF4_2L_KH32:
    case HF_FMT_NF4_2L_PROTOB:
    case 6u:
        hf_a2_lf_dec_seg_nf4_2l_inplace(dst_hmx_i8, n_tiles >> 2, v_lut);
        break;
    case HF_FMT_HWDEC_FREE128_G32:
        hf_a2_lf_dec_seg_free128_g32(dst_hmx_i8, src_nib, src_sf, n_tiles, v_lut);
        break;
    case HF_FMT_HWDEC_FREE128_G16:
        hf_a2_lf_dec_seg_free128_g16(dst_hmx_i8, src_nib, src_sf, n_tiles, v_lut);
        break;
    case HF_FMT_HWDEC_FREE128_G8:
        hf_a2_lf_dec_seg_free128_g8(dst_hmx_i8, src_nib, src_sf, n_tiles, v_lut);
        break;
    case HF_FMT_HWDEC_MULSCALE8_G32:
        hf_a2_lf_dec_seg_mulscale8_g32(dst_hmx_i8, src_nib, src_sf, n_tiles, v_lut);
        break;
    case HF_FMT_HWDEC_MULSCALE8_G16:
        hf_a2_lf_dec_seg_mulscale8_g16(dst_hmx_i8, src_nib, src_sf, n_tiles, v_lut);
        break;
    case HF_FMT_HWDEC_MULSCALE4_G8:
        hf_a2_lf_dec_seg_mulscale4_g8(dst_hmx_i8, src_nib, src_sf, n_tiles, v_lut, v_scalelut);
        break;
    default:
        break;
    }
}

#endif

#ifdef __cplusplus
}
#endif

#endif
