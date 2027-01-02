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
#define HF_A2_LOCKFREE_TARGET_ARCH 81u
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

#include "hf_hwdec_a2_decoders.h"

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

static inline void hf_a2_lf_decode_segment(
    uint32_t weight_fmt, uint8_t *dst_hmx_i8, const uint8_t *src_nib, const uint8_t *src_sf,
    uint32_t n_tiles, const HVX_Vector *lut_p, const HVX_Vector *scalelut_p
) {
    if (weight_fmt == HF_FMT_NF4_2L_KH32 || weight_fmt == HF_FMT_NF4_2L_PROTOB || weight_fmt == 6u) {
        hf_a2_lf_dec_seg_nf4_2l_inplace(dst_hmx_i8, n_tiles >> 2, *lut_p);
        return;
    }
    hf_hwdec_decode_segment(weight_fmt, dst_hmx_i8, src_nib, src_sf, n_tiles, lut_p, scalelut_p);
}

#endif

#ifdef __cplusplus
}
#endif

#endif
