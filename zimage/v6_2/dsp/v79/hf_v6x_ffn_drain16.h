#ifndef HF_V6X_FFN_DRAIN16_H
#define HF_V6X_FFN_DRAIN16_H

#define MT_V6X_F16_RELAX      2u
#define MT_V6X_F16_BAN_SLOTS  64u
#define MT_V6X_F16_FED        16u
#define MT_V6X_F16_PACKERS    2u

static const uint16_t mt_v6x_f16_lut[3][64] __attribute__((aligned(128))) = {
    {
        0x0000u, 0u, 0x0039u, 0u, 0x006Fu, 0u, 0x00C4u, 0u,
        0x0194u, 0u, 0x0386u, 0u, 0x06DBu, 0u, 0x0A0Du, 0u,
        0x0E32u, 0u, 0x12D7u, 0u, 0x1694u, 0u, 0x19BBu, 0u,
        0x1DBAu, 0u, 0x2217u, 0u, 0x259Bu, 0u, 0x28A5u, 0u,
        0x2C40u, 0u, 0x2FEEu, 0u, 0x324Bu, 0u, 0x3471u, 0u,
        0x3649u, 0u, 0x381Bu, 0u, 0x388Du, 0u, 0x3883u, 0u,
        0x37C8u, 0u, 0x3569u, 0u, 0x32AAu, 0u, 0x2F94u, 0u,
        0x2A34u, 0u, 0x222Du, 0u, 0x198Au, 0u, 0x109Fu, 0u,
    },
    {
        0x3800u, 0u, 0x3800u, 0u, 0x37FFu, 0u, 0x37FFu, 0u,
        0x37FEu, 0u, 0x37FDu, 0u, 0x37FAu, 0u, 0x37F7u, 0u,
        0x37F1u, 0u, 0x37E5u, 0u, 0x37D4u, 0u, 0x37BEu, 0u,
        0x3792u, 0u, 0x373Fu, 0u, 0x36D2u, 0u, 0x364Bu, 0u,
        0x355Au, 0u, 0x33C3u, 0u, 0x30A6u, 0u, 0x2ABBu, 0u,
        0xABC0u, 0u, 0xB10Fu, 0u, 0xB245u, 0u, 0xB232u, 0u,
        0xB0FDu, 0u, 0xAE2Au, 0u, 0xAABEu, 0u, 0xA6DCu, 0u,
        0xA0D6u, 0u, 0x980Bu, 0u, 0x8E41u, 0u, 0x8493u, 0u,
    },
    {
        0xB3FEu, 0u, 0xB3F8u, 0u, 0xB3F5u, 0u, 0xB3F2u, 0u,
        0xB3ECu, 0u, 0xB3E2u, 0u, 0xB3D6u, 0u, 0xB3C8u, 0u,
        0xB3B0u, 0u, 0xB38Au, 0u, 0xB35Eu, 0u, 0xB32Bu, 0u,
        0xB2D4u, 0u, 0xB250u, 0u, 0xB1BFu, 0u, 0xB125u, 0u,
        0xB039u, 0u, 0xAE17u, 0u, 0xAC03u, 0u, 0xA89Fu, 0u,
        0xA03Eu, 0u, 0x21E4u, 0u, 0x2497u, 0u, 0x2484u, 0u,
        0x22AFu, 0u, 0x1F3Du, 0u, 0x1AF9u, 0u, 0x1651u, 0u,
        0x0F9Cu, 0u, 0x0556u, 0u, 0x00E3u, 0u, 0x0024u, 0u,
    }
};

static const uint8_t mt_v6x_f16_brev5[32] = {
     0u, 16u,  8u, 24u,  4u, 20u, 12u, 28u,  2u, 18u, 10u, 26u,  6u, 22u, 14u, 30u,  1u, 17u,  9u, 25u,  5u, 21u, 13u, 29u,  3u, 19u, 11u, 27u,  7u, 23u, 15u, 31u
};

typedef struct {
    uint32_t r02, r13;
    uint32_t w02, w13;
    uint32_t z02, z13;
    uint32_t zmax;
    uint32_t ok;
} mt_v6x_f16_rg_t;

static mt_v6x_f16_rg_t mt_v6x_f16_rg[MT_V6X_MAX_ROWS / 4u] __attribute__((aligned(32)));

static uint16_t    mt_v6x_f16_mm[MT_V6X_MAX_VC_DEPTH][MT_V6X_MAX_TILES * 4u][64] __attribute__((aligned(128)));
static atomic_uint mt_v6x_f16_sat;
static atomic_uint mt_v6x_f16_fb_units;

static inline HVX_Vector mt_v6x_f16_splat_h(uint32_t h) { return Q6_Vh_vsplat_R((int32_t)h); }

static void mt_v6x_f16_fill_rg(const mt_v6x_ctx_t *c, uint32_t g) {
    const uint32_t row0 = g * 4u;
    if (row0 >= c->M) return;
    mt_v6x_f16_rg_t *e = &mt_v6x_f16_rg[g];
    const uint32_t sh  = 6u + c->f16_relax;
    const int32_t  lim = (int32_t)(32767u >> sh);
    uint32_t hr[4] = { 0u, 0u, 0u, 0u }, hw[4] = { 0u, 0u, 0u, 0u }, hz[4] = { 0u, 0u, 0u, 0u }, zmax = 0u, ok = 1u;
    if (row0 + 4u > c->M) ok = 0u;
    for (uint32_t q = 0u; q < 4u && row0 + q < c->M; ++q) {
        const float sa = mt_v6x_row_sa[row0 + q];
        if (!(sa > 0.0f)) continue;
        if (!(sa >= 1e-4f && sa <= 1e3f)) ok = 0u;
        const int32_t z  = 128 - (int32_t)mt_v6x_row_zp[row0 + q];
        const int32_t az = (z < 0) ? -z : z;
        if (az > lim) { ok = 0u; continue; }
        if ((uint32_t)az > zmax) zmax = (uint32_t)az;
        hr[q] = mt_v6x_f32_to_f16_bits(sa);
        hw[q] = mt_v6x_f32_to_f16_bits(sa * 4.0f);
        hz[q] = (uint32_t)(z * (int32_t)(1u << sh)) & 0xFFFFu;
    }
    e->r02 = hr[0] | (hr[2] << 16); e->r13 = hr[1] | (hr[3] << 16);
    e->w02 = hw[0] | (hw[2] << 16); e->w13 = hw[1] | (hw[3] << 16);
    e->z02 = hz[0] | (hz[2] << 16); e->z13 = hz[1] | (hz[3] << 16);
    e->zmax = zmax;
    e->ok   = ok;

    const uint32_t tile = g >> 4, rg = g & 15u;
    for (uint32_t rb = 0u; rb < c->plan.vc_depth; ++rb) {
        if (rg < 4u) *(HVX_Vector *)mt_v6x_f16_mm[rb][tile * 4u + rg] = Q6_V_vzero();
        for (uint32_t q = 0u; q < 4u && row0 + q < c->M; ++q) {
            mt_v6x_mm_min[rb][row0 + q] =  1e30f;
            mt_v6x_mm_max[rb][row0 + q] = -1e30f;
        }
    }
}

typedef struct {
    HVX_Vector s1a, s1b, z1a, z1b, s3a, s3b, z3a, z3b;
} mt_v6x_f16_col_t;

static inline __attribute__((always_inline)) void mt_v6x_f16_half(
    HVX_Vector a1a, HVX_Vector a1b, HVX_Vector a3a, HVX_Vector a3b,
    const mt_v6x_f16_col_t *k, HVX_Vector v_r, HVX_Vector v_w, HVX_Vector v_z,
    HVX_Vector t0, HVX_Vector t1, HVX_Vector t2,
    HVX_VectorPair *pa, HVX_VectorPair *pb
) {
    const HVX_Vector v_abs = mt_v6x_f16_splat_h(0x7FFFu);
    const HVX_Vector v_44  = Q6_Vb_vsplat_R(44);
    const HVX_Vector vz    = Q6_V_vzero();

    a1a = Q6_Vh_vadd_VhVh_sat(a1a, Q6_Vh_vmpy_VhVh_s1_rnd_sat(k->z1a, v_z));
    a1b = Q6_Vh_vadd_VhVh_sat(a1b, Q6_Vh_vmpy_VhVh_s1_rnd_sat(k->z1b, v_z));
    a3a = Q6_Vh_vadd_VhVh_sat(a3a, Q6_Vh_vmpy_VhVh_s1_rnd_sat(k->z3a, v_z));
    a3b = Q6_Vh_vadd_VhVh_sat(a3b, Q6_Vh_vmpy_VhVh_s1_rnd_sat(k->z3b, v_z));

    const HVX_Vector xa = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
        Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(a1a), k->s1a), v_r));
    const HVX_Vector xb = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
        Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(a1b), k->s1b), v_r));
    const HVX_Vector aa = Q6_V_vand_VV(xa, v_abs);
    const HVX_Vector ab = Q6_V_vand_VV(xb, v_abs);

    const HVX_Vector ix = Q6_Vub_vsub_VubVub_sat(Q6_Vb_vshuffo_VbVb(ab, aa), v_44);
    HVX_VectorPair c2 = Q6_Wh_vlut16_VbVhI(ix, t2, 0);
    HVX_VectorPair c1 = Q6_Wh_vlut16_VbVhI(ix, t1, 0);
    HVX_VectorPair c0 = Q6_Wh_vlut16_VbVhI(ix, t0, 0);
    c2 = Q6_Wh_vlut16or_WhVbVhI(c2, ix, t2, 1);
    c1 = Q6_Wh_vlut16or_WhVbVhI(c1, ix, t1, 1);
    c0 = Q6_Wh_vlut16or_WhVbVhI(c0, ix, t0, 1);

    HVX_Vector ga = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(c2), aa), Q6_V_lo_W(c1));
    HVX_Vector gb = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(c2), ab), Q6_V_hi_W(c1));
    ga = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(ga, aa), Q6_V_lo_W(c0));
    gb = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(gb, ab), Q6_V_hi_W(c0));
    ga = Q6_Vqf16_vsub_Vqf16Vhf(ga, Q6_Vh_vmax_VhVh(xa, vz));
    gb = Q6_Vqf16_vsub_Vqf16Vhf(gb, Q6_Vh_vmax_VhVh(xb, vz));

    const HVX_Vector ua = Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(a3a), k->s3a), v_w);
    const HVX_Vector ub = Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(a3b), k->s3b), v_w);
    *pa = Q6_Wqf32_vmpy_Vqf16Vqf16(ga, ua);
    *pb = Q6_Wqf32_vmpy_Vqf16Vqf16(gb, ub);
}

#define MT_V6X_F16_H32_STAGE(w) do {                                                        \
        const HVX_VectorPair _s = Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4);          \
        (w) = Q6_W_vcombine_VV(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(_s), Q6_V_hi_W(_s)),      \
                               Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(_s), Q6_V_hi_W(_s)));     \
    } while (0)

static inline __attribute__((always_inline)) HVX_VectorPair mt_v6x_f16_h32(HVX_VectorPair w) {
    MT_V6X_F16_H32_STAGE(w);
    MT_V6X_F16_H32_STAGE(w);
    MT_V6X_F16_H32_STAGE(w);
    MT_V6X_F16_H32_STAGE(w);
    MT_V6X_F16_H32_STAGE(w);
    return Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4);
}

static inline __attribute__((always_inline)) HVX_Vector mt_v6x_f16_to_bf16(HVX_Vector qa, HVX_Vector qb) {
    return Q6_Vbf_vcvt_VsfVsf(Q6_Vsf_equals_Vqf32(qb), Q6_Vsf_equals_Vqf32(qa));
}

static inline HVX_Vector mt_v6x_f16_pair_max(HVX_Vector x, HVX_Vector y) {
    const HVX_VectorPair w = Q6_W_vshuff_VVR(y, x, -2);
    return Q6_Vh_vmax_VhVh(Q6_V_lo_W(w), Q6_V_hi_W(w));
}

static inline uint32_t mt_v6x_f16_range_verdict(HVX_Vector v_hi, HVX_Vector v_lo, uint32_t lim_h) {
    HVX_Vector m = Q6_Vub_vmax_VubVub(v_hi, Q6_V_vnot_V(v_lo));
    m = Q6_Vub_vmax_VubVub(m, Q6_V_vror_VR(m, 64));
    m = Q6_Vub_vmax_VubVub(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vub_vmax_VubVub(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vub_vmax_VubVub(m, Q6_V_vror_VR(m, 8));
    m = Q6_Vub_vmax_VubVub(m, Q6_V_vror_VR(m, 4));
    m = Q6_Vub_vmax_VubVub(m, Q6_V_vror_VR(m, 2));
    m = Q6_Vub_vmax_VubVub(m, Q6_V_vror_VR(m, 1));
    const uint32_t top = (uint32_t)Q6_R_vextract_VR(m, 0) & 0xFFu;
    if (top >= 255u) return 2u;
    return (top > 127u + lim_h) ? 1u : 0u;
}

static void mt_v6x_f16_fallback_unit(const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
                                     uint32_t pos, uint32_t sub, bool checked) {
    if (!checked) {
        HVX_Vector v_hi = Q6_V_vzero(), v_lo = Q6_V_vnot_V(Q6_V_vzero());
        const size_t bn = (size_t)j->bn_cur;
        for (uint32_t m = 0u; m < 2u; ++m) {
            const uint8_t *vc = c->vc[j->ring_b][m] + (size_t)pos * bn * 4096u;
            for (size_t t = 0u; t < bn; ++t) {
                for (uint32_t rg = sub; rg < 16u; rg += 4u) {
                    const HVX_Vector h = ((const HVX_Vector *)(vc + t * 4096u))[rg];
                    v_hi = Q6_Vub_vmax_VubVub(v_hi, h);
                    v_lo = Q6_Vub_vmin_VubVub(v_lo, h);
                }
            }
        }
        if (mt_v6x_f16_range_verdict(v_hi, v_lo, 127u) == 2u) {
            atomic_store_explicit(&mt_v6x_f16_sat, 1u, memory_order_relaxed);
        }
    }
    atomic_fetch_add_explicit(&mt_v6x_f16_fb_units, 1u, memory_order_relaxed);
    mt_v6x_drain_ffn_bf16rot_2b(c, j, pos, sub, 16u, 4u);
}

static void mt_v6x_f16_hot_tile(const mt_v6x_ctx_t *c, const uint8_t *p1, const uint8_t *p3,
                                uint32_t rg, uint32_t nb, size_t rm0, float *dst, size_t kh) {
    HVX_Vector r1[4], r3[4], u[4];
    const HVX_Vector s1 = *(const HVX_Vector *)(c->col_sc_sh[0] + nb), w1 = *(const HVX_Vector *)(c->col_ws_sc[0] + nb);
    const HVX_Vector s3 = *(const HVX_Vector *)(c->col_sc_sh[1] + nb), w3 = *(const HVX_Vector *)(c->col_ws_sc[1] + nb);
    HVX_Vector sa[4], dz[4];
    mt_v6x_unpack_tile_rg(p1, rg, false, &r1[0], &r1[1], &r1[2], &r1[3]);
    mt_v6x_unpack_tile_rg(p3, rg, false, &r3[0], &r3[1], &r3[2], &r3[3]);
    for (uint32_t q = 0u; q < 4u; ++q) {
        const float a = mt_v6x_row_sa[rm0 + q];
        sa[q] = mt_v6x_vsplat_f32(a);
        dz[q] = mt_v6x_vsplat_f32(a * (float)(128 - (int32_t)mt_v6x_row_zp[rm0 + q]));
        u[q]  = mt_v6x_dequant_any(r1[q], s1, w1, sa[q], dz[q], false, true);
    }
    mt_v6x_silu_f32_x4(&u[0], &u[1], &u[2], &u[3]);
    for (uint32_t q = 0u; q < 4u; ++q) {
        *(HVX_Vector *)(dst + (size_t)q * kh) =
            Q6_Vsf_vmpy_VsfVsf(u[q], mt_v6x_dequant_any(r3[q], s3, w3, sa[q], dz[q], false, true));
    }
}

static __attribute__((noinline)) void mt_v6x_drain_ffn16(const mt_v6x_ctx_t *c, const mt_v6x_vc_job_t *j,
                                                         uint32_t pos, uint32_t sub) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t tile = (uint32_t)j->tile0 + pos;
    const uint32_t mb   = tile * 64u;
    const uint32_t n0   = (uint32_t)j->n_tile0;
    const uint32_t bn   = (uint32_t)j->bn_cur;
    const uint32_t rb   = (uint32_t)j->ring_b;
    const uint32_t hot0 = c->protob_hot ? (c->N - c->k_hot) : c->N;
    const mt_v6x_f16_rg_t *rgt = &mt_v6x_f16_rg[mb >> 2];

    uint32_t nrg = 0u, zmax = 0u, ok = 1u;
    for (; nrg < 4u; ++nrg) {
        const uint32_t rg = sub + 4u * nrg;
        if (mb + rg * 4u >= c->M) break;
        ok &= rgt[rg].ok;
        if (rgt[rg].zmax > zmax) zmax = rgt[rg].zmax;
    }
    if (nrg == 0u) return;
    if (ok == 0u) {
        mt_v6x_f16_fallback_unit(c, j, pos, sub, false);
        return;
    }

    const uint8_t *vc0 = c->vc[rb][0] + (size_t)pos * bn * 4096u;
    const uint8_t *vc1 = c->vc[rb][1] + (size_t)pos * bn * 4096u;
    uint16_t *out      = (uint16_t *)d->c_ptr;
    const size_t N     = (size_t)c->N;
    const HVX_Vector t0 = *(const HVX_Vector *)mt_v6x_f16_lut[0];
    const HVX_Vector t1 = *(const HVX_Vector *)mt_v6x_f16_lut[1];
    const HVX_Vector t2 = *(const HVX_Vector *)mt_v6x_f16_lut[2];
    const HVX_Vector v80 = Q6_Vb_vsplat_R(0x80);
    HVX_Vector v_hi = Q6_V_vzero(), v_lo = Q6_V_vnot_V(Q6_V_vzero());
    HVX_Vector acc[32];
    for (uint32_t i = 0u; i < 16u; ++i) {
        acc[i]       = Q6_V_vzero();
        acc[16u + i] = Q6_Vh_vsplat_R(0x8000);
    }

    for (uint32_t bj = 0u; bj < bn; bj += 2u) {
        const uint32_t nb0 = (n0 + bj) * 32u;
        const uint8_t *p1  = vc0 + (size_t)bj * 4096u;
        const uint8_t *p3  = vc1 + (size_t)bj * 4096u;
        const HVX_Vector *cs1 = (const HVX_Vector *)(c->f16_s[0] + (size_t)nb0 * 2u);
        const HVX_Vector *cz1 = (const HVX_Vector *)(c->f16_z[0] + (size_t)nb0 * 2u);
        const HVX_Vector *cs3 = (const HVX_Vector *)(c->f16_s[1] + (size_t)nb0 * 2u);
        const HVX_Vector *cz3 = (const HVX_Vector *)(c->f16_z[1] + (size_t)nb0 * 2u);
        mt_v6x_f16_col_t k;
        k.s1a = cs1[0]; k.s1b = cs1[1]; k.z1a = cz1[0]; k.z1b = cz1[1];
        k.s3a = cs3[0]; k.s3b = cs3[1]; k.z3a = cz3[0]; k.z3b = cz3[1];
        const bool hot = (nb0 >= hot0);

        for (uint32_t i = 0u; i < nrg; ++i) {
            const uint32_t rg  = sub + 4u * i;
            const size_t   rm0 = (size_t)mb + rg * 4u;
            const mt_v6x_f16_rg_t *e = &rgt[rg];
            HVX_Vector h1a = ((const HVX_Vector *)p1)[rg];
            HVX_Vector h1b = ((const HVX_Vector *)(p1 + 4096u))[rg];
            HVX_Vector h3a = ((const HVX_Vector *)p3)[rg];
            HVX_Vector h3b = ((const HVX_Vector *)(p3 + 4096u))[rg];
            const HVX_Vector l1a = ((const HVX_Vector *)(p1 + 2048u))[rg];
            const HVX_Vector l1b = ((const HVX_Vector *)(p1 + 6144u))[rg];
            const HVX_Vector l3a = ((const HVX_Vector *)(p3 + 2048u))[rg];
            const HVX_Vector l3b = ((const HVX_Vector *)(p3 + 6144u))[rg];
            v_hi = Q6_Vub_vmax_VubVub(v_hi, Q6_Vub_vmax_VubVub(Q6_Vub_vmax_VubVub(h1a, h1b),
                                                               Q6_Vub_vmax_VubVub(h3a, h3b)));
            v_lo = Q6_Vub_vmin_VubVub(v_lo, Q6_Vub_vmin_VubVub(Q6_Vub_vmin_VubVub(h1a, h1b),
                                                               Q6_Vub_vmin_VubVub(h3a, h3b)));
            if (hot) {
                const size_t kh = (size_t)c->k_hot;
                float *h0 = d->hot_act_f32 + rm0 * kh + (nb0 - hot0);
                uint16_t *z0 = out + rm0 * N + nb0;
                mt_v6x_f16_hot_tile(c, p1, p3, rg, nb0, rm0, h0, kh);
                mt_v6x_f16_hot_tile(c, p1 + 4096u, p3 + 4096u, rg, nb0 + 32u, rm0, h0 + 32u, kh);
                for (uint32_t q = 0u; q < 4u; ++q) *(HVX_Vector *)(z0 + (size_t)q * N) = Q6_V_vzero();
                continue;
            }
            h1a = Q6_V_vxor_VV(h1a, v80); h1b = Q6_V_vxor_VV(h1b, v80);
            h3a = Q6_V_vxor_VV(h3a, v80); h3b = Q6_V_vxor_VV(h3b, v80);

            HVX_VectorPair pa02, pb02, pa13, pb13;
            mt_v6x_f16_half(Q6_Vb_vshuffe_VbVb(h1a, l1a), Q6_Vb_vshuffe_VbVb(h1b, l1b),
                            Q6_Vb_vshuffe_VbVb(h3a, l3a), Q6_Vb_vshuffe_VbVb(h3b, l3b), &k,
                            Q6_V_vsplat_R((int32_t)e->r02), Q6_V_vsplat_R((int32_t)e->w02), Q6_V_vsplat_R((int32_t)e->z02),
                            t0, t1, t2, &pa02, &pb02);
            mt_v6x_f16_half(Q6_Vb_vshuffo_VbVb(h1a, l1a), Q6_Vb_vshuffo_VbVb(h1b, l1b),
                            Q6_Vb_vshuffo_VbVb(h3a, l3a), Q6_Vb_vshuffo_VbVb(h3b, l3b), &k,
                            Q6_V_vsplat_R((int32_t)e->r13), Q6_V_vsplat_R((int32_t)e->w13), Q6_V_vsplat_R((int32_t)e->z13),
                            t0, t1, t2, &pa13, &pb13);

            uint16_t *o0 = out + rm0 * N + nb0;
            pa02 = mt_v6x_f16_h32(pa02); pb02 = mt_v6x_f16_h32(pb02);
            pa13 = mt_v6x_f16_h32(pa13); pb13 = mt_v6x_f16_h32(pb13);
            const HVX_Vector y0 = mt_v6x_f16_to_bf16(Q6_V_lo_W(pa02), Q6_V_lo_W(pb02));
            const HVX_Vector y1 = mt_v6x_f16_to_bf16(Q6_V_lo_W(pa13), Q6_V_lo_W(pb13));
            const HVX_Vector y2 = mt_v6x_f16_to_bf16(Q6_V_hi_W(pa02), Q6_V_hi_W(pb02));
            const HVX_Vector y3 = mt_v6x_f16_to_bf16(Q6_V_hi_W(pa13), Q6_V_hi_W(pb13));
            *(HVX_Vector *)(o0)          = y0;
            *(HVX_Vector *)(o0 + N)      = y1;
            *(HVX_Vector *)(o0 + 2u * N) = y2;
            *(HVX_Vector *)(o0 + 3u * N) = y3;
            HVX_Vector *mx = &acc[i * 4u];
            HVX_Vector *mn = &acc[16u + i * 4u];
            mx[0] = Q6_Vh_vmax_VhVh(mx[0], y0);    mx[1] = Q6_Vh_vmax_VhVh(mx[1], y1);
            mx[2] = Q6_Vh_vmax_VhVh(mx[2], y2);    mx[3] = Q6_Vh_vmax_VhVh(mx[3], y3);
            mn[0] = Q6_Vuh_vmax_VuhVuh(mn[0], y0); mn[1] = Q6_Vuh_vmax_VuhVuh(mn[1], y1);
            mn[2] = Q6_Vuh_vmax_VuhVuh(mn[2], y2); mn[3] = Q6_Vuh_vmax_VuhVuh(mn[3], y3);
        }
    }

    const uint32_t zq    = zmax << (6u + c->f16_relax);
    const uint32_t lc    = ((c->f16_zcap * zq) >> 15) + 1u;
    const uint32_t lim_h = (lc < 32767u) ? ((32767u - lc) >> 8) : 0u;
    const uint32_t verdict = mt_v6x_f16_range_verdict(v_hi, v_lo, lim_h);
    if (verdict != 0u) {
        if (verdict == 2u) atomic_store_explicit(&mt_v6x_f16_sat, 1u, memory_order_relaxed);
        mt_v6x_f16_fallback_unit(c, j, pos, sub, true);
        return;
    }

    const HVX_Vector vs = Q6_Vh_vsplat_R(0x8000);
    for (uint32_t i = 16u; i < 32u; ++i) acc[i] = Q6_V_vxor_VV(acc[i], vs);
    for (uint32_t n = 32u; n > 1u; n >>= 1) {
        for (uint32_t i = 0u; i < n; i += 2u) acc[i >> 1] = mt_v6x_f16_pair_max(acc[i], acc[i + 1u]);
    }
    HVX_Vector *slot = (HVX_Vector *)mt_v6x_f16_mm[rb][tile * 4u + sub];
    *slot = Q6_Vh_vmax_VhVh(*slot, mt_v6x_f16_pair_max(acc[0], acc[0]));
}

static void mt_v6x_f16_tile_minmax(const mt_v6x_ctx_t *c, uint32_t tile, float lo[64], float hi[64]) {
    uint16_t tmp[64] __attribute__((aligned(128)));
    for (uint32_t sub = 0u; sub < 4u; ++sub) {
        HVX_Vector v = Q6_V_vzero();
        for (uint32_t rb = 0u; rb < c->plan.vc_depth; ++rb) {
            v = Q6_Vh_vmax_VhVh(v, *(const HVX_Vector *)mt_v6x_f16_mm[rb][tile * 4u + sub]);
        }
        *(HVX_Vector *)tmp = v;
        asm volatile("" ::: "memory");
        for (uint32_t s = 0u; s < 16u; ++s) {
            const uint32_t r = (sub + 4u * (s >> 2)) * 4u + (s & 3u);
            hi[r] =  mt_v6x_bits_to_f32((uint32_t)tmp[2u * mt_v6x_f16_brev5[s]] << 16);
            lo[r] = -mt_v6x_bits_to_f32((uint32_t)tmp[2u * mt_v6x_f16_brev5[16u + s]] << 16);
        }
    }
}

static const uint8_t *mt_v6x_f16_ban[MT_V6X_F16_BAN_SLOTS];
static uint32_t       mt_v6x_f16_ban_n;

static bool mt_v6x_f16_banned(const uint8_t *w) {
    for (uint32_t i = 0u; i < mt_v6x_f16_ban_n; ++i) {
        if (mt_v6x_f16_ban[i] == w) return true;
    }
    return false;
}

static void mt_v6x_f16_ban_add(const uint8_t *w) {
    if (mt_v6x_f16_ban_n < MT_V6X_F16_BAN_SLOTS) mt_v6x_f16_ban[mt_v6x_f16_ban_n++] = w;
}

static bool mt_v6x_f16_ensure(mt_v6x_wcache_entry_t *e, uint32_t N) {
    if (e->f16_raw && e->f16_cap >= N) return true;
    const size_t one = MT_V6X_ALIGN_UP((size_t)N * 4u, 128u);
    void *raw = malloc(2u * one + 128u);
    if (!raw) return false;
    if (e->f16_raw) free(e->f16_raw);
    const uintptr_t base = MT_V6X_ALIGN_UP((uintptr_t)raw, 128u);
    mt_v6x_dccleaninva_range((const void *)base, 2u * one);
    mt_v6x_syncht();
    e->f16_raw = raw;
    e->f16_s   = (uint16_t *)base;
    e->f16_z   = (int16_t *)(base + one);
    e->f16_cap = N;
    e->valid   = false;
    return true;
}

#endif
