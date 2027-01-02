#ifndef HF_V6X_FFN_PACK_H
#define HF_V6X_FFN_PACK_H

static float       mt_v6x_f16_wf[MT_V6X_MAX_K] __attribute__((aligned(128)));
static float       mt_v6x_f16_wf_max;
static atomic_uint mt_v6x_f16_wf_state;

static void mt_v6x_f16_wf_ready(const mt_v6x_ctx_t *c) {
    unsigned int st = atomic_load_explicit(&mt_v6x_f16_wf_state, memory_order_acquire);
    if (st == 2u) return;
    if (st == 0u && atomic_compare_exchange_strong_explicit(&mt_v6x_f16_wf_state, &st, 1u,
                                                            memory_order_acq_rel, memory_order_acquire)) {
        const HVX_Vector v_abs = Q6_V_vsplat_R(0x7FFFFFFF);
        HVX_Vector m = Q6_V_vzero();
        for (uint32_t k = 0u; k < c->K; k += 64u) {
            HVX_Vector a = mt_v6x_vsplat_f32(1.0f), b = a;
            if (c->eff_wf) {
                a = mt_v6x_load_u(c->eff_wf + k);
                b = mt_v6x_load_u(c->eff_wf + k + 32u);
            }
            const HVX_VectorPair w = Q6_W_vdeal_VVR(b, a, -4);
            *(HVX_Vector *)(mt_v6x_f16_wf + k)       = Q6_V_lo_W(w);
            *(HVX_Vector *)(mt_v6x_f16_wf + k + 32u) = Q6_V_hi_W(w);
            m = Q6_Vw_vmax_VwVw(m, Q6_Vw_vmax_VwVw(Q6_V_vand_VV(a, v_abs), Q6_V_vand_VV(b, v_abs)));
        }
        mt_v6x_f16_wf_max = mt_v6x_bits_to_f32(mt_v6x_hmax_u32(m));
        mt_v6x_syncht();
        atomic_store_explicit(&mt_v6x_f16_wf_state, 2u, memory_order_release);
        return;
    }
    while (atomic_load_explicit(&mt_v6x_f16_wf_state, memory_order_acquire) != 2u) {
        asm volatile("pause(#8)\n" ::: "memory");
    }
}

static inline float mt_v6x_f16_row_energy(const HVX_Vector *x, uint32_t n64) {
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector s0 = Q6_Vqf32_vadd_VsfVsf(z, z), s1 = s0, s2 = s0, s3 = s0;
    for (uint32_t i = 0u; i < n64; i += 2u) {
        const HVX_VectorPair p0 = Q6_W_vshuff_VVR(x[i], z, -2);
        const HVX_VectorPair p1 = Q6_W_vshuff_VVR(x[i + 1u], z, -2);
        const HVX_Vector e0 = Q6_V_lo_W(p0), o0 = Q6_V_hi_W(p0);
        const HVX_Vector e1 = Q6_V_lo_W(p1), o1 = Q6_V_hi_W(p1);
        s0 = Q6_Vqf32_vadd_Vqf32Vqf32(s0, Q6_Vqf32_vmpy_VsfVsf(e0, e0));
        s1 = Q6_Vqf32_vadd_Vqf32Vqf32(s1, Q6_Vqf32_vmpy_VsfVsf(o0, o0));
        s2 = Q6_Vqf32_vadd_Vqf32Vqf32(s2, Q6_Vqf32_vmpy_VsfVsf(e1, e1));
        s3 = Q6_Vqf32_vadd_Vqf32Vqf32(s3, Q6_Vqf32_vmpy_VsfVsf(o1, o1));
    }
    return mt_v6x_hsum_f32(Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(s0, s1), Q6_Vqf32_vadd_Vqf32Vqf32(s2, s3))));
}

#define MT_V6X_F16_ISTAGE(s, d, sw) do {                                        \
        const HVX_VectorPair _w = Q6_W_vshuff_VVR((d), (s), (sw));              \
        (s) = Q6_Vw_vadd_VwVw(Q6_V_lo_W(_w), Q6_V_hi_W(_w));                    \
        (d) = Q6_Vw_vsub_VwVw(Q6_V_lo_W(_w), Q6_V_hi_W(_w));                    \
    } while (0)

static inline __attribute__((always_inline)) void mt_v6x_f16_h32_int(
    HVX_Vector b, HVX_Vector we, HVX_Vector wo, HVX_Vector z, HVX_Vector *ps, HVX_Vector *pd) {
    const HVX_Vector e = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vh_vshuffe_VhVh(b, z), we)));
    const HVX_Vector o = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vh_vshuffo_VhVh(b, z), wo)));
    HVX_Vector s = Q6_Vw_vadd_VwVw(e, o);
    HVX_Vector d = Q6_Vw_vsub_VwVw(e, o);
    MT_V6X_F16_ISTAGE(s, d, 4);
    MT_V6X_F16_ISTAGE(s, d, 8);
    MT_V6X_F16_ISTAGE(s, d, 16);
    MT_V6X_F16_ISTAGE(s, d, 32);
    *ps = s;
    *pd = d;
}

static bool mt_v6x_ffn_pack_rg(mt_v6x_ctx_t *c, uint32_t g, uint32_t ith) {
    const mt_v6x_desc_t *d = c->d;
    const uint32_t K    = c->K;
    const uint32_t row0 = g * 4u;
    const uint32_t nv   = K >> 7;
    const uint32_t row_b = K * 2u;
    const uint8_t *a    = (const uint8_t *)d->a_ptr;
    const bool norm     = (d->pro_mode == MT_V6X_PRO_FUSED_OP70_BF16);
    const uint32_t us   = K + 128u;
    uint8_t    *u8b     = (uint8_t *)mt_v6x_rot_f16[ith];
    HVX_Vector *tmp     = (HVX_Vector *)mt_v6x_rot_f32[ith];
    const HVX_Vector z  = Q6_V_vzero();
    bool hi_dyn = false;

    if (row0 < c->M) mt_v6x_l2fetch_1d(a + (size_t)row0 * row_b, MT_V6X_MIN(4u, c->M - row0) * row_b);
    const uint32_t rown = row0 + 4u * c->env->n_hvx;
    if (rown < c->M) mt_v6x_l2fetch_1d(a + (size_t)rown * row_b, MT_V6X_MIN(4u, c->M - rown) * row_b);

    mt_v6x_f16_wf_ready(c);
    const float wfm = mt_v6x_f16_wf_max;
    if (!(wfm > 1e-6f && wfm < 1e6f)) return false;
    const HVX_Vector *wf = (const HVX_Vector *)mt_v6x_f16_wf;

    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t r = row0 + q;
        HVX_Vector *u = (HVX_Vector *)(u8b + (size_t)q * us);
        if (r >= c->M) {
            for (uint32_t i = 0u; i < nv; ++i) u[i] = z;
            continue;
        }
        const HVX_Vector *x = (const HVX_Vector *)(a + (size_t)r * row_b);
        const float sq = mt_v6x_f16_row_energy(x, nv * 2u);
        if (sq == 0.0f) {
            mt_v6x_row_sa[r] = 0.0f;
            mt_v6x_row_zp[r] = 0u;
            if (c->use_2bank && K >= 1024u) hi_dyn = true;
            for (uint32_t i = 0u; i < nv; ++i) u[i] = z;
            continue;
        }
        float inv_rms = 1.0f;
        if (norm) {
            const float mean = sq * (1.0f / (float)K);
            if (!mt_v6x_isfinite_f32(mean) || !(mean > 0.0f)) return false;
            inv_rms = mt_v6x_rsqrtf_exact(mean + d->op70_eps);
            if (!mt_v6x_isfinite_f32(inv_rms)) return false;
        }

        const uint32_t eb = (mt_v6x_f32_to_bits(32.0f * wfm * wfm * sq) >> 23) & 0xFFu;
        if (eb == 0u || eb == 0xFFu) return false;
        const int32_t e2 = 57 - ((int32_t)eb - 127);
        if (e2 < 0 || e2 > 180) return false;
        const uint32_t e = (uint32_t)e2 >> 1;

        const HVX_Vector v_e = Q6_Vh_vsplat_R((int32_t)(e << 7));
        HVX_Vector vn = Q6_V_vsplat_R(0x7FFFFFFF), vx = Q6_V_vsplat_R((int32_t)0x80000000u);
        for (uint32_t i = 0u; i < nv; ++i) {
            HVX_Vector s0, d0, s1, d1;
            mt_v6x_f16_h32_int(Q6_Vh_vadd_VhVh(x[2u * i], v_e),      wf[4u * i],      wf[4u * i + 1u], z, &s0, &d0);
            mt_v6x_f16_h32_int(Q6_Vh_vadd_VhVh(x[2u * i + 1u], v_e), wf[4u * i + 2u], wf[4u * i + 3u], z, &s1, &d1);
            tmp[4u * i]      = s0;
            tmp[4u * i + 1u] = d0;
            tmp[4u * i + 2u] = s1;
            tmp[4u * i + 3u] = d1;
            vn = Q6_Vw_vmin_VwVw(vn, Q6_Vw_vmin_VwVw(Q6_Vw_vmin_VwVw(s0, d0), Q6_Vw_vmin_VwVw(s1, d1)));
            vx = Q6_Vw_vmax_VwVw(vx, Q6_Vw_vmax_VwVw(Q6_Vw_vmax_VwVw(s0, d0), Q6_Vw_vmax_VwVw(s1, d1)));
        }
        const int32_t mx  = (int32_t)mt_v6x_hmax_u32(vx);
        const int32_t mnn = (int32_t)mt_v6x_hmax_u32(Q6_Vw_vsub_VwVw(z, vn));
        const uint32_t hi = (mx > 0) ? (uint32_t)mx : 0u;
        const uint32_t lo = (mnn > 0) ? (uint32_t)mnn : 0u;
        const uint32_t am = MT_V6X_MAX(hi, lo);
        if (am == 0u) return false;
        const uint32_t nb = 32u - (uint32_t)__builtin_clz(am);
        const uint32_t sh = (nb > 15u) ? (nb - 15u) : 0u;
        const float rng = (float)(hi + lo);
        const float inv = 255.0f / rng;
        int32_t zp = mt_v6x_round_nonneg_i32((float)lo * inv);
        if (zp > 255) zp = 255;

        const int32_t mul = mt_v6x_round_nonneg_i32(16320.0f * mt_v6x_bits_to_f32((127u + sh + 15u) << 23) / rng);
        if (sh > 15u || mul > 32767) return false;

        const float un = mt_v6x_bits_to_f32((127u - e) << 23) * inv_rms;
        mt_v6x_row_sa[r] = rng * (1.0f / 255.0f) * un;
        mt_v6x_row_zp[r] = (uint32_t)zp;
        if (c->use_2bank && ((float)am * un > 40000.0f || (K >= 1024u && (zp < 20 || zp > 235)))) hi_dyn = true;

        const HVX_Vector v_zo = Q6_Vh_vsplat_R(zp * 64);
        const int32_t r_mul = (int32_t)((uint32_t)mul | ((uint32_t)mul << 16));
        for (uint32_t i = 0u; i < nv; ++i) {
            const HVX_Vector h0 = Q6_Vh_vasr_VwVwR_rnd_sat(tmp[4u * i + 1u], tmp[4u * i], (int32_t)sh);
            const HVX_Vector h1 = Q6_Vh_vasr_VwVwR_rnd_sat(tmp[4u * i + 3u], tmp[4u * i + 2u], (int32_t)sh);
            const HVX_Vector t0 = Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhRh_s1_rnd_sat(h0, r_mul), v_zo);
            const HVX_Vector t1 = Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhRh_s1_rnd_sat(h1, r_mul), v_zo);
            u[i] = Q6_Vub_vasr_VhVhR_rnd_sat(t1, t0, 6);
        }
    }
    if (hi_dyn) atomic_store_explicit(&c->tile_exact32[g >> 4], 1u, memory_order_relaxed);

    HVX_Vector *t = (HVX_Vector *)mt_v6x_va_slot_rg(c, g >> 4, g & 15u);
    const HVX_Vector *u0 = (const HVX_Vector *)u8b;
    const HVX_Vector *u1 = (const HVX_Vector *)(u8b + us);
    const HVX_Vector *u2 = (const HVX_Vector *)(u8b + 2u * (size_t)us);
    const HVX_Vector *u3 = (const HVX_Vector *)(u8b + 3u * (size_t)us);
    for (uint32_t i = 0u; i < nv; ++i, t += 64u) {
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(u1[i], u0[i], 1);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(u3[i], u2[i], 1);
        const HVX_VectorPair w01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), 66);
        const HVX_VectorPair w23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), 66);
        t[0]  = Q6_V_lo_W(w01);
        t[16] = Q6_V_hi_W(w01);
        t[32] = Q6_V_lo_W(w23);
        t[48] = Q6_V_hi_W(w23);
    }
    return true;
}

static void mt_v6x_ffn_pack_any(mt_v6x_ctx_t *c, uint32_t g, uint32_t ith) {
    if (!c->f16_pack || !mt_v6x_ffn_pack_rg(c, g, ith)) {
        mt_v6x_pack_one_rg(c, g, ith);
        return;
    }
}

#endif
