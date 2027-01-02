#ifndef HF_KERNELS_FRONT_A_H
#define HF_KERNELS_FRONT_A_H

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_hw_primitives.h"
#include "hextriton_gen_policy.h"
#include "hf_lut_v2_proto.h"

#define HF_PROD_V2_RING3_ENABLED 1u

#define HF_MAX_W         8u
#define HF_MAX_K_SCR     12288u
#define HF_MAX_M_STRIP   1792u
#define HF_MAX_BM_64     (HF_MAX_M_STRIP / 64u)
#define HF_MAX_BM_32     24u

static float    hf_f32_row[HF_MAX_W][HF_MAX_K_SCR]        __attribute__((aligned(128)));
static uint8_t  hf_u8_rg[HF_MAX_W][4u][HF_MAX_K_SCR]      __attribute__((aligned(128)));
static uint8_t  hf_u8_rg_lo[HF_MAX_W][4u][HF_MAX_K_SCR]   __attribute__((aligned(128)));
static float    hf_strip_sa[2u][4u][HF_MAX_M_STRIP]       __attribute__((aligned(128)));
static uint32_t hf_strip_zp[2u][4u][HF_MAX_M_STRIP]       __attribute__((aligned(128)));

static inline size_t hf_stagger_2k(size_t sz, bool enable) {
    if (!enable || sz == 0u) return sz;
    return ((sz & 2048u) == 0u) ? (sz + 2048u) : sz;
}

static inline void hf_copy_b_1d(hf_env_t *env, uint32_t ith, uint32_t nth,
                                uint8_t *dst, const uint8_t *src, size_t total,
                                bool use_dma, bool use_extra) {
    if (use_dma && env->dma_copy_1d) {
        (void)env->dma_copy_1d(env, ith, nth, dst, src, total, use_extra);
        return;
    }
    const size_t nv = total >> 7;
    const HVX_Vector *s = (const HVX_Vector *)src;
    HVX_Vector *d = (HVX_Vector *)dst;
    for (size_t i = ith; i < nv; i += nth) d[i] = s[i];
}

static inline void hf_copy_b_chain(hf_env_t *env, uint32_t ith, uint32_t nth,
                                   const hf_dma_seg_t *segs, uint32_t n_segs,
                                   bool use_dma, bool use_extra) {
    if (!segs || !n_segs) return;
    if (use_dma && env->dma_copy_chain) {
        (void)env->dma_copy_chain(env, ith, nth, segs, n_segs, use_extra);
        return;
    }
    for (uint32_t si = 0u; si < n_segs; ++si) {
        if (segs[si].bytes) {
            hf_copy_b_1d(env, ith, nth, segs[si].dst, segs[si].src, segs[si].bytes, use_dma, use_extra);
        }
    }
}

static inline size_t hf_vtcm_safe_limit(size_t vtcm_size) {
    return (vtcm_size >= (8192u * 1024u)) ? (vtcm_size - 16384u) : vtcm_size;
}

typedef struct {
    hf_env_t       *env;
    const float    *a_f32;
    const uint16_t *a_f16;
    const float    *row_scale;
    const uint8_t  *b_ptr;
    float          *c_f32;
    uint16_t       *c_f16;
    uint8_t        *vtcm_s;
    __fp16         *vtcm_b, *vtcm_b_pf;
    __fp16         *vtcm_a;
    __fp16         *vtcm_c;
    uint32_t        M, N, K, mt, nt, kt;
    uint32_t        m0, bm, n0, bn;
    uint32_t        pf_n0, pf_bn;
    uint32_t        pack_g0, pack_g1;
    float           inv_a_scale;
    float           out_scale;
    bool            a_is_f16;
    bool            c_is_f16;
    bool            c_is_bf16;
    bool            use_dma;
    bool            use_swap;
} hf_fp16_ctx_t;

static void hf_dma_b_f16(uint32_t ith, uint32_t nth, void *arg) {
    hf_fp16_ctx_t *s = (hf_fp16_ctx_t *)arg;
    const uint8_t *src = s->b_ptr + (size_t)s->pf_n0 * s->kt * 2048u;
    const size_t total = (size_t)s->pf_bn * s->kt * 2048u;
    hf_copy_b_1d(s->env, ith, nth, (uint8_t *)s->vtcm_b_pf, src, total, true, true);
}

static void hf_hvx_load_b_f16(uint32_t ith, uint32_t nth, void *arg) {
    hf_fp16_ctx_t *s = (hf_fp16_ctx_t *)arg;
    const uint8_t *src = s->b_ptr + (size_t)s->n0 * s->kt * 2048u;
    const size_t total = (size_t)s->bn * s->kt * 2048u;
    hf_copy_b_1d(s->env, ith, nth, (uint8_t *)s->vtcm_b, src, total, s->use_dma, false);
}

static void hf_hvx_pack_a_f16(uint32_t ith, uint32_t nth, void *arg) {
    hf_fp16_ctx_t *s = (hf_fp16_ctx_t *)arg;
    const HVX_Vector v_inv = hf_vsplat_f32(s->inv_a_scale);
    const uint32_t g_beg = s->pack_g0;
    const uint32_t g_end = s->pack_g1;
    if (s->a_is_f16) {
        const uint8_t *a_lo = (const uint8_t *)s->a_f16;
        const uint8_t *a_hi = a_lo + (size_t)s->M * s->K * 2u;
        const uint32_t row_b = s->K * 2u;
        const bool k_mult64  = ((s->K & 63u) == 0u);
        for (uint32_t g = g_beg + ith; g < g_end; g += nth) {
            const uint32_t bi = g >> 4, r = g & 15u;
            const uint32_t r0 = (s->m0 + bi) * 32u;
            const uint32_t re = r0 + 2u * r, ro = re + 1u;
            const uint16_t *p0 = (re < s->M) ? (s->a_f16 + (size_t)re * s->K) : NULL;
            const uint16_t *p1 = (ro < s->M) ? (s->a_f16 + (size_t)ro * s->K) : NULL;
            if (row_b <= 8192u && (g + nth < g_end)) {
                const uint32_t gn = g + nth;
                const uint32_t ren = (s->m0 + (gn >> 4)) * 32u + 2u * (gn & 15u);
                if (ren + 1u < s->M) {
                    hf_l2fetch_1d(s->a_f16 + (size_t)ren * s->K, row_b * 2u);
                } else if (ren < s->M) {
                    hf_l2fetch_1d(s->a_f16 + (size_t)ren * s->K, row_b);
                }
            }
            if (k_mult64) {
                for (uint32_t k = 0u; k < s->kt; k += 2u) {
                    HVX_VectorPair e01 = p0 ? hf_seq_f16_to_f32pair(hf_load_u(p0 + k * 32u))
                                            : Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
                    HVX_VectorPair o01 = p1 ? hf_seq_f16_to_f32pair(hf_load_u(p1 + k * 32u))
                                            : Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
                    HVX_Vector *tile0 = (HVX_Vector *)(s->vtcm_a + ((size_t)bi * s->kt + k) * 1024u);
                    HVX_Vector *tile1 = (HVX_Vector *)(s->vtcm_a + ((size_t)bi * s->kt + k + 1u) * 1024u);
                    tile0[r] = hf_f32pair_to_hmx_f16(
                        Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(e01), v_inv),
                        Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(o01), v_inv));
                    tile1[r] = hf_f32pair_to_hmx_f16(
                        Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(e01), v_inv),
                        Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(o01), v_inv));
                }
            } else {
                uint32_t k = 0u;
                for (; k + 1u < s->kt; k += 2u) {
                    HVX_VectorPair e01 = p0 ? hf_seq_f16_to_f32pair(hf_load_u_bounded(p0 + k * 32u, 128u, a_lo, a_hi))
                                            : Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
                    HVX_VectorPair o01 = p1 ? hf_seq_f16_to_f32pair(hf_load_u_bounded(p1 + k * 32u, 128u, a_lo, a_hi))
                                            : Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
                    HVX_Vector *tile0 = (HVX_Vector *)(s->vtcm_a + ((size_t)bi * s->kt + k) * 1024u);
                    HVX_Vector *tile1 = (HVX_Vector *)(s->vtcm_a + ((size_t)bi * s->kt + k + 1u) * 1024u);
                    tile0[r] = hf_f32pair_to_hmx_f16(
                        Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(e01), v_inv),
                        Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(o01), v_inv));
                    tile1[r] = hf_f32pair_to_hmx_f16(
                        Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(e01), v_inv),
                        Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(o01), v_inv));
                }
                if (k < s->kt) {
                    HVX_Vector f0 = p0 ? Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(hf_seq_f16_to_f32pair(hf_load_u_bounded(p0 + k * 32u, 64u, a_lo, a_hi))), v_inv)
                                       : Q6_V_vzero();
                    HVX_Vector f1 = p1 ? Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(hf_seq_f16_to_f32pair(hf_load_u_bounded(p1 + k * 32u, 64u, a_lo, a_hi))), v_inv)
                                       : Q6_V_vzero();
                    HVX_Vector *tile = (HVX_Vector *)(s->vtcm_a + ((size_t)bi * s->kt + k) * 1024u);
                    tile[r] = hf_f32pair_to_hmx_f16(f0, f1);
                }
            }
        }
        return;
    }
    const uint32_t row_b = s->K * 4u;
    for (uint32_t g = g_beg + ith; g < g_end; g += nth) {
        const uint32_t bi = g >> 4, r = g & 15u;
        const uint32_t r0 = (s->m0 + bi) * 32u;
        const uint32_t re = r0 + 2u * r, ro = re + 1u;
        const float *p0 = (re < s->M) ? (s->a_f32 + (size_t)re * s->K) : NULL;
        const float *p1 = (ro < s->M) ? (s->a_f32 + (size_t)ro * s->K) : NULL;
        if (row_b <= 16384u && (g + nth < g_end)) {
            const uint32_t gn = g + nth;
            const uint32_t ren = (s->m0 + (gn >> 4)) * 32u + 2u * (gn & 15u);
            if (ren < s->M) hf_l2fetch_1d(s->a_f32 + (size_t)ren * s->K, row_b);
        }
        for (uint32_t k = 0u; k < s->kt; ++k) {
            HVX_Vector f0 = p0 ? Q6_Vsf_vmpy_VsfVsf(hf_load_u(p0 + k * 32u), v_inv) : Q6_V_vzero();
            HVX_Vector f1 = p1 ? Q6_Vsf_vmpy_VsfVsf(hf_load_u(p1 + k * 32u), v_inv) : Q6_V_vzero();
            HVX_Vector *tile = (HVX_Vector *)(s->vtcm_a + ((size_t)bi * s->kt + k) * 1024u);
            tile[r] = hf_f32pair_to_hmx_f16(f0, f1);
        }
    }
}

static void hf_hmx_run_f16(void *arg) {
    hf_fp16_ctx_t *s = (hf_fp16_ctx_t *)arg;
    const uint32_t rs_clr = 2u, z = 0u;
    const uint32_t total = s->bm * s->bn;
    asm volatile("bias = mxmem2(%0)\n" :: "r"(s->vtcm_s) : "memory");

    if (s->use_swap && total >= 2u) {
        asm volatile("mxclracc.hf\n" ::: "memory");
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("mxclracc.hf\n" ::: "memory");
        {
            const __fp16 *ap = s->vtcm_a, *bp = s->vtcm_b;
            uint32_t rem = s->kt;
            while (rem > 0u) {
                uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp, 2048u, rem);
                uint32_t rng = 2048u * ch - 1u;
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(rng), "r"(ap), "r"(bp) : "memory");
                ap += (size_t)ch * 1024u; bp += (size_t)ch * 1024u; rem -= ch;
            }
            asm volatile("mxswapacc.hf\n" ::: "memory");
        }
        __fp16 *prev_out = s->vtcm_c;
        for (uint32_t t = 1u; t < total; ++t) {
            const uint32_t i = t / s->bn, j = t % s->bn;
            const __fp16 *ap = s->vtcm_a + (size_t)i * s->kt * 1024u;
            const __fp16 *bp = s->vtcm_b + (size_t)j * s->kt * 1024u;
            __fp16 *out_t = s->vtcm_c + (size_t)t * 1024u;
            uint32_t rem = s->kt;
            while (rem > 0u) {
                uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp, 2048u, rem);
                uint32_t rng = 2048u * ch - 1u;
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(rng), "r"(ap), "r"(bp) : "memory");
                ap += (size_t)ch * 1024u; bp += (size_t)ch * 1024u; rem -= ch;
            }
            asm volatile("mxswapacc.hf\n" ::: "memory");
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
            asm volatile("mxswapacc.hf\n" ::: "memory");
            prev_out = out_t;
        }
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
        return;
    }

    asm volatile("mxclracc.hf\n" ::: "memory");
    for (uint32_t i = 0u; i < s->bm; ++i) {
        const __fp16 *a_row = s->vtcm_a + (size_t)i * s->kt * 1024u;
        for (uint32_t j = 0u; j < s->bn; ++j) {
            const __fp16 *ap = a_row, *bp = s->vtcm_b + (size_t)j * s->kt * 1024u;
            __fp16 *out_t = s->vtcm_c + ((size_t)i * s->bn + j) * 1024u;
            uint32_t rem = s->kt;
            while (rem > 0u) {
                uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp, 2048u, rem);
                uint32_t rng = 2048u * ch - 1u;
                asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                             :: "r"(rng), "r"(ap), "r"(bp) : "memory");
                ap += (size_t)ch * 1024u; bp += (size_t)ch * 1024u; rem -= ch;
            }
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(out_t), "r"(z) : "memory");
        }
    }
}

static void hf_hvx_unpack_c_f16(uint32_t ith, uint32_t nth, void *arg) {
    hf_fp16_ctx_t *s = (hf_fp16_ctx_t *)arg;
    const HVX_Vector v_out_base = hf_vsplat_f32(s->out_scale);
    const uint32_t tot = s->bm * s->bn;
    for (uint32_t t = ith; t < tot; t += nth) {
        const uint32_t bi = t / s->bn, bj = t % s->bn;
        const uint32_t mb = (s->m0 + bi) * 32u, nb = (s->n0 + bj) * 32u;
        if (nb >= s->N) continue;
        const HVX_Vector *tile = (const HVX_Vector *)(s->vtcm_c + (size_t)t * 1024u);
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t re = mb + 2u * r, ro = re + 1u;
            if (re >= s->M) break;
            const HVX_Vector v_se = s->row_scale ? hf_vsplat_f32(s->out_scale * s->row_scale[re]) : v_out_base;
            HVX_VectorPair fp = hf_hmx_f16_to_f32pair(tile[r]);
            HVX_Vector ye = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(fp), v_se);
            if (!s->c_is_f16) {
                hf_store_u(s->c_f32 + (size_t)re * s->N + nb, ye);
                if (ro < s->M) {
                    const HVX_Vector v_so = s->row_scale ? hf_vsplat_f32(s->out_scale * s->row_scale[ro]) : v_out_base;
                    hf_store_u(s->c_f32 + (size_t)ro * s->N + nb, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), v_so));
                }
            } else {
                uint8_t tmp[128] __attribute__((aligned(128)));
                *(HVX_Vector *)tmp = s->c_is_bf16
                    ? hf_f32pair_to_seq_bf16_rne(ye, Q6_V_vzero())
                    : hf_f32pair_to_seq_f16(ye, Q6_V_vzero());
                memcpy(s->c_f16 + (size_t)re * s->N + nb, tmp, 64u);
                if (ro < s->M) {
                    const HVX_Vector v_so = s->row_scale ? hf_vsplat_f32(s->out_scale * s->row_scale[ro]) : v_out_base;
                    HVX_Vector yo = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(fp), v_so);
                    *(HVX_Vector *)tmp = s->c_is_bf16
                        ? hf_f32pair_to_seq_bf16_rne(yo, Q6_V_vzero())
                        : hf_f32pair_to_seq_f16(yo, Q6_V_vzero());
                    memcpy(s->c_f16 + (size_t)ro * s->N + nb, tmp, 64u);
                }
            }
        }
    }
}

typedef struct {
    hf_fp16_ctx_t *unp_c;
    hf_fp16_ctx_t *pack_a;
    bool           do_c;
    bool           do_pack_a;
} hf_fp16_comb_t;

static void hf_hvx_fp16_combined(uint32_t ith, uint32_t nth, void *arg) {
    hf_fp16_comb_t *cb = (hf_fp16_comb_t *)arg;
    if (cb->do_c)      hf_hvx_unpack_c_f16(ith, nth, cb->unp_c);
    if (cb->do_pack_a) hf_hvx_pack_a_f16(ith, nth, cb->pack_a);
}

static inline size_t hf_fp16_vtcm_bytes(
    uint32_t bm, uint32_t bn, size_t row_b,
    bool use_db, bool use_pipe, bool use_db_a, bool use_stagger
) {
    const size_t sz_b_raw = HF_ALIGN_UP((size_t)bn * row_b, 2048u);
    const size_t sz_a1    = HF_ALIGN_UP((size_t)bm * row_b, 2048u);
    const size_t sz_c_raw = HF_ALIGN_UP((size_t)bm * (size_t)bn * 2048u, 2048u);
    const size_t b_tot    = use_db ? (hf_stagger_2k(sz_b_raw, use_stagger) + sz_b_raw) : sz_b_raw;
    const size_t c_tot    = use_pipe ? (hf_stagger_2k(sz_c_raw, use_stagger) + sz_c_raw) : sz_c_raw;
    return 4096u + b_tot + (use_db_a ? 2u : 1u) * sz_a1 + c_tot;
}

static bool hf_pick_fp16_tile(
    size_t vtcm_size, uint32_t mt, uint32_t nt, size_t row_b,
    bool use_db, bool use_pipe, bool use_db_a,
    uint32_t *out_bm, uint32_t *out_bn
) {
    const size_t lim   = hf_vtcm_safe_limit(vtcm_size);
    const size_t avail = (lim > 4096u) ? (lim - 4096u) : 0u;
    const uint32_t bm_cap = HF_MIN(mt, HF_MAX_BM_32);
    const uint32_t min_bn = HF_MIN(nt, 2u);
    uint32_t best_bm = 0u, best_bn = 0u;
    uint64_t best_cost = ~0ULL;

    for (uint32_t bm_try = bm_cap; bm_try >= 1u; --bm_try) {
        const uint32_t ns     = (mt + bm_try - 1u) / bm_try;
        const uint32_t bm_bal = (mt + ns - 1u) / ns;
        if (bm_bal != bm_try && bm_try > 1u) continue;

        const size_t sz_a = (use_db_a ? 2u : 1u) * HF_ALIGN_UP((size_t)bm_bal * row_b, 2048u);
        if (sz_a >= avail) continue;
        const size_t rem_v = avail - sz_a;
        const size_t per_n = (use_db ? 2u : 1u) * row_b + (use_pipe ? 2u : 1u) * (size_t)bm_bal * 2048u;
        uint32_t bn = per_n ? (uint32_t)(rem_v / per_n) : 0u;
        if (bn > nt) bn = nt;
        while (bn > 0u && hf_fp16_vtcm_bytes(bm_bal, bn, row_b, use_db, use_pipe, use_db_a, false) > lim) bn--;
        if (bn < min_bn && bm_bal > 1u) continue;
        if (bn < 1u) continue;

        const uint32_t S = (nt + bn - 1u) / bn;
        const uint64_t pass_cost = (uint64_t)ns * (uint64_t)nt * (uint64_t)row_b;
        const uint64_t step_cost = (uint64_t)ns * (uint64_t)S * 65536ULL;
        const uint64_t tail_cost = (uint64_t)(ns * bm_bal - mt) * (uint64_t)nt * 128ULL;
        const uint64_t tot_cost  = pass_cost + step_cost + tail_cost;
        if (tot_cost < best_cost) {
            best_cost = tot_cost;
            best_bm   = bm_bal;
            best_bn   = bn;
        }
    }
    if (best_bm == 0u || best_bn == 0u) return false;
    *out_bm = best_bm;
    *out_bn = best_bn;
    return true;
}

static int hf_run_safe_fp16(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    if (!d->m || !d->n || !d->k) return -1;
    const uint32_t mt = (d->m + 31u) / 32u, nt = (d->n + 31u) / 32u, kt = d->k / 32u;
    const size_t row_b = (size_t)kt * 2048u;
    const bool use_db   = ((d->flags & HF_FLAG_USE_DMA_B) != 0u) && (env->n_dma > 0u) && (env->dma_start != NULL);
    const bool use_pipe = use_db && (env->hmx_start != NULL) && (env->hmx_wait != NULL);
    const bool use_swap = (d->flags & HF_FLAG_USE_SWAPACC) != 0u;
    const bool a_scaled_f16 = (d->flags & (HF_FLAG_A_IS_SCALED_FP16 | HF_FLAG_EXT_F23_OUT_SCALED_FP16)) != 0u;
    const bool c_is_bf16    = (d->flags & HF_FLAG_EXT_QKV_BF16) != 0u;
    const bool c_is_f16     = c_is_bf16 || ((d->flags & HF_FLAG_EXT_C_IS_F16) != 0u);

    uint32_t bm = 1u, bn = 1u;
    if (!hf_pick_fp16_tile(env->vtcm_size, mt, nt, row_b, use_db, use_pipe, false, &bm, &bn)) {
        return -4;
    }

    const uint32_t ns_base = (mt + bm - 1u) / bm;
    const uint32_t s_base  = (nt + bn - 1u) / bn;
    bool use_db_a = false;
    if ((HTR_OP20_DB_A != 0u) && use_pipe && (mt > bm)) {
        const bool w_res = (nt <= bn);
        uint32_t bm_db = 0u, bn_db = 0u;
        if (hf_pick_fp16_tile(env->vtcm_size, mt, nt, row_b, w_res ? false : use_db, use_pipe, true, &bm_db, &bn_db)) {
            const uint32_t ns_db = (mt + bm_db - 1u) / bm_db;
            const uint32_t s_db  = (nt + bn_db - 1u) / bn_db;
            const bool no_bloat  = (ns_db < ns_base) || (ns_db == ns_base && (ns_db * s_db) <= (ns_base * s_base));
            if (no_bloat && ((w_res && bn_db >= nt) || (!w_res && bn_db >= HF_MIN(nt, 2u) && s_db >= 2u))) {
                use_db_a = true;
                bm = bm_db;
                bn = bn_db;
            }
        }
    }

    const bool weight_res = use_pipe && (nt <= bn);
    const bool alloc_db_b = use_db && !weight_res;

    float inv_a = 1.0f / 128.0f, out_s = 128.0f;
    if (d->param[0]) { memcpy(&inv_a, &d->param[0], 4); out_s = 1.0f / inv_a; }
    if (d->param[1]) { memcpy(&out_s, &d->param[1], 4); }

    uint8_t *vtcm = env->vtcm_base;
    hf_hmx_init_scale_f16_uniform(vtcm, 0x3C00u);
    const size_t sz_b_raw = HF_ALIGN_UP((size_t)bn * row_b, 2048u);
    const size_t sz_a     = HF_ALIGN_UP((size_t)bm * row_b, 2048u);
    const size_t sz_c_raw = HF_ALIGN_UP((size_t)bm * bn * 2048u, 2048u);
    const size_t lim      = hf_vtcm_safe_limit(env->vtcm_size);
    const bool use_stg    = (hf_fp16_vtcm_bytes(bm, bn, row_b, alloc_db_b, use_pipe, use_db_a, true) <= lim);
    const size_t st_b     = hf_stagger_2k(sz_b_raw, alloc_db_b && use_stg);
    const size_t st_c     = hf_stagger_2k(sz_c_raw, use_pipe && use_stg);

    uint8_t *p = vtcm + 4096u;
    __fp16 *vb0 = (__fp16 *)p; p += alloc_db_b ? st_b : sz_b_raw;
    __fp16 *vb1 = alloc_db_b ? (__fp16 *)p : vb0; if (alloc_db_b) p += sz_b_raw;
    __fp16 *va0 = (__fp16 *)p; p += sz_a;
    __fp16 *va1 = use_db_a ? (__fp16 *)p : va0; if (use_db_a) p += sz_a;
    __fp16 *vc0 = (__fp16 *)p; p += use_pipe ? st_c : sz_c_raw;
    __fp16 *vc1 = use_pipe ? (__fp16 *)p : vc0; if (use_pipe) p += sz_c_raw;
    if ((size_t)(p - vtcm) > env->vtcm_size) return -5;

    const uint64_t aux1 = hf_desc_get_aux_va1(d);
    hf_fp16_ctx_t s = {
        .env = env, .a_f32 = (const float *)(uintptr_t)d->va_a,
        .a_f16 = (const uint16_t *)(uintptr_t)d->va_a,
        .row_scale = (a_scaled_f16 && aux1) ? (const float *)(uintptr_t)aux1 : NULL,
        .b_ptr = (const uint8_t *)(uintptr_t)d->va_b,
        .c_f32 = (float *)(uintptr_t)d->va_c,
        .c_f16 = (uint16_t *)(uintptr_t)d->va_c,
        .vtcm_s = vtcm, .vtcm_b = vb0, .vtcm_b_pf = vb1, .vtcm_a = va0, .vtcm_c = vc0,
        .M = d->m, .N = d->n, .K = d->k, .mt = mt, .nt = nt, .kt = kt,
        .m0 = 0u, .bm = bm, .n0 = 0u, .bn = bn, .pf_n0 = 0u, .pf_bn = 0u,
        .pack_g0 = 0u, .pack_g1 = bm * 16u,
        .inv_a_scale = inv_a, .out_scale = out_s,
        .a_is_f16 = a_scaled_f16 || ((d->flags & HF_FLAG_A_IS_F32) == 0u),
        .c_is_f16 = c_is_f16,
        .c_is_bf16 = c_is_bf16,
        .use_dma = use_db, .use_swap = use_swap,
    };

    const uint32_t iters      = d->iters ? d->iters : 1u;
    const uint32_t n_m_strips = (mt + bm - 1u) / bm;
    const uint32_t S          = (nt + bn - 1u) / bn;
    for (uint32_t it = 0u; it < iters; ++it) {
        if (weight_res) {
            __fp16 *va_arr[2] = { va0, va1 };
            __fp16 *vc_arr[2] = { vc0, vc1 };
            hf_fp16_ctx_t s_dma = s, s_hmx, s_unp, s_pack = s;
            s_dma.pf_n0 = 0u; s_dma.pf_bn = nt; s_dma.vtcm_b_pf = vb0;
            s_pack.m0 = 0u; s_pack.bm = HF_MIN(bm, mt); s_pack.vtcm_a = va_arr[0];
            s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;
            env->dma_start(env, hf_dma_b_f16, &s_dma);
            env->run_hvx(env, hf_hvx_pack_a_f16, &s_pack);
            env->dma_wait(env);
            if (use_db_a) {
                for (uint32_t m_idx = 0u; m_idx < n_m_strips; ++m_idx) {
                    const uint32_t cur_slot = m_idx & 1u;
                    const uint32_t m0 = m_idx * bm;
                    s_hmx = s; s_hmx.m0 = m0; s_hmx.bm = HF_MIN(bm, mt - m0);
                    s_hmx.n0 = 0u; s_hmx.bn = nt;
                    s_hmx.vtcm_a = va_arr[cur_slot]; s_hmx.vtcm_b = vb0; s_hmx.vtcm_c = vc_arr[cur_slot];
                    env->hmx_start(env, hf_hmx_run_f16, &s_hmx);
                    const bool has_prev = (m_idx > 0u);
                    const bool has_next = (m_idx + 1u < n_m_strips);
                    if (has_next) {
                        const uint32_t nm0 = (m_idx + 1u) * bm;
                        s_pack = s; s_pack.m0 = nm0; s_pack.bm = HF_MIN(bm, mt - nm0);
                        s_pack.vtcm_a = va_arr[cur_slot ^ 1u];
                        s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;
                    }
                    if (has_prev || has_next) {
                        hf_fp16_comb_t cb = { &s_unp, &s_pack, has_prev, has_next };
                        env->run_hvx(env, hf_hvx_fp16_combined, &cb);
                    }
                    env->hmx_wait(env);
                    s_unp = s_hmx;
                }
                env->run_hvx(env, hf_hvx_unpack_c_f16, &s_unp);
            } else {
                for (uint32_t m_idx = 0u; m_idx < n_m_strips; ++m_idx) {
                    const uint32_t m0 = m_idx * bm;
                    s_hmx = s; s_hmx.m0 = m0; s_hmx.bm = HF_MIN(bm, mt - m0);
                    s_hmx.n0 = 0u; s_hmx.bn = nt;
                    s_hmx.vtcm_a = va0; s_hmx.vtcm_b = vb0; s_hmx.vtcm_c = vc0;
                    env->run_hmx(env, hf_hmx_run_f16, &s_hmx);
                    if (m_idx + 1u < n_m_strips) {
                        const uint32_t nm0 = (m_idx + 1u) * bm;
                        s_pack = s; s_pack.m0 = nm0; s_pack.bm = HF_MIN(bm, mt - nm0);
                        s_pack.vtcm_a = va0; s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;
                        hf_fp16_comb_t cb = { &s_hmx, &s_pack, true, true };
                        env->run_hvx(env, hf_hvx_fp16_combined, &cb);
                    } else {
                        env->run_hvx(env, hf_hvx_unpack_c_f16, &s_hmx);
                    }
                }
            }
        } else if (use_pipe) {
            __fp16 *va_arr[2] = { va0, va1 };
            __fp16 *vb_arr[2] = { vb0, vb1 };
            __fp16 *vc_arr[2] = { vc0, vc1 };
            const uint32_t total_steps = n_m_strips * S;
            hf_fp16_ctx_t s_dma, s_hmx, s_unp, s_pack;

            s_pack = s; s_pack.m0 = 0u; s_pack.bm = HF_MIN(bm, mt);
            s_pack.vtcm_a = va_arr[0]; s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;
            s_dma = s; s_dma.pf_n0 = 0u; s_dma.pf_bn = HF_MIN(bn, nt); s_dma.vtcm_b_pf = vb_arr[0];
            env->dma_start(env, hf_dma_b_f16, &s_dma);
            env->run_hvx(env, hf_hvx_pack_a_f16, &s_pack);
            env->dma_wait(env);

            for (uint32_t gstep = 0u; gstep < total_steps; ++gstep) {
                const uint32_t m_idx  = gstep / S;
                const uint32_t n_step = gstep % S;
                const uint32_t a_idx  = use_db_a ? (m_idx & 1u) : 0u;
                const uint32_t p_idx  = gstep & 1u;
                const uint32_t n_idx  = p_idx ^ 1u;
                const uint32_t m0     = m_idx * bm;
                const uint32_t cur_bm = HF_MIN(bm, mt - m0);
                const uint32_t n0     = n_step * bn;
                const uint32_t cur_bn = HF_MIN(bn, nt - n0);

                s_hmx = s; s_hmx.m0 = m0; s_hmx.bm = cur_bm; s_hmx.n0 = n0; s_hmx.bn = cur_bn;
                s_hmx.vtcm_a = va_arr[a_idx]; s_hmx.vtcm_b = vb_arr[p_idx]; s_hmx.vtcm_c = vc_arr[p_idx];
                env->hmx_start(env, hf_hmx_run_f16, &s_hmx);

                const bool has_next = (gstep + 1u < total_steps);
                if (has_next) {
                    const uint32_t n1_step = (gstep + 1u) % S;
                    s_dma = s; s_dma.pf_n0 = n1_step * bn; s_dma.pf_bn = HF_MIN(bn, nt - s_dma.pf_n0);
                    s_dma.vtcm_b_pf = vb_arr[n_idx];
                    env->dma_start(env, hf_dma_b_f16, &s_dma);
                }

                const bool has_prev = use_db_a ? (gstep > 0u) : (n_step > 0u);
                bool do_pack_a = false;
                if (use_db_a && (m_idx + 1u < n_m_strips) && (n_step >= 1u)) {
                    const uint32_t nm0      = (m_idx + 1u) * bm;
                    const uint32_t nbm      = HF_MIN(bm, mt - nm0);
                    const uint32_t total_rg = nbm * 16u;
                    const uint32_t n_avail  = S - 1u;
                    const uint32_t pk       = n_step - 1u;
                    const uint32_t g0       = (pk * total_rg) / n_avail;
                    const uint32_t g1       = ((pk + 1u) * total_rg) / n_avail;
                    if (g1 > g0) {
                        s_pack = s; s_pack.m0 = nm0; s_pack.bm = nbm;
                        s_pack.vtcm_a = va_arr[a_idx ^ 1u];
                        s_pack.pack_g0 = g0; s_pack.pack_g1 = g1;
                        do_pack_a = true;
                    }
                }
                if (has_prev || do_pack_a) {
                    hf_fp16_comb_t cb = { &s_unp, &s_pack, has_prev, do_pack_a };
                    env->run_hvx(env, hf_hvx_fp16_combined, &cb);
                }
                env->hmx_wait(env);
                if (has_next) env->dma_wait(env);
                s_unp = s_hmx;

                if (!use_db_a && (n_step + 1u == S)) {
                    if (m_idx + 1u < n_m_strips) {
                        const uint32_t nm0 = (m_idx + 1u) * bm;
                        s_pack = s; s_pack.m0 = nm0; s_pack.bm = HF_MIN(bm, mt - nm0);
                        s_pack.vtcm_a = va0; s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;
                        hf_fp16_comb_t cb = { &s_unp, &s_pack, true, true };
                        env->run_hvx(env, hf_hvx_fp16_combined, &cb);
                    } else {
                        env->run_hvx(env, hf_hvx_unpack_c_f16, &s_unp);
                    }
                }
            }
            if (use_db_a) env->run_hvx(env, hf_hvx_unpack_c_f16, &s_unp);
        } else {
            for (uint32_t m0 = 0u; m0 < mt; m0 += bm) {
                s.m0 = m0; s.bm = HF_MIN(bm, mt - m0);
                s.pack_g0 = 0u; s.pack_g1 = s.bm * 16u;
                env->run_hvx(env, hf_hvx_pack_a_f16, &s);
                for (uint32_t n0 = 0u; n0 < nt; n0 += bn) {
                    s.n0 = n0; s.bn = HF_MIN(bn, nt - n0);
                    env->run_hvx(env, hf_hvx_load_b_f16, &s);
                    env->run_hmx(env, hf_hmx_run_f16, &s);
                    env->run_hvx(env, hf_hvx_unpack_c_f16, &s);
                }
            }
        }
    }
    if (st) {
        st->route_taken = use_swap ? HF_ROUTE_SAFE_FP16_SWAP : HF_ROUTE_SAFE_FP16;
        st->feat_used   = HF_FEAT_HMX_FP16 | (use_swap ? HF_FEAT_HMX_SWAPACC : 0u);
        st->ops_done    = 2ULL * d->m * d->n * d->k * iters;
        st->bytes_moved = (uint64_t)nt * kt * 2048ULL * iters;
        st->extra[0]    = bm * 32u; st->extra[1] = bn * 32u;
        st->extra[2]    = (use_pipe ? 2u : 1u) | (use_db_a ? 0x200u : 0u) | (weight_res ? 0x400u : 0u);
        st->extra[3]    = (uint32_t)(p - vtcm);
    }
    return 0;
}

typedef struct {
    hf_env_t       *env;
    const float    *a_f32;
    const uint16_t *a_f16;
    const float    *row_minmax;
    const float    *row_scale;
    const uint8_t  *b_ptr;
    float          *c_f32;
    uint16_t       *c_f16;
    const float    *col_scale;
    const int32_t  *col_wsum;
    const float    *inv_fold;
    uint8_t        *vs0, *vs1, *vs2, *vs3;
    uint8_t        *vtcm_b, *vtcm_b_pf;
    uint8_t        *vtcm_p_pf;
    uint8_t        *vtcm_a, *vtcm_a_lo;
    uint8_t        *vtcm_c, *vtcm_c_lo;
    const uint8_t  *lut_128b;
    uint32_t        M, N, K, mt, nt_blk, kt;
    uint32_t        m0, bm, n0, bn;
    uint32_t        pf_n0, pf_bn;
    uint32_t        a_slot;
    uint32_t        pack_g0;
    uint32_t        pack_g1;
    uint32_t        src_btb;
    uint32_t        hmx_btb;
    uint32_t        fmt;
    bool            a_is_f16;
    bool            a_is_bf16_rot;
    bool            a_is_scaled_f16;
    bool            c_is_f16;
    bool            c_is_bf16;
    bool            is_vlut1;
    bool            is_vlut2;
    bool            is_mulscale_m8;
    bool            two_segs_64;
    bool            is_int4_1x;
    bool            is_int4_2x;
    bool            use_h32;
    bool            has_fold;
    bool            dual_act;
    bool            use_dma;
    bool            use_swap;

    const uint16_t *h_hot_f16;
    const float    *hot_row_scale;
    const uint8_t  *w_hot_hmx;
    uint8_t        *vtcm_s_f16;
    __fp16         *vtcm_b_hot;
    __fp16         *vtcm_a_hot;
    __fp16         *vtcm_c_hot;
    uint32_t        K_hot;
    uint32_t        kt_hot;
    float           hot_inv_a;
    float           hot_out_scale;
    bool            inline_hot;
} hf_hmx_int_ctx_t;

static void hf_dma_b_int(uint32_t ith, uint32_t nth, void *arg) {
    hf_hmx_int_ctx_t *s = (hf_hmx_int_ctx_t *)arg;
    const uint8_t *src = s->b_ptr + (size_t)s->pf_n0 * s->kt * s->src_btb;
    const size_t total = (size_t)s->pf_bn * s->kt * s->src_btb;
    uint8_t *dst = (s->is_vlut1 || s->is_vlut2 || s->is_mulscale_m8) ? s->vtcm_p_pf : s->vtcm_b_pf;
    hf_copy_b_1d(s->env, ith, nth, dst, src, total, true, true);
}

static void hf_hvx_unpack_staged_vlut1(uint32_t ith, uint32_t nth, void *arg) {
    hf_hmx_int_ctx_t *s = (hf_hmx_int_ctx_t *)arg;
    const size_t n_tiles = (size_t)s->pf_bn * s->kt;
    const HVX_Vector v_lut = *(const HVX_Vector *)s->lut_128b;
    hf_hw_unpack_vlut4_1lvl_v2(s->vtcm_b_pf, s->vtcm_p_pf, n_tiles, v_lut, ith, nth);
}

static void hf_hvx_unpack_staged_vlut2_64(uint32_t ith, uint32_t nth, void *arg) {
    hf_hmx_int_ctx_t *s = (hf_hmx_int_ctx_t *)arg;
    const size_t n_tiles = (size_t)s->pf_bn * s->kt;
    const HVX_Vector v_lut = *(const HVX_Vector *)s->lut_128b;
    hf_hw_unpack_vlut4_2lvl_64_compat_v2(s->vtcm_b_pf, s->vtcm_p_pf, n_tiles / 4u, v_lut, ith, nth);
}

static void hf_hvx_unpack_staged_vlut2_128(uint32_t ith, uint32_t nth, void *arg) {
    hf_hmx_int_ctx_t *s = (hf_hmx_int_ctx_t *)arg;
    const size_t n_tiles = (size_t)s->pf_bn * s->kt;
    const HVX_Vector v_lut = *(const HVX_Vector *)s->lut_128b;
    hf_hw_unpack_vlut4_2lvl_128_compat_v2(s->vtcm_b_pf, s->vtcm_p_pf, n_tiles / 4u, v_lut, ith, nth);
}

static void hf_hvx_unpack_staged_mulscale_m8(uint32_t ith, uint32_t nth, void *arg) {
    hf_hmx_int_ctx_t *s = (hf_hmx_int_ctx_t *)arg;
    const HVX_Vector v_lut16 = *(const HVX_Vector *)s->lut_128b;
    const size_t kt = s->kt;
    const size_t ng4 = kt / 4u;
    const size_t src_col_b = kt * 544u;
    const size_t nib_col_b = kt * 512u;
    const size_t dst_col_b = kt * 1024u;
    for (uint32_t j = 0u; j < s->pf_bn; ++j) {
        const uint8_t *col_src = s->vtcm_p_pf + (size_t)j * src_col_b;
        uint8_t       *col_dst = s->vtcm_b_pf + (size_t)j * dst_col_b;
        hf_hw_unpack_vlut4_mulscale_m8_g32_v2(
            col_dst, col_src, col_src + nib_col_b, ng4, v_lut16, (ith + j) % nth, nth);
    }
}

static void hf_hvx_load_b_int_sync(uint32_t ith, uint32_t nth, void *arg) {
    hf_hmx_int_ctx_t *s = (hf_hmx_int_ctx_t *)arg;
    const uint8_t *src = s->b_ptr + (size_t)s->n0 * s->kt * s->src_btb;
    if (s->is_mulscale_m8) {
        const HVX_Vector v_lut16 = *(const HVX_Vector *)s->lut_128b;
        const size_t kt = s->kt;
        const size_t ng4 = kt / 4u;
        const size_t src_col_b = kt * 544u;
        const size_t nib_col_b = kt * 512u;
        const size_t dst_col_b = kt * 1024u;
        for (uint32_t j = 0u; j < s->bn; ++j) {
            const uint8_t *col_src = src + (size_t)j * src_col_b;
            uint8_t       *col_dst = s->vtcm_b + (size_t)j * dst_col_b;
            hf_hw_unpack_vlut4_mulscale_m8_g32_v2(
                col_dst, col_src, col_src + nib_col_b, ng4, v_lut16, (ith + j) % nth, nth);
        }
    } else if (s->is_vlut2) {
        const HVX_Vector v_lut = *(const HVX_Vector *)s->lut_128b;
        const size_t ng4 = ((size_t)s->bn * s->kt) / 4u;
        if (s->two_segs_64) {
            hf_hw_unpack_vlut4_2lvl_64_compat_v2(s->vtcm_b, src, ng4, v_lut, ith, nth);
        } else {
            hf_hw_unpack_vlut4_2lvl_128_compat_v2(s->vtcm_b, src, ng4, v_lut, ith, nth);
        }
    } else if (s->is_vlut1) {
        const HVX_Vector v_lut = *(const HVX_Vector *)s->lut_128b;
        hf_hw_unpack_vlut4_1lvl_v2(s->vtcm_b, src, (size_t)s->bn * s->kt, v_lut, ith, nth);
    } else {
        hf_copy_b_1d(s->env, ith, nth, s->vtcm_b, src, (size_t)s->bn * s->kt * s->src_btb, s->use_dma, false);
    }
}

static inline uint32_t hf_fa_round_u8_inline(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 255.0f) return 255u;
    return (uint32_t)(x + 0.5f);
}

static inline void hf_fa_hvx_zero_aligned(uint8_t *dst, uint32_t n_bytes) {
    const uint32_t nv = n_bytes >> 7;
    HVX_Vector *vp = (HVX_Vector *)dst;
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t i = 0u; i < nv; ++i) vp[i] = z;
}

static __attribute__((noinline)) void hf_hvx_pack_a_int_bf16_rot(uint32_t ith, uint32_t nth, const hf_hmx_int_ctx_t *s) {
    const uint32_t r_base    = s->m0 * 64u;
    const uint32_t g_beg     = s->pack_g0;
    const uint32_t g_end     = s->pack_g1;
    const uint32_t kt_full4  = (s->K / 128u) * 4u;
    const uint32_t as        = s->a_slot;
    const uint32_t row_bytes = s->K * 2u;
    const bool use_pre_mm    = (s->row_minmax != NULL) && (s->row_minmax[0] < 1e30f);
    const HVX_Vector v_pinf  = hf_vsplat_f32(1e30f), v_ninf = hf_vsplat_f32(-1e30f);

    for (uint32_t g = g_beg + ith; g < g_end; g += nth) {
        const uint32_t bi = g >> 4, rg = g & 15u;
        const uint32_t m_row0 = (s->m0 + bi) * 64u + rg * 4u;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r = m_row0 + q;
            const uint32_t idx = r - r_base;
            uint8_t *d_hi = hf_u8_rg[ith][q];
            if (r >= s->M) {
                hf_fa_hvx_zero_aligned(d_hi, s->kt * 32u);
                continue;
            }
            if (q + 1u < 4u) {
                if (r + 1u < s->M) hf_l2fetch_1d(s->a_f16 + (size_t)(r + 1u) * s->K, row_bytes);
            } else if (g + nth < g_end) {
                const uint32_t gn = g + nth;
                const uint32_t rn = (s->m0 + (gn >> 4)) * 64u + (gn & 15u) * 4u;
                if (rn < s->M) hf_l2fetch_1d(s->a_f16 + (size_t)rn * s->K, row_bytes);
            }
            const uint16_t *rp16 = s->a_f16 + (size_t)r * s->K;
            float xmin, xmax;
            if (use_pre_mm) {
                xmin = s->row_minmax[2u * r + 0u];
                xmax = s->row_minmax[2u * r + 1u];
            } else {
                HVX_Vector vmin = v_pinf, vmax = v_ninf;
                for (uint32_t k = 0u; k < s->K; k += 128u) {
                    HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(rp16 + k + 0u));
                    HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(hf_load_u(rp16 + k + 64u));
                    HVX_Vector v0 = Q6_V_lo_W(p01), v1 = Q6_V_hi_W(p01);
                    HVX_Vector v2 = Q6_V_lo_W(p23), v3 = Q6_V_hi_W(p23);
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                }
                xmin = hf_hvx_hmin_f32(vmin);
                xmax = hf_hvx_hmax_f32(vmax);
            }
            if (xmin > 0.0f) xmin = 0.0f;
            if (xmax < 0.0f) xmax = 0.0f;
            float rng = xmax - xmin; if (rng < 1e-8f) rng = 1e-8f;
            float sa = rng * (1.0f / 255.0f), inv = 255.0f * hf_rcp_pos_f32_exact(rng);
            int32_t zp = (int32_t)hf_fa_round_u8_inline(-xmin * inv);
            if (zp < 0) zp = 0;
            if (zp > 255) zp = 255;
            hf_strip_sa[as][0][idx] = sa;
            hf_strip_zp[as][0][idx] = (uint32_t)zp;

            HVX_Vector v_inv = hf_vsplat_f32(inv), v_zpp = hf_vsplat_f32((float)zp + 0.5f);
            for (uint32_t k = 0u; k < s->K; k += 128u) {
                HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(rp16 + k + 0u));
                HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(hf_load_u(rp16 + k + 64u));
                *(HVX_Vector *)(d_hi + k) = hf_quant_4vec_to_u8(
                    Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23), v_inv, v_zpp);
            }
        }
        uint8_t *t_hi = s->vtcm_a + (size_t)bi * s->kt * 2048u;
        if (s->is_int4_2x) {
            for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
                uint32_t k0 = kt0 * 32u;
                hf_hvx_pack_4rows_u8_cm_k128(t_hi + (size_t)kt0 * 2048u, rg,
                    *(const HVX_Vector *)(hf_u8_rg[ith][0] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][1] + k0),
                    *(const HVX_Vector *)(hf_u8_rg[ith][2] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][3] + k0));
            }
        } else {
            for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
                uint32_t k0 = kt0 * 32u;
                hf_hvx_pack_4rows_u8_k128(t_hi + (size_t)kt0 * 2048u, rg,
                    *(const HVX_Vector *)(hf_u8_rg[ith][0] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][1] + k0),
                    *(const HVX_Vector *)(hf_u8_rg[ith][2] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][3] + k0));
            }
        }
    }
}

static __attribute__((noinline)) void hf_hvx_pack_a_int_dual(uint32_t ith, uint32_t nth, const hf_hmx_int_ctx_t *s) {
    const uint32_t r_base    = s->m0 * 64u;
    const uint32_t g_beg     = s->pack_g0;
    const uint32_t g_end     = s->pack_g1;
    const uint32_t kt_full4  = (s->K / 128u) * 4u;
    const uint32_t n128      = s->K >> 7;
    const uint32_t as        = s->a_slot;
    const uint32_t row_bytes = (s->a_is_f16 || s->a_is_bf16_rot) ? (s->K * 2u) : (s->K * 4u);
    const bool     fold_aln  = (!s->has_fold) || (((uintptr_t)s->inv_fold & 127u) == 0u);
    const bool     fast_sf16 = s->a_is_f16 && (!s->a_is_bf16_rot) && s->has_fold && s->use_h32 && fold_aln;
    const bool     fast_f32  = (!s->a_is_f16) && (!s->a_is_bf16_rot) && s->has_fold && s->use_h32 && fold_aln;
    float *rf = hf_f32_row[ith];
    const HVX_Vector v_pinf = hf_vsplat_f32(1e30f), v_ninf = hf_vsplat_f32(-1e30f);
    const HVX_Vector vz     = Q6_V_vzero(),         v255   = hf_vsplat_f32(255.0f);

    for (uint32_t g = g_beg + ith; g < g_end; g += nth) {
        const uint32_t bi = g >> 4, rg = g & 15u;
        const uint32_t m_row0 = (s->m0 + bi) * 64u + rg * 4u;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r = m_row0 + q;
            const uint32_t idx = r - r_base;
            uint8_t *d_hi = hf_u8_rg[ith][q];
            uint8_t *d_lo = hf_u8_rg_lo[ith][q];
            if (r >= s->M) {
                hf_fa_hvx_zero_aligned(d_hi, s->K);
                hf_fa_hvx_zero_aligned(d_lo, s->K);
                hf_strip_sa[as][0][idx] = 0.0f; hf_strip_zp[as][0][idx] = 0u;
                hf_strip_sa[as][1][idx] = 0.0f; hf_strip_zp[as][1][idx] = 0u;
                continue;
            }
            if (row_bytes <= 65535u) {
                uint32_t rn = s->M;
                if (q + 1u < 4u) rn = r + 1u;
                else if (g + nth < g_end) {
                    const uint32_t gn = g + nth;
                    rn = (s->m0 + (gn >> 4)) * 64u + (gn & 15u) * 4u;
                }
                if (rn < s->M) {
                    const uint8_t *nxt = (s->a_is_f16 || s->a_is_bf16_rot)
                        ? (const uint8_t *)(s->a_f16 + (size_t)rn * s->K)
                        : (const uint8_t *)(s->a_f32 + (size_t)rn * s->K);
                    hf_l2fetch_1d(nxt, row_bytes);
                }
            }
            const float    *rp   = s->a_f32 + (size_t)r * s->K;
            const uint16_t *rp16 = s->a_f16 + (size_t)r * s->K;
            const bool a_aln = (s->a_is_f16 || s->a_is_bf16_rot)
                ? (((uintptr_t)rp16 & 127u) == 0u)
                : (((uintptr_t)rp   & 127u) == 0u);
            HVX_Vector vmin = v_pinf, vmax = v_ninf;
            if (s->a_is_bf16_rot && a_aln) {
                const HVX_Vector *sp = (const HVX_Vector *)rp16;
                HVX_Vector *dp = (HVX_Vector *)rf;
                for (uint32_t c = 0u; c < n128; ++c) {
                    HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(sp[2u * c + 0u]);
                    HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(sp[2u * c + 1u]);
                    HVX_Vector v0 = Q6_V_lo_W(p01), v1 = Q6_V_hi_W(p01);
                    HVX_Vector v2 = Q6_V_lo_W(p23), v3 = Q6_V_hi_W(p23);
                    dp[4u * c + 0u] = v0; dp[4u * c + 1u] = v1;
                    dp[4u * c + 2u] = v2; dp[4u * c + 3u] = v3;
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                }
            } else if (fast_sf16 && a_aln) {
                const HVX_Vector *sp = (const HVX_Vector *)rp16;
                const HVX_Vector *fp = (const HVX_Vector *)s->inv_fold;
                HVX_Vector *dp = (HVX_Vector *)rf;
                for (uint32_t c = 0u; c < n128; ++c) {
                    HVX_VectorPair p01 = hf_seq_f16_to_f32pair(sp[2u * c + 0u]);
                    HVX_VectorPair p23 = hf_seq_f16_to_f32pair(sp[2u * c + 1u]);
                    HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), fp[4u * c + 0u]);
                    HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), fp[4u * c + 1u]);
                    HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p23), fp[4u * c + 2u]);
                    HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p23), fp[4u * c + 3u]);
                    hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                    dp[4u * c + 0u] = v0; dp[4u * c + 1u] = v1;
                    dp[4u * c + 2u] = v2; dp[4u * c + 3u] = v3;
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                }
            } else if (fast_f32 && a_aln) {
                const HVX_Vector *sp = (const HVX_Vector *)rp;
                const HVX_Vector *fp = (const HVX_Vector *)s->inv_fold;
                HVX_Vector *dp = (HVX_Vector *)rf;
                for (uint32_t c = 0u; c < n128; ++c) {
                    HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 0u], fp[4u * c + 0u]);
                    HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 1u], fp[4u * c + 1u]);
                    HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 2u], fp[4u * c + 2u]);
                    HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 3u], fp[4u * c + 3u]);
                    hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                    dp[4u * c + 0u] = v0; dp[4u * c + 1u] = v1;
                    dp[4u * c + 2u] = v2; dp[4u * c + 3u] = v3;
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                }
            } else {
                for (uint32_t k = 0u; k < s->K; k += 128u) {
                    HVX_Vector v0, v1, v2, v3;
                    if (s->a_is_bf16_rot) {
                        HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(rp16 + k + 0u));
                        HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(hf_load_u(rp16 + k + 64u));
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else if (s->a_is_f16) {
                        HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(rp16 + k + 0u));
                        HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(rp16 + k + 64u));
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else {
                        v0 = hf_load_u(rp + k + 0u);  v1 = hf_load_u(rp + k + 32u);
                        v2 = hf_load_u(rp + k + 64u); v3 = hf_load_u(rp + k + 96u);
                    }
                    if (s->has_fold) {
                        v0 = Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(s->inv_fold + k + 0u));
                        v1 = Q6_Vsf_vmpy_VsfVsf(v1, hf_load_u(s->inv_fold + k + 32u));
                        v2 = Q6_Vsf_vmpy_VsfVsf(v2, hf_load_u(s->inv_fold + k + 64u));
                        v3 = Q6_Vsf_vmpy_VsfVsf(v3, hf_load_u(s->inv_fold + k + 96u));
                    }
                    if (s->use_h32) hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                    *(HVX_Vector *)(rf + k + 0u)  = v0;
                    *(HVX_Vector *)(rf + k + 32u) = v1;
                    *(HVX_Vector *)(rf + k + 64u) = v2;
                    *(HVX_Vector *)(rf + k + 96u) = v3;
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                }
            }
            const float row_sc = (s->a_is_scaled_f16 && s->row_scale) ? s->row_scale[r] : 1.0f;
            float xmin = hf_hvx_hmin_f32(vmin), xmax = hf_hvx_hmax_f32(vmax);
            if (xmin > 0.0f) xmin = 0.0f;
            if (xmax < 0.0f) xmax = 0.0f;
            float rng = xmax - xmin; if (rng < 1e-8f) rng = 1e-8f;
            float sa = rng * (1.0f / 255.0f), inv = 255.0f * hf_rcp_pos_f32_exact(rng);
            uint32_t zp = hf_fa_round_u8_inline(-xmin * inv);
            hf_strip_sa[as][0][idx] = sa * row_sc;
            hf_strip_zp[as][0][idx] = zp;

            HVX_Vector v_inv = hf_vsplat_f32(inv), v_zpp = hf_vsplat_f32((float)zp + 0.5f);
            HVX_Vector v_sa  = hf_vsplat_f32(sa),  v_zpf = hf_vsplat_f32((float)zp);
            HVX_Vector rmin  = v_pinf,             rmax  = v_ninf;
            HVX_Vector *rp_rf = (HVX_Vector *)rf;
            HVX_Vector *dhp   = (HVX_Vector *)d_hi;
            for (uint32_t c = 0u; c < n128; ++c) {
                HVX_Vector x0 = rp_rf[4u * c + 0u];
                HVX_Vector x1 = rp_rf[4u * c + 1u];
                HVX_Vector x2 = rp_rf[4u * c + 2u];
                HVX_Vector x3 = rp_rf[4u * c + 3u];
                HVX_Vector q0 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, v_inv), v_zpp))));
                HVX_Vector q1 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, v_inv), v_zpp))));
                HVX_Vector q2 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, v_inv), v_zpp))));
                HVX_Vector q3 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(v255, Q6_Vsf_vmax_VsfVsf(vz, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x3, v_inv), v_zpp))));
                dhp[c] = Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(q3, q2), Q6_Vh_vpack_VwVw_sat(q1, q0));
                HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q0), v_zpf), v_sa));
                HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(x1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q1), v_zpf), v_sa));
                HVX_Vector r2 = Q6_Vsf_vsub_VsfVsf(x2, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q2), v_zpf), v_sa));
                HVX_Vector r3 = Q6_Vsf_vsub_VsfVsf(x3, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_equals_Vw(q3), v_zpf), v_sa));
                rp_rf[4u * c + 0u] = r0;
                rp_rf[4u * c + 1u] = r1;
                rp_rf[4u * c + 2u] = r2;
                rp_rf[4u * c + 3u] = r3;
                rmin = Q6_Vsf_vmin_VsfVsf(rmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(r0, r1), Q6_Vsf_vmin_VsfVsf(r2, r3)));
                rmax = Q6_Vsf_vmax_VsfVsf(rmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(r0, r1), Q6_Vsf_vmax_VsfVsf(r2, r3)));
            }
            float rmn = hf_hvx_hmin_f32(rmin), rmx = hf_hvx_hmax_f32(rmax);
            if (rmn > 0.0f) rmn = 0.0f;
            if (rmx < 0.0f) rmx = 0.0f;
            float rrng = rmx - rmn; if (rrng < 1e-9f) rrng = 1e-9f;
            float sal = rrng * (1.0f / 255.0f), invl = 255.0f * hf_rcp_pos_f32_exact(rrng);
            uint32_t zpl = hf_fa_round_u8_inline(-rmn * invl);
            hf_strip_sa[as][1][idx] = sal * row_sc;
            hf_strip_zp[as][1][idx] = zpl;
            HVX_Vector vil = hf_vsplat_f32(invl), vzl = hf_vsplat_f32((float)zpl + 0.5f);
            HVX_Vector *dlp = (HVX_Vector *)d_lo;
            for (uint32_t c = 0u; c < n128; ++c) {
                dlp[c] = hf_quant_4vec_to_u8(
                    rp_rf[4u * c + 0u], rp_rf[4u * c + 1u], rp_rf[4u * c + 2u], rp_rf[4u * c + 3u],
                    vil, vzl);
            }
        }
        uint8_t *t_hi = s->vtcm_a    + (size_t)bi * s->kt * 2048u;
        uint8_t *t_lo = s->vtcm_a_lo + (size_t)bi * s->kt * 2048u;
        for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
            uint32_t k0 = kt0 * 32u;
            hf_hvx_pack_4rows_u8_k128(t_hi + (size_t)kt0 * 2048u, rg,
                *(const HVX_Vector *)(hf_u8_rg[ith][0] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][1] + k0),
                *(const HVX_Vector *)(hf_u8_rg[ith][2] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][3] + k0));
            hf_hvx_pack_4rows_u8_k128(t_lo + (size_t)kt0 * 2048u, rg,
                *(const HVX_Vector *)(hf_u8_rg_lo[ith][0] + k0), *(const HVX_Vector *)(hf_u8_rg_lo[ith][1] + k0),
                *(const HVX_Vector *)(hf_u8_rg_lo[ith][2] + k0), *(const HVX_Vector *)(hf_u8_rg_lo[ith][3] + k0));
        }
    }
}

static __attribute__((noinline)) void hf_dma_w_hot_inline(uint32_t ith, uint32_t nth, void *arg) {
    const hf_hmx_int_ctx_t *s = (const hf_hmx_int_ctx_t *)arg;
    const size_t total = (size_t)s->nt_blk * (size_t)s->kt_hot * 2048u;
    if (s->env->dma_copy_1d) {
        (void)s->env->dma_copy_1d(s->env, ith, nth, (uint8_t *)s->vtcm_b_hot, s->w_hot_hmx, total, true);
    } else {
        const size_t nv = total >> 7;
        const HVX_Vector *src = (const HVX_Vector *)s->w_hot_hmx;
        HVX_Vector       *dst = (HVX_Vector *)s->vtcm_b_hot;
        for (size_t i = ith; i < nv; i += nth) dst[i] = src[i];
    }
}

static void hf_hvx_load_w_hot_inline(uint32_t ith, uint32_t nth, void *arg) {
    const hf_hmx_int_ctx_t *s = (const hf_hmx_int_ctx_t *)arg;
    const size_t total = (size_t)s->nt_blk * (size_t)s->kt_hot * 2048u;
    const size_t nv = total >> 7;
    const HVX_Vector *src = (const HVX_Vector *)s->w_hot_hmx;
    HVX_Vector       *dst = (HVX_Vector *)s->vtcm_b_hot;
    for (size_t i = ith; i < nv; i += nth) dst[i] = src[i];
}

static void hf_hvx_pack_a_hot_range(uint32_t ith, uint32_t nth, const hf_hmx_int_ctx_t *s) {
    const HVX_Vector v_inv = hf_vsplat_f32(s->hot_inv_a);
    const uint8_t *a_lo = (const uint8_t *)s->h_hot_f16;
    const uint8_t *a_hi = a_lo + (size_t)s->M * (size_t)s->K_hot * 2u;
    const uint32_t g_beg = s->pack_g0;
    const uint32_t g_end = s->pack_g1;

    for (uint32_t g = g_beg + ith; g < g_end; g += nth) {
        const uint32_t bi     = g >> 4;
        const uint32_t rg     = g & 15u;
        const uint32_t m_row0 = (s->m0 + bi) * 64u + rg * 4u;
        const uint32_t fbi    = (rg < 8u) ? (bi * 2u) : (bi * 2u + 1u);
        const uint32_t fr0    = (rg & 7u) * 2u;
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t fr = fr0 + p;
            const uint32_t re = m_row0 + p * 2u;
            const uint32_t ro = re + 1u;
            const uint16_t *p0 = (re < s->M) ? (s->h_hot_f16 + (size_t)re * s->K_hot) : NULL;
            const uint16_t *p1 = (ro < s->M) ? (s->h_hot_f16 + (size_t)ro * s->K_hot) : NULL;
            for (uint32_t k = 0u; k < s->kt_hot; k += 2u) {
                HVX_VectorPair e01 = p0 ? hf_seq_f16_to_f32pair(hf_load_u_bounded(p0 + k * 32u, 128u, a_lo, a_hi))
                                        : Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
                HVX_VectorPair o01 = p1 ? hf_seq_f16_to_f32pair(hf_load_u_bounded(p1 + k * 32u, 128u, a_lo, a_hi))
                                        : Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
                HVX_Vector *tile0 = (HVX_Vector *)(s->vtcm_a_hot + ((size_t)fbi * s->kt_hot + k) * 1024u);
                HVX_Vector *tile1 = (HVX_Vector *)(s->vtcm_a_hot + ((size_t)fbi * s->kt_hot + k + 1u) * 1024u);
                tile0[fr] = hf_f32pair_to_hmx_f16(
                    Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(e01), v_inv),
                    Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(o01), v_inv));
                tile1[fr] = hf_f32pair_to_hmx_f16(
                    Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(e01), v_inv),
                    Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(o01), v_inv));
            }
        }
    }
}

static void hf_hvx_pack_a_int(uint32_t ith, uint32_t nth, void *arg) {
    const hf_hmx_int_ctx_t *s = (const hf_hmx_int_ctx_t *)arg;
    if (s->a_is_bf16_rot && !s->dual_act) {
        hf_hvx_pack_a_int_bf16_rot(ith, nth, s);
        if (s->inline_hot) hf_hvx_pack_a_hot_range(ith, nth, s);
        return;
    }
    if (s->dual_act) {
        hf_hvx_pack_a_int_dual(ith, nth, s);
        return;
    }
    const uint32_t r_base    = s->m0 * 64u;
    const uint32_t g_beg     = s->pack_g0;
    const uint32_t g_end     = s->pack_g1;
    const uint32_t kt_full4  = (s->K / 128u) * 4u;
    const uint32_t n128      = s->K >> 7;
    const uint32_t as        = s->a_slot;
    const uint32_t row_bytes = (s->a_is_f16 || s->a_is_bf16_rot) ? (s->K * 2u) : (s->K * 4u);
    const bool     fold_aln  = (!s->has_fold) || (((uintptr_t)s->inv_fold & 127u) == 0u);
    const bool     fast_sf16 = s->a_is_f16 && (!s->a_is_bf16_rot) && s->has_fold && s->use_h32 && fold_aln;
    const bool     fast_f32  = (!s->a_is_f16) && (!s->a_is_bf16_rot) && s->has_fold && s->use_h32 && fold_aln;
    float *rf = hf_f32_row[ith];
    const HVX_Vector v_pinf = hf_vsplat_f32(1e30f), v_ninf = hf_vsplat_f32(-1e30f);

    for (uint32_t g = g_beg + ith; g < g_end; g += nth) {
        const uint32_t bi = g >> 4, rg = g & 15u;
        const uint32_t m_row0 = (s->m0 + bi) * 64u + rg * 4u;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t r = m_row0 + q;
            const uint32_t idx = r - r_base;
            uint8_t *d_hi = hf_u8_rg[ith][q];
            if (r >= s->M) {
                hf_fa_hvx_zero_aligned(d_hi, s->K);
                continue;
            }
            if (row_bytes <= 65535u) {
                if (q + 1u < 4u) {
                    if (r + 1u < s->M) {
                        const uint8_t *nxt = (s->a_is_f16 || s->a_is_bf16_rot)
                            ? (const uint8_t *)(s->a_f16 + (size_t)(r + 1u) * s->K)
                            : (const uint8_t *)(s->a_f32 + (size_t)(r + 1u) * s->K);
                        hf_l2fetch_1d(nxt, row_bytes);
                    }
                } else if (g + nth < g_end) {
                    const uint32_t gn = g + nth;
                    const uint32_t rn = (s->m0 + (gn >> 4)) * 64u + (gn & 15u) * 4u;
                    if (rn < s->M) {
                        const uint8_t *nxt = (s->a_is_f16 || s->a_is_bf16_rot)
                            ? (const uint8_t *)(s->a_f16 + (size_t)rn * s->K)
                            : (const uint8_t *)(s->a_f32 + (size_t)rn * s->K);
                        hf_l2fetch_1d(nxt, row_bytes);
                    }
                }
            }
            const float    *rp   = s->a_f32 + (size_t)r * s->K;
            const uint16_t *rp16 = s->a_f16 + (size_t)r * s->K;
            const bool a_aln = (s->a_is_f16 || s->a_is_bf16_rot)
                ? (((uintptr_t)rp16 & 127u) == 0u)
                : (((uintptr_t)rp   & 127u) == 0u);
            HVX_Vector vmin = v_pinf, vmax = v_ninf;
            if (fast_sf16 && a_aln) {
                const HVX_Vector *sp = (const HVX_Vector *)rp16;
                const HVX_Vector *fp = (const HVX_Vector *)s->inv_fold;
                HVX_Vector *dp = (HVX_Vector *)rf;
                for (uint32_t c = 0u; c < n128; ++c) {
                    HVX_VectorPair p01 = hf_seq_f16_to_f32pair(sp[2u * c + 0u]);
                    HVX_VectorPair p23 = hf_seq_f16_to_f32pair(sp[2u * c + 1u]);
                    HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), fp[4u * c + 0u]);
                    HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), fp[4u * c + 1u]);
                    HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p23), fp[4u * c + 2u]);
                    HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p23), fp[4u * c + 3u]);
                    hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                    dp[4u * c + 0u] = v0; dp[4u * c + 1u] = v1;
                    dp[4u * c + 2u] = v2; dp[4u * c + 3u] = v3;
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                }
            } else if (fast_f32 && a_aln) {
                const HVX_Vector *sp = (const HVX_Vector *)rp;
                const HVX_Vector *fp = (const HVX_Vector *)s->inv_fold;
                HVX_Vector *dp = (HVX_Vector *)rf;
                for (uint32_t c = 0u; c < n128; ++c) {
                    HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 0u], fp[4u * c + 0u]);
                    HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 1u], fp[4u * c + 1u]);
                    HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 2u], fp[4u * c + 2u]);
                    HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(sp[4u * c + 3u], fp[4u * c + 3u]);
                    hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                    dp[4u * c + 0u] = v0; dp[4u * c + 1u] = v1;
                    dp[4u * c + 2u] = v2; dp[4u * c + 3u] = v3;
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                }
            } else {
                for (uint32_t k = 0u; k < s->K; k += 128u) {
                    HVX_Vector v0, v1, v2, v3;
                    if (s->a_is_bf16_rot) {
                        HVX_VectorPair p01 = hf_seq_bf16_to_f32pair(hf_load_u(rp16 + k + 0u));
                        HVX_VectorPair p23 = hf_seq_bf16_to_f32pair(hf_load_u(rp16 + k + 64u));
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else if (s->a_is_f16) {
                        HVX_VectorPair p01 = hf_seq_f16_to_f32pair(hf_load_u(rp16 + k + 0u));
                        HVX_VectorPair p23 = hf_seq_f16_to_f32pair(hf_load_u(rp16 + k + 64u));
                        v0 = Q6_V_lo_W(p01); v1 = Q6_V_hi_W(p01);
                        v2 = Q6_V_lo_W(p23); v3 = Q6_V_hi_W(p23);
                    } else {
                        v0 = hf_load_u(rp + k + 0u);  v1 = hf_load_u(rp + k + 32u);
                        v2 = hf_load_u(rp + k + 64u); v3 = hf_load_u(rp + k + 96u);
                    }
                    if (s->has_fold) {
                        v0 = Q6_Vsf_vmpy_VsfVsf(v0, hf_load_u(s->inv_fold + k + 0u));
                        v1 = Q6_Vsf_vmpy_VsfVsf(v1, hf_load_u(s->inv_fold + k + 32u));
                        v2 = Q6_Vsf_vmpy_VsfVsf(v2, hf_load_u(s->inv_fold + k + 64u));
                        v3 = Q6_Vsf_vmpy_VsfVsf(v3, hf_load_u(s->inv_fold + k + 96u));
                    }
                    if (s->use_h32) hf_hw_fwht32_quad(&v0, &v1, &v2, &v3);
                    *(HVX_Vector *)(rf + k + 0u)  = v0;
                    *(HVX_Vector *)(rf + k + 32u) = v1;
                    *(HVX_Vector *)(rf + k + 64u) = v2;
                    *(HVX_Vector *)(rf + k + 96u) = v3;
                    vmin = Q6_Vsf_vmin_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmin_VsfVsf(v0, v1), Q6_Vsf_vmin_VsfVsf(v2, v3)));
                    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)));
                }
            }
            const float row_sc = (s->a_is_scaled_f16 && s->row_scale) ? s->row_scale[r] : 1.0f;
            float xmin = hf_hvx_hmin_f32(vmin), xmax = hf_hvx_hmax_f32(vmax);
            if (xmin > 0.0f) xmin = 0.0f;
            if (xmax < 0.0f) xmax = 0.0f;
            float rng = xmax - xmin; if (rng < 1e-8f) rng = 1e-8f;
            float sa = rng * (1.0f / 255.0f), inv = 255.0f * hf_rcp_pos_f32_exact(rng);
            uint32_t zp = hf_fa_round_u8_inline(-xmin * inv);
            hf_strip_sa[as][0][idx] = sa * row_sc;
            hf_strip_zp[as][0][idx] = zp;

            HVX_Vector v_inv = hf_vsplat_f32(inv), v_zpp = hf_vsplat_f32((float)zp + 0.5f);
            const HVX_Vector *xp = (const HVX_Vector *)rf;
            HVX_Vector *dhp = (HVX_Vector *)d_hi;
            for (uint32_t c = 0u; c < n128; ++c) {
                dhp[c] = hf_quant_4vec_to_u8(
                    xp[4u * c + 0u], xp[4u * c + 1u], xp[4u * c + 2u], xp[4u * c + 3u],
                    v_inv, v_zpp);
            }
        }
        uint8_t *t_hi = s->vtcm_a + (size_t)bi * s->kt * 2048u;
        if (s->is_int4_2x) {
            for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
                uint32_t k0 = kt0 * 32u;
                hf_hvx_pack_4rows_u8_cm_k128(t_hi + (size_t)kt0 * 2048u, rg,
                    *(const HVX_Vector *)(hf_u8_rg[ith][0] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][1] + k0),
                    *(const HVX_Vector *)(hf_u8_rg[ith][2] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][3] + k0));
            }
        } else {
            for (uint32_t kt0 = 0u; kt0 < kt_full4; kt0 += 4u) {
                uint32_t k0 = kt0 * 32u;
                hf_hvx_pack_4rows_u8_k128(t_hi + (size_t)kt0 * 2048u, rg,
                    *(const HVX_Vector *)(hf_u8_rg[ith][0] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][1] + k0),
                    *(const HVX_Vector *)(hf_u8_rg[ith][2] + k0), *(const HVX_Vector *)(hf_u8_rg[ith][3] + k0));
            }
        }
    }
    if (s->inline_hot) hf_hvx_pack_a_hot_range(ith, nth, s);
}

static inline void hf_hmx_mpy_kloop_int(const uint8_t *ap, const uint8_t *bp, uint32_t kt,
                                        uint32_t hmx_btb, bool is_int4_1x, bool is_int4_2x) {
    uint32_t rem = kt;
    while (rem > 0u) {
        uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp, hmx_btb, rem);
        uint32_t ra = 2048u * ch - 1u, rb = hmx_btb * ch - 1u;
        if (is_int4_2x) {
            asm volatile("{\n activation.ub = mxmem(%2, %0):deep:cm\n weight.n = mxmem(%3, %1):2x\n}\n"
                         :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
        } else if (is_int4_1x) {
            asm volatile("{\n activation.ub = mxmem(%2, %0):deep\n weight.n = mxmem(%3, %1)\n}\n"
                         :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
        } else {
            asm volatile("{\n activation.ub = mxmem(%2, %0):deep\n weight.b = mxmem(%3, %1)\n}\n"
                         :: "r"(ra), "r"(rb), "r"(ap), "r"(bp) : "memory");
        }
        ap += (size_t)ch * 2048u;
        bp += (size_t)ch * hmx_btb;
        rem -= ch;
    }
}

static inline void hf_hmx_mpy_kloop_f16_safe(const __fp16 *ap, const __fp16 *bp, uint32_t kt_hot) {
    uint32_t rem = kt_hot;
    while (rem > 0u) {
        uint32_t ch = hf_hmx_safe_chunk(ap, 2048u, bp, 2048u, rem);
        uint32_t rng = 2048u * ch - 1u;
        asm volatile("{\n activation.hf = mxmem(%1, %0):deep\n weight.hf = mxmem(%2, %0)\n}\n"
                     :: "r"(rng), "r"(ap), "r"(bp) : "memory");
        ap += (size_t)ch * 1024u;
        bp += (size_t)ch * 1024u;
        rem -= ch;
    }
}

static void hf_hmx_run_hot_f16_inline(const hf_hmx_int_ctx_t *s) {
    const uint32_t bm_f16 = s->bm * 2u;
    const uint32_t bn_f16 = s->bn;
    const uint32_t kt_hot = s->kt_hot;
    const uint32_t rs_clr = 2u, z = 0u;
    asm volatile("bias = mxmem2(%0)\n" :: "r"(s->vtcm_s_f16) : "memory");

    if (s->use_swap && (bm_f16 * bn_f16 >= 2u)) {
        asm volatile("mxclracc.hf\n" ::: "memory");
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("mxclracc.hf\n" ::: "memory");

        const __fp16 *bp0 = s->vtcm_b_hot + (size_t)s->n0 * kt_hot * 1024u;
        hf_hmx_mpy_kloop_f16_safe(s->vtcm_a_hot, bp0, kt_hot);
        asm volatile("mxswapacc.hf\n" ::: "memory");
        __fp16 *prev_out = s->vtcm_c_hot;

        for (uint32_t i = 0u; i < bm_f16; ++i) {
            const __fp16 *a_row = s->vtcm_a_hot + (size_t)i * kt_hot * 1024u;
            const uint32_t j_start = (i == 0u) ? 1u : 0u;
            for (uint32_t j = j_start; j < bn_f16; ++j) {
                const __fp16 *bp = s->vtcm_b_hot + (size_t)(s->n0 + j) * kt_hot * 1024u;
                __fp16 *out_t    = s->vtcm_c_hot + ((size_t)i * bn_f16 + j) * 1024u;
                hf_hmx_mpy_kloop_f16_safe(a_row, bp, kt_hot);
                asm volatile("mxswapacc.hf\n" ::: "memory");
                asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
                asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
                asm volatile("mxswapacc.hf\n" ::: "memory");
                prev_out = out_t;
            }
        }
        asm volatile("mxswapacc.hf\n" ::: "memory");
        asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
        asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(prev_out), "r"(z) : "memory");
        return;
    }

    asm volatile("mxclracc.hf\n" ::: "memory");
    for (uint32_t i = 0u; i < bm_f16; ++i) {
        const __fp16 *a_row = s->vtcm_a_hot + (size_t)i * kt_hot * 1024u;
        for (uint32_t j = 0u; j < bn_f16; ++j) {
            const __fp16 *bp = s->vtcm_b_hot + (size_t)(s->n0 + j) * kt_hot * 1024u;
            __fp16 *out_t    = s->vtcm_c_hot + ((size_t)i * bn_f16 + j) * 1024u;
            hf_hmx_mpy_kloop_f16_safe(a_row, bp, kt_hot);
            asm volatile("cvt.hf = acc(%0)\n" :: "r"(rs_clr) : "memory");
            asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(out_t), "r"(z) : "memory");
        }
    }
}

static void hf_hmx_run_int_core(void *arg) {
    hf_hmx_int_ctx_t *s = (hf_hmx_int_ctx_t *)arg;
    hf_hmx_setup_4bank_int(s->vs0, s->vs1, s->vs2, s->vs3);

    if (s->is_int4_2x) {
        for (uint32_t i = 0u; i < s->bm; ++i) {
            const uint8_t *a_row = s->vtcm_a + (size_t)i * s->kt * 2048u;
            for (uint32_t j = 0u; j < s->bn; ++j) {
                const uint8_t *b_p = s->vtcm_b + (size_t)j * s->kt * 1024u;
                uint8_t *ct0 = s->vtcm_c + ((size_t)i * s->bn + j) * 16384u;
                uint8_t *ct1 = ct0 + 8192u;
                hf_hmx_mpy_kloop_int(a_row, b_p, s->kt, 1024u, false, true);
                hf_hmx_drain_4bank_int_2x(ct0, ct1);
            }
        }
        return;
    }

    const uint32_t total = s->bm * s->bn;
    if (s->use_swap && s->dual_act && total >= 1u) {

        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        hf_hmx_mpy_kloop_int(s->vtcm_a, s->vtcm_b, s->kt, s->hmx_btb, false, false);
        asm volatile("mxswapacc\n" ::: "memory");
        uint8_t *prev_c = s->vtcm_c;
        const uint32_t total2 = 2u * total;
        for (uint32_t stp = 1u; stp < total2; ++stp) {
            const uint32_t t = stp >> 1;
            const bool is_lo = (stp & 1u) != 0u;
            const uint32_t i = t / s->bn, j = t % s->bn;
            const uint8_t *ap = (is_lo ? s->vtcm_a_lo : s->vtcm_a) + (size_t)i * s->kt * 2048u;
            const uint8_t *bp = s->vtcm_b + (size_t)j * s->kt * s->hmx_btb;
            uint8_t *ct = (is_lo ? s->vtcm_c_lo : s->vtcm_c) + (size_t)t * 8192u;
            hf_hmx_mpy_kloop_int(ap, bp, s->kt, s->hmx_btb, false, false);
            asm volatile("mxswapacc\n" ::: "memory");
            hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
            asm volatile("mxswapacc\n" ::: "memory");
            prev_c = ct;
        }
        asm volatile("mxswapacc\n" ::: "memory");
        hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
        return;
    }

    if (s->use_swap && !s->dual_act && total >= 2u) {
        asm volatile("mxswapacc\n" ::: "memory");
        asm volatile("mxclracc\n" ::: "memory");
        hf_hmx_mpy_kloop_int(s->vtcm_a, s->vtcm_b, s->kt, s->hmx_btb, s->is_int4_1x, false);
        asm volatile("mxswapacc\n" ::: "memory");
        uint8_t *prev_c = s->vtcm_c;
        for (uint32_t t = 1u; t < total; ++t) {
            const uint32_t i = t / s->bn, j = t % s->bn;
            const uint8_t *ap = s->vtcm_a + (size_t)i * s->kt * 2048u;
            const uint8_t *bp = s->vtcm_b + (size_t)j * s->kt * s->hmx_btb;
            uint8_t *ct = s->vtcm_c + (size_t)t * 8192u;
            hf_hmx_mpy_kloop_int(ap, bp, s->kt, s->hmx_btb, s->is_int4_1x, false);
            asm volatile("mxswapacc\n" ::: "memory");
            hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
            asm volatile("mxswapacc\n" ::: "memory");
            prev_c = ct;
        }
        asm volatile("mxswapacc\n" ::: "memory");
        hf_hmx_drain_4bank_int(prev_c, prev_c + 2048u, prev_c + 4096u, prev_c + 6144u);
        if (s->inline_hot) hf_hmx_run_hot_f16_inline(s);
        return;
    }

    for (uint32_t i = 0u; i < s->bm; ++i) {
        const uint8_t *a_row = s->vtcm_a + (size_t)i * s->kt * 2048u;
        const uint8_t *a_lo  = s->dual_act ? (s->vtcm_a_lo + (size_t)i * s->kt * 2048u) : NULL;
        for (uint32_t j = 0u; j < s->bn; ++j) {
            const uint8_t *b_p = s->vtcm_b + (size_t)j * s->kt * s->hmx_btb;
            uint8_t *ct = s->vtcm_c + ((size_t)i * s->bn + j) * 8192u;
            hf_hmx_mpy_kloop_int(a_row, b_p, s->kt, s->hmx_btb, s->is_int4_1x, false);
            hf_hmx_drain_4bank_int(ct, ct + 2048u, ct + 4096u, ct + 6144u);
            if (s->dual_act) {
                uint8_t *cl = s->vtcm_c_lo + ((size_t)i * s->bn + j) * 8192u;
                hf_hmx_mpy_kloop_int(a_lo, b_p, s->kt, s->hmx_btb, false, false);
                hf_hmx_drain_4bank_int(cl, cl + 2048u, cl + 4096u, cl + 6144u);
            }
        }
    }
    if (s->inline_hot) hf_hmx_run_hot_f16_inline(s);
}

static inline HVX_Vector hf_int_dequant_vec(
    HVX_Vector vr, HVX_Vector vl, HVX_Vector v_sw, HVX_Vector v_ws,
    uint32_t as, uint32_t idx, bool is_int4_2x, bool dual_act
) {
    HVX_Vector acc_i32 = is_int4_2x ? Q6_Vw_vasr_VwR(vr, 4) : vr;
    HVX_Vector vc = Q6_Vw_vsub_VwVw(acc_i32, Q6_Vw_vmpyie_VwVuh(v_ws, Q6_V_vsplat_R(hf_strip_zp[as][0][idx])));
    HVX_Vector vo = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vc), Q6_Vsf_vmpy_VsfVsf(v_sw, hf_vsplat_f32(hf_strip_sa[as][0][idx])));
    if (dual_act) {
        HVX_Vector vcl = Q6_Vw_vsub_VwVw(vl, Q6_Vw_vmpyie_VwVuh(v_ws, Q6_V_vsplat_R(hf_strip_zp[as][1][idx])));
        HVX_Vector vol = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vcl), Q6_Vsf_vmpy_VsfVsf(v_sw, hf_vsplat_f32(hf_strip_sa[as][1][idx])));
        vo = Q6_Vsf_vadd_VsfVsf(vo, vol);
    }
    return vo;
}

static void hf_hvx_unpack_c_int(uint32_t ith, uint32_t nth, void *arg) {
    hf_hmx_int_ctx_t *s = (hf_hmx_int_ctx_t *)arg;
    const uint32_t r_base = s->m0 * 64u;
    const uint32_t bn32   = s->is_int4_2x ? (s->bn * 2u) : s->bn;
    const uint32_t n0_32  = s->is_int4_2x ? (s->n0 * 2u) : s->n0;
    const uint32_t as     = s->a_slot;

    if (s->c_is_f16 && ((bn32 & 1u) == 0u)) {
        const uint32_t bn64 = bn32 >> 1;
        const uint32_t tot_p = s->bm * bn64;
        if (!s->c_is_bf16) {
            for (uint32_t p = ith; p < tot_p; p += nth) {
                const uint32_t bi = p / bn64, bj64 = p % bn64;
                const uint32_t bj0 = bj64 * 2u, bj1 = bj0 + 1u;
                const uint32_t mb = (s->m0 + bi) * 64u;
                const uint32_t nb0 = (n0_32 + bj0) * 32u, nb1 = (n0_32 + bj1) * 32u;
                if (nb0 >= s->N) continue;
                const bool has_b = (nb1 < s->N);
                const size_t t0 = (size_t)bi * bn32 + bj0;
                const size_t t1 = (size_t)bi * bn32 + bj1;

                const HVX_Vector v_swa = hf_load_u(s->col_scale + nb0);
                const HVX_Vector v_wsa = s->col_wsum ? hf_load_u(s->col_wsum + nb0) : Q6_V_vzero();
                const HVX_Vector v_swb = has_b ? hf_load_u(s->col_scale + nb1) : Q6_V_vzero();
                const HVX_Vector v_wsb = (has_b && s->col_wsum) ? hf_load_u(s->col_wsum + nb1) : Q6_V_vzero();

                const uint8_t *ca = s->vtcm_c + t0 * 8192u, *cb = s->vtcm_c + t1 * 8192u;
                const uint8_t *la = s->dual_act ? (s->vtcm_c_lo + t0 * 8192u) : NULL;
                const uint8_t *lb = s->dual_act ? (s->vtcm_c_lo + t1 * 8192u) : NULL;
                for (uint32_t rg = 0u; rg < 16u; ++rg) {
                    const uint32_t rm0 = mb + rg * 4u;
                    if (rm0 >= s->M) break;
                    HVX_Vector vra[4], vrb[4], vla[4], vlb[4];
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(ca + 0u))[rg],    ((const HVX_Vector *)(ca + 2048u))[rg],
                                           ((const HVX_Vector *)(ca + 4096u))[rg], ((const HVX_Vector *)(ca + 6144u))[rg],
                                           &vra[0], &vra[1], &vra[2], &vra[3]);
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(cb + 0u))[rg],    ((const HVX_Vector *)(cb + 2048u))[rg],
                                           ((const HVX_Vector *)(cb + 4096u))[rg], ((const HVX_Vector *)(cb + 6144u))[rg],
                                           &vrb[0], &vrb[1], &vrb[2], &vrb[3]);
                    if (s->dual_act) {
                        hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(la + 0u))[rg],    ((const HVX_Vector *)(la + 2048u))[rg],
                                               ((const HVX_Vector *)(la + 4096u))[rg], ((const HVX_Vector *)(la + 6144u))[rg],
                                               &vla[0], &vla[1], &vla[2], &vla[3]);
                        hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(lb + 0u))[rg],    ((const HVX_Vector *)(lb + 2048u))[rg],
                                               ((const HVX_Vector *)(lb + 4096u))[rg], ((const HVX_Vector *)(lb + 6144u))[rg],
                                               &vlb[0], &vlb[1], &vlb[2], &vlb[3]);
                    } else {
                        for (uint32_t q = 0u; q < 4u; ++q) { vla[q] = vlb[q] = Q6_V_vzero(); }
                    }
                    HVX_Vector vha[4], vhb[4];
                    if (s->inline_hot) {
                        const uint32_t fbi = (rg < 8u) ? (bi * 2u) : (bi * 2u + 1u);
                        const uint32_t fr0 = (rg & 7u) * 2u;
                        const HVX_Vector *hta = (const HVX_Vector *)(s->vtcm_c_hot + ((size_t)fbi * bn32 + bj0) * 1024u);
                        HVX_VectorPair ha0 = hf_hmx_f16_to_f32pair(hta[fr0]);
                        HVX_VectorPair ha1 = hf_hmx_f16_to_f32pair(hta[fr0 + 1u]);
                        vha[0] = Q6_V_lo_W(ha0); vha[1] = Q6_V_hi_W(ha0);
                        vha[2] = Q6_V_lo_W(ha1); vha[3] = Q6_V_hi_W(ha1);
                        if (has_b) {
                            const HVX_Vector *htb = (const HVX_Vector *)(s->vtcm_c_hot + ((size_t)fbi * bn32 + bj1) * 1024u);
                            HVX_VectorPair hb0 = hf_hmx_f16_to_f32pair(htb[fr0]);
                            HVX_VectorPair hb1 = hf_hmx_f16_to_f32pair(htb[fr0 + 1u]);
                            vhb[0] = Q6_V_lo_W(hb0); vhb[1] = Q6_V_hi_W(hb0);
                            vhb[2] = Q6_V_lo_W(hb1); vhb[3] = Q6_V_hi_W(hb1);
                        } else {
                            for (uint32_t q = 0u; q < 4u; ++q) vhb[q] = Q6_V_vzero();
                        }
                    } else {
                        for (uint32_t q = 0u; q < 4u; ++q) { vha[q] = vhb[q] = Q6_V_vzero(); }
                    }
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint32_t r = rm0 + q;
                        if (r >= s->M) break;
                        const uint32_t idx = r - r_base;
                        HVX_Vector yoa = hf_int_dequant_vec(vra[q], vla[q], v_swa, v_wsa, as, idx, s->is_int4_2x, s->dual_act);
                        if (s->inline_hot) {
                            const HVX_Vector v_hs = hf_vsplat_f32(s->hot_row_scale ? (s->hot_out_scale * s->hot_row_scale[r]) : s->hot_out_scale);
                            yoa = Q6_Vsf_vadd_VsfVsf(yoa, Q6_Vsf_vmpy_VsfVsf(vha[q], v_hs));
                        }
                        if (has_b) {
                            HVX_Vector yob = hf_int_dequant_vec(vrb[q], vlb[q], v_swb, v_wsb, as, idx, s->is_int4_2x, s->dual_act);
                            if (s->inline_hot) {
                                const HVX_Vector v_hs = hf_vsplat_f32(s->hot_row_scale ? (s->hot_out_scale * s->hot_row_scale[r]) : s->hot_out_scale);
                                yob = Q6_Vsf_vadd_VsfVsf(yob, Q6_Vsf_vmpy_VsfVsf(vhb[q], v_hs));
                            }
                            hf_store_u(s->c_f16 + (size_t)r * s->N + nb0, hf_f32pair_to_seq_f16(yoa, yob));
                        } else {
                            uint8_t tmp[128] __attribute__((aligned(128)));
                            *(HVX_Vector *)tmp = hf_f32pair_to_seq_f16(yoa, Q6_V_vzero());
                            memcpy(s->c_f16 + (size_t)r * s->N + nb0, tmp, 64u);
                        }
                    }
                }
            }
            return;
        }
        for (uint32_t p = ith; p < tot_p; p += nth) {
            const uint32_t bi = p / bn64, bj64 = p % bn64;
            const uint32_t bj0 = bj64 * 2u, bj1 = bj0 + 1u;
            const uint32_t mb = (s->m0 + bi) * 64u;
            const uint32_t nb0 = (n0_32 + bj0) * 32u, nb1 = (n0_32 + bj1) * 32u;
            if (nb0 >= s->N) continue;
            const bool has_b = (nb1 < s->N);
            const size_t t0 = (size_t)bi * bn32 + bj0;
            const size_t t1 = (size_t)bi * bn32 + bj1;

            const HVX_Vector v_swa = hf_load_u(s->col_scale + nb0);
            const HVX_Vector v_wsa = s->col_wsum ? hf_load_u(s->col_wsum + nb0) : Q6_V_vzero();
            const HVX_Vector v_swb = has_b ? hf_load_u(s->col_scale + nb1) : Q6_V_vzero();
            const HVX_Vector v_wsb = (has_b && s->col_wsum) ? hf_load_u(s->col_wsum + nb1) : Q6_V_vzero();

            const uint8_t *ca = s->vtcm_c + t0 * 8192u, *cb = s->vtcm_c + t1 * 8192u;
            const uint8_t *la = s->dual_act ? (s->vtcm_c_lo + t0 * 8192u) : NULL;
            const uint8_t *lb = s->dual_act ? (s->vtcm_c_lo + t1 * 8192u) : NULL;
            for (uint32_t rg = 0u; rg < 16u; ++rg) {
                const uint32_t rm0 = mb + rg * 4u;
                if (rm0 >= s->M) break;
                HVX_Vector vra[4], vrb[4], vla[4], vlb[4];
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(ca + 0u))[rg],    ((const HVX_Vector *)(ca + 2048u))[rg],
                                       ((const HVX_Vector *)(ca + 4096u))[rg], ((const HVX_Vector *)(ca + 6144u))[rg],
                                       &vra[0], &vra[1], &vra[2], &vra[3]);
                hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(cb + 0u))[rg],    ((const HVX_Vector *)(cb + 2048u))[rg],
                                       ((const HVX_Vector *)(cb + 4096u))[rg], ((const HVX_Vector *)(cb + 6144u))[rg],
                                       &vrb[0], &vrb[1], &vrb[2], &vrb[3]);
                if (s->dual_act) {
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(la + 0u))[rg],    ((const HVX_Vector *)(la + 2048u))[rg],
                                           ((const HVX_Vector *)(la + 4096u))[rg], ((const HVX_Vector *)(la + 6144u))[rg],
                                           &vla[0], &vla[1], &vla[2], &vla[3]);
                    hf_hvx_unpack_4bank_rg(((const HVX_Vector *)(lb + 0u))[rg],    ((const HVX_Vector *)(lb + 2048u))[rg],
                                           ((const HVX_Vector *)(lb + 4096u))[rg], ((const HVX_Vector *)(lb + 6144u))[rg],
                                           &vlb[0], &vlb[1], &vlb[2], &vlb[3]);
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) { vla[q] = vlb[q] = Q6_V_vzero(); }
                }
                HVX_Vector vha[4], vhb[4];
                if (s->inline_hot) {
                    const uint32_t fbi = (rg < 8u) ? (bi * 2u) : (bi * 2u + 1u);
                    const uint32_t fr0 = (rg & 7u) * 2u;
                    const HVX_Vector *hta = (const HVX_Vector *)(s->vtcm_c_hot + ((size_t)fbi * bn32 + bj0) * 1024u);
                    HVX_VectorPair ha0 = hf_hmx_f16_to_f32pair(hta[fr0]);
                    HVX_VectorPair ha1 = hf_hmx_f16_to_f32pair(hta[fr0 + 1u]);
                    vha[0] = Q6_V_lo_W(ha0); vha[1] = Q6_V_hi_W(ha0);
                    vha[2] = Q6_V_lo_W(ha1); vha[3] = Q6_V_hi_W(ha1);
                    if (has_b) {
                        const HVX_Vector *htb = (const HVX_Vector *)(s->vtcm_c_hot + ((size_t)fbi * bn32 + bj1) * 1024u);
                        HVX_VectorPair hb0 = hf_hmx_f16_to_f32pair(htb[fr0]);
                        HVX_VectorPair hb1 = hf_hmx_f16_to_f32pair(htb[fr0 + 1u]);
                        vhb[0] = Q6_V_lo_W(hb0); vhb[1] = Q6_V_hi_W(hb0);
                        vhb[2] = Q6_V_lo_W(hb1); vhb[3] = Q6_V_hi_W(hb1);
                    } else {
                        for (uint32_t q = 0u; q < 4u; ++q) vhb[q] = Q6_V_vzero();
                    }
                } else {
                    for (uint32_t q = 0u; q < 4u; ++q) { vha[q] = vhb[q] = Q6_V_vzero(); }
                }
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t r = rm0 + q;
                    if (r >= s->M) break;
                    const uint32_t idx = r - r_base;
                    HVX_Vector yoa = hf_int_dequant_vec(vra[q], vla[q], v_swa, v_wsa, as, idx, s->is_int4_2x, s->dual_act);
                    if (s->inline_hot) {
                        const HVX_Vector v_hs = hf_vsplat_f32(s->hot_row_scale ? (s->hot_out_scale * s->hot_row_scale[r]) : s->hot_out_scale);
                        yoa = Q6_Vsf_vadd_VsfVsf(yoa, Q6_Vsf_vmpy_VsfVsf(vha[q], v_hs));
                    }
                    if (has_b) {
                        HVX_Vector yob = hf_int_dequant_vec(vrb[q], vlb[q], v_swb, v_wsb, as, idx, s->is_int4_2x, s->dual_act);
                        if (s->inline_hot) {
                            const HVX_Vector v_hs = hf_vsplat_f32(s->hot_row_scale ? (s->hot_out_scale * s->hot_row_scale[r]) : s->hot_out_scale);
                            yob = Q6_Vsf_vadd_VsfVsf(yob, Q6_Vsf_vmpy_VsfVsf(vhb[q], v_hs));
                        }
                        hf_store_u(s->c_f16 + (size_t)r * s->N + nb0, hf_f32pair_to_seq_bf16_rne(yoa, yob));
                    } else {
                        uint8_t tmp[128] __attribute__((aligned(128)));
                        *(HVX_Vector *)tmp = hf_f32pair_to_seq_bf16_rne(yoa, Q6_V_vzero());
                        memcpy(s->c_f16 + (size_t)r * s->N + nb0, tmp, 64u);
                    }
                }
            }
        }
        return;
    }

    const uint32_t tot = s->bm * bn32;
    for (uint32_t t = ith; t < tot; t += nth) {
        const uint32_t bi = t / bn32, bj32 = t % bn32;
        const uint32_t mb = (s->m0 + bi) * 64u, nb = (n0_32 + bj32) * 32u;
        if (nb >= s->N) continue;
        HVX_Vector v_sw = hf_load_u(s->col_scale + nb);
        HVX_Vector v_ws = s->col_wsum ? hf_load_u(s->col_wsum + nb) : Q6_V_vzero();
        const uint8_t *ct = s->vtcm_c + (size_t)t * 8192u;
        const HVX_Vector *o0 = (const HVX_Vector *)(ct + 0u),    *o1 = (const HVX_Vector *)(ct + 2048u);
        const HVX_Vector *o2 = (const HVX_Vector *)(ct + 4096u), *o3 = (const HVX_Vector *)(ct + 6144u);
        const uint8_t *cl = s->dual_act ? (s->vtcm_c_lo + (size_t)t * 8192u) : NULL;
        const HVX_Vector *l0 = (const HVX_Vector *)(cl + 0u),    *l1 = (const HVX_Vector *)(cl + 2048u);
        const HVX_Vector *l2 = (const HVX_Vector *)(cl + 4096u), *l3 = (const HVX_Vector *)(cl + 6144u);
        for (uint32_t rg = 0u; rg < 16u; ++rg) {
            const uint32_t rm0 = mb + rg * 4u;
            if (rm0 >= s->M) break;
            HVX_Vector vr[4], vl[4];
            hf_hvx_unpack_4bank_rg(o0[rg], o1[rg], o2[rg], o3[rg], &vr[0], &vr[1], &vr[2], &vr[3]);
            if (s->dual_act) hf_hvx_unpack_4bank_rg(l0[rg], l1[rg], l2[rg], l3[rg], &vl[0], &vl[1], &vl[2], &vl[3]);
            else { for (uint32_t q = 0u; q < 4u; ++q) vl[q] = Q6_V_vzero(); }
            HVX_Vector vh[4];
            if (s->inline_hot) {
                const uint32_t fbi = (rg < 8u) ? (bi * 2u) : (bi * 2u + 1u);
                const uint32_t fr0 = (rg & 7u) * 2u;
                const HVX_Vector *ht = (const HVX_Vector *)(s->vtcm_c_hot + ((size_t)fbi * bn32 + bj32) * 1024u);
                HVX_VectorPair hp0 = hf_hmx_f16_to_f32pair(ht[fr0]);
                HVX_VectorPair hp1 = hf_hmx_f16_to_f32pair(ht[fr0 + 1u]);
                vh[0] = Q6_V_lo_W(hp0); vh[1] = Q6_V_hi_W(hp0);
                vh[2] = Q6_V_lo_W(hp1); vh[3] = Q6_V_hi_W(hp1);
            } else {
                for (uint32_t q = 0u; q < 4u; ++q) vh[q] = Q6_V_vzero();
            }
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t r = rm0 + q; if (r >= s->M) break;
                const uint32_t idx = r - r_base;
                HVX_Vector vo = hf_int_dequant_vec(vr[q], vl[q], v_sw, v_ws, as, idx, s->is_int4_2x, s->dual_act);
                if (s->inline_hot) {
                    const HVX_Vector v_hs = hf_vsplat_f32(s->hot_row_scale ? (s->hot_out_scale * s->hot_row_scale[r]) : s->hot_out_scale);
                    vo = Q6_Vsf_vadd_VsfVsf(vo, Q6_Vsf_vmpy_VsfVsf(vh[q], v_hs));
                }
                if (!s->c_is_f16) {
                    hf_store_u(s->c_f32 + (size_t)r * s->N + nb, vo);
                } else {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    *(HVX_Vector *)tmp = s->c_is_bf16
                        ? hf_f32pair_to_seq_bf16_rne(vo, Q6_V_vzero())
                        : hf_f32pair_to_seq_f16(vo, Q6_V_vzero());
                    memcpy(s->c_f16 + (size_t)r * s->N + nb, tmp, 64u);
                }
            }
        }
    }
}

static inline size_t hf_int_vtcm_bytes_ex(
    uint32_t bm, uint32_t bn, uint32_t kt, size_t b_col_b, size_t p_col_b,
    bool is_vlut, bool is_int4_2x, bool dual_act, bool use_db, bool use_pipe,
    bool use_ring3, bool use_db_a, bool use_stagger,
    uint32_t kt_hot, size_t sz_b_hot
) {
    const size_t sz_b  = HF_ALIGN_UP((size_t)bn * b_col_b, 2048u);
    const size_t sz_p  = is_vlut ? HF_ALIGN_UP((size_t)bn * p_col_b, 2048u) : 0u;
    const size_t sz_a1 = HF_ALIGN_UP((size_t)bm * (size_t)kt * 2048u, 2048u);
    const size_t sz_c1 = HF_ALIGN_UP((size_t)bm * (size_t)bn * (is_int4_2x ? 16384u : 8192u), 2048u);
    const size_t p_cnt = (use_db && is_vlut) ? (use_ring3 ? 2u : 1u) : 0u;
    const size_t a_cnt = (dual_act ? 2u : 1u) * (use_db_a ? 2u : 1u);
    const size_t b_tot = use_db ? (hf_stagger_2k(sz_b, use_stagger) + sz_b) : sz_b;
    const size_t c_grp = (dual_act ? 2u : 1u) * sz_c1;
    const size_t c_tot = use_pipe ? (hf_stagger_2k(c_grp, use_stagger) + c_grp) : c_grp;
    size_t hot_tot = 0u;
    if (kt_hot > 0u) {
        const size_t sz_ah = HF_ALIGN_UP((size_t)(bm * 2u) * (size_t)kt_hot * 2048u, 2048u);
        const size_t sz_ch = HF_ALIGN_UP((size_t)(bm * 2u) * (size_t)bn * 2048u, 2048u);
        hot_tot = sz_b_hot + (use_db_a ? 2u : 1u) * sz_ah + (use_pipe ? 2u : 1u) * sz_ch;
    }
    return 4096u + b_tot + p_cnt * sz_p + a_cnt * sz_a1 + c_tot + hot_tot;
}

static inline size_t hf_int_vtcm_bytes(
    uint32_t bm, uint32_t bn, uint32_t kt, size_t b_col_b, size_t p_col_b,
    bool is_vlut, bool is_int4_2x, bool dual_act, bool use_db, bool use_pipe,
    bool use_ring3, bool use_db_a, bool use_stagger
) {
    return hf_int_vtcm_bytes_ex(bm, bn, kt, b_col_b, p_col_b, is_vlut, is_int4_2x, dual_act,
                                use_db, use_pipe, use_ring3, use_db_a, use_stagger, 0u, 0u);
}

static bool hf_pick_int_tile_ex2(
    size_t vtcm_size, uint32_t mt, uint32_t nt_blk, uint32_t kt,
    size_t a_row_b, size_t b_col_b, size_t p_col_b, size_t c_blk_b,
    bool is_vlut, bool is_int4_2x, bool dual_act, bool use_db, bool use_pipe,
    bool use_ring3, bool use_db_a, bool prefer_even_bn,
    uint32_t kt_hot, size_t sz_b_hot,
    uint32_t *out_bm, uint32_t *out_bn
) {
    (void)a_row_b;
    const size_t lim    = hf_vtcm_safe_limit(vtcm_size);
    const size_t fixed_h = 4096u + sz_b_hot;
    const size_t avail  = (lim > fixed_h) ? (lim - fixed_h) : 0u;
    const size_t p_cnt  = (use_db && is_vlut) ? (use_ring3 ? 2u : 1u) : 0u;
    const size_t a_mul  = (dual_act ? 2u : 1u) * (use_db_a ? 2u : 1u);
    const uint32_t bm_cap = HF_MIN(mt, HF_MIN(HF_MAX_BM_64, (uint32_t)HTR_OP20_BM));
    const uint32_t min_bn = HF_MIN(nt_blk, 2u);
    const size_t src_w_b  = is_vlut ? (p_col_b + (size_t)kt * 512u) : b_col_b;
    const size_t c_hot_b  = (kt_hot > 0u) ? 4096u : 0u;

    uint32_t best_bm = 0u, best_bn = 0u;
    uint64_t best_cost = ~0ULL;

    for (uint32_t bm_try = bm_cap; bm_try >= 1u; --bm_try) {
        const uint32_t ns     = (mt + bm_try - 1u) / bm_try;
        const uint32_t bm_bal = (mt + ns - 1u) / ns;
        if (bm_bal != bm_try && bm_try > 1u) continue;

        const size_t sz_a_try = HF_ALIGN_UP((size_t)bm_bal * (size_t)kt * 2048u, 2048u) * a_mul
                              + ((kt_hot > 0u) ? ((use_db_a ? 2u : 1u) * HF_ALIGN_UP((size_t)(bm_bal * 2u) * (size_t)kt_hot * 2048u, 2048u)) : 0u);
        if (sz_a_try >= avail) continue;
        const size_t rem_v = avail - sz_a_try;
        const size_t per_n = (use_db ? 2u : 1u) * b_col_b + p_cnt * p_col_b
                           + (use_pipe ? 2u : 1u) * (size_t)bm_bal * (c_blk_b + c_hot_b);
        uint32_t bn = per_n ? (uint32_t)(rem_v / per_n) : 0u;
        if (bn > nt_blk) bn = nt_blk;
        if ((uint32_t)HTR_OP20_BN > 0u && bn > (uint32_t)HTR_OP20_BN) bn = (uint32_t)HTR_OP20_BN;
        while (bn > 0u && hf_int_vtcm_bytes_ex(bm_bal, bn, kt, b_col_b, p_col_b, is_vlut, is_int4_2x,
                                               dual_act, use_db, use_pipe, use_ring3, use_db_a, false,
                                               kt_hot, sz_b_hot) > lim) {
            bn--;
        }
        if (prefer_even_bn && !is_int4_2x && bn >= 4u && (bn & 1u) != 0u && bn < nt_blk) {
            bn--;
        }
        if (bn < min_bn && bm_bal > 1u) continue;
        if (bn < 1u) continue;

        const uint32_t S = (nt_blk + bn - 1u) / bn;
        const uint64_t pass_cost = (uint64_t)ns * (uint64_t)nt_blk * (uint64_t)src_w_b;
        const uint64_t step_cost = (uint64_t)ns * (uint64_t)S * 65536ULL;
        const uint64_t tail_cost = (uint64_t)(ns * bm_bal - mt) * (uint64_t)nt_blk * 128ULL;
        const uint64_t tot_cost  = pass_cost + step_cost + tail_cost;
        if (tot_cost < best_cost) {
            best_cost = tot_cost;
            best_bm   = bm_bal;
            best_bn   = bn;
        }
    }
    if (best_bm == 0u || best_bn == 0u) return false;
    if (hf_int_vtcm_bytes_ex(best_bm, best_bn, kt, b_col_b, p_col_b, is_vlut, is_int4_2x,
                             dual_act, use_db, use_pipe, use_ring3, use_db_a, false,
                             kt_hot, sz_b_hot) > lim) {
        return false;
    }
    *out_bm = best_bm;
    *out_bn = best_bn;
    return true;
}

static bool hf_pick_int_tile_ex(
    size_t vtcm_size, uint32_t mt, uint32_t nt_blk, uint32_t kt,
    size_t a_row_b, size_t b_col_b, size_t p_col_b, size_t c_blk_b,
    bool is_vlut, bool is_int4_2x, bool dual_act, bool use_db, bool use_pipe,
    bool use_ring3, bool use_db_a, bool prefer_even_bn,
    uint32_t *out_bm, uint32_t *out_bn
) {
    return hf_pick_int_tile_ex2(vtcm_size, mt, nt_blk, kt, a_row_b, b_col_b, p_col_b, c_blk_b,
                                is_vlut, is_int4_2x, dual_act, use_db, use_pipe, use_ring3,
                                use_db_a, prefer_even_bn, 0u, 0u, out_bm, out_bn);
}

static bool hf_pick_int_tile(
    size_t vtcm_size, uint32_t mt, uint32_t nt_blk, uint32_t kt,
    size_t a_row_b, size_t b_col_b, size_t p_col_b, size_t c_blk_b,
    bool is_vlut, bool is_int4_2x, bool dual_act, bool use_db, bool use_pipe,
    bool use_ring3, bool use_db_a,
    uint32_t *out_bm, uint32_t *out_bn
) {
    return hf_pick_int_tile_ex(vtcm_size, mt, nt_blk, kt, a_row_b, b_col_b, p_col_b, c_blk_b,
                               is_vlut, is_int4_2x, dual_act, use_db, use_pipe, use_ring3,
                               use_db_a, false, out_bm, out_bn);
}

typedef struct {
    hf_hmx_int_ctx_t *unp_c;
    hf_hmx_int_ctx_t *unp_b;
    hf_hmx_int_ctx_t *pack_a;
    hf_hvx_fn         unpack_b_fn;
    bool              do_c;
    bool              do_b;
    bool              do_pack_a;
} hf_r3_comb_t;

static void hf_hvx_r3_combined_int(uint32_t ith, uint32_t nth, void *arg) {
    hf_r3_comb_t *cb = (hf_r3_comb_t *)arg;
    if (cb->do_b)      cb->unpack_b_fn(ith, nth, cb->unp_b);
    if (cb->do_c)      hf_hvx_unpack_c_int(ith, nth, cb->unp_c);
    if (cb->do_pack_a) hf_hvx_pack_a_int(ith, nth, cb->pack_a);
}

#include "hf_sparse_w8a8x2_dsp.h"

static int hf_run_hmx_int(hf_env_t *env, const hf_op_desc_t *d, hf_op_stats_t *st) {
    const bool is_vlut1        = (d->weight_fmt == HF_FMT_VLUT4_SINGLE);
    const bool is_vlut2        = (d->weight_fmt == HF_FMT_VLUT4_TWO_LEVEL);
    const bool is_mulscale_m8  = (d->weight_fmt == HF_FMT_MULSCALE_M8);
    const bool is_vlut         = is_vlut1 || is_vlut2 || is_mulscale_m8;
    const bool is_int4_1x      = (d->weight_fmt == HF_FMT_INT4_1X_HMX);
    const bool is_int4_2x      = (d->weight_fmt == HF_FMT_INT4_2X_HMX);
    const bool dual_act        = (d->act_mode == HF_ACT_U8_DUAL_RES) && (d->weight_fmt == HF_FMT_INT8_HMX);
    if (dual_act && (d->param[2] != 1u) && (d->m <= HF_SPARSE_MAX_M)) {
        return hf_run_sparse_w8a8x2(env, d, st);
    }
    const bool two_segs_64     = (d->flags & HF_FLAG_TWO_LVL_64) != 0u;
    const bool use_swap        = ((d->flags & HF_FLAG_USE_SWAPACC) != 0u) && !is_int4_2x;
    const bool a_is_bf16_rot   = (d->flags & (HF_FLAG_A_IS_BF16_ROT | HF_FLAG_EXT_F23_OUT_BF16_ROT)) != 0u;
    const bool a_is_scaled_f16 = (!a_is_bf16_rot) &&
                                 ((d->flags & (HF_FLAG_A_IS_SCALED_FP16 | HF_FLAG_EXT_F23_OUT_SCALED_FP16)) != 0u);
    const bool c_is_bf16       = (d->flags & HF_FLAG_EXT_QKV_BF16) != 0u;
    const bool c_is_f16        = c_is_bf16 || ((d->flags & HF_FLAG_EXT_C_IS_F16) != 0u);

    if (!d->m || !d->n || !d->k || (d->k % 128u) != 0u || d->k > HF_MAX_K_SCR) return -12;
    const uint32_t kt = d->k / 32u;
    if ((is_vlut2 || is_mulscale_m8) && (kt % 4u) != 0u) return -13;

    const uint32_t src_btb = (is_vlut2 || is_mulscale_m8) ? 544u : ((is_vlut1 || is_int4_1x) ? 512u : 1024u);
    const uint32_t hmx_btb = is_int4_1x ? 512u : 1024u;
    const uint32_t mt      = (d->m + 63u) / 64u;
    const uint32_t nt_blk  = is_int4_2x ? ((d->n + 63u) / 64u) : ((d->n + 31u) / 32u);

    const bool inline_hot = ((d->flags & HF_FLAG_OP20_INLINE_HOT_FP16) != 0u) &&
                            (!is_int4_2x) && (!dual_act);
    uint32_t K_hot = 0u, kt_hot = 0u;
    size_t sz_b_hot = 0u;
    if (inline_hot) {
        K_hot = d->h_mid;
        if (!K_hot || (K_hot & 63u) != 0u || K_hot > 256u || !d->va_b2 || !d->va_b3) return -16;
        kt_hot   = K_hot >> 5;
        sz_b_hot = HF_ALIGN_UP((size_t)nt_blk * (size_t)kt_hot * 2048u, 2048u);
    }

    const size_t a_row_b = (size_t)kt * 2048u * (dual_act ? 2u : 1u);
    const size_t b_col_b = (size_t)kt * hmx_btb;
    const size_t p_col_b = is_vlut ? ((size_t)kt * src_btb) : 0u;
    const size_t c_blk_b = (is_int4_2x ? 16384u : 8192u) * (dual_act ? 2u : 1u);
    const bool use_db    = ((d->flags & HF_FLAG_USE_DMA_B) != 0u) && (env->n_dma > 0u) && (env->dma_start != NULL);
    const bool use_pipe  = use_db && (env->hmx_start != NULL) && (env->hmx_wait != NULL);

    bool use_ring3 = use_pipe && is_vlut;
    uint32_t bm = 1u, bn = 1u;
    if (use_ring3) {
        if (!hf_pick_int_tile_ex2(env->vtcm_size, mt, nt_blk, kt, a_row_b, b_col_b, p_col_b, c_blk_b,
                                  is_vlut, is_int4_2x, dual_act, use_db, use_pipe, true, false, c_is_f16,
                                  kt_hot, sz_b_hot, &bm, &bn)) {
            use_ring3 = false;
        }
    }
    if (!use_ring3) {
        if (!hf_pick_int_tile_ex2(env->vtcm_size, mt, nt_blk, kt, a_row_b, b_col_b, p_col_b, c_blk_b,
                                  is_vlut, is_int4_2x, dual_act, use_db, use_pipe, false, false, c_is_f16,
                                  kt_hot, sz_b_hot, &bm, &bn)) {
            return -14;
        }
    }

    const uint32_t ns_base = (mt + bm - 1u) / bm;
    const uint32_t s_base  = (nt_blk + bn - 1u) / bn;
    bool use_db_a = false;
    if ((HTR_OP20_DB_A != 0u) && use_pipe && (mt > bm)) {
        const bool w_res_try = (nt_blk <= bn);
        const bool db_b_try  = w_res_try ? false : use_db;
        const bool r3_try    = w_res_try ? false : use_ring3;
        uint32_t bm_db = 0u, bn_db = 0u;
        if (hf_pick_int_tile_ex2(env->vtcm_size, mt, nt_blk, kt, a_row_b, b_col_b, p_col_b, c_blk_b,
                                 is_vlut, is_int4_2x, dual_act, db_b_try, use_pipe, r3_try, true, c_is_f16,
                                 kt_hot, sz_b_hot, &bm_db, &bn_db)) {
            const uint32_t ns_db = (mt + bm_db - 1u) / bm_db;
            const uint32_t s_db  = (nt_blk + bn_db - 1u) / bn_db;
            const bool no_bloat  = (ns_db < ns_base) || (ns_db == ns_base && (ns_db * s_db) <= (ns_base * s_base));
            if (no_bloat &&
                ((w_res_try && bn_db >= nt_blk) ||
                 (!w_res_try && bn_db >= HF_MIN(nt_blk, 2u) && s_db >= 2u))) {
                use_db_a = true;
                bm = bm_db;
                bn = bn_db;
            }
        }
    }

    const bool weight_res = use_pipe && (nt_blk <= bn);
    const bool alloc_db_b = use_db && !weight_res;
    const bool alloc_r3   = use_ring3 && !weight_res;
    const size_t lim      = hf_vtcm_safe_limit(env->vtcm_size);

    const bool use_stagger = (hf_int_vtcm_bytes_ex(bm, bn, kt, b_col_b, p_col_b, is_vlut, is_int4_2x,
                                                   dual_act, alloc_db_b, use_pipe, alloc_r3, use_db_a, true,
                                                   kt_hot, sz_b_hot) <= lim);

    uint8_t *vtcm = env->vtcm_base;
    uint8_t *vs0 = vtcm + 0u, *vs1 = vtcm + 256u, *vs2 = vtcm + 512u, *vs3 = vtcm + 768u;
    uint8_t *vtcm_s_f16 = vtcm + 2048u;
    hf_hmx_init_scale_int_zb(vs0, 0u);  hf_hmx_init_scale_int_zb(vs1, 8u);
    hf_hmx_init_scale_int_zb(vs2, 16u); hf_hmx_init_scale_int_zb(vs3, 24u);
    if (inline_hot) hf_hmx_init_scale_f16_uniform(vtcm_s_f16, 0x3C00u);

    const size_t sz_b     = HF_ALIGN_UP((size_t)bn * b_col_b, 2048u);
    const size_t sz_p     = is_vlut ? HF_ALIGN_UP((size_t)bn * p_col_b, 2048u) : 0u;
    const size_t sz_a1    = HF_ALIGN_UP((size_t)bm * kt * 2048u, 2048u);
    const size_t sz_c1    = HF_ALIGN_UP((size_t)bm * bn * (is_int4_2x ? 16384u : 8192u), 2048u);
    const size_t sz_a_hot = inline_hot ? HF_ALIGN_UP((size_t)(bm * 2u) * kt_hot * 2048u, 2048u) : 0u;
    const size_t sz_c_hot = inline_hot ? HF_ALIGN_UP((size_t)(bm * 2u) * bn * 2048u, 2048u) : 0u;
    const size_t st_b     = hf_stagger_2k(sz_b, alloc_db_b && use_stagger);
    const size_t c_grp    = (dual_act ? 2u : 1u) * sz_c1;
    const size_t st_c     = hf_stagger_2k(c_grp, use_pipe && use_stagger);

    uint8_t *p = vtcm + 4096u;
    __fp16  *vb_hot  = inline_hot ? (__fp16 *)p : NULL; if (inline_hot) p += sz_b_hot;
    uint8_t *vb0     = p; p += alloc_db_b ? st_b : sz_b;
    uint8_t *vb1     = alloc_db_b ? p : vb0; if (alloc_db_b) p += sz_b;
    uint8_t *vp0     = (alloc_db_b && is_vlut) ? p : NULL; if (vp0) p += sz_p;
    uint8_t *vp1     = (alloc_r3 && vp0) ? p : vp0;        if (alloc_r3 && vp0) p += sz_p;
    uint8_t *va0     = p; p += sz_a1;
    uint8_t *va1     = use_db_a ? p : va0; if (use_db_a) p += sz_a1;
    uint8_t *va_lo0  = dual_act ? p : NULL; if (dual_act) p += sz_a1;
    uint8_t *va_lo1  = (dual_act && use_db_a) ? p : va_lo0; if (dual_act && use_db_a) p += sz_a1;
    uint8_t *vc0     = p;
    uint8_t *vc0_lo  = dual_act ? (vc0 + sz_c1) : NULL;
    p += use_pipe ? st_c : c_grp;
    uint8_t *vc1     = use_pipe ? p : vc0;
    uint8_t *vc1_lo  = (use_pipe && dual_act) ? (vc1 + sz_c1) : vc0_lo;
    if (use_pipe) p += c_grp;
    __fp16  *va_hot0 = inline_hot ? (__fp16 *)p : NULL; if (inline_hot) p += sz_a_hot;
    __fp16  *va_hot1 = (inline_hot && use_db_a) ? (__fp16 *)p : va_hot0; if (inline_hot && use_db_a) p += sz_a_hot;
    __fp16  *vc_hot0 = inline_hot ? (__fp16 *)p : NULL; if (inline_hot) p += sz_c_hot;
    __fp16  *vc_hot1 = (inline_hot && use_pipe) ? (__fp16 *)p : vc_hot0; if (inline_hot && use_pipe) p += sz_c_hot;
    const size_t vtcm_used = (size_t)(p - vtcm);
    if (vtcm_used > env->vtcm_size) return -15;

    uint8_t lut_bytes[128] __attribute__((aligned(128)));
    if (is_vlut2) {
        if (d->va_lut && two_segs_64) {
            hf_lut_v2_prep_cb64(lut_bytes, (const int8_t *)(uintptr_t)d->va_lut);
        } else {
            hf_prep_vlut32_2lvl_128(lut_bytes, d->va_lut ? (const int8_t *)(uintptr_t)d->va_lut : NULL);
        }
    } else if (is_vlut1 || is_mulscale_m8) {
        hf_prep_vlut32_1lvl(lut_bytes, d->va_lut ? (const int8_t *)(uintptr_t)d->va_lut : NULL);
    } else {
        memset(lut_bytes, 0, sizeof(lut_bytes));
    }

    hf_hvx_fn unpack_b_fn = is_mulscale_m8 ? hf_hvx_unpack_staged_mulscale_m8 :
                            (is_vlut2
                                ? (two_segs_64 ? hf_hvx_unpack_staged_vlut2_64 : hf_hvx_unpack_staged_vlut2_128)
                                : hf_hvx_unpack_staged_vlut1);

    const uint64_t aux1 = hf_desc_get_aux_va1(d);
    hf_hmx_int_ctx_t s = {
        .env = env, .a_f32 = (const float *)(uintptr_t)d->va_a,
        .a_f16 = (const uint16_t *)(uintptr_t)d->va_a,
        .row_minmax = (a_is_bf16_rot && aux1) ? (const float *)(uintptr_t)aux1 : NULL,
        .row_scale  = (a_is_scaled_f16 && aux1) ? (const float *)(uintptr_t)aux1 : NULL,
        .b_ptr = (const uint8_t *)(uintptr_t)d->va_b,
        .c_f32 = (float *)(uintptr_t)d->va_c,
        .c_f16 = (uint16_t *)(uintptr_t)d->va_c,
        .col_scale = (const float *)(uintptr_t)d->va_scale,
        .col_wsum  = d->va_wsum ? (const int32_t *)(uintptr_t)d->va_wsum : NULL,
        .inv_fold  = d->va_fold ? (const float *)(uintptr_t)d->va_fold : NULL,
        .vs0 = vs0, .vs1 = vs1, .vs2 = vs2, .vs3 = vs3,
        .vtcm_b = vb0, .vtcm_b_pf = vb1, .vtcm_p_pf = vp0,
        .vtcm_a = va0, .vtcm_a_lo = va_lo0, .vtcm_c = vc0, .vtcm_c_lo = vc0_lo,
        .lut_128b = lut_bytes,
        .M = d->m, .N = d->n, .K = d->k, .mt = mt, .nt_blk = nt_blk, .kt = kt,
        .m0 = 0u, .bm = bm, .n0 = 0u, .bn = bn, .pf_n0 = 0u, .pf_bn = 0u,
        .a_slot = 0u, .pack_g0 = 0u, .pack_g1 = bm * 16u,
        .src_btb = src_btb, .hmx_btb = hmx_btb, .fmt = d->weight_fmt,
        .a_is_f16 = a_is_scaled_f16 || ((d->flags & HF_FLAG_A_IS_F32) == 0u),
        .a_is_bf16_rot = a_is_bf16_rot,
        .a_is_scaled_f16 = a_is_scaled_f16,
        .c_is_f16 = c_is_f16,
        .c_is_bf16 = c_is_bf16,
        .is_vlut1 = is_vlut1, .is_vlut2 = is_vlut2, .is_mulscale_m8 = is_mulscale_m8,
        .two_segs_64 = two_segs_64,
        .is_int4_1x = is_int4_1x, .is_int4_2x = is_int4_2x,
        .use_h32 = (!a_is_bf16_rot) && (d->rot_mode == HF_ROT_FWHT32) && ((d->flags & HF_FLAG_A_PREROTATED) == 0u),
        .has_fold = (!a_is_bf16_rot) && ((d->flags & HF_FLAG_HAS_FOLD) != 0u) && (d->va_fold != 0u),
        .dual_act = dual_act, .use_dma = use_db, .use_swap = use_swap,
        .h_hot_f16     = inline_hot ? (const uint16_t *)(uintptr_t)d->va_b2 : NULL,
        .hot_row_scale = (inline_hot && d->va_scale2) ? (const float *)(uintptr_t)d->va_scale2 : NULL,
        .w_hot_hmx     = inline_hot ? (const uint8_t *)(uintptr_t)d->va_b3 : NULL,
        .vtcm_s_f16    = vtcm_s_f16,
        .vtcm_b_hot    = vb_hot,
        .vtcm_a_hot    = va_hot0,
        .vtcm_c_hot    = vc_hot0,
        .K_hot         = K_hot,
        .kt_hot        = kt_hot,
        .hot_inv_a     = 1.0f / 16.0f,
        .hot_out_scale = 16.0f,
        .inline_hot    = inline_hot,
    };

    const uint32_t iters      = d->iters ? d->iters : 1u;
    const uint32_t n_m_strips = (mt + bm - 1u) / bm;
    const uint32_t S          = (nt_blk + bn - 1u) / bn;
    __fp16 *va_hot_arr[2]     = { va_hot0, va_hot1 };
    __fp16 *vc_hot_arr[2]     = { vc_hot0, vc_hot1 };

    for (uint32_t it = 0u; it < iters; ++it) {
        if (inline_hot) {
            if (use_db && env->dma_start != NULL) {
                env->dma_start(env, hf_dma_w_hot_inline, &s);
                env->dma_wait(env);
            } else {
                env->run_hvx(env, hf_hvx_load_w_hot_inline, &s);
            }
        }
        if (weight_res) {
            uint8_t *va_arr[2]    = { va0, va1 };
            uint8_t *va_lo_arr[2] = { va_lo0, va_lo1 };
            uint8_t *vc_arr[2]    = { vc0, vc1 };
            uint8_t *vc_lo_arr[2] = { vc0_lo, vc1_lo };
            hf_hmx_int_ctx_t s_dma, s_hmx, s_unp_c, s_pack;

            s_pack = s; s_pack.m0 = 0u; s_pack.bm = HF_MIN(bm, mt);
            s_pack.a_slot = 0u; s_pack.vtcm_a = va_arr[0]; s_pack.vtcm_a_lo = va_lo_arr[0];
            s_pack.vtcm_a_hot = va_hot_arr[0];
            s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;
            if (!is_vlut) {
                s_dma = s; s_dma.pf_n0 = 0u; s_dma.pf_bn = nt_blk; s_dma.vtcm_b_pf = vb0;
                env->dma_start(env, hf_dma_b_int, &s_dma);
                env->run_hvx(env, hf_hvx_pack_a_int, &s_pack);
                env->dma_wait(env);
            } else {
                hf_hmx_int_ctx_t s_ld = s; s_ld.n0 = 0u; s_ld.bn = nt_blk; s_ld.vtcm_b = vb0;
                hf_r3_comb_t cb0 = { NULL, &s_ld, &s_pack, hf_hvx_load_b_int_sync, false, true, true };
                env->run_hvx(env, hf_hvx_r3_combined_int, &cb0);
            }

            if (use_db_a) {
                for (uint32_t m_idx = 0u; m_idx < n_m_strips; ++m_idx) {
                    const uint32_t a_idx = m_idx & 1u;
                    const uint32_t m0    = m_idx * bm;
                    s_hmx = s; s_hmx.m0 = m0; s_hmx.bm = HF_MIN(bm, mt - m0);
                    s_hmx.n0 = 0u; s_hmx.bn = nt_blk; s_hmx.a_slot = a_idx;
                    s_hmx.vtcm_a = va_arr[a_idx]; s_hmx.vtcm_a_lo = va_lo_arr[a_idx];
                    s_hmx.vtcm_a_hot = va_hot_arr[a_idx];
                    s_hmx.vtcm_b = vb0;
                    s_hmx.vtcm_c = vc_arr[a_idx]; s_hmx.vtcm_c_lo = vc_lo_arr[a_idx];
                    s_hmx.vtcm_c_hot = vc_hot_arr[a_idx];
                    env->hmx_start(env, hf_hmx_run_int_core, &s_hmx);
                    const bool has_prev = (m_idx > 0u);
                    const bool has_next = (m_idx + 1u < n_m_strips);
                    if (has_next) {
                        const uint32_t nm0 = (m_idx + 1u) * bm;
                        const uint32_t na  = a_idx ^ 1u;
                        s_pack = s; s_pack.m0 = nm0; s_pack.bm = HF_MIN(bm, mt - nm0);
                        s_pack.a_slot = na; s_pack.vtcm_a = va_arr[na]; s_pack.vtcm_a_lo = va_lo_arr[na];
                        s_pack.vtcm_a_hot = va_hot_arr[na];
                        s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;
                    }
                    if (has_prev || has_next) {
                        hf_r3_comb_t cb = { &s_unp_c, NULL, &s_pack, unpack_b_fn, has_prev, false, has_next };
                        env->run_hvx(env, hf_hvx_r3_combined_int, &cb);
                    }
                    env->hmx_wait(env);
                    s_unp_c = s_hmx;
                }
                env->run_hvx(env, hf_hvx_unpack_c_int, &s_unp_c);
            } else {
                for (uint32_t m_idx = 0u; m_idx < n_m_strips; ++m_idx) {
                    const uint32_t a_idx = m_idx & 1u;
                    const uint32_t m0    = m_idx * bm;
                    s_hmx = s; s_hmx.m0 = m0; s_hmx.bm = HF_MIN(bm, mt - m0);
                    s_hmx.n0 = 0u; s_hmx.bn = nt_blk; s_hmx.a_slot = a_idx;
                    s_hmx.vtcm_a = va0; s_hmx.vtcm_a_lo = va_lo0; s_hmx.vtcm_a_hot = va_hot0;
                    s_hmx.vtcm_b = vb0; s_hmx.vtcm_c = vc0; s_hmx.vtcm_c_lo = vc0_lo; s_hmx.vtcm_c_hot = vc_hot0;
                    env->run_hmx(env, hf_hmx_run_int_core, &s_hmx);
                    if (m_idx + 1u < n_m_strips) {
                        const uint32_t nm0 = (m_idx + 1u) * bm;
                        s_pack = s; s_pack.m0 = nm0; s_pack.bm = HF_MIN(bm, mt - nm0);
                        s_pack.a_slot = a_idx ^ 1u; s_pack.vtcm_a = va0; s_pack.vtcm_a_lo = va_lo0; s_pack.vtcm_a_hot = va_hot0;
                        s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;
                        hf_r3_comb_t cb = { &s_hmx, NULL, &s_pack, unpack_b_fn, true, false, true };
                        env->run_hvx(env, hf_hvx_r3_combined_int, &cb);
                    } else {
                        env->run_hvx(env, hf_hvx_unpack_c_int, &s_hmx);
                    }
                }
            }
            continue;
        }

        if (use_pipe) {

            uint8_t *va_arr[2]    = { va0, va1 };
            uint8_t *va_lo_arr[2] = { va_lo0, va_lo1 };
            uint8_t *vp_arr[2]    = { vp0, vp1 };
            uint8_t *vb_arr[2]    = { vb0, vb1 };
            uint8_t *vc_arr[2]    = { vc0, vc1 };
            uint8_t *vc_lo_arr[2] = { vc0_lo, vc1_lo };
            const uint32_t total_steps = n_m_strips * S;
            hf_hmx_int_ctx_t s_dma, s_hmx, s_unp_b, s_unp_c, s_pack;

            s_pack = s;
            s_pack.m0 = 0u; s_pack.bm = HF_MIN(bm, mt);
            s_pack.a_slot = 0u; s_pack.vtcm_a = va_arr[0]; s_pack.vtcm_a_lo = va_lo_arr[0];
            s_pack.vtcm_a_hot = va_hot_arr[0];
            s_pack.pack_g0 = 0u; s_pack.pack_g1 = s_pack.bm * 16u;

            s_dma = s;
            s_dma.pf_n0 = 0u; s_dma.pf_bn = HF_MIN(bn, nt_blk);
            s_dma.vtcm_p_pf = vp_arr[0]; s_dma.vtcm_b_pf = vb_arr[0];
            env->dma_start(env, hf_dma_b_int, &s_dma);
            env->run_hvx(env, hf_hvx_pack_a_int, &s_pack);
            env->dma_wait(env);

            if (alloc_r3) {
                s_unp_b = s_dma;
                if (total_steps > 1u) {
                    const uint32_t n1_step = 1u % S;
                    s_dma = s;
                    s_dma.pf_n0 = n1_step * bn; s_dma.pf_bn = HF_MIN(bn, nt_blk - s_dma.pf_n0);
                    s_dma.vtcm_p_pf = vp_arr[1]; s_dma.vtcm_b_pf = vb_arr[1];
                    env->dma_start(env, hf_dma_b_int, &s_dma);
                    env->run_hvx(env, unpack_b_fn, &s_unp_b);
                    env->dma_wait(env);
                } else {
                    env->run_hvx(env, unpack_b_fn, &s_unp_b);
                }

                for (uint32_t gstep = 0u; gstep < total_steps; ++gstep) {
                    const uint32_t m_idx  = gstep / S;
                    const uint32_t n_step = gstep % S;
                    const uint32_t a_idx  = m_idx & 1u;
                    const uint32_t va_sel = use_db_a ? a_idx : 0u;
                    const uint32_t p_idx  = gstep & 1u;
                    const uint32_t n_idx  = p_idx ^ 1u;
                    const uint32_t m0     = m_idx * bm;
                    const uint32_t cur_bm = HF_MIN(bm, mt - m0);
                    const uint32_t n0     = n_step * bn;
                    const uint32_t cur_bn = HF_MIN(bn, nt_blk - n0);

                    s_hmx = s;
                    s_hmx.m0 = m0; s_hmx.bm = cur_bm; s_hmx.n0 = n0; s_hmx.bn = cur_bn;
                    s_hmx.a_slot = a_idx;
                    s_hmx.vtcm_a = va_arr[va_sel]; s_hmx.vtcm_a_lo = va_lo_arr[va_sel];
                    s_hmx.vtcm_a_hot = va_hot_arr[va_sel];
                    s_hmx.vtcm_b = vb_arr[p_idx];
                    s_hmx.vtcm_c = vc_arr[p_idx];  s_hmx.vtcm_c_lo = vc_lo_arr[p_idx];
                    s_hmx.vtcm_c_hot = vc_hot_arr[p_idx];
                    env->hmx_start(env, hf_hmx_run_int_core, &s_hmx);

                    const bool has_next2 = (gstep + 2u < total_steps);
                    if (has_next2) {
                        const uint32_t n2_step = (gstep + 2u) % S;
                        s_dma = s;
                        s_dma.pf_n0 = n2_step * bn;
                        s_dma.pf_bn = HF_MIN(bn, nt_blk - s_dma.pf_n0);
                        s_dma.vtcm_p_pf = vp_arr[p_idx]; s_dma.vtcm_b_pf = vb_arr[p_idx];
                        env->dma_start(env, hf_dma_b_int, &s_dma);
                    }

                    const bool has_prev  = use_db_a ? (gstep > 0u) : (n_step > 0u);
                    const bool has_next1 = (gstep + 1u < total_steps);
                    if (has_next1) {
                        const uint32_t n1_step = (gstep + 1u) % S;
                        s_unp_b = s;
                        s_unp_b.pf_n0 = n1_step * bn;
                        s_unp_b.pf_bn = HF_MIN(bn, nt_blk - s_unp_b.pf_n0);
                        s_unp_b.vtcm_p_pf = vp_arr[n_idx]; s_unp_b.vtcm_b_pf = vb_arr[n_idx];
                    }

                    bool do_pack_a = false;
                    if (use_db_a && (m_idx + 1u < n_m_strips) && (n_step >= 1u)) {
                        const uint32_t next_m0  = (m_idx + 1u) * bm;
                        const uint32_t next_bm  = HF_MIN(bm, mt - next_m0);
                        const uint32_t total_rg = next_bm * 16u;
                        const uint32_t n_avail  = S - 1u;
                        const uint32_t pk       = n_step - 1u;
                        const uint32_t g0       = (pk * total_rg) / n_avail;
                        const uint32_t g1       = ((pk + 1u) * total_rg) / n_avail;
                        if (g1 > g0) {
                            const uint32_t next_a = a_idx ^ 1u;
                            s_pack = s;
                            s_pack.m0 = next_m0; s_pack.bm = next_bm;
                            s_pack.a_slot = next_a;
                            s_pack.vtcm_a = va_arr[next_a]; s_pack.vtcm_a_lo = va_lo_arr[next_a];
                            s_pack.vtcm_a_hot = va_hot_arr[next_a];
                            s_pack.pack_g0 = g0; s_pack.pack_g1 = g1;
                            do_pack_a = true;
                        }
                    }

                    if (has_prev || has_next1 || do_pack_a) {
                        hf_r3_comb_t comb = { &s_unp_c, &s_unp_b, &s_pack, unpack_b_fn, has_prev, has_next1, do_pack_a };
                        env->run_hvx(env, hf_hvx_r3_combined_int, &comb);
                    }
                    env->hmx_wait(env);
                    if (has_next2) env->dma_wait(env);
                    s_unp_c = s_hmx;

                    if (!use_db_a && (n_step + 1u == S)) {
                        if (m_idx + 1u < n_m_strips) {
                            const uint32_t next_m0 = (m_idx + 1u) * bm;
                            const uint32_t next_bm = HF_MIN(bm, mt - next_m0);
                            s_pack = s; s_pack.m0 = next_m0; s_pack.bm = next_bm;
                            s_pack.a_slot = a_idx ^ 1u;
                            s_pack.vtcm_a = va0; s_pack.vtcm_a_lo = va_lo0; s_pack.vtcm_a_hot = va_hot0;
                            s_pack.pack_g0 = 0u; s_pack.pack_g1 = next_bm * 16u;
                            hf_r3_comb_t comb = { &s_unp_c, NULL, &s_pack, unpack_b_fn, true, false, true };
                            env->run_hvx(env, hf_hvx_r3_combined_int, &comb);
                        } else {
                            env->run_hvx(env, hf_hvx_unpack_c_int, &s_unp_c);
                        }
                    }
                }
                if (use_db_a) env->run_hvx(env, hf_hvx_unpack_c_int, &s_unp_c);
            } else {
                if (is_vlut) env->run_hvx(env, unpack_b_fn, &s_dma);
                for (uint32_t gstep = 0u; gstep < total_steps; ++gstep) {
                    const uint32_t m_idx  = gstep / S;
                    const uint32_t n_step = gstep % S;
                    const uint32_t a_idx  = m_idx & 1u;
                    const uint32_t va_sel = use_db_a ? a_idx : 0u;
                    const uint32_t p_idx  = gstep & 1u;
                    const uint32_t n_idx  = p_idx ^ 1u;
                    const uint32_t m0     = m_idx * bm;
                    const uint32_t cur_bm = HF_MIN(bm, mt - m0);
                    const uint32_t n0     = n_step * bn;
                    const uint32_t cur_bn = HF_MIN(bn, nt_blk - n0);

                    s_hmx = s;
                    s_hmx.m0 = m0; s_hmx.bm = cur_bm; s_hmx.n0 = n0; s_hmx.bn = cur_bn;
                    s_hmx.a_slot = a_idx;
                    s_hmx.vtcm_a = va_arr[va_sel]; s_hmx.vtcm_a_lo = va_lo_arr[va_sel];
                    s_hmx.vtcm_a_hot = va_hot_arr[va_sel];
                    s_hmx.vtcm_b = vb_arr[p_idx];
                    s_hmx.vtcm_c = vc_arr[p_idx];  s_hmx.vtcm_c_lo = vc_lo_arr[p_idx];
                    s_hmx.vtcm_c_hot = vc_hot_arr[p_idx];
                    env->hmx_start(env, hf_hmx_run_int_core, &s_hmx);

                    const bool has_next = (gstep + 1u < total_steps);
                    if (has_next) {
                        const uint32_t n1_step = (gstep + 1u) % S;
                        s_dma = s;
                        s_dma.pf_n0 = n1_step * bn;
                        s_dma.pf_bn = HF_MIN(bn, nt_blk - s_dma.pf_n0);
                        s_dma.vtcm_b_pf = vb_arr[n_idx]; s_dma.vtcm_p_pf = vp0;
                        env->dma_start(env, hf_dma_b_int, &s_dma);
                    }

                    const bool has_prev = use_db_a ? (gstep > 0u) : (n_step > 0u);
                    bool do_pack_a = false;
                    if (use_db_a && (m_idx + 1u < n_m_strips) && (n_step >= 1u)) {
                        const uint32_t next_m0  = (m_idx + 1u) * bm;
                        const uint32_t next_bm  = HF_MIN(bm, mt - next_m0);
                        const uint32_t total_rg = next_bm * 16u;
                        const uint32_t n_avail  = S - 1u;
                        const uint32_t pk       = n_step - 1u;
                        const uint32_t g0       = (pk * total_rg) / n_avail;
                        const uint32_t g1       = ((pk + 1u) * total_rg) / n_avail;
                        if (g1 > g0) {
                            const uint32_t next_a = a_idx ^ 1u;
                            s_pack = s;
                            s_pack.m0 = next_m0; s_pack.bm = next_bm;
                            s_pack.a_slot = next_a;
                            s_pack.vtcm_a = va_arr[next_a]; s_pack.vtcm_a_lo = va_lo_arr[next_a];
                            s_pack.vtcm_a_hot = va_hot_arr[next_a];
                            s_pack.pack_g0 = g0; s_pack.pack_g1 = g1;
                            do_pack_a = true;
                        }
                    }

                    if (has_prev || do_pack_a) {
                        hf_r3_comb_t comb = { &s_unp_c, NULL, &s_pack, unpack_b_fn, has_prev, false, do_pack_a };
                        env->run_hvx(env, hf_hvx_r3_combined_int, &comb);
                    }
                    if (!use_db_a && (n_step + 1u == S)) {
                        env->hmx_wait(env);
                        if (has_next) env->dma_wait(env);
                        s_unp_c = s_hmx;
                        const bool do_b = has_next && is_vlut;
                        const bool do_p = (m_idx + 1u < n_m_strips);
                        if (do_p) {
                            const uint32_t next_m0 = (m_idx + 1u) * bm;
                            const uint32_t next_bm = HF_MIN(bm, mt - next_m0);
                            s_pack = s; s_pack.m0 = next_m0; s_pack.bm = next_bm;
                            s_pack.a_slot = a_idx ^ 1u;
                            s_pack.vtcm_a = va0; s_pack.vtcm_a_lo = va_lo0; s_pack.vtcm_a_hot = va_hot0;
                            s_pack.pack_g0 = 0u; s_pack.pack_g1 = next_bm * 16u;
                        }
                        hf_r3_comb_t comb = { &s_unp_c, &s_dma, &s_pack, unpack_b_fn, true, do_b, do_p };
                        env->run_hvx(env, hf_hvx_r3_combined_int, &comb);
                    } else {
                        if (has_next) {
                            env->dma_wait(env);
                            if (is_vlut) env->run_hvx(env, unpack_b_fn, &s_dma);
                        }
                        env->hmx_wait(env);
                        s_unp_c = s_hmx;
                    }
                }
                if (use_db_a) env->run_hvx(env, hf_hvx_unpack_c_int, &s_unp_c);
            }
            continue;
        }

        for (uint32_t m0 = 0u; m0 < mt; m0 += bm) {
            s.m0 = m0; s.bm = HF_MIN(bm, mt - m0);
            s.a_slot = 0u; s.pack_g0 = 0u; s.pack_g1 = s.bm * 16u;
            env->run_hvx(env, hf_hvx_pack_a_int, &s);
            for (uint32_t n0 = 0u; n0 < nt_blk; n0 += bn) {
                s.n0 = n0; s.bn = HF_MIN(bn, nt_blk - n0);
                env->run_hvx(env, hf_hvx_load_b_int_sync, &s);
                env->run_hmx(env, hf_hmx_run_int_core, &s);
                env->run_hvx(env, hf_hvx_unpack_c_int, &s);
            }
        }
    }

    if (st) {
        if (is_mulscale_m8)  st->route_taken = HF_ROUTE_MULSCALE_M8;
        else if (is_int4_2x) st->route_taken = HF_ROUTE_HMX_INT4_2X;
        else if (is_vlut2)   st->route_taken = HF_ROUTE_VLUT4_TWO_LEVEL;
        else if (is_vlut1)   st->route_taken = HF_ROUTE_VLUT4_SINGLE;
        else if (is_int4_1x) st->route_taken = HF_ROUTE_HMX_INT4_1X;
        else if (dual_act)   st->route_taken = HF_ROUTE_HMX_DUAL_ACT;
        else                 st->route_taken = use_swap ? HF_ROUTE_HMX_INT8_SWAP : HF_ROUTE_HMX_INT8;

        st->feat_used = (is_int4_2x ? HF_FEAT_HMX_INT4_2X : (is_int4_1x ? HF_FEAT_HMX_INT4_1X : HF_FEAT_HMX_INT8)) |
                        ((is_vlut2 || is_mulscale_m8) ? HF_FEAT_HVX_VLUT32_2LVL : (is_vlut1 ? HF_FEAT_HVX_VLUT32_1LVL : 0u)) |
                        (s.use_h32 ? HF_FEAT_HVX_FWHT32_0Q : 0u) |
                        (use_swap ? HF_FEAT_HMX_SWAPACC : 0u) |
                        (inline_hot ? (HF_FEAT_HMX_FP16 | HF_FEAT_OP20_INLINE_SPNORM_HOT) : 0u);
        st->ops_done    = 2ULL * d->m * d->n * ((uint64_t)d->k + (uint64_t)K_hot) * iters;
        st->bytes_moved = ((uint64_t)nt_blk * kt * src_btb + (uint64_t)sz_b_hot) * iters;
        st->extra[0]    = bm * 64u;
        st->extra[1]    = bn * (is_int4_2x ? 64u : 32u);
        st->extra[2]    = (alloc_r3 ? 3u : (use_pipe ? 2u : 1u)) |
                          (use_db_a ? 0x200u : 0u) |
                          (weight_res ? 0x400u : 0u) |
                          (inline_hot ? 0x800u : 0u);
        st->extra[3]    = (uint32_t)vtcm_used;
    }
    return 0;
}

#endif
