#ifndef HF_V6X_FFN_ROLL_H
#define HF_V6X_FFN_ROLL_H

static uint32_t mt_v6x_roll_born[MT_V6X_MAX_TILES];

static void mt_v6x_ffn_roll_load(mt_v6x_ctx_t *c, uint32_t ch, uint32_t b, bool tables, uint32_t *cnt) {
    const uint32_t n0   = ch * c->plan.bn;
    const uint32_t bn   = MT_V6X_MIN(c->plan.bn, c->nt - n0);
    const size_t   colb = (size_t)c->kt * 1024u;
    mt_v6x_hw_dma_begin(cnt);
    if (tables) {
        mt_v6x_hw_dma_push_ex(cnt, c->vh[b][0], c->vh_ddr[0] + (size_t)n0 * 512u, (size_t)bn * 512u, 0u, 1u);
        mt_v6x_hw_dma_push_ex(cnt, c->vh[b][1], c->vh_ddr[1] + (size_t)n0 * 512u, (size_t)bn * 512u, 0u, 1u);
    }
    mt_v6x_hw_dma_push_ex(cnt, c->vb[b][0], c->d->w0 + (size_t)n0 * colb, (size_t)bn * colb, 1u, 32u);
    mt_v6x_hw_dma_push_ex(cnt, c->vb[b][1], c->d->w1 + (size_t)n0 * colb, (size_t)bn * colb, 1u, 32u);
    mt_v6x_hw_dma_commit(cnt);
    c->weight_ddr_bytes += (uint64_t)bn * (uint64_t)colb * 2u;
}

static void mt_v6x_ffn_roll_main(mt_v6x_ctx_t *c) {
    const uint32_t C     = c->plan.n_chunks;
    const uint32_t slots = c->plan.va_slots ? c->plan.va_slots : c->plan.slots;
    const uint32_t vc_m  = c->plan.vc_m;
    const uint32_t mt    = c->mt;
    const bool     res   = c->plan.vh_resident;
    uint32_t *born   = mt_v6x_roll_born;
    uint32_t dma_cnt = 0u, job_seq = 0u, as_seq = 0u, rb = 0u, b_cur = 0u;
    uint32_t lo = 0u;
    uint32_t hi = 0u;
    uint32_t ch = 0u;

    mt_v6x_ffn_roll_load(c, 0u, 0u, c->vh_prebaked && !res, &dma_cnt);
    if (c->vh_prebaked && res) {
        mt_v6x_abssum_kick(c, 0u, c->nt, 0u, true, &as_seq);
        mt_v6x_abssum_wait(c, 0u);
    }

    for (uint32_t step = 0u; lo < mt; ++step) {
        const uint32_t bn_cur  = MT_V6X_MIN(c->plan.bn, c->nt - ch * c->plan.bn);
        const uint32_t next_ch = (ch + 1u < C) ? (ch + 1u) : 0u;

        const bool more = (hi < mt) || (step + 1u - born[mt - 1u] < C);

        mt_v6x_hw_dma_wait(&dma_cnt);
        if (more) {
            const bool tables = !res && (c->vh_prebaked || step + 1u >= C);
            mt_v6x_ffn_roll_load(c, next_ch, b_cur ^ 1u, tables, &dma_cnt);
        }
        if (!c->vh_prebaked && step < C) {
            const uint32_t cur_as = as_seq;
            mt_v6x_abssum_kick(c, ch, bn_cur, b_cur, false, &as_seq);
            mt_v6x_abssum_wait(c, cur_as);
        }
        atomic_store_explicit(&c->f16_live, hi - lo, memory_order_relaxed);

        uint32_t t = lo;
        for (;;) {
            bool grew = false;
            while (hi < mt && atomic_load_explicit(&c->tile_packed[hi], memory_order_acquire) >= 16u) {
                if (atomic_load_explicit(&c->tile_exact32[hi], memory_order_acquire) != 0u) ++c->exact32_fallback_tiles;
                born[hi++] = step;
                grew = true;
            }
            if (grew) atomic_store_explicit(&c->f16_live, hi - lo, memory_order_relaxed);
            if (t < hi) {
                const bool fb = atomic_load_explicit(&c->tile_exact32[t], memory_order_relaxed) != 0u;
                uint32_t n = fb ? 1u : MT_V6X_MIN(vc_m, hi - t);
                for (uint32_t i = 1u; i < n; ++i) {
                    if (atomic_load_explicit(&c->tile_exact32[t + i], memory_order_relaxed) != 0u) {
                        n = i;
                        break;
                    }
                }
                mt_v6x_async_emit_one_job(c, b_cur, ch, ch * c->plan.bn, 0u, t, n, bn_cur, bn_cur,
                                          0u, 0u, false, fb, false, false, &rb, &job_seq);
                for (uint32_t i = t; i < t + n; ++i) {
                    if (step + 1u - born[i] == C) {
                        atomic_store_explicit(&c->va_slot_allowed_tile[c->slot_lut[i]], i + slots, memory_order_release);
                    }
                }
                t += n;
                continue;
            }
            if (t == lo) {
                asm volatile("pause(#8)\n" ::: "memory");
                continue;
            }

            if (hi < mt && more && !mt_v6x_hw_dma_poll_done(&dma_cnt)) {
                asm volatile("pause(#8)\n" ::: "memory");
                continue;
            }
            break;
        }
        while (lo < hi && step + 1u - born[lo] >= C) ++lo;
        atomic_store_explicit(&c->f16_live, hi - lo, memory_order_relaxed);
        ch = next_ch;
        b_cur ^= 1u;
    }
    atomic_store_explicit(&c->vc_all_done, job_seq, memory_order_release);
}

#endif
