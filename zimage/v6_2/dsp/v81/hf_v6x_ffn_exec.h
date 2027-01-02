#ifndef HF_V6X_FFN_EXEC_H
#define HF_V6X_FFN_EXEC_H

static inline __attribute__((always_inline)) void mt_v6x_hmx_mul(uint32_t a, uint32_t b, uint32_t n) {
    asm volatile("{\n activation.ub = mxmem(%2, %0):deep\n weight.b = mxmem(%3, %1)\n}\n"
                 :: "r"((n << 11) - 1u), "r"((n << 10) - 1u), "r"(a), "r"(b));
}

static inline __attribute__((always_inline)) uint32_t mt_v6x_hmx_left(uint32_t x, uint32_t sh) {
    return (0x100000u - (x & 0xFFFFFu)) >> sh;
}

static inline __attribute__((always_inline)) void mt_v6x_hmx_read16(uint32_t o) {
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(MT_V6X_CVT_2B_HI_RETAIN));
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o), "r"(0));
    asm volatile("cvt.ub = acc(%0)\n" :: "r"(MT_V6X_CVT_2B_LO_CLEAR));
    asm volatile("mxmem(%0, %1) = cvt\n" :: "r"(o + 2048u), "r"(0));
}

static __attribute__((noinline)) void mt_v6x_ffn_hmx_exec(const mt_v6x_ctx_t *c, uint32_t b_buf, uint32_t n_tile0,
                                                          uint32_t tile0, uint32_t ntiles, uint32_t bn, uint32_t rb) {
    const uint32_t kt = c->kt;
    const bool pair = c->f16_pair && ntiles == 2u;
    uint32_t ap[4];
    for (uint32_t i = 0u; i < ntiles && i < 4u; ++i) {
        ap[i] = (uint32_t)(uintptr_t)(c->va + (size_t)c->slot_lut[tile0 + i] * c->plan.va_slot_b);
    }
    asm volatile("mxclracc\n");
    asm volatile("mxswapacc\n");
    asm volatile("mxclracc\n");
    asm volatile("mxswapacc\n");
    for (uint32_t m = 0u; m < 2u; ++m) {
        uint32_t bp = (uint32_t)(uintptr_t)c->vb[b_buf][m];
        uint32_t hp = (uint32_t)(uintptr_t)mt_v6x_vh_ptr(c, b_buf, m, n_tile0, 0u);
        const uint32_t cp = (uint32_t)(uintptr_t)c->vc[rb][m];
        for (uint32_t pj = 0u; pj < bn; ++pj, bp += kt * 1024u, hp += 512u) {
            uint32_t o = cp + pj * 4096u;
            if (pair) {
                uint32_t a0 = ap[0], a1 = ap[1], b = bp, rem = kt;
                do {
                    uint32_t n = MT_V6X_MIN(MT_V6X_MIN(rem, 16u), mt_v6x_hmx_left(b, 10u));
                    n = MT_V6X_MIN(n, MT_V6X_MIN(mt_v6x_hmx_left(a0, 11u), mt_v6x_hmx_left(a1, 11u)));
                    mt_v6x_hmx_mul(a0, b, n);
                    asm volatile("mxswapacc\n");
                    mt_v6x_hmx_mul(a1, b, n);
                    asm volatile("mxswapacc\n");
                    a0 += n << 11; a1 += n << 11; b += n << 10; rem -= n;
                } while (rem != 0u);
                asm volatile("bias = mxmem2(%0)\n" :: "r"(hp));
                asm volatile("bias = mxmem2(%0)\n" :: "r"((hp + 256u) | 1u));
                mt_v6x_hmx_read16(o);
                asm volatile("mxswapacc\n");
                mt_v6x_hmx_read16(o + bn * 4096u);
                asm volatile("mxswapacc\n");
                continue;
            }
            for (uint32_t pi = 0u; pi < ntiles; ++pi, o += bn * 4096u) {
                uint32_t a = ap[pi], b = bp, rem = kt;
                do {
                    uint32_t n = MT_V6X_MIN(MT_V6X_MIN(rem, 32u), MT_V6X_MIN(mt_v6x_hmx_left(a, 11u), mt_v6x_hmx_left(b, 10u)));
                    mt_v6x_hmx_mul(a, b, n);
                    a += n << 11; b += n << 10; rem -= n;
                } while (rem != 0u);
                if (pi == 0u) {
                    asm volatile("bias = mxmem2(%0)\n" :: "r"(hp));
                    asm volatile("bias = mxmem2(%0)\n" :: "r"((hp + 256u) | 1u));
                }
                mt_v6x_hmx_read16(o);
                asm volatile("mxswapacc\n");
            }
        }
    }
    asm volatile("" ::: "memory");
}

#endif
