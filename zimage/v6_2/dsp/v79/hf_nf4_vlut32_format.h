#ifndef HF_NF4_VLUT32_FORMAT_H
#define HF_NF4_VLUT32_FORMAT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HF_NF4_TILE_BYTES        512u
#define HF_NF4_HMX_TILE_BYTES   1024u
#define HF_NF4_CB_SIZE            16u

static const int8_t HF_NF4_CANONICAL_CB16[16] = {
    -127, -88, -67, -50, -36, -23, -12, 0,
      10,  21,  31,  43,  56,  71,  92, 127
};

static const int8_t HF_NF4_LLOYDMAX_CB16[16] = {
    -127, -96, -75, -58, -44, -31, -18, -6,
       6,  18,  31,  44,  58,  75,  96, 127
};

static inline size_t hf_nf4_packed_bytes(uint32_t N, uint32_t K) {
    return (size_t)(N / 32u) * (size_t)(K / 32u) * (size_t)HF_NF4_TILE_BYTES;
}

static inline void hf_nf4_prep_vlut32_table(uint8_t lut_128b[128], const int8_t *cb16) {
    memset(lut_128b, 0, 128u);
    const int8_t *src = cb16 ? cb16 : HF_NF4_CANONICAL_CB16;
    for (uint32_t i = 0u; i < 16u; ++i) {
        lut_128b[2u * i] = (uint8_t)src[i];
    }
}

static inline void hf_nf4_pack_indices(
    const uint8_t *idx_nk, uint32_t N, uint32_t K, uint8_t *dst_512b
) {
    const uint32_t nt = N / 32u;
    const uint32_t kt = K / 32u;
    for (uint32_t n_t = 0u; n_t < nt; ++n_t) {
        for (uint32_t k_t = 0u; k_t < kt; ++k_t) {
            uint8_t *tile = dst_512b + ((size_t)n_t * kt + k_t) * 512u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint8_t *pv = tile + j * 128u;
                const uint32_t k_even = k_t * 32u + (2u * j) * 4u;
                const uint32_t k_odd  = k_even + 4u;
                for (uint32_t c = 0u; c < 32u; ++c) {
                    const uint8_t *row = idx_nk + (size_t)(n_t * 32u + c) * K;
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint8_t lo = row[k_even + s] & 0x0Fu;
                        const uint8_t hi = row[k_odd  + s] & 0x0Fu;
                        pv[c * 4u + s] = (uint8_t)(lo | (hi << 4));
                    }
                }
            }
        }
    }
}

static inline void hf_nf4_unpack_to_hmx_i8(
    const uint8_t *src_512b, size_t n_tiles, const int8_t *cb16, int8_t *dst_1024b
) {
    const int8_t *cb = cb16 ? cb16 : HF_NF4_CANONICAL_CB16;
    for (size_t t = 0u; t < n_tiles; ++t) {
        const uint8_t *sp = src_512b  + t * 512u;
        int8_t        *dp = dst_1024b + t * 1024u;
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint8_t *pv = sp + j * 128u;
            int8_t *v0 = dp + (2u * j + 0u) * 128u;
            int8_t *v1 = dp + (2u * j + 1u) * 128u;
            for (uint32_t b = 0u; b < 128u; ++b) {
                v0[b] = cb[pv[b] & 0x0Fu];
                v1[b] = cb[pv[b] >> 4];
            }
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif
