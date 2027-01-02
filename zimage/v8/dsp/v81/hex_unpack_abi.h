#ifndef HEX_UNPACK_ABI_H
#define HEX_UNPACK_ABI_H

#include <stdint.h>

#define HU_ABI_MAGIC   0x4B505548u
#define HU_ABI_VERSION 0x00010000u

typedef enum {
    HU_FMT_INT8_REF        = 0u,
    HU_FMT_NF4_1L          = 1u,
    HU_FMT_MULSCALE8_G32   = 2u,
    HU_FMT_MULSCALE8_G16   = 3u,
    HU_FMT_MULSCALE4_G8    = 4u,
    HU_FMT_FREE128_G16     = 5u,
    HU_FMT_INT4_BQ_S8_G32  = 6u,
    HU_FMT_INT4_BQ_S8_G16  = 7u,
    HU_FMT_COUNT           = 8u
} hu_fmt_t;

typedef enum {
    HU_OP_GEMM_STREAM       = 3u,
} hu_op_t;

#define HU_FLAG_VERIFY_OUT  (1u << 0)
#define HU_FLAG_NO_MXSWAP   (1u << 1)

static inline uint32_t hu_fmt_nib_bytes_per_tile(uint32_t fmt) {
    return (fmt == HU_FMT_INT8_REF) ? 1024u : 512u;
}

static inline uint32_t hu_fmt_sf_bytes_per_tile(uint32_t fmt) {
    switch (fmt) {
    case HU_FMT_MULSCALE8_G32:
    case HU_FMT_FREE128_G16:
    case HU_FMT_INT4_BQ_S8_G32:
        return 32u;
    case HU_FMT_MULSCALE8_G16:
    case HU_FMT_MULSCALE4_G8:
    case HU_FMT_INT4_BQ_S8_G16:
        return 64u;
    default:
        return 0u;
    }
}

static inline uint32_t hu_fmt_tile_granularity(uint32_t fmt) {
    switch (fmt) {
    case HU_FMT_MULSCALE8_G32:
    case HU_FMT_FREE128_G16:
    case HU_FMT_INT4_BQ_S8_G32:
        return 4u;
    case HU_FMT_MULSCALE8_G16:
    case HU_FMT_MULSCALE4_G8:
    case HU_FMT_INT4_BQ_S8_G16:
        return 2u;
    default:
        return 1u;
    }
}

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t version;
    uint32_t target_arch;
    uint32_t n_hw_threads;
    uint32_t n_hvx;
    uint32_t n_dma;
    uint32_t vtcm_total_kb;
    uint32_t vtcm_acq_kb;
    uint32_t dsp_mhz_x10;
    uint32_t hmx_mhz_x10;
    uint32_t power_rc_mask;
    uint32_t reserved[5];
} hu_profile_t;

typedef struct __attribute__((packed, aligned(8))) {
    uint32_t magic;
    uint32_t version;
    uint32_t op_id;
    uint32_t fmt;
    uint32_t flags;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t warmup;
    uint32_t iters;
    uint32_t ring_bn;
    uint32_t verify_tiles;

    uint64_t va_a;
    uint64_t va_nib;
    uint64_t va_sf;
    uint64_t va_vh;
    uint64_t va_out;

    uint32_t size_a;
    uint32_t size_nib;
    uint32_t size_sf;
    uint32_t size_vh;
    uint32_t size_out;
    uint32_t pad0;

    uint8_t  lut128[128];
    uint8_t  scalelut128[128];
} hu_desc_t;

typedef struct __attribute__((packed, aligned(8))) {
    int32_t  rc;
    uint32_t arch_used;
    uint32_t n_hvx_used;
    uint32_t n_dma_used;
    uint32_t ring_bn_used;
    uint32_t va_slots_used;
    uint32_t n_waves;
    uint32_t dsp_mhz_x10;

    uint64_t total_us;
    uint64_t dma_us;
    uint64_t hvx_wait_us;
    uint64_t hmx_exec_us;
    uint64_t bytes_in;
    uint64_t bytes_out;
    uint64_t ops_done;
    uint32_t extra[4];
} hu_stats_t;

#endif
