#ifndef HF_SCHED_POLICY_H
#define HF_SCHED_POLICY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "hf_hetero_abi.h"
#include "hf_engine_abi_ext.h"
#include "hf_v6x_abi_ext.h"
#include "hf_hw_primitives.h"
#include "hextriton_gen_policy.h"

#define HF_SCHED_MAX_DMA_WORKERS   4u
#define HF_SCHED_DMA_SPLIT_THRESH  1048576u
#define HF_SCHED_DMA_MAX_CHUNK     262144u
#define HF_SCHED_DMA_V79_BURST     ((uint32_t)HTR_DMA_CHUNK_BYTES)
#define HF_SCHED_DMA_V79_SUBBURST  ((uint32_t)(HTR_DMA_CHUNK_BYTES >> 1))
#define HF_SCHED_DMA_CHAIN_MAX_SEG 8u

#ifndef HF_QURT_OS_RESERVE
#define HF_QURT_OS_RESERVE         1u
#endif

typedef struct {
    uint32_t ndma;
    bool     hvx_use_sem_done;
    int      hmx_prio;
    int      dma_prio;
    int      hvx_prio;
} hf_thread_plan_t;

static inline void hf_compute_thread_plan(uint32_t max_hthreads, uint32_t nhvx,
                                          int main_prio, hf_thread_plan_t *out) {
    uint32_t ndma = 0u;
    if (max_hthreads > nhvx + 1u) {
        ndma = HF_MIN(HF_SCHED_MAX_DMA_WORKERS, max_hthreads - nhvx - 1u);
    }

    int hp = (main_prio < 252) ? (main_prio + 1) : main_prio;
    int wp = (main_prio < 251) ? (main_prio + 2) : hp;

    out->ndma             = ndma;
    out->hvx_use_sem_done = ((nhvx + 1u + ndma + 1u + HF_QURT_OS_RESERVE) > max_hthreads);
    out->hmx_prio         = hp;
    out->dma_prio         = hp;
    out->hvx_prio         = wp;
}

static inline uint32_t hf_compute_dma_chunk(size_t tot, uint32_t nth) {
    if (!tot) return 0u;
    const uint32_t nt = nth ? nth : 1u;
    if (nt == 1u && tot >= (size_t)(2u * HF_SCHED_DMA_V79_BURST)) {

        return HF_SCHED_DMA_V79_BURST;
    }
    if (tot >= (size_t)HF_SCHED_DMA_SPLIT_THRESH) {
        return HF_SCHED_DMA_MAX_CHUNK;
    }
    size_t per = HF_ALIGN_UP((tot + (size_t)nt - 1u) / (size_t)nt, 4096u);
    if (per < 4096u) per = 4096u;
    if (per > (size_t)HF_SCHED_DMA_MAX_CHUNK) {
        const size_t groups = (tot + (size_t)nt * HF_SCHED_DMA_MAX_CHUNK - 1u)
                            / ((size_t)nt * HF_SCHED_DMA_MAX_CHUNK);
        const size_t target_chunks = groups * (size_t)nt;
        per = HF_ALIGN_UP((tot + target_chunks - 1u) / target_chunks, 4096u);
        if (per < 4096u) per = 4096u;
    }
    return (uint32_t)per;
}

static inline uint32_t hf_compute_dma_chain_chunk(size_t total_bytes, uint32_t nth) {
    if (!total_bytes) return 0u;
    const uint32_t nt = nth ? nth : 1u;
    if (nt == 1u) {
        if (total_bytes >= (size_t)(2u * HF_SCHED_DMA_V79_BURST)) return HF_SCHED_DMA_V79_BURST;
        if (total_bytes >= (size_t)(2u * HF_SCHED_DMA_V79_SUBBURST)) return HF_SCHED_DMA_V79_SUBBURST;
        return (uint32_t)HF_ALIGN_UP(total_bytes, 4096u);
    }
    return hf_compute_dma_chunk(total_bytes, nt);
}

static inline bool hf_batch_op_uses_hmx(uint32_t op_id) {
    return (op_id == HF_OP_GEMM_HETERO ||
            op_id == HF_OP_FFN_FP8_CASCADE ||
            op_id == HF_OP_FFN_GATE_UP_FUSED ||
            op_id == 102u ||
            op_id == HF_OP_ATTN_V6_LOSSLESS ||
            op_id == HF_OP_ATTN_V7_LOSSLESS ||
            op_id == 89u  ||
            op_id == HF_OP_VAE_CONV2D_W8A8 ||
            op_id == HF_OP_VAE_CONV2D_FP16 ||
            hf_op_is_v6x(op_id));
}

static inline bool hf_batch_op_uses_dma(const hf_op_desc_t *d, uint32_t n_dma) {
    if (!d || n_dma == 0u) return false;
    if ((d->flags & HF_FLAG_USE_DMA_B) == 0u) return false;
    return (d->op_id == HF_OP_GEMM_HETERO ||
            d->op_id == HF_OP_FFN_FP8_CASCADE ||
            d->op_id == HF_OP_FFN_GATE_UP_FUSED ||
            d->op_id == 102u ||
            (d->op_id == HF_OP_VAE_CONV2D_W8A8 && d->weight_fmt == HF_FMT_INT8_HMX));
}

static inline bool hf_batch_op_hvx_heavy_nodma(uint32_t op_id) {
    return (op_id == HF_OP_ATTN_V6_LOSSLESS ||
            op_id == HF_OP_ATTN_V7_LOSSLESS ||
            op_id == 89u  ||
            op_id == HF_OP_ATTN_FP16_EXACT ||
            op_id == HF_OP_VAE_CONV2D_W8A8 ||
            op_id == HF_OP_VAE_CONV2D_FP16);
}

static inline bool hf_hvx_needs_sem_done(uint32_t max_hthreads, uint32_t nhvx,
                                         bool hmx_awake, uint32_t dma_awake) {
    return (nhvx + (hmx_awake ? 1u : 0u) + dma_awake + 1u + HF_QURT_OS_RESERVE) > max_hthreads;
}

static inline bool hf_dma_needs_sem_mode(uint32_t max_hthreads, uint32_t nhvx, uint32_t ndma) {
    if (ndma == 0u) return false;
    return (nhvx + 1u + ndma + 1u) > max_hthreads;
}

#endif
