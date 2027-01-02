#ifndef HF_DIT_BLOCK_RUNNER_V5_H
#define HF_DIT_BLOCK_RUNNER_V5_H

#include "hf_dit_block_runner.h"
#define HF_DIT_BLOCK_RUNNER_V5_INCLUDING_V6 1
#include "hf_dit_block_runner_v6.h"
#include "hextriton_dispatch.h"
#undef HF_DIT_BLOCK_RUNNER_V5_INCLUDING_V6
#include "hf_cpu_affinity_v5p2.h"
#include "hf_host_hotpath_neon_v5p2.h"
#include "hov1_format.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__ARM_NEON)
#  include <arm_neon.h>
#endif

namespace hf {

#ifndef HF_F23_MID_MODE_DEFINED
#define HF_F23_MID_MODE_DEFINED 1
enum class F23MidMode : uint32_t {
    FP32        = 0u,
    FP16_RAW    = 1u,
    BF16_ROT    = 2u,
    SCALED_FP16 = 3u,
    AUTO_V5     = 4u,
};
#endif

struct DitBlockV5Stats {
    double   total_ms           = 0.0;
    double   adaln_host_ms      = 0.0;
    double   copy_in_ms         = 0.0;
    double   batch_wall_ms      = 0.0;
    double   copy_out_ms        = 0.0;

    double   norm1_dsp_ms       = 0.0;
    double   qkv_dsp_ms         = 0.0;
    double   qkv_rope_dsp_ms    = 0.0;
    double   attn_dsp_ms        = 0.0;
    double   out_dsp_ms         = 0.0;
    double   post1_n3_dsp_ms    = 0.0;
    double   ffn_fused_dsp_ms   = 0.0;
    double   w2_dsp_ms          = 0.0;
    double   post2_dsp_ms       = 0.0;
    double   dsp_core_sum_ms    = 0.0;

    uint32_t n_batch_ops        = 0u;
    uint32_t n_fastrpc_calls    = 0u;
    bool     used_op23_fused    = false;
    bool     used_f16_mid       = false;
    bool     used_qkv_f16       = false;
    bool     used_act_f16       = false;
    bool     used_v6x_megatile  = false;
    bool     used_v6x_fp16_x    = false;
    bool     used_v6x_f32_res   = false;
    bool     used_v6x_prefused_mod = false;
    bool     used_proto_b_w2    = false;
    uint32_t proto_b_khot       = 0u;
    uint32_t v6x_ops_count      = 0u;
    bool     skipped_norm1      = false;
    bool     fused_next_norm1   = false;
    bool     w13_fold_shared    = false;
    F23MidMode f23_mid_used     = F23MidMode::FP32;
    uint32_t op23_pipe_mode     = 0u;
    uint32_t op23_vtcm_bytes    = 0u;
    uint32_t attn_redo          = 0u;
    uint32_t attn_exact_txt     = 0u;
    uint32_t attn_br            = 0u;
    uint32_t attn_ns            = 0u;
    uint32_t attn_nz_skipped    = 0u;
    uint32_t attn_route         = 0u;
    bool     used_prepacked_v   = false;
    bool     pe_reloaded        = false;
    uint32_t dsp_mhz_x10        = 0u;
    uint32_t hmx_mhz_x10        = 0u;
    uint32_t route_qkv          = 0u;
    uint32_t route_out          = 0u;
    uint32_t route_w13          = 0u;
    uint32_t route_w2           = 0u;
    double   dma_sync_in_ms     = 0.0;
    double   dma_sync_out_ms    = 0.0;
    double   boundary_ms        = 0.0;
    uint64_t dma_sync_bytes     = 0u;
    uint32_t standalone_nop_rpcs = 0u;
    std::string pol_qkv, pol_out, pol_w1, pol_w3, pol_w2;
};

struct RunnerSubstageCounters {
    uint64_t fastrpc_count              = 0u;
    uint64_t standalone_nop_fastrpc     = 0u;
    uint64_t inbatch_nop_ops            = 0u;
    uint64_t blocks_executed            = 0u;
    uint64_t ops_dispatched             = 0u;
    uint64_t dma_sync_calls             = 0u;
    uint64_t dma_sync_to_dev_bytes      = 0u;
    uint64_t dma_sync_from_dev_bytes    = 0u;
    uint64_t dma_sync_bytes             = 0u;
    uint64_t d_mod_sync_skipped         = 0u;
    uint64_t v6x_blocks_executed        = 0u;
    uint64_t v6x_ops_dispatched         = 0u;
    uint64_t v6x_f32_res_ops            = 0u;
    uint64_t bridge_dx_calls            = 0u;
    uint64_t compact_spike_fallback_calls = 0u;
    uint64_t compact_x16_blocks_executed  = 0u;
    uint64_t v55_fallback_blocks        = 0u;
    uint64_t proto_b_blocks_executed    = 0u;
    uint64_t nr_chained_frames          = 0u;
    double   adaln_ms                   = 0.0;
    double   copy_in_ms                 = 0.0;
    double   dma_sync_in_ms             = 0.0;
    double   standalone_nop_ms          = 0.0;
    double   fastrpc_wall_ms            = 0.0;
    double   dsp_core_ms                = 0.0;
    double   dma_sync_out_ms            = 0.0;
    double   copy_out_ms                = 0.0;
    double   boundary_ms                = 0.0;

    void reset() { *this = RunnerSubstageCounters{}; }

    void add_sync_to_dev(size_t bytes, double ms) {
        ++dma_sync_calls;
        dma_sync_to_dev_bytes += static_cast<uint64_t>(bytes);
        dma_sync_bytes        += static_cast<uint64_t>(bytes);
        dma_sync_in_ms        += ms;
        boundary_ms           += ms;
    }

    void add_sync_from_dev(size_t bytes, double ms) {
        ++dma_sync_calls;
        dma_sync_from_dev_bytes += static_cast<uint64_t>(bytes);
        dma_sync_bytes          += static_cast<uint64_t>(bytes);
        dma_sync_out_ms         += ms;
        boundary_ms             += ms;
    }

    std::string format_summary() const {
        char buf[384];
        std::snprintf(
            buf, sizeof(buf),
            "rpc=%llu(nop=%llu,inbatch=%llu) blks=%llu ops=%llu sync_mb=%.2f(in=%.2f,out=%.2f,calls=%llu,mod_skip=%llu) "
            "ms[dsp=%.2f,rpc_wall=%.2f,bnd=%.2f(adaln=%.2f,cin=%.2f,sin=%.2f,nop=%.2f,sout=%.2f,cout=%.2f)]",
            static_cast<unsigned long long>(fastrpc_count),
            static_cast<unsigned long long>(standalone_nop_fastrpc),
            static_cast<unsigned long long>(inbatch_nop_ops),
            static_cast<unsigned long long>(blocks_executed),
            static_cast<unsigned long long>(ops_dispatched),
            static_cast<double>(dma_sync_bytes) / 1048576.0,
            static_cast<double>(dma_sync_to_dev_bytes) / 1048576.0,
            static_cast<double>(dma_sync_from_dev_bytes) / 1048576.0,
            static_cast<unsigned long long>(dma_sync_calls),
            static_cast<unsigned long long>(d_mod_sync_skipped),
            dsp_core_ms, fastrpc_wall_ms, boundary_ms,
            adaln_ms, copy_in_ms, dma_sync_in_ms, standalone_nop_ms, dma_sync_out_ms, copy_out_ms);
        return std::string(buf);
    }
};

struct HfDitWorkspaceV5 {
    static constexpr uint32_t kDefaultModBlocks = 16u;

    struct PeSlotMeta {
        const float *src_ptr  = nullptr;
        uint32_t     M        = 0u;
        uint32_t     hd       = 0u;
        uint64_t     hash     = 0u;
        uint64_t     last_use = 0u;
        bool         valid    = false;
    };

    HfDmaBuffer       d_x;
    HfDmaBuffer       d_act;
    HfDmaBuffer       d_out;
    HfDmaBuffer       d_big0;
    HfDmaBuffer       d_big1;
    HfDmaBuffer       d_mod;
    HfDmaBuffer       d_row_meta;
    HfDmaBuffer       d_pe;
    HfDmaBuffer       d_pe_nr;
    HfDmaBuffer       d_pe_cr;
    HfDmaBuffer       d_strip_io;
    HfDmaBuffer       d_sparse_meta;
    HfDmaBuffer       d_sparse_hot_act;
    uint32_t          cap_strip_M    = 0u;
    uint32_t          cap_sparse_hot_M = 0u;
    uint32_t          cap_sparse_hot_k = 0u;
    uint32_t          cap_M          = 0u;
    uint32_t          cap_hd         = 0u;
    uint32_t          cap_cr_M       = 0u;
    uint32_t          cap_mod_blocks = 0u;
    const float      *cached_pe      = nullptr;
    uint32_t          cached_pe_M    = 0u;
    PeSlotMeta        pe_meta_[3]{};
    uint64_t          pe_tick_       = 0u;
    HfFastRpcBackend *bound_bk       = nullptr;
    bool              d_x_dirty_on_dsp = false;
    bool              d_x_needs_host_sync = false;
    bool              d_x_l2_clean_from_strip0 = false;
    bool              d_qkv_strip_used_op90 = false;
    bool              d_qkv_strip_bf16 = false;
    bool              d_qkv_strip_mod0_prefused = false;
    bool              d_qkv_strip_mod2_prefused = false;
    bool              d_x_is_f16 = false;
    bool              d_x_is_bf16 = false;
    bool              v6x_compact_alloc = false;
    bool              d_x_is_x16() const { return d_x_is_f16 || d_x_is_bf16; }
    size_t            d_x_dirty_bytes = 0u;
    bool              d_mod_cache_valid_ = false;
    size_t            d_mod_cached_bytes_ = 0u;
    std::vector<float> strip_f32_scratch;
    RunnerSubstageCounters counters{};

    void reset_counters() { counters.reset(); }

    bool upload_mod_subslot_checked(uint32_t block_slot, uint32_t sub_slot,
                                    const float *src, size_t n_floats, uint32_t dim = 3840u) {
        if (!src || n_floats == 0u || !d_mod.valid()) return false;
        float *dst = mod_slot_ptr(block_slot, sub_slot, dim);
        const size_t nbytes = n_floats * sizeof(float);
        const size_t end_bytes = ((static_cast<size_t>(block_slot) * 4u + static_cast<size_t>(sub_slot)) * dim + n_floats) * sizeof(float);
        if (d_mod_cache_valid_ && end_bytes <= d_mod_cached_bytes_ &&
            std::memcmp(dst, src, nbytes) == 0) {
            return false;
        }
        std::memcpy(dst, src, nbytes);
        return true;
    }

    bool upload_mod_slice_checked(uint32_t block_slot, const float *src, size_t n_floats, uint32_t dim = 3840u) {
        return upload_mod_subslot_checked(block_slot, 0u, src, n_floats, dim);
    }

    void mark_mod_synced(size_t active_bytes) {
        d_mod_cache_valid_  = true;
        d_mod_cached_bytes_ = active_bytes;
    }

    void invalidate_mod_cache() {
        d_mod_cache_valid_  = false;
        d_mod_cached_bytes_ = 0u;
    }

    static uint64_t fingerprint_pe(const float *pe_cs, uint32_t M, uint32_t hd) {
        const size_t n = static_cast<size_t>(M) * hd;
        uint64_t h = 14695981039346656037ULL;
        auto mix_u64 = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        auto mix_f = [&](size_t idx) {
            uint32_t bits = 0u;
            std::memcpy(&bits, pe_cs + idx, sizeof(bits));
            mix_u64(bits);
        };
        mix_u64(M);
        mix_u64(hd);
        if (n == 0u || !pe_cs) return h;
        const size_t head = std::min<size_t>(n, static_cast<size_t>(hd));
        for (size_t i = 0u; i < head; ++i) mix_f(i);
        const size_t tail_start = (n > static_cast<size_t>(hd)) ? (n - static_cast<size_t>(hd)) : 0u;
        for (size_t i = tail_start; i < n; ++i) mix_f(i);
        auto mix_row_3axis = [&](uint32_t r) {
            if (r >= M) return;
            const size_t base = static_cast<size_t>(r) * hd;
            mix_u64(r);
            if (hd >= 128u) {
                static constexpr uint32_t kCols[10] = {0u, 1u, 32u, 33u, 64u, 65u, 80u, 81u, 112u, 113u};
                for (uint32_t c : kCols) mix_f(base + c);
            } else {
                const uint32_t step = std::max<uint32_t>(1u, hd / 8u);
                for (uint32_t c = 0u; c < hd; c += step) mix_f(base + c);
            }
        };
        const uint32_t n_row_samples = std::min<uint32_t>(M, 64u);
        for (uint32_t s = 0u; s < n_row_samples; ++s) {
            const uint32_t r = static_cast<uint32_t>((static_cast<uint64_t>(M) * s) / n_row_samples);
            mix_row_3axis(r);
        }
        const uint32_t key_rows[12] = {
            1u, 2u, 31u, 32u, 33u, 63u, 64u,
            M / 3u, M / 2u, (M * 2u) / 3u,
            (M > 33u) ? (M - 33u) : 0u,
            (M > 2u) ? (M - 2u) : 0u
        };
        for (uint32_t r : key_rows) mix_row_3axis(r);
        return h;
    }

    HfDmaBuffer &pe_slot_buf(int slot) {
        if (slot == 0) return d_pe_cr;
        if (slot == 1) return d_pe_nr;
        return d_pe;
    }

    const HfDmaBuffer &pe_slot_buf(int slot) const {
        if (slot == 0) return d_pe_cr;
        if (slot == 1) return d_pe_nr;
        return d_pe;
    }

    bool ensure(HfFastRpcBackend &bk, uint32_t M, uint32_t dim = 3840u, uint32_t ffn_h = 10240u,
                uint32_t hd = 128u, uint32_t min_mod_blocks = kDefaultModBlocks) {
        const uint32_t want_mb = std::max<uint32_t>(min_mod_blocks, kDefaultModBlocks);
        if (bound_bk == &bk && !v6x_compact_alloc && cap_M >= M && cap_hd >= hd && cap_mod_blocks >= want_mb &&
            d_x.valid() && d_act.valid() && d_out.valid() &&
            d_big0.valid() && d_big1.valid() && d_mod.valid() &&
            d_row_meta.valid() && d_pe.valid() && d_pe_nr.valid() && d_pe_cr.valid()) {
            return true;
        }
        const auto saved_counters = counters;
        release();
        counters = saved_counters;
        const size_t sz_md    = static_cast<size_t>(M) * dim * sizeof(float);
        const size_t sz_qkv   = static_cast<size_t>(M) * (3u * dim) * sizeof(float);
        const size_t sz_ffn   = static_cast<size_t>(M) * ffn_h * sizeof(float);
        const size_t sz_qkvo  = 4u * ((static_cast<size_t>(M) * dim * 2u + 4095u) & ~static_cast<size_t>(4095u));
        const size_t sz_b0    = std::max(sz_qkv, sz_ffn);
        const size_t sz_b1    = std::max(sz_ffn, sz_qkvo);
        const size_t sz_mod   = (static_cast<size_t>(want_mb) * 4u + 1u) * static_cast<size_t>(dim) * sizeof(float);
        const size_t sz_rmeta_slot = (static_cast<size_t>(M) * sizeof(float) + 4095u) & ~static_cast<size_t>(4095u);
        const size_t sz_rmeta = std::max<size_t>(65536u, 2u * sz_rmeta_slot);
        const size_t sz_pe    = static_cast<size_t>(M) * hd * sizeof(float);
        const uint32_t cr_M   = std::min<uint32_t>(M, 256u);
        const size_t sz_pe_cr = static_cast<size_t>(cr_M) * hd * sizeof(float);
        if (!d_x.alloc(bk, sz_md) || !d_act.alloc(bk, sz_md) || !d_out.alloc(bk, sz_md) ||
            !d_big0.alloc(bk, sz_b0) || !d_big1.alloc(bk, sz_b1) ||
            !d_mod.alloc(bk, sz_mod) || !d_row_meta.alloc(bk, sz_rmeta) ||
            !d_pe.alloc(bk, sz_pe) || !d_pe_nr.alloc(bk, sz_pe) || !d_pe_cr.alloc(bk, sz_pe_cr)) {
            release();
            return false;
        }
        bound_bk          = &bk;
        cap_M             = M;
        cap_hd            = hd;
        cap_cr_M          = cr_M;
        cap_mod_blocks    = want_mb;
        v6x_compact_alloc = false;
        d_x_is_f16        = false;
        d_x_is_bf16       = false;
        cached_pe         = nullptr;
        cached_pe_M       = 0u;
        for (int i = 0; i < 3; ++i) pe_meta_[i] = PeSlotMeta{};
        pe_tick_          = 0u;
        return true;
    }

    bool ensure_v6x_compact(HfFastRpcBackend &bk, uint32_t M, uint32_t dim = 3840u, uint32_t ffn_h = 10240u,
                            uint32_t hd = 128u, uint32_t min_mod_blocks = kDefaultModBlocks,
                            bool as_bf16 = false) {
        const uint32_t want_mb = std::max<uint32_t>(min_mod_blocks, kDefaultModBlocks);
        if (bound_bk == &bk && cap_M >= M && cap_hd >= hd && cap_mod_blocks >= want_mb &&
            d_x.valid() && d_out.valid() && d_big0.valid() && d_big1.valid() &&
            d_mod.valid() && d_row_meta.valid() && d_pe.valid() && d_pe_nr.valid() && d_pe_cr.valid()) {
            return true;
        }
        const auto saved_counters = counters;
        release();
        counters = saved_counters;
        const size_t sz_x16   = static_cast<size_t>(M) * dim * 2u;
        const size_t sz_act16 = 4096u;
        const size_t sz_ystg  = dit_v6x::max_y_stage_bytes(M, dim);
        const size_t sz_b0    = static_cast<size_t>(M) * ffn_h * 2u;
        const size_t sz_b1    = 4u * ((static_cast<size_t>(M) * dim * 2u + 4095u) & ~static_cast<size_t>(4095u));
        const size_t sz_mod   = (static_cast<size_t>(want_mb) * 4u + 1u) * static_cast<size_t>(dim) * sizeof(float);
        const size_t sz_rmeta_slot = (static_cast<size_t>(M) * sizeof(float) + 4095u) & ~static_cast<size_t>(4095u);
        const size_t sz_rmeta = std::max<size_t>(65536u, 2u * sz_rmeta_slot);
        const size_t sz_pe    = static_cast<size_t>(M) * hd * sizeof(float);
        const uint32_t cr_M   = std::min<uint32_t>(M, 256u);
        const size_t sz_pe_cr = static_cast<size_t>(cr_M) * hd * sizeof(float);
        if (!d_x.alloc(bk, sz_x16) || !d_act.alloc(bk, sz_act16) || !d_out.alloc(bk, sz_ystg) ||
            !d_big0.alloc(bk, sz_b0) || !d_big1.alloc(bk, sz_b1) ||
            !d_mod.alloc(bk, sz_mod) || !d_row_meta.alloc(bk, sz_rmeta) ||
            !d_pe.alloc(bk, sz_pe) || !d_pe_nr.alloc(bk, sz_pe) || !d_pe_cr.alloc(bk, sz_pe_cr)) {
            release();
            return false;
        }
        bound_bk          = &bk;
        cap_M             = M;
        cap_hd            = hd;
        cap_cr_M          = cr_M;
        cap_mod_blocks    = want_mb;
        v6x_compact_alloc = true;
        d_x_is_f16        = !as_bf16;
        d_x_is_bf16       = as_bf16;
        cached_pe         = nullptr;
        cached_pe_M       = 0u;
        for (int i = 0; i < 3; ++i) pe_meta_[i] = PeSlotMeta{};
        pe_tick_          = 0u;
        return true;
    }

    uint64_t mod_slot_va(uint32_t block_slot, uint32_t sub_slot, uint32_t dim = 3840u) const {
        const size_t idx = static_cast<size_t>(block_slot) * 4u + static_cast<size_t>(sub_slot);
        return d_mod.dsp_va() + idx * static_cast<size_t>(dim) * sizeof(float);
    }

    float *mod_slot_ptr(uint32_t block_slot, uint32_t sub_slot = 0u, uint32_t dim = 3840u) const {
        const size_t idx = static_cast<size_t>(block_slot) * 4u + static_cast<size_t>(sub_slot);
        return static_cast<float *>(d_mod.ptr()) + idx * static_cast<size_t>(dim);
    }

    bool ensure_pe_uploaded(const float *pe_cs, uint32_t M, uint32_t hd = 128u,
                            uint64_t *out_va = nullptr, uint32_t *out_size = nullptr,
                            bool *out_updated = nullptr, uint64_t avoid_va = 0u) {
        if (!pe_cs || M == 0u || M > cap_M || hd == 0u || hd > cap_hd || !d_pe.valid()) return false;
        const size_t bytes = static_cast<size_t>(M) * hd * sizeof(float);
        const uint64_t h = fingerprint_pe(pe_cs, M, hd);

        for (int s = 0; s < 3; ++s) {
            auto &meta = pe_meta_[s];
            const HfDmaBuffer &buf = pe_slot_buf(s);
            if (meta.valid && buf.valid() &&
                (avoid_va == 0u || buf.dsp_va() != avoid_va) &&
                meta.src_ptr == pe_cs && meta.M == M && meta.hd == hd && meta.hash == h) {
                meta.last_use = ++pe_tick_;
                const size_t eff_sz = std::min<size_t>(buf.size(), (bytes + 4095u) & ~static_cast<size_t>(4095u));
                if (out_va)      *out_va      = buf.dsp_va();
                if (out_size)    *out_size    = static_cast<uint32_t>(eff_sz);
                if (out_updated) *out_updated = false;
                return true;
            }
        }

        auto slot_ok = [&](int s) -> bool {
            const HfDmaBuffer &b = pe_slot_buf(s);
            return b.valid() && bytes <= b.size() && (avoid_va == 0u || b.dsp_va() != avoid_va);
        };
        int target = -1;
        if (M <= cap_cr_M && slot_ok(0)) {
            target = 0;
        } else if (!pe_meta_[2].valid && slot_ok(2)) {
            target = 2;
        } else if (!pe_meta_[1].valid && slot_ok(1)) {
            target = 1;
        } else if (slot_ok(1) && slot_ok(2)) {
            target = (pe_meta_[1].last_use <= pe_meta_[2].last_use) ? 1 : 2;
        } else if (slot_ok(2)) {
            target = 2;
        } else if (slot_ok(1)) {
            target = 1;
        } else if (slot_ok(0)) {
            target = 0;
        }
        if (target < 0) return false;

        HfDmaBuffer &dst = pe_slot_buf(target);
        if (!dst.valid() || bytes > dst.size()) return false;
        std::memcpy(dst.ptr(), pe_cs, bytes);
        dst.sync_to_device();
        if (bound_bk) bound_bk->invalidate_warmed_va(dst.dsp_va());

        pe_meta_[target] = PeSlotMeta{ pe_cs, M, hd, h, ++pe_tick_, true };
        if (target == 2) {
            cached_pe   = pe_cs;
            cached_pe_M = M;
        }
        const size_t eff_sz = std::min<size_t>(dst.size(), (bytes + 4095u) & ~static_cast<size_t>(4095u));
        if (out_va)      *out_va      = dst.dsp_va();
        if (out_size)    *out_size    = static_cast<uint32_t>(eff_sz);
        if (out_updated) *out_updated = true;
        return true;
    }

    bool ensure_strip_io(HfFastRpcBackend &bk, uint32_t strip_rows, uint32_t dim = 3840u,
                         bool x16 = false) {

        const size_t sz = static_cast<size_t>(strip_rows) * dim * (x16 ? sizeof(uint16_t) : sizeof(float));
        if (bound_bk == &bk && d_strip_io.valid() && d_strip_io.size() >= sz) return true;
        d_strip_io.release();
        if (!d_strip_io.alloc(bk, sz)) { cap_strip_M = 0u; return false; }
        cap_strip_M = strip_rows;
        return true;
    }

    bool ensure_sparse_meta(HfFastRpcBackend &bk, uint32_t mode = 1u, uint32_t topk = 32u,
                            float outlier_thresh = 6.0f, float rms_eps = 1e-5f) {
        if (bound_bk == &bk && d_sparse_meta.valid()) return true;
        d_sparse_meta.release();
        if (!d_sparse_meta.alloc(bk, 65536u)) return false;
        std::memset(d_sparse_meta.ptr(), 0, d_sparse_meta.size());
        hf_sparse_norm_meta_hdr_t hdr{};
        hdr.magic          = HF_SPARSE_NORM_MAGIC;
        hdr.version        = 1u;
        hdr.mode           = mode;
        hdr.topk_channels  = topk;
        hdr.outlier_thresh = outlier_thresh;
        hdr.rms_eps        = rms_eps;
        std::memcpy(d_sparse_meta.ptr(), &hdr, sizeof(hdr));
        d_sparse_meta.sync_to_device();
        return true;
    }

    bool ensure_sparse_hot_act(HfFastRpcBackend &bk, uint32_t M, uint32_t khot = 128u) {
        const uint32_t want_m = std::max<uint32_t>(M, cap_M);
        const uint32_t want_k = std::max<uint32_t>(khot, 128u);
        const size_t   row_b  = std::max<size_t>(static_cast<size_t>(want_k) * sizeof(uint16_t),
                                                 static_cast<size_t>(khot) * sizeof(float));
        const size_t   need_b = static_cast<size_t>(want_m) * row_b;
        if (bound_bk == &bk && d_sparse_hot_act.valid() &&
            cap_sparse_hot_M >= want_m && cap_sparse_hot_k >= want_k &&
            d_sparse_hot_act.size() >= need_b) {
            return true;
        }
        d_sparse_hot_act.release();
        if (!d_sparse_hot_act.alloc(bk, need_b)) {
            cap_sparse_hot_M = 0u;
            cap_sparse_hot_k = 0u;
            return false;
        }
        cap_sparse_hot_M = want_m;
        cap_sparse_hot_k = want_k;
        return true;
    }

    size_t total_bytes() const {
        return d_x.size() + d_act.size() + d_out.size() +
               d_big0.size() + d_big1.size() + d_mod.size() + d_row_meta.size() +
               d_pe.size() + d_pe_nr.size() + d_pe_cr.size() + d_strip_io.size() +
               d_sparse_meta.size() + d_sparse_hot_act.size();
    }

    void release() {
        d_sparse_hot_act.release();
        cap_sparse_hot_M = 0u;
        cap_sparse_hot_k = 0u;
        d_sparse_meta.release();
        d_strip_io.release();
        cap_strip_M = 0u;
        d_x.release();
        d_act.release();
        d_out.release();
        d_big0.release();
        d_big1.release();
        d_mod.release();
        d_row_meta.release();
        d_pe.release();
        d_pe_nr.release();
        d_pe_cr.release();
        cap_M          = 0u;
        cap_hd         = 0u;
        cap_cr_M       = 0u;
        cap_mod_blocks = 0u;
        cached_pe      = nullptr;
        cached_pe_M    = 0u;
        for (int i = 0; i < 3; ++i) pe_meta_[i] = PeSlotMeta{};
        pe_tick_       = 0u;
        bound_bk       = nullptr;
        d_x_dirty_on_dsp = false;
        d_x_needs_host_sync = false;
        d_x_l2_clean_from_strip0 = false;
        d_qkv_strip_used_op90 = false;
        d_qkv_strip_bf16 = false;
        d_qkv_strip_mod0_prefused = false;
        d_qkv_strip_mod2_prefused = false;
        d_x_is_f16 = false;
        d_x_is_bf16 = false;
        v6x_compact_alloc = false;
        d_x_dirty_bytes = 0u;
        d_mod_cache_valid_ = false;
        d_mod_cached_bytes_ = 0u;
        strip_f32_scratch.clear();
        counters.reset();
    }
};

namespace dit_v5_math {

struct AdalnFusedJob {
    const float  *W        = nullptr;
    const float  *bias     = nullptr;
    const float  *tp       = nullptr;
    const float  *an1      = nullptr;
    const float  *an2      = nullptr;
    const float  *fn1      = nullptr;
    const float  *fn2      = nullptr;
    float        *eff_base = nullptr;
    uint32_t      dim      = 0u;
    uint32_t      in_dim   = 0u;
    bool          only_an1 = false;
};

inline void adaln_gemv_2rows_f64(const float *W, const float *bias, const double *tp,
                                 float *out, uint32_t o0, uint32_t o1, uint32_t in_dim) {
#if defined(__ARM_NEON)
    if ((in_dim & 7u) == 0u) {
        uint32_t o = o0;
        for (; o + 2u <= o1; o += 2u) {
            const float *w0 = W + static_cast<size_t>(o + 0u) * in_dim;
            const float *w1 = W + static_cast<size_t>(o + 1u) * in_dim;
            if (o + 4u <= o1) {
                __builtin_prefetch(w0 + 2u * in_dim, 0, 0);
                __builtin_prefetch(w1 + 2u * in_dim, 0, 0);
            }
            float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
            float64x2_t b0 = vdupq_n_f64(0.0), b1 = vdupq_n_f64(0.0);
            for (uint32_t k = 0u; k < in_dim; k += 8u) {
                float64x2_t t0 = vld1q_f64(tp + k + 0u);
                float64x2_t t1 = vld1q_f64(tp + k + 2u);
                float64x2_t t2 = vld1q_f64(tp + k + 4u);
                float64x2_t t3 = vld1q_f64(tp + k + 6u);
                float32x4_t u01 = vld1q_f32(w0 + k + 0u);
                float32x4_t u23 = vld1q_f32(w0 + k + 4u);
                float32x4_t v01 = vld1q_f32(w1 + k + 0u);
                float32x4_t v23 = vld1q_f32(w1 + k + 4u);
                a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(u01)), t0);
                a1 = vfmaq_f64(a1, vcvt_high_f64_f32(u01),          t1);
                a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(u23)), t2);
                a1 = vfmaq_f64(a1, vcvt_high_f64_f32(u23),          t3);
                b0 = vfmaq_f64(b0, vcvt_f64_f32(vget_low_f32(v01)), t0);
                b1 = vfmaq_f64(b1, vcvt_high_f64_f32(v01),          t1);
                b0 = vfmaq_f64(b0, vcvt_f64_f32(vget_low_f32(v23)), t2);
                b1 = vfmaq_f64(b1, vcvt_high_f64_f32(v23),          t3);
            }
            out[o + 0u] = static_cast<float>(static_cast<double>(bias[o + 0u]) + vaddvq_f64(vaddq_f64(a0, a1)));
            out[o + 1u] = static_cast<float>(static_cast<double>(bias[o + 1u]) + vaddvq_f64(vaddq_f64(b0, b1)));
        }
        for (; o < o1; ++o) {
            const float *wr = W + static_cast<size_t>(o) * in_dim;
            float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
            for (uint32_t k = 0u; k < in_dim; k += 8u) {
                float32x4_t u01 = vld1q_f32(wr + k + 0u);
                float32x4_t u23 = vld1q_f32(wr + k + 4u);
                a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(u01)), vld1q_f64(tp + k + 0u));
                a1 = vfmaq_f64(a1, vcvt_high_f64_f32(u01),          vld1q_f64(tp + k + 2u));
                a0 = vfmaq_f64(a0, vcvt_f64_f32(vget_low_f32(u23)), vld1q_f64(tp + k + 4u));
                a1 = vfmaq_f64(a1, vcvt_high_f64_f32(u23),          vld1q_f64(tp + k + 6u));
            }
            out[o] = static_cast<float>(static_cast<double>(bias[o]) + vaddvq_f64(vaddq_f64(a0, a1)));
        }
        return;
    }
#endif
    for (uint32_t o = o0; o < o1; ++o) {
        double acc = static_cast<double>(bias[o]);
        const float *wr = W + static_cast<size_t>(o) * in_dim;
        for (uint32_t k = 0u; k < in_dim; ++k) acc += static_cast<double>(wr[k]) * tp[k];
        out[o] = static_cast<float>(acc);
    }
}

inline void adaln_fused_slice(const AdalnFusedJob &j, uint32_t tid, uint32_t nth) {
    const uint32_t D  = j.dim;
    const uint32_t c0 = (D * tid) / nth;
    const uint32_t c1 = (D * (tid + 1u)) / nth;
    if (c1 <= c0) return;

    hotpath_v5p2::adaln_block_slice_fused_f32_neon(
        j.W, j.bias, j.tp, j.an1, j.an2, j.fn1, j.fn2,
        j.eff_base, D, j.in_dim, c0, c1, j.only_an1);
}

struct CopyF32Job {
    float          *dst    = nullptr;
    const float    *src    = nullptr;
    uint16_t       *dst16  = nullptr;
    const uint16_t *src16  = nullptr;
    size_t          n      = 0u;
};

inline void copy_f32_slice_neon(const CopyF32Job &j, uint32_t tid, uint32_t nth) {

    const size_t blocks16 = j.n / 16u;
    const size_t b0 = (blocks16 * tid) / nth;
    const size_t b1 = (blocks16 * (tid + 1u)) / nth;
    const size_t s0 = b0 * 16u;
    const size_t s1 = (tid + 1u == nth) ? j.n : (b1 * 16u);
    if (s1 > s0) {
        hotpath_v5p2::stream_copy_f32_neon(j.dst + s0, j.src + s0, s1 - s0);
    }
}

inline void cvt_f32_to_f16_slice(const CopyF32Job &j, uint32_t tid, uint32_t nth) {
    const size_t blocks16 = j.n / 16u;
    const size_t b0 = (blocks16 * tid) / nth;
    const size_t b1 = (blocks16 * (tid + 1u)) / nth;
    const size_t s0 = b0 * 16u;
    const size_t s1 = (tid + 1u == nth) ? j.n : (b1 * 16u);
    if (s1 > s0) {
        dit_v6x::convert_f32_to_f16(j.dst16 + s0, j.src + s0, s1 - s0);
    }
}

inline void cvt_f16_to_f32_slice(const CopyF32Job &j, uint32_t tid, uint32_t nth) {
    const size_t blocks16 = j.n / 16u;
    const size_t b0 = (blocks16 * tid) / nth;
    const size_t b1 = (blocks16 * (tid + 1u)) / nth;
    const size_t s0 = b0 * 16u;
    const size_t s1 = (tid + 1u == nth) ? j.n : (b1 * 16u);
    if (s1 > s0) {
        dit_v6x::convert_f16_to_f32(j.dst + s0, j.src16 + s0, s1 - s0);
    }
}

inline void cvt_f32_to_bf16_slice(const CopyF32Job &j, uint32_t tid, uint32_t nth) {
    const size_t blocks16 = j.n / 16u;
    const size_t b0 = (blocks16 * tid) / nth;
    const size_t b1 = (blocks16 * (tid + 1u)) / nth;
    const size_t s0 = b0 * 16u;
    const size_t s1 = (tid + 1u == nth) ? j.n : (b1 * 16u);
    if (s1 > s0) {
        dit_v6x::convert_f32_to_bf16(j.dst16 + s0, j.src + s0, s1 - s0);
    }
}

inline void cvt_bf16_to_f32_slice(const CopyF32Job &j, uint32_t tid, uint32_t nth) {
    const size_t blocks16 = j.n / 16u;
    const size_t b0 = (blocks16 * tid) / nth;
    const size_t b1 = (blocks16 * (tid + 1u)) / nth;
    const size_t s0 = b0 * 16u;
    const size_t s1 = (tid + 1u == nth) ? j.n : (b1 * 16u);
    if (s1 > s0) {
        dit_v6x::convert_bf16_to_f32(j.dst + s0, j.src16 + s0, s1 - s0);
    }
}

class AdalnLightPoolV5 {
public:
    static constexpr uint32_t kTotal   = 4u;
    static constexpr uint32_t kWorkers = kTotal - 1u;

    AdalnLightPoolV5() {
        for (uint32_t w = 0u; w < kWorkers; ++w) {
            workers_[w] = std::thread([this, w]() {
                cpu_aff::pin_this_thread(cpu_aff::ThreadRole::ADALN_POOL_WORKER, w + 1u);
                worker_loop(w + 1u);
            });
        }
    }

    ~AdalnLightPoolV5() {
        std::lock_guard<std::mutex> call_lk(call_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            gen_.fetch_add(1u, std::memory_order_release);
        }
        cv_.notify_all();
        for (uint32_t w = 0u; w < kWorkers; ++w) {
            if (workers_[w].joinable()) workers_[w].join();
        }
    }

    void run(const AdalnFusedJob &job) {
        std::lock_guard<std::mutex> call_lk(call_mu_);
        job_      = job;
        job_kind_ = 0u;
        dispatch_and_wait();
    }

    void run_copy(float *dst, const float *src, size_t n) {
        if (dst == src || n == 0u) return;
        std::lock_guard<std::mutex> call_lk(call_mu_);
        copy_job_ = CopyF32Job{dst, src, nullptr, nullptr, n};
        job_kind_ = 1u;
        dispatch_and_wait();
    }

    void run_f32_to_f16(uint16_t *dst16, const float *src, size_t n) {
        if (!dst16 || !src || n == 0u) return;
        std::lock_guard<std::mutex> call_lk(call_mu_);
        copy_job_ = CopyF32Job{nullptr, src, dst16, nullptr, n};
        job_kind_ = 2u;
        dispatch_and_wait();
    }

    void run_f16_to_f32(float *dst, const uint16_t *src16, size_t n) {
        if (!dst || !src16 || n == 0u) return;
        std::lock_guard<std::mutex> call_lk(call_mu_);
        copy_job_ = CopyF32Job{dst, nullptr, nullptr, src16, n};
        job_kind_ = 3u;
        dispatch_and_wait();
    }

    void run_f32_to_bf16(uint16_t *dst16, const float *src, size_t n) {
        if (!dst16 || !src || n == 0u) return;
        std::lock_guard<std::mutex> call_lk(call_mu_);
        copy_job_ = CopyF32Job{nullptr, src, dst16, nullptr, n};
        job_kind_ = 4u;
        dispatch_and_wait();
    }

    void run_bf16_to_f32(float *dst, const uint16_t *src16, size_t n) {
        if (!dst || !src16 || n == 0u) return;
        std::lock_guard<std::mutex> call_lk(call_mu_);
        copy_job_ = CopyF32Job{dst, nullptr, nullptr, src16, n};
        job_kind_ = 5u;
        dispatch_and_wait();
    }

    static AdalnLightPoolV5 &instance() {
        static AdalnLightPoolV5 pool;
        return pool;
    }

private:
    void dispatch_and_wait() {
        done_.store(0u, std::memory_order_relaxed);
        const uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_.store(next_gen, std::memory_order_release);
        }
        cv_.notify_all();

        if (job_kind_ == 0u)      adaln_fused_slice(job_, 0u, kTotal);
        else if (job_kind_ == 1u) copy_f32_slice_neon(copy_job_, 0u, kTotal);
        else if (job_kind_ == 2u) cvt_f32_to_f16_slice(copy_job_, 0u, kTotal);
        else if (job_kind_ == 3u) cvt_f16_to_f32_slice(copy_job_, 0u, kTotal);
        else if (job_kind_ == 4u) cvt_f32_to_bf16_slice(copy_job_, 0u, kTotal);
        else                      cvt_bf16_to_f32_slice(copy_job_, 0u, kTotal);

        for (int sp = 0; sp < 256; ++sp) {
            if (done_.load(std::memory_order_acquire) >= kWorkers) return;
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#else
            std::this_thread::yield();
#endif
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return done_.load(std::memory_order_acquire) >= kWorkers; });
    }

    void worker_loop(uint32_t tid) {
        uint64_t seen = 0u;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                for (int sp = 0; sp < 256; ++sp) {
                    g = gen_.load(std::memory_order_acquire);
                    if (g != seen) break;
#if defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#endif
                }
            }
            if (g == seen) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_acquire) != seen; });
                if (stop_.load(std::memory_order_acquire)) return;
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = g;
            if (job_kind_ == 0u)      adaln_fused_slice(job_, tid, kTotal);
            else if (job_kind_ == 1u) copy_f32_slice_neon(copy_job_, tid, kTotal);
            else if (job_kind_ == 2u) cvt_f32_to_f16_slice(copy_job_, tid, kTotal);
            else if (job_kind_ == 3u) cvt_f16_to_f32_slice(copy_job_, tid, kTotal);
            else if (job_kind_ == 4u) cvt_f32_to_bf16_slice(copy_job_, tid, kTotal);
            else                      cvt_bf16_to_f32_slice(copy_job_, tid, kTotal);
            if (done_.fetch_add(1u, std::memory_order_acq_rel) + 1u == kWorkers) {
                std::lock_guard<std::mutex> lk(mu_);
                cv_done_.notify_one();
            }
        }
    }

    std::mutex              call_mu_;
    std::mutex              mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::atomic<uint64_t>   gen_{0u};
    std::atomic<uint32_t>   done_{0u};
    std::atomic<bool>       stop_{false};
    uint32_t                job_kind_ = 0u;
    AdalnFusedJob           job_{};
    CopyF32Job              copy_job_{};
    std::thread             workers_[kWorkers];
};

inline void parallel_stream_copy_f32_neon(float *dst, const float *src, size_t n) {
    if (dst == src || n == 0u) return;
    static const bool allow_par = []() -> bool {
        const char *e = std::getenv("HF_DIT_PAR_COPY");
        return !(e && e[0] == '0');
    }();

    if (allow_par && n >= 262144u) {
        AdalnLightPoolV5::instance().run_copy(dst, src, n);
    } else {
        hotpath_v5p2::stream_copy_f32_neon(dst, src, n);
    }
}

inline void parallel_convert_f32_to_f16_neon(uint16_t *dst16, const float *src, size_t n) {
    if (!dst16 || !src || n == 0u) return;
    static const bool allow_par = []() -> bool {
        const char *e = std::getenv("HF_DIT_PAR_COPY");
        return !(e && e[0] == '0');
    }();
    if (allow_par && n >= 262144u) {
        AdalnLightPoolV5::instance().run_f32_to_f16(dst16, src, n);
    } else {
        dit_v6x::convert_f32_to_f16(dst16, src, n);
    }
}

inline void parallel_convert_f16_to_f32_neon(float *dst, const uint16_t *src16, size_t n) {
    if (!dst || !src16 || n == 0u) return;
    static const bool allow_par = []() -> bool {
        const char *e = std::getenv("HF_DIT_PAR_COPY");
        return !(e && e[0] == '0');
    }();
    if (allow_par && n >= 262144u) {
        AdalnLightPoolV5::instance().run_f16_to_f32(dst, src16, n);
    } else {
        dit_v6x::convert_f16_to_f32(dst, src16, n);
    }
}

inline void parallel_convert_f32_to_bf16_neon(uint16_t *dst16, const float *src, size_t n) {
    if (!dst16 || !src || n == 0u) return;
    static const bool allow_par = []() -> bool {
        const char *e = std::getenv("HF_DIT_PAR_COPY");
        return !(e && e[0] == '0');
    }();
    if (allow_par && n >= 262144u) {
        AdalnLightPoolV5::instance().run_f32_to_bf16(dst16, src, n);
    } else {
        dit_v6x::convert_f32_to_bf16(dst16, src, n);
    }
}

inline void parallel_convert_bf16_to_f32_neon(float *dst, const uint16_t *src16, size_t n) {
    if (!dst || !src16 || n == 0u) return;
    static const bool allow_par = []() -> bool {
        const char *e = std::getenv("HF_DIT_PAR_COPY");
        return !(e && e[0] == '0');
    }();
    if (allow_par && n >= 262144u) {
        AdalnLightPoolV5::instance().run_bf16_to_f32(dst, src16, n);
    } else {
        dit_v6x::convert_bf16_to_f32(dst, src16, n);
    }
}

inline bool op23_supports_policy(hf_policy_fmt_t pol) {
    return (pol == HF_POLICY_VLUT4_2L_G16 ||
            pol == HF_POLICY_MULSCALE_M8_G32 ||
            pol == HF_POLICY_KH32_I8PC_FOLD ||
            pol == HF_POLICY_KH32_W8A8X2 ||
            pol == HF_POLICY_VLUT4_SINGLE ||
            pol == HF_POLICY_KH32_Q4X2_PC ||
            pol == HF_POLICY_HMX_INT4_2X);
}

inline bool allow_w8a8x2_bf16_rot_env() {
    const char *e = std::getenv("HF_V6X_ALLOW_W8A8X2_BF16_ROT");
    return (e && e[0] == '1');
}

inline bool w2_supports_bf16_rot(hf_policy_fmt_t pol) {

    if (pol == HF_POLICY_KH32_W8A8X2) return allow_w8a8x2_bf16_rot_env();
    return (pol == HF_POLICY_VLUT4_2L_G16 ||
            pol == HF_POLICY_MULSCALE_M8_G32 ||
            pol == HF_POLICY_KH32_I8PC_FOLD ||
            pol == HF_POLICY_VLUT4_SINGLE ||
            pol == HF_POLICY_KH32_Q4X2_PC ||
            pol == HF_POLICY_HMX_INT4_2X);
}

inline bool buffers_byte_equal(const HfDmaBuffer &a, const HfDmaBuffer &b) {
    if (!a.valid() && !b.valid()) return true;
    if (!a.valid() || !b.valid()) return false;
    if (a.size() != b.size()) return false;
    if (a.dsp_va() == b.dsp_va()) return true;
    return std::memcmp(a.ptr(), b.ptr(), a.size()) == 0;
}

}

class HfDitBlockRunnerV5 {
public:
    static constexpr uint32_t kDim   = 3840u;
    static constexpr uint32_t kHeads = 30u;
    static constexpr uint32_t kHD    = 128u;
    static constexpr uint32_t kFfnH  = 10240u;

    enum MatSlot : size_t {
        MAT_QKV = 0u,
        MAT_OUT = 1u,
        MAT_W1  = 2u,
        MAT_W3  = 3u,
        MAT_W2  = 4u,
        MAT_COUNT = 5u,
    };

    struct BlockOpIndices {
        size_t idx_norm1        = static_cast<size_t>(-1);
        size_t idx_qkv          = static_cast<size_t>(-1);
        size_t idx_rope         = static_cast<size_t>(-1);
        size_t idx_attn         = static_cast<size_t>(-1);
        size_t idx_out          = static_cast<size_t>(-1);
        size_t idx_post1        = static_cast<size_t>(-1);
        size_t idx_op23         = static_cast<size_t>(-1);
        size_t idx_w2           = static_cast<size_t>(-1);
        size_t idx_post2        = static_cast<size_t>(-1);
        uint32_t n_ops          = 0u;
        bool can_fuse_op23      = false;
        bool mid_is_16b         = false;
        bool qkv_f16_act        = false;
        bool act_f16            = false;
        bool do_skip_n1         = false;
        bool do_fuse_next_n1    = false;
        bool do_prepack_v       = false;
        bool w13_fold_shared    = false;
        bool used_v6x_megatile  = false;
        bool used_v6x_fp16_x    = false;
        bool used_v6x_f32_res   = false;
        bool used_v6x_prefused_mod = false;
        bool used_proto_b_w2    = false;
        uint32_t proto_b_khot   = 0u;
        uint32_t v6x_ops_count  = 0u;
        F23MidMode mid_used     = F23MidMode::FP32;
        hf_policy_fmt_t pqkv = HF_POLICY_FP32_EXACT;
        hf_policy_fmt_t pout = HF_POLICY_FP32_EXACT;
        hf_policy_fmt_t pw1  = HF_POLICY_FP32_EXACT;
        hf_policy_fmt_t pw3  = HF_POLICY_FP32_EXACT;
        hf_policy_fmt_t pw2  = HF_POLICY_FP32_EXACT;
    };

    struct ChainedBlockEntry {
        HfDitBlockRunnerV5 *block           = nullptr;
        const float        *precomp_mod     = nullptr;
        const float        *pe_cs           = nullptr;
        uint32_t            M               = 0u;
        uint32_t            row_offset      = 0u;
        uint32_t            exact_txt       = 32u;
        uint32_t            inv_prefix_rows = 0u;
        uint32_t            trim_start      = 0u;
        uint32_t            trim_end        = 0u;
    };

    bool load_block(HfFastRpcBackend &backend, const std::string &block_st_path,
                    const std::string &block_prefix, std::string *err_out = nullptr) {
        backend_ = &backend;
        prefix_  = block_prefix;
        if (!loader_.open_file(block_st_path, &backend.policy_table(), err_out)) return false;

        block_id_ = std::atoi(loader_.meta_or("hf_block_id", "-1").c_str());

        if (!loader_.read_f32(prefix_ + ".attention_norm1.weight", an1_) ||
            !loader_.read_f32(prefix_ + ".attention_norm2.weight", an2_) ||
            !loader_.read_f32(prefix_ + ".ffn_norm1.weight", fn1_) ||
            !loader_.read_f32(prefix_ + ".ffn_norm2.weight", fn2_) ||
            !loader_.read_f32(prefix_ + ".attention.q_norm.weight", qn_) ||
            !loader_.read_f32(prefix_ + ".attention.k_norm.weight", kn_)) {
            if (err_out) *err_out = "Missing norm weights in block safetensors for " + prefix_;
            return false;
        }
        if (!d_qn_.alloc(backend, qn_.size() * sizeof(float)) ||
            !d_kn_.alloc(backend, kn_.size() * sizeof(float))) {
            if (err_out) *err_out = "Failed to alloc DMA for qn/kn";
            return false;
        }
        std::memcpy(d_qn_.ptr(), qn_.data(), qn_.size() * sizeof(float));
        std::memcpy(d_kn_.ptr(), kn_.data(), kn_.size() * sizeof(float));
        d_qn_.sync_to_device();
        d_kn_.sync_to_device();

        has_adaln_ = loader_.has(prefix_ + ".adaLN_modulation.0.weight");
        if (has_adaln_) {
            if (!loader_.read_f32(prefix_ + ".adaLN_modulation.0.weight", adaln_w_) ||
                !loader_.read_f32(prefix_ + ".adaLN_modulation.0.bias", adaln_b_)) {
                if (err_out) *err_out = "Failed to load adaLN weights for " + prefix_;
                return false;
            }
        }

        static constexpr const char *kShorts[MAT_COUNT] = {
            "attention.qkv", "attention.out", "feed_forward.w1", "feed_forward.w3", "feed_forward.w2"
        };
        static constexpr uint32_t kOuts[MAT_COUNT] = { 3u * kDim, kDim, kFfnH, kFfnH, kDim };
        static constexpr uint32_t kIns[MAT_COUNT]  = { kDim, kDim, kDim, kDim, kFfnH };

        auto resolve_base_pol = [&](const std::string &mshort) -> hf_policy_fmt_t {
            const std::string mv = loader_.meta_or("hf_mat_policy_" + mshort, "");
            if (!mv.empty()) return parse_policy_name(mv);
            return backend.policy_table().lookup(block_id_, mshort, 0);
        };
        auto resolve_two_lvl_64 = [&](const std::string &mshort) -> bool {
            const std::string fs = loader_.meta_or("hf_mat_flags_" + mshort, "");
            if (!fs.empty()) {
                const unsigned long fl = std::strtoul(fs.c_str(), nullptr, 0);
                if ((fl & HF_FLAG_TWO_LVL_64) != 0ul) return true;
            }
            if (loader_.meta_or("hf_mat_policy_v2_" + mshort, "") == "VLUT4_2L_FREE4_2OP") return true;
            return loader_.meta_or("hf_mat_two_lvl_64_" + mshort, "0") == "1";
        };

        struct HeteroLayoutRule {
            int         block_id = -1;
            uint32_t    mat_slot = 0u;
            uint32_t    fmt      = 0u;
            std::string path;
        };
        static const std::vector<HeteroLayoutRule> kHeteroRules = []() {
            std::vector<HeteroLayoutRule> rules;
            const char *cfg = std::getenv("HF_HETERO_LAYOUT");
            if (!cfg || !cfg[0]) return rules;
            std::ifstream in(cfg);
            if (!in) {
                std::fprintf(stderr, "[HETERO-U1] WARN: cannot open HF_HETERO_LAYOUT=%s\n", cfg);
                return rules;
            }
            std::string line;
            while (std::getline(in, line)) {
                const size_t hash_pos = line.find('#');
                if (hash_pos != std::string::npos) line.resize(hash_pos);
                std::istringstream iss(line);
                int blk = -1;
                std::string slot_s, fmt_s, path_s;
                if (!(iss >> blk >> slot_s >> fmt_s)) continue;
                iss >> path_s;
                uint32_t slot_id = 99u;
                if      (slot_s == "qkv" || slot_s == "0") slot_id = MAT_QKV;
                else if (slot_s == "out" || slot_s == "1") slot_id = MAT_OUT;
                else if (slot_s == "w1"  || slot_s == "2") slot_id = MAT_W1;
                else if (slot_s == "w3"  || slot_s == "3") slot_id = MAT_W3;
                else if (slot_s == "w2"  || slot_s == "4") slot_id = MAT_W2;
                uint32_t fmt_id = 0u;
                if      (fmt_s == "a1" || fmt_s == "0x28" || fmt_s == "40") fmt_id = HF_FMT_HWDEC_WEIGHTN_2X_2L;
                else if (fmt_s == "a2" || fmt_s == "0x26" || fmt_s == "38") fmt_id = HF_FMT_HWDEC_MULSCALE4_G8;
                else if (fmt_s == "a3" || fmt_s == "0x29" || fmt_s == "41") fmt_id = HF_FMT_HWDEC_DUALU8_CVT2X1;
                if (blk >= 0 && slot_id < MAT_COUNT && fmt_id != 0u) {
                    rules.push_back(HeteroLayoutRule{blk, slot_id, fmt_id, path_s});
                }
            }
            std::fprintf(stderr, "[HETERO-U1] Loaded %zu rules from HF_HETERO_LAYOUT=%s\n", rules.size(), cfg);
            return rules;
        }();

        for (size_t i = 0u; i < MAT_COUNT; ++i) {
            const std::string ms(kShorts[i]);
            pol_base_[i]   = resolve_base_pol(ms);
            two_lvl_64_[i] = resolve_two_lvl_64(ms);
            if (!loader_.load_matrix_bundle(backend, prefix_ + "." + ms, kOuts[i], kIns[i],
                                            pol_base_[i], bundles_[i], err_out)) {
                return false;
            }

            bool hetero_overridden = false;
            for (const auto &rule : kHeteroRules) {
                if (rule.block_id != block_id_ || rule.mat_slot != static_cast<uint32_t>(i)) continue;
                auto &b = bundles_[i];
                if (!backend.supports_hwdec_fp4()) {
                    if (err_out) *err_out = "DSP skeleton does not report HF_FEAT_HWDEC_FP4_A1A2A3";
                    return false;
                }
                if (i == MAT_W2 && b.has_sparse_norm_hot()) {
                    if (err_out) *err_out = "Refusing hetero override on Proto-B protected W2 block";
                    return false;
                }
                if (rule.fmt == HF_FMT_HWDEC_DUALU8_CVT2X1) {
                    if (!b.w.valid() || !b.scale.valid()) {
                        if (err_out) *err_out = "A3 0x29 requires valid KH32 INT8 w and scale buffers";
                        return false;
                    }
                    b.lut.release();
                    b.ext_weight_fmt   = HF_FMT_HWDEC_DUALU8_CVT2X1;
                    b.ext_group_size   = 0u;
                    b.has_step0_shadow = false;
                    b.default_pol      = HF_POLICY_KH32_I8PC_FOLD;
                    std::fprintf(stderr, "[HETERO-U1] block=%d %s.%s fmt=0x29 (A3 Dual-U8 zero-repack) bytes=%zu\n",
                                 block_id_, prefix_.c_str(), ms.c_str(), b.w.size());
                    hetero_overridden = true;
                    break;
                }
                if (rule.fmt == HF_FMT_HWDEC_WEIGHTN_2X_2L || rule.fmt == HF_FMT_HWDEC_MULSCALE4_G8) {
                    std::ifstream f(rule.path, std::ios::binary);
                    hf::hov1::Header hdr{};
                    if (!f || !f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) ||
                        hdr.magic != hf::hov1::kMagic || hdr.version != hf::hov1::kVersion ||
                        hdr.weight_fmt != rule.fmt || hdr.block_id != static_cast<uint32_t>(block_id_) ||
                        hdr.mat_slot != static_cast<uint32_t>(i) ||
                        hdr.N != kOuts[i] || hdr.K != kIns[i] || hdr.fold_bytes != kIns[i] * 4u ||
                        !b.inv_fold.valid() || b.inv_fold.size() < static_cast<size_t>(kIns[i]) * 4u) {
                        if (err_out) *err_out = "Invalid HOV1 overlay header: " + rule.path;
                        return false;
                    }
                    auto load_buf = [&](HfDmaBuffer &dst, uint32_t nbytes) -> bool {
                        if (nbytes == 0u) {
                            dst.release();
                            return true;
                        }
                        HfDmaBuffer fresh;
                        if (!fresh.alloc(backend, nbytes)) {
                            return false;
                        }
                        if (fresh.size() > static_cast<size_t>(nbytes)) {
                            std::memset(static_cast<uint8_t *>(fresh.ptr()) + nbytes, 0,
                                        fresh.size() - static_cast<size_t>(nbytes));
                        }
                        if (!f.read(static_cast<char *>(fresh.ptr()), static_cast<std::streamsize>(nbytes)) ||
                            !fresh.sync_to_device()) {
                            return false;
                        }
                        dst = std::move(fresh);
                        return true;
                    };
                    HfDmaBuffer nw, nsc, nws, nlt;
                    if (!load_buf(nw, hdr.payload_bytes) || !load_buf(nsc, hdr.scale_bytes) ||
                        !load_buf(nws, hdr.wsum_bytes)   || !load_buf(nlt, hdr.lut_bytes)) {
                        if (err_out) *err_out = "Failed loading HOV1 DMA buffers: " + rule.path;
                        return false;
                    }
                    std::vector<float> fold_chk(kIns[i], 0.0f);
                    if (!f.read(reinterpret_cast<char *>(fold_chk.data()), static_cast<std::streamsize>(hdr.fold_bytes)) ||
                        f.peek() != EOF ||
                        std::memcmp(fold_chk.data(), b.inv_fold.ptr(), hdr.fold_bytes) != 0) {
                        if (err_out) *err_out = "HOV1 inv_fold mismatch: " + rule.path;
                        return false;
                    }
                    b.w                = std::move(nw);
                    b.scale            = std::move(nsc);
                    b.wsum             = std::move(nws);
                    b.lut              = std::move(nlt);
                    b.ext_weight_fmt   = rule.fmt;
                    b.ext_group_size   = hdr.group_size;
                    b.has_step0_shadow = false;
                    b.default_pol      = (rule.fmt == HF_FMT_HWDEC_MULSCALE4_G8)
                                       ? HF_POLICY_VLUT4_2L_G16 : HF_POLICY_KH32_I8PC_FOLD;
                    std::fprintf(stderr, "[HETERO-U1] block=%d %s.%s fmt=0x%02x group=%u payload=%u fold_match=1 (%s)\n",
                                 block_id_, prefix_.c_str(), ms.c_str(), hdr.weight_fmt, hdr.group_size,
                                 hdr.payload_bytes, rule.path.c_str());
                    hetero_overridden = true;
                    break;
                }
            }

            if (hetero_overridden || bundles_[i].ext_weight_fmt != 0u) {
                pol_base_[i] = bundles_[i].default_pol;
                pol_by_step_[i].fill(pol_base_[i]);
                has_shadow_[i] = false;
                continue;
            }
            if (pol_base_[i] != HF_POLICY_KH32_W8A8X2 ||
                !dit_math::policies_share_i8_storage(pol_base_[i], bundles_[i].default_pol)) {
                pol_base_[i] = bundles_[i].default_pol;
            }
            pol_by_step_[i].fill(pol_base_[i]);
            has_shadow_[i] = false;

            const std::string sh_js = loader_.meta_or("hf_mat_step_shadow_" + ms, "");
            if (!sh_js.empty()) {
                const std::string p02_s = dit_math::extract_json_str_field(sh_js, "step_0_2");
                const std::string p34_s = dit_math::extract_json_str_field(sh_js, "step_3_4");
                if (!p02_s.empty()) {
                    const hf_policy_fmt_t p02 = parse_policy_name(p02_s);
                    if (p02 == pol_base_[i] || dit_math::policies_share_i8_storage(p02, pol_base_[i])) {
                        pol_by_step_[i][0] = pol_by_step_[i][1] = pol_by_step_[i][2] = p02;
                    }
                }
                if (!p34_s.empty()) {
                    const hf_policy_fmt_t p34 = parse_policy_name(p34_s);
                    if (p34 == pol_base_[i] || dit_math::policies_share_i8_storage(p34, pol_base_[i])) {
                        pol_by_step_[i][3] = pol_by_step_[i][4] = p34;
                    }
                }
                has_shadow_[i] = (pol_by_step_[i][0] != pol_by_step_[i][3]);
            } else if (block_id_ >= 0 &&
                       (pol_base_[i] == HF_POLICY_KH32_I8PC_FOLD || pol_base_[i] == HF_POLICY_KH32_W8A8X2)) {
                for (int s = 0; s < 5; ++s) {
                    hf_policy_fmt_t ps = pol_base_[i];
                    if (backend.policy_table().lookup_explicit(block_id_, ms, s, ps) &&
                        dit_math::policies_share_i8_storage(ps, pol_base_[i])) {
                        pol_by_step_[i][static_cast<size_t>(s)] = ps;
                    }
                }
                has_shadow_[i] = (pol_by_step_[i][0] != pol_by_step_[i][3]);
            }
            if (!has_shadow_[i] && bundles_[i].has_step0_shadow) {
                has_shadow_[i] = true;
            }
        }

        w13_fold_shared_    = dit_v5_math::buffers_byte_equal(bundles_[MAT_W1].inv_fold, bundles_[MAT_W3].inv_fold);
        w13_s0_fold_shared_ = dit_v5_math::buffers_byte_equal(bundles_[MAT_W1].s0_inv_fold, bundles_[MAT_W3].s0_inv_fold);
        w13_lut_shared_     = dit_v5_math::buffers_byte_equal(bundles_[MAT_W1].lut, bundles_[MAT_W3].lut);
        w13_s0_lut_shared_  = dit_v5_math::buffers_byte_equal(bundles_[MAT_W1].s0_lut, bundles_[MAT_W3].s0_lut);
        return true;
    }

    bool load_audit_block(HfFastRpcBackend &backend, int block_id, const std::string &block_prefix,
                          hf_policy_fmt_t qkv_pol = HF_POLICY_VLUT4_2L_G16,
                          hf_policy_fmt_t out_pol = HF_POLICY_SAFE_FP16,
                          hf_policy_fmt_t ffn_pol = HF_POLICY_VLUT4_2L_G16,
                          hf_policy_fmt_t w2_pol  = HF_POLICY_VLUT4_2L_G16,
                          bool with_inv_fold = true, bool two_lvl_64 = false) {
        unload();
        backend_   = &backend;
        prefix_    = block_prefix;
        block_id_  = block_id;
        has_adaln_ = false;
        an1_.assign(kDim, 1.0f);
        an2_.assign(kDim, 1.0f);
        fn1_.assign(kDim, 1.0f);
        fn2_.assign(kDim, 1.0f);
        qn_.assign(kHD, 1.0f);
        kn_.assign(kHD, 1.0f);
        if (!d_qn_.alloc(backend, qn_.size() * sizeof(float)) ||
            !d_kn_.alloc(backend, kn_.size() * sizeof(float))) {
            return false;
        }
        std::memcpy(d_qn_.ptr(), qn_.data(), qn_.size() * sizeof(float));
        std::memcpy(d_kn_.ptr(), kn_.data(), kn_.size() * sizeof(float));

        static constexpr uint32_t kOuts[MAT_COUNT] = { 3u * kDim, kDim, kFfnH, kFfnH, kDim };
        static constexpr uint32_t kIns[MAT_COUNT]  = { kDim, kDim, kDim, kDim, kFfnH };
        const hf_policy_fmt_t pols[MAT_COUNT]      = { qkv_pol, out_pol, ffn_pol, ffn_pol, w2_pol };
        for (size_t i = 0u; i < MAT_COUNT; ++i) {
            auto &b = bundles_[i];
            b.out_features     = kOuts[i];
            b.in_features      = kIns[i];
            b.default_pol      = pols[i];
            b.has_step0_shadow = false;
            pol_base_[i]       = pols[i];
            pol_by_step_[i].fill(pols[i]);
            two_lvl_64_[i]     = (pols[i] == HF_POLICY_VLUT4_2L_G16) && two_lvl_64;
            has_shadow_[i]     = false;
            const size_t sc_b = static_cast<size_t>(kOuts[i]) * sizeof(float);
            const size_t fl_b = static_cast<size_t>(kIns[i])  * sizeof(float);
            if (!b.w.alloc(backend, 4096u) || !b.scale.alloc(backend, sc_b)) return false;
            float *scp = static_cast<float *>(b.scale.ptr());
            for (uint32_t j = 0u; j < kOuts[i]; ++j) scp[j] = 0.01f;
            if (pols[i] != HF_POLICY_SAFE_FP16) {
                if (!b.wsum.alloc(backend, sc_b) || !b.lut.alloc(backend, 256u)) {
                    return false;
                }
                if (with_inv_fold) {
                    if (!b.inv_fold.alloc(backend, fl_b)) return false;
                    float *flp = static_cast<float *>(b.inv_fold.ptr());
                    for (uint32_t j = 0u; j < kIns[i]; ++j) {
                        flp[j] = 0.85f + 0.0001f * static_cast<float>(j & 127u);
                    }
                }
            }
        }
        w13_fold_shared_    = dit_v5_math::buffers_byte_equal(bundles_[MAT_W1].inv_fold, bundles_[MAT_W3].inv_fold);
        w13_s0_fold_shared_ = false;
        w13_lut_shared_     = dit_v5_math::buffers_byte_equal(bundles_[MAT_W1].lut, bundles_[MAT_W3].lut);
        w13_s0_lut_shared_  = true;
        return true;
    }

    bool attach_audit_sparse_norm_hot(uint32_t khot = 64u, const uint16_t *hmx_w_hot_opt = nullptr,
                                      const std::vector<uint16_t> *hot_cols_opt = nullptr) {
        if (!backend_ || khot < 64u || (khot % 64u) != 0u || khot > 256u) return false;
        auto &b2 = bundles_[MAT_W2];
        const size_t bytes = static_cast<size_t>(kDim) * static_cast<size_t>(khot) * sizeof(uint16_t);
        if (!b2.hot_fp16.alloc(*backend_, bytes)) return false;
        if (hmx_w_hot_opt) {
            std::memcpy(b2.hot_fp16.ptr(), hmx_w_hot_opt, bytes);
        } else {
            std::memset(b2.hot_fp16.ptr(), 0, bytes);
        }
        b2.hot_fp16.sync_to_device();
        b2.sparse_norm_khot = khot;
        b2.sparse_norm_mode = 2u;
        b2.hot_meta.release();
        if (hot_cols_opt && hot_cols_opt->size() == khot) {
            bool is_contig = true;
            for (uint32_t j = 0u; j < khot; ++j) {
                if ((*hot_cols_opt)[j] != static_cast<uint16_t>(kFfnH - khot + j)) {
                    is_contig = false;
                    break;
                }
            }
            if (!is_contig) {
                if (!b2.hot_meta.alloc(*backend_, static_cast<size_t>(khot) * sizeof(uint16_t))) return false;
                std::memcpy(b2.hot_meta.ptr(), hot_cols_opt->data(),
                            static_cast<size_t>(khot) * sizeof(uint16_t));
                b2.hot_meta.sync_to_device();
                b2.sparse_norm_mode = 0u;
            }
        }
        return true;
    }

    bool w2_has_sparse_norm_hot() const { return bundles_[MAT_W2].has_sparse_norm_hot(); }
    uint32_t w2_sparse_norm_khot() const { return bundles_[MAT_W2].sparse_norm_khot; }

    void collect_static_prewarm_entries(std::vector<StaticPrewarmEntry> &out,
                                        size_t &host_pages_touched) const {
        auto add_buf = [&](const HfDmaBuffer &buf, bool l2_inv) {
            if (buf.valid()) out.push_back(StaticPrewarmEntry{&buf, l2_inv});
        };
        add_buf(d_qn_, true);
        add_buf(d_kn_, true);
        for (size_t i = 0u; i < MAT_COUNT; ++i) {
            const auto &b = bundles_[i];
            if (b.is_host_cpu_only()) {
                host_pages_touched += prewarm_touch_host_pages(
                    b.host_f16.w_f16.data(), b.host_f16.host_ram_bytes(), true);
                continue;
            }
            const uint32_t eff_fmt = (b.ext_weight_fmt != 0u)
                ? b.ext_weight_fmt
                : ((b.default_pol == HF_POLICY_FP32_EXACT) ? HF_FMT_FP32 : HF_FMT_INT8_HMX);
            const bool w_l2_inv = (eff_fmt == HF_FMT_FP32) || HfHeteroBackend::fmt_has_cpu_meta_in_b(eff_fmt);
            add_buf(b.w,          w_l2_inv);
            add_buf(b.scale,      true);
            add_buf(b.wsum,       true);
            add_buf(b.lut,        true);
            add_buf(b.inv_fold,   true);
            add_buf(b.hot_fp16,   true);
            add_buf(b.hot_meta,   true);
            add_buf(b.vh,         true);
            add_buf(b.seg_sf16,   true);
            add_buf(b.weff_sum,   true);
            add_buf(b.dualu8_meta,true);
            if (b.has_step0_shadow) {
                const bool s0_l2_inv = (b.step0_pol == HF_POLICY_FP32_EXACT);
                add_buf(b.s0_w,        s0_l2_inv);
                add_buf(b.s0_scale,    true);
                add_buf(b.s0_wsum,     true);
                add_buf(b.s0_lut,      true);
                add_buf(b.s0_inv_fold, true);
            }
        }
        auto touch_vec = [&](const std::vector<float> &v) {
            if (!v.empty()) {
                host_pages_touched += prewarm_touch_host_pages(v.data(), v.size() * sizeof(float), false);
            }
        };
        touch_vec(an1_); touch_vec(an2_); touch_vec(fn1_); touch_vec(fn2_);
        touch_vec(adaln_w_); touch_vec(adaln_b_);
    }

    bool use_proto_b_w2_for_step(int step_idx) const {
        const hf_policy_fmt_t pw2 = policy_for_step(MAT_W2, step_idx);
        const auto &b2 = bundles_[MAT_W2];
        if (!b2.has_sparse_norm_hot() || b2.uses_shadow(step_idx, pw2)) return false;

        if (pw2 != HF_POLICY_KH32_I8PC_FOLD && pw2 != HF_POLICY_KH32_W8A8X2) return false;
        return dit_v6x::is_proto_b_sparse_norm_active(backend_, true);
    }

    void precompute_adaln_st(const std::vector<float> *t_emb, float *dst_4xD) const {
        if (!dst_4xD) return;
        if (has_adaln_ && t_emb && t_emb->size() == 256u) {
            hotpath_v5p2::adaln_block_slice_fused_f32_neon(
                adaln_w_.data(), adaln_b_.data(), t_emb->data(),
                an1_.data(), an2_.data(), fn1_.data(), fn2_.data(),
                dst_4xD, kDim, 256u, 0u, kDim, false);
        } else {
            hotpath_v5p2::stream_copy_f32_neon(dst_4xD + 0u * kDim, an1_.data(), kDim);
            hotpath_v5p2::stream_copy_f32_neon(dst_4xD + 1u * kDim, an2_.data(), kDim);
            hotpath_v5p2::stream_copy_f32_neon(dst_4xD + 2u * kDim, fn1_.data(), kDim);
            hotpath_v5p2::stream_copy_f32_neon(dst_4xD + 3u * kDim, fn2_.data(), kDim);
        }
    }

    void precompute_adaln(const std::vector<float> *t_emb, float *dst_4xD) const {
        if (!dst_4xD) return;
        if (has_adaln_ && t_emb && t_emb->size() == 256u) {
            dit_v5_math::AdalnFusedJob job{
                adaln_w_.data(), adaln_b_.data(), t_emb->data(),
                an1_.data(), an2_.data(), fn1_.data(), fn2_.data(),
                dst_4xD, kDim, 256u, false
            };
            dit_v5_math::AdalnLightPoolV5::instance().run(job);
        } else {
            hotpath_v5p2::stream_copy_f32_neon(dst_4xD + 0u * kDim, an1_.data(), kDim);
            hotpath_v5p2::stream_copy_f32_neon(dst_4xD + 1u * kDim, an2_.data(), kDim);
            hotpath_v5p2::stream_copy_f32_neon(dst_4xD + 2u * kDim, fn1_.data(), kDim);
            hotpath_v5p2::stream_copy_f32_neon(dst_4xD + 3u * kDim, fn2_.data(), kDim);
        }
    }

    void compute_eff_an1(const std::vector<float> *t_emb, float *dst_eff_an1) const {
        if (!dst_eff_an1) return;
        if (has_adaln_ && t_emb && t_emb->size() == 256u) {
            dit_v5_math::AdalnFusedJob job{
                adaln_w_.data(), adaln_b_.data(), t_emb->data(),
                an1_.data(), an2_.data(), fn1_.data(), fn2_.data(),
                dst_eff_an1, kDim, 256u, true
            };
            dit_v5_math::AdalnLightPoolV5::instance().run(job);
        } else {
            hotpath_v5p2::stream_copy_f32_neon(dst_eff_an1, an1_.data(), kDim);
        }
    }

    hf_policy_fmt_t policy_for_step(MatSlot slot, int step_idx) const {
        const size_t s = static_cast<size_t>(std::clamp(step_idx, 0, 4));
        return pol_by_step_[slot][s];
    }

    bool is_two_lvl_64(MatSlot slot) const { return two_lvl_64_[slot]; }
    bool has_step_shadow(MatSlot slot) const { return has_shadow_[slot]; }
    bool w13_fold_shared() const { return w13_fold_shared_; }
    const std::string &prefix() const { return prefix_; }
    int block_id() const { return block_id_; }
    HfFastRpcBackend *backend() const { return backend_; }

    bool w13_fold_shared_for_step(int step_idx) const {
        const hf_policy_fmt_t pw1 = policy_for_step(MAT_W1, step_idx);
        const hf_policy_fmt_t pw3 = policy_for_step(MAT_W3, step_idx);
        const auto &b1 = bundles_[MAT_W1];
        const auto &b3 = bundles_[MAT_W3];
        const bool u1s = b1.uses_shadow(step_idx, pw1);
        const bool u3s = b3.uses_shadow(step_idx, pw3);
        if (u1s == u3s) return u1s ? w13_s0_fold_shared_ : w13_fold_shared_;
        return dit_v5_math::buffers_byte_equal(u1s ? b1.s0_inv_fold : b1.inv_fold,
                                               u3s ? b3.s0_inv_fold : b3.inv_fold);
    }

    bool w13_lut_shared_for_step(int step_idx) const {
        const hf_policy_fmt_t pw1 = policy_for_step(MAT_W1, step_idx);
        const hf_policy_fmt_t pw3 = policy_for_step(MAT_W3, step_idx);
        const auto &b1 = bundles_[MAT_W1];
        const auto &b3 = bundles_[MAT_W3];
        const bool u1s = b1.uses_shadow(step_idx, pw1);
        const bool u3s = b3.uses_shadow(step_idx, pw3);
        if (u1s == u3s) return u1s ? w13_s0_lut_shared_ : w13_lut_shared_;
        return dit_v5_math::buffers_byte_equal(u1s ? b1.s0_lut : b1.lut,
                                               u3s ? b3.s0_lut : b3.lut);
    }

    const float *inv_fold_host_ptr(MatSlot slot, int step_idx, hf_policy_fmt_t pol) const {
        const auto &b = bundles_[slot];
        const bool use_sh = b.uses_shadow(step_idx, pol);
        const HfDmaBuffer &fl = use_sh ? b.s0_inv_fold : b.inv_fold;
        if (!fl.valid() || fl.size() < static_cast<size_t>(b.in_features) * sizeof(float)) return nullptr;
        return static_cast<const float *>(fl.ptr());
    }

    dit_v6x::BlockV6xRoute route_for_step(int step_idx) const {
        const hf_policy_fmt_t pqkv = policy_for_step(MAT_QKV, step_idx);
        const hf_policy_fmt_t pout = policy_for_step(MAT_OUT, step_idx);
        const hf_policy_fmt_t pw1  = policy_for_step(MAT_W1,  step_idx);
        const hf_policy_fmt_t pw3  = policy_for_step(MAT_W3,  step_idx);
        const hf_policy_fmt_t pw2  = policy_for_step(MAT_W2,  step_idx);
        const bool pb_w2 = use_proto_b_w2_for_step(step_idx);
        const auto &b2   = bundles_[MAT_W2];
        const bool pb_hot64 = pb_w2 && (b2.sparse_norm_mode == 2u) && (b2.sparse_norm_khot == 64u);
        const bool w2_bf16_ok = dit_v5_math::w2_supports_bf16_rot(pw2) || (b2.ext_weight_fmt != 0u);
        return dit_v6x::classify_block_route(
            backend_, pqkv, pout, pw1, pw3, pw2,
            w13_fold_shared_for_step(step_idx),
            w2_bf16_ok,
            pb_w2,
            w13_lut_shared_for_step(step_idx),
            block_id_,
            pb_hot64,
            bundles_[MAT_QKV].ext_weight_fmt,
            bundles_[MAT_OUT].ext_weight_fmt,
            bundles_[MAT_W1].ext_weight_fmt,
            bundles_[MAT_W3].ext_weight_fmt,
            b2.ext_weight_fmt);
    }

    static bool chain_can_use_v6x_fp16_x(const std::vector<HfDitBlockRunnerV5 *> &blocks, int step_idx) {
        if (blocks.empty() || !blocks[0] || !dit_v6x::is_v6x_active(blocks[0]->backend_)) return false;
        for (const auto *b : blocks) {
            if (!b || !b->route_for_step(step_idx).full_5op_fp16) return false;
        }
        return true;
    }

    static bool entries_can_use_v6x_fp16_x(const std::vector<ChainedBlockEntry> &entries, int step_idx) {
        if (entries.empty() || !entries[0].block || !dit_v6x::is_v6x_active(entries[0].block->backend_)) return false;
        for (const auto &e : entries) {
            if (!e.block || !e.block->route_for_step(step_idx).full_5op_fp16) return false;
        }
        return true;
    }

    static bool entries_can_use_v6x_bf16_x(const std::vector<ChainedBlockEntry> &entries, int step_idx) {
        if (entries.empty() || !entries[0].block || !dit_v6x::is_v6x_active(entries[0].block->backend_)) return false;
        for (const auto &e : entries) {
            if (!e.block || !e.block->route_for_step(step_idx).full_5op_bf16) return false;
        }
        return true;
    }

    static void stamp_hextriton_w2_hint(hf_op_desc_t &d, const HfFastRpcBackend *bk) {
        if (!bk || d.op_id != HF_OP_GEMM_HETERO) return;
        const auto *htr_e = hextriton::htr_lookup_frozen_table(d.op_id, d.m, d.n, d.k, d.weight_fmt);
        if (!htr_e) return;
        const bool is_v81 = bk->is_v81();
        hextriton::HtrTileHint hh{};
        hh.bm = htr_e->bm; hh.bn = htr_e->bn; hh.bk = htr_e->bk;
        hh.dma_chunk_kb   = htr_e->dma_chunk_kb;
        hh.nhvx           = is_v81 ? htr_e->nhvx : 6u;
        hh.ndma           = is_v81 ? htr_e->ndma : 1u;
        hh.db_a           = htr_e->db_a; hh.db_b = htr_e->db_b; hh.mid_mode = htr_e->mid_mode;
        hh.vmm_in_vtcm    = is_v81 ? htr_e->vmm_in_vtcm : 0u;
        hh.use_v81_vcvt   = is_v81 ? htr_e->use_v81_vcvt : 0u;
        hh.tile_order     = htr_e->tile_order; hh.force_bf16_out = 0u;
        hh.prepack_v      = htr_e->prepack_v; hh.shared_act = htr_e->shared_act;
        hextriton::encode_hint_into_desc(d, hh);
    }

    static void attach_sparse_norm_w2_hook(hf_op_desc_t &d, HfDitWorkspaceV5 *ws, HfFastRpcBackend *bk) {
        if (!bk || !ws || d.op_id != HF_OP_GEMM_HETERO) return;
        if (!dit_v6x::is_sparse_norm_w2_active(bk)) return;
        d.flags |= HF_FLAG_EXT_SPARSE_NORM;
        if (ws->ensure_sparse_meta(*bk)) {
            hf_desc_set_aux_va0(&d, ws->d_sparse_meta.dsp_va(), static_cast<uint32_t>(ws->d_sparse_meta.size()));
            d.flags |= HF_FLAG_EXT_OUTLIER_BYPASS;
        }
        d.param[3] = HF_SPARSE_NORM_PACK_PARAM3(1u, 32u);
    }

    void upload_block_mod_for_route(HfDitWorkspaceV5 *ws, uint32_t mod_slot,
                                    const float *precomp_mod, const std::vector<float> *t_emb,
                                    int step_idx, const dit_v6x::BlockV6xRoute &route,
                                    bool &mod_changed_out, bool &all_precomp_out,
                                    bool run_f16_x = false, bool run_bf16_x = false) const {
        const bool run_x16      = run_f16_x || run_bf16_x;
        const bool route_5op16  = (run_f16_x && route.full_5op_fp16) || (run_bf16_x && route.full_5op_bf16);
        const bool fuse_qkv_mod = route_5op16 || (!run_x16 && route.v6x_qkv_f32);
        const bool fuse_ffn_mod = route_5op16 || (!run_x16 && route.v6x_ffn_f32_bf16);
        const float *fl_qkv = fuse_qkv_mod ? inv_fold_host_ptr(MAT_QKV, step_idx, policy_for_step(MAT_QKV, step_idx)) : nullptr;
        const float *fl_w1  = fuse_ffn_mod ? inv_fold_host_ptr(MAT_W1,  step_idx, policy_for_step(MAT_W1,  step_idx)) : nullptr;

        if (precomp_mod) {
            if (!fl_qkv && !fl_w1) {
                if (ws->upload_mod_slice_checked(mod_slot, precomp_mod, 4u * kDim, kDim)) {
                    mod_changed_out = true;
                }
            } else {
                std::array<float, kDim> tmp_fused;
                if (fl_qkv) {
                    dit_v6x::fuse_eff_w_with_inv_fold(tmp_fused.data(), precomp_mod + 0u * kDim, fl_qkv, kDim);
                    if (ws->upload_mod_subslot_checked(mod_slot, 0u, tmp_fused.data(), kDim, kDim)) mod_changed_out = true;
                } else {
                    if (ws->upload_mod_subslot_checked(mod_slot, 0u, precomp_mod + 0u * kDim, kDim, kDim)) mod_changed_out = true;
                }
                if (ws->upload_mod_subslot_checked(mod_slot, 1u, precomp_mod + 1u * kDim, kDim, kDim)) mod_changed_out = true;
                if (fl_w1) {
                    dit_v6x::fuse_eff_w_with_inv_fold(tmp_fused.data(), precomp_mod + 2u * kDim, fl_w1, kDim);
                    if (ws->upload_mod_subslot_checked(mod_slot, 2u, tmp_fused.data(), kDim, kDim)) mod_changed_out = true;
                } else {
                    if (ws->upload_mod_subslot_checked(mod_slot, 2u, precomp_mod + 2u * kDim, kDim, kDim)) mod_changed_out = true;
                }
                if (ws->upload_mod_subslot_checked(mod_slot, 3u, precomp_mod + 3u * kDim, kDim, kDim)) mod_changed_out = true;
            }
        } else {
            all_precomp_out = false;
            mod_changed_out = true;
            float *dst4 = ws->mod_slot_ptr(mod_slot, 0u, kDim);
            precompute_adaln(t_emb, dst4);
            if (fl_qkv) dit_v6x::fuse_eff_w_with_inv_fold(dst4 + 0u * kDim, dst4 + 0u * kDim, fl_qkv, kDim);
            if (fl_w1)  dit_v6x::fuse_eff_w_with_inv_fold(dst4 + 2u * kDim, dst4 + 2u * kDim, fl_w1,  kDim);
        }
    }

    void unload() {
        owned_ws_.release();
        d_qn_.release();
        d_kn_.release();
        loader_.close();
        for (size_t i = 0u; i < MAT_COUNT; ++i) bundles_[i] = HeteroMatrixBundle{};
        backend_ = nullptr;
    }

    void append_ffn_ops(std::vector<hf_op_desc_t> &ops, int step_idx, HfDitWorkspaceV5 *ws,
                        uint32_t M_ffn, uint64_t va_act_in, uint64_t va_x_res,
                        uint64_t va_mod3, uint32_t sz_mod1, float eps_1e5,
                        hf_policy_fmt_t pw1, hf_policy_fmt_t pw3, hf_policy_fmt_t pw2,
                        bool can_fuse_op23, F23MidMode mid_used, bool keep_x_on_dsp,
                        uint64_t va_next_an1_fuse, uint32_t M_next_full,
                        size_t &idx_op23_out, size_t &idx_w2_out, size_t &idx_post2_out,
                        bool &w13_shared_out, uint64_t va_x_out_override = 0u,
                        bool act_is_f16 = false) const {
        const bool mid_is_16b     = (mid_used != F23MidMode::FP32);
        const size_t act_eb       = act_is_f16 ? 2u : 4u;
        const size_t sz_md_ffn    = static_cast<size_t>(M_ffn) * kDim * sizeof(float);
        const size_t sz_act_ffn   = static_cast<size_t>(M_ffn) * kDim * act_eb;
        const size_t sz_mid       = static_cast<size_t>(M_ffn) * kFfnH * (mid_is_16b ? 2u : 4u);
        const size_t sz_ffn32     = static_cast<size_t>(M_ffn) * kFfnH * sizeof(float);
        const uint32_t sz_rmeta   = static_cast<uint32_t>(
            static_cast<size_t>(M_ffn) * ((mid_used == F23MidMode::BF16_ROT) ? 8u : 4u));

        idx_op23_out = ops.size();
        w13_shared_out = false;
        if (can_fuse_op23) {
            hf_op_desc_t d{};
            d.op_id = HF_OP_FFN_GATE_UP_FUSED;
            d.m = M_ffn;
            d.va_a = va_act_in;           d.size_a = static_cast<uint32_t>(sz_act_ffn);
            d.va_c = ws->d_big0.dsp_va(); d.size_c = static_cast<uint32_t>(sz_mid);
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
                      (act_is_f16 ? 0u : HF_FLAG_A_IS_F32) |
                      (mid_is_16b ? 0u : HF_FLAG_C_IS_F32) |
                      HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_W1].bind_to_desc(d, step_idx, *backend_, pw1);
            if (two_lvl_64_[MAT_W1]) d.flags |= HF_FLAG_TWO_LVL_64;

            const auto &b1 = bundles_[MAT_W1];
            const auto &b3 = bundles_[MAT_W3];
            const bool u1s = b1.uses_shadow(step_idx, pw1);
            const bool u3s = b3.uses_shadow(step_idx, pw3);
            const HfDmaBuffer &w3_w  = u3s ? b3.s0_w        : b3.w;
            const HfDmaBuffer &w3_s  = u3s ? b3.s0_scale    : b3.scale;
            const HfDmaBuffer &w3_ws = u3s ? b3.s0_wsum     : b3.wsum;
            const HfDmaBuffer &w3_lt = u3s ? b3.s0_lut      : b3.lut;
            const HfDmaBuffer &w3_fl = u3s ? b3.s0_inv_fold : b3.inv_fold;
            const bool folds_shared  = (u1s == u3s) ? (u1s ? w13_s0_fold_shared_ : w13_fold_shared_)
                                                    : dit_v5_math::buffers_byte_equal(u1s ? b1.s0_inv_fold : b1.inv_fold, w3_fl);
            w13_shared_out = folds_shared;

            d.va_b3 = w3_w.dsp_va(); d.size_b3 = static_cast<uint32_t>(w3_w.size());
            if (w3_s.valid())  { d.va_scale3 = w3_s.dsp_va();  d.size_scale3 = static_cast<uint32_t>(w3_s.size()); }
            if (w3_ws.valid()) { d.va_b2     = w3_ws.dsp_va(); d.size_b2     = static_cast<uint32_t>(w3_ws.size()); }
            if (w3_lt.valid()) { d.va_scale2 = w3_lt.dsp_va(); d.size_scale2 = static_cast<uint32_t>(w3_lt.size()); }
            if (folds_shared) {
                d.va_fold2   = d.va_fold;
                d.size_fold2 = d.size_fold;
                d.flags     |= HF_FLAG_EXT_F23_SHARED_ACT;
            } else if (w3_fl.valid()) {
                d.va_fold2   = w3_fl.dsp_va();
                d.size_fold2 = static_cast<uint32_t>(w3_fl.size());
            }

            uint32_t w3_flags = 0u;
            if (two_lvl_64_[MAT_W3]) w3_flags |= HF_FLAG_TWO_LVL_64;
            if (w3_fl.valid())       w3_flags |= HF_FLAG_HAS_FOLD;
            d.param[0] = w3_flags;
            d.param[1] = 3u;

            if (mid_used == F23MidMode::BF16_ROT) {
                d.flags |= HF_FLAG_EXT_F23_OUT_BF16_ROT;
                const auto &b2 = bundles_[MAT_W2];
                const bool u2s = b2.uses_shadow(step_idx, pw2);
                const HfDmaBuffer &w2_fl = u2s ? b2.s0_inv_fold : b2.inv_fold;
                if (w2_fl.valid()) {
                    hf_desc_set_aux_va0(&d, w2_fl.dsp_va(), static_cast<uint32_t>(w2_fl.size()));
                }
                hf_desc_set_aux_va1(&d, ws->d_row_meta.dsp_va(), sz_rmeta);
            } else if (mid_used == F23MidMode::SCALED_FP16) {
                d.flags |= HF_FLAG_EXT_F23_OUT_SCALED_FP16;
                hf_desc_set_aux_va1(&d, ws->d_row_meta.dsp_va(), sz_rmeta);
            }
            ops.push_back(d);
        } else {
            hf_op_desc_t dw1{};
            dw1.m = M_ffn;
            dw1.va_a = va_act_in;           dw1.size_a = static_cast<uint32_t>(sz_act_ffn);
            dw1.va_c = ws->d_big0.dsp_va(); dw1.size_c = static_cast<uint32_t>(sz_ffn32);
            dw1.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
                        (act_is_f16 ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_C_IS_F32 |
                        HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_W1].bind_to_desc(dw1, step_idx, *backend_, pw1);
            if (two_lvl_64_[MAT_W1]) dw1.flags |= HF_FLAG_TWO_LVL_64;
            ops.push_back(dw1);

            hf_op_desc_t dw3{};
            dw3.m = M_ffn;
            dw3.va_a = va_act_in;           dw3.size_a = static_cast<uint32_t>(sz_act_ffn);
            dw3.va_c = ws->d_big1.dsp_va(); dw3.size_c = static_cast<uint32_t>(sz_ffn32);
            dw3.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
                        (act_is_f16 ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_C_IS_F32 |
                        HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_W3].bind_to_desc(dw3, step_idx, *backend_, pw3);
            if (two_lvl_64_[MAT_W3]) dw3.flags |= HF_FLAG_TWO_LVL_64;
            ops.push_back(dw3);

            hf_op_desc_t dsw{};
            dsw.magic = HF_ABI_MAGIC; dsw.abi_version = HF_ABI_VERSION;
            dsw.op_id = HF_OP_SWIGLU_F32; dsw.m = M_ffn; dsw.n = kFfnH; dsw.h_mid = kFfnH;
            dsw.va_a = ws->d_big0.dsp_va(); dsw.size_a = static_cast<uint32_t>(sz_ffn32);
            dsw.va_b = ws->d_big1.dsp_va(); dsw.size_b = static_cast<uint32_t>(sz_ffn32);
            dsw.va_c = ws->d_big0.dsp_va(); dsw.size_c = static_cast<uint32_t>(sz_ffn32);
            dsw.flags = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            ops.push_back(dsw);
        }

        const bool use_proto_b = use_proto_b_w2_for_step(step_idx) &&
                                 (mid_used != F23MidMode::BF16_ROT) &&
                                 ws->ensure_sparse_hot_act(*backend_, M_ffn, bundles_[MAT_W2].sparse_norm_khot);

        const hf_policy_fmt_t pw2_eff = use_proto_b ? HF_POLICY_KH32_I8PC_FOLD : pw2;
        const uint32_t pb_khot        = use_proto_b ? bundles_[MAT_W2].sparse_norm_khot : 0u;
        const uint32_t pb_mode        = use_proto_b ? bundles_[MAT_W2].sparse_norm_mode : 2u;
        const bool pb_out_f16         = use_proto_b && dit_v6x::sparse_norm_w2_f16_out_requested();
        const bool pb_inline_op20     = use_proto_b && (pw2_eff == HF_POLICY_KH32_I8PC_FOLD) &&
                                        dit_v6x::is_sparse_norm_inline_op20_active(backend_);
        const bool pb_mid_f16         = (mid_used != F23MidMode::FP32);
        const bool pb_mid_sf16        = (mid_used == F23MidMode::SCALED_FP16);
        const size_t hot_scale_off    = pb_mid_sf16
            ? ((static_cast<size_t>(M_ffn) * sizeof(float) + 4095u) & ~static_cast<size_t>(4095u))
            : 0u;
        const uint64_t va_hot_scale   = ws->d_row_meta.dsp_va() + hot_scale_off;
        const size_t sz_w2_out        = static_cast<size_t>(M_ffn) * kDim * (pb_out_f16 ? 2u : 4u);
        const size_t sz_hhot          = static_cast<size_t>(M_ffn) * static_cast<size_t>(pb_khot) * sizeof(uint16_t);
        const size_t sz_hscale        = static_cast<size_t>(M_ffn) * sizeof(float);

        if (use_proto_b) {

            hf_op_desc_t dsp1{};
            dsp1.magic       = HF_ABI_MAGIC;
            dsp1.abi_version = HF_ABI_VERSION;
            dsp1.op_id       = HF_OP_SPNORM_SPLIT_GATHER;
            dsp1.m           = M_ffn;
            dsp1.n           = pb_khot;
            dsp1.k           = kFfnH;
            dsp1.h_mid       = pb_khot;
            dsp1.va_a        = ws->d_big0.dsp_va();           dsp1.size_a  = static_cast<uint32_t>(pb_mid_f16 ? sz_mid : sz_ffn32);
            dsp1.va_c        = ws->d_big0.dsp_va();           dsp1.size_c  = static_cast<uint32_t>(pb_mid_f16 ? sz_mid : sz_ffn32);
            dsp1.va_b2       = ws->d_sparse_hot_act.dsp_va(); dsp1.size_b2 = static_cast<uint32_t>(sz_hhot);
            dsp1.va_b3       = va_hot_scale;                  dsp1.size_b3 = static_cast<uint32_t>(sz_hscale);
            dsp1.param[0]    = pb_mode;
            if (pb_mode < 2u && bundles_[MAT_W2].hot_meta.valid()) {
                dsp1.va_lut   = bundles_[MAT_W2].hot_meta.dsp_va();
                dsp1.size_lut = static_cast<uint32_t>(bundles_[MAT_W2].hot_meta.size());
            }
            dsp1.flags       = (pb_mid_f16 ? 0u : (HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32)) |
                               (pb_mid_sf16 ? HF_FLAG_A_IS_SCALED_FP16 : 0u) |
                               HF_FLAG_B_STATIC | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            if (pb_mid_sf16) {
                hf_desc_set_aux_va1(&dsp1, ws->d_row_meta.dsp_va(), sz_rmeta);
            }
            ops.push_back(dsp1);
        }

        idx_w2_out = ops.size();
        {
            hf_op_desc_t d{};
            d.m = M_ffn;
            d.va_a = ws->d_big0.dsp_va(); d.size_a = static_cast<uint32_t>(mid_is_16b ? sz_mid : sz_ffn32);
            d.va_c = ws->d_out.dsp_va();  d.size_c = static_cast<uint32_t>(sz_w2_out);
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
                      (mid_is_16b ? 0u : HF_FLAG_A_IS_F32) |
                      (pb_out_f16 ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                      HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_W2].bind_to_desc(d, step_idx, *backend_, pw2_eff);
            if (two_lvl_64_[MAT_W2]) d.flags |= HF_FLAG_TWO_LVL_64;
            if (pw2_eff == HF_POLICY_KH32_W8A8X2) {

                d.param[2] = 0u;
            }
            if (mid_used == F23MidMode::BF16_ROT) {
                d.rot_mode  = HF_ROT_NONE;
                d.va_fold   = 0u;
                d.size_fold = 0u;
                d.flags    &= ~HF_FLAG_HAS_FOLD;
                d.flags    |= HF_FLAG_A_IS_BF16_ROT;
                hf_desc_set_aux_va1(&d, ws->d_row_meta.dsp_va(), sz_rmeta);
            } else if (mid_used == F23MidMode::SCALED_FP16) {
                d.flags |= HF_FLAG_A_IS_SCALED_FP16;
                hf_desc_set_aux_va1(&d, ws->d_row_meta.dsp_va(), sz_rmeta);
            }
            if (pb_inline_op20) {

                d.h_mid       = pb_khot;
                d.va_b2       = ws->d_sparse_hot_act.dsp_va();
                d.size_b2     = static_cast<uint32_t>(sz_hhot);
                d.va_b3       = bundles_[MAT_W2].hot_fp16.dsp_va();
                d.size_b3     = static_cast<uint32_t>(bundles_[MAT_W2].hot_fp16.size());
                d.va_scale2   = va_hot_scale;
                d.size_scale2 = static_cast<uint32_t>(sz_hscale);
                d.flags      |= HF_FLAG_OP20_INLINE_HOT_FP16;
            }
            stamp_hextriton_w2_hint(d, backend_);
            if (!use_proto_b) {
                attach_sparse_norm_w2_hook(d, ws, backend_);
            }
            ops.push_back(d);
        }

        if (use_proto_b && !pb_inline_op20) {

            hf_op_desc_t dsp2{};
            dsp2.magic       = HF_ABI_MAGIC;
            dsp2.abi_version = HF_ABI_VERSION;
            dsp2.op_id       = HF_OP_SPNORM_HOT_FP16_ACC;
            dsp2.weight_fmt  = HF_FMT_SAFE_FP16;
            dsp2.m           = M_ffn;
            dsp2.n           = kDim;
            dsp2.k           = pb_khot;
            dsp2.va_a        = ws->d_sparse_hot_act.dsp_va();
            dsp2.size_a      = static_cast<uint32_t>(sz_hhot);
            dsp2.va_b        = bundles_[MAT_W2].hot_fp16.dsp_va();
            dsp2.size_b      = static_cast<uint32_t>(bundles_[MAT_W2].hot_fp16.size());
            dsp2.va_c        = ws->d_out.dsp_va();
            dsp2.size_c      = static_cast<uint32_t>(sz_w2_out);
            dsp2.va_scale    = va_hot_scale;
            dsp2.size_scale  = static_cast<uint32_t>(sz_hscale);
            dsp2.flags       = (pb_out_f16 ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                               HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
                               (backend_->has_feat(HF_FEAT_HMX_SWAPACC) ? HF_FLAG_USE_SWAPACC : 0u) |
                               HF_FLAG_EXT_RESIDUAL_ADD | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            ops.push_back(dsp2);
        }

        idx_post2_out = ops.size();
        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
            d.m = M_ffn; d.k = kDim;
            std::memcpy(&d.param[0], &eps_1e5, 4);
            const uint64_t va_post2_c = (va_x_out_override != 0u) ? va_x_out_override : va_x_res;
            d.va_a     = ws->d_out.dsp_va(); d.size_a     = static_cast<uint32_t>(sz_w2_out);
            d.va_b     = va_x_res;           d.size_b     = static_cast<uint32_t>(sz_md_ffn);
            d.va_c     = va_post2_c;         d.size_c     = static_cast<uint32_t>(sz_md_ffn);
            d.va_scale = va_mod3;            d.size_scale = sz_mod1;
            d.flags    = (pb_out_f16 ? HF_FLAG_A_IS_F16_EXPLICIT : HF_FLAG_A_IS_F32) |
                         HF_FLAG_C_IS_F32 | HF_FLAG_EXT_A_ON_DSP;
            if (keep_x_on_dsp) d.flags |= HF_FLAG_EXT_C_ON_DSP;
            if (va_next_an1_fuse != 0u && keep_x_on_dsp) {
                d.param[1] = 0u;
                d.param[2] = M_next_full;
                std::memcpy(&d.param[3], &eps_1e5, 4);
                d.va_scale2 = va_next_an1_fuse;   d.size_scale2 = sz_mod1;
                d.va_b3     = ws->d_act.dsp_va(); d.size_b3     = static_cast<uint32_t>(static_cast<size_t>(M_next_full) * kDim * act_eb);
                d.flags    |= HF_FLAG_EXT_FUSE_NEXT_NORM | (act_is_f16 ? HF_FLAG_EXT_C_IS_F16 : 0u);
            }
            ops.push_back(d);
        }
    }

    bool resolve_qkv_f16(bool req) const {

        static const int v79_ov = []() -> int {
            const char *e = std::getenv("HF_DIT_V79_QKV_F16");
            if (!e || !e[0]) return 0;
            return (e[0] == '1') ? 1 : 0;
        }();
        if (!req) return false;
        if (!backend_ || backend_->profile().target_arch >= 81u) return true;
        return (v79_ov == 1);
    }

    bool resolve_act_f16() const {

        static const int env_ov = []() -> int {
            const char *e = std::getenv("HF_DIT_ACT_F16");
            if (!e || !e[0]) return -1;
            return (e[0] == '0') ? 0 : 1;
        }();
        if (env_ov == 0) return false;
        if (env_ov == 1) return true;
        if (!backend_) return false;
        return backend_->profile().target_arch >= 81u;
    }

    bool resolve_prepacked_v(bool req) const {

        static const int env_ov = []() -> int {
            const char *e = std::getenv("HF_DIT_PREPACK_V");
            if (!e || !e[0]) return -1;
            return (e[0] == '1') ? 1 : 0;
        }();
        if (env_ov == 0) return false;
        if (env_ov == 1) return req;
        (void)req;
        return false;
    }

    F23MidMode resolve_mid_mode(F23MidMode req, bool can_fuse_op23, hf_policy_fmt_t pw2,
                                bool use_proto_b = false) const {
        if (!can_fuse_op23) return F23MidMode::FP32;

        if (use_proto_b)    return F23MidMode::SCALED_FP16;
        if (req == F23MidMode::AUTO_V5) {
            static const int v81_mid_ov = []() -> int {
                const char *e = std::getenv("HF_DIT_V81_MID");
                if (!e || !e[0]) return 0;
                if (std::strcmp(e, "bf16") == 0) return 1;
                if (std::strcmp(e, "sf16") == 0) return 2;
                return 0;
            }();
            const bool is_v81 = (!backend_ || backend_->profile().target_arch >= 81u);
            const bool w2_rot_ok = dit_v5_math::w2_supports_bf16_rot(pw2) || (bundles_[MAT_W2].ext_weight_fmt != 0u);
            if (is_v81) {

                if (v81_mid_ov == 1) {
                    return w2_rot_ok ? F23MidMode::BF16_ROT : F23MidMode::SCALED_FP16;
                }
                return F23MidMode::SCALED_FP16;
            }

            return w2_rot_ok ? F23MidMode::BF16_ROT : F23MidMode::SCALED_FP16;
        }
        if (req == F23MidMode::BF16_ROT && !dit_v5_math::w2_supports_bf16_rot(pw2) &&
            bundles_[MAT_W2].ext_weight_fmt == 0u) {
            return F23MidMode::SCALED_FP16;
        }
        return req;
    }

    static bool substage_log_enabled() {
        static const bool en = []() -> bool {
            const char *e = std::getenv("HF_DIT_SUBSTAGE_LOG");
            return (e && e[0] == '1');
        }();
        return en;
    }

    BlockOpIndices append_block_ops(std::vector<hf_op_desc_t> &ops, HfDitWorkspaceV5 *ws,
                                    uint32_t M, uint64_t pe_va, uint32_t pe_size, bool pe_updated,
                                    int step_idx, uint32_t mod_block_slot,
                                    uint32_t trim_start, uint32_t trim_end,
                                    bool x_already_on_dsp, bool keep_x_on_dsp,
                                    F23MidMode f23_mid_mode, uint32_t exact_txt,
                                    bool use_prepacked_v, uint32_t attn_extra_flags, uint32_t v7_param3,
                                    bool use_qkv_f16, bool skip_norm1_in,
                                    uint64_t next_blk_eff_an1_va,
                                    uint32_t row_offset = 0u, uint32_t inv_prefix_rows = 0u,
                                    bool x_is_f16 = false, bool x_is_bf16 = false) const {
        BlockOpIndices idx{};
        const size_t op_start = ops.size();

        idx.pqkv = policy_for_step(MAT_QKV, step_idx);
        idx.pout = policy_for_step(MAT_OUT, step_idx);
        idx.pw1  = policy_for_step(MAT_W1,  step_idx);
        idx.pw3  = policy_for_step(MAT_W3,  step_idx);
        idx.pw2  = policy_for_step(MAT_W2,  step_idx);

        const dit_v6x::BlockV6xRoute v6r = route_for_step(step_idx);
        const bool x_is_x16        = x_is_f16 || x_is_bf16;
        const bool use_v6x_5op     = (v6r.full_5op_fp16 && x_is_f16) || (v6r.full_5op_bf16 && x_is_bf16);
        const bool use_hyb_qkv     = (!x_is_x16) && v6r.v6x_qkv_f32;
        const bool use_v6x_out_f32 = (!x_is_x16) && v6r.v6x_out_f32;
        const bool use_hyb_ffn     = (!x_is_x16) && v6r.v6x_ffn_f32_bf16;
        const bool use_v6x_w2_f32  = (!x_is_x16) && v6r.v6x_w2_f32;
        const bool use_pb_v6x_hot  = v6r.proto_b_v6x_hot64 && (use_v6x_5op || use_v6x_w2_f32);
        const bool use_proto_b_w2  = v6r.proto_b_w2 && (use_pb_v6x_hot || (!x_is_x16));

        idx.used_proto_b_w2 = use_proto_b_w2;
        idx.proto_b_khot    = use_proto_b_w2 ? bundles_[MAT_W2].sparse_norm_khot : 0u;
        idx.can_fuse_op23 = (idx.pw1 == idx.pw3) && dit_v5_math::op23_supports_policy(idx.pw1);
        idx.mid_used      = use_v6x_5op ? F23MidMode::BF16_ROT
                                        : (use_hyb_ffn ? F23MidMode::BF16_ROT
                                                       : resolve_mid_mode(f23_mid_mode, idx.can_fuse_op23, idx.pw2, use_proto_b_w2));
        idx.mid_is_16b    = (idx.mid_used != F23MidMode::FP32);
        idx.qkv_f16_act   = use_v6x_5op ? true : resolve_qkv_f16(use_qkv_f16);
        idx.act_f16       = use_v6x_5op ? true : resolve_act_f16();
        idx.do_skip_n1    = (!use_v6x_5op && !use_hyb_qkv) && skip_norm1_in && x_already_on_dsp && (inv_prefix_rows == 0u);

        uint32_t M_ffn = M, t0_trim = 0u, t1_trim = M;
        if (trim_end > trim_start && trim_end <= M && (trim_start > 0u || trim_end < M)) {
            t0_trim = trim_start;
            t1_trim = trim_end;
            M_ffn   = trim_end - trim_start;
        }
        idx.do_fuse_next_n1 = (!use_v6x_5op && !use_v6x_w2_f32) && (next_blk_eff_an1_va != 0u) && keep_x_on_dsp &&
                              (t0_trim == 0u && t1_trim == M && row_offset == 0u);

        const size_t x_eb      = x_is_x16 ? 2u : 4u;
        const size_t x_off_b   = static_cast<size_t>(row_offset) * kDim * x_eb;
        const uint64_t va_x    = ws->d_x.dsp_va() + x_off_b;
        const size_t act_eb    = idx.act_f16 ? 2u : 4u;
        const size_t sz_md     = static_cast<size_t>(M) * kDim * sizeof(float);
        const size_t sz_act    = static_cast<size_t>(M) * kDim * act_eb;
        const size_t sz_qkv    = static_cast<size_t>(M) * (3u * kDim) * (idx.qkv_f16_act ? 2u : 4u);
        const size_t sz_act_ffn = static_cast<size_t>(M_ffn) * kDim * act_eb;

        const uint64_t va_mod0 = ws->mod_slot_va(mod_block_slot, 0u, kDim);
        const uint64_t va_mod1 = ws->mod_slot_va(mod_block_slot, 1u, kDim);
        const uint64_t va_mod2 = ws->mod_slot_va(mod_block_slot, 2u, kDim);
        const uint64_t va_mod3 = ws->mod_slot_va(mod_block_slot, 3u, kDim);
        const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));

        const size_t slice_f16 = (static_cast<size_t>(M) * kDim * 2u + 4095u) & ~static_cast<size_t>(4095u);
        const uint64_t va_q = ws->d_big1.dsp_va() + 0u * slice_f16;
        const uint64_t va_k = ws->d_big1.dsp_va() + 1u * slice_f16;
        const uint64_t va_v = ws->d_big1.dsp_va() + 2u * slice_f16;
        const uint64_t va_o = ws->d_big1.dsp_va() + 3u * slice_f16;

        const bool use_v7_lossless = (M >= 64u && (M % 32u) == 0u && exact_txt < M);
        const float q_mul   = use_v7_lossless ? (1.4426950408889634f / std::sqrt(static_cast<float>(kHD))) : 1.0f;
        const float eps_1e5 = 1e-5f, eps_1e6 = 1e-6f;
        const float attn_sc = 1.0f / std::sqrt(static_cast<float>(kHD));
        const uint32_t v6_ef = dit_v6x::default_v6x_extra_flags();
        const uint32_t v6_pf = dit_v6x::default_v6x_plan_flags();

        if (inv_prefix_rows > 0u) {
            hf_op_desc_t dinv{};
            dinv.magic = HF_ABI_MAGIC; dinv.abi_version = HF_ABI_VERSION;
            dinv.op_id  = HF_OP_NOP;
            dinv.va_a   = ws->d_x.dsp_va();
            dinv.size_a = static_cast<uint32_t>(static_cast<size_t>(inv_prefix_rows) * kDim * x_eb);
            dinv.flags  = (x_is_x16 ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
            ops.push_back(dinv);
        }

        const bool pb_hot_ready = use_pb_v6x_hot && ws->ensure_sparse_hot_act(*backend_, M_ffn, 64u);
        const hf_policy_fmt_t pw2_v6x_eff = pb_hot_ready ? HF_POLICY_KH32_I8PC_FOLD : idx.pw2;
        const uint64_t va_hot_act = pb_hot_ready ? ws->d_sparse_hot_act.dsp_va() : 0u;
        const uint32_t sz_hot_act = pb_hot_ready ? static_cast<uint32_t>(static_cast<size_t>(M_ffn) * 64u * sizeof(float)) : 0u;
        const uint64_t va_w2_hot  = pb_hot_ready ? bundles_[MAT_W2].hot_fp16.dsp_va() : 0u;
        const uint32_t sz_w2_hot  = pb_hot_ready ? static_cast<uint32_t>(bundles_[MAT_W2].hot_fp16.size()) : 0u;

        if (use_v6x_5op) {
            const bool qkv_prefused = (inv_fold_host_ptr(MAT_QKV, step_idx, idx.pqkv) != nullptr);
            const bool w1_prefused  = (inv_fold_host_ptr(MAT_W1,  step_idx, idx.pw1)  != nullptr);
            const uint32_t sz_ystg  = static_cast<uint32_t>(std::min<size_t>(ws->d_out.size(), dit_v6x::max_y_stage_bytes(M, kDim)));
            const uint32_t sz_rmeta = static_cast<uint32_t>(static_cast<size_t>(M_ffn) * 2u * sizeof(float));
            idx.used_v6x_megatile     = true;
            idx.used_v6x_fp16_x       = true;
            idx.used_v6x_prefused_mod = qkv_prefused && w1_prefused;
            idx.w13_fold_shared       = true;
            idx.v6x_ops_count         = 4u;

            idx.idx_qkv  = ops.size();
            idx.idx_rope = idx.idx_qkv;
            ops.push_back(dit_v6x::build_op90_qkv_fused(
                bundles_[MAT_QKV], step_idx, *backend_, idx.pqkv,
                M, kHeads, kHD, kDim,
                va_x, x_is_f16, x_already_on_dsp,
                va_mod0, sz_mod1, qkv_prefused,
                d_qn_.dsp_va(), static_cast<uint32_t>(d_qn_.size()),
                d_kn_.dsp_va(), static_cast<uint32_t>(d_kn_.size()),
                pe_va, pe_size, pe_updated,
                va_q, va_k, va_v, static_cast<uint32_t>(slice_f16),
                eps_1e5, q_mul, eps_1e6, v6_ef, v6_pf, 0u, 0u, x_is_bf16));

            idx.idx_attn = ops.size();
            idx.do_prepack_v = false;
            ops.push_back(dit_v6x::build_op81_attn_v7(
                M, kHeads, kHD, exact_txt,
                va_q, va_k, va_v, va_o, static_cast<uint32_t>(slice_f16),
                attn_extra_flags, v7_param3, false, step_idx, backend_));

            if (x_is_bf16 && !v6r.v6x_out) {

                const uint64_t va_out_f32 = (ws->d_out.size() >= sz_md) ? ws->d_out.dsp_va() : ws->d_big0.dsp_va();
                idx.v6x_ops_count = 3u;
                idx.idx_out = ops.size();
                {
                    hf_op_desc_t d{};
                    d.m = M;
                    d.va_a = va_o;       d.size_a = static_cast<uint32_t>(slice_f16);
                    d.va_c = va_out_f32; d.size_c = static_cast<uint32_t>(sz_md);
                    d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                              HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                    bundles_[MAT_OUT].bind_to_desc(d, step_idx, *backend_, idx.pout);
                    if (two_lvl_64_[MAT_OUT]) d.flags |= HF_FLAG_TWO_LVL_64;
                    ops.push_back(d);
                }
                idx.idx_post1 = ops.size();
                {
                    const size_t sz_x_bf16 = static_cast<size_t>(M) * kDim * sizeof(uint16_t);
                    hf_op_desc_t d{};
                    d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
                    d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
                    d.m = M; d.k = kDim;
                    std::memcpy(&d.param[0], &eps_1e5, 4);
                    d.va_a      = va_out_f32; d.size_a      = static_cast<uint32_t>(sz_md);
                    d.va_b      = va_x;       d.size_b      = static_cast<uint32_t>(sz_x_bf16);
                    d.va_c      = va_x;       d.size_c      = static_cast<uint32_t>(sz_x_bf16);
                    d.va_scale  = va_mod1;    d.size_scale  = sz_mod1;
                    d.flags     = HF_FLAG_A_IS_F32 | HF_FLAG_V6X_X_IS_BF16 |
                                  HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                    ops.push_back(d);
                }
            } else {
                idx.idx_out   = ops.size();
                idx.idx_post1 = idx.idx_out;
                ops.push_back(dit_v6x::build_op91_out_res_fused(
                    bundles_[MAT_OUT], step_idx, *backend_, idx.pout,
                    M, kDim,
                    va_o, static_cast<uint32_t>(slice_f16),
                    va_x, va_x,
                    ws->d_out.dsp_va(), sz_ystg,
                    va_mod1, sz_mod1,
                    eps_1e5, v6_ef, v6_pf, false, false, x_is_bf16));
            }

            const uint64_t va_x_ffn = va_x + static_cast<size_t>(t0_trim) * kDim * 2u;
            idx.idx_op23 = ops.size();
            ops.push_back(dit_v6x::build_op92_ffn_swiglu_fused(
                bundles_[MAT_W1], bundles_[MAT_W3], bundles_[MAT_W2],
                step_idx, *backend_, idx.pw1, idx.pw3, pw2_v6x_eff,
                M_ffn, kDim, kFfnH,
                va_x_ffn, x_is_f16,
                va_mod2, sz_mod1, w1_prefused,
                ws->d_big0.dsp_va(), ws->d_row_meta.dsp_va(), sz_rmeta,
                true, eps_1e5, v6_ef, v6_pf,
                x_is_bf16, va_hot_act, sz_hot_act));

            idx.idx_w2    = ops.size();
            idx.idx_post2 = idx.idx_w2;
            ops.push_back(dit_v6x::build_op93_w2_postnorm_fused(
                bundles_[MAT_W2], step_idx, *backend_, pw2_v6x_eff,
                M_ffn, kDim, kFfnH,
                ws->d_big0.dsp_va(), true,
                ws->d_row_meta.dsp_va(), sz_rmeta,
                va_x_ffn, va_x_ffn,
                ws->d_out.dsp_va(), sz_ystg,
                va_mod3, sz_mod1,
                keep_x_on_dsp, eps_1e5, v6_ef, v6_pf, false, false, x_is_bf16,
                va_hot_act, sz_hot_act, va_w2_hot, sz_w2_hot));

            idx.n_ops = static_cast<uint32_t>(ops.size() - op_start);
            return idx;
        }

        if (use_hyb_qkv) {
            const bool qkv_prefused = (inv_fold_host_ptr(MAT_QKV, step_idx, idx.pqkv) != nullptr);
            idx.used_v6x_megatile     = true;
            idx.used_v6x_prefused_mod = qkv_prefused;
            idx.v6x_ops_count        += 1u;
            idx.idx_qkv  = ops.size();
            idx.idx_rope = idx.idx_qkv;
            ops.push_back(dit_v6x::build_op90_qkv_fused(
                bundles_[MAT_QKV], step_idx, *backend_, idx.pqkv,
                M, kHeads, kHD, kDim,
                va_x, false, x_already_on_dsp,
                va_mod0, sz_mod1, qkv_prefused,
                d_qn_.dsp_va(), static_cast<uint32_t>(d_qn_.size()),
                d_kn_.dsp_va(), static_cast<uint32_t>(d_kn_.size()),
                pe_va, pe_size, pe_updated,
                va_q, va_k, va_v, static_cast<uint32_t>(slice_f16),
                eps_1e5, q_mul, eps_1e6, v6_ef, v6_pf));
            idx.do_prepack_v = false;
        } else {
            if (!idx.do_skip_n1) {
                idx.idx_norm1 = ops.size();
                hf_op_desc_t d{};
                d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
                d.op_id = HF_OP_DIT_RMSNORM_MOD;
                d.m = M; d.k = kDim;
                std::memcpy(&d.param[0], &eps_1e5, 4);
                d.va_a = va_x;               d.size_a = static_cast<uint32_t>(sz_md);
                d.va_b = va_mod0;            d.size_b = sz_mod1;
                d.va_c = ws->d_act.dsp_va(); d.size_c = static_cast<uint32_t>(sz_act);
                d.flags = HF_FLAG_A_IS_F32 | (idx.act_f16 ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                          HF_FLAG_EXT_C_ON_DSP;
                if (x_already_on_dsp) d.flags |= HF_FLAG_EXT_A_ON_DSP;
                ops.push_back(d);
            }

            idx.idx_qkv = ops.size();
            {
                hf_op_desc_t d{};
                d.m = M;
                d.va_a = ws->d_act.dsp_va();  d.size_a = static_cast<uint32_t>(sz_act);
                d.va_c = ws->d_big0.dsp_va(); d.size_c = static_cast<uint32_t>(sz_qkv);
                d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
                          (idx.act_f16 ? 0u : HF_FLAG_A_IS_F32) |
                          (idx.qkv_f16_act ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                          HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                bundles_[MAT_QKV].bind_to_desc(d, step_idx, *backend_, idx.pqkv);
                if (two_lvl_64_[MAT_QKV]) d.flags |= HF_FLAG_TWO_LVL_64;
                ops.push_back(d);
            }

            idx.idx_rope = ops.size();
            const bool legacy_use_v9s = use_v7_lossless && dit_v6x::attn_v9s_should_use(backend_, M, step_idx);
            idx.do_prepack_v = (!legacy_use_v9s) && use_v7_lossless && resolve_prepacked_v(use_prepacked_v) &&
                               ((attn_extra_flags & HF_FLAG_EXT_ATTN_FORCE_V6) == 0u) &&
                               (kHD == 128u) && ((M % 32u) == 0u);
            {
                hf_op_desc_t d{};
                d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
                d.op_id = HF_OP_DIT_QKV_NORM_ROPE_F16;
                d.m = M;
                d.param[0] = kHeads; d.param[1] = kHD;
                std::memcpy(&d.param[2], &q_mul, 4);
                std::memcpy(&d.param[3], &eps_1e6, 4);
                d.va_a     = ws->d_big0.dsp_va(); d.size_a     = static_cast<uint32_t>(sz_qkv);
                d.va_b     = d_qn_.dsp_va();      d.size_b     = static_cast<uint32_t>(d_qn_.size());
                d.va_scale = d_kn_.dsp_va();      d.size_scale = static_cast<uint32_t>(d_kn_.size());
                d.va_fold  = pe_va;               d.size_fold  = pe_size;
                d.va_c     = va_q;                d.size_c     = static_cast<uint32_t>(slice_f16);
                d.va_b2    = va_k;                d.size_b2    = static_cast<uint32_t>(slice_f16);
                d.va_b3    = va_v;                d.size_b3    = static_cast<uint32_t>(slice_f16);
                d.flags    = (idx.qkv_f16_act ? HF_FLAG_A_IS_F16_EXPLICIT : HF_FLAG_A_IS_F32) |
                             HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                             (pe_updated ? 0u : HF_FLAG_B_STATIC) |
                             (idx.do_prepack_v ? HF_FLAG_EXT_ATTN_PREPACKED_V : 0u);
                ops.push_back(d);
            }
        }

        idx.idx_attn = ops.size();
        {
            const bool leg_v9s = use_v7_lossless && (!idx.do_prepack_v) && dit_v6x::attn_v9s_should_use(backend_, M, step_idx);
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = leg_v9s ? HF_OP_ATTN_V9_SPARSE
                              : (use_v7_lossless ? (use_hyb_qkv ? HF_OP_ATTN_V7_LOSSLESS : HF_OP_ATTN_V6_LOSSLESS)
                                                 : HF_OP_ATTN_FP16_EXACT);
            d.m = M; d.n = M;
            d.param[0] = kHeads; d.param[1] = kHD;
            if (leg_v9s) {
                const uint32_t packed_txt = (exact_txt == 0u) ? HF_ATTN_EXACT_TXT_NONE : exact_txt;
                d.param[2] = HF_ATTN_PACK_PARAM2(kHeads, packed_txt);
                d.param[3] = dit_v6x::attn_v9s_param3_for_step(step_idx);
            } else if (use_v7_lossless) {
                const uint32_t packed_txt = (exact_txt == 0u) ? HF_ATTN_EXACT_TXT_NONE : exact_txt;
                d.param[2] = HF_ATTN_PACK_PARAM2(kHeads, packed_txt);
                uint32_t p3 = dit_v6x::attn_v8b_enable_requested()
                    ? (v7_param3 | HF_V8B_F_ENABLE)
                    : (v7_param3 & ~HF_V8B_F_ENABLE);
                if (dit_v6x::op81_thr_12oct_enabled()) p3 |= dit_v6x::kHfOp81Thr12OctBit;
                d.param[3] = p3;
            } else {
                d.param[2] = kHeads;
                std::memcpy(&d.param[3], &attn_sc, 4);
            }
            d.va_a  = va_q; d.size_a  = static_cast<uint32_t>(slice_f16);
            d.va_b  = va_k; d.size_b  = static_cast<uint32_t>(slice_f16);
            d.va_b2 = va_v; d.size_b2 = static_cast<uint32_t>(slice_f16);
            d.va_c  = va_o; d.size_c  = static_cast<uint32_t>(slice_f16);
            d.flags = HF_FLAG_EXT_SKIP_CACHE_IO | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                      (leg_v9s ? HF_FLAG_EXT_ATTN_EXACT_TXT
                               : (use_v7_lossless ? (HF_FLAG_EXT_ATTN_EXACT_TXT | attn_extra_flags |
                                                     (idx.do_prepack_v ? HF_FLAG_EXT_ATTN_PREPACKED_V : 0u))
                                                  : 0u));
            ops.push_back(d);
        }

        const uint64_t va_x_ffn = va_x + static_cast<size_t>(t0_trim) * kDim * sizeof(float);
        if (use_v6x_out_f32) {

            const uint32_t sz_ystg = static_cast<uint32_t>(std::min<size_t>(ws->d_out.size(), dit_v6x::max_y_stage_bytes(M, kDim)));
            idx.used_v6x_megatile = true;
            idx.used_v6x_f32_res  = true;
            idx.v6x_ops_count    += 1u;
            idx.idx_out   = ops.size();
            idx.idx_post1 = idx.idx_out;
            ops.push_back(dit_v6x::build_op91_out_res_fused(
                bundles_[MAT_OUT], step_idx, *backend_, idx.pout,
                M, kDim, va_o, static_cast<uint32_t>(slice_f16),
                va_x, va_x, ws->d_out.dsp_va(), sz_ystg,
                va_mod1, sz_mod1, eps_1e5, v6_ef, v6_pf, false, true));
            if (!use_hyb_ffn) {

                hf_op_desc_t dn2{};
                dn2.magic = HF_ABI_MAGIC; dn2.abi_version = HF_ABI_VERSION;
                dn2.op_id = HF_OP_DIT_RMSNORM_MOD;
                dn2.m = M_ffn; dn2.k = kDim;
                std::memcpy(&dn2.param[0], &eps_1e5, 4);
                dn2.va_a = va_x_ffn;           dn2.size_a = static_cast<uint32_t>(static_cast<size_t>(M_ffn) * kDim * sizeof(float));
                dn2.va_b = va_mod2;            dn2.size_b = sz_mod1;
                dn2.va_c = ws->d_act.dsp_va(); dn2.size_c = static_cast<uint32_t>(sz_act_ffn);
                dn2.flags = HF_FLAG_A_IS_F32 | (idx.act_f16 ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                            HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                ops.push_back(dn2);
            }
        } else {
            idx.idx_out = ops.size();
            {
                hf_op_desc_t d{};
                d.m = M;
                d.va_a = va_o;               d.size_a = static_cast<uint32_t>(slice_f16);
                d.va_c = ws->d_out.dsp_va(); d.size_c = static_cast<uint32_t>(sz_md);
                d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                          HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                bundles_[MAT_OUT].bind_to_desc(d, step_idx, *backend_, idx.pout);
                if (two_lvl_64_[MAT_OUT]) d.flags |= HF_FLAG_TWO_LVL_64;
                if (idx.pout == HF_POLICY_KH32_W8A8X2) d.param[2] = 0u;
                ops.push_back(d);
            }

            idx.idx_post1 = ops.size();
            {
                hf_op_desc_t d{};
                d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
                d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
                d.m = M; d.k = kDim;
                std::memcpy(&d.param[0], &eps_1e5, 4);
                d.va_a      = ws->d_out.dsp_va(); d.size_a      = static_cast<uint32_t>(sz_md);
                d.va_b      = va_x;               d.size_b      = static_cast<uint32_t>(sz_md);
                d.va_c      = va_x;               d.size_c      = static_cast<uint32_t>(sz_md);
                d.va_scale  = va_mod1;            d.size_scale  = sz_mod1;
                d.flags     = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 |
                              HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                if (!use_hyb_ffn) {
                    d.param[1] = t0_trim; d.param[2] = t1_trim;
                    std::memcpy(&d.param[3], &eps_1e5, 4);
                    d.va_scale2 = va_mod2;            d.size_scale2 = sz_mod1;
                    d.va_b3     = ws->d_act.dsp_va(); d.size_b3     = static_cast<uint32_t>(sz_act_ffn);
                    d.flags    |= HF_FLAG_EXT_FUSE_NEXT_NORM | (idx.act_f16 ? HF_FLAG_EXT_C_IS_F16 : 0u);
                }
                ops.push_back(d);
            }
        }

        if (use_hyb_ffn) {
            const bool w1_prefused = (inv_fold_host_ptr(MAT_W1, step_idx, idx.pw1) != nullptr);
            const uint32_t sz_rmeta = static_cast<uint32_t>(static_cast<size_t>(M_ffn) * 2u * sizeof(float));
            const size_t sz_md_ffn  = static_cast<size_t>(M_ffn) * kDim * sizeof(float);
            const size_t sz_mid     = static_cast<size_t>(M_ffn) * kFfnH * 2u;
            idx.used_v6x_megatile     = true;
            idx.used_v6x_prefused_mod = idx.used_v6x_prefused_mod || w1_prefused;
            idx.v6x_ops_count        += 1u;
            idx.w13_fold_shared       = true;

            idx.idx_op23 = ops.size();
            ops.push_back(dit_v6x::build_op92_ffn_swiglu_fused(
                bundles_[MAT_W1], bundles_[MAT_W3], bundles_[MAT_W2],
                step_idx, *backend_, idx.pw1, idx.pw3, pw2_v6x_eff,
                M_ffn, kDim, kFfnH,
                va_x_ffn, false,
                va_mod2, sz_mod1, w1_prefused,
                ws->d_big0.dsp_va(), ws->d_row_meta.dsp_va(), sz_rmeta,
                true, eps_1e5, v6_ef, v6_pf,
                false, va_hot_act, sz_hot_act));

            if (use_v6x_w2_f32) {

                const uint32_t sz_ystg_ffn = static_cast<uint32_t>(
                    std::min<size_t>(ws->d_out.size(), dit_v6x::max_y_stage_bytes(M_ffn, kDim)));
                idx.used_v6x_f32_res = true;
                idx.v6x_ops_count   += 1u;
                idx.idx_w2    = ops.size();
                idx.idx_post2 = idx.idx_w2;
                ops.push_back(dit_v6x::build_op93_w2_postnorm_fused(
                    bundles_[MAT_W2], step_idx, *backend_, pw2_v6x_eff,
                    M_ffn, kDim, kFfnH,
                    ws->d_big0.dsp_va(), true,
                    ws->d_row_meta.dsp_va(), sz_rmeta,
                    va_x_ffn, va_x_ffn,
                    ws->d_out.dsp_va(), sz_ystg_ffn,
                    va_mod3, sz_mod1,
                    keep_x_on_dsp, eps_1e5, v6_ef, v6_pf, false, true, false,
                    va_hot_act, sz_hot_act, va_w2_hot, sz_w2_hot));
            } else {
                idx.idx_w2 = ops.size();
                {
                    hf_op_desc_t d{};
                    d.m = M_ffn;
                    d.va_a = ws->d_big0.dsp_va(); d.size_a = static_cast<uint32_t>(sz_mid);
                    d.va_c = ws->d_out.dsp_va();  d.size_c = static_cast<uint32_t>(sz_md_ffn);
                    d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                              HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_A_IS_BF16_ROT;
                    bundles_[MAT_W2].bind_to_desc(d, step_idx, *backend_, idx.pw2);

                    d.rot_mode  = HF_ROT_NONE;
                    d.va_fold   = 0u;
                    d.size_fold = 0u;
                    d.flags    &= ~HF_FLAG_HAS_FOLD;
                    if (two_lvl_64_[MAT_W2]) d.flags |= HF_FLAG_TWO_LVL_64;
                    hf_desc_set_aux_va1(&d, ws->d_row_meta.dsp_va(), sz_rmeta);
                    stamp_hextriton_w2_hint(d, backend_);
                    attach_sparse_norm_w2_hook(d, ws, backend_);
                    ops.push_back(d);
                }

                idx.idx_post2 = ops.size();
                {
                    hf_op_desc_t d{};
                    d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
                    d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
                    d.m = M_ffn; d.k = kDim;
                    std::memcpy(&d.param[0], &eps_1e5, 4);
                    d.va_a     = ws->d_out.dsp_va(); d.size_a     = static_cast<uint32_t>(sz_md_ffn);
                    d.va_b     = va_x_ffn;           d.size_b     = static_cast<uint32_t>(sz_md_ffn);
                    d.va_c     = va_x_ffn;           d.size_c     = static_cast<uint32_t>(sz_md_ffn);
                    d.va_scale = va_mod3;            d.size_scale = sz_mod1;
                    d.flags    = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 | HF_FLAG_EXT_A_ON_DSP;
                    if (keep_x_on_dsp) d.flags |= HF_FLAG_EXT_C_ON_DSP;
                    if (idx.do_fuse_next_n1) {
                        d.param[1] = 0u; d.param[2] = M;
                        std::memcpy(&d.param[3], &eps_1e5, 4);
                        d.va_scale2 = next_blk_eff_an1_va; d.size_scale2 = sz_mod1;
                        d.va_b3     = ws->d_act.dsp_va();  d.size_b3     = static_cast<uint32_t>(static_cast<size_t>(M) * kDim * act_eb);
                        d.flags    |= HF_FLAG_EXT_FUSE_NEXT_NORM | (idx.act_f16 ? HF_FLAG_EXT_C_IS_F16 : 0u);
                    }
                    ops.push_back(d);
                }
            }
        } else {
            append_ffn_ops(ops, step_idx, ws, M_ffn, ws->d_act.dsp_va(), va_x_ffn,
                           va_mod3, sz_mod1, eps_1e5, idx.pw1, idx.pw3, idx.pw2,
                           idx.can_fuse_op23, idx.mid_used, keep_x_on_dsp,
                           idx.do_fuse_next_n1 ? next_blk_eff_an1_va : 0u, M,
                           idx.idx_op23, idx.idx_w2, idx.idx_post2, idx.w13_fold_shared,
                           0u, idx.act_f16);
        }

        idx.n_ops = static_cast<uint32_t>(ops.size() - op_start);
        return idx;
    }

    static DitBlockV5Stats unpack_block_stats(const BlockOpIndices &idx,
                                              const std::vector<hf_op_stats_t> &per_op,
                                              bool pe_updated, uint32_t n_fastrpc_calls) {
        DitBlockV5Stats st{};
        st.pol_qkv          = hf_policy_name(idx.pqkv);
        st.pol_out          = hf_policy_name(idx.pout);
        st.pol_w1           = hf_policy_name(idx.pw1);
        st.pol_w3           = hf_policy_name(idx.pw3);
        st.pol_w2           = hf_policy_name(idx.pw2);
        st.n_batch_ops      = idx.n_ops;
        st.n_fastrpc_calls  = n_fastrpc_calls;
        st.used_op23_fused  = idx.can_fuse_op23;
        st.used_f16_mid     = idx.mid_is_16b;
        st.f23_mid_used     = idx.mid_used;
        st.used_qkv_f16        = idx.qkv_f16_act;
        st.used_act_f16        = idx.act_f16;
        st.used_v6x_megatile   = idx.used_v6x_megatile;
        st.used_v6x_fp16_x     = idx.used_v6x_fp16_x;
        st.used_v6x_f32_res    = idx.used_v6x_f32_res;
        st.used_v6x_prefused_mod = idx.used_v6x_prefused_mod;
        st.used_proto_b_w2     = idx.used_proto_b_w2;
        st.proto_b_khot        = idx.proto_b_khot;
        st.v6x_ops_count       = idx.v6x_ops_count;
        st.skipped_norm1       = idx.do_skip_n1;
        st.fused_next_norm1    = idx.do_fuse_next_n1;
        st.w13_fold_shared     = idx.w13_fold_shared;
        st.used_prepacked_v    = idx.do_prepack_v;
        st.pe_reloaded         = pe_updated;

        auto us_ms = [&](size_t k) -> double {
            return (k < per_op.size()) ? (static_cast<double>(per_op[k].us_elapsed) / 1000.0) : 0.0;
        };
        st.norm1_dsp_ms    = (idx.idx_norm1 != static_cast<size_t>(-1)) ? us_ms(idx.idx_norm1) : 0.0;
        st.qkv_dsp_ms      = us_ms(idx.idx_qkv);
        st.qkv_rope_dsp_ms = (idx.idx_rope != idx.idx_qkv) ? us_ms(idx.idx_rope) : 0.0;
        st.attn_dsp_ms     = us_ms(idx.idx_attn);
        st.out_dsp_ms      = us_ms(idx.idx_out);
        st.post1_n3_dsp_ms = (idx.idx_post1 != idx.idx_out) ? us_ms(idx.idx_post1) : 0.0;
        if ((idx.used_v6x_megatile || idx.can_fuse_op23) && idx.idx_op23 < per_op.size()) {
            st.ffn_fused_dsp_ms = us_ms(idx.idx_op23);
            st.route_w13        = per_op[idx.idx_op23].route_taken;
            st.op23_pipe_mode   = per_op[idx.idx_op23].extra[2];
            st.op23_vtcm_bytes  = per_op[idx.idx_op23].extra[3];
        } else if (idx.idx_op23 + 2u < per_op.size()) {
            st.ffn_fused_dsp_ms = us_ms(idx.idx_op23) + us_ms(idx.idx_op23 + 1u) + us_ms(idx.idx_op23 + 2u);
            st.route_w13        = per_op[idx.idx_op23].route_taken;
        }
        const bool legacy_pb_w2 = idx.used_proto_b_w2 && (idx.idx_post2 != idx.idx_w2);
        st.w2_dsp_ms       = legacy_pb_w2
            ? (us_ms(idx.idx_w2 - 1u) + us_ms(idx.idx_w2) +
               ((idx.idx_post2 > idx.idx_w2 + 1u) ? us_ms(idx.idx_w2 + 1u) : 0.0))
            : us_ms(idx.idx_w2);
        st.post2_dsp_ms    = (idx.idx_post2 != idx.idx_w2) ? us_ms(idx.idx_post2) : 0.0;
        st.dsp_core_sum_ms = st.norm1_dsp_ms + st.qkv_dsp_ms + st.qkv_rope_dsp_ms + st.attn_dsp_ms +
                             st.out_dsp_ms + st.post1_n3_dsp_ms + st.ffn_fused_dsp_ms + st.w2_dsp_ms + st.post2_dsp_ms;
        if (idx.idx_qkv < per_op.size()) st.route_qkv = per_op[idx.idx_qkv].route_taken;
        if (idx.idx_out < per_op.size()) st.route_out = per_op[idx.idx_out].route_taken;
        if (idx.idx_w2  < per_op.size()) st.route_w2  = per_op[idx.idx_w2].route_taken;
        if (idx.idx_attn < per_op.size()) {
            const auto &sa = per_op[idx.idx_attn];
            st.attn_br         = sa.extra[0];
            st.attn_ns         = sa.extra[1] & 0xFFFFu;
            st.attn_nz_skipped = (sa.extra[1] >> 16) & 0xFFFFu;
            st.attn_redo       = sa.extra[2];
            st.attn_exact_txt  = sa.extra[3];
            st.attn_route      = sa.route_taken;
        }
        if (idx.idx_post2 < per_op.size()) {
            st.dsp_mhz_x10 = per_op[idx.idx_post2].dsp_mhz_x10;
            st.hmx_mhz_x10 = per_op[idx.idx_post2].hmx_mhz_x10;
        }
        return st;
    }

    static bool append_dx_discard_nop(std::vector<hf_op_desc_t> &ops, HfDitWorkspaceV5 *ws,
                                      size_t active_bytes, size_t max_batch_ops,
                                      bool x_is_f16 = false) {
        if (!ws || !ws->d_x.valid()) return false;
        if (ops.size() + 1u > max_batch_ops) return false;
        const size_t sz = (active_bytes > 0u) ? std::min<size_t>(active_bytes, ws->d_x.size()) : ws->d_x.size();
        if (sz == 0u) return true;
        hf_op_desc_t dinv{};
        dinv.magic = HF_ABI_MAGIC; dinv.abi_version = HF_ABI_VERSION;
        dinv.op_id  = HF_OP_NOP;
        dinv.va_a   = ws->d_x.dsp_va();
        dinv.size_a = static_cast<uint32_t>(sz);
        dinv.flags  = (x_is_f16 ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
        ops.push_back(dinv);
        ++ws->counters.inbatch_nop_ops;
        return true;
    }

    static bool append_trim_cleanup_nops(std::vector<hf_op_desc_t> &ops, HfDitWorkspaceV5 *ws,
                                         uint32_t M, uint32_t row_offset,
                                         uint32_t t0_trim, uint32_t t1_trim,
                                         size_t max_batch_ops, bool x_is_f16 = false) {
        const size_t x_eb = x_is_f16 ? 2u : 4u;
        const uint32_t abs_t0 = row_offset + t0_trim;
        const uint32_t abs_t1 = row_offset + t1_trim;
        const uint32_t total_m = row_offset + M;
        const bool need_pfx = (abs_t0 > 0u);
        const bool need_sfx = (abs_t1 < total_m);
        const size_t n_need = (need_pfx ? 1u : 0u) + (need_sfx ? 1u : 0u);
        if (n_need == 0u) return true;
        if (ops.size() + n_need > max_batch_ops) return false;
        if (need_pfx) {
            hf_op_desc_t dinv{};
            dinv.magic = HF_ABI_MAGIC; dinv.abi_version = HF_ABI_VERSION;
            dinv.op_id  = HF_OP_NOP;
            dinv.va_a   = ws->d_x.dsp_va();
            dinv.size_a = static_cast<uint32_t>(static_cast<size_t>(abs_t0) * kDim * x_eb);
            dinv.flags  = (x_is_f16 ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
            ops.push_back(dinv);
            ++ws->counters.inbatch_nop_ops;
        }
        if (need_sfx) {
            hf_op_desc_t dinv{};
            dinv.magic = HF_ABI_MAGIC; dinv.abi_version = HF_ABI_VERSION;
            dinv.op_id  = HF_OP_NOP;
            dinv.va_a   = ws->d_x.dsp_va() + static_cast<size_t>(abs_t1) * kDim * x_eb;
            dinv.size_a = static_cast<uint32_t>(static_cast<size_t>(total_m - abs_t1) * kDim * x_eb);
            dinv.flags  = (x_is_f16 ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
            ops.push_back(dinv);
            ++ws->counters.inbatch_nop_ops;
        }
        return true;
    }

    static bool bridge_dx_format_inplace(HfFastRpcBackend *bk, HfDitWorkspaceV5 *ws,
                                         uint32_t M_rows, bool to_f16,
                                         uint32_t min_mod_blks = HfDitWorkspaceV5::kDefaultModBlocks,
                                         bool reject_if_spike = false,
                                         bool *out_spike_rejected = nullptr,
                                         bool to_bf16 = false) {
        if (out_spike_rejected) *out_spike_rejected = false;
        if (!bk || !ws || !ws->d_x.valid()) return false;
        const bool tgt_f16  = to_f16 && !to_bf16;
        const bool tgt_bf16 = to_bf16;
        const bool tgt_x16  = tgt_f16 || tgt_bf16;
        const bool cur_f16  = ws->d_x_is_f16;
        const bool cur_bf16 = ws->d_x_is_bf16;
        const bool cur_x16  = cur_f16 || cur_bf16;
        if (cur_f16 == tgt_f16 && cur_bf16 == tgt_bf16) return true;
        const size_t n_el = static_cast<size_t>(M_rows) * kDim;
        if (ws->d_x_dirty_on_dsp && bk->mode() == BackendMode::FASTRPC_CDSP) {
            const auto tn0 = std::chrono::steady_clock::now();
            hf_op_desc_t dfl{};
            dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
            dfl.op_id  = HF_OP_NOP;
            dfl.va_c   = ws->d_x.dsp_va();
            dfl.size_c = static_cast<uint32_t>(ws->d_x.size());
            dfl.flags  = (cur_x16 ? 0u : HF_FLAG_C_IS_F32) | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_B_STATIC;
            hf_op_stats_t sfl{};
            bk->exec(dfl, sfl);
            const double nms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
            ws->d_x_dirty_on_dsp = false;
            ws->d_x_dirty_bytes  = 0u;
            ++ws->counters.fastrpc_count;
            ++ws->counters.standalone_nop_fastrpc;
            ws->counters.standalone_nop_ms += nms;
            ws->counters.boundary_ms       += nms;
        }
        const auto ts0 = std::chrono::steady_clock::now();
        ws->d_x.sync_from_device();
        const double s_from = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        ws->counters.add_sync_from_dev(ws->d_x.size(), s_from);

        if (tgt_f16 && !cur_x16 && reject_if_spike &&
            dit_v6x::has_f16_unsafe_spike(static_cast<const float *>(ws->d_x.ptr()), n_el)) {

            ++ws->counters.compact_spike_fallback_calls;
            if (out_spike_rejected) *out_spike_rejected = true;
            ws->d_x_dirty_on_dsp = false;
            ws->d_x_dirty_bytes  = 0u;
            return true;
        }

        ++ws->counters.bridge_dx_calls;
        if (!tgt_x16 && (ws->v6x_compact_alloc || ws->d_x.size() < n_el * sizeof(float))) {
            std::vector<uint16_t> tmp16(n_el);
            std::memcpy(tmp16.data(), ws->d_x.ptr(), n_el * sizeof(uint16_t));
            const uint32_t target_M  = std::max<uint32_t>(ws->cap_M, M_rows);
            const uint32_t target_mb = std::max<uint32_t>(ws->cap_mod_blocks, min_mod_blks);
            if (!ws->ensure(*bk, target_M, kDim, kFfnH, kHD, target_mb)) return false;
            if (cur_bf16) {
                dit_v5_math::parallel_convert_bf16_to_f32_neon(static_cast<float *>(ws->d_x.ptr()), tmp16.data(), n_el);
            } else {
                dit_v5_math::parallel_convert_f16_to_f32_neon(static_cast<float *>(ws->d_x.ptr()), tmp16.data(), n_el);
            }
        } else if (cur_x16 && tgt_x16) {
            std::vector<float> tmp32(n_el);
            if (cur_bf16) {
                dit_v5_math::parallel_convert_bf16_to_f32_neon(tmp32.data(), static_cast<const uint16_t *>(ws->d_x.ptr()), n_el);
            } else {
                dit_v5_math::parallel_convert_f16_to_f32_neon(tmp32.data(), static_cast<const uint16_t *>(ws->d_x.ptr()), n_el);
            }
            if (tgt_bf16) {
                dit_v5_math::parallel_convert_f32_to_bf16_neon(static_cast<uint16_t *>(ws->d_x.ptr()), tmp32.data(), n_el);
            } else {
                dit_v5_math::parallel_convert_f32_to_f16_neon(static_cast<uint16_t *>(ws->d_x.ptr()), tmp32.data(), n_el);
            }
        } else if (tgt_bf16) {
            dit_v6x::convert_f32_to_bf16_inplace(ws->d_x.ptr(), n_el);
        } else if (tgt_f16) {
            dit_v6x::convert_f32_to_f16_inplace(ws->d_x.ptr(), n_el);
        } else if (cur_bf16) {
            dit_v6x::convert_bf16_to_f32_inplace(ws->d_x.ptr(), n_el);
        } else {
            dit_v6x::convert_f16_to_f32_inplace(ws->d_x.ptr(), n_el);
        }

        const auto ts1 = std::chrono::steady_clock::now();
        ws->d_x.sync_to_device();
        const double s_to = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts1).count();
        ws->counters.add_sync_to_dev(ws->d_x.size(), s_to);
        ws->d_x_is_f16  = tgt_f16;
        ws->d_x_is_bf16 = tgt_bf16;
        ws->d_x_dirty_on_dsp = false;
        ws->d_x_dirty_bytes  = 0u;
        return true;
    }

    static bool forward_multi_block_chained_entries(
        const std::vector<ChainedBlockEntry> &entries,
        const std::vector<float> *x_in, uint32_t M_default,
        const float *pe_cs_default, const std::vector<float> *t_emb,
        std::vector<float> *x_out,
        std::vector<DitBlockV5Stats> *stats_vec = nullptr,
        int step_idx = 0, HfDitWorkspaceV5 *ext_ws = nullptr,
        bool x_already_on_dsp = false, bool keep_final_on_dsp = false,
        F23MidMode f23_mid_mode = F23MidMode::AUTO_V5,
        bool use_prepacked_v = false,
        uint32_t attn_extra_flags = 0u, uint32_t v7_param3 = 0u,
        bool use_qkv_f16 = true,
        bool first_skip_norm1_in = false,
        const float *next_after_chain_eff_an1 = nullptr,
        uint32_t *out_fastrpc_calls = nullptr
    ) {
        if (entries.empty() || !entries[0].block || !entries[0].block->backend_) return false;
        HfFastRpcBackend *bk = entries[0].block->backend_;
        const size_t n_blks  = entries.size();
        uint32_t M_max       = M_default;
        size_t n_full_v6x    = 0u;
        std::vector<dit_v6x::BlockV6xRoute> routes(n_blks);
        bool has_nr_segment = false;

        for (size_t i = 0u; i < n_blks; ++i) {
            if (!entries[i].block || entries[i].block->backend_ != bk) return false;
            const uint32_t em = entries[i].M ? entries[i].M : M_default;
            if (em == 0u) return false;
            M_max = std::max<uint32_t>(M_max, em + entries[i].row_offset);
            if (entries[i].row_offset > 0u) has_nr_segment = true;
            routes[i] = entries[i].block->route_for_step(step_idx);
            if (routes[i].full_5op_fp16 || routes[i].full_5op_bf16) ++n_full_v6x;
        }
        if (!x_already_on_dsp && x_in != nullptr && x_in->size() != static_cast<size_t>(M_max) * kDim) return false;

        const auto t_all0 = std::chrono::steady_clock::now();
        HfDitWorkspaceV5 *ws = ext_ws ? ext_ws : &entries[0].block->owned_ws_;
        const uint32_t need_mod_blks = static_cast<uint32_t>(n_blks + (next_after_chain_eff_an1 ? 1u : 0u));

        const dit_v6x::V6xResMode res_mode = dit_v6x::resolve_v6x_res_mode();
        const bool is_compact_mode = (res_mode == dit_v6x::V6xResMode::COMPACT);
        const bool is_bf16_mode    = (res_mode == dit_v6x::V6xResMode::BF16);
        std::vector<bool> want_x16_blk(n_blks, false);
        for (size_t i = 0u; i < n_blks; ++i) {
            want_x16_blk[i] = is_bf16_mode ? routes[i].full_5op_bf16 : routes[i].full_5op_fp16;
        }
        if (is_compact_mode && n_full_v6x > 0u && n_full_v6x < n_blks) {

            size_t p = 0u;
            n_full_v6x = 0u;
            while (p < n_blks) {
                if (!want_x16_blk[p]) { ++p; continue; }
                size_t q = p + 1u;
                while (q < n_blks && want_x16_blk[q]) ++q;
                if ((q - p) < 2u) {
                    for (size_t k = p; k < q; ++k) want_x16_blk[k] = false;
                } else {
                    n_full_v6x += (q - p);
                }
                p = q;
            }
        }
        bool all_v6x_5op = (n_full_v6x == n_blks);

        const bool is_mixed = ((res_mode == dit_v6x::V6xResMode::F16) || is_compact_mode || is_bf16_mode) &&
                              (n_full_v6x > 0u && n_full_v6x < n_blks);

        if (is_compact_mode && all_v6x_5op && !x_already_on_dsp && x_in != nullptr &&
            dit_v6x::has_f16_unsafe_spike(x_in->data(), x_in->size())) {
            all_v6x_5op = false;
            ++ws->counters.compact_spike_fallback_calls;
        }

        bool bridged_compact_to_f32 = false;
        if (all_v6x_5op && !x_already_on_dsp && x_in != nullptr) {
            if (!ws->ensure_v6x_compact(*bk, M_max, kDim, kFfnH, kHD, need_mod_blks, is_bf16_mode)) return false;
        } else if (x_already_on_dsp || x_in == nullptr) {
            if (all_v6x_5op && ws->v6x_compact_alloc) {
                if (!ws->ensure_v6x_compact(*bk, M_max, kDim, kFfnH, kHD, need_mod_blks, is_bf16_mode)) return false;
            } else {
                if (ws->v6x_compact_alloc && ws->d_x_is_x16() && ws->d_x.valid()) {
                    if (!bridge_dx_format_inplace(bk, ws, M_max, false, need_mod_blks)) return false;
                    bridged_compact_to_f32 = true;
                }
                if (!ws->ensure(*bk, M_max, kDim, kFfnH, kHD, need_mod_blks)) return false;
            }
        } else {
            if (!ws->ensure(*bk, M_max, kDim, kFfnH, kHD, need_mod_blks)) return false;
        }
        if (bridged_compact_to_f32) {
            x_already_on_dsp   = false;
            first_skip_norm1_in = false;
        }

        if (is_mixed) {
            if (stats_vec) stats_vec->clear();
            uint32_t total_rpc = 0u;
            size_t pos = 0u;
            bool cur_on_dsp = x_already_on_dsp;
            bool cur_skip_n1 = first_skip_norm1_in;
            while (pos < n_blks) {
                const bool run_v6x  = want_x16_blk[pos];
                const bool want_f16 = run_v6x && (!is_bf16_mode);
                const bool want_bf16 = run_v6x && is_bf16_mode;
                size_t end = pos + 1u;
                while (end < n_blks && want_x16_blk[end] == run_v6x) ++end;
                const bool is_first_run = (pos == 0u);
                const bool is_last_run  = (end == n_blks);
                std::vector<ChainedBlockEntry> sub(entries.begin() + static_cast<std::ptrdiff_t>(pos),
                                                   entries.begin() + static_cast<std::ptrdiff_t>(end));
                if (!is_first_run &&
                    (ws->d_x_is_f16 != want_f16 || ws->d_x_is_bf16 != want_bf16) &&
                    !(is_compact_mode && want_f16)) {
                    if (!bridge_dx_format_inplace(bk, ws, M_max, want_f16, need_mod_blks, false, nullptr, want_bf16)) {
                        return false;
                    }
                    cur_on_dsp  = false;
                    cur_skip_n1 = false;
                }
                std::vector<DitBlockV5Stats> sub_st;
                uint32_t sub_rpc = 0u;
                const bool sub_keep = is_last_run ? keep_final_on_dsp : false;
                if (!forward_multi_block_chained_entries(
                        sub, is_first_run ? x_in : nullptr, M_default, pe_cs_default, t_emb,
                        is_last_run ? x_out : nullptr, stats_vec ? &sub_st : nullptr,
                        step_idx, ws, cur_on_dsp, sub_keep, f23_mid_mode,
                        use_prepacked_v, attn_extra_flags, v7_param3, use_qkv_f16,
                        cur_skip_n1, is_last_run ? next_after_chain_eff_an1 : nullptr, &sub_rpc)) {
                    return false;
                }
                total_rpc += sub_rpc;
                if (stats_vec) {
                    for (auto &s : sub_st) stats_vec->push_back(std::move(s));
                }
                cur_on_dsp  = sub_keep;
                cur_skip_n1 = false;
                pos = end;
            }
            if (out_fastrpc_calls) *out_fastrpc_calls = total_rpc;
            return true;
        }

        bool run_bf16_x = all_v6x_5op && is_bf16_mode;
        bool run_f16_x  = all_v6x_5op && (!is_bf16_mode);

        bool eff_x_on_dsp = x_already_on_dsp;
        bool eff_skip_n1  = first_skip_norm1_in;
        if ((x_already_on_dsp || x_in == nullptr) &&
            (ws->d_x_is_f16 != run_f16_x || ws->d_x_is_bf16 != run_bf16_x)) {
            bool spike_rejected = false;
            if (!bridge_dx_format_inplace(bk, ws, M_max, run_f16_x, need_mod_blks,
                                          is_compact_mode && run_f16_x, &spike_rejected, run_bf16_x)) {
                return false;
            }
            if (spike_rejected) {
                run_f16_x = false;
            }
            eff_x_on_dsp = false;
            eff_skip_n1  = false;
        }
        const bool run_x16 = run_f16_x || run_bf16_x;

        std::vector<uint64_t> entry_pe_va(n_blks, 0u);
        std::vector<uint32_t> entry_pe_sz(n_blks, 0u);
        std::vector<bool>     entry_pe_upd(n_blks, false);
        struct UploadedPeRec {
            const float *ptr;
            uint32_t     M;
            uint64_t     va;
            uint32_t     sz;
            bool         upd;
        };
        std::vector<UploadedPeRec> pe_recs;
        pe_recs.reserve(2u);
        for (size_t i = 0u; i < n_blks; ++i) {
            const float   *pe_p = entries[i].pe_cs ? entries[i].pe_cs : pe_cs_default;
            const uint32_t em   = entries[i].M ? entries[i].M : M_default;
            bool found = false;
            for (const auto &rec : pe_recs) {
                if (rec.ptr == pe_p && rec.M == em) {
                    entry_pe_va[i]  = rec.va;
                    entry_pe_sz[i]  = rec.sz;
                    entry_pe_upd[i] = false;
                    found = true;
                    break;
                }
            }
            if (!found) {
                const uint64_t avoid_va = pe_recs.empty() ? 0u : pe_recs[0].va;
                uint64_t va = 0u;
                uint32_t sz = 0u;
                bool upd = false;
                if (!ws->ensure_pe_uploaded(pe_p, em, kHD, &va, &sz, &upd, avoid_va)) return false;
                pe_recs.push_back(UploadedPeRec{pe_p, em, va, sz, upd});
                entry_pe_va[i]  = va;
                entry_pe_sz[i]  = sz;
                entry_pe_upd[i] = upd;
            }
        }

        uint64_t call_sync_bytes  = 0u;
        double   call_sync_in_ms  = 0.0;
        double   call_sync_out_ms = 0.0;
        double   call_nop_ms      = 0.0;
        uint32_t call_nop_rpcs    = 0u;

        double adaln_ms = 0.0;
        {
            const auto t0 = std::chrono::steady_clock::now();
            bool all_precomp = true;
            bool mod_changed = false;
            for (size_t i = 0u; i < n_blks; ++i) {
                entries[i].block->upload_block_mod_for_route(
                    ws, static_cast<uint32_t>(i), entries[i].precomp_mod, t_emb,
                    step_idx, routes[i], mod_changed, all_precomp, run_f16_x, run_bf16_x);
            }
            size_t active_mod_bytes = n_blks * 4u * kDim * sizeof(float);
            if (next_after_chain_eff_an1) {
                if (ws->upload_mod_slice_checked(static_cast<uint32_t>(n_blks), next_after_chain_eff_an1, kDim, kDim)) {
                    mod_changed = true;
                }
                active_mod_bytes = (n_blks * 4u + 1u) * kDim * sizeof(float);
            }
            if (mod_changed || !all_precomp) {
                const auto ts0 = std::chrono::steady_clock::now();
                ws->d_mod.sync_to_device();
                const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                ws->counters.add_sync_to_dev(ws->d_mod.size(), sms);
                call_sync_in_ms += sms;
                call_sync_bytes += static_cast<uint64_t>(ws->d_mod.size());
                if (all_precomp) ws->mark_mod_synced(active_mod_bytes);
                else             ws->invalidate_mod_cache();
            } else {
                ++ws->counters.d_mod_sync_skipped;
            }
            adaln_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const double adaln_pure = std::max(0.0, adaln_ms - call_sync_in_ms);
            ws->counters.adaln_ms    += adaln_pure;
            ws->counters.boundary_ms += adaln_pure;
        }

        double copy_in_ms = 0.0;
        if (!eff_x_on_dsp && x_in != nullptr) {
            const auto t0 = std::chrono::steady_clock::now();
            if (ws->d_x_dirty_on_dsp && bk->mode() == BackendMode::FASTRPC_CDSP) {
                const auto tn0 = std::chrono::steady_clock::now();
                hf_op_desc_t dfl{};
                dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
                dfl.op_id = HF_OP_NOP;
                dfl.va_a = ws->d_x.dsp_va();
                const size_t inv_sz = (ws->d_x_dirty_bytes > 0u)
                    ? std::min<size_t>(ws->d_x_dirty_bytes, ws->d_x.size()) : ws->d_x.size();
                dfl.size_a = static_cast<uint32_t>(inv_sz);
                dfl.flags = (ws->d_x_is_x16() ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
                hf_op_stats_t sfl{};
                bk->exec(dfl, sfl);
                const double nms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
                ws->d_x_dirty_on_dsp = false;
                ws->d_x_dirty_bytes  = 0u;
                ++ws->counters.fastrpc_count;
                ++ws->counters.standalone_nop_fastrpc;
                ws->counters.standalone_nop_ms += nms;
                ws->counters.boundary_ms       += nms;
                call_nop_ms += nms;
                ++call_nop_rpcs;
            }
            const auto tc0 = std::chrono::steady_clock::now();
            const size_t n_el = static_cast<size_t>(M_max) * kDim;
            if (run_bf16_x) {
                dit_v5_math::parallel_convert_f32_to_bf16_neon(static_cast<uint16_t *>(ws->d_x.ptr()), x_in->data(), n_el);
                ws->d_x_is_f16  = false;
                ws->d_x_is_bf16 = true;
            } else if (run_f16_x) {
                dit_v5_math::parallel_convert_f32_to_f16_neon(static_cast<uint16_t *>(ws->d_x.ptr()), x_in->data(), n_el);
                ws->d_x_is_f16  = true;
                ws->d_x_is_bf16 = false;
            } else {
                dit_v5_math::parallel_stream_copy_f32_neon(static_cast<float *>(ws->d_x.ptr()), x_in->data(), n_el);
                ws->d_x_is_f16  = false;
                ws->d_x_is_bf16 = false;
            }
            const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            const auto ts0 = std::chrono::steady_clock::now();
            ws->d_x.sync_to_device();
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ws->d_x_needs_host_sync = false;
            ws->d_x_l2_clean_from_strip0 = false;
            ws->counters.copy_in_ms  += cm_ms;
            ws->counters.boundary_ms += cm_ms;
            ws->counters.add_sync_to_dev(ws->d_x.size(), sms);
            call_sync_in_ms += sms;
            call_sync_bytes += static_cast<uint64_t>(ws->d_x.size());
            copy_in_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        std::vector<hf_op_desc_t> ops;
        ops.reserve(n_blks * (run_x16 ? 6u : 9u) + 4u);
        std::vector<BlockOpIndices> b_idx(n_blks);
        bool prev_fused = eff_skip_n1;

        for (size_t i = 0u; i < n_blks; ++i) {
            const bool is_first = (i == 0u);
            const bool is_last  = (i + 1u == n_blks);
            const uint32_t em   = entries[i].M ? entries[i].M : M_default;
            const uint32_t roff = entries[i].row_offset;
            const uint32_t t0   = entries[i].trim_start;
            const uint32_t t1   = entries[i].trim_end;
            const bool cur_keep = is_last ? keep_final_on_dsp : true;

            uint64_t next_an1_va = 0u;
            if (!run_x16) {
                if (!is_last) {
                    const uint32_t nxt_m    = entries[i + 1u].M ? entries[i + 1u].M : M_default;
                    const uint32_t nxt_roff = entries[i + 1u].row_offset;
                    if (nxt_m == em && nxt_roff == roff && !routes[i + 1u].v6x_qkv_f32) {
                        next_an1_va = ws->mod_slot_va(static_cast<uint32_t>(i + 1u), 0u, kDim);
                    }
                } else if (next_after_chain_eff_an1 && keep_final_on_dsp && roff == 0u) {
                    next_an1_va = ws->mod_slot_va(static_cast<uint32_t>(n_blks), 0u, kDim);
                }
            }
            if (!is_first) {
                const uint32_t prev_m    = entries[i - 1u].M ? entries[i - 1u].M : M_default;
                const uint32_t prev_roff = entries[i - 1u].row_offset;
                if (prev_m != em || prev_roff != roff) prev_fused = false;
            }

            b_idx[i] = entries[i].block->append_block_ops(
                ops, ws, em, entry_pe_va[i], entry_pe_sz[i], entry_pe_upd[i],
                step_idx, static_cast<uint32_t>(i), t0, t1,
                is_first ? eff_x_on_dsp : true, cur_keep,
                f23_mid_mode, entries[i].exact_txt, use_prepacked_v, attn_extra_flags, v7_param3,
                use_qkv_f16, prev_fused, next_an1_va, roff, entries[i].inv_prefix_rows,
                run_f16_x, run_bf16_x);
            prev_fused = b_idx[i].do_fuse_next_n1;
        }

        const size_t eff_chunk = bk->effective_max_batch_ops();
        const uint32_t last_M  = entries.back().M ? entries.back().M : M_default;
        const uint32_t last_ro = entries.back().row_offset;
        const uint32_t last_ts = entries.back().trim_start;
        const uint32_t last_te = entries.back().trim_end;
        const bool chain_has_trim = (last_te > last_ts && last_te <= last_M &&
                                     (last_ts > 0u || last_te < last_M));
        bool trim_dirty_cleared_inbatch = false;
        if (!keep_final_on_dsp && (chain_has_trim || last_ro > 0u)) {
            const uint32_t eff_ts = chain_has_trim ? last_ts : 0u;
            const uint32_t eff_te = chain_has_trim ? last_te : last_M;
            trim_dirty_cleared_inbatch = append_trim_cleanup_nops(
                ops, ws, last_M, last_ro, eff_ts, eff_te, eff_chunk, run_x16);
        }

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const auto tb0 = std::chrono::steady_clock::now();
        const int rc = bk->exec_batch_detailed(ops, per_op, &agg);
        const double batch_wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tb0).count();
        const uint32_t n_rpc = static_cast<uint32_t>((ops.size() + eff_chunk - 1u) / eff_chunk);
        if (out_fastrpc_calls) *out_fastrpc_calls = n_rpc;
        if (rc != 0 || agg.rc != 0) {
            std::fprintf(stderr, "[HF-DIT-V6-CHAIN] Chained batch failed blks=%zu ops=%zu step=%d rc=%d agg.rc=%d fail_op=%u id=%u\n",
                         n_blks, ops.size(), step_idx, rc, agg.rc, agg.extra[0], agg.extra[1]);
            return false;
        }
        ws->counters.fastrpc_count   += n_rpc;
        ws->counters.blocks_executed += n_blks;
        ws->counters.ops_dispatched  += ops.size();
        ws->counters.fastrpc_wall_ms += batch_wall_ms;
        ws->counters.dsp_core_ms     += static_cast<double>(agg.us_elapsed) / 1000.0;
        if (has_nr_segment) ++ws->counters.nr_chained_frames;
        for (size_t i = 0u; i < n_blks; ++i) {
            if (b_idx[i].used_proto_b_w2) ++ws->counters.proto_b_blocks_executed;
            if (b_idx[i].used_v6x_megatile) {
                ++ws->counters.v6x_blocks_executed;
                ws->counters.v6x_ops_dispatched += b_idx[i].v6x_ops_count;
                if (b_idx[i].used_v6x_f32_res) ws->counters.v6x_f32_res_ops += b_idx[i].v6x_ops_count;
                if (b_idx[i].used_v6x_fp16_x)  ++ws->counters.compact_x16_blocks_executed;
            } else {
                ++ws->counters.v55_fallback_blocks;
            }
        }

        ws->d_x_dirty_on_dsp = keep_final_on_dsp || ((chain_has_trim || last_ro > 0u) && !trim_dirty_cleared_inbatch);
        ws->d_x_dirty_bytes  = ws->d_x_dirty_on_dsp
            ? static_cast<size_t>(M_max) * kDim * (run_x16 ? 2u : 4u)
            : 0u;
        ws->d_x_is_f16       = run_f16_x;
        ws->d_x_is_bf16      = run_bf16_x;

        double copy_out_ms = 0.0;
        uint32_t t0_trim = 0u, M_out = last_M;
        if (chain_has_trim) {
            t0_trim = last_ts;
            M_out   = last_te - last_ts;
        }
        if (!keep_final_on_dsp && x_out) {
            const auto t0 = std::chrono::steady_clock::now();
            ws->d_x.sync_from_device();
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const size_t out_el = static_cast<size_t>(M_out) * kDim;
            if (x_out->size() != out_el) x_out->resize(out_el);
            const auto tc0 = std::chrono::steady_clock::now();
            const size_t row_off_el = static_cast<size_t>(last_ro + t0_trim) * kDim;
            if (run_bf16_x) {
                const uint16_t *src16 = static_cast<const uint16_t *>(ws->d_x.ptr()) + row_off_el;
                dit_v5_math::parallel_convert_bf16_to_f32_neon(x_out->data(), src16, out_el);
            } else if (run_f16_x) {
                const uint16_t *src16 = static_cast<const uint16_t *>(ws->d_x.ptr()) + row_off_el;
                dit_v5_math::parallel_convert_f16_to_f32_neon(x_out->data(), src16, out_el);
            } else {
                const float *src = static_cast<const float *>(ws->d_x.ptr()) + row_off_el;
                dit_v5_math::parallel_stream_copy_f32_neon(x_out->data(), src, out_el);
            }
            const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            ws->counters.add_sync_from_dev(ws->d_x.size(), sms);
            ws->counters.copy_out_ms += cm_ms;
            ws->counters.boundary_ms += cm_ms;
            call_sync_out_ms += sms;
            call_sync_bytes  += static_cast<uint64_t>(ws->d_x.size());
            copy_out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        const double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_all0).count();
        if (substage_log_enabled()) {
            std::fprintf(stderr, "[V6P1-CHAIN] mode=%s blks=%zu M=%u step=%d rpc=%u nop=%u ops=%zu total=%.2fms dsp=%.2fms rpc_w=%.2fms sync_in=%.2fms sync_out=%.2fms cin=%.2fms cout=%.2fms sync_mb=%.2f\n",
                         run_bf16_x ? "V6X_5OP_BF16" : (run_f16_x ? "V6X_5OP_F16" : (bk->supports_v6x_f32_residual() ? "V6P1_F32_M2" : "V6P1_F32_M1")),
                         n_blks, M_max, step_idx, n_rpc, call_nop_rpcs, ops.size(),
                         total_ms, static_cast<double>(agg.us_elapsed) / 1000.0, batch_wall_ms,
                         call_sync_in_ms, call_sync_out_ms, copy_in_ms, copy_out_ms,
                         static_cast<double>(call_sync_bytes) / 1048576.0);
        }
        if (stats_vec) {
            stats_vec->resize(n_blks);
            const double call_bnd_ms = adaln_ms + copy_in_ms + copy_out_ms;
            for (size_t i = 0u; i < n_blks; ++i) {
                DitBlockV5Stats st = unpack_block_stats(b_idx[i], per_op, entry_pe_upd[i],
                                                        (i == 0u) ? n_rpc : 0u);
                if (i == 0u) {
                    st.adaln_host_ms       = adaln_ms;
                    st.copy_in_ms          = copy_in_ms;
                    st.batch_wall_ms       = batch_wall_ms;
                    st.total_ms            = total_ms;
                    st.dma_sync_in_ms      = call_sync_in_ms;
                    st.dma_sync_out_ms     = call_sync_out_ms;
                    st.boundary_ms         = call_bnd_ms;
                    st.dma_sync_bytes      = call_sync_bytes;
                    st.standalone_nop_rpcs = call_nop_rpcs;
                }
                if (i + 1u == n_blks) {
                    st.copy_out_ms = copy_out_ms;
                }
                (*stats_vec)[i] = std::move(st);
            }
        }
        (void)call_nop_ms;
        return true;
    }

    static bool forward_multi_block_chained(
        const std::vector<HfDitBlockRunnerV5 *> &blocks,
        const std::vector<float> *x_in, uint32_t M,
        const float *pe_cs, const std::vector<float> *t_emb,
        std::vector<float> *x_out,
        std::vector<DitBlockV5Stats> *stats_vec = nullptr,
        int step_idx = 0, HfDitWorkspaceV5 *ext_ws = nullptr,
        uint32_t last_trim_start = 0u, uint32_t last_trim_end = 0u,
        bool x_already_on_dsp = false, bool keep_final_on_dsp = false,
        F23MidMode f23_mid_mode = F23MidMode::AUTO_V5,
        uint32_t exact_txt = 32u, bool use_prepacked_v = false,
        uint32_t attn_extra_flags = 0u, uint32_t v7_param3 = 0u,
        bool use_qkv_f16 = true,
        const float * const *precomp_mods = nullptr,
        bool first_skip_norm1_in = false,
        const float *next_after_chain_eff_an1 = nullptr,
        uint32_t *out_fastrpc_calls = nullptr
    ) {
        if (blocks.empty()) return false;
        std::vector<ChainedBlockEntry> entries(blocks.size());
        for (size_t i = 0u; i < blocks.size(); ++i) {
            const bool is_last = (i + 1u == blocks.size());
            entries[i].block           = blocks[i];
            entries[i].precomp_mod     = (precomp_mods != nullptr) ? precomp_mods[i] : nullptr;
            entries[i].pe_cs           = pe_cs;
            entries[i].M               = M;
            entries[i].row_offset      = 0u;
            entries[i].exact_txt       = exact_txt;
            entries[i].inv_prefix_rows = 0u;
            entries[i].trim_start      = is_last ? last_trim_start : 0u;
            entries[i].trim_end        = is_last ? last_trim_end   : 0u;
        }
        return forward_multi_block_chained_entries(
            entries, x_in, M, pe_cs, t_emb, x_out, stats_vec, step_idx, ext_ws,
            x_already_on_dsp, keep_final_on_dsp, f23_mid_mode,
            use_prepacked_v, attn_extra_flags, v7_param3, use_qkv_f16,
            first_skip_norm1_in, next_after_chain_eff_an1, out_fastrpc_calls);
    }

    static bool forward_chain(const std::vector<HfDitBlockRunnerV5 *> &blocks,
                              const std::vector<float> *x_in, uint32_t M,
                              const float *pe_cs, const std::vector<float> *t_emb,
                              std::vector<float> *x_out,
                              std::vector<DitBlockV5Stats> *stats_vec,
                              int step_idx, HfDitWorkspaceV5 *ws,
                              uint32_t last_trim_start = 0u, uint32_t last_trim_end = 0u,
                              bool x_already_on_dsp = false, bool keep_final_on_dsp = false,
                              F23MidMode f23_mid_mode = F23MidMode::AUTO_V5,
                              uint32_t exact_txt = 32u, bool use_prepacked_v = false,
                              uint32_t attn_extra_flags = 0u, uint32_t v7_param3 = 0u,
                              bool use_qkv_f16 = true,
                              const float * const *precomp_mods = nullptr) {
        return forward_multi_block_chained(
            blocks, x_in, M, pe_cs, t_emb, x_out, stats_vec, step_idx, ws,
            last_trim_start, last_trim_end, x_already_on_dsp, keep_final_on_dsp,
            f23_mid_mode, exact_txt, use_prepacked_v, attn_extra_flags, v7_param3,
            use_qkv_f16, precomp_mods, false, nullptr, nullptr);
    }

    bool forward_ext(const std::vector<float> *x_in, uint32_t M,
                     const float *pe_cs, const std::vector<float> *t_emb,
                     std::vector<float> *x_out, DitBlockV5Stats *stats_out = nullptr,
                     int step_idx = 0, HfDitWorkspaceV5 *ext_ws = nullptr,
                     uint32_t trim_start = 0u, uint32_t trim_end = 0u,
                     bool x_already_on_dsp = false, bool keep_x_on_dsp = false,
                     bool use_f16_mid = false, uint32_t exact_txt = 32u,
                     bool use_prepacked_v = false, uint32_t attn_extra_flags = 0u,
                     uint32_t v7_param3 = 0u,
                     const float *precomp_mod = nullptr,
                     uint32_t row_offset = 0u,
                     uint32_t inv_prefix_rows = 0u,
                     F23MidMode f23_mid_mode = F23MidMode::AUTO_V5,
                     bool use_qkv_f16 = true,
                     bool skip_norm1_in = false,
                     const HfDitBlockRunnerV5 *next_blk_fuse_norm1 = nullptr) {
        if (!backend_) return false;

        if (!x_already_on_dsp && x_in != nullptr && x_in->size() != static_cast<size_t>(M) * kDim) return false;

        const auto t_all0 = std::chrono::steady_clock::now();
        HfDitWorkspaceV5 *ws = ext_ws ? ext_ws : &owned_ws_;
        const dit_v6x::BlockV6xRoute v6r = route_for_step(step_idx);
        const bool is_compact_mode = (dit_v6x::resolve_v6x_res_mode() == dit_v6x::V6xResMode::COMPACT);
        bool run_bf16_x = v6r.full_5op_bf16 && (row_offset == 0u || ws->d_x_is_bf16);
        bool run_f16_x  = (!run_bf16_x) && v6r.full_5op_fp16 && (row_offset == 0u || ws->d_x_is_f16);
        if (is_compact_mode && run_f16_x && !x_already_on_dsp && x_in != nullptr &&
            dit_v6x::has_f16_unsafe_spike(x_in->data(), x_in->size())) {
            run_f16_x = false;
            ++ws->counters.compact_spike_fallback_calls;
        }
        bool run_x16 = run_f16_x || run_bf16_x;
        if (run_x16 && !x_already_on_dsp && x_in != nullptr && row_offset == 0u) {
            if (!ws->ensure_v6x_compact(*backend_, M + row_offset, kDim, kFfnH, kHD,
                                        HfDitWorkspaceV5::kDefaultModBlocks, run_bf16_x)) return false;
        } else if (run_x16 && ws->v6x_compact_alloc) {
            if (!ws->ensure_v6x_compact(*backend_, M + row_offset, kDim, kFfnH, kHD,
                                        HfDitWorkspaceV5::kDefaultModBlocks, run_bf16_x)) return false;
        } else {
            if ((x_already_on_dsp || x_in == nullptr) && ws->v6x_compact_alloc && ws->d_x_is_x16() && ws->d_x.valid()) {
                if (!bridge_dx_format_inplace(backend_, ws, M + row_offset, false)) return false;
                x_already_on_dsp = false;
                skip_norm1_in    = false;
            }
            if (!ws->ensure(*backend_, M + row_offset, kDim, kFfnH, kHD)) return false;
        }
        if ((x_already_on_dsp || x_in == nullptr) &&
            (ws->d_x_is_f16 != run_f16_x || ws->d_x_is_bf16 != run_bf16_x)) {
            bool spike_rejected = false;
            if (!bridge_dx_format_inplace(backend_, ws, M + row_offset, run_f16_x,
                                          HfDitWorkspaceV5::kDefaultModBlocks,
                                          is_compact_mode && run_f16_x, &spike_rejected, run_bf16_x)) {
                return false;
            }
            if (spike_rejected) run_f16_x = false;
            run_x16          = run_f16_x || run_bf16_x;
            x_already_on_dsp = false;
            skip_norm1_in    = false;
        }
        uint64_t pe_va = 0u;
        uint32_t pe_size = 0u;
        bool pe_updated = false;
        if (!ws->ensure_pe_uploaded(pe_cs, M, kHD, &pe_va, &pe_size, &pe_updated)) return false;

        uint64_t call_sync_bytes = 0u;
        double   call_sync_in_ms = 0.0;
        double   call_sync_out_ms = 0.0;
        uint32_t call_nop_rpcs   = 0u;

        const F23MidMode eff_mid = use_f16_mid ? F23MidMode::FP16_RAW : f23_mid_mode;
        double adaln_ms = 0.0;
        {
            const auto t0 = std::chrono::steady_clock::now();
            const bool next_uses_op90 = next_blk_fuse_norm1 &&
                                        next_blk_fuse_norm1->route_for_step(step_idx).v6x_qkv_f32;
            const bool need_next = (!run_x16 && next_blk_fuse_norm1 && !next_uses_op90 && keep_x_on_dsp && row_offset == 0u);
            bool mod_changed = false;
            bool all_precomp = (precomp_mod != nullptr) && (!need_next);
            upload_block_mod_for_route(ws, 0u, precomp_mod, t_emb, step_idx, v6r, mod_changed, all_precomp, run_f16_x, run_bf16_x);
            if (need_next) {
                mod_changed = true;
                next_blk_fuse_norm1->compute_eff_an1(t_emb, ws->mod_slot_ptr(1u, 0u, kDim));
            }
            if (mod_changed || !all_precomp) {
                const auto ts0 = std::chrono::steady_clock::now();
                ws->d_mod.sync_to_device();
                const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                ws->counters.add_sync_to_dev(ws->d_mod.size(), sms);
                call_sync_in_ms += sms;
                call_sync_bytes += static_cast<uint64_t>(ws->d_mod.size());
                if (all_precomp) ws->mark_mod_synced(4u * kDim * sizeof(float));
                else             ws->invalidate_mod_cache();
            } else {
                ++ws->counters.d_mod_sync_skipped;
            }
            adaln_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const double adaln_pure = std::max(0.0, adaln_ms - call_sync_in_ms);
            ws->counters.adaln_ms    += adaln_pure;
            ws->counters.boundary_ms += adaln_pure;
        }

        double copy_in_ms = 0.0;
        const size_t x_eb = run_x16 ? 2u : 4u;
        const size_t x_off_b = static_cast<size_t>(row_offset) * kDim * x_eb;
        if (!x_already_on_dsp && x_in != nullptr) {
            const auto t0 = std::chrono::steady_clock::now();
            if (ws->d_x_dirty_on_dsp && backend_->mode() == BackendMode::FASTRPC_CDSP) {
                const auto tn0 = std::chrono::steady_clock::now();
                hf_op_desc_t dfl{};
                dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
                dfl.op_id = HF_OP_NOP;

                if (row_offset == 0u && M >= ws->cap_M) {
                    dfl.va_a = ws->d_x.dsp_va();
                    dfl.size_a = static_cast<uint32_t>(ws->d_x.size());
                    dfl.flags = (ws->d_x_is_x16() ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
                } else {
                    dfl.va_c = ws->d_x.dsp_va();
                    dfl.size_c = static_cast<uint32_t>(ws->d_x.size());
                    dfl.flags = (ws->d_x_is_x16() ? 0u : HF_FLAG_C_IS_F32) | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_B_STATIC;
                }
                hf_op_stats_t sfl{};
                backend_->exec(dfl, sfl);
                const double nms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
                ws->d_x_dirty_on_dsp = false;
                ++ws->counters.fastrpc_count;
                ++ws->counters.standalone_nop_fastrpc;
                ws->counters.standalone_nop_ms += nms;
                ws->counters.boundary_ms       += nms;
                ++call_nop_rpcs;
            }
            const auto tc0 = std::chrono::steady_clock::now();
            if (run_bf16_x) {
                dit_v5_math::parallel_convert_f32_to_bf16_neon(
                    reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(ws->d_x.ptr()) + x_off_b),
                    x_in->data(), static_cast<size_t>(M) * kDim);
                ws->d_x_is_f16  = false;
                ws->d_x_is_bf16 = true;
            } else if (run_f16_x) {
                dit_v5_math::parallel_convert_f32_to_f16_neon(
                    reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(ws->d_x.ptr()) + x_off_b),
                    x_in->data(), static_cast<size_t>(M) * kDim);
                ws->d_x_is_f16  = true;
                ws->d_x_is_bf16 = false;
            } else {
                dit_v5_math::parallel_stream_copy_f32_neon(
                    reinterpret_cast<float *>(static_cast<uint8_t *>(ws->d_x.ptr()) + x_off_b),
                    x_in->data(), static_cast<size_t>(M) * kDim);
                ws->d_x_is_f16  = false;
                ws->d_x_is_bf16 = false;
            }
            const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            const auto ts0 = std::chrono::steady_clock::now();
            ws->d_x.sync_to_device();
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ws->d_x_needs_host_sync = false;
            ws->d_x_l2_clean_from_strip0 = false;
            ws->counters.copy_in_ms  += cm_ms;
            ws->counters.boundary_ms += cm_ms;
            ws->counters.add_sync_to_dev(ws->d_x.size(), sms);
            call_sync_in_ms += sms;
            call_sync_bytes += static_cast<uint64_t>(ws->d_x.size());
            copy_in_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        std::vector<hf_op_desc_t> ops;
        ops.reserve(14u);
        const bool next_uses_op90 = next_blk_fuse_norm1 &&
                                    next_blk_fuse_norm1->route_for_step(step_idx).v6x_qkv_f32;
        const uint64_t next_va = (!run_x16 && next_blk_fuse_norm1 && !next_uses_op90 && keep_x_on_dsp && row_offset == 0u)
                                     ? ws->mod_slot_va(1u, 0u, kDim)
                                     : 0u;
        const BlockOpIndices idx = append_block_ops(
            ops, ws, M, pe_va, pe_size, pe_updated, step_idx, 0u,
            trim_start, trim_end, x_already_on_dsp, keep_x_on_dsp,
            eff_mid, exact_txt, use_prepacked_v, attn_extra_flags, v7_param3,
            use_qkv_f16, skip_norm1_in, next_va, row_offset, inv_prefix_rows, run_f16_x, run_bf16_x);

        uint32_t t0_trim = 0u, t1_trim = M, M_ffn = M;
        const bool has_trim = (trim_end > trim_start && trim_end <= M && (trim_start > 0u || trim_end < M));
        if (has_trim) {
            t0_trim = trim_start;
            t1_trim = trim_end;
            M_ffn   = trim_end - trim_start;
        }
        bool trim_dirty_cleared_inbatch = false;
        if (!keep_x_on_dsp && (has_trim || row_offset > 0u)) {
            trim_dirty_cleared_inbatch = append_trim_cleanup_nops(
                ops, ws, M, row_offset, t0_trim, t1_trim, backend_->effective_max_batch_ops(), run_x16);
        }

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const auto tb0 = std::chrono::steady_clock::now();
        const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
        const double batch_wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tb0).count();
        if (rc != 0 || agg.rc != 0) {
            std::fprintf(stderr, "[HF-DIT-V5] Batch failed blk=%s step=%d rc=%d agg.rc=%d fail_op=%u id=%u\n",
                         prefix_.c_str(), step_idx, rc, agg.rc, agg.extra[0], agg.extra[1]);
            return false;
        }
        ++ws->counters.fastrpc_count;
        ++ws->counters.blocks_executed;
        ws->counters.ops_dispatched  += ops.size();
        ws->counters.fastrpc_wall_ms += batch_wall_ms;
        ws->counters.dsp_core_ms     += static_cast<double>(agg.us_elapsed) / 1000.0;
        if (idx.used_v6x_megatile) {
            ++ws->counters.v6x_blocks_executed;
            ws->counters.v6x_ops_dispatched += idx.v6x_ops_count;
        } else {
            ++ws->counters.v55_fallback_blocks;
        }

        ws->d_x_dirty_on_dsp = keep_x_on_dsp || ((has_trim || row_offset > 0u) && !trim_dirty_cleared_inbatch);
        ws->d_x_dirty_bytes  = ws->d_x_dirty_on_dsp
            ? static_cast<size_t>(row_offset + M) * kDim * (run_x16 ? 2u : 4u)
            : 0u;
        ws->d_x_is_f16       = run_f16_x;
        ws->d_x_is_bf16      = run_bf16_x;
        double copy_out_ms = 0.0;
        if (!keep_x_on_dsp && x_out) {
            const auto t0 = std::chrono::steady_clock::now();
            ws->d_x.sync_from_device();
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const size_t out_el = static_cast<size_t>(M_ffn) * kDim;
            if (x_out->size() != out_el) x_out->resize(out_el);
            const auto tc0 = std::chrono::steady_clock::now();
            const size_t off_el = static_cast<size_t>(row_offset + t0_trim) * kDim;
            if (run_bf16_x) {
                const uint16_t *src16 = static_cast<const uint16_t *>(ws->d_x.ptr()) + off_el;
                dit_v5_math::parallel_convert_bf16_to_f32_neon(x_out->data(), src16, out_el);
            } else if (run_f16_x) {
                const uint16_t *src16 = static_cast<const uint16_t *>(ws->d_x.ptr()) + off_el;
                dit_v5_math::parallel_convert_f16_to_f32_neon(x_out->data(), src16, out_el);
            } else {
                const float *src = static_cast<const float *>(ws->d_x.ptr()) + off_el;
                dit_v5_math::parallel_stream_copy_f32_neon(x_out->data(), src, out_el);
            }
            const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            ws->counters.add_sync_from_dev(ws->d_x.size(), sms);
            ws->counters.copy_out_ms += cm_ms;
            ws->counters.boundary_ms += cm_ms;
            call_sync_out_ms += sms;
            call_sync_bytes  += static_cast<uint64_t>(ws->d_x.size());
            copy_out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        if (stats_out) {
            DitBlockV5Stats st = unpack_block_stats(idx, per_op, pe_updated, 1u);
            st.adaln_host_ms       = adaln_ms;
            st.copy_in_ms          = copy_in_ms;
            st.batch_wall_ms       = batch_wall_ms;
            st.copy_out_ms         = copy_out_ms;
            st.dma_sync_in_ms      = call_sync_in_ms;
            st.dma_sync_out_ms     = call_sync_out_ms;
            st.boundary_ms         = adaln_ms + copy_in_ms + copy_out_ms;
            st.dma_sync_bytes      = call_sync_bytes;
            st.standalone_nop_rpcs = call_nop_rpcs;
            st.total_ms            = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_all0).count();
            *stats_out = std::move(st);
        }
        return true;
    }

    bool forward(const std::vector<float> *x_in, uint32_t M,
                 const float *pe_cs, const std::vector<float> *t_emb,
                 std::vector<float> *x_out, DitBlockV5Stats *stats_out = nullptr,
                 int step_idx = 0, HfDitWorkspaceV5 *ext_ws = nullptr,
                 uint32_t trim_start = 0u, uint32_t trim_end = 0u,
                 bool x_already_on_dsp = false, bool keep_x_on_dsp = false,
                 F23MidMode f23_mid_mode = F23MidMode::AUTO_V5,
                 uint32_t exact_txt = 32u,
                 bool use_prepacked_v = false, uint32_t attn_extra_flags = 0u,
                 uint32_t v7_param3 = 0u,
                 bool use_qkv_f16 = true,
                 bool skip_norm1_in = false,
                 const HfDitBlockRunnerV5 *next_blk_fuse_norm1 = nullptr,
                 const float *precomp_mod = nullptr) {
        return forward_ext(x_in, M, pe_cs, t_emb, x_out, stats_out, step_idx, ext_ws,
                           trim_start, trim_end, x_already_on_dsp, keep_x_on_dsp,
                           false, exact_txt, use_prepacked_v, attn_extra_flags, v7_param3,
                           precomp_mod, 0u, 0u, f23_mid_mode, use_qkv_f16, skip_norm1_in,
                           next_blk_fuse_norm1);
    }

    bool forward_phase1_attn(const std::vector<float> *x_in, uint32_t M,
                             const float *pe_cs, const std::vector<float> *t_emb,
                             int step_idx, HfDitWorkspaceV5 *ext_ws,
                             bool x_already_on_dsp = false,
                             uint32_t exact_txt = 32u,
                             const float *precomp_mod = nullptr,
                             DitBlockV5Stats *stats_out = nullptr,
                             bool use_qkv_f16 = true,
                             bool skip_norm1_in = false) {
        if (!backend_) return false;
        use_qkv_f16 = resolve_qkv_f16(use_qkv_f16);

        if (!x_already_on_dsp && x_in != nullptr && x_in->size() != static_cast<size_t>(M) * kDim) return false;

        const auto t_all0 = std::chrono::steady_clock::now();
        HfDitWorkspaceV5 *ws = ext_ws ? ext_ws : &owned_ws_;
        const dit_v6x::BlockV6xRoute v6r = route_for_step(step_idx);
        const bool is_compact_mode = (dit_v6x::resolve_v6x_res_mode() == dit_v6x::V6xResMode::COMPACT);
        bool run_bf16_p1 = v6r.full_5op_bf16 && (ws->d_x_is_bf16 || !x_already_on_dsp);
        bool run_f16_p1  = (!run_bf16_p1) && v6r.full_5op_fp16 && (ws->d_x_is_f16 || !x_already_on_dsp);
        if (is_compact_mode && run_f16_p1 && !x_already_on_dsp && x_in != nullptr &&
            dit_v6x::has_f16_unsafe_spike(x_in->data(), x_in->size())) {
            run_f16_p1 = false;
            ++ws->counters.compact_spike_fallback_calls;
        }
        bool run_v6x_p1 = run_f16_p1 || run_bf16_p1;
        if (run_v6x_p1 && ws->v6x_compact_alloc) {
            if (!ws->ensure_v6x_compact(*backend_, M, kDim, kFfnH, kHD,
                                        HfDitWorkspaceV5::kDefaultModBlocks, run_bf16_p1)) return false;
        } else {
            if ((x_already_on_dsp || x_in == nullptr) && ws->v6x_compact_alloc && ws->d_x_is_x16() && ws->d_x.valid()) {
                if (!bridge_dx_format_inplace(backend_, ws, M, false)) return false;
                x_already_on_dsp = false;
                skip_norm1_in    = false;
            }
            if (!ws->ensure(*backend_, M, kDim, kFfnH, kHD)) return false;
        }
        if ((x_already_on_dsp || x_in == nullptr) &&
            (ws->d_x_is_f16 != run_f16_p1 || ws->d_x_is_bf16 != run_bf16_p1)) {
            bool spike_rejected = false;
            if (!bridge_dx_format_inplace(backend_, ws, M, run_f16_p1,
                                          HfDitWorkspaceV5::kDefaultModBlocks,
                                          is_compact_mode && run_f16_p1, &spike_rejected, run_bf16_p1)) {
                return false;
            }
            if (spike_rejected) run_f16_p1 = false;
            run_v6x_p1       = run_f16_p1 || run_bf16_p1;
            x_already_on_dsp = false;
            skip_norm1_in    = false;
        }
        uint64_t pe_va = 0u;
        uint32_t pe_size = 0u;
        bool pe_updated = false;
        if (!ws->ensure_pe_uploaded(pe_cs, M, kHD, &pe_va, &pe_size, &pe_updated)) return false;

        const hf_policy_fmt_t pqkv = policy_for_step(MAT_QKV, step_idx);
        const hf_policy_fmt_t pout = policy_for_step(MAT_OUT, step_idx);
        const bool use_v6x_p1_f32_qkv = (!run_v6x_p1) && v6r.v6x_qkv_f32;
        const bool use_v6x_p1_f32_out = (!run_v6x_p1) && v6r.v6x_out_f32;
        const bool p2_uses_op92_f32   = (!run_v6x_p1) && v6r.v6x_ffn_f32_bf16;
        const bool act_f16  = run_v6x_p1 ? true : resolve_act_f16();
        const size_t act_eb = act_f16 ? 2u : 4u;
        const size_t sz_md  = static_cast<size_t>(M) * kDim * sizeof(float);
        const size_t sz_act = static_cast<size_t>(M) * kDim * act_eb;
        const size_t sz_qkv = static_cast<size_t>(M) * (3u * kDim) * (use_qkv_f16 ? 2u : 4u);

        {
            const auto t0 = std::chrono::steady_clock::now();
            bool mod_changed = false;
            bool all_precomp = (precomp_mod != nullptr);
            if (run_v6x_p1 || use_v6x_p1_f32_qkv || p2_uses_op92_f32) {
                upload_block_mod_for_route(ws, 0u, precomp_mod, t_emb, step_idx, v6r, mod_changed, all_precomp, run_f16_p1, run_bf16_p1);
            } else if (precomp_mod) {
                mod_changed = ws->upload_mod_slice_checked(0u, precomp_mod, 4u * kDim, kDim);
            } else {
                mod_changed = true;
                precompute_adaln(t_emb, ws->mod_slot_ptr(0u, 0u, kDim));
            }
            if (mod_changed || !all_precomp) {
                const auto ts0 = std::chrono::steady_clock::now();
                ws->d_mod.sync_to_device();
                const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                ws->counters.add_sync_to_dev(ws->d_mod.size(), sms);
                if (all_precomp) ws->mark_mod_synced(4u * kDim * sizeof(float));
                else             ws->invalidate_mod_cache();
            } else {
                ++ws->counters.d_mod_sync_skipped;
            }
            (void)t0;
        }

        if (!x_already_on_dsp && x_in != nullptr) {
            if (ws->d_x_dirty_on_dsp && backend_->mode() == BackendMode::FASTRPC_CDSP) {
                const auto tn0 = std::chrono::steady_clock::now();
                hf_op_desc_t dfl{};
                dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
                dfl.op_id = HF_OP_NOP;
                dfl.va_a = ws->d_x.dsp_va();
                dfl.size_a = static_cast<uint32_t>(ws->d_x.size());
                dfl.flags = (ws->d_x_is_x16() ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
                hf_op_stats_t sfl{};
                backend_->exec(dfl, sfl);
                const double nms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
                ws->d_x_dirty_on_dsp = false;
                ++ws->counters.fastrpc_count;
                ++ws->counters.standalone_nop_fastrpc;
                ws->counters.standalone_nop_ms += nms;
                ws->counters.boundary_ms       += nms;
            }
            const auto tc0 = std::chrono::steady_clock::now();
            if (run_bf16_p1) {
                dit_v5_math::parallel_convert_f32_to_bf16_neon(static_cast<uint16_t *>(ws->d_x.ptr()), x_in->data(),
                                                               static_cast<size_t>(M) * kDim);
                ws->d_x_is_f16  = false;
                ws->d_x_is_bf16 = true;
            } else if (run_f16_p1) {
                dit_v5_math::parallel_convert_f32_to_f16_neon(static_cast<uint16_t *>(ws->d_x.ptr()), x_in->data(),
                                                              static_cast<size_t>(M) * kDim);
                ws->d_x_is_f16  = true;
                ws->d_x_is_bf16 = false;
            } else {
                dit_v5_math::parallel_stream_copy_f32_neon(static_cast<float *>(ws->d_x.ptr()), x_in->data(),
                                                           static_cast<size_t>(M) * kDim);
                ws->d_x_is_f16  = false;
                ws->d_x_is_bf16 = false;
            }
            const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            const auto ts0 = std::chrono::steady_clock::now();
            ws->d_x.sync_to_device();
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ws->d_x_needs_host_sync = false;
            ws->d_x_l2_clean_from_strip0 = false;
            ws->counters.copy_in_ms  += cm_ms;
            ws->counters.boundary_ms += cm_ms;
            ws->counters.add_sync_to_dev(ws->d_x.size(), sms);
        }

        const uint64_t va_mod0 = ws->mod_slot_va(0u, 0u, kDim);
        const uint64_t va_mod1 = ws->mod_slot_va(0u, 1u, kDim);
        const uint64_t va_mod2 = ws->mod_slot_va(0u, 2u, kDim);
        const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));

        const size_t slice_f16 = (static_cast<size_t>(M) * kDim * 2u + 4095u) & ~static_cast<size_t>(4095u);
        const uint64_t va_q = ws->d_big1.dsp_va() + 0u * slice_f16;
        const uint64_t va_k = ws->d_big1.dsp_va() + 1u * slice_f16;
        const uint64_t va_v = ws->d_big1.dsp_va() + 2u * slice_f16;
        const uint64_t va_o = ws->d_big1.dsp_va() + 3u * slice_f16;

        const bool use_v7_lossless = (M >= 64u && (M % 32u) == 0u && exact_txt < M);
        const bool do_prepack_v    = (!run_v6x_p1 && !use_v6x_p1_f32_qkv) && use_v7_lossless && resolve_prepacked_v(true) && (kHD == 128u) && ((M % 32u) == 0u);
        const float q_mul   = use_v7_lossless ? (1.4426950408889634f / std::sqrt(static_cast<float>(kHD))) : 1.0f;
        const float eps_1e5 = 1e-5f, eps_1e6 = 1e-6f;
        const float attn_sc = 1.0f / std::sqrt(static_cast<float>(kHD));
        const bool do_skip_n1 = (!run_v6x_p1 && !use_v6x_p1_f32_qkv) && skip_norm1_in && x_already_on_dsp;
        const uint32_t v6_ef = dit_v6x::default_v6x_extra_flags();
        const uint32_t v6_pf = dit_v6x::default_v6x_plan_flags();

        std::vector<hf_op_desc_t> ops;
        ops.reserve(7u);
        size_t idx_n1 = static_cast<size_t>(-1);
        size_t idx_qkv = 0u, idx_rope = 0u, idx_attn = 0u, idx_out = 0u, idx_post1 = 0u;
        uint32_t p1_v6x_ops = 0u;
        if (run_v6x_p1) {
            const bool qkv_prefused = (inv_fold_host_ptr(MAT_QKV, step_idx, pqkv) != nullptr);
            const uint32_t sz_ystg  = static_cast<uint32_t>(std::min<size_t>(ws->d_out.size(), dit_v6x::max_y_stage_bytes(M, kDim)));
            idx_qkv = idx_rope = ops.size();
            ops.push_back(dit_v6x::build_op90_qkv_fused(
                bundles_[MAT_QKV], step_idx, *backend_, pqkv,
                M, kHeads, kHD, kDim, ws->d_x.dsp_va(), run_f16_p1, x_already_on_dsp,
                va_mod0, sz_mod1, qkv_prefused,
                d_qn_.dsp_va(), static_cast<uint32_t>(d_qn_.size()),
                d_kn_.dsp_va(), static_cast<uint32_t>(d_kn_.size()),
                pe_va, pe_size, pe_updated,
                va_q, va_k, va_v, static_cast<uint32_t>(slice_f16),
                eps_1e5, q_mul, eps_1e6, v6_ef, v6_pf, 0u, 0u, run_bf16_p1));
            idx_attn = ops.size();
            ops.push_back(dit_v6x::build_op81_attn_v7(
                M, kHeads, kHD, exact_txt, va_q, va_k, va_v, va_o,
                static_cast<uint32_t>(slice_f16), 0u, 0u, false, step_idx, backend_));
            if (run_bf16_p1 && !v6r.v6x_out) {
                const uint64_t va_out_f32 = (ws->d_out.size() >= sz_md) ? ws->d_out.dsp_va() : ws->d_big0.dsp_va();
                idx_out = ops.size();
                {
                    hf_op_desc_t d{};
                    d.m = M;
                    d.va_a = va_o;       d.size_a = static_cast<uint32_t>(slice_f16);
                    d.va_c = va_out_f32; d.size_c = static_cast<uint32_t>(sz_md);
                    d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                              HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                    bundles_[MAT_OUT].bind_to_desc(d, step_idx, *backend_, pout);
                    if (two_lvl_64_[MAT_OUT]) d.flags |= HF_FLAG_TWO_LVL_64;
                    ops.push_back(d);
                }
                idx_post1 = ops.size();
                {
                    const size_t sz_x_bf16 = static_cast<size_t>(M) * kDim * sizeof(uint16_t);
                    hf_op_desc_t d{};
                    d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
                    d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
                    d.m = M; d.k = kDim;
                    std::memcpy(&d.param[0], &eps_1e5, 4);
                    d.va_a      = va_out_f32;        d.size_a      = static_cast<uint32_t>(sz_md);
                    d.va_b      = ws->d_x.dsp_va();  d.size_b      = static_cast<uint32_t>(sz_x_bf16);
                    d.va_c      = ws->d_x.dsp_va();  d.size_c      = static_cast<uint32_t>(sz_x_bf16);
                    d.va_scale  = va_mod1;           d.size_scale  = sz_mod1;
                    d.flags     = HF_FLAG_A_IS_F32 | HF_FLAG_V6X_X_IS_BF16 |
                                  HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                    ops.push_back(d);
                }
                p1_v6x_ops = 1u;
            } else {
                idx_out = idx_post1 = ops.size();
                ops.push_back(dit_v6x::build_op91_out_res_fused(
                    bundles_[MAT_OUT], step_idx, *backend_, pout,
                    M, kDim, va_o, static_cast<uint32_t>(slice_f16),
                    ws->d_x.dsp_va(), ws->d_x.dsp_va(), ws->d_out.dsp_va(), sz_ystg,
                    va_mod1, sz_mod1, eps_1e5, v6_ef, v6_pf, false, false, run_bf16_p1));
                p1_v6x_ops = 2u;
            }
        } else {
        if (use_v6x_p1_f32_qkv) {
            const bool qkv_prefused = (inv_fold_host_ptr(MAT_QKV, step_idx, pqkv) != nullptr);
            idx_qkv = idx_rope = ops.size();
            ops.push_back(dit_v6x::build_op90_qkv_fused(
                bundles_[MAT_QKV], step_idx, *backend_, pqkv,
                M, kHeads, kHD, kDim, ws->d_x.dsp_va(), false, x_already_on_dsp,
                va_mod0, sz_mod1, qkv_prefused,
                d_qn_.dsp_va(), static_cast<uint32_t>(d_qn_.size()),
                d_kn_.dsp_va(), static_cast<uint32_t>(d_kn_.size()),
                pe_va, pe_size, pe_updated,
                va_q, va_k, va_v, static_cast<uint32_t>(slice_f16),
                eps_1e5, q_mul, eps_1e6, v6_ef, v6_pf));
            idx_attn = ops.size();
            ops.push_back(dit_v6x::build_op81_attn_v7(
                M, kHeads, kHD, exact_txt, va_q, va_k, va_v, va_o,
                static_cast<uint32_t>(slice_f16), 0u, 0u, false, step_idx, backend_));
            p1_v6x_ops += 1u;
        } else {
        if (!do_skip_n1) {
            idx_n1 = ops.size();
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = HF_OP_DIT_RMSNORM_MOD;
            d.m = M; d.k = kDim;
            std::memcpy(&d.param[0], &eps_1e5, 4);
            d.va_a = ws->d_x.dsp_va();   d.size_a = static_cast<uint32_t>(sz_md);
            d.va_b = va_mod0;            d.size_b = sz_mod1;
            d.va_c = ws->d_act.dsp_va(); d.size_c = static_cast<uint32_t>(sz_act);
            d.flags = HF_FLAG_A_IS_F32 | (act_f16 ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                      HF_FLAG_EXT_C_ON_DSP;
            if (x_already_on_dsp) d.flags |= HF_FLAG_EXT_A_ON_DSP;
            ops.push_back(d);
        }
        idx_qkv = ops.size();
        {
            hf_op_desc_t d{};
            d.m = M;
            d.va_a = ws->d_act.dsp_va();  d.size_a = static_cast<uint32_t>(sz_act);
            d.va_c = ws->d_big0.dsp_va(); d.size_c = static_cast<uint32_t>(sz_qkv);
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
                      (act_f16 ? 0u : HF_FLAG_A_IS_F32) |
                      (use_qkv_f16 ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                      HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_QKV].bind_to_desc(d, step_idx, *backend_, pqkv);
            if (two_lvl_64_[MAT_QKV]) d.flags |= HF_FLAG_TWO_LVL_64;
            ops.push_back(d);
        }
        idx_rope = ops.size();
        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = HF_OP_DIT_QKV_NORM_ROPE_F16;
            d.m = M;
            d.param[0] = kHeads; d.param[1] = kHD;
            std::memcpy(&d.param[2], &q_mul, 4);
            std::memcpy(&d.param[3], &eps_1e6, 4);
            d.va_a     = ws->d_big0.dsp_va(); d.size_a     = static_cast<uint32_t>(sz_qkv);
            d.va_b     = d_qn_.dsp_va();      d.size_b     = static_cast<uint32_t>(d_qn_.size());
            d.va_scale = d_kn_.dsp_va();      d.size_scale = static_cast<uint32_t>(d_kn_.size());
            d.va_fold  = pe_va;               d.size_fold  = pe_size;
            d.va_c     = va_q;                d.size_c     = static_cast<uint32_t>(slice_f16);
            d.va_b2    = va_k;                d.size_b2    = static_cast<uint32_t>(slice_f16);
            d.va_b3    = va_v;                d.size_b3    = static_cast<uint32_t>(slice_f16);
            d.flags    = (use_qkv_f16 ? HF_FLAG_A_IS_F16_EXPLICIT : HF_FLAG_A_IS_F32) |
                         HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                         (pe_updated ? 0u : HF_FLAG_B_STATIC) |
                         (do_prepack_v ? HF_FLAG_EXT_ATTN_PREPACKED_V : 0u);
            ops.push_back(d);
        }
        idx_attn = ops.size();
        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = use_v7_lossless ? HF_OP_ATTN_V6_LOSSLESS : HF_OP_ATTN_FP16_EXACT;
            d.m = M; d.n = M;
            d.param[0] = kHeads; d.param[1] = kHD;
            if (use_v7_lossless) {
                const uint32_t packed_txt = (exact_txt == 0u) ? HF_ATTN_EXACT_TXT_NONE : exact_txt;
                d.param[2] = HF_ATTN_PACK_PARAM2(kHeads, packed_txt);
                d.param[3] = dit_v6x::attn_v8b_enable_requested() ? HF_V8B_F_ENABLE : 0u;
            } else {
                d.param[2] = kHeads;
                std::memcpy(&d.param[3], &attn_sc, 4);
            }
            d.va_a  = va_q; d.size_a  = static_cast<uint32_t>(slice_f16);
            d.va_b  = va_k; d.size_b  = static_cast<uint32_t>(slice_f16);
            d.va_b2 = va_v; d.size_b2 = static_cast<uint32_t>(slice_f16);
            d.va_c  = va_o; d.size_c  = static_cast<uint32_t>(slice_f16);
            d.flags = HF_FLAG_EXT_SKIP_CACHE_IO | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                      (use_v7_lossless ? (HF_FLAG_EXT_ATTN_EXACT_TXT |
                                          (do_prepack_v ? HF_FLAG_EXT_ATTN_PREPACKED_V : 0u))
                                       : 0u);
            ops.push_back(d);
        }
        }
        if (use_v6x_p1_f32_out) {
            const uint32_t sz_ystg = static_cast<uint32_t>(std::min<size_t>(ws->d_out.size(), dit_v6x::max_y_stage_bytes(M, kDim)));
            idx_out = idx_post1 = ops.size();
            ops.push_back(dit_v6x::build_op91_out_res_fused(
                bundles_[MAT_OUT], step_idx, *backend_, pout,
                M, kDim, va_o, static_cast<uint32_t>(slice_f16),
                ws->d_x.dsp_va(), ws->d_x.dsp_va(), ws->d_out.dsp_va(), sz_ystg,
                va_mod1, sz_mod1, eps_1e5, v6_ef, v6_pf, false, true));
            p1_v6x_ops += 1u;
            if (!p2_uses_op92_f32) {
                hf_op_desc_t dn2{};
                dn2.magic = HF_ABI_MAGIC; dn2.abi_version = HF_ABI_VERSION;
                dn2.op_id = HF_OP_DIT_RMSNORM_MOD;
                dn2.m = M; dn2.k = kDim;
                std::memcpy(&dn2.param[0], &eps_1e5, 4);
                dn2.va_a = ws->d_x.dsp_va();   dn2.size_a = static_cast<uint32_t>(sz_md);
                dn2.va_b = va_mod2;            dn2.size_b = sz_mod1;
                dn2.va_c = ws->d_act.dsp_va(); dn2.size_c = static_cast<uint32_t>(sz_act);
                dn2.flags = HF_FLAG_A_IS_F32 | (act_f16 ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                            HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                ops.push_back(dn2);
            }
        } else {
            idx_out = ops.size();
            {
                hf_op_desc_t d{};
                d.m = M;
                d.va_a = va_o;               d.size_a = static_cast<uint32_t>(slice_f16);
                d.va_c = ws->d_out.dsp_va(); d.size_c = static_cast<uint32_t>(sz_md);
                d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                          HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                bundles_[MAT_OUT].bind_to_desc(d, step_idx, *backend_, pout);
                if (two_lvl_64_[MAT_OUT]) d.flags |= HF_FLAG_TWO_LVL_64;
                if (pout == HF_POLICY_KH32_W8A8X2) d.param[2] = 0u;
                ops.push_back(d);
            }
            idx_post1 = ops.size();
            {
                hf_op_desc_t d{};
                d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
                d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
                d.m = M; d.k = kDim;
                std::memcpy(&d.param[0], &eps_1e5, 4);
                d.va_a      = ws->d_out.dsp_va(); d.size_a      = static_cast<uint32_t>(sz_md);
                d.va_b      = ws->d_x.dsp_va();   d.size_b      = static_cast<uint32_t>(sz_md);
                d.va_c      = ws->d_x.dsp_va();   d.size_c      = static_cast<uint32_t>(sz_md);
                d.va_scale  = va_mod1;            d.size_scale  = sz_mod1;
                d.flags     = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 |
                              HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                if (!p2_uses_op92_f32) {
                    d.param[1] = 0u; d.param[2] = M;
                    std::memcpy(&d.param[3], &eps_1e5, 4);
                    d.va_scale2 = va_mod2;            d.size_scale2 = sz_mod1;
                    d.va_b3     = ws->d_act.dsp_va(); d.size_b3     = static_cast<uint32_t>(sz_act);
                    d.flags    |= HF_FLAG_EXT_FUSE_NEXT_NORM | (act_f16 ? HF_FLAG_EXT_C_IS_F16 : 0u);
                }
                ops.push_back(d);
            }
        }
        }
        ws->d_x_is_f16  = run_f16_p1;
        ws->d_x_is_bf16 = run_bf16_p1;

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const auto tb0 = std::chrono::steady_clock::now();
        const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
        const double bw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        if (rc != 0 || agg.rc != 0) return false;
        ++ws->counters.fastrpc_count;
        ws->counters.ops_dispatched  += ops.size();
        ws->counters.fastrpc_wall_ms += bw_ms;
        ws->counters.dsp_core_ms     += static_cast<double>(agg.us_elapsed) / 1000.0;
        if (p1_v6x_ops > 0u) ws->counters.v6x_ops_dispatched += p1_v6x_ops;
        ws->d_x_dirty_on_dsp = true;
        ws->d_x_dirty_bytes  = static_cast<size_t>(M) * kDim * (run_v6x_p1 ? 2u : 4u);
        if (stats_out) {
            *stats_out = DitBlockV5Stats{};
            stats_out->norm1_dsp_ms      = (idx_n1 != static_cast<size_t>(-1)) ? (static_cast<double>(per_op[idx_n1].us_elapsed) / 1000.0) : 0.0;
            stats_out->qkv_dsp_ms        = static_cast<double>(per_op[idx_qkv].us_elapsed) / 1000.0;
            stats_out->qkv_rope_dsp_ms   = (idx_rope != idx_qkv) ? (static_cast<double>(per_op[idx_rope].us_elapsed) / 1000.0) : 0.0;
            stats_out->attn_dsp_ms       = static_cast<double>(per_op[idx_attn].us_elapsed) / 1000.0;
            stats_out->attn_redo         = per_op[idx_attn].extra[2];
            stats_out->out_dsp_ms        = static_cast<double>(per_op[idx_out].us_elapsed) / 1000.0;
            stats_out->post1_n3_dsp_ms   = (idx_post1 != idx_out) ? (static_cast<double>(per_op[idx_post1].us_elapsed) / 1000.0) : 0.0;
            stats_out->dsp_core_sum_ms   = static_cast<double>(agg.us_elapsed) / 1000.0;
            stats_out->used_qkv_f16      = run_v6x_p1 ? true : use_qkv_f16;
            stats_out->used_act_f16      = act_f16;
            stats_out->used_v6x_megatile = (p1_v6x_ops > 0u);
            stats_out->used_v6x_fp16_x   = run_v6x_p1;
            stats_out->used_v6x_f32_res  = use_v6x_p1_f32_out;
            stats_out->v6x_ops_count     = p1_v6x_ops;
            stats_out->used_prepacked_v  = do_prepack_v;
            stats_out->skipped_norm1     = do_skip_n1;
            stats_out->n_batch_ops       = static_cast<uint32_t>(ops.size());
            stats_out->n_fastrpc_calls   = 1u;
            stats_out->total_ms          = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_all0).count();
        }
        return true;
    }

    bool forward_phase2_ffn_strip_view(uint32_t row_begin, uint32_t row_end,
                                       uint32_t strip_idx, uint32_t num_strips,
                                       int step_idx, HfDitWorkspaceV5 *ext_ws,
                                       const float **strip_view_out,
                                       DitBlockV5Stats *stats_out = nullptr,
                                       bool use_f16_mid = false,
                                       F23MidMode f23_mid_mode = F23MidMode::AUTO_V5,
                                       const uint16_t **strip_u16_out = nullptr,
                                       bool *strip_is_bf16_out = nullptr) {
        if (strip_view_out) *strip_view_out = nullptr;
        if (strip_u16_out) *strip_u16_out = nullptr;
        if (strip_is_bf16_out) *strip_is_bf16_out = false;
        if (!backend_ || (!strip_view_out && !strip_u16_out) || row_end <= row_begin) return false;
        HfDitWorkspaceV5 *ws = ext_ws ? ext_ws : &owned_ws_;
        const uint32_t Ms = row_end - row_begin;
        const dit_v6x::BlockV6xRoute v6r = route_for_step(step_idx);
        const bool run_v6x_p2_bf16 = v6r.full_5op_bf16 && ws->d_x_is_bf16;
        const bool run_v6x_p2_f16  = (!run_v6x_p2_bf16) && v6r.full_5op_fp16 && ws->d_x_is_f16;
        const bool run_v6x_p2      = run_v6x_p2_f16 || run_v6x_p2_bf16;
        if (run_v6x_p2) {
            const bool use_strip_io = (num_strips > 1u) && ws->ensure_strip_io(*backend_, Ms, kDim, true);
            const size_t x_row_off_b = static_cast<size_t>(row_begin) * kDim * 2u;
            const uint64_t va_x_s    = ws->d_x.dsp_va() + x_row_off_b;
            const uint64_t va_c_out  = use_strip_io ? ws->d_strip_io.dsp_va() : va_x_s;
            const hf_policy_fmt_t pw1 = policy_for_step(MAT_W1, step_idx);
            const hf_policy_fmt_t pw3 = policy_for_step(MAT_W3, step_idx);
            const hf_policy_fmt_t pw2 = policy_for_step(MAT_W2, step_idx);
            const bool pb_hot_ok = v6r.proto_b_v6x_hot64 && ws->ensure_sparse_hot_act(*backend_, Ms, 64u);
            const hf_policy_fmt_t pw2_eff = pb_hot_ok ? HF_POLICY_KH32_I8PC_FOLD : pw2;
            const uint64_t va_hot = pb_hot_ok ? ws->d_sparse_hot_act.dsp_va() : 0u;
            const uint32_t sz_hot = pb_hot_ok ? static_cast<uint32_t>(static_cast<size_t>(Ms) * 64u * sizeof(float)) : 0u;
            const uint64_t va_w2h = pb_hot_ok ? bundles_[MAT_W2].hot_fp16.dsp_va() : 0u;
            const uint32_t sz_w2h = pb_hot_ok ? static_cast<uint32_t>(bundles_[MAT_W2].hot_fp16.size()) : 0u;
            const bool w1_prefused = (inv_fold_host_ptr(MAT_W1, step_idx, pw1) != nullptr);
            const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));
            const uint32_t sz_rmeta = static_cast<uint32_t>(static_cast<size_t>(Ms) * 2u * sizeof(float));
            const uint32_t sz_ystg = static_cast<uint32_t>(std::min<size_t>(ws->d_out.size(), dit_v6x::max_y_stage_bytes(Ms, kDim)));
            const uint32_t v6_ef = dit_v6x::default_v6x_extra_flags();
            const uint32_t v6_pf = dit_v6x::default_v6x_plan_flags();
            const float eps_1e5 = 1e-5f;

            std::vector<hf_op_desc_t> ops;
            ops.reserve(3u);
            ops.push_back(dit_v6x::build_op92_ffn_swiglu_fused(
                bundles_[MAT_W1], bundles_[MAT_W3], bundles_[MAT_W2],
                step_idx, *backend_, pw1, pw3, pw2_eff,
                Ms, kDim, kFfnH, va_x_s, run_v6x_p2_f16,
                ws->mod_slot_va(0u, 2u, kDim), sz_mod1, w1_prefused,
                ws->d_big0.dsp_va(), ws->d_row_meta.dsp_va(), sz_rmeta,
                true, eps_1e5, v6_ef, v6_pf,
                run_v6x_p2_bf16, va_hot, sz_hot));
            ops.push_back(dit_v6x::build_op93_w2_postnorm_fused(
                bundles_[MAT_W2], step_idx, *backend_, pw2_eff,
                Ms, kDim, kFfnH, ws->d_big0.dsp_va(), true,
                ws->d_row_meta.dsp_va(), sz_rmeta,
                va_x_s, va_c_out, ws->d_out.dsp_va(), sz_ystg,
                ws->mod_slot_va(0u, 3u, kDim), sz_mod1,
                false, eps_1e5, v6_ef, v6_pf, false, false, run_v6x_p2_bf16,
                va_hot, sz_hot, va_w2h, sz_w2h));
            const bool is_last_strip = (strip_idx + 1u >= num_strips);
            bool dx_discarded_inbatch = false;
            if (use_strip_io && is_last_strip) {
                const size_t dx_active = (ws->d_x_dirty_bytes > 0u)
                    ? ws->d_x_dirty_bytes : static_cast<size_t>(row_end) * kDim * 2u;
                dx_discarded_inbatch = append_dx_discard_nop(
                    ops, ws, dx_active, backend_->effective_max_batch_ops(), true);
            }

            std::vector<hf_op_stats_t> per_op;
            hf_op_stats_t agg{};
            const auto tb0 = std::chrono::steady_clock::now();
            const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
            const double bw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
            if (rc != 0 || agg.rc != 0) return false;
            ++ws->counters.fastrpc_count;
            ws->counters.ops_dispatched  += ops.size();
            ws->counters.fastrpc_wall_ms += bw_ms;
            ws->counters.dsp_core_ms     += static_cast<double>(agg.us_elapsed) / 1000.0;
            ws->counters.v6x_ops_dispatched += 2u;
            if (is_last_strip) {
                ++ws->counters.blocks_executed;
                ++ws->counters.v6x_blocks_executed;
            }
            const size_t n_el = static_cast<size_t>(Ms) * kDim;
            const uint16_t *src_u16 = nullptr;
            if (use_strip_io) {
                const auto ts0 = std::chrono::steady_clock::now();
                if (!ws->d_strip_io.sync_from_device()) return false;
                const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                ws->counters.add_sync_from_dev(ws->d_strip_io.size(), sms);
                src_u16 = static_cast<const uint16_t *>(ws->d_strip_io.ptr());
                if (is_last_strip && dx_discarded_inbatch) {
                    ws->d_x_dirty_on_dsp = false;
                    ws->d_x_dirty_bytes  = 0u;
                } else {
                    ws->d_x_dirty_on_dsp = true;
                }
            } else {
                const auto ts0 = std::chrono::steady_clock::now();
                ws->d_x.sync_from_device();
                const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                ws->counters.add_sync_from_dev(ws->d_x.size(), sms);
                src_u16 = static_cast<const uint16_t *>(ws->d_x.ptr()) + static_cast<size_t>(row_begin) * kDim;
                if (is_last_strip) {
                    ws->d_x_dirty_on_dsp = false;
                    ws->d_x_dirty_bytes  = 0u;
                }
            }
            if (strip_u16_out) {
                *strip_u16_out = src_u16;
                if (strip_is_bf16_out) *strip_is_bf16_out = run_v6x_p2_bf16;
            } else {
                ws->strip_f32_scratch.resize(n_el);
                if (run_v6x_p2_bf16) {
                    dit_v5_math::parallel_convert_bf16_to_f32_neon(ws->strip_f32_scratch.data(), src_u16, n_el);
                } else {
                    dit_v5_math::parallel_convert_f16_to_f32_neon(ws->strip_f32_scratch.data(), src_u16, n_el);
                }
                if (strip_view_out) *strip_view_out = ws->strip_f32_scratch.data();
            }
            if (stats_out) {
                stats_out->ffn_fused_dsp_ms += static_cast<double>(per_op[0].us_elapsed) / 1000.0;
                stats_out->w2_dsp_ms        += static_cast<double>(per_op[1].us_elapsed) / 1000.0;
                stats_out->dsp_core_sum_ms  += static_cast<double>(agg.us_elapsed) / 1000.0;
                stats_out->n_batch_ops      += static_cast<uint32_t>(ops.size());
                stats_out->n_fastrpc_calls  += 1u;
                stats_out->used_v6x_megatile = true;
                stats_out->used_v6x_fp16_x   = true;
            }
            return true;
        }
        const bool run_v6x_p2_f32 = (!run_v6x_p2) && (!ws->d_x_is_x16()) && v6r.v6x_ffn_f32_bf16;
        if (run_v6x_p2_f32) {
            const bool use_strip_io  = (num_strips > 1u) && ws->ensure_strip_io(*backend_, Ms, kDim);
            const size_t x_row_off_b = static_cast<size_t>(row_begin) * kDim * sizeof(float);
            const uint64_t va_x_s    = ws->d_x.dsp_va() + x_row_off_b;
            const uint64_t va_c_out  = use_strip_io ? ws->d_strip_io.dsp_va() : va_x_s;
            const hf_policy_fmt_t pw1 = policy_for_step(MAT_W1, step_idx);
            const hf_policy_fmt_t pw3 = policy_for_step(MAT_W3, step_idx);
            const hf_policy_fmt_t pw2 = policy_for_step(MAT_W2, step_idx);
            const bool pb_hot_ok = v6r.proto_b_v6x_hot64 && v6r.v6x_w2_f32 && ws->ensure_sparse_hot_act(*backend_, Ms, 64u);
            const hf_policy_fmt_t pw2_eff = pb_hot_ok ? HF_POLICY_KH32_I8PC_FOLD : pw2;
            const uint64_t va_hot = pb_hot_ok ? ws->d_sparse_hot_act.dsp_va() : 0u;
            const uint32_t sz_hot = pb_hot_ok ? static_cast<uint32_t>(static_cast<size_t>(Ms) * 64u * sizeof(float)) : 0u;
            const uint64_t va_w2h = pb_hot_ok ? bundles_[MAT_W2].hot_fp16.dsp_va() : 0u;
            const uint32_t sz_w2h = pb_hot_ok ? static_cast<uint32_t>(bundles_[MAT_W2].hot_fp16.size()) : 0u;
            const bool w1_prefused = (inv_fold_host_ptr(MAT_W1, step_idx, pw1) != nullptr);
            const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));
            const uint32_t sz_rmeta = static_cast<uint32_t>(static_cast<size_t>(Ms) * 2u * sizeof(float));
            const uint32_t sz_ystg = static_cast<uint32_t>(std::min<size_t>(ws->d_out.size(), dit_v6x::max_y_stage_bytes(Ms, kDim)));
            const size_t sz_md_s   = static_cast<size_t>(Ms) * kDim * sizeof(float);
            const size_t sz_mid_s  = static_cast<size_t>(Ms) * kFfnH * 2u;
            const uint32_t v6_ef   = dit_v6x::default_v6x_extra_flags();
            const uint32_t v6_pf   = dit_v6x::default_v6x_plan_flags();
            const float eps_1e5    = 1e-5f;

            std::vector<hf_op_desc_t> ops;
            ops.reserve(4u);
            ops.push_back(dit_v6x::build_op92_ffn_swiglu_fused(
                bundles_[MAT_W1], bundles_[MAT_W3], bundles_[MAT_W2],
                step_idx, *backend_, pw1, pw3, pw2_eff,
                Ms, kDim, kFfnH, va_x_s, false,
                ws->mod_slot_va(0u, 2u, kDim), sz_mod1, w1_prefused,
                ws->d_big0.dsp_va(), ws->d_row_meta.dsp_va(), sz_rmeta,
                true, eps_1e5, v6_ef, v6_pf,
                false, va_hot, sz_hot));
            if (v6r.v6x_w2_f32) {
                ops.push_back(dit_v6x::build_op93_w2_postnorm_fused(
                    bundles_[MAT_W2], step_idx, *backend_, pw2_eff,
                    Ms, kDim, kFfnH, ws->d_big0.dsp_va(), true,
                    ws->d_row_meta.dsp_va(), sz_rmeta,
                    va_x_s, va_c_out, ws->d_out.dsp_va(), sz_ystg,
                    ws->mod_slot_va(0u, 3u, kDim), sz_mod1,
                    false, eps_1e5, v6_ef, v6_pf, false, true, false,
                    va_hot, sz_hot, va_w2h, sz_w2h));
            } else {
                hf_op_desc_t dw2{};
                dw2.m = Ms;
                dw2.va_a = ws->d_big0.dsp_va(); dw2.size_a = static_cast<uint32_t>(sz_mid_s);
                dw2.va_c = ws->d_out.dsp_va();  dw2.size_c = static_cast<uint32_t>(sz_md_s);
                dw2.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                            HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_A_IS_BF16_ROT;
                bundles_[MAT_W2].bind_to_desc(dw2, step_idx, *backend_, pw2);
                dw2.rot_mode  = HF_ROT_NONE;
                dw2.va_fold   = 0u;
                dw2.size_fold = 0u;
                dw2.flags    &= ~HF_FLAG_HAS_FOLD;
                if (two_lvl_64_[MAT_W2]) dw2.flags |= HF_FLAG_TWO_LVL_64;
                hf_desc_set_aux_va1(&dw2, ws->d_row_meta.dsp_va(), sz_rmeta);
                stamp_hextriton_w2_hint(dw2, backend_);
                attach_sparse_norm_w2_hook(dw2, ws, backend_);
                ops.push_back(dw2);

                hf_op_desc_t dp2{};
                dp2.magic = HF_ABI_MAGIC; dp2.abi_version = HF_ABI_VERSION;
                dp2.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
                dp2.m = Ms; dp2.k = kDim;
                std::memcpy(&dp2.param[0], &eps_1e5, 4);
                dp2.va_a     = ws->d_out.dsp_va();         dp2.size_a     = static_cast<uint32_t>(sz_md_s);
                dp2.va_b     = va_x_s;                     dp2.size_b     = static_cast<uint32_t>(sz_md_s);
                dp2.va_c     = va_c_out;                   dp2.size_c     = static_cast<uint32_t>(sz_md_s);
                dp2.va_scale = ws->mod_slot_va(0u, 3u, kDim); dp2.size_scale = sz_mod1;
                dp2.flags    = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 | HF_FLAG_EXT_A_ON_DSP;
                ops.push_back(dp2);
            }
            const bool is_last_strip = (strip_idx + 1u >= num_strips);
            const size_t n_core_ops  = ops.size();
            bool dx_discarded_inbatch = false;
            if (use_strip_io && is_last_strip) {

                const size_t dx_active = (ws->d_x_dirty_bytes > 0u)
                    ? ws->d_x_dirty_bytes : static_cast<size_t>(row_end) * kDim * sizeof(float);
                dx_discarded_inbatch = append_dx_discard_nop(
                    ops, ws, dx_active, backend_->effective_max_batch_ops(), false);
            }

            std::vector<hf_op_stats_t> per_op;
            hf_op_stats_t agg{};
            const auto tb0 = std::chrono::steady_clock::now();
            const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
            const double bw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
            if (rc != 0 || agg.rc != 0) return false;
            ++ws->counters.fastrpc_count;
            ws->counters.ops_dispatched  += ops.size();
            ws->counters.fastrpc_wall_ms += bw_ms;
            ws->counters.dsp_core_ms     += static_cast<double>(agg.us_elapsed) / 1000.0;
            const uint32_t p2_v6_n = v6r.v6x_w2_f32 ? 2u : 1u;
            ws->counters.v6x_ops_dispatched += p2_v6_n;
            if (v6r.v6x_w2_f32) ws->counters.v6x_f32_res_ops += 1u;
            if (is_last_strip) {
                ++ws->counters.blocks_executed;
                ++ws->counters.v6x_blocks_executed;
            }
            if (use_strip_io) {
                const auto ts0 = std::chrono::steady_clock::now();
                ws->d_strip_io.sync_from_device();
                const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                ws->counters.add_sync_from_dev(ws->d_strip_io.size(), sms);
                if (strip_view_out) *strip_view_out = static_cast<const float *>(ws->d_strip_io.ptr());
                if (is_last_strip && dx_discarded_inbatch) {
                    ws->d_x_dirty_on_dsp = false;
                    ws->d_x_dirty_bytes  = 0u;
                } else {
                    ws->d_x_dirty_on_dsp = true;
                }
            } else {
                const auto ts0 = std::chrono::steady_clock::now();
                ws->d_x.sync_from_device();
                const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                ws->counters.add_sync_from_dev(ws->d_x.size(), sms);
                if (strip_view_out) *strip_view_out = static_cast<const float *>(ws->d_x.ptr()) + static_cast<size_t>(row_begin) * kDim;
                if (is_last_strip) {
                    ws->d_x_dirty_on_dsp = false;
                    ws->d_x_dirty_bytes  = 0u;
                }
            }
            if (stats_out) {
                stats_out->ffn_fused_dsp_ms += static_cast<double>(per_op[0].us_elapsed) / 1000.0;
                stats_out->w2_dsp_ms        += static_cast<double>(per_op[1].us_elapsed) / 1000.0;
                if (n_core_ops > 2u && per_op.size() > 2u) {
                    stats_out->post2_dsp_ms += static_cast<double>(per_op[2].us_elapsed) / 1000.0;
                }
                stats_out->dsp_core_sum_ms  += static_cast<double>(agg.us_elapsed) / 1000.0;
                stats_out->n_batch_ops      += static_cast<uint32_t>(ops.size());
                stats_out->n_fastrpc_calls  += 1u;
                stats_out->used_v6x_megatile = true;
                stats_out->used_v6x_f32_res  = stats_out->used_v6x_f32_res || v6r.v6x_w2_f32;
                stats_out->f23_mid_used      = F23MidMode::BF16_ROT;
            }
            return true;
        }
        const bool act_f16 = resolve_act_f16();
        const size_t act_row_off_bytes = static_cast<size_t>(row_begin) * kDim * (act_f16 ? 2u : 4u);
        const size_t x_row_off_bytes   = static_cast<size_t>(row_begin) * kDim * sizeof(float);

        const bool use_strip_io = (num_strips > 1u) && ws->ensure_strip_io(*backend_, Ms, kDim);
        const uint64_t va_c_ov  = use_strip_io ? ws->d_strip_io.dsp_va() : 0u;

        const hf_policy_fmt_t pw1 = policy_for_step(MAT_W1, step_idx);
        const hf_policy_fmt_t pw3 = policy_for_step(MAT_W3, step_idx);
        const hf_policy_fmt_t pw2 = policy_for_step(MAT_W2, step_idx);
        const bool can_fuse_op23  = (pw1 == pw3) && dit_v5_math::op23_supports_policy(pw1);
        const F23MidMode mid_used = resolve_mid_mode(use_f16_mid ? F23MidMode::FP16_RAW : f23_mid_mode,
                                                     can_fuse_op23, pw2, v6r.proto_b_w2);
        const uint64_t va_mod3 = ws->mod_slot_va(0u, 3u, kDim);
        const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));
        const float eps_1e5 = 1e-5f;

        std::vector<hf_op_desc_t> ops;
        ops.reserve(6u);
        size_t idx_op23 = 0u, idx_w2 = 0u, idx_post2 = 0u;
        bool w13_shared = false;
        append_ffn_ops(ops, step_idx, ws, Ms,
                       ws->d_act.dsp_va() + act_row_off_bytes,
                       ws->d_x.dsp_va() + x_row_off_bytes,
                       va_mod3, sz_mod1, eps_1e5, pw1, pw3, pw2,
                       can_fuse_op23, mid_used, false, 0u, Ms,
                       idx_op23, idx_w2, idx_post2, w13_shared, va_c_ov, act_f16);
        const bool is_last_strip = (strip_idx + 1u >= num_strips);
        bool dx_discarded_inbatch = false;
        if (use_strip_io && is_last_strip) {
            const size_t dx_active = (ws->d_x_dirty_bytes > 0u)
                ? ws->d_x_dirty_bytes : static_cast<size_t>(row_end) * kDim * sizeof(float);
            dx_discarded_inbatch = append_dx_discard_nop(
                ops, ws, dx_active, backend_->effective_max_batch_ops(), false);
        }

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const auto tb0 = std::chrono::steady_clock::now();
        const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
        const double bw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        if (rc != 0 || agg.rc != 0) return false;
        ++ws->counters.fastrpc_count;
        ws->counters.ops_dispatched  += ops.size();
        ws->counters.fastrpc_wall_ms += bw_ms;
        ws->counters.dsp_core_ms     += static_cast<double>(agg.us_elapsed) / 1000.0;
        if (is_last_strip) ++ws->counters.blocks_executed;

        if (use_strip_io) {

            const auto ts0 = std::chrono::steady_clock::now();
            ws->d_strip_io.sync_from_device();
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ws->counters.add_sync_from_dev(ws->d_strip_io.size(), sms);
            if (strip_view_out) *strip_view_out = static_cast<const float *>(ws->d_strip_io.ptr());
            if (is_last_strip && dx_discarded_inbatch) {
                ws->d_x_dirty_on_dsp = false;
                ws->d_x_dirty_bytes  = 0u;
            } else {
                ws->d_x_dirty_on_dsp = true;
            }
        } else {
            const auto ts0 = std::chrono::steady_clock::now();
            ws->d_x.sync_from_device();
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ws->counters.add_sync_from_dev(ws->d_x.size(), sms);
            if (strip_view_out) *strip_view_out = static_cast<const float *>(ws->d_x.ptr()) + static_cast<size_t>(row_begin) * kDim;
            if (is_last_strip) {
                ws->d_x_dirty_on_dsp = false;
                ws->d_x_dirty_bytes  = 0u;
            }
        }
        if (stats_out) {
            if (can_fuse_op23) stats_out->ffn_fused_dsp_ms += static_cast<double>(per_op[idx_op23].us_elapsed) / 1000.0;
            else               stats_out->ffn_fused_dsp_ms += static_cast<double>(per_op[idx_op23].us_elapsed +
                                                                                   per_op[idx_op23 + 1u].us_elapsed +
                                                                                   per_op[idx_op23 + 2u].us_elapsed) / 1000.0;
            stats_out->w2_dsp_ms       += static_cast<double>(per_op[idx_w2].us_elapsed) / 1000.0;
            stats_out->post2_dsp_ms    += static_cast<double>(per_op[idx_post2].us_elapsed) / 1000.0;
            stats_out->dsp_core_sum_ms += static_cast<double>(agg.us_elapsed) / 1000.0;
            stats_out->n_batch_ops     += static_cast<uint32_t>(ops.size());
            stats_out->n_fastrpc_calls += 1u;
            stats_out->used_act_f16     = act_f16;
            stats_out->w13_fold_shared  = w13_shared;
            stats_out->f23_mid_used     = mid_used;
        }
        return true;
    }

    bool forward_phase2_ffn_strip(uint32_t row_begin, uint32_t row_end,
                                  uint32_t strip_idx, uint32_t num_strips,
                                  int step_idx, HfDitWorkspaceV5 *ext_ws,
                                  float *strip_out_f32,
                                  DitBlockV5Stats *stats_out = nullptr,
                                  bool use_f16_mid = false,
                                  F23MidMode f23_mid_mode = F23MidMode::AUTO_V5) {
        if (!backend_ || !strip_out_f32 || row_end <= row_begin) return false;
        HfDitWorkspaceV5 *ws = ext_ws ? ext_ws : &owned_ws_;
        const uint32_t Ms = row_end - row_begin;
        const dit_v6x::BlockV6xRoute v6r = route_for_step(step_idx);
        if ((v6r.full_5op_bf16 && ws->d_x_is_bf16) ||
            (v6r.full_5op_fp16 && ws->d_x_is_f16) ||
            (!ws->d_x_is_x16() && v6r.v6x_ffn_f32_bf16)) {
            const float *view_p = nullptr;
            if (!forward_phase2_ffn_strip_view(row_begin, row_end, strip_idx, num_strips,
                                               step_idx, ws, &view_p, stats_out,
                                               use_f16_mid, f23_mid_mode)) {
                return false;
            }
            dit_v5_math::parallel_stream_copy_f32_neon(strip_out_f32, view_p, static_cast<size_t>(Ms) * kDim);
            return true;
        }
        const bool act_f16 = resolve_act_f16();
        const size_t act_row_off_bytes = static_cast<size_t>(row_begin) * kDim * (act_f16 ? 2u : 4u);
        const size_t x_row_off_bytes   = static_cast<size_t>(row_begin) * kDim * sizeof(float);
        const size_t sz_md_s           = static_cast<size_t>(Ms) * kDim * sizeof(float);

        const hf_policy_fmt_t pw1 = policy_for_step(MAT_W1, step_idx);
        const hf_policy_fmt_t pw3 = policy_for_step(MAT_W3, step_idx);
        const hf_policy_fmt_t pw2 = policy_for_step(MAT_W2, step_idx);
        const bool can_fuse_op23  = (pw1 == pw3) && dit_v5_math::op23_supports_policy(pw1);
        const F23MidMode mid_used = resolve_mid_mode(use_f16_mid ? F23MidMode::FP16_RAW : f23_mid_mode,
                                                     can_fuse_op23, pw2, v6r.proto_b_w2);

        const uint64_t va_mod3 = ws->mod_slot_va(0u, 3u, kDim);
        const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));
        const float eps_1e5 = 1e-5f;

        std::vector<hf_op_desc_t> ops;
        ops.reserve(5u);
        size_t idx_op23 = 0u, idx_w2 = 0u, idx_post2 = 0u;
        bool w13_shared = false;
        append_ffn_ops(ops, step_idx, ws, Ms,
                       ws->d_act.dsp_va() + act_row_off_bytes,
                       ws->d_x.dsp_va() + x_row_off_bytes,
                       va_mod3, sz_mod1, eps_1e5, pw1, pw3, pw2,
                       can_fuse_op23, mid_used, false, 0u, Ms,
                       idx_op23, idx_w2, idx_post2, w13_shared, 0u, act_f16);

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const auto tb0 = std::chrono::steady_clock::now();
        const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
        const double bw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        if (rc != 0 || agg.rc != 0) return false;
        ++ws->counters.fastrpc_count;
        ws->counters.ops_dispatched  += ops.size();
        ws->counters.fastrpc_wall_ms += bw_ms;
        ws->counters.dsp_core_ms     += static_cast<double>(agg.us_elapsed) / 1000.0;
        if (strip_idx + 1u >= num_strips) ++ws->counters.blocks_executed;

        const auto ts0 = std::chrono::steady_clock::now();
        ws->d_x.sync_from_device();
        const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        ws->counters.add_sync_from_dev(ws->d_x.size(), sms);
        const auto tc0 = std::chrono::steady_clock::now();
        const float *src = static_cast<const float *>(ws->d_x.ptr()) + static_cast<size_t>(row_begin) * kDim;
        dit_v5_math::parallel_stream_copy_f32_neon(strip_out_f32, src, static_cast<size_t>(Ms) * kDim);
        const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        ws->counters.copy_out_ms += cm_ms;
        ws->counters.boundary_ms += cm_ms;
        (void)sz_md_s;
        if (strip_idx + 1u >= num_strips) ws->d_x_dirty_on_dsp = false;

        if (stats_out) {
            if (can_fuse_op23) stats_out->ffn_fused_dsp_ms += static_cast<double>(per_op[idx_op23].us_elapsed) / 1000.0;
            else               stats_out->ffn_fused_dsp_ms += static_cast<double>(per_op[idx_op23].us_elapsed +
                                                                                   per_op[idx_op23 + 1u].us_elapsed +
                                                                                   per_op[idx_op23 + 2u].us_elapsed) / 1000.0;
            stats_out->w2_dsp_ms       += static_cast<double>(per_op[idx_w2].us_elapsed) / 1000.0;
            stats_out->post2_dsp_ms    += static_cast<double>(per_op[idx_post2].us_elapsed) / 1000.0;
            stats_out->dsp_core_sum_ms += static_cast<double>(agg.us_elapsed) / 1000.0;
            stats_out->n_batch_ops     += static_cast<uint32_t>(ops.size());
            stats_out->n_fastrpc_calls += 1u;
            stats_out->used_act_f16     = act_f16;
            stats_out->w13_fold_shared  = w13_shared;
            stats_out->f23_mid_used     = mid_used;
        }
        return true;
    }

    bool forward_phase1_qkv_strip(uint32_t row_begin, uint32_t row_end,
                                  uint32_t strip_idx, const float *x_strip_f32,
                                  uint32_t M_full, const std::vector<float> *t_emb,
                                  int step_idx, HfDitWorkspaceV5 *ext_ws,
                                  const float *precomp_mod = nullptr,
                                  DitBlockV5Stats *stats_out = nullptr,
                                  bool use_qkv_f16 = true,
                                  const float *pe_cs = nullptr,
                                  uint32_t exact_txt = 32u,
                                  const uint16_t *x_strip_bf16 = nullptr) {
        if (!backend_ || (!x_strip_f32 && !x_strip_bf16) || row_end <= row_begin || row_end > M_full) return false;
        use_qkv_f16 = resolve_qkv_f16(use_qkv_f16);
        const bool act_f16 = resolve_act_f16();
        HfDitWorkspaceV5 *ws = ext_ws ? ext_ws : &owned_ws_;
        const hf_policy_fmt_t pqkv = policy_for_step(MAT_QKV, step_idx);
        const hf_policy_fmt_t pw1  = policy_for_step(MAT_W1,  step_idx);
        const dit_v6x::BlockV6xRoute v6r = route_for_step(step_idx);
        if (strip_idx == 0u) {
            const bool want_op90_strip = (pe_cs != nullptr) && v6r.v6x_qkv_f32 &&
                                         ((row_begin == 0u && row_end == M_full) ||
                                          backend_->supports_v6x_qkv_strip_offset());
            const bool want_bf16_strip = dit_v6x::bf16_qkv_strip_enabled() &&
                                         (dit_v6x::resolve_v6x_res_mode() == dit_v6x::V6xResMode::BF16) &&
                                         v6r.full_5op_bf16 && want_op90_strip;
            if (want_bf16_strip) {
                if (!ws->ensure_v6x_compact(*backend_, M_full, kDim, kFfnH, kHD,
                                            HfDitWorkspaceV5::kDefaultModBlocks, true)) {
                    return false;
                }
            } else {
                if (!ws->ensure(*backend_, M_full, kDim, kFfnH, kHD)) return false;
            }
            ws->d_qkv_strip_used_op90     = want_op90_strip;
            ws->d_qkv_strip_bf16          = want_bf16_strip;
            ws->d_qkv_strip_mod0_prefused = false;
            ws->d_qkv_strip_mod2_prefused = false;
            bool mod_changed = false;
            const float *fl_qkv = want_op90_strip ? inv_fold_host_ptr(MAT_QKV, step_idx, pqkv) : nullptr;
            const float *fl_w1  = (want_bf16_strip || v6r.v6x_ffn_f32_bf16) ? inv_fold_host_ptr(MAT_W1, step_idx, pw1) : nullptr;
            if (precomp_mod) {
                if (!fl_qkv && !fl_w1) {
                    mod_changed = ws->upload_mod_slice_checked(0u, precomp_mod, 4u * kDim, kDim);
                } else {
                    std::array<float, kDim> tmp_fused;
                    if (fl_qkv) {
                        dit_v6x::fuse_eff_w_with_inv_fold(tmp_fused.data(), precomp_mod + 0u * kDim, fl_qkv, kDim);
                        if (ws->upload_mod_subslot_checked(0u, 0u, tmp_fused.data(), kDim, kDim)) mod_changed = true;
                    } else {
                        if (ws->upload_mod_subslot_checked(0u, 0u, precomp_mod + 0u * kDim, kDim, kDim)) mod_changed = true;
                    }
                    if (ws->upload_mod_subslot_checked(0u, 1u, precomp_mod + 1u * kDim, kDim, kDim)) mod_changed = true;
                    if (fl_w1) {
                        dit_v6x::fuse_eff_w_with_inv_fold(tmp_fused.data(), precomp_mod + 2u * kDim, fl_w1, kDim);
                        if (ws->upload_mod_subslot_checked(0u, 2u, tmp_fused.data(), kDim, kDim)) mod_changed = true;
                    } else {
                        if (ws->upload_mod_subslot_checked(0u, 2u, precomp_mod + 2u * kDim, kDim, kDim)) mod_changed = true;
                    }
                    if (ws->upload_mod_subslot_checked(0u, 3u, precomp_mod + 3u * kDim, kDim, kDim)) mod_changed = true;
                }
            } else {
                mod_changed = true;
                float *dst4 = ws->mod_slot_ptr(0u, 0u, kDim);
                precompute_adaln(t_emb, dst4);
                if (fl_qkv) dit_v6x::fuse_eff_w_with_inv_fold(dst4 + 0u * kDim, dst4 + 0u * kDim, fl_qkv, kDim);
                if (fl_w1)  dit_v6x::fuse_eff_w_with_inv_fold(dst4 + 2u * kDim, dst4 + 2u * kDim, fl_w1,  kDim);
            }
            ws->d_qkv_strip_mod0_prefused = (fl_qkv != nullptr);
            ws->d_qkv_strip_mod2_prefused = (fl_w1 != nullptr);
            if (mod_changed || !precomp_mod) {
                const auto ts0 = std::chrono::steady_clock::now();
                ws->d_mod.sync_to_device();
                const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                ws->counters.add_sync_to_dev(ws->d_mod.size(), sms);
                if (precomp_mod) ws->mark_mod_synced(4u * kDim * sizeof(float));
                else             ws->invalidate_mod_cache();
            } else {
                ++ws->counters.d_mod_sync_skipped;
            }
            ws->d_x_needs_host_sync = false;
            ws->d_x_l2_clean_from_strip0 = false;
            ws->d_x_is_f16  = false;
            ws->d_x_is_bf16 = ws->d_qkv_strip_bf16;
        }
        const bool use_op90_strip = ws->d_qkv_strip_used_op90 && (pe_cs != nullptr);
        const bool use_bf16_strip = ws->d_qkv_strip_bf16 && ws->d_x_is_bf16 && use_op90_strip;

        const uint32_t Ms      = row_end - row_begin;
        const size_t strip_el  = static_cast<size_t>(Ms) * kDim;
        const size_t x_eb      = use_bf16_strip ? 2u : sizeof(float);
        const size_t x_off_b   = static_cast<size_t>(row_begin) * kDim * x_eb;
        const size_t sz_md_s   = strip_el * sizeof(float);
        const size_t act_eb    = act_f16 ? 2u : 4u;
        const size_t act_off_b = static_cast<size_t>(row_begin) * kDim * act_eb;
        const size_t sz_act_s  = strip_el * act_eb;
        const size_t qkv_eb    = use_qkv_f16 ? 2u : 4u;
        const size_t qkv_off_b = static_cast<size_t>(row_begin) * (3u * kDim) * qkv_eb;
        const size_t sz_qkv_s  = static_cast<size_t>(Ms) * (3u * kDim) * qkv_eb;

        const bool need_dx_inv  = (strip_idx == 0u) && ws->d_x_dirty_on_dsp &&
                                  (backend_->mode() == BackendMode::FASTRPC_CDSP);

        const bool direct_dx_final_or_s2 = (!need_dx_inv) && ((row_end == M_full) || (Ms * 2u >= M_full));
        const bool use_strip_in = (!direct_dx_final_or_s2) &&
                                  (Ms < M_full) && ws->ensure_strip_io(*backend_, Ms, kDim, use_bf16_strip);
        const bool need_pfx_inv_inbatch = (!use_strip_in) && (row_begin > 0u) && (row_end == M_full) &&
                                          (!ws->d_x_l2_clean_from_strip0) &&
                                          (backend_->mode() == BackendMode::FASTRPC_CDSP);
        auto copy_strip_into = [&](void *dst_raw, size_t dst_el_off) {
            if (use_bf16_strip) {
                uint16_t *dst16 = static_cast<uint16_t *>(dst_raw) + dst_el_off;
                if (x_strip_bf16) {
                    if ((strip_el & 1u) == 0u) {
                        dit_v5_math::parallel_stream_copy_f32_neon(
                            reinterpret_cast<float *>(dst16),
                            reinterpret_cast<const float *>(x_strip_bf16), strip_el / 2u);
                    } else {
                        std::memcpy(dst16, x_strip_bf16, strip_el * sizeof(uint16_t));
                    }
                } else {
                    dit_v5_math::parallel_convert_f32_to_bf16_neon(dst16, x_strip_f32, strip_el);
                }
            } else {
                float *dst32 = static_cast<float *>(dst_raw) + dst_el_off;
                if (x_strip_f32) {
                    dit_v5_math::parallel_stream_copy_f32_neon(dst32, x_strip_f32, strip_el);
                } else {
                    dit_v5_math::parallel_convert_bf16_to_f32_neon(dst32, x_strip_bf16, strip_el);
                }
            }
        };
        uint64_t va_n1_in = 0u;
        if (use_strip_in) {

            const auto tc0 = std::chrono::steady_clock::now();
            copy_strip_into(ws->d_strip_io.ptr(), 0u);
            const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            const auto ts0 = std::chrono::steady_clock::now();
            if (!ws->d_strip_io.sync_to_device()) return false;
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ws->counters.copy_in_ms  += cm_ms;
            ws->counters.boundary_ms += cm_ms;
            ws->counters.add_sync_to_dev(ws->d_strip_io.size(), sms);
            va_n1_in = ws->d_strip_io.dsp_va();

            if (!need_dx_inv) {
                const auto tc1 = std::chrono::steady_clock::now();
                copy_strip_into(ws->d_x.ptr(), static_cast<size_t>(row_begin) * kDim);
                const double cm2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc1).count();
                ws->counters.copy_in_ms  += cm2;
                ws->counters.boundary_ms += cm2;
                ws->d_x_needs_host_sync = true;
            }
        } else {
            if (need_dx_inv) {
                const auto tn0 = std::chrono::steady_clock::now();
                hf_op_desc_t dfl{};
                dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
                dfl.op_id = HF_OP_NOP;
                dfl.va_a = ws->d_x.dsp_va();
                const size_t inv_sz = (ws->d_x_dirty_bytes > 0u)
                    ? std::min<size_t>(ws->d_x_dirty_bytes, ws->d_x.size()) : ws->d_x.size();
                dfl.size_a = static_cast<uint32_t>(inv_sz);
                dfl.flags = (use_bf16_strip ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
                hf_op_stats_t sfl{};
                backend_->exec(dfl, sfl);
                const double nms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
                ws->d_x_dirty_on_dsp = false;
                ws->d_x_dirty_bytes  = 0u;
                ws->d_x_l2_clean_from_strip0 = true;
                ++ws->counters.fastrpc_count;
                ++ws->counters.standalone_nop_fastrpc;
                ws->counters.standalone_nop_ms += nms;
                ws->counters.boundary_ms       += nms;
            }
            const auto tc0 = std::chrono::steady_clock::now();
            copy_strip_into(ws->d_x.ptr(), static_cast<size_t>(row_begin) * kDim);
            const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            const auto ts0 = std::chrono::steady_clock::now();
            if (!ws->d_x.sync_to_device()) return false;
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ws->counters.copy_in_ms  += cm_ms;
            ws->counters.boundary_ms += cm_ms;
            ws->counters.add_sync_to_dev(ws->d_x.size(), sms);
            ws->d_x_needs_host_sync = false;
            va_n1_in = ws->d_x.dsp_va() + x_off_b;
        }

        const uint64_t va_mod0 = ws->mod_slot_va(0u, 0u, kDim);
        const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));
        const float eps_1e5 = 1e-5f;
        const float eps_1e6 = 1e-6f;

        std::vector<hf_op_desc_t> ops;
        ops.reserve(4u);
        if (use_strip_in && need_dx_inv) {

            hf_op_desc_t dinv{};
            dinv.magic = HF_ABI_MAGIC; dinv.abi_version = HF_ABI_VERSION;
            dinv.op_id = HF_OP_NOP;
            dinv.va_a   = ws->d_x.dsp_va();
            const size_t inv_sz = (ws->d_x_dirty_bytes > 0u)
                ? std::min<size_t>(ws->d_x_dirty_bytes, ws->d_x.size()) : ws->d_x.size();
            dinv.size_a = static_cast<uint32_t>(inv_sz);
            dinv.flags  = (use_bf16_strip ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
            ops.push_back(dinv);
            ++ws->counters.inbatch_nop_ops;
        } else if (need_pfx_inv_inbatch) {

            hf_op_desc_t dinv{};
            dinv.magic = HF_ABI_MAGIC; dinv.abi_version = HF_ABI_VERSION;
            dinv.op_id = HF_OP_NOP;
            dinv.va_a   = ws->d_x.dsp_va();
            dinv.size_a = static_cast<uint32_t>(x_off_b);
            dinv.flags  = (use_bf16_strip ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
            ops.push_back(dinv);
            ++ws->counters.inbatch_nop_ops;
        }
        size_t idx_n1  = 0u;
        size_t idx_qkv = 0u;
        if (use_op90_strip) {

            uint64_t pe_va = 0u;
            uint32_t pe_size = 0u;
            bool pe_updated = false;
            if (!ws->ensure_pe_uploaded(pe_cs, M_full, kHD, &pe_va, &pe_size, &pe_updated)) return false;
            const size_t slice_f16 = (static_cast<size_t>(M_full) * kDim * 2u + 4095u) & ~static_cast<size_t>(4095u);
            const uint64_t va_q = ws->d_big1.dsp_va() + 0u * slice_f16;
            const uint64_t va_k = ws->d_big1.dsp_va() + 1u * slice_f16;
            const uint64_t va_v = ws->d_big1.dsp_va() + 2u * slice_f16;
            const bool use_v7_lossless = (M_full >= 64u && (M_full % 32u) == 0u && exact_txt < M_full);
            const float q_mul = use_v7_lossless ? (1.4426950408889634f / std::sqrt(static_cast<float>(kHD))) : 1.0f;
            idx_qkv = ops.size();
            ops.push_back(dit_v6x::build_op90_qkv_fused(
                bundles_[MAT_QKV], step_idx, *backend_, pqkv,
                Ms, kHeads, kHD, kDim,
                va_n1_in, false, false,
                va_mod0, sz_mod1, ws->d_qkv_strip_mod0_prefused,
                d_qn_.dsp_va(), static_cast<uint32_t>(d_qn_.size()),
                d_kn_.dsp_va(), static_cast<uint32_t>(d_kn_.size()),
                pe_va, pe_size, pe_updated,
                va_q, va_k, va_v, static_cast<uint32_t>(slice_f16),
                eps_1e5, q_mul, eps_1e6,
                dit_v6x::default_v6x_extra_flags(), dit_v6x::default_v6x_plan_flags(),
                M_full, row_begin, use_bf16_strip));
        } else {
            idx_n1 = ops.size();
            {
                hf_op_desc_t d{};
                d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
                d.op_id = HF_OP_DIT_RMSNORM_MOD;
                d.m = Ms; d.k = kDim;
                std::memcpy(&d.param[0], &eps_1e5, 4);
                d.va_a = va_n1_in;                       d.size_a = static_cast<uint32_t>(sz_md_s);
                d.va_b = va_mod0;                        d.size_b = sz_mod1;
                d.va_c = ws->d_act.dsp_va() + act_off_b; d.size_c = static_cast<uint32_t>(sz_act_s);
                d.flags = HF_FLAG_A_IS_F32 | (act_f16 ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                          HF_FLAG_EXT_C_ON_DSP;
                ops.push_back(d);
            }
            idx_qkv = ops.size();
            {
                hf_op_desc_t d{};
                d.m = Ms;
                d.va_a = ws->d_act.dsp_va() + act_off_b;  d.size_a = static_cast<uint32_t>(sz_act_s);
                d.va_c = ws->d_big0.dsp_va() + qkv_off_b; d.size_c = static_cast<uint32_t>(sz_qkv_s);
                d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
                          (act_f16 ? 0u : HF_FLAG_A_IS_F32) |
                          (use_qkv_f16 ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                          HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                bundles_[MAT_QKV].bind_to_desc(d, step_idx, *backend_, pqkv);
                if (two_lvl_64_[MAT_QKV]) d.flags |= HF_FLAG_TWO_LVL_64;
                ops.push_back(d);
            }
        }

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const auto tb0 = std::chrono::steady_clock::now();
        const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
        const double bw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        if (rc != 0 || agg.rc != 0) return false;
        ++ws->counters.fastrpc_count;
        ws->counters.ops_dispatched  += ops.size();
        ws->counters.fastrpc_wall_ms += bw_ms;
        ws->counters.dsp_core_ms     += static_cast<double>(agg.us_elapsed) / 1000.0;
        if (use_op90_strip) {
            ws->counters.v6x_ops_dispatched += 1u;
            if (row_begin == 0u && row_end == M_full) {
                ws->d_x_l2_clean_from_strip0 = true;
            }
        }
        if (need_pfx_inv_inbatch) {
            ws->d_x_l2_clean_from_strip0 = true;
        }

        if (use_strip_in && need_dx_inv) {
            ws->d_x_dirty_on_dsp = false;
            ws->d_x_dirty_bytes  = 0u;
            ws->d_x_l2_clean_from_strip0 = true;
            const auto tc1 = std::chrono::steady_clock::now();
            copy_strip_into(ws->d_x.ptr(), static_cast<size_t>(row_begin) * kDim);
            const double cm2 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc1).count();
            ws->counters.copy_in_ms  += cm2;
            ws->counters.boundary_ms += cm2;
            ws->d_x_needs_host_sync = true;
        }

        if (stats_out) {
            if (strip_idx == 0u) *stats_out = DitBlockV5Stats{};
            if (!use_op90_strip) {
                stats_out->norm1_dsp_ms += static_cast<double>(per_op[idx_n1].us_elapsed) / 1000.0;
            }
            stats_out->qkv_dsp_ms      += static_cast<double>(per_op[idx_qkv].us_elapsed) / 1000.0;
            stats_out->dsp_core_sum_ms += static_cast<double>(agg.us_elapsed) / 1000.0;
            stats_out->used_qkv_f16     = use_op90_strip ? true : use_qkv_f16;
            stats_out->used_act_f16     = act_f16;
            stats_out->used_v6x_megatile = stats_out->used_v6x_megatile || use_op90_strip;
            if (use_op90_strip) stats_out->v6x_ops_count += 1u;
            stats_out->n_batch_ops     += static_cast<uint32_t>(ops.size());
            stats_out->n_fastrpc_calls += 1u;
        }
        return true;
    }

    bool forward_phase2_global_attn_and_ffn(uint32_t M_full, const float *pe_cs,
                                            int step_idx, HfDitWorkspaceV5 *ext_ws,
                                            std::vector<float> *x_out,
                                            DitBlockV5Stats *stats_out = nullptr,
                                            uint32_t trim_start = 0u, uint32_t trim_end = 0u,
                                            bool keep_x_on_dsp = false,
                                            bool use_f16_mid = false,
                                            uint32_t exact_txt = 32u,
                                            bool stop_before_ffn = false,
                                            bool use_qkv_f16 = true,
                                            F23MidMode f23_mid_mode = F23MidMode::AUTO_V5,
                                            const float *next_blk_eff_an1 = nullptr) {
        if (!backend_) return false;
        use_qkv_f16 = resolve_qkv_f16(use_qkv_f16);
        const bool act_f16 = resolve_act_f16();
        HfDitWorkspaceV5 *ws = ext_ws ? ext_ws : &owned_ws_;
        const dit_v6x::BlockV6xRoute v6r = route_for_step(step_idx);
        const bool skip_op71_from_op90 = ws->d_qkv_strip_used_op90;
        const bool p2_bf16_x           = ws->d_qkv_strip_bf16 && ws->d_x_is_bf16 && v6r.full_5op_bf16;
        const bool p2_mod2_prefused    = ws->d_qkv_strip_mod2_prefused;
        ws->d_qkv_strip_used_op90      = false;
        ws->d_qkv_strip_bf16           = false;
        ws->d_qkv_strip_mod0_prefused  = false;
        ws->d_qkv_strip_mod2_prefused  = false;
        uint64_t pe_va = 0u;
        uint32_t pe_size = 0u;
        bool pe_updated = false;
        if (!skip_op71_from_op90) {
            if (!ws->ensure_pe_uploaded(pe_cs, M_full, kHD, &pe_va, &pe_size, &pe_updated)) return false;
        }

        const bool sync_dx_now = ws->d_x_needs_host_sync;
        const bool need_p2_dx_inv = sync_dx_now && !ws->d_x_l2_clean_from_strip0;
        ws->d_x_l2_clean_from_strip0 = false;
        if (sync_dx_now) {

            const auto ts0 = std::chrono::steady_clock::now();
            if (!ws->d_x.sync_to_device()) return false;
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ws->counters.add_sync_to_dev(ws->d_x.size(), sms);
            ws->d_x_needs_host_sync = false;
        }

        const hf_policy_fmt_t pout = policy_for_step(MAT_OUT, step_idx);
        const hf_policy_fmt_t pw1  = policy_for_step(MAT_W1,  step_idx);
        const hf_policy_fmt_t pw3  = policy_for_step(MAT_W3,  step_idx);
        const hf_policy_fmt_t pw2  = policy_for_step(MAT_W2,  step_idx);

        const size_t act_eb = act_f16 ? 2u : 4u;
        const size_t x_eb   = p2_bf16_x ? 2u : sizeof(float);
        const size_t sz_md  = static_cast<size_t>(M_full) * kDim * sizeof(float);
        const size_t sz_x_full = static_cast<size_t>(M_full) * kDim * x_eb;
        const size_t sz_qkv = static_cast<size_t>(M_full) * (3u * kDim) * (use_qkv_f16 ? 2u : 4u);
        uint32_t M_ffn = M_full, t0_trim = 0u, t1_trim = M_full;
        if (trim_end > trim_start && trim_end <= M_full && (trim_start > 0u || trim_end < M_full)) {
            t0_trim = trim_start;
            t1_trim = trim_end;
            M_ffn   = trim_end - trim_start;
        }
        const size_t sz_act_ffn = static_cast<size_t>(M_ffn) * kDim * act_eb;

        uint64_t next_an1_va = 0u;
        if (next_blk_eff_an1 && !stop_before_ffn && keep_x_on_dsp && t0_trim == 0u && t1_trim == M_full) {
            if (ws->upload_mod_slice_checked(1u, next_blk_eff_an1, kDim, kDim)) {
                const auto ts0 = std::chrono::steady_clock::now();
                ws->d_mod.sync_to_device();
                const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                ws->counters.add_sync_to_dev(ws->d_mod.size(), sms);
                ws->mark_mod_synced(5u * kDim * sizeof(float));
            } else {
                ++ws->counters.d_mod_sync_skipped;
            }
            next_an1_va = ws->mod_slot_va(1u, 0u, kDim);
        }

        const uint64_t va_mod1 = ws->mod_slot_va(0u, 1u, kDim);
        const uint64_t va_mod2 = ws->mod_slot_va(0u, 2u, kDim);
        const uint64_t va_mod3 = ws->mod_slot_va(0u, 3u, kDim);
        const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));

        const size_t slice_f16 = (static_cast<size_t>(M_full) * kDim * 2u + 4095u) & ~static_cast<size_t>(4095u);
        const uint64_t va_q = ws->d_big1.dsp_va() + 0u * slice_f16;
        const uint64_t va_k = ws->d_big1.dsp_va() + 1u * slice_f16;
        const uint64_t va_v = ws->d_big1.dsp_va() + 2u * slice_f16;
        const uint64_t va_o = ws->d_big1.dsp_va() + 3u * slice_f16;

        const bool use_v7_lossless = (M_full >= 64u && (M_full % 32u) == 0u && exact_txt < M_full);
        const bool p2_use_v9s      = use_v7_lossless && dit_v6x::attn_v9s_should_use(backend_, M_full, step_idx);
        const bool do_prepack_v    = (!p2_use_v9s) && (!skip_op71_from_op90) && use_v7_lossless && resolve_prepacked_v(true) && (kHD == 128u) && ((M_full % 32u) == 0u);
        const float q_mul   = use_v7_lossless ? (1.4426950408889634f / std::sqrt(static_cast<float>(kHD))) : 1.0f;
        const float eps_1e5 = 1e-5f, eps_1e6 = 1e-6f;
        const float attn_sc = 1.0f / std::sqrt(static_cast<float>(kHD));

        std::vector<hf_op_desc_t> ops;
        ops.reserve(13u);
        if (need_p2_dx_inv) {

            hf_op_desc_t dinv{};
            dinv.magic = HF_ABI_MAGIC; dinv.abi_version = HF_ABI_VERSION;
            dinv.op_id = HF_OP_NOP;
            dinv.va_a   = ws->d_x.dsp_va();
            dinv.size_a = static_cast<uint32_t>(sz_x_full);
            dinv.flags  = (p2_bf16_x ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
            ops.push_back(dinv);
            ++ws->counters.inbatch_nop_ops;
        }
        size_t idx_rope = 0u;
        if (!skip_op71_from_op90) {
            idx_rope = ops.size();
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = HF_OP_DIT_QKV_NORM_ROPE_F16;
            d.m = M_full;
            d.param[0] = kHeads; d.param[1] = kHD;
            std::memcpy(&d.param[2], &q_mul, 4);
            std::memcpy(&d.param[3], &eps_1e6, 4);
            d.va_a     = ws->d_big0.dsp_va(); d.size_a     = static_cast<uint32_t>(sz_qkv);
            d.va_b     = d_qn_.dsp_va();      d.size_b     = static_cast<uint32_t>(d_qn_.size());
            d.va_scale = d_kn_.dsp_va();      d.size_scale = static_cast<uint32_t>(d_kn_.size());
            d.va_fold  = pe_va;               d.size_fold  = pe_size;
            d.va_c     = va_q;                d.size_c     = static_cast<uint32_t>(slice_f16);
            d.va_b2    = va_k;                d.size_b2    = static_cast<uint32_t>(slice_f16);
            d.va_b3    = va_v;                d.size_b3    = static_cast<uint32_t>(slice_f16);
            d.flags    = (use_qkv_f16 ? HF_FLAG_A_IS_F16_EXPLICIT : HF_FLAG_A_IS_F32) |
                         HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                         (pe_updated ? 0u : HF_FLAG_B_STATIC) |
                         (do_prepack_v ? HF_FLAG_EXT_ATTN_PREPACKED_V : 0u);
            ops.push_back(d);
        }
        const bool p2_use_v7_op = use_v7_lossless && dit_v6x::is_v6x_active(backend_);
        const bool p2_use_op91  = (p2_bf16_x && v6r.v6x_out) || ((!stop_before_ffn) && v6r.v6x_out_f32);
        const bool p2_bf16_sf16 = p2_bf16_x && (!v6r.v6x_out);
        const bool p2_use_op92  = (!stop_before_ffn) && (p2_bf16_x || v6r.v6x_ffn_f32_bf16);
        const bool p2_use_op93  = p2_use_op92 && (p2_bf16_x || v6r.v6x_w2_f32);
        const uint32_t v6_ef    = dit_v6x::default_v6x_extra_flags();
        const uint32_t v6_pf    = dit_v6x::default_v6x_plan_flags();

        const size_t idx_attn = ops.size();
        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = p2_use_v9s ? HF_OP_ATTN_V9_SPARSE
                                 : (use_v7_lossless ? (p2_use_v7_op ? HF_OP_ATTN_V7_LOSSLESS : HF_OP_ATTN_V6_LOSSLESS)
                                                    : HF_OP_ATTN_FP16_EXACT);
            d.m = M_full; d.n = M_full;
            d.param[0] = kHeads; d.param[1] = kHD;
            if (p2_use_v9s) {
                const uint32_t packed_txt = (exact_txt == 0u) ? HF_ATTN_EXACT_TXT_NONE : exact_txt;
                d.param[2] = HF_ATTN_PACK_PARAM2(kHeads, packed_txt);
                d.param[3] = dit_v6x::attn_v9s_param3_for_step(step_idx);
            } else if (use_v7_lossless) {
                const uint32_t packed_txt = (exact_txt == 0u) ? HF_ATTN_EXACT_TXT_NONE : exact_txt;
                d.param[2] = HF_ATTN_PACK_PARAM2(kHeads, packed_txt);
                d.param[3] = (dit_v6x::attn_v8b_enable_requested() ? HF_V8B_F_ENABLE : 0u) |
                             (dit_v6x::op81_thr_12oct_enabled() ? dit_v6x::kHfOp81Thr12OctBit : 0u);
            } else {
                d.param[2] = kHeads;
                std::memcpy(&d.param[3], &attn_sc, 4);
            }
            d.va_a  = va_q; d.size_a  = static_cast<uint32_t>(slice_f16);
            d.va_b  = va_k; d.size_b  = static_cast<uint32_t>(slice_f16);
            d.va_b2 = va_v; d.size_b2 = static_cast<uint32_t>(slice_f16);
            d.va_c  = va_o; d.size_c  = static_cast<uint32_t>(slice_f16);
            d.flags = HF_FLAG_EXT_SKIP_CACHE_IO | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                      (p2_use_v9s ? HF_FLAG_EXT_ATTN_EXACT_TXT
                                  : (use_v7_lossless ? (HF_FLAG_EXT_ATTN_EXACT_TXT |
                                                        (do_prepack_v ? HF_FLAG_EXT_ATTN_PREPACKED_V : 0u))
                                                     : 0u));
            ops.push_back(d);
        }
        size_t idx_out = 0u, idx_post1 = 0u;
        const uint64_t va_x_ffn_p2 = ws->d_x.dsp_va() + static_cast<size_t>(t0_trim) * kDim * x_eb;
        if (p2_use_op91) {
            const uint32_t sz_ystg = static_cast<uint32_t>(std::min<size_t>(ws->d_out.size(), dit_v6x::max_y_stage_bytes(M_full, kDim)));
            idx_out = idx_post1 = ops.size();
            ops.push_back(dit_v6x::build_op91_out_res_fused(
                bundles_[MAT_OUT], step_idx, *backend_, pout,
                M_full, kDim, va_o, static_cast<uint32_t>(slice_f16),
                ws->d_x.dsp_va(), ws->d_x.dsp_va(), ws->d_out.dsp_va(), sz_ystg,
                va_mod1, sz_mod1, eps_1e5, v6_ef, v6_pf, false,
                !p2_bf16_x, p2_bf16_x));
            if (!p2_use_op92 && !stop_before_ffn) {
                hf_op_desc_t dn2{};
                dn2.magic = HF_ABI_MAGIC; dn2.abi_version = HF_ABI_VERSION;
                dn2.op_id = HF_OP_DIT_RMSNORM_MOD;
                dn2.m = M_ffn; dn2.k = kDim;
                std::memcpy(&dn2.param[0], &eps_1e5, 4);
                dn2.va_a = va_x_ffn_p2;        dn2.size_a = static_cast<uint32_t>(static_cast<size_t>(M_ffn) * kDim * sizeof(float));
                dn2.va_b = va_mod2;            dn2.size_b = sz_mod1;
                dn2.va_c = ws->d_act.dsp_va(); dn2.size_c = static_cast<uint32_t>(sz_act_ffn);
                dn2.flags = HF_FLAG_A_IS_F32 | (act_f16 ? HF_FLAG_EXT_C_IS_F16 : HF_FLAG_C_IS_F32) |
                            HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                ops.push_back(dn2);
            }
        } else if (p2_bf16_sf16) {
            const uint64_t va_out_f32 = (ws->d_out.size() >= sz_md) ? ws->d_out.dsp_va() : ws->d_big0.dsp_va();
            idx_out = ops.size();
            {
                hf_op_desc_t d{};
                d.m = M_full;
                d.va_a = va_o;       d.size_a = static_cast<uint32_t>(slice_f16);
                d.va_c = va_out_f32; d.size_c = static_cast<uint32_t>(sz_md);
                d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                          HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                bundles_[MAT_OUT].bind_to_desc(d, step_idx, *backend_, pout);
                if (two_lvl_64_[MAT_OUT]) d.flags |= HF_FLAG_TWO_LVL_64;
                ops.push_back(d);
            }
            idx_post1 = ops.size();
            {
                const size_t sz_x_bf16 = static_cast<size_t>(M_full) * kDim * sizeof(uint16_t);
                hf_op_desc_t d{};
                d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
                d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
                d.m = M_full; d.k = kDim;
                std::memcpy(&d.param[0], &eps_1e5, 4);
                d.va_a      = va_out_f32;       d.size_a      = static_cast<uint32_t>(sz_md);
                d.va_b      = ws->d_x.dsp_va(); d.size_b      = static_cast<uint32_t>(sz_x_bf16);
                d.va_c      = ws->d_x.dsp_va(); d.size_c      = static_cast<uint32_t>(sz_x_bf16);
                d.va_scale  = va_mod1;          d.size_scale  = sz_mod1;
                d.flags     = HF_FLAG_A_IS_F32 | HF_FLAG_V6X_X_IS_BF16 |
                              HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                ops.push_back(d);
            }
        } else {
            idx_out = ops.size();
            {
                hf_op_desc_t d{};
                d.m = M_full;
                d.va_a = va_o;               d.size_a = static_cast<uint32_t>(slice_f16);
                d.va_c = ws->d_out.dsp_va(); d.size_c = static_cast<uint32_t>(sz_md);
                d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                          HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                bundles_[MAT_OUT].bind_to_desc(d, step_idx, *backend_, pout);
                if (two_lvl_64_[MAT_OUT]) d.flags |= HF_FLAG_TWO_LVL_64;
                if (pout == HF_POLICY_KH32_W8A8X2) d.param[2] = 0u;
                ops.push_back(d);
            }
            idx_post1 = ops.size();
            {
                hf_op_desc_t d{};
                d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
                d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
                d.m = M_full; d.k = kDim;
                std::memcpy(&d.param[0], &eps_1e5, 4);
                d.va_a      = ws->d_out.dsp_va(); d.size_a      = static_cast<uint32_t>(sz_md);
                d.va_b      = ws->d_x.dsp_va();   d.size_b      = static_cast<uint32_t>(sz_md);
                d.va_c      = ws->d_x.dsp_va();   d.size_c      = static_cast<uint32_t>(sz_md);
                d.va_scale  = va_mod1;            d.size_scale  = sz_mod1;
                d.flags     = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 |
                              HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                if (!p2_use_op92) {
                    d.param[1] = t0_trim; d.param[2] = t1_trim;
                    std::memcpy(&d.param[3], &eps_1e5, 4);
                    d.va_scale2 = va_mod2;            d.size_scale2 = sz_mod1;
                    d.va_b3     = ws->d_act.dsp_va(); d.size_b3     = static_cast<uint32_t>(sz_act_ffn);
                    d.flags    |= HF_FLAG_EXT_FUSE_NEXT_NORM | (act_f16 ? HF_FLAG_EXT_C_IS_F16 : 0u);
                }
                ops.push_back(d);
            }
        }

        const bool can_fuse_op23  = (pw1 == pw3) && dit_v5_math::op23_supports_policy(pw1);
        const F23MidMode mid_used = p2_use_op92
            ? F23MidMode::BF16_ROT
            : resolve_mid_mode(use_f16_mid ? F23MidMode::FP16_RAW : f23_mid_mode, can_fuse_op23, pw2, v6r.proto_b_w2);
        size_t idx_op23 = 0u, idx_w2 = 0u, idx_post2 = 0u;
        bool w13_shared = p2_use_op92;
        if (!stop_before_ffn) {
            if (p2_use_op92) {
                const uint32_t sz_rmeta = static_cast<uint32_t>(static_cast<size_t>(M_ffn) * 2u * sizeof(float));
                const size_t sz_md_ffn  = static_cast<size_t>(M_ffn) * kDim * sizeof(float);
                const size_t sz_mid_ffn = static_cast<size_t>(M_ffn) * kFfnH * 2u;
                const bool pb_hot_ok = v6r.proto_b_v6x_hot64 && p2_use_op93 && ws->ensure_sparse_hot_act(*backend_, M_ffn, 64u);
                const hf_policy_fmt_t pw2_eff = pb_hot_ok ? HF_POLICY_KH32_I8PC_FOLD : pw2;
                const uint64_t va_hot = pb_hot_ok ? ws->d_sparse_hot_act.dsp_va() : 0u;
                const uint32_t sz_hot = pb_hot_ok ? static_cast<uint32_t>(static_cast<size_t>(M_ffn) * 64u * sizeof(float)) : 0u;
                const uint64_t va_w2h = pb_hot_ok ? bundles_[MAT_W2].hot_fp16.dsp_va() : 0u;
                const uint32_t sz_w2h = pb_hot_ok ? static_cast<uint32_t>(bundles_[MAT_W2].hot_fp16.size()) : 0u;
                idx_op23 = ops.size();

                const bool w1_prefused = p2_mod2_prefused && (inv_fold_host_ptr(MAT_W1, step_idx, pw1) != nullptr);
                ops.push_back(dit_v6x::build_op92_ffn_swiglu_fused(
                    bundles_[MAT_W1], bundles_[MAT_W3], bundles_[MAT_W2],
                    step_idx, *backend_, pw1, pw3, pw2_eff,
                    M_ffn, kDim, kFfnH, va_x_ffn_p2, false,
                    va_mod2, sz_mod1, w1_prefused,
                    ws->d_big0.dsp_va(), ws->d_row_meta.dsp_va(), sz_rmeta,
                    true, eps_1e5, v6_ef, v6_pf,
                    p2_bf16_x, va_hot, sz_hot));
                if (p2_use_op93) {
                    const uint32_t sz_ystg_ffn = static_cast<uint32_t>(
                        std::min<size_t>(ws->d_out.size(), dit_v6x::max_y_stage_bytes(M_ffn, kDim)));
                    idx_w2 = idx_post2 = ops.size();
                    ops.push_back(dit_v6x::build_op93_w2_postnorm_fused(
                        bundles_[MAT_W2], step_idx, *backend_, pw2_eff,
                        M_ffn, kDim, kFfnH, ws->d_big0.dsp_va(), true,
                        ws->d_row_meta.dsp_va(), sz_rmeta,
                        va_x_ffn_p2, va_x_ffn_p2, ws->d_out.dsp_va(), sz_ystg_ffn,
                        va_mod3, sz_mod1, keep_x_on_dsp, eps_1e5, v6_ef, v6_pf,
                        false, !p2_bf16_x, p2_bf16_x,
                        va_hot, sz_hot, va_w2h, sz_w2h));
                } else {
                    idx_w2 = ops.size();
                    {
                        hf_op_desc_t d{};
                        d.m = M_ffn;
                        d.va_a = ws->d_big0.dsp_va(); d.size_a = static_cast<uint32_t>(sz_mid_ffn);
                        d.va_c = ws->d_out.dsp_va();  d.size_c = static_cast<uint32_t>(sz_md_ffn);
                        d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                                  HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_A_IS_BF16_ROT;
                        bundles_[MAT_W2].bind_to_desc(d, step_idx, *backend_, pw2);
                        d.rot_mode  = HF_ROT_NONE;
                        d.va_fold   = 0u;
                        d.size_fold = 0u;
                        d.flags    &= ~HF_FLAG_HAS_FOLD;
                        if (two_lvl_64_[MAT_W2]) d.flags |= HF_FLAG_TWO_LVL_64;
                        hf_desc_set_aux_va1(&d, ws->d_row_meta.dsp_va(), sz_rmeta);
                        stamp_hextriton_w2_hint(d, backend_);
                        attach_sparse_norm_w2_hook(d, ws, backend_);
                        ops.push_back(d);
                    }
                    idx_post2 = ops.size();
                    {
                        hf_op_desc_t d{};
                        d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
                        d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
                        d.m = M_ffn; d.k = kDim;
                        std::memcpy(&d.param[0], &eps_1e5, 4);
                        d.va_a     = ws->d_out.dsp_va(); d.size_a     = static_cast<uint32_t>(sz_md_ffn);
                        d.va_b     = va_x_ffn_p2;        d.size_b     = static_cast<uint32_t>(sz_md_ffn);
                        d.va_c     = va_x_ffn_p2;        d.size_c     = static_cast<uint32_t>(sz_md_ffn);
                        d.va_scale = va_mod3;            d.size_scale = sz_mod1;
                        d.flags    = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 | HF_FLAG_EXT_A_ON_DSP;
                        if (keep_x_on_dsp) d.flags |= HF_FLAG_EXT_C_ON_DSP;
                        if (next_an1_va != 0u && keep_x_on_dsp) {
                            d.param[1] = 0u; d.param[2] = M_full;
                            std::memcpy(&d.param[3], &eps_1e5, 4);
                            d.va_scale2 = next_an1_va;         d.size_scale2 = sz_mod1;
                            d.va_b3     = ws->d_act.dsp_va();  d.size_b3     = static_cast<uint32_t>(static_cast<size_t>(M_full) * kDim * act_eb);
                            d.flags    |= HF_FLAG_EXT_FUSE_NEXT_NORM | (act_f16 ? HF_FLAG_EXT_C_IS_F16 : 0u);
                        }
                        ops.push_back(d);
                    }
                }
            } else {
                append_ffn_ops(ops, step_idx, ws, M_ffn,
                               ws->d_act.dsp_va(),
                               va_x_ffn_p2,
                               va_mod3, sz_mod1, eps_1e5, pw1, pw3, pw2,
                               can_fuse_op23, mid_used, keep_x_on_dsp, next_an1_va, M_full,
                               idx_op23, idx_w2, idx_post2, w13_shared, 0u, act_f16);
            }
        }

        const bool p2_has_trim = (t0_trim > 0u || t1_trim < M_full);
        bool p2_trim_cleared_inbatch = false;
        if (!stop_before_ffn && !keep_x_on_dsp && p2_has_trim) {
            p2_trim_cleared_inbatch = append_trim_cleanup_nops(
                ops, ws, M_full, 0u, t0_trim, t1_trim, backend_->effective_max_batch_ops(), p2_bf16_x);
        }

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const auto tb0 = std::chrono::steady_clock::now();
        const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
        const double bw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        if (rc != 0 || agg.rc != 0) return false;
        ++ws->counters.fastrpc_count;
        if (!stop_before_ffn) ++ws->counters.blocks_executed;
        ws->counters.ops_dispatched  += ops.size();
        ws->counters.fastrpc_wall_ms += bw_ms;
        ws->counters.dsp_core_ms     += static_cast<double>(agg.us_elapsed) / 1000.0;

        ws->d_x_dirty_on_dsp = stop_before_ffn ? true : (keep_x_on_dsp || (p2_has_trim && !p2_trim_cleared_inbatch));
        ws->d_x_dirty_bytes  = ws->d_x_dirty_on_dsp ? sz_x_full : 0u;
        ws->d_x_is_bf16      = p2_bf16_x;
        if (!stop_before_ffn && !keep_x_on_dsp && x_out) {
            const auto ts0 = std::chrono::steady_clock::now();
            ws->d_x.sync_from_device();
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ws->counters.add_sync_from_dev(ws->d_x.size(), sms);
            const size_t out_el = static_cast<size_t>(M_ffn) * kDim;
            if (x_out->size() != out_el) x_out->resize(out_el);
            const auto tc0 = std::chrono::steady_clock::now();
            if (p2_bf16_x) {
                const uint16_t *src16 = static_cast<const uint16_t *>(ws->d_x.ptr()) + static_cast<size_t>(t0_trim) * kDim;
                dit_v5_math::parallel_convert_bf16_to_f32_neon(x_out->data(), src16, out_el);
            } else {
                const float *src = static_cast<const float *>(ws->d_x.ptr()) + static_cast<size_t>(t0_trim) * kDim;
                dit_v5_math::parallel_stream_copy_f32_neon(x_out->data(), src, out_el);
            }
            const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            ws->counters.copy_out_ms += cm_ms;
            ws->counters.boundary_ms += cm_ms;
        }

        if (stats_out) {
            stats_out->qkv_rope_dsp_ms = skip_op71_from_op90 ? 0.0 : (static_cast<double>(per_op[idx_rope].us_elapsed) / 1000.0);
            stats_out->attn_dsp_ms     = static_cast<double>(per_op[idx_attn].us_elapsed) / 1000.0;
            stats_out->attn_redo       = per_op[idx_attn].extra[2];
            stats_out->out_dsp_ms      = static_cast<double>(per_op[idx_out].us_elapsed) / 1000.0;
            stats_out->post1_n3_dsp_ms = (idx_post1 != idx_out) ? (static_cast<double>(per_op[idx_post1].us_elapsed) / 1000.0) : 0.0;
            if (!stop_before_ffn) {
                if (p2_use_op92 || can_fuse_op23) stats_out->ffn_fused_dsp_ms = static_cast<double>(per_op[idx_op23].us_elapsed) / 1000.0;
                else               stats_out->ffn_fused_dsp_ms = static_cast<double>(per_op[idx_op23].us_elapsed +
                                                                                      per_op[idx_op23 + 1u].us_elapsed +
                                                                                      per_op[idx_op23 + 2u].us_elapsed) / 1000.0;
                stats_out->w2_dsp_ms        = static_cast<double>(per_op[idx_w2].us_elapsed) / 1000.0;
                stats_out->post2_dsp_ms     = (idx_post2 != idx_w2) ? (static_cast<double>(per_op[idx_post2].us_elapsed) / 1000.0) : 0.0;
                stats_out->w13_fold_shared  = w13_shared;
                stats_out->f23_mid_used     = mid_used;
                stats_out->fused_next_norm1 = (!p2_use_op93) && (next_an1_va != 0u);
                stats_out->used_v6x_megatile = skip_op71_from_op90 || p2_use_op91 || p2_use_op92;
                stats_out->used_v6x_f32_res  = (!p2_bf16_x) && (p2_use_op91 || p2_use_op93);
            }
            stats_out->dsp_core_sum_ms += static_cast<double>(agg.us_elapsed) / 1000.0;
            stats_out->used_act_f16     = act_f16;
            stats_out->used_prepacked_v = do_prepack_v;
            stats_out->n_batch_ops     += static_cast<uint32_t>(ops.size());
            stats_out->n_fastrpc_calls += 1u;
        }
        return true;
    }

private:
    HfFastRpcBackend                               *backend_            = nullptr;
    HfModelLoader                                   loader_;
    HfDitWorkspaceV5                                owned_ws_;
    HfDmaBuffer                                     d_qn_, d_kn_;
    std::string                                     prefix_;
    int                                             block_id_           = -1;
    bool                                            has_adaln_          = false;
    bool                                            w13_fold_shared_    = false;
    bool                                            w13_s0_fold_shared_ = false;
    bool                                            w13_lut_shared_     = true;
    bool                                            w13_s0_lut_shared_  = true;
    std::vector<float>                              an1_, an2_, fn1_, fn2_, qn_, kn_, adaln_w_, adaln_b_;
    std::array<hf_policy_fmt_t, MAT_COUNT>          pol_base_{};
    std::array<std::array<hf_policy_fmt_t, 5>, MAT_COUNT> pol_by_step_{};
    std::array<bool, MAT_COUNT>                     two_lvl_64_{};
    std::array<bool, MAT_COUNT>                     has_shadow_{};
    std::array<HeteroMatrixBundle, MAT_COUNT>       bundles_{};
};

using HfDitBlockRunnerV6 = HfDitBlockRunnerV5;
using HfDitWorkspaceV6   = HfDitWorkspaceV5;
using DitBlockV6Stats    = DitBlockV5Stats;

}

#endif
