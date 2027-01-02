#ifndef HF_DIT_BLOCK_RUNNER_V3_H
#define HF_DIT_BLOCK_RUNNER_V3_H

#include "hf_dit_block_runner.h"

#include <atomic>
#include <condition_variable>
#include <mutex>

#if defined(__ARM_NEON)
#  include <arm_neon.h>
#endif

namespace hf {

struct DitBlockV3Stats {
    double   total_ms         = 0.0;
    double   adaln_host_ms    = 0.0;
    double   copy_in_ms       = 0.0;
    double   batch_wall_ms    = 0.0;
    double   copy_out_ms      = 0.0;

    double   norm1_dsp_ms     = 0.0;
    double   qkv_dsp_ms       = 0.0;
    double   qkv_rope_dsp_ms  = 0.0;
    double   attn_dsp_ms      = 0.0;
    double   out_dsp_ms       = 0.0;
    double   post1_n3_dsp_ms  = 0.0;
    double   ffn_fused_dsp_ms = 0.0;
    double   w2_dsp_ms        = 0.0;
    double   post2_dsp_ms     = 0.0;
    double   dsp_core_sum_ms  = 0.0;

    uint32_t n_batch_ops      = 0u;
    bool     used_op23_fused  = false;
    bool     used_f16_mid     = false;
    uint32_t op23_pipe_mode   = 0u;
    uint32_t op23_vtcm_bytes  = 0u;
    uint32_t attn_redo        = 0u;
    uint32_t attn_exact_txt   = 0u;
    uint32_t attn_br          = 0u;
    uint32_t attn_ns          = 0u;
    uint32_t attn_nz_skipped  = 0u;
    uint32_t attn_route       = 0u;
    bool     used_prepacked_v = false;
    bool     pe_reloaded      = false;
    uint32_t dsp_mhz_x10      = 0u;
    uint32_t hmx_mhz_x10      = 0u;
    uint32_t route_qkv        = 0u;
    uint32_t route_out        = 0u;
    uint32_t route_w13        = 0u;
    uint32_t route_w2         = 0u;
    std::string pol_qkv, pol_out, pol_w1, pol_w3, pol_w2;
};

struct HfDitWorkspaceV3 {
    struct PeSlotMeta {
        const float *src_ptr = nullptr;
        uint32_t     M       = 0u;
        uint32_t     hd      = 0u;
        uint64_t     hash    = 0u;
        bool         valid   = false;
    };

    HfDmaBuffer       d_x;
    HfDmaBuffer       d_act;
    HfDmaBuffer       d_out;
    HfDmaBuffer       d_big0;
    HfDmaBuffer       d_big1;
    HfDmaBuffer       d_mod;
    HfDmaBuffer       d_pe;
    HfDmaBuffer       d_pe_nr;
    HfDmaBuffer       d_pe_cr;
    uint32_t          cap_M        = 0u;
    uint32_t          cap_hd       = 0u;
    uint32_t          cap_cr_M     = 0u;
    const float      *cached_pe    = nullptr;
    uint32_t          cached_pe_M  = 0u;
    PeSlotMeta        pe_meta_[3]{};
    HfFastRpcBackend *bound_bk     = nullptr;
    bool              d_x_dirty_on_dsp = false;

    static uint64_t fingerprint_pe(const float *pe_cs, uint32_t M, uint32_t hd) {
        const size_t n = static_cast<size_t>(M) * hd;
        uint64_t h = 14695981039346656037ULL;
        auto mix_u64 = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        auto mix_f = [&](size_t idx) {
            uint32_t bits = 0u;
            std::memcpy(&bits, pe_cs + idx, sizeof(bits));
            mix_u64(bits);
        };
        mix_u64(M);
        mix_u64(hd);
        if (n == 0u) return h;
        const size_t head = std::min<size_t>(n, 32u);
        for (size_t i = 0u; i < head; ++i) mix_f(i);
        const size_t tail_start = (n > 32u) ? (n - 32u) : 0u;
        for (size_t i = tail_start; i < n; ++i) mix_f(i);

        const size_t n_samples = 128u;
        for (size_t s = 1u; s < n_samples; ++s) {
            const size_t idx = (n * s) / n_samples;
            mix_f(idx);
        }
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

    bool ensure(HfFastRpcBackend &bk, uint32_t M, uint32_t dim = 3840u, uint32_t ffn_h = 10240u, uint32_t hd = 128u) {
        if (bound_bk == &bk && cap_M >= M && cap_hd >= hd &&
            d_x.valid() && d_act.valid() && d_out.valid() &&
            d_big0.valid() && d_big1.valid() && d_mod.valid() &&
            d_pe.valid() && d_pe_nr.valid() && d_pe_cr.valid()) {
            return true;
        }
        release();
        const size_t sz_md    = static_cast<size_t>(M) * dim * sizeof(float);
        const size_t sz_qkv   = static_cast<size_t>(M) * (3u * dim) * sizeof(float);
        const size_t sz_ffn   = static_cast<size_t>(M) * ffn_h * sizeof(float);
        const size_t sz_qkvo  = 4u * ((static_cast<size_t>(M) * dim * 2u + 4095u) & ~static_cast<size_t>(4095u));
        const size_t sz_b0    = std::max(sz_qkv, sz_ffn);
        const size_t sz_b1    = std::max(sz_ffn, sz_qkvo);
        const size_t sz_mod   = 4u * static_cast<size_t>(dim) * sizeof(float);
        const size_t sz_pe    = static_cast<size_t>(M) * hd * sizeof(float);
        const uint32_t cr_M   = std::min<uint32_t>(M, 256u);
        const size_t sz_pe_cr = static_cast<size_t>(cr_M) * hd * sizeof(float);
        if (!d_x.alloc(bk, sz_md) || !d_act.alloc(bk, sz_md) || !d_out.alloc(bk, sz_md) ||
            !d_big0.alloc(bk, sz_b0) || !d_big1.alloc(bk, sz_b1) ||
            !d_mod.alloc(bk, sz_mod) || !d_pe.alloc(bk, sz_pe) ||
            !d_pe_nr.alloc(bk, sz_pe) || !d_pe_cr.alloc(bk, sz_pe_cr)) {
            release();
            return false;
        }
        bound_bk    = &bk;
        cap_M       = M;
        cap_hd      = hd;
        cap_cr_M    = cr_M;
        cached_pe   = nullptr;
        cached_pe_M = 0u;
        for (int i = 0; i < 3; ++i) pe_meta_[i] = PeSlotMeta{};
        return true;
    }

    bool ensure_pe_uploaded(const float *pe_cs, uint32_t M, uint32_t hd = 128u,
                            uint64_t *out_va = nullptr, uint32_t *out_size = nullptr,
                            bool *out_updated = nullptr) {
        if (!pe_cs || M == 0u || M > cap_M || hd == 0u || hd > cap_hd || !d_pe.valid()) return false;
        const size_t bytes = static_cast<size_t>(M) * hd * sizeof(float);
        const uint64_t h = fingerprint_pe(pe_cs, M, hd);

        for (int s = 0; s < 3; ++s) {
            const auto &meta = pe_meta_[s];
            const HfDmaBuffer &buf = pe_slot_buf(s);
            if (meta.valid && buf.valid() &&
                meta.src_ptr == pe_cs && meta.M == M && meta.hd == hd && meta.hash == h) {
                if (out_va)      *out_va      = buf.dsp_va();
                if (out_size)    *out_size    = static_cast<uint32_t>(buf.size());
                if (out_updated) *out_updated = false;
                return true;
            }
        }

        int target = 2;
        if (M <= cap_cr_M && bytes <= d_pe_cr.size()) {
            target = 0;
        } else {
            if (!pe_meta_[2].valid) {
                target = 2;
            } else if (!pe_meta_[1].valid) {
                target = 1;
            } else {

                if (pe_meta_[1].M == M)      target = 1;
                else if (pe_meta_[2].M == M) target = 2;
                else                         target = (M < pe_meta_[2].M) ? 1 : 2;
            }
        }

        HfDmaBuffer &dst = pe_slot_buf(target);
        if (!dst.valid() || bytes > dst.size()) return false;
        std::memcpy(dst.ptr(), pe_cs, bytes);
        dst.sync_to_device();
        if (bound_bk) bound_bk->invalidate_warmed_va(dst.dsp_va());

        pe_meta_[target] = PeSlotMeta{ pe_cs, M, hd, h, true };
        if (target == 2) {
            cached_pe   = pe_cs;
            cached_pe_M = M;
        }
        if (out_va)      *out_va      = dst.dsp_va();
        if (out_size)    *out_size    = static_cast<uint32_t>(dst.size());
        if (out_updated) *out_updated = true;
        return true;
    }

    size_t total_bytes() const {
        return d_x.size() + d_act.size() + d_out.size() +
               d_big0.size() + d_big1.size() + d_mod.size() +
               d_pe.size() + d_pe_nr.size() + d_pe_cr.size();
    }

    void release() {
        d_x.release();
        d_act.release();
        d_out.release();
        d_big0.release();
        d_big1.release();
        d_mod.release();
        d_pe.release();
        d_pe_nr.release();
        d_pe_cr.release();
        cap_M       = 0u;
        cap_hd      = 0u;
        cap_cr_M    = 0u;
        cached_pe   = nullptr;
        cached_pe_M = 0u;
        for (int i = 0; i < 3; ++i) pe_meta_[i] = PeSlotMeta{};
        bound_bk    = nullptr;
        d_x_dirty_on_dsp = false;
    }
};

namespace dit_v3_math {

struct AdalnFusedJob {
    const float  *W        = nullptr;
    const float  *bias     = nullptr;
    const double *tp       = nullptr;
    const float  *an1      = nullptr;
    const float  *an2      = nullptr;
    const float  *fn1      = nullptr;
    const float  *fn2      = nullptr;
    float        *eff_base = nullptr;
    uint32_t      dim      = 0u;
    uint32_t      in_dim   = 0u;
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
    const uint32_t D = j.dim;
    const uint32_t c0 = (D * tid) / nth;
    const uint32_t c1 = (D * (tid + 1u)) / nth;
    const uint32_t n  = c1 - c0;
    if (!n) return;

    float tmp[1024];
    std::vector<float> tmp_heap;
    float *buf = tmp;
    if (n > 1024u) { tmp_heap.resize(n); buf = tmp_heap.data(); }

    adaln_gemv_2rows_f64(j.W + static_cast<size_t>(0u * D + c0) * j.in_dim,
                         j.bias + 0u * D + c0, j.tp, buf, 0u, n, j.in_dim);
    float *d0 = j.eff_base + 0u * D + c0;
    for (uint32_t i = 0u; i < n; ++i) d0[i] = j.an1[c0 + i] * (1.0f + buf[i]);

    adaln_gemv_2rows_f64(j.W + static_cast<size_t>(1u * D + c0) * j.in_dim,
                         j.bias + 1u * D + c0, j.tp, buf, 0u, n, j.in_dim);
    float *d1 = j.eff_base + 1u * D + c0;
    for (uint32_t i = 0u; i < n; ++i) d1[i] = j.an2[c0 + i] * std::tanh(buf[i]);

    adaln_gemv_2rows_f64(j.W + static_cast<size_t>(2u * D + c0) * j.in_dim,
                         j.bias + 2u * D + c0, j.tp, buf, 0u, n, j.in_dim);
    float *d2 = j.eff_base + 2u * D + c0;
    for (uint32_t i = 0u; i < n; ++i) d2[i] = j.fn1[c0 + i] * (1.0f + buf[i]);

    adaln_gemv_2rows_f64(j.W + static_cast<size_t>(3u * D + c0) * j.in_dim,
                         j.bias + 3u * D + c0, j.tp, buf, 0u, n, j.in_dim);
    float *d3 = j.eff_base + 3u * D + c0;
    for (uint32_t i = 0u; i < n; ++i) d3[i] = j.fn2[c0 + i] * std::tanh(buf[i]);
}

class AdalnLightPool8 {
public:
    static constexpr uint32_t kTotal   = 4u;
    static constexpr uint32_t kWorkers = kTotal - 1u;

    AdalnLightPool8() {
        for (uint32_t w = 0u; w < kWorkers; ++w) {
            workers_[w] = std::thread([this, w]() { worker_loop(w + 1u); });
        }
    }

    ~AdalnLightPool8() {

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
        job_ = job;
        done_.store(0u, std::memory_order_relaxed);
        const uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            gen_.store(next_gen, std::memory_order_release);
        }
        cv_.notify_all();

        adaln_fused_slice(job_, 0u, kTotal);

        while (done_.load(std::memory_order_acquire) < kWorkers) {
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#else
            std::this_thread::yield();
#endif
        }
    }

    static AdalnLightPool8 &instance() {
        static AdalnLightPool8 pool;
        return pool;
    }

private:
    void worker_loop(uint32_t tid) {
        uint64_t seen = 0u;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == seen) {
                for (int sp = 0; sp < 4000; ++sp) {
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
            adaln_fused_slice(job_, tid, kTotal);
            done_.fetch_add(1u, std::memory_order_release);
        }
    }

    std::mutex              call_mu_;
    std::mutex              mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t>   gen_{0u};
    std::atomic<uint32_t>   done_{0u};
    std::atomic<bool>       stop_{false};
    AdalnFusedJob           job_{};
    std::thread             workers_[kWorkers];
};

inline void adaln_gemv_fast(const float *W, const float *bias, const float *t_emb,
                            float *out, uint32_t out_dim, uint32_t in_dim) {
    double td[512];
    std::vector<double> td_heap;
    double *tp = td;
    if (in_dim > 512u) { td_heap.resize(in_dim); tp = td_heap.data(); }
    for (uint32_t k = 0u; k < in_dim; ++k) tp[k] = static_cast<double>(t_emb[k]);
    adaln_gemv_2rows_f64(W, bias, tp, out, 0u, out_dim, in_dim);
}

inline bool op23_supports_policy(hf_policy_fmt_t pol) {
    return (pol == HF_POLICY_VLUT4_2L_G16 ||
            pol == HF_POLICY_KH32_I8PC_FOLD ||
            pol == HF_POLICY_KH32_W8A8X2 ||
            pol == HF_POLICY_VLUT4_SINGLE ||
            pol == HF_POLICY_KH32_Q4X2_PC ||
            pol == HF_POLICY_HMX_INT4_2X);
}

}

class HfDitBlockRunnerV3 {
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

        for (size_t i = 0u; i < MAT_COUNT; ++i) {
            const std::string ms(kShorts[i]);
            pol_base_[i]   = resolve_base_pol(ms);
            two_lvl_64_[i] = resolve_two_lvl_64(ms);
            if (!loader_.load_matrix_bundle(backend, prefix_ + "." + ms, kOuts[i], kIns[i],
                                            pol_base_[i], bundles_[i], err_out)) {
                return false;
            }
            if (pol_base_[i] != HF_POLICY_KH32_W8A8X2) pol_base_[i] = bundles_[i].default_pol;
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
                    const hf_policy_fmt_t ps = backend.policy_table().lookup(block_id_, ms, s);
                    if (dit_math::policies_share_i8_storage(ps, pol_base_[i])) {
                        pol_by_step_[i][static_cast<size_t>(s)] = ps;
                    }
                }
                has_shadow_[i] = (pol_by_step_[i][0] != pol_by_step_[i][3]);
            }
            if (!has_shadow_[i] && bundles_[i].has_step0_shadow) {
                has_shadow_[i] = true;
            }
        }
        return true;
    }

    hf_policy_fmt_t policy_for_step(MatSlot slot, int step_idx) const {
        const size_t s = static_cast<size_t>(std::clamp(step_idx, 0, 4));
        return pol_by_step_[slot][s];
    }

    bool is_two_lvl_64(MatSlot slot) const { return two_lvl_64_[slot]; }
    bool has_step_shadow(MatSlot slot) const { return has_shadow_[slot]; }
    const std::string &prefix() const { return prefix_; }

    void precompute_adaln(const std::vector<float> *t_emb, float *dst_4xD) const {
        if (!dst_4xD) return;
        float *eff_an1 = dst_4xD + 0u * kDim;
        float *eff_an2 = dst_4xD + 1u * kDim;
        float *eff_fn1 = dst_4xD + 2u * kDim;
        float *eff_fn2 = dst_4xD + 3u * kDim;
        if (has_adaln_ && t_emb && t_emb->size() == 256u) {
            double td[256];
            for (uint32_t k = 0u; k < 256u; ++k) td[k] = static_cast<double>((*t_emb)[k]);
            dit_v3_math::AdalnFusedJob job{
                adaln_w_.data(), adaln_b_.data(), td,
                an1_.data(), an2_.data(), fn1_.data(), fn2_.data(),
                dst_4xD, kDim, 256u
            };
            dit_v3_math::AdalnLightPool8::instance().run(job);
        } else {
            std::memcpy(eff_an1, an1_.data(), kDim * sizeof(float));
            std::memcpy(eff_an2, an2_.data(), kDim * sizeof(float));
            std::memcpy(eff_fn1, fn1_.data(), kDim * sizeof(float));
            std::memcpy(eff_fn2, fn2_.data(), kDim * sizeof(float));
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

    bool forward(const std::vector<float> *x_in, uint32_t M,
                 const float *pe_cs, const std::vector<float> *t_emb,
                 std::vector<float> *x_out, DitBlockV3Stats *stats_out = nullptr,
                 int step_idx = 0, HfDitWorkspaceV3 *ext_ws = nullptr,
                 uint32_t trim_start = 0u, uint32_t trim_end = 0u,
                 bool x_already_on_dsp = false, bool keep_x_on_dsp = false,
                 bool use_f16_mid = false, uint32_t exact_txt = 32u,
                 bool use_prepacked_v = false, uint32_t attn_extra_flags = 0u,
                 uint32_t v7_param3 = 0u) {
        return forward_ext(x_in, M, pe_cs, t_emb, x_out, stats_out, step_idx, ext_ws,
                           trim_start, trim_end, x_already_on_dsp, keep_x_on_dsp,
                           use_f16_mid, exact_txt, use_prepacked_v, attn_extra_flags,
                           v7_param3, nullptr, 0u, 0u);
    }

    bool forward_ext(const std::vector<float> *x_in, uint32_t M,
                     const float *pe_cs, const std::vector<float> *t_emb,
                     std::vector<float> *x_out, DitBlockV3Stats *stats_out = nullptr,
                     int step_idx = 0, HfDitWorkspaceV3 *ext_ws = nullptr,
                     uint32_t trim_start = 0u, uint32_t trim_end = 0u,
                     bool x_already_on_dsp = false, bool keep_x_on_dsp = false,
                     bool use_f16_mid = false, uint32_t exact_txt = 32u,
                     bool use_prepacked_v = false, uint32_t attn_extra_flags = 0u,
                     uint32_t v7_param3 = 0u,
                     const float *precomp_mod = nullptr,
                     uint32_t row_offset = 0u,
                     uint32_t inv_prefix_rows = 0u) {
        if (!backend_) return false;
        if (!x_already_on_dsp && x_in && x_in->size() != static_cast<size_t>(M) * kDim) return false;

        const auto t_all0 = std::chrono::steady_clock::now();
        HfDitWorkspaceV3 *ws = ext_ws ? ext_ws : &owned_ws_;
        if (!ws->ensure(*backend_, M + row_offset, kDim, kFfnH, kHD)) return false;
        uint64_t pe_va = 0u;
        uint32_t pe_size = 0u;
        bool pe_updated = false;
        if (!ws->ensure_pe_uploaded(pe_cs, M, kHD, &pe_va, &pe_size, &pe_updated)) return false;

        const hf_policy_fmt_t pqkv = policy_for_step(MAT_QKV, step_idx);
        const hf_policy_fmt_t pout = policy_for_step(MAT_OUT, step_idx);
        const hf_policy_fmt_t pw1  = policy_for_step(MAT_W1,  step_idx);
        const hf_policy_fmt_t pw3  = policy_for_step(MAT_W3,  step_idx);
        const hf_policy_fmt_t pw2  = policy_for_step(MAT_W2,  step_idx);

        DitBlockV3Stats st{};
        st.pol_qkv = hf_policy_name(pqkv);
        st.pol_out = hf_policy_name(pout);
        st.pol_w1  = hf_policy_name(pw1);
        st.pol_w3  = hf_policy_name(pw3);
        st.pol_w2  = hf_policy_name(pw2);
        st.used_f16_mid = use_f16_mid;
        st.pe_reloaded  = pe_updated;

        const size_t x_off_bytes = static_cast<size_t>(row_offset) * kDim * sizeof(float);
        const uint64_t va_x_base = ws->d_x.dsp_va() + x_off_bytes;
        const size_t sz_md   = static_cast<size_t>(M) * kDim * sizeof(float);
        const size_t sz_qkv  = static_cast<size_t>(M) * (3u * kDim) * sizeof(float);
        uint32_t M_ffn = M;
        uint32_t t0_trim = 0u, t1_trim = M;
        if (trim_end > trim_start && trim_end <= M && (trim_start > 0u || trim_end < M)) {
            t0_trim = trim_start;
            t1_trim = trim_end;
            M_ffn   = trim_end - trim_start;
        }
        const size_t sz_md_ffn = static_cast<size_t>(M_ffn) * kDim * sizeof(float);
        const size_t sz_mid    = static_cast<size_t>(M_ffn) * kFfnH * (use_f16_mid ? 2u : 4u);
        const size_t sz_ffn32  = static_cast<size_t>(M_ffn) * kFfnH * sizeof(float);

        {
            const auto t0 = std::chrono::steady_clock::now();
            float *m_base = static_cast<float *>(ws->d_mod.ptr());
            if (precomp_mod) {
                std::memcpy(m_base, precomp_mod, 4u * kDim * sizeof(float));
            } else {
                precompute_adaln(t_emb, m_base);
            }
            ws->d_mod.sync_to_device();
            st.adaln_host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        if (!x_already_on_dsp && x_in != nullptr) {
            const auto t0 = std::chrono::steady_clock::now();
            if (ws->d_x_dirty_on_dsp && backend_->mode() == BackendMode::FASTRPC_CDSP) {
                hf_op_desc_t dfl{};
                dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
                dfl.op_id = HF_OP_NOP;
                dfl.va_c = ws->d_x.dsp_va();
                dfl.size_c = static_cast<uint32_t>(ws->d_x.size());
                dfl.flags = HF_FLAG_C_IS_F32 | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_B_STATIC;
                hf_op_stats_t sfl{};
                backend_->exec(dfl, sfl);
                ws->d_x_dirty_on_dsp = false;
            }
            std::memcpy(static_cast<uint8_t *>(ws->d_x.ptr()) + x_off_bytes, x_in->data(), sz_md);
            ws->d_x.sync_to_device();
            st.copy_in_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        const uint64_t va_mod0 = ws->d_mod.dsp_va() + 0u * kDim * sizeof(float);
        const uint64_t va_mod1 = ws->d_mod.dsp_va() + 1u * kDim * sizeof(float);
        const uint64_t va_mod2 = ws->d_mod.dsp_va() + 2u * kDim * sizeof(float);
        const uint64_t va_mod3 = ws->d_mod.dsp_va() + 3u * kDim * sizeof(float);
        const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));

        const size_t slice_f16 = (static_cast<size_t>(M) * kDim * 2u + 4095u) & ~static_cast<size_t>(4095u);
        const uint64_t va_q = ws->d_big1.dsp_va() + 0u * slice_f16;
        const uint64_t va_k = ws->d_big1.dsp_va() + 1u * slice_f16;
        const uint64_t va_v = ws->d_big1.dsp_va() + 2u * slice_f16;
        const uint64_t va_o = ws->d_big1.dsp_va() + 3u * slice_f16;

        const bool use_v6_lossless = (M >= 64u && (M % 32u) == 0u);
        const float q_mul = use_v6_lossless
            ? (1.4426950408889634f / std::sqrt(static_cast<float>(kHD)))
            : 1.0f;
        const float eps_1e5 = 1e-5f;
        const float eps_1e6 = 1e-6f;
        const float attn_sc = 1.0f / std::sqrt(static_cast<float>(kHD));

        std::vector<hf_op_desc_t> ops;
        ops.reserve(12u);
        const size_t op_base = (inv_prefix_rows > 0u) ? 1u : 0u;
        if (inv_prefix_rows > 0u) {
            hf_op_desc_t dinv{};
            dinv.magic = HF_ABI_MAGIC; dinv.abi_version = HF_ABI_VERSION;
            dinv.op_id = HF_OP_NOP;
            dinv.va_a   = ws->d_x.dsp_va();
            dinv.size_a = static_cast<uint32_t>(static_cast<size_t>(inv_prefix_rows) * kDim * sizeof(float));
            dinv.flags  = HF_FLAG_A_IS_F32 | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
            ops.push_back(dinv);
        }

        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = HF_OP_DIT_RMSNORM_MOD;
            d.m = M; d.k = kDim;
            std::memcpy(&d.param[0], &eps_1e5, 4);
            d.va_a = va_x_base;          d.size_a = static_cast<uint32_t>(sz_md);
            d.va_b = va_mod0;            d.size_b = sz_mod1;
            d.va_c = ws->d_act.dsp_va(); d.size_c = static_cast<uint32_t>(sz_md);
            d.flags = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 | HF_FLAG_EXT_C_ON_DSP;
            if (x_already_on_dsp) d.flags |= HF_FLAG_EXT_A_ON_DSP;
            ops.push_back(d);
        }

        {
            hf_op_desc_t d{};
            d.m = M;
            d.va_a = ws->d_act.dsp_va();  d.size_a = static_cast<uint32_t>(sz_md);
            d.va_c = ws->d_big0.dsp_va(); d.size_c = static_cast<uint32_t>(sz_qkv);
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 |
                      HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_QKV].bind_to_desc(d, step_idx, *backend_, pqkv);
            if (two_lvl_64_[MAT_QKV]) d.flags |= HF_FLAG_TWO_LVL_64;
            ops.push_back(d);
        }

        const bool do_prepack_v = use_v6_lossless && use_prepacked_v &&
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
            d.flags    = HF_FLAG_A_IS_F32 | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                         (pe_updated ? 0u : HF_FLAG_B_STATIC) |
                         (do_prepack_v ? HF_FLAG_EXT_ATTN_PREPACKED_V : 0u);
            ops.push_back(d);
        }

        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = use_v6_lossless ? HF_OP_ATTN_V6_LOSSLESS : HF_OP_ATTN_FP16_EXACT;
            d.m = M; d.n = M;
            d.param[0] = kHeads; d.param[1] = kHD;
            if (use_v6_lossless) {
                const uint32_t packed_txt = (exact_txt == 0u) ? HF_ATTN_EXACT_TXT_NONE : exact_txt;
                d.param[2] = HF_ATTN_PACK_PARAM2(kHeads, packed_txt);
                d.param[3] = v7_param3;
            } else {
                d.param[2] = kHeads;
                std::memcpy(&d.param[3], &attn_sc, 4);
            }
            d.va_a  = va_q; d.size_a  = static_cast<uint32_t>(slice_f16);
            d.va_b  = va_k; d.size_b  = static_cast<uint32_t>(slice_f16);
            d.va_b2 = va_v; d.size_b2 = static_cast<uint32_t>(slice_f16);
            d.va_c  = va_o; d.size_c  = static_cast<uint32_t>(slice_f16);
            d.flags = HF_FLAG_EXT_SKIP_CACHE_IO | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                      (use_v6_lossless ? (HF_FLAG_EXT_ATTN_EXACT_TXT | attn_extra_flags |
                                          (do_prepack_v ? HF_FLAG_EXT_ATTN_PREPACKED_V : 0u))
                                       : 0u);
            ops.push_back(d);
        }

        {
            hf_op_desc_t d{};
            d.m = M;
            d.va_a = va_o;                d.size_a = static_cast<uint32_t>(slice_f16);
            d.va_c = ws->d_out.dsp_va();  d.size_c = static_cast<uint32_t>(sz_md);
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                      HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_OUT].bind_to_desc(d, step_idx, *backend_, pout);
            if (two_lvl_64_[MAT_OUT]) d.flags |= HF_FLAG_TWO_LVL_64;
            ops.push_back(d);
        }

        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
            d.m = M; d.k = kDim;
            std::memcpy(&d.param[0], &eps_1e5, 4);
            d.param[1] = t0_trim; d.param[2] = t1_trim;
            std::memcpy(&d.param[3], &eps_1e5, 4);
            d.va_a      = ws->d_out.dsp_va(); d.size_a      = static_cast<uint32_t>(sz_md);
            d.va_b      = va_x_base;          d.size_b      = static_cast<uint32_t>(sz_md);
            d.va_c      = va_x_base;          d.size_c      = static_cast<uint32_t>(sz_md);
            d.va_scale  = va_mod1;            d.size_scale  = sz_mod1;
            d.va_scale2 = va_mod2;            d.size_scale2 = sz_mod1;
            d.va_b3     = ws->d_act.dsp_va(); d.size_b3     = static_cast<uint32_t>(sz_md_ffn);
            d.flags     = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 |
                          HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_EXT_FUSE_NEXT_NORM;
            ops.push_back(d);
        }

        const bool can_fuse_op23 = (pw1 == pw3) && dit_v3_math::op23_supports_policy(pw1);
        st.used_op23_fused = can_fuse_op23;
        size_t idx_w2 = 0u, idx_post2 = 0u;
        append_ffn_ops(ops, step_idx, ws, M_ffn, sz_md_ffn, sz_mid, sz_ffn32,
                       ws->d_act.dsp_va(),
                       va_x_base + static_cast<size_t>(t0_trim) * kDim * sizeof(float),
                       va_mod3, sz_mod1, eps_1e5, pw1, pw3, pw2,
                       can_fuse_op23, use_f16_mid, keep_x_on_dsp, idx_w2, idx_post2);

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const auto tb0 = std::chrono::steady_clock::now();
        const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
        st.batch_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        if (rc != 0 || agg.rc != 0) {
            std::fprintf(stderr, "[HF-DIT-V3] Batch failed blk=%s step=%d rc=%d agg.rc=%d fail_op_idx=%u fail_op_id=%u\n",
                         prefix_.c_str(), step_idx, rc, agg.rc, agg.extra[0], agg.extra[1]);
            return false;
        }

        st.n_batch_ops     = static_cast<uint32_t>(ops.size());
        st.norm1_dsp_ms    = static_cast<double>(per_op[op_base + 0u].us_elapsed) / 1000.0;
        st.qkv_dsp_ms      = static_cast<double>(per_op[op_base + 1u].us_elapsed) / 1000.0;
        st.qkv_rope_dsp_ms = static_cast<double>(per_op[op_base + 2u].us_elapsed) / 1000.0;
        st.attn_dsp_ms     = static_cast<double>(per_op[op_base + 3u].us_elapsed) / 1000.0;
        st.out_dsp_ms      = static_cast<double>(per_op[op_base + 4u].us_elapsed) / 1000.0;
        st.post1_n3_dsp_ms = static_cast<double>(per_op[op_base + 5u].us_elapsed) / 1000.0;
        if (can_fuse_op23) {
            st.ffn_fused_dsp_ms = static_cast<double>(per_op[op_base + 6u].us_elapsed) / 1000.0;
            st.route_w13        = per_op[op_base + 6u].route_taken;
            st.op23_pipe_mode   = per_op[op_base + 6u].extra[2];
            st.op23_vtcm_bytes  = per_op[op_base + 6u].extra[3];
        } else {
            st.ffn_fused_dsp_ms = static_cast<double>(
                per_op[op_base + 6u].us_elapsed + per_op[op_base + 7u].us_elapsed + per_op[op_base + 8u].us_elapsed) / 1000.0;
            st.route_w13        = per_op[op_base + 6u].route_taken;
        }
        st.w2_dsp_ms        = static_cast<double>(per_op[idx_w2].us_elapsed) / 1000.0;
        st.post2_dsp_ms     = static_cast<double>(per_op[idx_post2].us_elapsed) / 1000.0;
        st.dsp_core_sum_ms  = static_cast<double>(agg.us_elapsed) / 1000.0;
        st.route_qkv        = per_op[op_base + 1u].route_taken;
        st.attn_br          = per_op[op_base + 3u].extra[0];
        st.attn_ns          = per_op[op_base + 3u].extra[1] & 0xFFFFu;
        st.attn_nz_skipped  = (per_op[op_base + 3u].extra[1] >> 16) & 0xFFFFu;
        st.attn_redo        = per_op[op_base + 3u].extra[2];
        st.attn_exact_txt   = per_op[op_base + 3u].extra[3];
        st.attn_route       = per_op[op_base + 3u].route_taken;
        st.used_prepacked_v = do_prepack_v;
        st.route_out        = per_op[op_base + 4u].route_taken;
        st.route_w2         = per_op[idx_w2].route_taken;
        st.dsp_mhz_x10      = agg.dsp_mhz_x10;
        st.hmx_mhz_x10      = agg.hmx_mhz_x10;

        ws->d_x_dirty_on_dsp = keep_x_on_dsp;

        if (!keep_x_on_dsp && x_out) {
            const auto t0 = std::chrono::steady_clock::now();
            ws->d_x.sync_from_device();
            x_out->resize(static_cast<size_t>(M_ffn) * kDim);
            const float *src = static_cast<const float *>(ws->d_x.ptr()) +
                               static_cast<size_t>(row_offset + t0_trim) * kDim;
            std::memcpy(x_out->data(), src, sz_md_ffn);
            st.copy_out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        st.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
        if (stats_out) *stats_out = st;
        return true;
    }

    bool forward_phase1_attn(const std::vector<float> *x_in, uint32_t M,
                             const float *pe_cs, const std::vector<float> *t_emb,
                             int step_idx, HfDitWorkspaceV3 *ext_ws,
                             bool x_already_on_dsp = false,
                             uint32_t exact_txt = 32u,
                             const float *precomp_mod = nullptr,
                             DitBlockV3Stats *stats_out = nullptr) {
        if (!backend_) return false;
        if (!x_already_on_dsp && (!x_in || x_in->size() != static_cast<size_t>(M) * kDim)) return false;

        const auto t_all0 = std::chrono::steady_clock::now();
        HfDitWorkspaceV3 *ws = ext_ws ? ext_ws : &owned_ws_;
        if (!ws->ensure(*backend_, M, kDim, kFfnH, kHD)) return false;
        uint64_t pe_va = 0u;
        uint32_t pe_size = 0u;
        bool pe_updated = false;
        if (!ws->ensure_pe_uploaded(pe_cs, M, kHD, &pe_va, &pe_size, &pe_updated)) return false;

        const hf_policy_fmt_t pqkv = policy_for_step(MAT_QKV, step_idx);
        const hf_policy_fmt_t pout = policy_for_step(MAT_OUT, step_idx);
        const size_t sz_md  = static_cast<size_t>(M) * kDim * sizeof(float);
        const size_t sz_qkv = static_cast<size_t>(M) * (3u * kDim) * sizeof(float);

        float *m_base = static_cast<float *>(ws->d_mod.ptr());
        if (precomp_mod) std::memcpy(m_base, precomp_mod, 4u * kDim * sizeof(float));
        else             precompute_adaln(t_emb, m_base);
        ws->d_mod.sync_to_device();

        if (!x_already_on_dsp) {
            if (ws->d_x_dirty_on_dsp && backend_->mode() == BackendMode::FASTRPC_CDSP) {
                hf_op_desc_t dfl{};
                dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
                dfl.op_id = HF_OP_NOP;
                dfl.va_c = ws->d_x.dsp_va();
                dfl.size_c = static_cast<uint32_t>(ws->d_x.size());
                dfl.flags = HF_FLAG_C_IS_F32 | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_B_STATIC;
                hf_op_stats_t sfl{};
                backend_->exec(dfl, sfl);
                ws->d_x_dirty_on_dsp = false;
            }
            std::memcpy(ws->d_x.ptr(), x_in->data(), sz_md);
            ws->d_x.sync_to_device();
        }

        const uint64_t va_mod0 = ws->d_mod.dsp_va() + 0u * kDim * sizeof(float);
        const uint64_t va_mod1 = ws->d_mod.dsp_va() + 1u * kDim * sizeof(float);
        const uint64_t va_mod2 = ws->d_mod.dsp_va() + 2u * kDim * sizeof(float);
        const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));

        const size_t slice_f16 = (static_cast<size_t>(M) * kDim * 2u + 4095u) & ~static_cast<size_t>(4095u);
        const uint64_t va_q = ws->d_big1.dsp_va() + 0u * slice_f16;
        const uint64_t va_k = ws->d_big1.dsp_va() + 1u * slice_f16;
        const uint64_t va_v = ws->d_big1.dsp_va() + 2u * slice_f16;
        const uint64_t va_o = ws->d_big1.dsp_va() + 3u * slice_f16;

        const bool use_v6_lossless = (M >= 64u && (M % 32u) == 0u);
        const float q_mul = use_v6_lossless ? (1.4426950408889634f / std::sqrt(static_cast<float>(kHD))) : 1.0f;
        const float eps_1e5 = 1e-5f, eps_1e6 = 1e-6f;
        const float attn_sc = 1.0f / std::sqrt(static_cast<float>(kHD));

        std::vector<hf_op_desc_t> ops;
        ops.reserve(6u);
        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = HF_OP_DIT_RMSNORM_MOD;
            d.m = M; d.k = kDim;
            std::memcpy(&d.param[0], &eps_1e5, 4);
            d.va_a = ws->d_x.dsp_va();   d.size_a = static_cast<uint32_t>(sz_md);
            d.va_b = va_mod0;            d.size_b = sz_mod1;
            d.va_c = ws->d_act.dsp_va(); d.size_c = static_cast<uint32_t>(sz_md);
            d.flags = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 | HF_FLAG_EXT_C_ON_DSP;
            if (x_already_on_dsp) d.flags |= HF_FLAG_EXT_A_ON_DSP;
            ops.push_back(d);
        }
        {
            hf_op_desc_t d{};
            d.m = M;
            d.va_a = ws->d_act.dsp_va();  d.size_a = static_cast<uint32_t>(sz_md);
            d.va_c = ws->d_big0.dsp_va(); d.size_c = static_cast<uint32_t>(sz_qkv);
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 |
                      HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_QKV].bind_to_desc(d, step_idx, *backend_, pqkv);
            if (two_lvl_64_[MAT_QKV]) d.flags |= HF_FLAG_TWO_LVL_64;
            ops.push_back(d);
        }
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
            d.flags    = HF_FLAG_A_IS_F32 | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                         (pe_updated ? 0u : HF_FLAG_B_STATIC);
            ops.push_back(d);
        }
        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = use_v6_lossless ? HF_OP_ATTN_V6_LOSSLESS : HF_OP_ATTN_FP16_EXACT;
            d.m = M; d.n = M;
            d.param[0] = kHeads; d.param[1] = kHD;
            if (use_v6_lossless) {
                const uint32_t packed_txt = (exact_txt == 0u) ? HF_ATTN_EXACT_TXT_NONE : exact_txt;
                d.param[2] = HF_ATTN_PACK_PARAM2(kHeads, packed_txt);
                d.param[3] = 0u;
            } else {
                d.param[2] = kHeads;
                std::memcpy(&d.param[3], &attn_sc, 4);
            }
            d.va_a  = va_q; d.size_a  = static_cast<uint32_t>(slice_f16);
            d.va_b  = va_k; d.size_b  = static_cast<uint32_t>(slice_f16);
            d.va_b2 = va_v; d.size_b2 = static_cast<uint32_t>(slice_f16);
            d.va_c  = va_o; d.size_c  = static_cast<uint32_t>(slice_f16);
            d.flags = HF_FLAG_EXT_SKIP_CACHE_IO | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                      (use_v6_lossless ? HF_FLAG_EXT_ATTN_EXACT_TXT : 0u);
            ops.push_back(d);
        }
        {
            hf_op_desc_t d{};
            d.m = M;
            d.va_a = va_o;               d.size_a = static_cast<uint32_t>(slice_f16);
            d.va_c = ws->d_out.dsp_va(); d.size_c = static_cast<uint32_t>(sz_md);
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                      HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_OUT].bind_to_desc(d, step_idx, *backend_, pout);
            if (two_lvl_64_[MAT_OUT]) d.flags |= HF_FLAG_TWO_LVL_64;
            ops.push_back(d);
        }
        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
            d.m = M; d.k = kDim;
            std::memcpy(&d.param[0], &eps_1e5, 4);
            d.param[1] = 0u; d.param[2] = M;
            std::memcpy(&d.param[3], &eps_1e5, 4);
            d.va_a      = ws->d_out.dsp_va(); d.size_a      = static_cast<uint32_t>(sz_md);
            d.va_b      = ws->d_x.dsp_va();   d.size_b      = static_cast<uint32_t>(sz_md);
            d.va_c      = ws->d_x.dsp_va();   d.size_c      = static_cast<uint32_t>(sz_md);
            d.va_scale  = va_mod1;            d.size_scale  = sz_mod1;
            d.va_scale2 = va_mod2;            d.size_scale2 = sz_mod1;
            d.va_b3     = ws->d_act.dsp_va(); d.size_b3     = static_cast<uint32_t>(sz_md);
            d.flags     = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 |
                          HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_EXT_FUSE_NEXT_NORM;
            ops.push_back(d);
        }

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
        if (rc != 0 || agg.rc != 0) return false;
        ws->d_x_dirty_on_dsp = true;
        if (stats_out) {
            *stats_out = DitBlockV3Stats{};
            stats_out->norm1_dsp_ms    = static_cast<double>(per_op[0].us_elapsed) / 1000.0;
            stats_out->qkv_dsp_ms      = static_cast<double>(per_op[1].us_elapsed) / 1000.0;
            stats_out->qkv_rope_dsp_ms = static_cast<double>(per_op[2].us_elapsed) / 1000.0;
            stats_out->attn_dsp_ms     = static_cast<double>(per_op[3].us_elapsed) / 1000.0;
            stats_out->attn_redo       = per_op[3].extra[2];
            stats_out->out_dsp_ms      = static_cast<double>(per_op[4].us_elapsed) / 1000.0;
            stats_out->post1_n3_dsp_ms = static_cast<double>(per_op[5].us_elapsed) / 1000.0;
            stats_out->dsp_core_sum_ms = static_cast<double>(agg.us_elapsed) / 1000.0;
            stats_out->total_ms        = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_all0).count();
        }
        return true;
    }

    bool forward_phase2_ffn_strip(uint32_t row_begin, uint32_t row_end,
                                  uint32_t strip_idx, uint32_t num_strips,
                                  int step_idx, HfDitWorkspaceV3 *ext_ws,
                                  float *strip_out_f32,
                                  DitBlockV3Stats *stats_out = nullptr,
                                  bool use_f16_mid = false) {
        if (!backend_ || !strip_out_f32 || row_end <= row_begin) return false;
        HfDitWorkspaceV3 *ws = ext_ws ? ext_ws : &owned_ws_;
        const uint32_t Ms = row_end - row_begin;
        const size_t row_off_bytes = static_cast<size_t>(row_begin) * kDim * sizeof(float);
        const size_t sz_md_s       = static_cast<size_t>(Ms) * kDim * sizeof(float);
        const size_t sz_mid_s      = static_cast<size_t>(Ms) * kFfnH * (use_f16_mid ? 2u : 4u);
        const size_t sz_ffn32_s    = static_cast<size_t>(Ms) * kFfnH * sizeof(float);

        const hf_policy_fmt_t pw1 = policy_for_step(MAT_W1, step_idx);
        const hf_policy_fmt_t pw3 = policy_for_step(MAT_W3, step_idx);
        const hf_policy_fmt_t pw2 = policy_for_step(MAT_W2, step_idx);
        const bool can_fuse_op23  = (pw1 == pw3) && dit_v3_math::op23_supports_policy(pw1);

        const uint64_t va_mod3 = ws->d_mod.dsp_va() + 3u * kDim * sizeof(float);
        const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));
        const float eps_1e5 = 1e-5f;

        std::vector<hf_op_desc_t> ops;
        ops.reserve(5u);
        size_t idx_w2 = 0u, idx_post2 = 0u;
        append_ffn_ops(ops, step_idx, ws, Ms, sz_md_s, sz_mid_s, sz_ffn32_s,
                       ws->d_act.dsp_va() + row_off_bytes,
                       ws->d_x.dsp_va() + row_off_bytes,
                       va_mod3, sz_mod1, eps_1e5, pw1, pw3, pw2,
                       can_fuse_op23, use_f16_mid, false, idx_w2, idx_post2);

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
        if (rc != 0 || agg.rc != 0) return false;

        ws->d_x.sync_from_device();
        const float *src = static_cast<const float *>(ws->d_x.ptr()) + static_cast<size_t>(row_begin) * kDim;
        std::memcpy(strip_out_f32, src, sz_md_s);
        if (strip_idx + 1u >= num_strips) ws->d_x_dirty_on_dsp = false;

        if (stats_out) {
            if (can_fuse_op23) stats_out->ffn_fused_dsp_ms += static_cast<double>(per_op[0].us_elapsed) / 1000.0;
            else               stats_out->ffn_fused_dsp_ms += static_cast<double>(per_op[0].us_elapsed + per_op[1].us_elapsed + per_op[2].us_elapsed) / 1000.0;
            stats_out->w2_dsp_ms       += static_cast<double>(per_op[idx_w2].us_elapsed) / 1000.0;
            stats_out->post2_dsp_ms    += static_cast<double>(per_op[idx_post2].us_elapsed) / 1000.0;
            stats_out->dsp_core_sum_ms += static_cast<double>(agg.us_elapsed) / 1000.0;
        }
        return true;
    }

    bool forward_phase1_qkv_strip(uint32_t row_begin, uint32_t row_end,
                                  uint32_t strip_idx, const float *x_strip_f32,
                                  uint32_t M_full, const std::vector<float> *t_emb,
                                  int step_idx, HfDitWorkspaceV3 *ext_ws,
                                  const float *precomp_mod = nullptr,
                                  DitBlockV3Stats *stats_out = nullptr) {
        if (!backend_ || !x_strip_f32 || row_end <= row_begin || row_end > M_full) return false;
        HfDitWorkspaceV3 *ws = ext_ws ? ext_ws : &owned_ws_;
        if (strip_idx == 0u) {
            if (!ws->ensure(*backend_, M_full, kDim, kFfnH, kHD)) return false;
            float *m_base = static_cast<float *>(ws->d_mod.ptr());
            if (precomp_mod) std::memcpy(m_base, precomp_mod, 4u * kDim * sizeof(float));
            else             precompute_adaln(t_emb, m_base);
            ws->d_mod.sync_to_device();

            if (ws->d_x_dirty_on_dsp && backend_->mode() == BackendMode::FASTRPC_CDSP) {
                hf_op_desc_t dfl{};
                dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
                dfl.op_id = HF_OP_NOP;
                dfl.va_c = ws->d_x.dsp_va();
                dfl.size_c = static_cast<uint32_t>(ws->d_x.size());
                dfl.flags = HF_FLAG_C_IS_F32 | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_B_STATIC;
                hf_op_stats_t sfl{};
                backend_->exec(dfl, sfl);
                ws->d_x_dirty_on_dsp = false;
            }
        }

        const uint32_t Ms = row_end - row_begin;
        const size_t x_off_b   = static_cast<size_t>(row_begin) * kDim * sizeof(float);
        const size_t sz_md_s   = static_cast<size_t>(Ms) * kDim * sizeof(float);
        const size_t qkv_off_b = static_cast<size_t>(row_begin) * (3u * kDim) * sizeof(float);
        const size_t sz_qkv_s  = static_cast<size_t>(Ms) * (3u * kDim) * sizeof(float);

        std::memcpy(static_cast<uint8_t *>(ws->d_x.ptr()) + x_off_b, x_strip_f32, sz_md_s);
        ws->d_x.sync_to_device();

        const hf_policy_fmt_t pqkv = policy_for_step(MAT_QKV, step_idx);
        const uint64_t va_mod0 = ws->d_mod.dsp_va();
        const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));
        const float eps_1e5 = 1e-5f;

        std::vector<hf_op_desc_t> ops;
        ops.reserve(2u);
        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = HF_OP_DIT_RMSNORM_MOD;
            d.m = Ms; d.k = kDim;
            std::memcpy(&d.param[0], &eps_1e5, 4);
            d.va_a = ws->d_x.dsp_va() + x_off_b;   d.size_a = static_cast<uint32_t>(sz_md_s);
            d.va_b = va_mod0;                      d.size_b = sz_mod1;
            d.va_c = ws->d_act.dsp_va() + x_off_b; d.size_c = static_cast<uint32_t>(sz_md_s);

            d.flags = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 | HF_FLAG_EXT_C_ON_DSP;
            ops.push_back(d);
        }
        {
            hf_op_desc_t d{};
            d.m = Ms;
            d.va_a = ws->d_act.dsp_va() + x_off_b;    d.size_a = static_cast<uint32_t>(sz_md_s);
            d.va_c = ws->d_big0.dsp_va() + qkv_off_b; d.size_c = static_cast<uint32_t>(sz_qkv_s);
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 |
                      HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_QKV].bind_to_desc(d, step_idx, *backend_, pqkv);
            if (two_lvl_64_[MAT_QKV]) d.flags |= HF_FLAG_TWO_LVL_64;
            ops.push_back(d);
        }

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
        if (rc != 0 || agg.rc != 0) return false;

        if (stats_out) {
            if (strip_idx == 0u) *stats_out = DitBlockV3Stats{};
            stats_out->norm1_dsp_ms    += static_cast<double>(per_op[0].us_elapsed) / 1000.0;
            stats_out->qkv_dsp_ms      += static_cast<double>(per_op[1].us_elapsed) / 1000.0;
            stats_out->dsp_core_sum_ms += static_cast<double>(agg.us_elapsed) / 1000.0;
        }
        return true;
    }

    bool forward_phase2_global_attn_and_ffn(uint32_t M_full, const float *pe_cs,
                                            int step_idx, HfDitWorkspaceV3 *ext_ws,
                                            std::vector<float> *x_out,
                                            DitBlockV3Stats *stats_out = nullptr,
                                            uint32_t trim_start = 0u, uint32_t trim_end = 0u,
                                            bool keep_x_on_dsp = false,
                                            bool use_f16_mid = false,
                                            uint32_t exact_txt = 32u,
                                            bool stop_before_ffn = false) {
        if (!backend_) return false;
        HfDitWorkspaceV3 *ws = ext_ws ? ext_ws : &owned_ws_;
        uint64_t pe_va = 0u;
        uint32_t pe_size = 0u;
        bool pe_updated = false;
        if (!ws->ensure_pe_uploaded(pe_cs, M_full, kHD, &pe_va, &pe_size, &pe_updated)) return false;

        const hf_policy_fmt_t pout = policy_for_step(MAT_OUT, step_idx);
        const hf_policy_fmt_t pw1  = policy_for_step(MAT_W1,  step_idx);
        const hf_policy_fmt_t pw3  = policy_for_step(MAT_W3,  step_idx);
        const hf_policy_fmt_t pw2  = policy_for_step(MAT_W2,  step_idx);

        const size_t sz_md  = static_cast<size_t>(M_full) * kDim * sizeof(float);
        const size_t sz_qkv = static_cast<size_t>(M_full) * (3u * kDim) * sizeof(float);
        uint32_t M_ffn = M_full, t0_trim = 0u, t1_trim = M_full;
        if (trim_end > trim_start && trim_end <= M_full && (trim_start > 0u || trim_end < M_full)) {
            t0_trim = trim_start;
            t1_trim = trim_end;
            M_ffn   = trim_end - trim_start;
        }
        const size_t sz_md_ffn = static_cast<size_t>(M_ffn) * kDim * sizeof(float);
        const size_t sz_mid    = static_cast<size_t>(M_ffn) * kFfnH * (use_f16_mid ? 2u : 4u);
        const size_t sz_ffn32  = static_cast<size_t>(M_ffn) * kFfnH * sizeof(float);

        const uint64_t va_mod1 = ws->d_mod.dsp_va() + 1u * kDim * sizeof(float);
        const uint64_t va_mod2 = ws->d_mod.dsp_va() + 2u * kDim * sizeof(float);
        const uint64_t va_mod3 = ws->d_mod.dsp_va() + 3u * kDim * sizeof(float);
        const uint32_t sz_mod1 = static_cast<uint32_t>(kDim * sizeof(float));

        const size_t slice_f16 = (static_cast<size_t>(M_full) * kDim * 2u + 4095u) & ~static_cast<size_t>(4095u);
        const uint64_t va_q = ws->d_big1.dsp_va() + 0u * slice_f16;
        const uint64_t va_k = ws->d_big1.dsp_va() + 1u * slice_f16;
        const uint64_t va_v = ws->d_big1.dsp_va() + 2u * slice_f16;
        const uint64_t va_o = ws->d_big1.dsp_va() + 3u * slice_f16;

        const bool use_v6_lossless = (M_full >= 64u && (M_full % 32u) == 0u);
        const float q_mul = use_v6_lossless ? (1.4426950408889634f / std::sqrt(static_cast<float>(kHD))) : 1.0f;
        const float eps_1e5 = 1e-5f, eps_1e6 = 1e-6f;
        const float attn_sc = 1.0f / std::sqrt(static_cast<float>(kHD));

        std::vector<hf_op_desc_t> ops;
        ops.reserve(10u);
        {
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
            d.flags    = HF_FLAG_A_IS_F32 | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                         (pe_updated ? 0u : HF_FLAG_B_STATIC);
            ops.push_back(d);
        }
        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = use_v6_lossless ? HF_OP_ATTN_V6_LOSSLESS : HF_OP_ATTN_FP16_EXACT;
            d.m = M_full; d.n = M_full;
            d.param[0] = kHeads; d.param[1] = kHD;
            if (use_v6_lossless) {
                const uint32_t packed_txt = (exact_txt == 0u) ? HF_ATTN_EXACT_TXT_NONE : exact_txt;
                d.param[2] = HF_ATTN_PACK_PARAM2(kHeads, packed_txt);
                d.param[3] = 0u;
            } else {
                d.param[2] = kHeads;
                std::memcpy(&d.param[3], &attn_sc, 4);
            }
            d.va_a  = va_q; d.size_a  = static_cast<uint32_t>(slice_f16);
            d.va_b  = va_k; d.size_b  = static_cast<uint32_t>(slice_f16);
            d.va_b2 = va_v; d.size_b2 = static_cast<uint32_t>(slice_f16);
            d.va_c  = va_o; d.size_c  = static_cast<uint32_t>(slice_f16);
            d.flags = HF_FLAG_EXT_SKIP_CACHE_IO | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                      (use_v6_lossless ? HF_FLAG_EXT_ATTN_EXACT_TXT : 0u);
            ops.push_back(d);
        }
        {
            hf_op_desc_t d{};
            d.m = M_full;
            d.va_a = va_o;               d.size_a = static_cast<uint32_t>(slice_f16);
            d.va_c = ws->d_out.dsp_va(); d.size_c = static_cast<uint32_t>(sz_md);
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_C_IS_F32 |
                      HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_OUT].bind_to_desc(d, step_idx, *backend_, pout);
            if (two_lvl_64_[MAT_OUT]) d.flags |= HF_FLAG_TWO_LVL_64;
            ops.push_back(d);
        }
        {
            hf_op_desc_t d{};
            d.magic = HF_ABI_MAGIC; d.abi_version = HF_ABI_VERSION;
            d.op_id = HF_OP_DIT_POSTNORM_RES_ADD;
            d.m = M_full; d.k = kDim;
            std::memcpy(&d.param[0], &eps_1e5, 4);
            d.param[1] = t0_trim; d.param[2] = t1_trim;
            std::memcpy(&d.param[3], &eps_1e5, 4);
            d.va_a      = ws->d_out.dsp_va(); d.size_a      = static_cast<uint32_t>(sz_md);
            d.va_b      = ws->d_x.dsp_va();   d.size_b      = static_cast<uint32_t>(sz_md);
            d.va_c      = ws->d_x.dsp_va();   d.size_c      = static_cast<uint32_t>(sz_md);
            d.va_scale  = va_mod1;            d.size_scale  = sz_mod1;
            d.va_scale2 = va_mod2;            d.size_scale2 = sz_mod1;
            d.va_b3     = ws->d_act.dsp_va(); d.size_b3     = static_cast<uint32_t>(sz_md_ffn);
            d.flags     = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 |
                          HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_EXT_FUSE_NEXT_NORM;
            ops.push_back(d);
        }

        const bool can_fuse_op23 = (pw1 == pw3) && dit_v3_math::op23_supports_policy(pw1);
        size_t idx_w2 = 0u, idx_post2 = 0u;
        if (!stop_before_ffn) {
            append_ffn_ops(ops, step_idx, ws, M_ffn, sz_md_ffn, sz_mid, sz_ffn32,
                           ws->d_act.dsp_va(),
                           ws->d_x.dsp_va() + static_cast<size_t>(t0_trim) * kDim * sizeof(float),
                           va_mod3, sz_mod1, eps_1e5, pw1, pw3, pw2,
                           can_fuse_op23, use_f16_mid, keep_x_on_dsp, idx_w2, idx_post2);
        }

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const int rc = backend_->exec_batch_detailed(ops, per_op, &agg);
        if (rc != 0 || agg.rc != 0) return false;

        ws->d_x_dirty_on_dsp = stop_before_ffn ? true : keep_x_on_dsp;
        if (!stop_before_ffn && !keep_x_on_dsp && x_out) {
            ws->d_x.sync_from_device();
            x_out->resize(static_cast<size_t>(M_ffn) * kDim);
            const float *src = static_cast<const float *>(ws->d_x.ptr()) + static_cast<size_t>(t0_trim) * kDim;
            std::memcpy(x_out->data(), src, sz_md_ffn);
        }

        if (stats_out) {
            stats_out->qkv_rope_dsp_ms = static_cast<double>(per_op[0].us_elapsed) / 1000.0;
            stats_out->attn_dsp_ms     = static_cast<double>(per_op[1].us_elapsed) / 1000.0;
            stats_out->attn_redo       = per_op[1].extra[2];
            stats_out->out_dsp_ms      = static_cast<double>(per_op[2].us_elapsed) / 1000.0;
            stats_out->post1_n3_dsp_ms = static_cast<double>(per_op[3].us_elapsed) / 1000.0;
            if (!stop_before_ffn) {
                if (can_fuse_op23) stats_out->ffn_fused_dsp_ms = static_cast<double>(per_op[4].us_elapsed) / 1000.0;
                else               stats_out->ffn_fused_dsp_ms = static_cast<double>(per_op[4].us_elapsed + per_op[5].us_elapsed + per_op[6].us_elapsed) / 1000.0;
                stats_out->w2_dsp_ms    = static_cast<double>(per_op[idx_w2].us_elapsed) / 1000.0;
                stats_out->post2_dsp_ms = static_cast<double>(per_op[idx_post2].us_elapsed) / 1000.0;
            }
            stats_out->dsp_core_sum_ms += static_cast<double>(agg.us_elapsed) / 1000.0;
        }
        return true;
    }

private:
    void append_ffn_ops(std::vector<hf_op_desc_t> &ops, int step_idx, HfDitWorkspaceV3 *ws,
                        uint32_t M_ffn, size_t sz_md_ffn, size_t sz_mid, size_t sz_ffn32,
                        uint64_t va_act_in, uint64_t va_x_ffn,
                        uint64_t va_mod3, uint32_t sz_mod1, float eps_1e5,
                        hf_policy_fmt_t pw1, hf_policy_fmt_t pw3, hf_policy_fmt_t pw2,
                        bool can_fuse_op23, bool use_f16_mid, bool keep_x_on_dsp,
                        size_t &idx_w2_out, size_t &idx_post2_out) const {
        if (can_fuse_op23) {
            hf_op_desc_t d{};
            d.op_id = HF_OP_FFN_GATE_UP_FUSED;
            d.m = M_ffn;
            d.va_a = va_act_in;           d.size_a = static_cast<uint32_t>(sz_md_ffn);
            d.va_c = ws->d_big0.dsp_va(); d.size_c = static_cast<uint32_t>(sz_mid);
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_A_IS_F32 |
                      (use_f16_mid ? 0u : HF_FLAG_C_IS_F32) |
                      HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_W1].bind_to_desc(d, step_idx, *backend_, pw1);
            if (two_lvl_64_[MAT_W1]) d.flags |= HF_FLAG_TWO_LVL_64;
            const auto &b3 = bundles_[MAT_W3];
            const bool u3s = b3.uses_shadow(step_idx, pw3);
            const HfDmaBuffer &w3_w  = u3s ? b3.s0_w        : b3.w;
            const HfDmaBuffer &w3_s  = u3s ? b3.s0_scale    : b3.scale;
            const HfDmaBuffer &w3_ws = u3s ? b3.s0_wsum     : b3.wsum;
            const HfDmaBuffer &w3_lt = u3s ? b3.s0_lut      : b3.lut;
            const HfDmaBuffer &w3_fl = u3s ? b3.s0_inv_fold : b3.inv_fold;
            d.va_b3 = w3_w.dsp_va(); d.size_b3 = static_cast<uint32_t>(w3_w.size());
            if (w3_s.valid())  { d.va_scale3 = w3_s.dsp_va();  d.size_scale3 = static_cast<uint32_t>(w3_s.size()); }
            if (w3_ws.valid()) { d.va_b2     = w3_ws.dsp_va(); d.size_b2     = static_cast<uint32_t>(w3_ws.size()); }
            if (w3_lt.valid()) { d.va_scale2 = w3_lt.dsp_va(); d.size_scale2 = static_cast<uint32_t>(w3_lt.size()); }
            if (w3_fl.valid()) { d.va_fold2  = w3_fl.dsp_va(); d.size_fold2  = static_cast<uint32_t>(w3_fl.size()); }
            uint32_t w3_flags = 0u;
            if (two_lvl_64_[MAT_W3]) w3_flags |= HF_FLAG_TWO_LVL_64;
            if (w3_fl.valid())       w3_flags |= HF_FLAG_HAS_FOLD;
            d.param[0] = w3_flags;
            d.param[1] = 3u;
            ops.push_back(d);
        } else {
            hf_op_desc_t dw1{};
            dw1.m = M_ffn;
            dw1.va_a = va_act_in;           dw1.size_a = static_cast<uint32_t>(sz_md_ffn);
            dw1.va_c = ws->d_big0.dsp_va(); dw1.size_c = static_cast<uint32_t>(sz_ffn32);
            dw1.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 |
                        HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_W1].bind_to_desc(dw1, step_idx, *backend_, pw1);
            if (two_lvl_64_[MAT_W1]) dw1.flags |= HF_FLAG_TWO_LVL_64;
            ops.push_back(dw1);

            hf_op_desc_t dw3{};
            dw3.m = M_ffn;
            dw3.va_a = va_act_in;           dw3.size_a = static_cast<uint32_t>(sz_md_ffn);
            dw3.va_c = ws->d_big1.dsp_va(); dw3.size_c = static_cast<uint32_t>(sz_ffn32);
            dw3.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 |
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

        idx_w2_out = ops.size();
        {
            const bool w2_in_f16 = can_fuse_op23 && use_f16_mid;
            hf_op_desc_t d{};
            d.m = M_ffn;
            d.va_a = ws->d_big0.dsp_va(); d.size_a = static_cast<uint32_t>(w2_in_f16 ? sz_mid : sz_ffn32);
            d.va_c = ws->d_out.dsp_va();  d.size_c = static_cast<uint32_t>(sz_md_ffn);
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
                      (w2_in_f16 ? 0u : HF_FLAG_A_IS_F32) | HF_FLAG_C_IS_F32 |
                      HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            bundles_[MAT_W2].bind_to_desc(d, step_idx, *backend_, pw2);
            if (two_lvl_64_[MAT_W2]) d.flags |= HF_FLAG_TWO_LVL_64;
            ops.push_back(d);
        }

        idx_post2_out = ops.size();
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
            ops.push_back(d);
        }
    }

    HfFastRpcBackend                               *backend_   = nullptr;
    HfModelLoader                                   loader_;
    HfDitWorkspaceV3                                owned_ws_;
    HfDmaBuffer                                     d_qn_, d_kn_;
    std::string                                     prefix_;
    int                                             block_id_  = -1;
    bool                                            has_adaln_ = false;
    std::vector<float>                              an1_, an2_, fn1_, fn2_, qn_, kn_, adaln_w_, adaln_b_, mod_tmp_;
    std::array<hf_policy_fmt_t, MAT_COUNT>          pol_base_{};
    std::array<std::array<hf_policy_fmt_t, 5>, MAT_COUNT> pol_by_step_{};
    std::array<bool, MAT_COUNT>                     two_lvl_64_{};
    std::array<bool, MAT_COUNT>                     has_shadow_{};
    std::array<HeteroMatrixBundle, MAT_COUNT>       bundles_{};
};

}

#endif
