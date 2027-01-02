#ifndef HF_RESIDENT_RUNTIME_V5P1_H
#define HF_RESIDENT_RUNTIME_V5P1_H
#ifndef HF_RESIDENT_RUNTIME_V5_H
#  define HF_RESIDENT_RUNTIME_V5_H
#endif
#ifndef HF_RESIDENT_RUNTIME_V4_H
#  define HF_RESIDENT_RUNTIME_V4_H
#endif

#include "hf_wire_v5.h"
#include "hf_cluster_spec_v5p5.h"
#include "hf_tcp_transport_v5p1.h"
#include "hf_spsc_ring_v5p1.h"
#include "hf_zero_bubble_planner_v5.h"
#include "daemon_stream_patch.h"
#include "hf_dit_strip_runner_v5p1.h"
#include "hf_sa_ode.h"
#include "hf_imggen_boundary_v5.h"
#include "hf_reconcile.h"
#include "hf_cpu_affinity_v5p2.h"
#include "hf_host_hotpath_neon_v5p2.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace hf {

#ifndef HF_CLUSTER_ENGINE_H
struct ClusterCuts {
    uint32_t c0           = 10u;
    uint32_t c1           = 20u;
    uint32_t c2           = 27u;
    uint32_t total_blocks = kImgGenTotalBlocks;
    uint32_t c3           = kImgGenTotalBlocks;
    uint16_t world_size   = 4u;
    std::array<uint32_t, kClusterMaxRanks - 1u> cuts_ext = {
        10u, 20u, 27u, kImgGenTotalBlocks, kImgGenTotalBlocks, kImgGenTotalBlocks,
        kImgGenTotalBlocks, kImgGenTotalBlocks, kImgGenTotalBlocks, kImgGenTotalBlocks,
        kImgGenTotalBlocks, kImgGenTotalBlocks, kImgGenTotalBlocks, kImgGenTotalBlocks,
        kImgGenTotalBlocks
    };

    uint16_t final_rank() const {
        return (world_size > 0u) ? static_cast<uint16_t>(world_size - 1u) : 0u;
    }

    void set_cut(uint32_t idx, uint32_t v) {
        if (idx < cuts_ext.size()) cuts_ext[idx] = v;
        switch (idx) {
            case 0u: c0 = v; break;
            case 1u: c1 = v; break;
            case 2u: c2 = v; break;
            case 3u: c3 = v; break;
            default: break;
        }
    }

    uint32_t cut_at(uint32_t idx) const {
        switch (idx) {
            case 0u: return c0;
            case 1u: return c1;
            case 2u: return c2;
            case 3u: return c3;
            default: return (idx < cuts_ext.size()) ? cuts_ext[idx] : total_blocks;
        }
    }

    bool valid() const {
        if (world_size < kClusterMinRanks || world_size > kClusterMaxRanks) return false;
        if (total_blocks < static_cast<uint32_t>(world_size)) return false;
        uint32_t prev = 0u;
        for (uint32_t i = 0u; i + 1u < static_cast<uint32_t>(world_size); ++i) {
            const uint32_t ci = cut_at(i);
            if (ci <= prev || ci >= total_blocks) return false;
            prev = ci;
        }
        return true;
    }

    uint32_t rank_begin(uint32_t rank) const {
        if (rank == 0u) return 0u;
        if (rank < static_cast<uint32_t>(world_size)) return cut_at(rank - 1u);
        return total_blocks;
    }

    uint32_t rank_end(uint32_t rank) const {
        if (rank + 1u < static_cast<uint32_t>(world_size)) return cut_at(rank);
        return total_blocks;
    }

    static ClusterCuts from_cluster_spec(const ClusterSpec &spec) {
        ClusterCuts c{};
        c.total_blocks = spec.total_blocks;
        c.world_size   = spec.world_size;
        c.cuts_ext.fill(spec.total_blocks);
        for (uint32_t i = 0u; i < spec.cuts.size(); ++i) {
            c.set_cut(i, spec.cuts[i]);
        }
        return c;
    }
};
#endif

struct CdspVaBudget {
    static constexpr uint64_t kCdspVaHardLimitBytes = 3231962890ULL;
    static constexpr uint64_t kV81SafeTargetBytes   = 2684354560ULL;

    uint32_t rank                    = 0u;
    uint64_t dit_weights_bytes       = 0u;
    uint64_t dit_workspace_bytes     = 0u;
    uint64_t te_stream_pool_bytes    = 0u;
    uint64_t vae_cdsp_bytes          = 0u;
    uint64_t fastrpc_overhead_bytes  = 32ULL * 1024ULL * 1024ULL;

    uint64_t total_bytes() const {
        return dit_weights_bytes + dit_workspace_bytes + te_stream_pool_bytes +
               vae_cdsp_bytes + fastrpc_overhead_bytes;
    }
    double total_mib() const { return static_cast<double>(total_bytes()) / 1048576.0; }
    double total_gib() const { return static_cast<double>(total_bytes()) / 1073741824.0; }
    double headroom_mib() const {
        return static_cast<double>(kCdspVaHardLimitBytes - std::min(total_bytes(), kCdspVaHardLimitBytes)) / 1048576.0;
    }
    bool within_hard_limit() const { return total_bytes() < kCdspVaHardLimitBytes; }
    bool within_v81_target() const { return total_bytes() < kV81SafeTargetBytes; }
};

struct ReadyWorkItem {
    uint32_t                 step       = 0u;
    uint32_t                 img        = 0u;
    std::vector<float>       x_pred;
    const std::vector<float> *x_pred_ref = nullptr;
    const std::vector<float> &view() const { return x_pred_ref ? *x_pred_ref : x_pred; }
};

class FifoReadyQueue {
public:
    bool push(ReadyWorkItem item) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (aborted_ || closed_) return false;
            q_.push_back(std::move(item));
        }
        cv_.notify_one();
        return true;
    }

    bool pop(ReadyWorkItem &out, uint64_t *wait_us_out = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!aborted_ && !closed_ && q_.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            cv_.wait(lk, [&]() { return aborted_ || closed_ || !q_.empty(); });
            if (!aborted_ && !q_.empty() && wait_us_out) {
                *wait_us_out += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count());
            }
        }
        if (aborted_ || q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    void abort() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            aborted_ = true;
        }
        cv_.notify_all();
    }

private:
    std::mutex                mu_;
    std::condition_variable   cv_;
    std::deque<ReadyWorkItem> q_;
    bool                      closed_  = false;
    bool                      aborted_ = false;
};

inline uint32_t choose_zero_bubble_in_flight(uint32_t total_imgs, uint32_t B_per_batch,
                                             uint32_t requested_w, uint32_t world_size = 4u) {
    if (requested_w > 0u) {
        return std::clamp<uint32_t>(requested_w, 1u, total_imgs);
    }
    const uint32_t eff_p = std::clamp<uint32_t>(world_size, kClusterMinRanks, kClusterMaxRanks);
    const uint32_t max_direct = eff_p * 2u;
    if (total_imgs <= max_direct) {
        return std::max<uint32_t>(total_imgs, std::min<uint32_t>(B_per_batch, total_imgs));
    }

    const uint32_t w_lo = eff_p + 1u;
    const uint32_t w_hi = eff_p * 2u;
    for (uint32_t w = std::min<uint32_t>(w_lo + 1u, w_hi); w <= w_hi; ++w) {
        if ((total_imgs % w) == 0u) return w;
    }
    if ((total_imgs % w_lo) == 0u) return w_lo;
    uint32_t best_w = w_lo;
    uint32_t best_rem = 0u;
    for (uint32_t w = w_lo; w <= w_hi; ++w) {
        const uint32_t rem = total_imgs % w;
        if (rem >= eff_p && rem > best_rem) {
            best_rem = rem;
            best_w   = w;
        }
    }
    return best_w;
}

template <typename T>
class SingleSlotQueue {
public:
    explicit SingleSlotQueue(size_t max_depth = 2u) : max_depth_(std::max<size_t>(1u, max_depth)) {}

    bool push(T item) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_empty_.wait(lk, [&]() { return aborted_ || closed_ || q_.size() < max_depth_; });
        if (aborted_ || closed_) return false;
        q_.push_back(std::move(item));
        cv_full_.notify_one();
        return true;
    }

    bool pop(T &out, uint64_t *wait_us_out = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!aborted_ && !closed_ && q_.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            cv_full_.wait(lk, [&]() { return aborted_ || closed_ || !q_.empty(); });
            if (!aborted_ && !q_.empty() && wait_us_out) {
                *wait_us_out += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count());
            }
        }
        if (aborted_ || q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        cv_empty_.notify_one();
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_full_.notify_all();
        cv_empty_.notify_all();
    }

    void abort() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            aborted_ = true;
        }
        cv_full_.notify_all();
        cv_empty_.notify_all();
    }

    bool empty() {
        std::lock_guard<std::mutex> lk(mu_);
        return q_.empty();
    }

private:
    size_t                  max_depth_ = 2u;
    std::mutex              mu_;
    std::condition_variable cv_full_;
    std::condition_variable cv_empty_;
    std::deque<T>           q_;
    bool                    closed_  = false;
    bool                    aborted_ = false;
};

class AsyncStepAdalnCache {
public:
    AsyncStepAdalnCache() = default;
    ~AsyncStepAdalnCache() { join(); }

    void start_precompute(const std::vector<std::unique_ptr<HfResidentBlockV5>> &blocks,
                          uint32_t b0, uint32_t first_active_b, uint32_t b1,
                          const std::vector<StepMetaWire> &step_metas) {
        join();
        const size_t n_steps = step_metas.size();
        const size_t n_blks  = (b1 > b0) ? static_cast<size_t>(b1 - b0) : 0u;
        n_steps_ = n_steps;
        n_blks_  = n_blks;
        if (n_steps == 0u || n_blks == 0u || blocks.empty()) return;

        const size_t tot = n_steps * n_blks;
        bufs_.resize(tot);
        ready_ = std::make_unique<std::atomic<uint8_t>[]>(tot);
        for (size_t i = 0u; i < tot; ++i) {
            ready_[i].store(0u, std::memory_order_relaxed);
            bufs_[i].resize(4u * HfResidentBlockV5::kDim);
        }
        stop_.store(false, std::memory_order_relaxed);

        thr_ = std::thread([this, &blocks, b0, first_active_b, b1, step_metas]() {
            cpu_aff::pin_this_thread(cpu_aff::ThreadRole::ADALN_PRECOMP, 0u);
            for (size_t s = 0u; s < n_steps_; ++s) {
                if (stop_.load(std::memory_order_relaxed)) return;
                const std::vector<float> te(step_metas[s].t_emb, step_metas[s].t_emb + 256u);
                for (uint32_t b = first_active_b; b < b1; ++b) {
                    if (stop_.load(std::memory_order_relaxed)) return;
                    const size_t bi  = static_cast<size_t>(b - b0);
                    const size_t idx = s * n_blks_ + bi;
                    blocks[bi]->precompute_adaln_st(&te, bufs_[idx].data());
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        ready_[idx].store(1u, std::memory_order_release);
                    }
                    cv_.notify_all();
                }
            }
        });
    }

    const float *get(uint32_t step, uint32_t blk_local_idx) {
        if (step >= n_steps_ || blk_local_idx >= n_blks_ || !ready_) return nullptr;
        const size_t idx = static_cast<size_t>(step) * n_blks_ + blk_local_idx;
        if (ready_[idx].load(std::memory_order_acquire) != 0u) {
            return bufs_[idx].data();
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return ready_[idx].load(std::memory_order_acquire) != 0u || stop_.load(std::memory_order_relaxed); });
        return (ready_[idx].load(std::memory_order_acquire) != 0u) ? bufs_[idx].data() : nullptr;
    }

    void join() {
        stop_.store(true, std::memory_order_relaxed);
        cv_.notify_all();
        if (thr_.joinable()) thr_.join();
    }

private:
    size_t                               n_steps_ = 0u;
    size_t                               n_blks_  = 0u;
    std::vector<std::vector<float>>      bufs_;
    std::unique_ptr<std::atomic<uint8_t>[]> ready_;
    std::mutex                           mu_;
    std::condition_variable              cv_;
    std::atomic<bool>                    stop_{false};
    std::thread                          thr_;
};

class AsyncGpuVaeQueue {
public:
    struct DecodeItem {
        uint32_t           image_id         = 0u;
        uint32_t           h_lat            = 128u;
        uint32_t           w_lat            = 128u;
        double             delay_ms         = 0.0;
        std::vector<float> latent;
        bool               dit_still_active = false;
    };

    struct DecodeResult {
        uint32_t             image_id   = 0u;
        double               wall_ms    = 0.0;
        std::vector<float>   rgb_chw;
        std::vector<uint8_t> rgb_chw_u8;
        bool                 is_u8      = false;
        bool                 ok         = false;
    };

    using DecodeFn   = std::function<bool(const DecodeItem &, std::vector<float> &)>;
    using DecodeU8Fn = std::function<bool(const DecodeItem &, std::vector<uint8_t> &)>;

    AsyncGpuVaeQueue() = default;
    ~AsyncGpuVaeQueue() { stop(); }

    void start(DecodeFn fn, DecodeU8Fn fn_u8 = nullptr) {
        stop();
        fn_    = std::move(fn);
        fn_u8_ = std::move(fn_u8);
        stop_flag_.store(false);
        thr_ = std::thread([this]() { run_loop(); });
    }

    void set_prefer_u8_mode(bool en) {
        prefer_u8_.store(en && static_cast<bool>(fn_u8_), std::memory_order_release);
    }

    void release_drain_window() {
        bool wake_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (vae_sched_ == hf::v7_tail::V7VaeSchedule::DRAIN && !vae_release_gate_) {
                vae_release_gate_ = true;
                ++drain_release_events_;
                wake_now = !in_q_.empty();
            }
        }
        if (wake_now) cv_in_.notify_one();
    }

    void notify_dit_complete() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            dit_active_.store(false, std::memory_order_release);
            vae_release_gate_ = true;
        }
        cv_in_.notify_all();
    }

    void begin_job_overlap(uint32_t total_images) {
        std::lock_guard<std::mutex> lk(mu_);
        dit_active_.store(total_images > 1u, std::memory_order_release);
        vae_sched_ = hf::v7_tail::parse_v7_vae_schedule_env();
        vae_release_gate_ = (total_images <= 1u) || (vae_sched_ == hf::v7_tail::V7VaeSchedule::IMMEDIATE);
    }

    uint64_t drain_release_events() const {
        std::lock_guard<std::mutex> lk(mu_);
        return drain_release_events_;
    }

    uint64_t staged_holds_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return staged_holds_count_;
    }

    using OnDecodedFn = std::function<void(DecodeResult &&)>;

    void set_on_decoded(OnDecodedFn cb) {
        std::lock_guard<std::mutex> lk(mu_);
        on_decoded_ = std::move(cb);
    }

    void submit(DecodeItem item) {
        bool wake_now = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++in_flight_;
            if (!vae_release_gate_) ++staged_holds_count_;
            in_q_.push_back(std::move(item));
            wake_now = vae_release_gate_;
        }
        if (wake_now) cv_in_.notify_one();
    }

    void wait_all(std::vector<DecodeResult> &results_out) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            dit_active_.store(false, std::memory_order_release);
            vae_release_gate_ = true;
        }
        cv_in_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return in_flight_ == 0u; });
        results_out = std::move(done_);
        done_.clear();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_flag_.store(true);
            dit_active_.store(false, std::memory_order_release);
            vae_release_gate_ = true;
        }
        cv_in_.notify_all();
        if (thr_.joinable()) thr_.join();
        in_q_.clear();
        done_.clear();
        in_flight_ = 0u;
    }

private:
    void run_loop() {

        if (cpu_aff::vae_tail_fix_enabled()) {
            (void)cpu_aff::restore_allowed_mask_unconditional();
        } else {
            (void)cpu_aff::pin_this_thread(cpu_aff::ThreadRole::VAE_WORKER, 0u);
            (void)cpu_aff::set_thread_background_nice(4);
        }
        for (;;) {
            DecodeItem it{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_in_.wait(lk, [&]() {
                    return stop_flag_.load() || (!in_q_.empty() && vae_release_gate_);
                });
                if (stop_flag_.load() && in_q_.empty()) return;
                if (!vae_release_gate_ && !stop_flag_.load()) continue;
                it = std::move(in_q_.front());
                in_q_.pop_front();

                if (!dit_active_.load(std::memory_order_acquire)) {
                    it.dit_still_active = false;
                }
            }
            DecodeResult res{};
            res.image_id = it.image_id;
            const auto t0 = std::chrono::steady_clock::now();
            if (prefer_u8_.load(std::memory_order_acquire) && fn_u8_) {
                res.is_u8 = true;
                res.ok    = fn_u8_(it, res.rgb_chw_u8);
            } else {
                res.is_u8 = false;
                res.ok    = fn_ ? fn_(it, res.rgb_chw) : false;
            }
            { std::vector<float>().swap(it.latent); }
            res.wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            OnDecodedFn cb;
            {
                std::lock_guard<std::mutex> lk(mu_);
                cb = on_decoded_;
            }
            if (cb) {
                DecodeResult meta{};
                meta.image_id = res.image_id;
                meta.ok       = res.ok;
                meta.wall_ms  = res.wall_ms;
                cb(std::move(res));
                std::lock_guard<std::mutex> lk(mu_);
                done_.push_back(std::move(meta));
                if (in_flight_ > 0u) --in_flight_;
                if (in_flight_ == 0u) cv_done_.notify_all();
            } else {
                std::lock_guard<std::mutex> lk(mu_);
                done_.push_back(std::move(res));
                if (in_flight_ > 0u) --in_flight_;
                if (in_flight_ == 0u) cv_done_.notify_all();
            }
        }
    }

    DecodeFn                 fn_;
    DecodeU8Fn               fn_u8_;
    OnDecodedFn              on_decoded_;
    std::atomic<bool>        prefer_u8_{false};
    std::atomic<bool>        dit_active_{false};
    std::atomic<bool>        stop_flag_{false};
    mutable std::mutex       mu_;
    std::condition_variable  cv_in_;
    std::condition_variable  cv_done_;
    std::deque<DecodeItem>   in_q_;
    std::vector<DecodeResult>done_;
    uint32_t                 in_flight_            = 0u;
    hf::v7_tail::V7VaeSchedule vae_sched_          = hf::v7_tail::V7VaeSchedule::DRAIN;
    bool                     vae_release_gate_     = true;
    uint64_t                 drain_release_events_ = 0u;
    uint64_t                 staged_holds_count_   = 0u;
    std::thread              thr_;
};

struct SaOdeImageState {
    std::vector<float>               x_state;
    std::vector<float>               x_pred;
    hotpath_v5p2::SaOdeRingStateV5p2 ring;

    void init(std::vector<float> noise) {
        ring.init_from(noise.data(), noise.size());
        x_state = ring.x_state;
        x_pred  = std::move(noise);
    }

    void apply_velocity(uint32_t step, const std::vector<float> &vel,
                        const SaOdeConfig &ocfg,
                        const std::vector<double> &sigmas,
                        const std::vector<double> &lambdas) {
        const size_t N = x_pred.size();
        const double sig_i = sigmas[step];
        const double sig_n = sigmas[step + 1u];
        float *den_slot = ring.push_slot();
        hotpath_v5p2::sa_ode_denoised_neon_f64w(x_pred.data(), vel.data(), sig_i, den_slot, N);

        const int max_used_order = std::max(ocfg.predictor_order, ocfg.corrector_order);
        const int cur_hist = static_cast<int>(std::min<uint32_t>(ring.ring_count, static_cast<uint32_t>(max_used_order)));
        int pred_ord = std::min(ocfg.predictor_order, cur_hist);
        int corr_ord = (step == 0u || sig_n == 0.0) ? 0 : std::min(ocfg.corrector_order, cur_hist);
        pred_ord = std::min(pred_ord, static_cast<int>(sigmas.size()) - 2 - static_cast<int>(step));
        corr_ord = std::min(corr_ord, static_cast<int>(sigmas.size()) - 1 - static_cast<int>(step));

        if (corr_ord <= 0) {
            hotpath_v5p2::stream_copy_f32_neon(x_state.data(), x_pred.data(), N);
        } else {
            std::vector<double> cur_lam(static_cast<size_t>(corr_ord));
            for (int j = 0; j < corr_ord; ++j) {
                cur_lam[static_cast<size_t>(j)] =
                    lambdas[step - static_cast<uint32_t>(corr_ord) + 1u + static_cast<uint32_t>(j)];
            }
            const auto bc = sa_ode_b_coeffs(sig_i, cur_lam, lambdas[step - 1u], lambdas[step], false, true);
            const double ratio = sig_i / sigmas[step - 1u];
            const float *ptrs[4] = {};
            for (int j = 0; j < corr_ord; ++j) {
                ptrs[j] = ring.recent_ptr(static_cast<uint32_t>(corr_ord), static_cast<uint32_t>(j));
            }
            hotpath_v5p2::sa_ode_linear_combine_neon_f64w(
                x_state.data(), ratio, ptrs, bc.data(), corr_ord, x_state.data(), N);
        }
        if (sig_n == 0.0) {
            hotpath_v5p2::stream_copy_f32_neon(x_pred.data(), ring.recent_ptr(1u, 0u), N);
        } else {
            std::vector<double> cur_lam(static_cast<size_t>(pred_ord));
            for (int j = 0; j < pred_ord; ++j) {
                cur_lam[static_cast<size_t>(j)] =
                    lambdas[step - static_cast<uint32_t>(pred_ord) + 1u + static_cast<uint32_t>(j)];
            }
            const auto bp = sa_ode_b_coeffs(sig_n, cur_lam, lambdas[step], lambdas[step + 1u], false, false);
            const double ratio = sig_n / sig_i;
            const float *ptrs[4] = {};
            for (int j = 0; j < pred_ord; ++j) {
                ptrs[j] = ring.recent_ptr(static_cast<uint32_t>(pred_ord), static_cast<uint32_t>(j));
            }
            hotpath_v5p2::sa_ode_linear_combine_neon_f64w(
                x_state.data(), ratio, ptrs, bp.data(), pred_ord, x_pred.data(), N);
        }
    }
};

struct ResidentClusterContext {
    uint16_t                                       world_size = 4u;
    uint16_t                                       rank       = 0u;
    uint16_t                                       hub_rank   = 1u;
    int                                            hub_rank2  = -1;
    uint16_t                                       te_rank    = 1u;
    ClusterSpec                                    cluster_spec{};
    ClusterCuts                                    cuts{10u, 20u, 27u, 34u};

    uint16_t final_rank() const {
        return (world_size > 0u) ? static_cast<uint16_t>(world_size - 1u) : 0u;
    }
    bool                                           host_ref      = false;
    bool                                           vae_on_gpu    = true;
    uint32_t                                       requests_served = 0u;
    double                                         cold_mesh_init_ms    = 0.0;
    double                                         cold_weights_load_ms = 0.0;
    CdspVaBudget                                   va_budget{};

    HfFastRpcBackend                               backend;
    ImgGenEmbedders                                embedders;
    ImgGenContextRefinerHost                       cr_host;
    bool                                           cr_on_host_cpu = false;
    ImgGenFinalLayer                               final_layer;
    std::vector<std::unique_ptr<HfResidentBlockV5>>blocks;
    ActiveDitWorkspace                             shared_ws;
    std::vector<float>                             cached_rope_cs;
    uint32_t                                       cached_rope_h = 0u, cached_rope_w = 0u;
    uint32_t                                       cached_rope_txt = 0u, cached_rope_img_pad = 0u;
    AsyncGpuVaeQueue                               async_vae;

    void ensure_rope(uint32_t h_lat, uint32_t w_lat, uint32_t n_txt_pad, uint32_t n_img_pad_extra) {
        const size_t exp_elems = static_cast<size_t>(
            n_txt_pad + (h_lat / 2u) * (w_lat / 2u) + n_img_pad_extra) * 128u;
        if (cached_rope_cs.size() != exp_elems || cached_rope_h != h_lat || cached_rope_w != w_lat ||
            cached_rope_txt != n_txt_pad || cached_rope_img_pad != n_img_pad_extra) {
            bnd_math::build_imggen_rope3d(static_cast<int>(h_lat), static_cast<int>(w_lat), 2,
                                          static_cast<int>(n_txt_pad), static_cast<int>(n_img_pad_extra),
                                          cached_rope_cs);
            cached_rope_h       = h_lat;
            cached_rope_w       = w_lat;
            cached_rope_txt     = n_txt_pad;
            cached_rope_img_pad = n_img_pad_extra;
        }
    }

    void release_all() {
        async_vae.stop();
        cr_host.unload();
        cr_on_host_cpu = false;
        for (auto &b : blocks) { if (b) b->unload(); }
        blocks.clear();
        shared_ws.release();
    }
};

struct AsyncTxFrame {
    uint16_t              dst_rank       = 0u;
    HfWireMsgType         msg_type       = HF_WIRE_MSG_ACT_FRAME;
    uint32_t              step_idx       = 0u;
    uint32_t              image_id       = 0u;
    uint32_t              block_id       = 0u;
    uint32_t              rows           = 0u;
    uint32_t              cols           = 0u;
    uint32_t              chrms_txt_rows = 32u;
    uint32_t              wire_chunks    = 1u;
    HfWireEncoding        enc            = HF_WIRE_ENC_FP16_OUTLIER_F32;
    bool                  is_x16         = false;
    bool                  is_bf16        = false;
    std::vector<float>    data;
    std::vector<uint16_t> data_u16;
};

struct AsyncRxFrame {
    HfWireHeader          hdr{};
    bool                  is_bf16 = false;
    std::vector<float>    data;
    std::vector<uint16_t> data_u16;
};

struct RawEncodedRxFrame {
    HfWireHeader             hdr{};
    WireHotBufferPool::Lease payload_lease;
    size_t                   payload_len = 0u;
    std::vector<uint8_t>     payload;
};

class RecycleFloatVecPool {
public:
    RecycleFloatVecPool(size_t max_slots = 16u, size_t prefault_elems = 0u)
        : max_slots_(std::max<size_t>(2u, max_slots)) {
        if (prefault_elems > 0u) {
            prefault(std::min<size_t>(max_slots_, 4u), prefault_elems);
        }
    }

    static RecycleFloatVecPool &global() {
        static RecycleFloatVecPool g_pool(32u, 0u);
        return g_pool;
    }

    void prefault(size_t count, size_t elems) {
        if (elems == 0u || count == 0u) return;
        std::lock_guard<std::mutex> lk(mu_);
        size_t have = 0u;
        for (const auto &v : pool_) {
            if (v.capacity() >= elems) ++have;
        }
        const size_t target = std::min<size_t>(count, max_slots_);
        while (have < target && pool_.size() < max_slots_) {
            std::vector<float> v(elems, 0.0f);
            pool_.push_back(std::move(v));
            ++have;
        }
    }

    std::vector<float> acquire(size_t elems) {
        std::vector<float> out;
        {
            std::lock_guard<std::mutex> lk(mu_);

            int best_i = -1;
            size_t best_cap = SIZE_MAX;
            for (size_t i = 0u; i < pool_.size(); ++i) {
                const size_t cap = pool_[i].capacity();
                if (cap >= elems && cap < best_cap) {
                    best_cap = cap;
                    best_i   = static_cast<int>(i);
                }
            }
            if (best_i >= 0) {
                out = std::move(pool_[static_cast<size_t>(best_i)]);
                pool_[static_cast<size_t>(best_i)] = std::move(pool_.back());
                pool_.pop_back();
            } else if (!pool_.empty()) {
                out = std::move(pool_.back());
                pool_.pop_back();
            }
        }
        if (out.size() != elems) out.resize(elems);
        return out;
    }

    void recycle(std::vector<float> &&v) {
        if (v.capacity() == 0u) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (pool_.size() < max_slots_) {
            pool_.push_back(std::move(v));
        } else {

            size_t min_i = 0u;
            for (size_t i = 1u; i < pool_.size(); ++i) {
                if (pool_[i].capacity() < pool_[min_i].capacity()) min_i = i;
            }
            if (v.capacity() > pool_[min_i].capacity()) {
                pool_[min_i] = std::move(v);
            }
        }
    }

private:
    size_t                          max_slots_ = 16u;
    std::mutex                      mu_;
    std::vector<std::vector<float>> pool_;
};

class RecycleU16VecPool {
public:
    explicit RecycleU16VecPool(size_t max_slots = 12u)
        : max_slots_(std::max<size_t>(2u, max_slots)) {}

    static RecycleU16VecPool &global() {
        static RecycleU16VecPool g_pool(32u);
        return g_pool;
    }

    void prefault(size_t count, size_t elems) {
        if (elems == 0u || count == 0u) return;
        std::lock_guard<std::mutex> lk(mu_);
        size_t have = 0u;
        for (const auto &v : pool_) {
            if (v.capacity() >= elems) ++have;
        }
        const size_t target = std::min<size_t>(count, max_slots_);
        while (have < target && pool_.size() < max_slots_) {
            std::vector<uint16_t> v(elems, 0u);
            pool_.push_back(std::move(v));
            ++have;
        }
    }

    std::vector<uint16_t> acquire(size_t elems) {
        std::vector<uint16_t> out;
        {
            std::lock_guard<std::mutex> lk(mu_);
            int best_i = -1;
            size_t best_cap = SIZE_MAX;
            for (size_t i = 0u; i < pool_.size(); ++i) {
                const size_t cap = pool_[i].capacity();
                if (cap >= elems && cap < best_cap) {
                    best_cap = cap;
                    best_i   = static_cast<int>(i);
                }
            }
            if (best_i >= 0) {
                out = std::move(pool_[static_cast<size_t>(best_i)]);
                pool_[static_cast<size_t>(best_i)] = std::move(pool_.back());
                pool_.pop_back();
            } else if (!pool_.empty()) {
                out = std::move(pool_.back());
                pool_.pop_back();
            }
        }
        if (out.size() != elems) out.resize(elems);
        return out;
    }

    void recycle(std::vector<uint16_t> &&v) {
        if (v.capacity() == 0u) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (pool_.size() < max_slots_) {
            pool_.push_back(std::move(v));
        } else {
            size_t min_i = 0u;
            for (size_t i = 1u; i < pool_.size(); ++i) {
                if (pool_[i].capacity() < pool_[min_i].capacity()) min_i = i;
            }
            if (v.capacity() > pool_[min_i].capacity()) {
                pool_[min_i] = std::move(v);
            }
        }
    }

private:
    size_t                             max_slots_ = 4u;
    std::mutex                         mu_;
    std::vector<std::vector<uint16_t>> pool_;
};

inline void convert_x16_to_f32_wire_pool(float *dst, const uint16_t *src16, size_t n, bool is_bf16) {
    if (!dst || !src16 || n == 0u) return;
    if (n < 65536u) {
        if (is_bf16) dit_v6x::convert_bf16_to_f32(dst, src16, n);
        else         dit_v6x::convert_f16_to_f32(dst, src16, n);
        return;
    }
    auto &pool = wire_fast::FastWirePool::tx_pool();
    const uint32_t nth = std::min<uint32_t>(wire_fast::FastWirePool::active_threads(), pool.num_threads());
    pool.parallel_run(nth, [&](uint32_t tid) {
        const size_t blk = n / 32u;
        const size_t i0 = ((blk * tid) / nth) * 32u;
        const size_t i1 = (tid + 1u == nth) ? n : (((blk * (tid + 1u)) / nth) * 32u);
        if (i1 > i0) {
            if (is_bf16) dit_v6x::convert_bf16_to_f32(dst + i0, src16 + i0, i1 - i0);
            else         dit_v6x::convert_f16_to_f32(dst + i0, src16 + i0, i1 - i0);
        }
    });
}

inline uint32_t count_nonfinite_u16_range(const uint16_t *src, size_t i0, size_t i1, uint16_t exp_mask) noexcept {
    uint32_t bad = 0u;
    size_t i = i0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint16x8_t vmask = vdupq_n_u16(exp_mask);
    for (; i + 32u <= i1; i += 32u) {
        const uint16x8_t m0 = vceqq_u16(vandq_u16(vld1q_u16(src + i +  0u), vmask), vmask);
        const uint16x8_t m1 = vceqq_u16(vandq_u16(vld1q_u16(src + i +  8u), vmask), vmask);
        const uint16x8_t m2 = vceqq_u16(vandq_u16(vld1q_u16(src + i + 16u), vmask), vmask);
        const uint16x8_t m3 = vceqq_u16(vandq_u16(vld1q_u16(src + i + 24u), vmask), vmask);
        const uint16x8_t any = vorrq_u16(vorrq_u16(m0, m1), vorrq_u16(m2, m3));
        if (HF_WF_UNLIKELY(vmaxvq_u16(any) != 0u)) {
            for (size_t k = 0u; k < 32u; ++k) {
                bad += ((src[i + k] & exp_mask) == exp_mask) ? 1u : 0u;
            }
        }
    }
#endif
    for (; i < i1; ++i) {
        bad += ((src[i] & exp_mask) == exp_mask) ? 1u : 0u;
    }
    return bad;
}

inline uint32_t count_nonfinite_f32_range(const float *src, size_t i0, size_t i1) noexcept {
    uint32_t bad = 0u;
    size_t i = i0;
    const uint32_t *uptr = reinterpret_cast<const uint32_t *>(src);
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t vmask = vdupq_n_u32(0x7F800000u);
    for (; i + 16u <= i1; i += 16u) {
        const uint32x4_t m0 = vceqq_u32(vandq_u32(vld1q_u32(uptr + i +  0u), vmask), vmask);
        const uint32x4_t m1 = vceqq_u32(vandq_u32(vld1q_u32(uptr + i +  4u), vmask), vmask);
        const uint32x4_t m2 = vceqq_u32(vandq_u32(vld1q_u32(uptr + i +  8u), vmask), vmask);
        const uint32x4_t m3 = vceqq_u32(vandq_u32(vld1q_u32(uptr + i + 12u), vmask), vmask);
        const uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
        if (HF_WF_UNLIKELY(vmaxvq_u32(any) != 0u)) {
            for (size_t k = 0u; k < 16u; ++k) {
                bad += ((uptr[i + k] & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
            }
        }
    }
#endif
    for (; i < i1; ++i) {
        bad += ((uptr[i] & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
    }
    return bad;
}

inline uint32_t count_nonfinite_u16_parallel(const uint16_t *src, size_t n, bool is_bf16) {
    if (!src || n == 0u) return 0u;
    const uint16_t exp_mask = is_bf16 ? 0x7F80u : 0x7C00u;
    if (n < 65536u) return count_nonfinite_u16_range(src, 0u, n, exp_mask);
    auto &pool = wire_fast::FastWirePool::tx_pool();
    const uint32_t nth = std::min<uint32_t>(wire_fast::FastWirePool::active_threads(), pool.num_threads());
    std::atomic<uint32_t> tot{0u};
    pool.parallel_run(nth, [&](uint32_t tid) {
        const size_t blk = n / 32u;
        const size_t i0 = ((blk * tid) / nth) * 32u;
        const size_t i1 = (tid + 1u == nth) ? n : (((blk * (tid + 1u)) / nth) * 32u);
        const uint32_t loc = count_nonfinite_u16_range(src, i0, i1, exp_mask);
        if (loc > 0u) tot.fetch_add(loc, std::memory_order_relaxed);
    });
    return tot.load(std::memory_order_relaxed);
}

inline uint32_t count_nonfinite_f32_parallel(const float *src, size_t n) {
    if (!src || n == 0u) return 0u;
    if (n < 65536u) return count_nonfinite_f32_range(src, 0u, n);
    auto &pool = wire_fast::FastWirePool::tx_pool();
    const uint32_t nth = std::min<uint32_t>(wire_fast::FastWirePool::active_threads(), pool.num_threads());
    std::atomic<uint32_t> tot{0u};
    pool.parallel_run(nth, [&](uint32_t tid) {
        const size_t blk = n / 16u;
        const size_t i0 = ((blk * tid) / nth) * 16u;
        const size_t i1 = (tid + 1u == nth) ? n : (((blk * (tid + 1u)) / nth) * 16u);
        const uint32_t loc = count_nonfinite_f32_range(src, i0, i1);
        if (loc > 0u) tot.fetch_add(loc, std::memory_order_relaxed);
    });
    return tot.load(std::memory_order_relaxed);
}

struct TimeIntervalUs {
    int64_t t0 = 0;
    int64_t t1 = 0;
};

inline std::vector<TimeIntervalUs> merge_time_intervals(std::vector<TimeIntervalUs> ivs) {
    if (ivs.empty()) return ivs;
    std::sort(ivs.begin(), ivs.end(), [](const TimeIntervalUs &a, const TimeIntervalUs &b) {
        return (a.t0 != b.t0) ? (a.t0 < b.t0) : (a.t1 < b.t1);
    });
    std::vector<TimeIntervalUs> out;
    out.reserve(ivs.size());
    for (const auto &iv : ivs) {
        if (iv.t1 <= iv.t0) continue;
        if (out.empty() || iv.t0 > out.back().t1) {
            out.push_back(iv);
        } else if (iv.t1 > out.back().t1) {
            out.back().t1 = iv.t1;
        }
    }
    return out;
}

inline double compute_interval_overlap_ms(const std::vector<TimeIntervalUs> &a_raw,
                                          const std::vector<TimeIntervalUs> &b_raw) {
    if (a_raw.empty() || b_raw.empty()) return 0.0;
    const auto a = merge_time_intervals(a_raw);
    const auto b = merge_time_intervals(b_raw);
    size_t i = 0u, j = 0u;
    int64_t ov_us = 0;
    while (i < a.size() && j < b.size()) {
        const int64_t lo = std::max(a[i].t0, b[j].t0);
        const int64_t hi = std::min(a[i].t1, b[j].t1);
        if (hi > lo) ov_us += (hi - lo);
        if (a[i].t1 < b[j].t1) ++i;
        else ++j;
    }
    return static_cast<double>(ov_us) / 1000.0;
}

inline double compute_interval_union_ms(const std::vector<TimeIntervalUs> &raw) {
    const auto m = merge_time_intervals(raw);
    int64_t tot = 0;
    for (const auto &iv : m) tot += (iv.t1 - iv.t0);
    return static_cast<double>(tot) / 1000.0;
}

inline bool v6_bubble_crush_enabled() {
    if (const char *ev = std::getenv("HF_V6_BUBBLE_CRUSH")) {
        return !(ev[0] == '0');
    }
    return true;
}

inline bool v6_async_final_layer_enabled() {
    if (!v6_bubble_crush_enabled()) return false;
    if (const char *ev = std::getenv("HF_ASYNC_FINAL_LAYER")) {
        return !(ev[0] == '0');
    }
    return true;
}

inline HfWireEncoding v6_latent_wire_encoding() {
    if (!v6_bubble_crush_enabled()) return HF_WIRE_ENC_FP32_EXACT;
    if (const char *ev = std::getenv("HF_LATENT_WIRE_FP32")) {
        if (ev[0] == '1') return HF_WIRE_ENC_FP32_EXACT;
    }

    return HF_WIRE_ENC_FP16_OUTLIER_F32;
}

inline std::atomic<int> &exp5_b4_auto_strips_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}
inline void set_b4_auto_strips_override(int mode) {
    exp5_b4_auto_strips_override_slot().store(mode, std::memory_order_release);
}

inline std::atomic<int> &exp5_s1_wire_chunks_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}
inline void set_s1_wire_chunks_override(int k) {
    exp5_s1_wire_chunks_override_slot().store(k, std::memory_order_release);
}

inline std::atomic<int> &exp5_async_tx_b4_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}
inline void set_async_tx_b4_override(int mode) {
    exp5_async_tx_b4_override_slot().store(mode, std::memory_order_release);
}
inline bool async_tx_b4_enabled() {
    const int ov = exp5_async_tx_b4_override_slot().load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_EXP5_ASYNC_TX_B4");
    return !(e && e[0] == '0');
}

inline bool async_tx_b1_enabled() {
    const char *e = std::getenv("HF_EXP5_ASYNC_TX_B1");
    if (e) return (e[0] != '0');
    return async_tx_b4_enabled();
}

inline std::atomic<int> &exp5_os2_fast_guard_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}
inline void set_os2_fast_guard_override(int mode) {
    exp5_os2_fast_guard_override_slot().store(mode, std::memory_order_release);
}
inline bool os2_fast_guard_enabled() {
    const int ov = exp5_os2_fast_guard_override_slot().load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_EXP5_OS2_FAST_GUARD");
    return !(e && e[0] == '0');
}

inline uint32_t resolve_w2c04_multi_strip_mode(uint32_t req_strips, uint32_t M_full = 4128u) {
    (void)M_full;
    if (req_strips > 0u) return req_strips;
    const int ov = exp5_b4_auto_strips_override_slot().load(std::memory_order_acquire);
    if (ov == 1 || ov == 2 || ov == 4 || ov == 8 || ov == 21 || ov == 41 || ov == 42) {
        return static_cast<uint32_t>(ov);
    }

    uint32_t mode = 2u;
    if (const char *ev = std::getenv("HF_B4_AUTO_STRIPS")) {
        const int v = std::atoi(ev);
        if (v == 1 || v == 2 || v == 4 || v == 8 || v == 21 || v == 41 || v == 42) {
            mode = static_cast<uint32_t>(v);
        }
    }
    return mode;
}

inline std::vector<uint32_t> plan_spd05_step_strips(uint32_t req_strips, uint32_t M_full,
                                                    uint32_t total_imgs, uint32_t in_flight_w,
                                                    uint32_t steps, uint32_t world_size = 4u) {
    (void)in_flight_w;
    (void)world_size;
    const uint32_t ns = std::max<uint32_t>(1u, steps);
    const bool can_s2 = (M_full >= 64u) && ((M_full % 32u) == 0u);
    const bool can_s4 = (M_full >= 128u) && ((M_full % 32u) == 0u);
    std::vector<uint32_t> out(ns, 1u);

    if (total_imgs <= 1u && req_strips == 0u) {
        uint32_t b1_s = zb::choose_optimal_strips_32(M_full);
        if (v6_bubble_crush_enabled() && M_full >= 4000u) {
            b1_s = 4u;
        }
        const char *overlap = std::getenv("HF_W4_STRIP_OVERLAP");
        if ((!overlap || overlap[0] != '0') && world_size == 4u && steps == 5u &&
            v6_bubble_crush_enabled() && M_full >= 3072u && M_full % 32u == 0u) b1_s = 5u;
        if (const char *ev1 = std::getenv("HF_B1_AUTO_STRIPS")) {
            const int v1 = std::atoi(ev1);
            if (v1 == 1 || v1 == 2 || v1 == 4 || v1 == 5 || v1 == 8 || v1 == 16) b1_s = static_cast<uint32_t>(v1);
        }
        const auto sp = plan_token_strips(M_full, b1_s);
        out.assign(ns, static_cast<uint32_t>(sp.size()));
        return out;
    }
    const uint32_t mode = (total_imgs <= 1u) ? req_strips : resolve_w2c04_multi_strip_mode(req_strips, M_full);
    if (mode == 41u) {

        return out;
    }
    if (mode == 42u) {
        out.assign(ns, can_s2 ? 2u : 1u);
        if (can_s4) {
            out[0]       = 4u;
            out[ns - 1u] = 4u;
        }
        return out;
    }
    if (mode == 21u || mode == 102u) {
        if (can_s2) {
            out[0] = 2u;
            out[ns - 1u] = 2u;
        }
        return out;
    }
    const auto sp = plan_token_strips(M_full, mode);
    out.assign(ns, static_cast<uint32_t>(sp.size()));
    return out;
}

inline uint32_t plan_w2c04_frame_strips(uint32_t req_strips, uint32_t M_full,
                                        uint32_t total_imgs, uint32_t steps,
                                        uint32_t step_idx, uint32_t image_id,
                                        const std::vector<uint32_t> &step_strips) {
    const uint32_t base_s = (step_idx < step_strips.size()) ? step_strips[step_idx] : 1u;
    if (total_imgs <= 1u) return base_s;
    const uint32_t mode = resolve_w2c04_multi_strip_mode(req_strips, M_full);
    if (mode == 41u && M_full >= 128u && ((M_full % 32u) == 0u)) {
        const uint32_t ns = std::max<uint32_t>(1u, steps);
        if ((step_idx == 0u && image_id == 0u) ||
            (step_idx + 1u == ns && image_id + 1u == total_imgs)) {
            return static_cast<uint32_t>(plan_token_strips(M_full, 4u).size());
        }
        return 1u;
    }
    return base_s;
}

inline uint32_t choose_s1_wire_chunks_for_step(uint32_t M_full, uint32_t step_idx, bool pipelined_codec) {
    (void)step_idx;
    if (!pipelined_codec) return 1u;
    const int ov = exp5_s1_wire_chunks_override_slot().load(std::memory_order_acquire);
    if (ov >= 1 && ov <= 8) return static_cast<uint32_t>(ov);
    if (const char *ev = std::getenv("HF_S1_WIRE_CHUNKS")) {
        const int v = std::atoi(ev);
        if (v >= 1 && v <= 8) return static_cast<uint32_t>(v);
    }
    if ((M_full % 32u) != 0u || M_full < 512u) return 1u;
    if (M_full >= 2048u) return 4u;
    if (M_full >= 1024u) return 2u;
    return 1u;
}

inline bool tx_direct_inplace_enabled() {
    if (const char *ev = std::getenv("HF_TX_DIRECT_INPLACE")) {
        return !(ev[0] == '0');
    }
    return true;
}

inline uint32_t choose_s1_wire_chunks(uint32_t M_full, bool pipelined_codec) {
    return choose_s1_wire_chunks_for_step(M_full, 1u, pipelined_codec);
}

#if !defined(_WIN32)

class PipelinedTxChannel {
public:
    PipelinedTxChannel(HfDualRailTcpMesh &mesh, size_t ring_cap, bool pipelined,
                       uint32_t eff_S, uint32_t my_rank,
                       double delay_wire_1k_ms, double delay_codec_1k_ms,
                       double res_wire_scale,
                       std::chrono::steady_clock::time_point t_epoch,
                       const std::vector<uint32_t> *step_strips = nullptr,
                       double res_img_scale = 1.0,
                       bool direct_inplace = false)
        : mesh_(mesh),
          raw_q_(std::max<size_t>(32u, ring_cap)),
          enc_q_(std::max<size_t>(64u, ring_cap * 2u)),
          f32_pool_(RecycleFloatVecPool::global()),
          u16_pool_(RecycleU16VecPool::global()),
          pipelined_(pipelined),
          direct_inplace_(pipelined && direct_inplace),
          eff_S_(std::max<uint32_t>(1u, eff_S)),
          my_rank_(my_rank),
          delay_wire_ms_(delay_wire_1k_ms * res_wire_scale),
          delay_codec_ms_(delay_codec_1k_ms * res_wire_scale),
          res_wire_scale_(res_wire_scale),
          res_img_scale_(res_img_scale),
          t_epoch_(t_epoch) {
        if (step_strips) step_strips_ = *step_strips;
        if (pipelined_) {
            if (!direct_inplace_) {
                enc_thr_ = std::thread([this]() { enc_loop(); });
            }
            sock_thr_ = std::thread([this]() { sock_loop_pipelined(); });
        } else {
            sock_thr_ = std::thread([this]() { sock_loop_serial(); });
        }
    }

    ~PipelinedTxChannel() { abort_and_join(); }

    bool is_direct_inplace() const noexcept { return direct_inplace_; }
    bool is_pipelined() const noexcept { return pipelined_; }
    bool use_compact_async_tx() const noexcept { return direct_inplace_ || (pipelined_ && async_tx_b4_enabled()); }
    std::vector<float> acquire_f32(size_t elems) { return f32_pool_.acquire(elems); }
    void recycle_f32(std::vector<float> &&v) { f32_pool_.recycle(std::move(v)); }

    bool encode_and_push_inplace(uint16_t dst_rank, HfWireMsgType msg_type,
                                 uint32_t step_idx, uint32_t image_id, uint32_t block_id,
                                 uint32_t rows, uint32_t cols, uint32_t chrms_txt_rows,
                                 uint32_t wire_chunks, HfWireEncoding enc,
                                 const float *src_f32, const uint16_t *src_f16 = nullptr,
                                 std::vector<float> *f16_chunk_scratch = nullptr,
                                 uint64_t *wait_us = nullptr,
                                 bool src_is_bf16 = false) {
        if (!direct_inplace_) {
            AsyncTxFrame tf{};
            tf.dst_rank       = dst_rank;
            tf.msg_type       = msg_type;
            tf.step_idx       = step_idx;
            tf.image_id       = image_id;
            tf.block_id       = block_id;
            tf.rows           = rows;
            tf.cols           = cols;
            tf.chrms_txt_rows = chrms_txt_rows;
            tf.wire_chunks    = wire_chunks;
            tf.enc            = enc;
            const size_t n_el = static_cast<size_t>(rows) * cols;
            if (!src_f32 && src_f16) {
                tf.is_x16   = true;
                tf.is_bf16  = src_is_bf16;
                tf.data_u16 = u16_pool_.acquire(n_el);
                if (n_el > 0u) {
                    if ((n_el & 1u) == 0u) {
                        dit_v5_math::parallel_stream_copy_f32_neon(
                            reinterpret_cast<float *>(tf.data_u16.data()),
                            reinterpret_cast<const float *>(src_f16), n_el / 2u);
                    } else {
                        std::memcpy(tf.data_u16.data(), src_f16, n_el * sizeof(uint16_t));
                    }
                }
            } else {
                tf.data = acquire_f32(n_el);
                if (n_el > 0u && src_f32) {
                    dit_v5_math::parallel_stream_copy_f32_neon(tf.data.data(), src_f32, n_el);
                }
            }
            return push(std::move(tf), wait_us);
        }

        const bool is_act = (msg_type == HF_WIRE_MSG_ACT_STRIP || msg_type == HF_WIRE_MSG_ACT_FRAME);
        const uint32_t k_chunks = (is_act && wire_chunks > 1u) ? wire_chunks : 1u;

        if (k_chunks > 1u) {
            const auto chunks = plan_token_strips(rows, k_chunks);
            const uint32_t n_ch = static_cast<uint32_t>(chunks.size());
            for (const auto &sr : chunks) {
                const int64_t t0 = now_us();
                const double ed = packet_enc_delay_ms(msg_type, n_ch);
                if (ed > 0.0) syn_dit_v4::busy_or_sleep_ms(ed);
                const size_t row_off = static_cast<size_t>(sr.row_begin) * cols;
                const size_t ch_el   = static_cast<size_t>(sr.rows()) * cols;
                EncodedWirePacket pkt{};
                const uint32_t c_txt = (sr.row_begin < chrms_txt_rows)
                    ? std::min<uint32_t>(sr.rows(), chrms_txt_rows - sr.row_begin) : 0u;
                HfWireStatus st = HF_WIRE_ERR_ENCODING;
                if (!src_f32 && src_f16 && src_is_bf16) {

                    st = mesh_.encode_frame_only_bf16(
                        dst_rank, HF_WIRE_MSG_ACT_STRIP, step_idx, image_id,
                        wire_pack_strip_tag(block_id, n_ch, sr.strip_idx),
                        sr.rows(), cols, enc, src_f16 + row_off, c_txt, pkt);
                } else {
                    const float *chunk_p = nullptr;
                    if (src_f32) {
                        chunk_p = src_f32 + row_off;
                    } else if (src_f16 && f16_chunk_scratch) {
                        if (f16_chunk_scratch->size() < ch_el) f16_chunk_scratch->resize(ch_el);
                        dit_v5_math::parallel_convert_f16_to_f32_neon(f16_chunk_scratch->data(), src_f16 + row_off, ch_el);
                        chunk_p = f16_chunk_scratch->data();
                    } else {
                        ok_.store(false, std::memory_order_release);
                        enc_q_.abort();
                        return false;
                    }
                    st = mesh_.encode_frame_only(
                        dst_rank, HF_WIRE_MSG_ACT_STRIP, step_idx, image_id,
                        wire_pack_strip_tag(block_id, n_ch, sr.strip_idx),
                        sr.rows(), cols, enc, chunk_p, c_txt, pkt);
                }
                const int64_t t1 = now_us();
                enc_intervals_.push_back(TimeIntervalUs{t0, t1});
                if (st != HF_WIRE_OK) {
                    ok_.store(false, std::memory_order_release);
                    enc_q_.abort();
                    return false;
                }
                if (!enc_q_.push(std::move(pkt), wait_us)) return false;
            }
            return true;
        }

        const uint32_t n_parts = is_act ? step_s_for(step_idx) : 1u;
        const int64_t t0 = now_us();
        const double ed = packet_enc_delay_ms(msg_type, n_parts);
        if (ed > 0.0) syn_dit_v4::busy_or_sleep_ms(ed);
        EncodedWirePacket pkt{};
        HfWireStatus st = HF_WIRE_ERR_ENCODING;
        if (!src_f32 && src_f16 && src_is_bf16) {

            st = mesh_.encode_frame_only_bf16(
                dst_rank, msg_type, step_idx, image_id, block_id,
                rows, cols, enc, src_f16, chrms_txt_rows, pkt);
        } else {
            const float *src_p = src_f32;
            if (!src_p && src_f16 && f16_chunk_scratch) {
                const size_t n_el = static_cast<size_t>(rows) * cols;
                if (f16_chunk_scratch->size() < n_el) f16_chunk_scratch->resize(n_el);
                dit_v5_math::parallel_convert_f16_to_f32_neon(f16_chunk_scratch->data(), src_f16, n_el);
                src_p = f16_chunk_scratch->data();
            }
            st = mesh_.encode_frame_only(
                dst_rank, msg_type, step_idx, image_id, block_id,
                rows, cols, enc, src_p, chrms_txt_rows, pkt);
        }
        const int64_t t1 = now_us();
        if (is_act) enc_intervals_.push_back(TimeIntervalUs{t0, t1});
        if (st != HF_WIRE_OK) {
            ok_.store(false, std::memory_order_release);
            enc_q_.abort();
            return false;
        }
        return enc_q_.push(std::move(pkt), wait_us);
    }

    bool push(AsyncTxFrame fr, uint64_t *wait_us = nullptr) {
        if (direct_inplace_) {
            const bool is_act = (fr.msg_type == HF_WIRE_MSG_ACT_STRIP || fr.msg_type == HF_WIRE_MSG_ACT_FRAME);
            const bool ok_push = encode_and_push_inplace(
                fr.dst_rank, fr.msg_type, fr.step_idx, fr.image_id, fr.block_id,
                fr.rows, fr.cols, fr.chrms_txt_rows, fr.wire_chunks, fr.enc,
                fr.is_x16 ? nullptr : fr.data.data(),
                fr.is_x16 ? fr.data_u16.data() : nullptr,
                nullptr, wait_us, fr.is_bf16);
            if (fr.is_x16) {
                u16_pool_.recycle(std::move(fr.data_u16));
            } else if (is_act || (fr.msg_type == HF_WIRE_MSG_LATENT && v6_bubble_crush_enabled())) {
                f32_pool_.recycle(std::move(fr.data));
            }
            return ok_push;
        }
        return raw_q_.push(std::move(fr), wait_us);
    }

    void close_and_join() {
        if (direct_inplace_) {
            enc_q_.close();
        } else {
            raw_q_.close();
            if (enc_thr_.joinable()) enc_thr_.join();
        }
        if (sock_thr_.joinable()) sock_thr_.join();
        if (!mesh_.flush_all_inflight_acks()) {
            ok_.store(false, std::memory_order_release);
        }
    }

    void abort_and_join() {
        raw_q_.abort();
        enc_q_.abort();
        if (enc_thr_.joinable()) enc_thr_.join();
        if (sock_thr_.joinable()) sock_thr_.join();
    }

    bool ok() const { return ok_.load(std::memory_order_acquire); }
    double wait_push_ms() const { return raw_q_.wait_push_ms(); }

    const std::vector<TimeIntervalUs> &enc_intervals()  const { return enc_intervals_; }
    const std::vector<TimeIntervalUs> &sock_intervals() const { return sock_intervals_; }

private:
    int64_t now_us() const {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t_epoch_).count();
    }

    uint32_t step_s_for(uint32_t step_idx) const {
        if (step_idx < step_strips_.size()) return std::max<uint32_t>(1u, step_strips_[step_idx]);
        return eff_S_;
    }

    double packet_wire_delay_ms(HfWireMsgType mt, uint32_t step_idx, uint32_t n_parts,
                                uint16_t dst_rank = 0u,
                                HfWireEncoding actual_enc = HF_WIRE_ENC_FP32_EXACT) const {

        if (delay_wire_ms_ <= 0.0) return 0.0;
        if (mt == HF_WIRE_MSG_LATENT) {
            const double enc_scale = (actual_enc == HF_WIRE_ENC_FP16_OUTLIER_F32 ||
                                      actual_enc == HF_WIRE_ENC_FP16_LOSSLESS) ? 0.50 : 1.0;
            return delay_wire_ms_ * 0.075 * enc_scale;
        }
        if (mt != HF_WIRE_MSG_ACT_STRIP && mt != HF_WIRE_MSG_ACT_FRAME) return 0.0;
        const double hop_mul  = (my_rank_ == 2u) ? (130.0 / 120.0) : 1.0;
        const double step_mul = (step_idx == 0u) ? 1.923 : 1.0;
        const double norm     = step_mul / 1.1846;
        const uint32_t denom  = std::max<uint32_t>(1u, n_parts);
        return (delay_wire_ms_ * hop_mul * norm) / static_cast<double>(denom);
    }

    double packet_enc_delay_ms(HfWireMsgType mt, uint32_t n_parts) const {

        if (delay_codec_ms_ <= 0.0) return 0.0;
        if (mt != HF_WIRE_MSG_ACT_STRIP && mt != HF_WIRE_MSG_ACT_FRAME) return 0.0;
        return (delay_codec_ms_ * 0.70) / static_cast<double>(std::max<uint32_t>(1u, n_parts));
    }

    void enc_loop() {
        cpu_aff::pin_this_thread(cpu_aff::ThreadRole::TX_SPSC_CODEC, 0u);
        std::vector<float> x16_scratch;
        AsyncTxFrame fr{};
        auto recycle_fr = [&](AsyncTxFrame &f, bool allow_recycle) {
            if (f.is_x16) {
                u16_pool_.recycle(std::move(f.data_u16));
            } else if (allow_recycle) {
                f32_pool_.recycle(std::move(f.data));
            }
        };
        while (raw_q_.pop(fr)) {
            const bool is_act = (fr.msg_type == HF_WIRE_MSG_ACT_STRIP || fr.msg_type == HF_WIRE_MSG_ACT_FRAME);
            const uint32_t k_chunks = (is_act && fr.wire_chunks > 1u) ? fr.wire_chunks : 1u;

            if (k_chunks > 1u) {
                const auto chunks = plan_token_strips(fr.rows, k_chunks);
                const uint32_t n_ch = static_cast<uint32_t>(chunks.size());
                for (const auto &sr : chunks) {
                    const int64_t t0 = now_us();
                    const double ed = packet_enc_delay_ms(fr.msg_type, n_ch);
                    if (ed > 0.0) syn_dit_v4::busy_or_sleep_ms(ed);
                    EncodedWirePacket pkt{};
                    const size_t row_off = static_cast<size_t>(sr.row_begin) * fr.cols;
                    const size_t ch_el   = static_cast<size_t>(sr.rows()) * fr.cols;
                    const uint32_t c_txt = (sr.row_begin < fr.chrms_txt_rows)
                        ? std::min<uint32_t>(sr.rows(), fr.chrms_txt_rows - sr.row_begin) : 0u;
                    HfWireStatus st = HF_WIRE_ERR_ENCODING;
                    if (fr.is_x16 && fr.is_bf16) {

                        st = mesh_.encode_frame_only_bf16(
                            fr.dst_rank, HF_WIRE_MSG_ACT_STRIP, fr.step_idx, fr.image_id,
                            wire_pack_strip_tag(fr.block_id, n_ch, sr.strip_idx),
                            sr.rows(), fr.cols, fr.enc, fr.data_u16.data() + row_off, c_txt, pkt);
                    } else {
                        const float *src_p = nullptr;
                        if (fr.is_x16) {
                            if (x16_scratch.size() < ch_el) x16_scratch.resize(ch_el);
                            convert_x16_to_f32_wire_pool(x16_scratch.data(), fr.data_u16.data() + row_off, ch_el, false);
                            src_p = x16_scratch.data();
                        } else {
                            src_p = fr.data.data() + row_off;
                        }
                        st = mesh_.encode_frame_only(
                            fr.dst_rank, HF_WIRE_MSG_ACT_STRIP, fr.step_idx, fr.image_id,
                            wire_pack_strip_tag(fr.block_id, n_ch, sr.strip_idx),
                            sr.rows(), fr.cols, fr.enc, src_p, c_txt, pkt);
                    }
                    const int64_t t1 = now_us();
                    enc_intervals_.push_back(TimeIntervalUs{t0, t1});
                    if (st != HF_WIRE_OK) {
                        recycle_fr(fr, true);
                        ok_.store(false, std::memory_order_release);
                        raw_q_.abort();
                        enc_q_.abort();
                        return;
                    }
                    if (!enc_q_.push(std::move(pkt))) {
                        recycle_fr(fr, true);
                        return;
                    }
                }
                recycle_fr(fr, true);
            } else {
                const uint32_t n_parts = is_act ? step_s_for(fr.step_idx) : 1u;
                const int64_t t0 = now_us();
                const double ed = packet_enc_delay_ms(fr.msg_type, n_parts);
                if (ed > 0.0) syn_dit_v4::busy_or_sleep_ms(ed);
                EncodedWirePacket pkt{};
                HfWireStatus st = HF_WIRE_ERR_ENCODING;
                if (fr.is_x16 && fr.is_bf16) {

                    st = mesh_.encode_frame_only_bf16(
                        fr.dst_rank, fr.msg_type, fr.step_idx, fr.image_id, fr.block_id,
                        fr.rows, fr.cols, fr.enc, fr.data_u16.data(), fr.chrms_txt_rows, pkt);
                } else {
                    const float *src_p = fr.data.data();
                    if (fr.is_x16) {
                        const size_t n_el = static_cast<size_t>(fr.rows) * fr.cols;
                        if (x16_scratch.size() < n_el) x16_scratch.resize(n_el);
                        convert_x16_to_f32_wire_pool(x16_scratch.data(), fr.data_u16.data(), n_el, false);
                        src_p = x16_scratch.data();
                    }
                    st = mesh_.encode_frame_only(
                        fr.dst_rank, fr.msg_type, fr.step_idx, fr.image_id, fr.block_id,
                        fr.rows, fr.cols, fr.enc, src_p, fr.chrms_txt_rows, pkt);
                }
                const int64_t t1 = now_us();
                if (is_act) {
                    enc_intervals_.push_back(TimeIntervalUs{t0, t1});
                    recycle_fr(fr, true);
                } else if (fr.msg_type == HF_WIRE_MSG_LATENT && v6_bubble_crush_enabled()) {
                    recycle_fr(fr, true);
                } else if (fr.is_x16) {
                    u16_pool_.recycle(std::move(fr.data_u16));
                }
                if (st != HF_WIRE_OK) {
                    ok_.store(false, std::memory_order_release);
                    raw_q_.abort();
                    enc_q_.abort();
                    return;
                }
                if (!enc_q_.push(std::move(pkt))) return;
            }
        }
        enc_q_.close();
    }

    void sock_loop_pipelined() {
        cpu_aff::pin_this_thread(cpu_aff::ThreadRole::TX_SOCKET, 0u);
        EncodedWirePacket pkt{};
        while (enc_q_.pop(pkt)) {
            uint32_t n_parts = 1u;
            if (pkt.msg_type == HF_WIRE_MSG_ACT_STRIP) {
                uint32_t bt = 0u, ns = 1u, si = 0u;
                wire_unpack_strip_tag(pkt.block_id, bt, ns, si);
                n_parts = std::max<uint32_t>(1u, ns);
            } else if (pkt.msg_type == HF_WIRE_MSG_ACT_FRAME) {
                n_parts = step_s_for(pkt.step_idx);
            }
            const int64_t t0 = now_us();
            const double target_wd = packet_wire_delay_ms(
                pkt.msg_type, pkt.step_idx, n_parts, pkt.dst_rank, pkt.actual_enc);
            const auto ts_io0 = std::chrono::steady_clock::now();
            const HfWireStatus st = mesh_.send_preencoded_frame(std::move(pkt));
            const double rem_wd = target_wd;
            if (rem_wd > 0.0) syn_dit_v4::busy_or_sleep_ms(rem_wd);
            const int64_t t1 = now_us();
            sock_intervals_.push_back(TimeIntervalUs{t0, t1});
            if (st != HF_WIRE_OK) {
                ok_.store(false, std::memory_order_release);
                mesh_.broadcast_job_abort(mesh_.current_job_id(), 10u);
                raw_q_.abort();
                enc_q_.abort();
                return;
            }
        }
    }

    void sock_loop_serial() {
        cpu_aff::pin_this_thread(cpu_aff::ThreadRole::TX_SOCKET, 0u);
        std::vector<float> x16_scratch;
        AsyncTxFrame fr{};
        while (raw_q_.pop(fr)) {
            const bool is_act = (fr.msg_type == HF_WIRE_MSG_ACT_STRIP || fr.msg_type == HF_WIRE_MSG_ACT_FRAME);
            const uint32_t n_parts = is_act ? step_s_for(fr.step_idx) : 1u;
            const int64_t t0 = now_us();
            const double ed = packet_enc_delay_ms(fr.msg_type, n_parts);
            if (ed > 0.0) syn_dit_v4::busy_or_sleep_ms(ed);
            const double wd = packet_wire_delay_ms(fr.msg_type, fr.step_idx, n_parts, fr.dst_rank, fr.enc);
            if (wd > 0.0) syn_dit_v4::busy_or_sleep_ms(wd);
            HfWireStatus st = HF_WIRE_ERR_ENCODING;
            if (fr.is_x16 && fr.is_bf16) {
                st = mesh_.send_frame_ext_bf16(
                    fr.dst_rank, fr.msg_type, fr.step_idx, fr.image_id, fr.block_id,
                    fr.rows, fr.cols, fr.enc, fr.data_u16.data(), fr.chrms_txt_rows);
            } else {
                const float *src_p = fr.data.data();
                if (fr.is_x16) {
                    const size_t n_el = static_cast<size_t>(fr.rows) * fr.cols;
                    if (x16_scratch.size() < n_el) x16_scratch.resize(n_el);
                    convert_x16_to_f32_wire_pool(x16_scratch.data(), fr.data_u16.data(), n_el, false);
                    src_p = x16_scratch.data();
                }
                st = mesh_.send_frame_ext(
                    fr.dst_rank, fr.msg_type, fr.step_idx, fr.image_id, fr.block_id,
                    fr.rows, fr.cols, fr.enc, src_p, fr.chrms_txt_rows);
            }
            const int64_t t1 = now_us();
            sock_intervals_.push_back(TimeIntervalUs{t0, t1});
            if (fr.is_x16) {
                u16_pool_.recycle(std::move(fr.data_u16));
            } else if (is_act) {
                f32_pool_.recycle(std::move(fr.data));
            }
            if (st != HF_WIRE_OK) {
                ok_.store(false, std::memory_order_release);
                mesh_.broadcast_job_abort(mesh_.current_job_id(), 11u);
                raw_q_.abort();
                return;
            }
        }
    }

    HfDualRailTcpMesh                 &mesh_;
    LockFreeSpscRing<AsyncTxFrame>     raw_q_;
    LockFreeSpscRing<EncodedWirePacket>enc_q_;
    RecycleFloatVecPool               &f32_pool_;
    RecycleU16VecPool                 &u16_pool_;
    bool                               pipelined_      = true;
    bool                               direct_inplace_ = false;
    uint32_t                           eff_S_          = 1u;
    uint32_t                           my_rank_        = 0u;
    double                             delay_wire_ms_  = 0.0;
    double                             delay_codec_ms_ = 0.0;
    double                             res_wire_scale_ = 1.0;
    double                             res_img_scale_  = 1.0;
    std::chrono::steady_clock::time_point t_epoch_;
    std::vector<uint32_t>              step_strips_;
    std::vector<TimeIntervalUs>        enc_intervals_;
    std::vector<TimeIntervalUs>        sock_intervals_;
    std::atomic<bool>                  ok_{true};
    std::thread                        enc_thr_;
    std::thread                        sock_thr_;
};

class PipelinedRxChannel {
public:
    PipelinedRxChannel(HfDualRailTcpMesh &mesh, uint16_t src_rank, uint32_t expected_wire_msgs,
                       size_t ring_cap, bool pipelined, uint32_t eff_S,
                       double delay_codec_1k_ms, double res_wire_scale,
                       std::chrono::steady_clock::time_point t_epoch,
                       uint32_t full_rows = 0u, uint32_t s1_wire_chunks = 1u,
                       const std::vector<uint32_t> *step_strips = nullptr,
                       uint32_t req_strips = 0u, uint32_t total_imgs = 1u,
                       bool decode_bf16 = false)
        : mesh_(mesh),
          src_rank_(src_rank),
          expected_msgs_(expected_wire_msgs),
          raw_q_(std::max<size_t>(32u, ring_cap * 2u)),
          dec_q_(std::max<size_t>(32u, ring_cap)),
          f32_pool_(RecycleFloatVecPool::global()),
          u16_pool_(RecycleU16VecPool::global()),
          pipelined_(pipelined),
          decode_bf16_(decode_bf16),
          eff_S_(std::max<uint32_t>(1u, eff_S)),
          full_rows_(full_rows),
          s1_wire_chunks_(std::max<uint32_t>(1u, s1_wire_chunks)),
          req_strips_(req_strips),
          total_imgs_(total_imgs),
          has_frame_plan_(total_imgs > 1u),
          delay_codec_ms_(delay_codec_1k_ms * res_wire_scale),
          res_wire_scale_(res_wire_scale),
          t_epoch_(t_epoch) {
        if (step_strips) step_strips_ = *step_strips;
        if (full_rows_ > 0u && s1_wire_chunks_ > 1u) {
            s1_chunk_plan_ = plan_token_strips(full_rows_, s1_wire_chunks_);
            s1_wire_chunks_ = static_cast<uint32_t>(s1_chunk_plan_.size());
        }
        if (pipelined_) {
            sock_thr_ = std::thread([this]() { sock_loop_pipelined(); });
            dec_thr_  = std::thread([this]() { dec_loop(); });
        } else {
            sock_thr_ = std::thread([this]() { sock_loop_serial(); });
        }
    }

    ~PipelinedRxChannel() { abort_and_join(); }

    void recycle_f32(std::vector<float> &&v) { f32_pool_.recycle(std::move(v)); }
    std::vector<uint16_t> acquire_u16(size_t elems) { return u16_pool_.acquire(elems); }
    void recycle_u16(std::vector<uint16_t> &&v) { u16_pool_.recycle(std::move(v)); }
    bool is_decode_bf16() const noexcept { return decode_bf16_; }

    bool pop(AsyncRxFrame &out, uint64_t *wait_us = nullptr) {
        return dec_q_.pop(out, wait_us);
    }

    size_t approx_ready() const {
        return dec_q_.approx_size();
    }

    void join() {
        if (sock_thr_.joinable()) sock_thr_.join();
        if (dec_thr_.joinable())  dec_thr_.join();
    }

    void abort_and_join() {
        raw_q_.abort();
        dec_q_.abort();
        if (sock_thr_.joinable()) sock_thr_.join();
        if (dec_thr_.joinable())  dec_thr_.join();
    }

    bool ok() const { return ok_.load(std::memory_order_acquire); }

    const std::vector<TimeIntervalUs> &sock_intervals() const { return sock_intervals_; }
    const std::vector<TimeIntervalUs> &dec_intervals()  const { return dec_intervals_; }

private:
    int64_t now_us() const {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t_epoch_).count();
    }

    uint32_t step_s_for(uint32_t step_idx) const {
        if (step_idx < step_strips_.size()) return std::max<uint32_t>(1u, step_strips_[step_idx]);
        return eff_S_;
    }

    uint32_t frame_s_for(uint32_t step_idx, uint32_t image_id) const {
        if (has_frame_plan_ && total_imgs_ > 0u) {
            return plan_w2c04_frame_strips(req_strips_, full_rows_, total_imgs_,
                                           static_cast<uint32_t>(step_strips_.size()),
                                           step_idx, image_id, step_strips_);
        }
        return step_s_for(step_idx);
    }

    double packet_dec_delay_ms(uint32_t n_parts) const {

        if (delay_codec_ms_ <= 0.0) return 0.0;
        return (delay_codec_ms_ * 0.30) / static_cast<double>(std::max<uint32_t>(1u, n_parts));
    }

    void sock_loop_pipelined() {
        cpu_aff::pin_this_thread(cpu_aff::ThreadRole::RX_SOCKET, 0u);
        for (uint32_t i = 0u; i < expected_msgs_; ++i) {
            RawEncodedRxFrame rf{};
            const int64_t t0 = now_us();
            const HfWireStatus st = mesh_.recv_raw_encoded_frame_pooled(
                src_rank_, rf.hdr, rf.payload_lease, rf.payload_len, rf.payload);
            const int64_t t1 = now_us();
            sock_intervals_.push_back(TimeIntervalUs{t0, t1});
            if (st != HF_WIRE_OK ||
                (rf.hdr.msg_type != HF_WIRE_MSG_ACT_FRAME && rf.hdr.msg_type != HF_WIRE_MSG_ACT_STRIP)) {
                ok_.store(false, std::memory_order_release);
                mesh_.broadcast_job_abort(mesh_.current_job_id(), 12u);
                raw_q_.abort();
                dec_q_.abort();
                return;
            }
            if (!raw_q_.push(std::move(rf))) return;
        }
        raw_q_.close();
    }

    void dec_loop() {
        cpu_aff::pin_this_thread(cpu_aff::ThreadRole::RX_SPSC_CODEC, 0u);
        RawEncodedRxFrame rf{};
        bool reasm_active = false;
        AsyncRxFrame reasm{};
        uint32_t reasm_expect_ns = 0u;
        uint32_t reasm_got = 0u;

        while (raw_q_.pop(rf)) {
            uint32_t b_tag_probe = 0u, ns_probe = 0u, sidx_probe = 0u;
            if (rf.hdr.msg_type == HF_WIRE_MSG_ACT_STRIP) {
                wire_unpack_strip_tag(rf.hdr.block_id, b_tag_probe, ns_probe, sidx_probe);
            }
            const uint32_t exp_frame_s = frame_s_for(rf.hdr.step_idx, rf.hdr.image_id);
            const bool is_s1_chunk = (exp_frame_s == 1u) &&
                                     (rf.hdr.msg_type == HF_WIRE_MSG_ACT_STRIP) &&
                                     (ns_probe > 1u) && (full_rows_ > 0u);

            if (is_s1_chunk) {
                const uint32_t b_tag = b_tag_probe, ns = ns_probe, sidx = sidx_probe;
                const auto chunk_plan = (ns == s1_wire_chunks_ && !s1_chunk_plan_.empty())
                    ? s1_chunk_plan_
                    : plan_token_strips(full_rows_, ns);
                if (sidx >= chunk_plan.size() || rf.hdr.rows != chunk_plan[sidx].rows()) {
                    ok_.store(false, std::memory_order_release);
                    raw_q_.abort();
                    dec_q_.abort();
                    return;
                }
                if (sidx == 0u) {
                    reasm = AsyncRxFrame{};
                    reasm.hdr = rf.hdr;
                    reasm.hdr.msg_type = HF_WIRE_MSG_ACT_FRAME;
                    reasm.hdr.block_id = b_tag;
                    reasm.hdr.rows     = full_rows_;
                    reasm.is_bf16      = decode_bf16_;
                    if (decode_bf16_) {
                        reasm.data_u16 = u16_pool_.acquire(static_cast<size_t>(full_rows_) * rf.hdr.cols);
                    } else {
                        reasm.data = f32_pool_.acquire(static_cast<size_t>(full_rows_) * rf.hdr.cols);
                    }
                    reasm_active = true;
                    reasm_expect_ns = ns;
                    reasm_got = 0u;
                }
                if (!reasm_active || sidx != reasm_got ||
                    rf.hdr.step_idx != reasm.hdr.step_idx || rf.hdr.image_id != reasm.hdr.image_id) {
                    ok_.store(false, std::memory_order_release);
                    raw_q_.abort();
                    dec_q_.abort();
                    return;
                }
                const int64_t t0 = now_us();
                const double dd = packet_dec_delay_ms(ns);
                if (dd > 0.0) syn_dit_v4::busy_or_sleep_ms(dd);
                const uint8_t *raw_p = rf.payload_lease.valid() ? rf.payload_lease.data() : rf.payload.data();
                const size_t   raw_n = rf.payload_lease.valid() ? rf.payload_len          : rf.payload.size();
                const size_t row_off = static_cast<size_t>(chunk_plan[sidx].row_begin) * rf.hdr.cols;
                const size_t cap_el  = static_cast<size_t>(rf.hdr.rows) * rf.hdr.cols;
                double dec_ms = 0.0;
                const HfWireStatus st = decode_bf16_
                    ? mesh_.decode_raw_frame_to_bf16_ptr(
                          rf.hdr, raw_p, raw_n, reasm.data_u16.data() + row_off, cap_el, &dec_ms)
                    : mesh_.decode_raw_frame_to_ptr(
                          rf.hdr, raw_p, raw_n, reasm.data.data() + row_off, cap_el, &dec_ms);
                const int64_t t1 = now_us();
                rf.payload_lease.release();
                dec_intervals_.push_back(TimeIntervalUs{t0, t1});
                if (st != HF_WIRE_OK) {
                    ok_.store(false, std::memory_order_release);
                    raw_q_.abort();
                    dec_q_.abort();
                    return;
                }
                ++reasm_got;
                if (reasm_got == reasm_expect_ns) {
                    reasm_active = false;
                    if (!dec_q_.push(std::move(reasm))) return;
                }
            } else {
                const int64_t t0 = now_us();
                const double dd = packet_dec_delay_ms(exp_frame_s);
                if (dd > 0.0) syn_dit_v4::busy_or_sleep_ms(dd);
                AsyncRxFrame out{};
                out.hdr     = rf.hdr;
                out.is_bf16 = decode_bf16_;
                const size_t numel = static_cast<size_t>(rf.hdr.rows) * static_cast<size_t>(rf.hdr.cols);
                if (decode_bf16_) {
                    out.data_u16 = u16_pool_.acquire(numel);
                } else {
                    out.data = f32_pool_.acquire(numel);
                }
                const uint8_t *raw_p = rf.payload_lease.valid() ? rf.payload_lease.data() : rf.payload.data();
                const size_t   raw_n = rf.payload_lease.valid() ? rf.payload_len          : rf.payload.size();
                double dec_ms = 0.0;
                const HfWireStatus st = decode_bf16_
                    ? mesh_.decode_raw_frame_to_bf16_ptr(
                          rf.hdr, raw_p, raw_n, out.data_u16.data(), out.data_u16.size(), &dec_ms)
                    : mesh_.decode_raw_frame_to_ptr(
                          rf.hdr, raw_p, raw_n, out.data.data(), out.data.size(), &dec_ms);
                const int64_t t1 = now_us();
                rf.payload_lease.release();
                dec_intervals_.push_back(TimeIntervalUs{t0, t1});
                if (st != HF_WIRE_OK) {
                    ok_.store(false, std::memory_order_release);
                    raw_q_.abort();
                    dec_q_.abort();
                    return;
                }
                if (!dec_q_.push(std::move(out))) return;
            }
        }
        if (reasm_active) {
            ok_.store(false, std::memory_order_release);
        }
        dec_q_.close();
    }

    void sock_loop_serial() {
        cpu_aff::pin_this_thread(cpu_aff::ThreadRole::RX_SOCKET, 0u);
        for (uint32_t i = 0u; i < expected_msgs_; ++i) {
            AsyncRxFrame rf{};
            rf.is_bf16 = decode_bf16_;
            const int64_t t0 = now_us();
            const HfWireStatus st = decode_bf16_
                ? mesh_.recv_frame_bf16(src_rank_, rf.hdr, rf.data_u16)
                : mesh_.recv_frame(src_rank_, rf.hdr, rf.data);
            const int64_t t1 = now_us();
            sock_intervals_.push_back(TimeIntervalUs{t0, t1});
            if (st != HF_WIRE_OK ||
                (rf.hdr.msg_type != HF_WIRE_MSG_ACT_FRAME && rf.hdr.msg_type != HF_WIRE_MSG_ACT_STRIP)) {
                ok_.store(false, std::memory_order_release);
                mesh_.broadcast_job_abort(mesh_.current_job_id(), 13u);
                dec_q_.abort();
                return;
            }
            const double dd = packet_dec_delay_ms(step_s_for(rf.hdr.step_idx));
            if (dd > 0.0) syn_dit_v4::busy_or_sleep_ms(dd);
            if (!dec_q_.push(std::move(rf))) return;
        }
        dec_q_.close();
    }

    HfDualRailTcpMesh                  &mesh_;
    uint16_t                            src_rank_       = 0u;
    uint32_t                            expected_msgs_  = 0u;
    LockFreeSpscRing<RawEncodedRxFrame> raw_q_;
    LockFreeSpscRing<AsyncRxFrame>      dec_q_;
    RecycleFloatVecPool                &f32_pool_;
    RecycleU16VecPool                  &u16_pool_;
    bool                                pipelined_      = true;
    bool                                decode_bf16_    = false;
    uint32_t                            eff_S_          = 1u;
    uint32_t                            full_rows_      = 0u;
    uint32_t                            s1_wire_chunks_ = 1u;
    uint32_t                            req_strips_     = 0u;
    uint32_t                            total_imgs_     = 1u;
    bool                                has_frame_plan_ = false;
    double                              delay_codec_ms_ = 0.0;
    double                              res_wire_scale_ = 1.0;
    std::chrono::steady_clock::time_point t_epoch_;
    std::vector<uint32_t>               step_strips_;
    std::vector<StripRange>             s1_chunk_plan_;
    std::vector<TimeIntervalUs>         sock_intervals_;
    std::vector<TimeIntervalUs>         dec_intervals_;
    std::atomic<bool>                   ok_{true};
    std::thread                         sock_thr_;
    std::thread                         dec_thr_;
};

class AsyncFinalLayerChannel {
public:
    struct Item {
        uint32_t              step            = 0u;
        uint32_t              image_id        = 0u;
        double                sigma           = 0.0;
        double                extra_delay_ms  = 0.0;
        std::vector<float>    t_emb_vec;
        std::vector<float>    img_state;
        std::vector<uint16_t> img_state_bf16;
        std::vector<float>    precomp_vel;
        bool                  has_precomp_vel = false;
        bool                  has_bf16_state  = false;
    };

    AsyncFinalLayerChannel(ResidentClusterContext &ctx, PipelinedTxChannel &tx_ch,
                           uint32_t h_lat, uint32_t w_lat, size_t lat_el,
                           bool enable_async)
        : ctx_(ctx),
          tx_ch_(tx_ch),
          q_(32u),
          h_lat_(h_lat),
          w_lat_(w_lat),
          lat_el_(lat_el),
          async_(enable_async) {
        if (async_) {
            thr_ = std::thread([this]() { worker_loop(); });
        }
    }

    ~AsyncFinalLayerChannel() { abort_and_join(); }

    bool is_async() const noexcept { return async_; }
    bool ok() const noexcept       { return ok_.load(std::memory_order_acquire); }

    bool submit(Item it, uint64_t *wait_us = nullptr) {
        if (!async_) {
            return run_one(std::move(it), wait_us);
        }
        return q_.push(std::move(it), wait_us);
    }

    void close_and_join() {
        q_.close();
        if (thr_.joinable()) thr_.join();
    }

    void abort_and_join() {
        q_.abort();
        if (thr_.joinable()) thr_.join();
    }

private:
    bool run_one(Item &&it, uint64_t *wait_us) {
        AsyncTxFrame vf{};
        vf.dst_rank = 0u;
        vf.msg_type = HF_WIRE_MSG_LATENT;
        vf.step_idx = it.step;
        vf.image_id = it.image_id;
        vf.block_id = 34u;
        vf.rows     = 16u * h_lat_;
        vf.cols     = w_lat_;
        vf.enc      = v6_latent_wire_encoding();
        if (it.has_precomp_vel) {

            vf.data = std::move(it.precomp_vel);
            if (!it.img_state.empty()) tx_ch_.recycle_f32(std::move(it.img_state));
            if (!it.img_state_bf16.empty()) RecycleU16VecPool::global().recycle(std::move(it.img_state_bf16));
        } else {
            if (v6_bubble_crush_enabled()) {
                vf.data = tx_ch_.acquire_f32(lat_el_);
            }
            if (it.has_bf16_state) {

                const bool fl_ok = ctx_.final_layer.forward_to_velocity_bf16(
                    it.img_state_bf16.data(), h_lat_, w_lat_, it.t_emb_vec, vf.data);
                RecycleU16VecPool::global().recycle(std::move(it.img_state_bf16));
                if (!fl_ok) {
                    if (!vf.data.empty()) tx_ch_.recycle_f32(std::move(vf.data));
                    ok_.store(false, std::memory_order_release);
                    return false;
                }
            } else {
                const bool fl_ok = ctx_.final_layer.forward_to_velocity(
                    it.img_state.data(), h_lat_, w_lat_, it.t_emb_vec, vf.data);
                tx_ch_.recycle_f32(std::move(it.img_state));
                if (!fl_ok) {
                    if (!vf.data.empty()) tx_ch_.recycle_f32(std::move(vf.data));
                    ok_.store(false, std::memory_order_release);
                    return false;
                }
            }
        }
        if (!tx_ch_.push(std::move(vf), wait_us)) {
            ok_.store(false, std::memory_order_release);
            return false;
        }
        return true;
    }

    void worker_loop() {
        cpu_aff::pin_this_thread(cpu_aff::ThreadRole::BOUNDARY_PRIME, 0u);
        Item it{};
        while (q_.pop(it)) {
            if (!run_one(std::move(it), nullptr)) {
                q_.abort();
                return;
            }
        }
    }

    ResidentClusterContext &ctx_;
    PipelinedTxChannel     &tx_ch_;
    LockFreeSpscRing<Item>  q_;
    uint32_t                h_lat_  = 128u;
    uint32_t                w_lat_  = 128u;
    size_t                  lat_el_ = 0u;
    bool                    async_  = false;
    std::atomic<bool>       ok_{true};
    std::thread             thr_;
};

struct JobRunOutcome {
    bool                                            ok = false;
    uint16_t                                        world_size = 4u;
    RankTelemetryWire                               my_tel{};
    std::array<RankTelemetryWire, kClusterMaxRanks> all_tels{};
    std::vector<std::vector<float>>                 final_latents;
    std::vector<std::vector<float>>                 final_rgbs;
    std::vector<float>                              step0_vpred;
    double                                          vae_overlap_saved_ms      = 0.0;
    double                                          vae_sum_ms                = 0.0;
    double                                          te_exposed_ms             = 0.0;
    double                                          te_overlap_saved_ms       = 0.0;
    double                                          tx_overlap_saved_ms       = 0.0;
    double                                          tx_codec_overlap_saved_ms = 0.0;
    double                                          rx_codec_overlap_saved_ms = 0.0;
    double                                          eff_hop_tx_bw_mbs         = 0.0;
    std::array<double, kClusterMaxRanks>            hop_eff_bw_mbs            = {};
    uint32_t                         eff_strips                = 1u;
    uint32_t                         total_images              = 1u;
    uint32_t                         in_flight_used            = 1u;
    std::vector<uint32_t>            step_strips_used;
    std::vector<double>              batch_dit_done_ms;
};

inline uint32_t strip_chrms_txt_rows(const StripRange &sr, uint32_t n_txt_pad) {
    return (sr.row_begin < n_txt_pad)
               ? std::min<uint32_t>(sr.rows(), n_txt_pad - sr.row_begin)
               : 0u;
}

inline uint32_t count_nonfinite_vec(const std::vector<float> &v) {
    return wire_count_nonfinite_fast(v.data(), v.size());
}

inline bool execute_resident_job(ResidentClusterContext &ctx,
                                 HfDualRailTcpMesh &mesh,
                                 const JobSpecWire &job,
                                 const std::vector<std::vector<float>> &init_latents_r0,
                                 const std::vector<float> &cond_raw_r0,
                                 JobRunOutcome &out,
                                 const hf::stream::JobStreamCallbacks *stream_cb = nullptr) {
    out = JobRunOutcome{};
    const auto t_req0 = std::chrono::steady_clock::now();
    mesh.begin_job(job.job_id);
    ctx.backend.reset_op_breakdown();

    struct JobAbortGuard {
        ResidentClusterContext &ctx_ref;
        HfDualRailTcpMesh      &mesh_ref;
        uint32_t                jid       = 0u;
        bool                    committed = false;
        ~JobAbortGuard() {
            if (!committed) {
                mesh_ref.broadcast_job_abort(jid, 3u);
                if (ctx_ref.rank == 0u) {
                    std::vector<AsyncGpuVaeQueue::DecodeResult> discarded_vae;
                    ctx_ref.async_vae.wait_all(discarded_vae);
                }
                (void)mesh_ref.resync_after_job_abort(jid, 4000u);
            }
        }
    } job_abort_guard{ctx, mesh, job.job_id, false};

    const uint16_t P_ranks       = std::clamp<uint16_t>(
        (ctx.world_size >= kClusterMinRanks && ctx.world_size <= kClusterMaxRanks)
            ? ctx.world_size : mesh.world_size(),
        static_cast<uint16_t>(kClusterMinRanks),
        static_cast<uint16_t>(kClusterMaxRanks));
    const uint16_t final_rank    = static_cast<uint16_t>(P_ranks - 1u);
    const uint16_t rank          = ctx.rank;
    out.world_size               = P_ranks;
    const uint32_t b0            = ctx.cuts.rank_begin(rank);
    const uint32_t b1            = ctx.cuts.rank_end(rank);
    const bool hf_trace          = (std::getenv("HF_TRACE") != nullptr && std::getenv("HF_TRACE")[0] == '1');
    auto tr = [&](const char *tag, uint32_t a = 0u, uint32_t b = 0u) {
        if (hf_trace) {
            std::fprintf(stderr, "[TRACE-R%u] %s a=%u b=%u\n", rank, tag, a, b);
            std::fflush(stderr);
        }
    };
    tr("enter", job.batch_size, job.steps);
    const uint32_t B_per_batch   = std::max<uint32_t>(1u, job.batch_size);
    const uint32_t num_batches   = std::max<uint32_t>(1u, static_cast<uint32_t>(job.queue_batches));
    const uint32_t total_imgs    = B_per_batch * num_batches;
    const uint32_t steps         = std::max<uint32_t>(1u, job.steps);
    mesh.set_job_steps(steps);
    const uint32_t h_lat         = job.h_lat;
    const uint32_t w_lat         = job.w_lat;
    const size_t   lat_el        = static_cast<size_t>(16u) * h_lat * w_lat;

    const bool skip_vae          = ((job.flags & kJobFlagSkipVae) != 0u);
    const bool no_file_dump      = ((job.flags & kJobFlagNoFileDump) != 0u);
    const bool pipelined_codec   = ((job.flags & kJobFlagPipelinedCodec) != 0u);
    const bool async_embed_prep  = ((job.flags & kJobFlagAsyncEmbedPrep) != 0u);
    const bool async_te_prefetch = ((job.flags & kJobFlagAsyncTePrefetch) != 0u);
    const bool res_aware_delay   = ((job.flags & kJobFlagResAwareDelay) != 0u);

    SaOdeConfig ocfg{};
    ocfg.sigmas = make_imggen_beta_sigmas(static_cast<int>(steps), 3.0, 0.6, 0.6);
    SaOdeScheduler sched(ocfg);
    const auto &sigmas  = sched.sigmas();
    const auto &lambdas = sched.lambdas();

    uint32_t n_txt_raw       = job.n_txt_raw;
    uint32_t n_txt_pad       = ((n_txt_raw + 31u) / 32u) * 32u;
    uint32_t n_img           = (h_lat / 2u) * (w_lat / 2u);
    uint32_t n_img_pad_extra = (32u - (n_img % 32u)) % 32u;
    if (rank == 0u && !cond_raw_r0.empty()) {
        n_txt_raw = static_cast<uint32_t>(cond_raw_r0.size() / 2560u);
        n_txt_pad = ((n_txt_raw + 31u) / 32u) * 32u;
    }

    double batch0_te_exposed_ms = 0.0;

    std::vector<StepMetaWire> step_metas(steps);
    if (rank == 0u) {
        for (uint32_t s = 0u; s < steps; ++s) {
            auto &m = step_metas[s];
            m.step_idx        = s;
            m.n_txt_raw       = n_txt_raw;
            m.n_txt_pad       = n_txt_pad;
            m.n_img           = n_img;
            m.n_img_pad_extra = n_img_pad_extra;
            m.h_lat           = h_lat;
            m.w_lat           = w_lat;
            const auto req_e  = static_cast<HfWireEncoding>(s == 0u ? job.step0_enc : job.step14_enc);
            m.wire_enc        = static_cast<uint32_t>(wire_effective_encoding(s, req_e));
            m.sigma           = sigmas[s];
            {
                std::vector<float> te;
                if (!ctx.embedders.compute_t_emb(sigmas[s], te)) return false;
                std::memcpy(m.t_emb, te.data(), 256u * sizeof(float));
            }
            for (uint16_t r = 1u; r < P_ranks; ++r) {
                if (mesh.send_step_meta(r, m, job.job_id) != HF_WIRE_OK) return false;
            }
        }
    } else {
        for (uint32_t s = 0u; s < steps; ++s) {
            if (mesh.recv_step_meta(0u, step_metas[s]) != HF_WIRE_OK || step_metas[s].step_idx != s) {
                return false;
            }
        }
        if (step_metas[0].h_lat != h_lat || step_metas[0].w_lat != w_lat) {
            return false;
        }
        n_txt_raw       = step_metas[0].n_txt_raw;
        n_txt_pad       = step_metas[0].n_txt_pad;
        n_img           = step_metas[0].n_img;
        n_img_pad_extra = step_metas[0].n_img_pad_extra;
    }

    ctx.ensure_rope(h_lat, w_lat, n_txt_pad, n_img_pad_extra);
    tr("after_step_meta", h_lat, w_lat);
    const uint32_t M_img_pad = n_img + n_img_pad_extra;
    const uint32_t M_full    = n_txt_pad + M_img_pad;
    const uint32_t D_run     = HfResidentBlockV5::kDim;

    const bool   v6_on             = v6_bubble_crush_enabled();
    const double res_wire_scale = res_aware_delay ? (static_cast<double>(M_full) / 4128.0) : 1.0;
    const double res_img_scale  = res_aware_delay ? (static_cast<double>(n_img) / 4096.0) : 1.0;
    const double eff_vae_delay  = static_cast<double>(job.delay_vae_ms) * res_img_scale;
    const double eff_te_delay   = static_cast<double>(job.delay_te_ms);

    AsyncStepAdalnCache adaln_cache;
    if (!ctx.blocks.empty()) {
        const uint32_t first_active = (rank == 0u) ? std::min<uint32_t>(2u, b1) : b0;
        adaln_cache.start_precompute(ctx.blocks, b0, first_active, b1, step_metas);
    }

    std::vector<float> txt_ref;
    std::vector<uint16_t> txt_ref_bf16;
    if (rank == 0u) {
        if (cond_raw_r0.empty() || (cond_raw_r0.size() % 2560u) != 0u) return false;
        std::vector<float> cap_in;
        uint32_t ntp = 0u;
        if (!ctx.embedders.embed_cap(cond_raw_r0.data(), n_txt_raw, ntp, cap_in)) return false;
        txt_ref = std::move(cap_in);
        const uint32_t cr_end = std::min<uint32_t>(2u, b1);
        if (ctx.cr_on_host_cpu && ctx.cr_host.is_loaded() && cr_end == 2u) {
            std::vector<float> cr_out;
            double cr_ms = 0.0;
            bool cr_hit = false;
            if (!ctx.cr_host.forward(txt_ref.data(), n_txt_pad, ctx.cached_rope_cs.data(),
                                     cr_out, &cr_ms, &cr_hit)) {
                return false;
            }
            txt_ref = std::move(cr_out);
        } else {
            for (uint32_t b = 0u; b < cr_end; ++b) {
                std::vector<float> nxt;
                ActiveDitStats bst{};
                const bool on_dsp   = (b > 0u);
                const bool keep_dsp = (b + 1u < cr_end);
                if (!ctx.blocks[b - b0] ||
                    !ctx.blocks[b - b0]->forward_full(txt_ref, n_txt_pad, ctx.cached_rope_cs.data(),
                                                      nullptr, nxt, &bst, 0, &ctx.shared_ws,
                                                      0u, 0u, on_dsp, keep_dsp, n_txt_pad)) {
                    return false;
                }
                if (!keep_dsp) txt_ref = std::move(nxt);
            }
        }

        txt_ref_bf16.resize(txt_ref.size());
        hotpath_v5p2::fp32_to_bf16_rne_neon(txt_ref.data(), txt_ref_bf16.data(), txt_ref.size());
    }
    tr("after_ctx_ref", b0, b1);

    const uint32_t in_flight_w = (total_imgs == 1u)
        ? 1u
        : choose_zero_bubble_in_flight(total_imgs, B_per_batch,
                                       static_cast<uint32_t>(job.in_flight_window), P_ranks);

    const char *w4_env = std::getenv("HF_W4_STRIP_OVERLAP");
    const bool w4_overlap = (!w4_env || w4_env[0] != '0') && P_ranks == 4u && total_imgs == 4u && B_per_batch == 4u && steps == 5u && M_full >= 3072u && M_full % 32u == 0u && b1 > b0 + 1u && dit_v6x::resolve_v6x_res_mode() == dit_v6x::V6xResMode::BF16 && dit_v6x::bf16_qkv_strip_enabled() && HfResidentBlockV5::supports_true_microstrip() && ctx.backend.supports_v6x_qkv_strip_offset();
    const bool promote_k4 = w4_overlap && rank != 1u && (rank != 2u || os2_fast_guard_enabled()) &&
        resolve_w2c04_multi_strip_mode(job.micro_strips, M_full) == 41u &&
        choose_s1_wire_chunks(M_full, pipelined_codec) == 4u;
    const uint32_t local_strips = promote_k4 ? 4u : job.micro_strips;
    const std::vector<uint32_t> step_strips = plan_spd05_step_strips(
        local_strips, M_full, total_imgs, in_flight_w, steps, P_ranks);
    auto frame_strips_fn = [&](uint32_t s_idx, uint32_t img_idx) -> uint32_t {
        return plan_w2c04_frame_strips(local_strips, M_full, total_imgs, steps,
                                       s_idx, img_idx, step_strips);
    };
    auto step_wire_chunks_fn = [&](uint32_t s_idx) -> uint32_t {
        return choose_s1_wire_chunks_for_step(M_full, s_idx, pipelined_codec);
    };
    const bool edge5 = total_imgs == 1u && job.micro_strips == 0u && step_strips[0] == 5u;
    std::vector<std::vector<StripRange>> step_plans(steps);
    const std::vector<StripRange> s4_headtail_plan = plan_token_strips(M_full, 4u);
    uint32_t max_step_S = 1u;
    size_t   max_strip_rows = 0u;
    bool     has_s1_step = false;
    for (uint32_t s = 0u; s < steps; ++s) {
        step_plans[s] = edge5 ? plan_b1_edge5(M_full) : plan_token_strips(M_full, step_strips[s]);
        for (uint32_t im = 0u; im < total_imgs; ++im) {
            const uint32_t fs = frame_strips_fn(s, im);
            max_step_S = std::max<uint32_t>(max_step_S, fs);
            if (fs == 1u) {
                has_s1_step = true;
                max_strip_rows = std::max<size_t>(max_strip_rows, M_full);
            } else {
                const auto &pl = (fs == s4_headtail_plan.size()) ? s4_headtail_plan : step_plans[s];
                for (const auto &sr : pl) max_strip_rows = std::max<size_t>(max_strip_rows, sr.rows());
            }
        }
    }
    const uint32_t eff_S          = (total_imgs <= 1u) ? step_strips[0] : step_strips[steps / 2u];
    const uint32_t s1_wire_chunks = has_s1_step ? choose_s1_wire_chunks(M_full, pipelined_codec) : 1u;
    const uint32_t max_wire_chunks = has_s1_step
        ? std::max(step_wire_chunks_fn(0u), s1_wire_chunks) : 1u;

    {
        const size_t hot_elems = std::max<size_t>(max_strip_rows, static_cast<size_t>(M_full)) * D_run;
        const bool bf16_mode   = (dit_v6x::resolve_v6x_res_mode() == dit_v6x::V6xResMode::BF16);
        const size_t need_slots = bf16_mode ? ((rank == 0u) ? 4u : 5u) : ((rank == 0u) ? 6u : 8u);
        RecycleFloatVecPool::global().prefault(need_slots, hot_elems);
        if (bf16_mode) {
            RecycleU16VecPool::global().prefault(3u, hot_elems);
        }
    }

    uint32_t expected_rx_wire_msgs = 0u;
    for (uint32_t s = 0u; s < steps; ++s) {
        for (uint32_t im = 0u; im < total_imgs; ++im) {
            const uint32_t fs = frame_strips_fn(s, im);
            expected_rx_wire_msgs += (fs == 1u) ? step_wire_chunks_fn(s) : fs;
        }
    }

    out.eff_strips       = eff_S;
    out.total_images     = total_imgs;
    out.in_flight_used   = in_flight_w;
    out.step_strips_used = step_strips;

    std::atomic<uint32_t> total_nans{0u};
    std::atomic<uint32_t> blocks_exec{0u};
    std::atomic<uint32_t> chained_calls{0u};
    std::atomic<uint32_t> chained_blocks{0u};
    std::atomic<uint32_t> chained_fastrpc_calls{0u};
    std::atomic<uint32_t> chained_ops_dispatched{0u};

    auto run_v5_chained_range = [&](uint32_t step, uint32_t r_begin, uint32_t r_end,
                                    const std::vector<float> *x_in,
                                    std::vector<float> *x_out,
                                    const std::vector<float> &t_emb_vec,
                                    uint32_t last_ts, uint32_t last_te,
                                    bool x_already_on_dsp, bool keep_final_on_dsp,
                                    bool first_skip_norm1_in,
                                    const float *next_after_chain_eff_an1,
                                    bool *out_fused_next) -> bool {
        if (out_fused_next) *out_fused_next = false;
        if (r_end <= r_begin) return true;
        const size_t n_ch = static_cast<size_t>(r_end - r_begin);
        if constexpr (HfResidentBlockV5::supports_multi_block_chained()) {
            std::vector<HfResidentBlockV5 *> ch_blks;
            std::vector<const float *> ch_mods;
            ch_blks.reserve(n_ch);
            ch_mods.reserve(n_ch);
            for (uint32_t b = r_begin; b < r_end; ++b) {
                ch_blks.push_back(ctx.blocks[b - b0].get());
                ch_mods.push_back(adaln_cache.get(step, b - b0));
            }
            std::vector<ActiveDitStats> ch_stats;
            uint32_t n_rpc = 0u;
            if (!HfResidentBlockV5::forward_multi_block_chained(
                    ch_blks, x_in, M_full, ctx.cached_rope_cs.data(), &t_emb_vec,
                    x_out, &ch_stats, static_cast<int>(step), &ctx.shared_ws,
                    last_ts, last_te, x_already_on_dsp, keep_final_on_dsp,
                    n_txt_pad, ch_mods.data(), first_skip_norm1_in,
                    next_after_chain_eff_an1, &n_rpc)) {
                return false;
            }
            uint32_t ops_sum = 0u;
            for (const auto &st : ch_stats) ops_sum += st.n_batch_ops;
            if (out_fused_next && !ch_stats.empty()) {
                *out_fused_next = ch_stats.back().fused_next_norm1;
            }
            chained_calls.fetch_add(1u, std::memory_order_relaxed);
            chained_blocks.fetch_add(static_cast<uint32_t>(n_ch), std::memory_order_relaxed);
            chained_fastrpc_calls.fetch_add(n_rpc, std::memory_order_relaxed);
            chained_ops_dispatched.fetch_add(ops_sum, std::memory_order_relaxed);
            blocks_exec.fetch_add(static_cast<uint32_t>(n_ch), std::memory_order_relaxed);
            return true;
        } else {
            (void)first_skip_norm1_in; (void)next_after_chain_eff_an1;
            for (uint32_t b = r_begin; b < r_end; ++b) {
                const bool is_first = (b == r_begin);
                const bool is_last  = (b + 1u == r_end);
                const float *pm     = adaln_cache.get(step, b - b0);
                if (!ctx.blocks[b - b0]->forward_full(
                        (is_first && !x_already_on_dsp) ? x_in : nullptr,
                        M_full, ctx.cached_rope_cs.data(), &t_emb_vec,
                        (is_last && !keep_final_on_dsp) ? x_out : nullptr,
                        nullptr, static_cast<int>(step), &ctx.shared_ws,
                        is_last ? last_ts : 0u, is_last ? last_te : 0u,
                        is_first ? x_already_on_dsp : true,
                        is_last ? keep_final_on_dsp : true,
                        n_txt_pad, pm, 0u, 0u)) {
                    return false;
                }
                blocks_exec.fetch_add(1u, std::memory_order_relaxed);
            }
            return true;
        }
    };

    bool r0_dx_txt_prestaged      = false;
    bool r0_dx_txt_prestaged_bf16 = false;
    auto preclean_rank0_dx_and_txt = [&]() {
        if (rank != 0u || !v6_on || r0_dx_txt_prestaged) return;
        const auto rmode = dit_v6x::resolve_v6x_res_mode();
        if (rmode == dit_v6x::V6xResMode::F16 || rmode == dit_v6x::V6xResMode::COMPACT) return;
        const size_t txt_elems = static_cast<size_t>(n_txt_pad) * D_run;
        if (ctx.shared_ws.d_x_is_bf16) {
            if (ctx.shared_ws.d_x.ptr() == nullptr || txt_ref_bf16.size() < txt_elems) return;
            if (ctx.shared_ws.d_x_dirty_on_dsp && ctx.backend.mode() == BackendMode::FASTRPC_CDSP) {
                hf_op_desc_t dfl{};
                dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
                dfl.op_id  = HF_OP_NOP;
                dfl.va_a   = ctx.shared_ws.d_x.dsp_va();
                const size_t inv_sz = (ctx.shared_ws.d_x_dirty_bytes > 0u)
                    ? std::min<size_t>(ctx.shared_ws.d_x_dirty_bytes, ctx.shared_ws.d_x.size())
                    : ctx.shared_ws.d_x.size();
                dfl.size_a = static_cast<uint32_t>(inv_sz);
                dfl.flags  = HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
                hf_op_stats_t sfl{};
                ctx.backend.exec(dfl, sfl);
                ctx.shared_ws.d_x_dirty_on_dsp = false;
                ctx.shared_ws.d_x_dirty_bytes  = 0u;
            }
            uint16_t *dx16 = static_cast<uint16_t *>(ctx.shared_ws.d_x.ptr());
            std::memcpy(dx16, txt_ref_bf16.data(), txt_elems * sizeof(uint16_t));
            r0_dx_txt_prestaged      = true;
            r0_dx_txt_prestaged_bf16 = true;
            return;
        }
        if (ctx.shared_ws.v6x_compact_alloc || ctx.shared_ws.d_x_is_x16()) return;
        const uint32_t need_mod_b = static_cast<uint32_t>((b1 > 2u ? (b1 - 2u) : 0u) + 2u);
        if (!ctx.shared_ws.ensure(ctx.backend, M_full, D_run, 10240u, 128u, need_mod_b)) return;
        if (ctx.shared_ws.d_x_dirty_on_dsp && ctx.backend.mode() == BackendMode::FASTRPC_CDSP) {
            hf_op_desc_t dfl{};
            dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
            dfl.op_id  = HF_OP_NOP;
            dfl.va_a   = ctx.shared_ws.d_x.dsp_va();
            const size_t inv_sz = (ctx.shared_ws.d_x_dirty_bytes > 0u)
                ? std::min<size_t>(ctx.shared_ws.d_x_dirty_bytes, ctx.shared_ws.d_x.size())
                : ctx.shared_ws.d_x.size();
            dfl.size_a = static_cast<uint32_t>(inv_sz);
            dfl.flags  = HF_FLAG_A_IS_F32 | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
            hf_op_stats_t sfl{};
            ctx.backend.exec(dfl, sfl);
            ctx.shared_ws.d_x_dirty_on_dsp = false;
            ctx.shared_ws.d_x_dirty_bytes  = 0u;
        }
        float *dx_ptr = static_cast<float *>(ctx.shared_ws.d_x.ptr());
        hotpath_v5p2::stream_copy_f32_neon(dx_ptr, txt_ref.data(), txt_elems);
        r0_dx_txt_prestaged      = true;
        r0_dx_txt_prestaged_bf16 = false;
    };

    auto run_rank0_real_blocks = [&](uint32_t step, uint32_t image_id,
                                     const std::vector<float> &x_pred,
                                     const std::vector<float> *pre_emb_img,
                                     const std::vector<float> &t_emb_vec,
                                     HfWireEncoding wenc,
                                     PipelinedTxChannel &tx_ch,
                                     std::atomic<uint32_t> &blocks_exec_cnt,
                                     uint64_t &wait_tx_us_acc,
                                     const std::vector<uint16_t> *pre_emb_img_bf16 = nullptr) -> bool {
        const uint32_t cur_S   = frame_strips_fn(step, image_id);
        const uint32_t nr_end  = std::min<uint32_t>(4u, b1);
        const uint32_t b_last  = b1 - 1u;
        const float   *img_pe  = ctx.cached_rope_cs.data() + static_cast<size_t>(n_txt_pad) * 128u;
        const float   *full_pe = ctx.cached_rope_cs.data();

        const uint32_t chain_end = (cur_S > 1u) ? b_last : b1;
        std::vector<HfResidentBlockV5::ResidentChainedEntry> r0_entries;
        r0_entries.reserve(static_cast<size_t>(b1 > 2u ? (b1 - 2u) : 0u));
        for (uint32_t b = 2u; b < nr_end; ++b) {
            HfResidentBlockV5::ResidentChainedEntry e{};
            e.block           = ctx.blocks[b - b0].get();
            e.precomp_mod     = adaln_cache.get(step, b - b0);
            e.pe_cs           = img_pe;
            e.M               = M_img_pad;
            e.row_offset      = n_txt_pad;
            e.exact_txt       = 0u;
            e.inv_prefix_rows = (b == 2u) ? n_txt_pad : 0u;
            r0_entries.push_back(e);
        }
        for (uint32_t b = 4u; b < chain_end; ++b) {
            HfResidentBlockV5::ResidentChainedEntry e{};
            e.block           = ctx.blocks[b - b0].get();
            e.precomp_mod     = adaln_cache.get(step, b - b0);
            e.pe_cs           = full_pe;
            e.M               = M_full;
            e.row_offset      = 0u;
            e.exact_txt       = n_txt_pad;
            e.inv_prefix_rows = 0u;
            r0_entries.push_back(e);
        }

        bool r0_use_bf16 = HfResidentBlockV5::entries_use_v6x_bf16_x(r0_entries, static_cast<int>(step));
        if (r0_use_bf16 && cur_S > 1u && b_last >= 2u) {
            r0_use_bf16 = ctx.blocks[b_last - b0]->raw().route_for_step(static_cast<int>(step)).full_5op_bf16;
        }
        bool r0_use_f16 = (!r0_use_bf16) && HfResidentBlockV5::entries_use_v6x_fp16_x(r0_entries, static_cast<int>(step));
        if (r0_use_f16 && cur_S > 1u && b_last >= 2u) {
            r0_use_f16 = ctx.blocks[b_last - b0]->raw().route_for_step(static_cast<int>(step)).full_5op_fp16;
        }
        const size_t txt_elems = static_cast<size_t>(n_txt_pad) * D_run;
        const size_t img_elems = static_cast<size_t>(M_img_pad) * D_run;
        std::vector<float> emb_tmp_guard;
        const float *img_src_for_compact = nullptr;
        if (r0_use_f16 && dit_v6x::resolve_v6x_res_mode() == dit_v6x::V6xResMode::COMPACT) {
            if (dit_v6x::has_f16_unsafe_spike(txt_ref.data(), txt_elems)) {
                r0_use_f16 = false;
                ++ctx.shared_ws.counters.compact_spike_fallback_calls;
            } else if (pre_emb_img && pre_emb_img->size() == img_elems) {
                if (dit_v6x::has_f16_unsafe_spike(pre_emb_img->data(), img_elems)) {
                    r0_use_f16 = false;
                    ++ctx.shared_ws.counters.compact_spike_fallback_calls;
                } else {
                    img_src_for_compact = pre_emb_img->data();
                }
            } else {
                emb_tmp_guard.resize(img_elems);
                uint32_t ni = 0u, nipe = 0u;
                if (!ctx.embedders.embed_x_into(x_pred.data(), h_lat, w_lat, ni, nipe,
                                                emb_tmp_guard.data(), img_elems)) {
                    return false;
                }
                if (dit_v6x::has_f16_unsafe_spike(emb_tmp_guard.data(), img_elems)) {
                    r0_use_f16 = false;
                    ++ctx.shared_ws.counters.compact_spike_fallback_calls;
                } else {
                    img_src_for_compact = emb_tmp_guard.data();
                }
            }
        }
        const bool r0_use_x16 = r0_use_f16 || r0_use_bf16;
        const uint32_t need_mod_b = static_cast<uint32_t>(r0_entries.size() + 2u);
        if (r0_use_x16) {
            const bool keep_bf16_prestage = r0_use_bf16 && r0_dx_txt_prestaged &&
                                            r0_dx_txt_prestaged_bf16 && ctx.shared_ws.d_x_is_bf16;
            const void *prev_dx_ptr = ctx.shared_ws.d_x.ptr();
            if (!ctx.shared_ws.ensure_v6x_compact(ctx.backend, M_full, D_run, 10240u, 128u, need_mod_b, r0_use_bf16)) return false;
            r0_dx_txt_prestaged = keep_bf16_prestage && (ctx.shared_ws.d_x.ptr() == prev_dx_ptr);
        } else {
            if (r0_dx_txt_prestaged_bf16) r0_dx_txt_prestaged = false;
            if (!ctx.shared_ws.ensure(ctx.backend, M_full, D_run, 10240u, 128u, need_mod_b)) return false;
        }

        if (!r0_dx_txt_prestaged &&
            ctx.shared_ws.d_x_dirty_on_dsp && ctx.backend.mode() == BackendMode::FASTRPC_CDSP) {
            hf_op_desc_t dfl{};
            dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
            dfl.op_id  = HF_OP_NOP;
            dfl.va_a   = ctx.shared_ws.d_x.dsp_va();
            const size_t inv_sz = (ctx.shared_ws.d_x_dirty_bytes > 0u)
                ? std::min<size_t>(ctx.shared_ws.d_x_dirty_bytes, ctx.shared_ws.d_x.size())
                : ctx.shared_ws.d_x.size();
            dfl.size_a = static_cast<uint32_t>(inv_sz);
            dfl.flags  = (ctx.shared_ws.d_x_is_x16() ? 0u : HF_FLAG_A_IS_F32) |
                         HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
            hf_op_stats_t sfl{};
            ctx.backend.exec(dfl, sfl);
            ctx.shared_ws.d_x_dirty_on_dsp = false;
            ctx.shared_ws.d_x_dirty_bytes  = 0u;
        }

        if (r0_use_bf16) {
            uint16_t *dx16 = static_cast<uint16_t *>(ctx.shared_ws.d_x.ptr());
            if (!r0_dx_txt_prestaged) {
                if (txt_ref_bf16.size() >= txt_elems) {
                    std::memcpy(dx16, txt_ref_bf16.data(), txt_elems * sizeof(uint16_t));
                } else {
                    dit_v5_math::parallel_convert_f32_to_bf16_neon(dx16, txt_ref.data(), txt_elems);
                }
            }
            r0_dx_txt_prestaged      = false;
            r0_dx_txt_prestaged_bf16 = false;
            if (pre_emb_img_bf16 && pre_emb_img_bf16->size() == img_elems) {

                dit_v5_math::parallel_stream_copy_f32_neon(
                    reinterpret_cast<float *>(dx16 + txt_elems),
                    reinterpret_cast<const float *>(pre_emb_img_bf16->data()),
                    img_elems / 2u);
                if ((img_elems & 1u) != 0u) dx16[txt_elems + img_elems - 1u] = (*pre_emb_img_bf16)[img_elems - 1u];
            } else if (pre_emb_img && pre_emb_img->size() == img_elems) {
                dit_v5_math::parallel_convert_f32_to_bf16_neon(dx16 + txt_elems, pre_emb_img->data(), img_elems);
            } else {

                uint32_t ni = 0u, nipe = 0u;
                if (!ctx.embedders.embed_x_into_bf16(x_pred.data(), h_lat, w_lat, ni, nipe,
                                                     dx16 + txt_elems, img_elems)) {
                    return false;
                }
            }
            ctx.shared_ws.d_x_is_f16  = false;
            ctx.shared_ws.d_x_is_bf16 = true;
        } else if (r0_use_f16) {
            r0_dx_txt_prestaged      = false;
            r0_dx_txt_prestaged_bf16 = false;
            uint16_t *dx16 = static_cast<uint16_t *>(ctx.shared_ws.d_x.ptr());
            dit_v5_math::parallel_convert_f32_to_f16_neon(dx16, txt_ref.data(), txt_elems);
            if (img_src_for_compact) {
                dit_v5_math::parallel_convert_f32_to_f16_neon(dx16 + txt_elems, img_src_for_compact, img_elems);
            } else if (pre_emb_img && pre_emb_img->size() == img_elems) {
                dit_v5_math::parallel_convert_f32_to_f16_neon(dx16 + txt_elems, pre_emb_img->data(), img_elems);
            } else {
                auto emb_tmp = RecycleFloatVecPool::global().acquire(img_elems);
                uint32_t ni = 0u, nipe = 0u;
                if (!ctx.embedders.embed_x_into(x_pred.data(), h_lat, w_lat, ni, nipe,
                                                emb_tmp.data(), img_elems)) {
                    RecycleFloatVecPool::global().recycle(std::move(emb_tmp));
                    return false;
                }
                dit_v5_math::parallel_convert_f32_to_f16_neon(dx16 + txt_elems, emb_tmp.data(), img_elems);
                RecycleFloatVecPool::global().recycle(std::move(emb_tmp));
            }
            ctx.shared_ws.d_x_is_f16  = true;
            ctx.shared_ws.d_x_is_bf16 = false;
        } else {
            float *dx_ptr = static_cast<float *>(ctx.shared_ws.d_x.ptr());
            if (!r0_dx_txt_prestaged) {
                hotpath_v5p2::stream_copy_f32_neon(dx_ptr, txt_ref.data(), txt_elems);
            }
            r0_dx_txt_prestaged = false;
            if (!emb_tmp_guard.empty()) {

                dit_v5_math::parallel_stream_copy_f32_neon(dx_ptr + txt_elems, emb_tmp_guard.data(), img_elems);
            } else if (pre_emb_img && pre_emb_img->size() == img_elems) {

                dit_v5_math::parallel_stream_copy_f32_neon(dx_ptr + txt_elems, pre_emb_img->data(), img_elems);
            } else {
                uint32_t ni = 0u, nipe = 0u;
                if (!ctx.embedders.embed_x_into(x_pred.data(), h_lat, w_lat, ni, nipe,
                                                dx_ptr + txt_elems, img_elems)) {
                    return false;
                }
            }
            ctx.shared_ws.d_x_is_f16  = false;
            ctx.shared_ws.d_x_is_bf16 = false;
        }
        ctx.shared_ws.d_x.sync_to_device();

        const float *pm_last  = adaln_cache.get(step, b_last - b0);
        if (cur_S > 1u) {

            bool chain_fused_last = false;
            if (!r0_entries.empty()) {
                std::vector<ActiveDitStats> ch_stats;
                uint32_t n_rpc = 0u;
                const bool last_uses_op90 = ctx.blocks[b_last - b0]->raw().route_for_step(static_cast<int>(step)).v6x_qkv_f32;
                const float *nxt_an1 = (b_last > 4u && !last_uses_op90) ? pm_last : nullptr;
                if (!HfResidentBlockV5::forward_multi_block_chained_entries(
                        r0_entries, nullptr, M_full, full_pe, &t_emb_vec,
                        nullptr, &ch_stats, static_cast<int>(step), &ctx.shared_ws,
                        false, true,
                        false, nxt_an1, &n_rpc)) {
                    return false;
                }
                uint32_t ops_sum = 0u;
                for (const auto &st : ch_stats) ops_sum += st.n_batch_ops;
                if (!ch_stats.empty() && b_last > 4u) {
                    chain_fused_last = ch_stats.back().fused_next_norm1;
                }
                chained_calls.fetch_add(1u, std::memory_order_relaxed);
                chained_blocks.fetch_add(static_cast<uint32_t>(r0_entries.size()), std::memory_order_relaxed);
                chained_fastrpc_calls.fetch_add(n_rpc, std::memory_order_relaxed);
                chained_ops_dispatched.fetch_add(ops_sum, std::memory_order_relaxed);
                blocks_exec_cnt.fetch_add(static_cast<uint32_t>(r0_entries.size()), std::memory_order_relaxed);
            }
            std::vector<float> dummy_empty;
            auto cb = [&](const StripRange &sr, const float *sp_f32,
                          const uint16_t *sp_u16, bool sp_is_bf16) -> bool {

                return tx_ch.encode_and_push_inplace(
                    1u, HF_WIRE_MSG_ACT_STRIP, step, image_id,
                    wire_pack_strip_tag(b1, sr.num_strips, sr.strip_idx),
                    sr.rows(), D_run, strip_chrms_txt_rows(sr, n_txt_pad),
                    1u, wenc, sp_f32, sp_u16, &ctx.shared_ws.strip_f32_scratch,
                    &wait_tx_us_acc, sp_is_bf16);
            };
            if (!ctx.blocks[b_last - b0]->forward_and_emit_strips_x16(
                    dummy_empty, M_full, full_pe, &t_emb_vec,
                    cur_S, static_cast<int>(step), &ctx.shared_ws, cb, nullptr,
                    true, n_txt_pad, pm_last, chain_fused_last, edge5)) {
                return false;
            }
            blocks_exec_cnt.fetch_add(1u);
        } else {

            if (tx_ch.use_compact_async_tx()) {
                if (!r0_entries.empty()) {
                    std::vector<ActiveDitStats> ch_stats;
                    uint32_t n_rpc = 0u;
                    if (!HfResidentBlockV5::forward_multi_block_chained_entries(
                            r0_entries, nullptr, M_full, full_pe, &t_emb_vec,
                            nullptr, &ch_stats, static_cast<int>(step), &ctx.shared_ws,
                            false, false,
                            false, nullptr, &n_rpc)) {
                        return false;
                    }
                    uint32_t ops_sum = 0u;
                    for (const auto &st : ch_stats) ops_sum += st.n_batch_ops;
                    chained_calls.fetch_add(1u, std::memory_order_relaxed);
                    chained_blocks.fetch_add(static_cast<uint32_t>(r0_entries.size()), std::memory_order_relaxed);
                    chained_fastrpc_calls.fetch_add(n_rpc, std::memory_order_relaxed);
                    chained_ops_dispatched.fetch_add(ops_sum, std::memory_order_relaxed);
                    blocks_exec_cnt.fetch_add(static_cast<uint32_t>(r0_entries.size()), std::memory_order_relaxed);
                } else {
                    if (!ctx.blocks[b_last - b0]->forward_full(nullptr, M_full, full_pe, &t_emb_vec,
                                                               nullptr, nullptr, static_cast<int>(step), &ctx.shared_ws,
                                                               0u, 0u, false, false,
                                                               n_txt_pad, pm_last, 0u, 0u)) {
                        return false;
                    }
                    blocks_exec_cnt.fetch_add(1u);
                }
                const auto ts0 = std::chrono::steady_clock::now();
                ctx.shared_ws.d_x.sync_from_device();
                const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                ctx.shared_ws.counters.add_sync_from_dev(ctx.shared_ws.d_x.size(), sms);
                const bool      dx_x16 = ctx.shared_ws.d_x_is_x16();
                const float    *dx_f32 = dx_x16 ? nullptr : static_cast<const float *>(ctx.shared_ws.d_x.ptr());
                const uint16_t *dx_f16 = dx_x16 ? static_cast<const uint16_t *>(ctx.shared_ws.d_x.ptr()) : nullptr;
                if (!tx_ch.encode_and_push_inplace(
                        1u, HF_WIRE_MSG_ACT_FRAME, step, image_id, b1,
                        M_full, D_run, n_txt_pad, step_wire_chunks_fn(step), wenc,
                        dx_f32, dx_f16, &ctx.shared_ws.strip_f32_scratch, &wait_tx_us_acc,
                        ctx.shared_ws.d_x_is_bf16)) {
                    return false;
                }
            } else {
                AsyncTxFrame tf{};
                tf.dst_rank       = 1u;
                tf.msg_type       = HF_WIRE_MSG_ACT_FRAME;
                tf.step_idx       = step;
                tf.image_id       = image_id;
                tf.block_id       = b1;
                tf.rows           = M_full;
                tf.cols           = D_run;
                tf.chrms_txt_rows = n_txt_pad;
                tf.wire_chunks    = step_wire_chunks_fn(step);
                tf.enc            = wenc;
                tf.data           = tx_ch.acquire_f32(static_cast<size_t>(M_full) * D_run);
                if (!r0_entries.empty()) {
                    std::vector<ActiveDitStats> ch_stats;
                    uint32_t n_rpc = 0u;
                    if (!HfResidentBlockV5::forward_multi_block_chained_entries(
                            r0_entries, nullptr, M_full, full_pe, &t_emb_vec,
                            &tf.data, &ch_stats, static_cast<int>(step), &ctx.shared_ws,
                            false, false,
                            false, nullptr, &n_rpc)) {
                        return false;
                    }
                    uint32_t ops_sum = 0u;
                    for (const auto &st : ch_stats) ops_sum += st.n_batch_ops;
                    chained_calls.fetch_add(1u, std::memory_order_relaxed);
                    chained_blocks.fetch_add(static_cast<uint32_t>(r0_entries.size()), std::memory_order_relaxed);
                    chained_fastrpc_calls.fetch_add(n_rpc, std::memory_order_relaxed);
                    chained_ops_dispatched.fetch_add(ops_sum, std::memory_order_relaxed);
                    blocks_exec_cnt.fetch_add(static_cast<uint32_t>(r0_entries.size()), std::memory_order_relaxed);
                } else {
                    if (!ctx.blocks[b_last - b0]->forward_full(nullptr, M_full, full_pe, &t_emb_vec,
                                                               &tf.data, nullptr, static_cast<int>(step), &ctx.shared_ws,
                                                               0u, 0u, false, false,
                                                               n_txt_pad, pm_last, 0u, 0u)) {
                        return false;
                    }
                    blocks_exec_cnt.fetch_add(1u);
                }
                if (!tx_ch.push(std::move(tf), &wait_tx_us_acc)) return false;
            }
        }
        return true;
    };

    static const bool os2_guard_en = []() -> bool {
        const char *e = std::getenv("HF_OS2_GUARD_FRAME");
        return (!e || e[0] != '0');
    }();
    const bool guard_frame = os2_guard_en && (rank == 2u && rank < final_rank && B_per_batch > 1u);
    std::vector<float> checked_out;
    auto count_invalid = [](const std::vector<float> &frame) -> uint32_t {
        uint32_t count = 0u;
        for (float value : frame) {
            uint32_t u = 0u;
            std::memcpy(&u, &value, sizeof(u));
            count += ((u & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
        }
        return count;
    };
    bool rx_use_bf16 = (rank > 0u) && (dit_v6x::resolve_v6x_res_mode() == dit_v6x::V6xResMode::BF16) && !ctx.blocks.empty();
    if (rx_use_bf16) {
        for (uint32_t stp = 0u; stp < steps && rx_use_bf16; ++stp) {
            if (!ctx.blocks[0]->raw().route_for_step(static_cast<int>(stp)).full_5op_bf16) {
                rx_use_bf16 = false;
            }
        }
    }
    auto all_range_bf16 = [&](uint32_t stp, uint32_t rb, uint32_t re) -> bool {
        if (dit_v6x::resolve_v6x_res_mode() != dit_v6x::V6xResMode::BF16) return false;
        if (re <= rb) return false;
        for (uint32_t b = rb; b < re; ++b) {
            if (!ctx.blocks[b - b0]->raw().route_for_step(static_cast<int>(stp)).full_5op_bf16) {
                return false;
            }
        }
        return true;
    };
    auto stage_bf16_to_ws_dx = [&](const uint16_t *src_u16, size_t n_el, uint32_t need_mod_b) -> bool {
        if (!ctx.shared_ws.ensure_v6x_compact(ctx.backend, M_full, D_run, 10240u, 128u, need_mod_b, true)) {
            return false;
        }
        if (ctx.shared_ws.d_x_dirty_on_dsp && ctx.backend.mode() == BackendMode::FASTRPC_CDSP) {
            const auto tn0 = std::chrono::steady_clock::now();
            hf_op_desc_t dfl{};
            dfl.magic = HF_ABI_MAGIC; dfl.abi_version = HF_ABI_VERSION;
            dfl.op_id = HF_OP_NOP;
            dfl.va_a  = ctx.shared_ws.d_x.dsp_va();
            const size_t inv_sz = (ctx.shared_ws.d_x_dirty_bytes > 0u)
                ? std::min<size_t>(ctx.shared_ws.d_x_dirty_bytes, ctx.shared_ws.d_x.size())
                : ctx.shared_ws.d_x.size();
            dfl.size_a = static_cast<uint32_t>(inv_sz);
            dfl.flags  = (ctx.shared_ws.d_x_is_x16() ? 0u : HF_FLAG_A_IS_F32) |
                         HF_FLAG_EXT_C_ON_DSP | HF_FLAG_B_STATIC;
            hf_op_stats_t sfl{};
            if (ctx.backend.exec(dfl, sfl) != 0 || sfl.rc != 0) return false;
            const double nms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
            ctx.shared_ws.d_x_dirty_on_dsp = false;
            ctx.shared_ws.d_x_dirty_bytes  = 0u;
            ++ctx.shared_ws.counters.fastrpc_count;
            ++ctx.shared_ws.counters.standalone_nop_fastrpc;
            ctx.shared_ws.counters.standalone_nop_ms += nms;
            ctx.shared_ws.counters.boundary_ms       += nms;
        }
        const auto tc0 = std::chrono::steady_clock::now();
        uint16_t *dx16 = static_cast<uint16_t *>(ctx.shared_ws.d_x.ptr());
        if ((n_el & 1u) == 0u) {
            dit_v5_math::parallel_stream_copy_f32_neon(
                reinterpret_cast<float *>(dx16), reinterpret_cast<const float *>(src_u16), n_el / 2u);
        } else {
            std::memcpy(dx16, src_u16, n_el * sizeof(uint16_t));
        }
        const double cm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        ctx.shared_ws.d_x_is_f16  = false;
        ctx.shared_ws.d_x_is_bf16 = true;
        const auto ts0 = std::chrono::steady_clock::now();
        if (!ctx.shared_ws.d_x.sync_to_device()) return false;
        const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        ctx.shared_ws.d_x_needs_host_sync = false;
        ctx.shared_ws.d_x_l2_clean_from_strip0 = false;
        ctx.shared_ws.counters.copy_in_ms  += cm_ms;
        ctx.shared_ws.counters.boundary_ms += cm_ms;
        ctx.shared_ws.counters.add_sync_to_dev(ctx.shared_ws.d_x.size(), sms);
        return true;
    };

    std::vector<std::vector<uint16_t>> guard_parts;
    auto run_worker_real_tail_and_emit = [&](uint32_t step, uint32_t image_id,
                                             bool first_blk_done_on_dsp,
                                             bool prev_fused_norm1,
                                             std::vector<float> &h_state,
                                             const std::vector<float> &t_emb_vec,
                                             HfWireEncoding wenc,
                                             PipelinedTxChannel &tx_ch,
                                             AsyncFinalLayerChannel &final_ch,
                                             uint64_t &wait_tx_us_acc,
                                             bool prefer_direct_final = false,
                                             std::vector<uint16_t> *h_state_bf16 = nullptr) -> bool {
        const uint32_t cur_S   = frame_strips_fn(step, image_id);
        const auto    &cur_pl  = (cur_S == s4_headtail_plan.size()) ? s4_headtail_plan : step_plans[step];
        const uint32_t next_b  = first_blk_done_on_dsp ? (b0 + 1u) : b0;
        const uint32_t ts_last = ((b1 - 1u) == 33u) ? n_txt_pad : 0u;
        const uint32_t te_last = ((b1 - 1u) == 33u) ? (n_txt_pad + n_img) : 0u;
        const size_t   nelem   = static_cast<size_t>(M_full) * D_run;
        const bool has_bf16_in = (!first_blk_done_on_dsp) && (h_state_bf16 != nullptr) &&
                                 (h_state_bf16->size() == nelem);
        auto ensure_f32_fallback = [&]() {
            if (has_bf16_in && h_state.size() != nelem) {
                h_state = RecycleFloatVecPool::global().acquire(nelem);
                dit_v5_math::parallel_convert_bf16_to_f32_neon(h_state.data(), h_state_bf16->data(), nelem);
            }
        };

        if (guard_frame) {
            const bool streamed = first_blk_done_on_dsp;
            if (b1 > 33u || (streamed ? (cur_S < 2u || guard_parts.size() != cur_S || next_b >= b1)
                                      : (!has_bf16_in && h_state.size() != nelem))) return false;
            if (streamed || os2_fast_guard_enabled()) {
                std::vector<uint16_t> replay;
                const bool direct_bf16_in = streamed || (has_bf16_in && all_range_bf16(step, b0, b1));
                if (!direct_bf16_in) ensure_f32_fallback();
                for (unsigned pass = 0u; pass < 2u; ++pass) {
                    if (streamed && pass == 0u) {

                        if (!run_v5_chained_range(step, next_b, b1, nullptr, nullptr, t_emb_vec,
                                                  0u, 0u, true, false, prev_fused_norm1, nullptr, nullptr)) {
                            return false;
                        }
                    } else if (direct_bf16_in) {
                        if (!stage_bf16_to_ws_dx(h_state_bf16->data(), nelem,
                                                 static_cast<uint32_t>((b1 - b0) + 2u))) {
                            return false;
                        }
                        if (!run_v5_chained_range(step, b0, b1, nullptr, nullptr, t_emb_vec,
                                                  0u, 0u, false, false, false, nullptr, nullptr)) {
                            return false;
                        }
                    } else if (!run_v5_chained_range(step, b0, b1, &h_state, nullptr, t_emb_vec,
                                                     0u, 0u, false, false, false, nullptr, nullptr)) {
                        return false;
                    }
                    const auto ts0 = std::chrono::steady_clock::now();
                    if (!ctx.shared_ws.d_x.sync_from_device()) return false;
                    const double sms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ts0).count();
                    ctx.shared_ws.counters.add_sync_from_dev(ctx.shared_ws.d_x.size(), sms);
                    const bool dx_x16 = ctx.shared_ws.d_x_is_x16();
                    const uint32_t bad = dx_x16
                        ? count_nonfinite_u16_parallel(
                              static_cast<const uint16_t *>(ctx.shared_ws.d_x.ptr()), nelem, ctx.shared_ws.d_x_is_bf16)
                        : count_nonfinite_f32_parallel(
                              static_cast<const float *>(ctx.shared_ws.d_x.ptr()), nelem);
                    if (streamed && bad && pass == 0u) {

                        replay.reserve(nelem);
                        for (const auto &part : guard_parts) replay.insert(replay.end(), part.begin(), part.end());
                        if (replay.size() != nelem) return false;
                        h_state_bf16 = &replay;
                    }
                    if (bad || pass) {
                        const uint32_t in_bad = direct_bf16_in
                            ? count_nonfinite_u16_parallel(h_state_bf16->data(), nelem, true)
                            : count_nonfinite_f32_parallel(h_state.data(), nelem);
                        std::fprintf(stderr, "[HETERO-FRAME-CHECK] job=%u step=%u img=%u pass=%u nonfinite=%u in_bad=%u\n",
                                     static_cast<unsigned>(job.job_id), step, image_id, pass, bad, in_bad);
                        if (bad && (pass || in_bad)) return false;
                    }
                    if (!bad) break;
                }
                const bool      dx_x16 = ctx.shared_ws.d_x_is_x16();
                const float    *dx_f32 = dx_x16 ? nullptr : static_cast<const float *>(ctx.shared_ws.d_x.ptr());
                const uint16_t *dx_f16 = dx_x16 ? static_cast<const uint16_t *>(ctx.shared_ws.d_x.ptr()) : nullptr;
                if (cur_S == 1u) {
                    return tx_ch.encode_and_push_inplace(static_cast<uint16_t>(rank + 1u),
                        HF_WIRE_MSG_ACT_FRAME, step, image_id, b1, M_full, D_run, n_txt_pad,
                        step_wire_chunks_fn(step), wenc, dx_f32, dx_f16, &ctx.shared_ws.strip_f32_scratch,
                        &wait_tx_us_acc, ctx.shared_ws.d_x_is_bf16);
                }
                for (const auto &sr : cur_pl) {
                    const size_t off_el = static_cast<size_t>(sr.row_begin) * D_run;
                    const float    *sp_f32 = dx_f32 ? (dx_f32 + off_el) : nullptr;
                    const uint16_t *sp_f16 = dx_f16 ? (dx_f16 + off_el) : nullptr;
                    if (!tx_ch.encode_and_push_inplace(static_cast<uint16_t>(rank + 1u),
                        HF_WIRE_MSG_ACT_STRIP, step, image_id, wire_pack_strip_tag(b1, sr.num_strips, sr.strip_idx),
                        sr.rows(), D_run, strip_chrms_txt_rows(sr, n_txt_pad), 1u, wenc,
                        sp_f32, sp_f16, &ctx.shared_ws.strip_f32_scratch, &wait_tx_us_acc,
                        ctx.shared_ws.d_x_is_bf16)) {
                        return false;
                    }
                }
                return true;
            }
            ensure_f32_fallback();
            for (unsigned pass = 0u; pass < 2u; ++pass) {
                if (!run_v5_chained_range(step, b0, b1, &h_state, &checked_out, t_emb_vec,
                                          0u, 0u, false, false, false, nullptr, nullptr)) {
                    return false;
                }
                if (checked_out.size() != nelem) return false;
                const uint32_t bad = count_invalid(checked_out);
                if (bad || pass) {
                    std::fprintf(stderr, "[HETERO-FRAME-CHECK] job=%u step=%u img=%u pass=%u nonfinite=%u in_bad=%u\n",
                                 static_cast<unsigned>(job.job_id), step, image_id, pass, bad, count_invalid(h_state));
                }
                if (!bad) break;
                if (pass || count_invalid(h_state)) return false;
            }
            if (cur_S == 1u) {
                return tx_ch.encode_and_push_inplace(static_cast<uint16_t>(rank + 1u),
                    HF_WIRE_MSG_ACT_FRAME, step, image_id, b1, M_full, D_run, n_txt_pad,
                    step_wire_chunks_fn(step), wenc, checked_out.data(), nullptr, nullptr, &wait_tx_us_acc);
            }
            for (const auto &sr : cur_pl) {
                const float *sp = checked_out.data() + static_cast<size_t>(sr.row_begin) * D_run;
                if (!tx_ch.encode_and_push_inplace(static_cast<uint16_t>(rank + 1u),
                    HF_WIRE_MSG_ACT_STRIP, step, image_id, wire_pack_strip_tag(b1, sr.num_strips, sr.strip_idx),
                    sr.rows(), D_run, strip_chrms_txt_rows(sr, n_txt_pad), 1u, wenc, sp, nullptr, nullptr, &wait_tx_us_acc)) {
                    return false;
                }
            }
            return true;
        }

        if (rank < final_rank) {
            if (cur_S > 1u) {
                const uint32_t b_last = b1 - 1u;
                const float *pm_last  = adaln_cache.get(step, b_last - b0);
                bool skip_n1_last     = prev_fused_norm1;
                if (b_last > next_b) {
                    const bool last_uses_op90 = ctx.blocks[b_last - b0]->raw().route_for_step(static_cast<int>(step)).v6x_qkv_f32;
                    const bool direct_bf16_in = has_bf16_in && all_range_bf16(step, next_b, b_last);
                    if (direct_bf16_in) {
                        if (!stage_bf16_to_ws_dx(h_state_bf16->data(), nelem,
                                                 static_cast<uint32_t>((b_last - next_b) + 2u))) {
                            return false;
                        }
                    } else if (has_bf16_in) {
                        ensure_f32_fallback();
                    }
                    if (!run_v5_chained_range(step, next_b, b_last,
                                              (first_blk_done_on_dsp || direct_bf16_in) ? nullptr : &h_state,
                                              nullptr, t_emb_vec, 0u, 0u,
                                              first_blk_done_on_dsp, true,
                                              prev_fused_norm1, last_uses_op90 ? nullptr : pm_last, &skip_n1_last)) {
                        return false;
                    }
                }
                auto cb = [&](const StripRange &sr, const float *sp_f32,
                              const uint16_t *sp_u16, bool sp_is_bf16) -> bool {

                    return tx_ch.encode_and_push_inplace(
                        static_cast<uint16_t>(rank + 1u), HF_WIRE_MSG_ACT_STRIP, step, image_id,
                        wire_pack_strip_tag(b1, sr.num_strips, sr.strip_idx),
                        sr.rows(), D_run, strip_chrms_txt_rows(sr, n_txt_pad),
                        1u, wenc, sp_f32, sp_u16, &ctx.shared_ws.strip_f32_scratch,
                        &wait_tx_us_acc, sp_is_bf16);
                };
                if (b_last >= next_b) {
                    const bool on_dsp_last = first_blk_done_on_dsp || (b_last > next_b);
                    if (!on_dsp_last && has_bf16_in) ensure_f32_fallback();
                    if (!ctx.blocks[b_last - b0]->forward_and_emit_strips_x16(
                            h_state, M_full, ctx.cached_rope_cs.data(), &t_emb_vec,
                            cur_S, static_cast<int>(step), &ctx.shared_ws, cb, nullptr,
                            on_dsp_last, n_txt_pad, pm_last,
                            on_dsp_last ? skip_n1_last : false, edge5)) {
                        return false;
                    }
                    blocks_exec.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    if (has_bf16_in) {
                        for (const auto &sr : cur_pl) {
                            const uint16_t *sp16 = h_state_bf16->data() + static_cast<size_t>(sr.row_begin) * D_run;
                            if (!cb(sr, nullptr, sp16, true)) return false;
                        }
                    } else {
                        for (const auto &sr : cur_pl) {
                            const float *sp = h_state.data() + static_cast<size_t>(sr.row_begin) * D_run;
                            if (!cb(sr, sp, nullptr, false)) return false;
                        }
                    }
                }
            } else {
                const bool direct_bf16_in = has_bf16_in && all_range_bf16(step, next_b, b1);
                if (direct_bf16_in) {
                    if (!stage_bf16_to_ws_dx(h_state_bf16->data(), nelem,
                                             static_cast<uint32_t>((b1 - next_b) + 2u))) {
                        return false;
                    }
                } else if (has_bf16_in) {
                    ensure_f32_fallback();
                }
                if (tx_ch.use_compact_async_tx()) {

                    if (!run_v5_chained_range(step, next_b, b1,
                                              (first_blk_done_on_dsp || direct_bf16_in) ? nullptr : &h_state,
                                              nullptr, t_emb_vec, 0u, 0u,
                                              first_blk_done_on_dsp, false,
                                              prev_fused_norm1, nullptr, nullptr)) {
                        return false;
                    }
                    const auto ts0 = std::chrono::steady_clock::now();
                    ctx.shared_ws.d_x.sync_from_device();
                    const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                    ctx.shared_ws.counters.add_sync_from_dev(ctx.shared_ws.d_x.size(), sms);
                    const bool      dx_x16 = ctx.shared_ws.d_x_is_x16();
                    const float    *dx_f32 = dx_x16 ? nullptr : static_cast<const float *>(ctx.shared_ws.d_x.ptr());
                    const uint16_t *dx_f16 = dx_x16 ? static_cast<const uint16_t *>(ctx.shared_ws.d_x.ptr()) : nullptr;
                    if (!tx_ch.encode_and_push_inplace(
                            static_cast<uint16_t>(rank + 1u), HF_WIRE_MSG_ACT_FRAME, step, image_id, b1,
                            M_full, D_run, n_txt_pad, step_wire_chunks_fn(step), wenc,
                            dx_f32, dx_f16, &ctx.shared_ws.strip_f32_scratch, &wait_tx_us_acc,
                            ctx.shared_ws.d_x_is_bf16)) {
                        return false;
                    }
                } else {
                    AsyncTxFrame tf{};
                    tf.dst_rank       = static_cast<uint16_t>(rank + 1u);
                    tf.msg_type       = HF_WIRE_MSG_ACT_FRAME;
                    tf.step_idx       = step;
                    tf.image_id       = image_id;
                    tf.block_id       = b1;
                    tf.rows           = M_full;
                    tf.cols           = D_run;
                    tf.chrms_txt_rows = n_txt_pad;
                    tf.wire_chunks    = step_wire_chunks_fn(step);
                    tf.enc            = wenc;
                    tf.data           = tx_ch.acquire_f32(static_cast<size_t>(M_full) * D_run);
                    if (!run_v5_chained_range(step, next_b, b1,
                                              (first_blk_done_on_dsp || direct_bf16_in) ? nullptr : &h_state,
                                              &tf.data, t_emb_vec, 0u, 0u,
                                              first_blk_done_on_dsp, false,
                                              prev_fused_norm1, nullptr, nullptr)) {
                        return false;
                    }
                    if (!tx_ch.push(std::move(tf), &wait_tx_us_acc)) return false;
                }
            }
        } else {
            const float    *r3_img_ptr  = h_state.data();
            const uint16_t *r3_img_bf16 = nullptr;
            if (b1 > next_b) {
                const bool direct_bf16_in = has_bf16_in && all_range_bf16(step, next_b, b1);
                if (direct_bf16_in) {
                    if (!stage_bf16_to_ws_dx(h_state_bf16->data(), nelem,
                                             static_cast<uint32_t>((b1 - next_b) + 2u))) {
                        return false;
                    }
                } else if (has_bf16_in) {
                    ensure_f32_fallback();
                }
                if (!run_v5_chained_range(step, next_b, b1,
                                          (first_blk_done_on_dsp || direct_bf16_in) ? nullptr : &h_state,
                                          nullptr, t_emb_vec, ts_last, te_last,
                                          first_blk_done_on_dsp, false,
                                          prev_fused_norm1, nullptr, nullptr)) {
                    return false;
                }
                const auto ts0 = std::chrono::steady_clock::now();
                ctx.shared_ws.d_x.sync_from_device();
                const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                ctx.shared_ws.counters.add_sync_from_dev(ctx.shared_ws.d_x.size(), sms);
                if (ctx.shared_ws.d_x_is_bf16) {

                    r3_img_bf16 = static_cast<const uint16_t *>(ctx.shared_ws.d_x.ptr()) +
                                  static_cast<size_t>(ts_last) * D_run;
                } else if (ctx.shared_ws.d_x_is_x16()) {
                    const size_t img_el = static_cast<size_t>(te_last - ts_last) * D_run;
                    if (h_state.size() < img_el) {
                        h_state = RecycleFloatVecPool::global().acquire(img_el);
                    }
                    const uint16_t *src16 = static_cast<const uint16_t *>(ctx.shared_ws.d_x.ptr()) +
                                            static_cast<size_t>(ts_last) * D_run;
                    dit_v5_math::parallel_convert_f16_to_f32_neon(h_state.data(), src16, img_el);
                    r3_img_ptr = h_state.data();
                } else {
                    r3_img_ptr = static_cast<const float *>(ctx.shared_ws.d_x.ptr()) +
                                 static_cast<size_t>(ts_last) * D_run;
                }
            } else if (has_bf16_in) {
                ensure_f32_fallback();
                r3_img_ptr = h_state.data();
            }
            if (final_ch.is_async()) {
                AsyncFinalLayerChannel::Item fit{};
                fit.step      = step;
                fit.image_id  = image_id;
                if (prefer_direct_final) {

                    fit.precomp_vel = tx_ch.acquire_f32(lat_el);
                    const bool fl_ok = r3_img_bf16
                        ? ctx.final_layer.forward_to_velocity_bf16(r3_img_bf16, h_lat, w_lat, t_emb_vec, fit.precomp_vel)
                        : ctx.final_layer.forward_to_velocity(r3_img_ptr, h_lat, w_lat, t_emb_vec, fit.precomp_vel);
                    if (!fl_ok) {
                        tx_ch.recycle_f32(std::move(fit.precomp_vel));
                        return false;
                    }
                    fit.has_precomp_vel = true;
                } else if (r3_img_bf16 != nullptr) {

                    fit.t_emb_vec = t_emb_vec;
                    const size_t img_el = static_cast<size_t>(n_img) * D_run;
                    fit.img_state_bf16 = RecycleU16VecPool::global().acquire(img_el);
                    dit_v5_math::parallel_stream_copy_f32_neon(
                        reinterpret_cast<float *>(fit.img_state_bf16.data()),
                        reinterpret_cast<const float *>(r3_img_bf16),
                        img_el / 2u);
                    if ((img_el & 1u) != 0u) fit.img_state_bf16[img_el - 1u] = r3_img_bf16[img_el - 1u];
                    fit.has_bf16_state = true;
                } else {
                    fit.t_emb_vec = t_emb_vec;
                    const size_t img_el = static_cast<size_t>(n_img) * D_run;
                    fit.img_state = tx_ch.acquire_f32(img_el);
                    dit_v5_math::parallel_stream_copy_f32_neon(fit.img_state.data(), r3_img_ptr, img_el);
                }
                if (!final_ch.submit(std::move(fit), &wait_tx_us_acc)) return false;
            } else {
                AsyncTxFrame vf{};
                vf.dst_rank = 0u;
                vf.msg_type = HF_WIRE_MSG_LATENT;
                vf.step_idx = step;
                vf.image_id = image_id;
                vf.block_id = 34u;
                vf.rows     = 16u * h_lat;
                vf.cols     = w_lat;
                vf.enc      = v6_latent_wire_encoding();
                const bool fl_ok = r3_img_bf16
                    ? ctx.final_layer.forward_to_velocity_bf16(r3_img_bf16, h_lat, w_lat, t_emb_vec, vf.data)
                    : ctx.final_layer.forward_to_velocity(r3_img_ptr, h_lat, w_lat, t_emb_vec, vf.data);
                if (!fl_ok) {
                    return false;
                }
                if (!tx_ch.push(std::move(vf), &wait_tx_us_acc)) return false;
            }
        }
        return true;
    };

    double dit_compute_ms            = 0.0;
    double dit_wall_ms               = 0.0;
    double vae_wall_ms               = 0.0;
    uint64_t wait_rx_us              = 0u;
    uint64_t wait_tx_us              = 0u;
    uint64_t ring_closure_us         = 0u;
    double ramp_up_ms                = 0.0;
    double active_end_ms             = 0.0;
    double codec_overlap_saved_ms    = 0.0;
    double tx_codec_overlap_saved_ms = 0.0;
    double rx_codec_overlap_saved_ms = 0.0;
    double tx_overlap_saved_ms       = 0.0;
    double embed_overlap_saved_ms    = 0.0;
    double te_overlap_saved_ms       = 0.0;
    double te_exposed_ms             = batch0_te_exposed_ms;
    bool   first_work_recorded       = false;

    std::vector<TimeIntervalUs> dsp_intervals;
    dsp_intervals.reserve(static_cast<size_t>(steps) * total_imgs * max_step_S + 8u);

    const auto t_dit0 = std::chrono::steady_clock::now();
    auto dit_now_us = [&]() -> int64_t {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t_dit0).count();
    };
    auto mark_work_start = [&]() {
        if (!first_work_recorded) {
            first_work_recorded = true;
            ramp_up_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_dit0).count();
        }
    };
    auto mark_work_end = [&]() {
        active_end_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_dit0).count();
    };
    auto finalize_overlap_metrics = [&](const PipelinedTxChannel &tx_c, const PipelinedRxChannel *rx_c) {
        std::vector<TimeIntervalUs> tx_bg = dsp_intervals;
        tx_bg.insert(tx_bg.end(), tx_c.sock_intervals().begin(), tx_c.sock_intervals().end());
        tx_codec_overlap_saved_ms = compute_interval_overlap_ms(tx_c.enc_intervals(), tx_bg);
        tx_overlap_saved_ms       = compute_interval_overlap_ms(tx_c.sock_intervals(), dsp_intervals);
        if (rx_c) {
            std::vector<TimeIntervalUs> rx_bg = dsp_intervals;
            rx_bg.insert(rx_bg.end(), rx_c->sock_intervals().begin(), rx_c->sock_intervals().end());
            rx_codec_overlap_saved_ms = compute_interval_overlap_ms(rx_c->dec_intervals(), rx_bg);
        }
        codec_overlap_saved_ms = tx_codec_overlap_saved_ms + rx_codec_overlap_saved_ms;
    };

    if (total_imgs == 1u) {
        out.in_flight_used = 1u;
        SaOdeImageState ode_st;
        std::vector<float> r0_vel_buf;
        if (rank == 0u) {
            if (init_latents_r0.size() != 1u || init_latents_r0[0].size() != lat_el) {
                adaln_cache.join();
                return false;
            }
            ode_st.init(init_latents_r0[0]);
            r0_vel_buf.resize(lat_el);
        }

        const size_t ring_cap = std::max<size_t>(32u, static_cast<size_t>(std::max(max_step_S, max_wire_chunks)) * 4u);
        const bool use_direct_tx = tx_direct_inplace_enabled() && !(rank < final_rank && max_step_S > 1u && async_tx_b1_enabled());
        PipelinedTxChannel tx_ch(mesh, ring_cap, pipelined_codec, eff_S, rank,
                                 static_cast<double>(job.delay_wire_ms),
                                 static_cast<double>(job.wire_codec_delay_ms),
                                 res_wire_scale, t_dit0, &step_strips,
                                 res_img_scale, use_direct_tx);
        AsyncFinalLayerChannel final_ch(ctx, tx_ch, h_lat, w_lat, lat_el,
                                        v6_async_final_layer_enabled() && (rank == final_rank) && (total_imgs > 1u));
        std::unique_ptr<PipelinedRxChannel> rx_ch;
        if (rank > 0u) {
            rx_ch = std::make_unique<PipelinedRxChannel>(
                mesh, static_cast<uint16_t>(rank - 1u), expected_rx_wire_msgs,
                ring_cap, pipelined_codec, eff_S,
                static_cast<double>(job.wire_codec_delay_ms), res_wire_scale,
                t_dit0, M_full, s1_wire_chunks, &step_strips,
                0u, 1u, rx_use_bf16);
        }

        bool run_ok = true;
        {
            cpu_aff::ScopedLocalDitActive dit_act_guard;
            for (uint32_t step = 0u; step < steps && run_ok; ++step) {
            const auto &meta      = step_metas[step];
            const auto &cur_plan  = step_plans[step];
            const uint32_t cur_S  = step_strips[step];
            const std::vector<float> t_emb_vec(meta.t_emb, meta.t_emb + 256u);
            const auto wenc = static_cast<HfWireEncoding>(meta.wire_enc);

            if (rank == 0u) {
                mark_work_start();
                const int64_t dsp_t0 = dit_now_us();
                const auto tc0 = std::chrono::steady_clock::now();
                {
                    tr("r0_blocks_begin", step, cur_S);
                    if (!run_rank0_real_blocks(step, 0u, ode_st.x_pred, nullptr, t_emb_vec, wenc,
                                               tx_ch, blocks_exec, wait_tx_us)) {
                        tr("r0_blocks_FAIL", step, 0u);
                        run_ok = false;
                        break;
                    }
                    tr("r0_blocks_done", step, cur_S);
                }
                const int64_t dsp_t1 = dit_now_us();
                dsp_intervals.push_back(TimeIntervalUs{dsp_t0, dsp_t1});
                dit_compute_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tc0).count();
                mark_work_end();

                const auto trw0 = std::chrono::steady_clock::now();
                if (step + 1u < steps) {

                    preclean_rank0_dx_and_txt();
                }
                HfWireHeader vhdr{};
                tr("r0_wait_vel", step, 0u);
                if (mesh.recv_latent_frame_into(final_rank, vhdr, r0_vel_buf.data(), r0_vel_buf.size()) != HF_WIRE_OK ||
                    vhdr.msg_type != HF_WIRE_MSG_LATENT ||
                    static_cast<size_t>(vhdr.rows) * vhdr.cols != lat_el) {
                    tr("r0_wait_vel_FAIL", step, 0u);
                    run_ok = false; break;
                }
                tr("r0_got_vel", step, 0u);
                if (step + 1u < steps) {
                    ring_closure_us += static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - trw0).count());
                }
                total_nans.fetch_add(count_nonfinite_vec(r0_vel_buf));
                if (step == 0u) out.step0_vpred = r0_vel_buf;
                ode_st.apply_velocity(step, r0_vel_buf, ocfg, sigmas, lambdas);
                if (stream_cb && stream_cb->on_step) {
                    stream_cb->on_step(step + 1u, steps, 0u, step + 1u, steps);
                }
            } else {
                double step_comp = 0.0;
                {
                    const bool use_true_strips = !guard_frame && (cur_S > 1u) && HfResidentBlockV5::supports_true_microstrip();
                    std::vector<float> h_state;
                    std::vector<uint16_t> h_state_u16;
                    bool first_done_on_dsp = false;
                    bool prev_fused_norm1  = false;

                    if (use_true_strips) {
                        const float *pm0 = adaln_cache.get(step, 0u);
                        for (uint32_t s = 0u; s < cur_S; ++s) {
                            AsyncRxFrame rf{};
                            uint64_t w_us = 0u;
                            if (!rx_ch->pop(rf, &w_us) || rf.hdr.msg_type != HF_WIRE_MSG_ACT_STRIP ||
                                rf.hdr.step_idx != step) {
                                run_ok = false; break;
                            }
                            if (first_work_recorded) wait_rx_us += w_us;
                            mark_work_start();
                            uint32_t b_tag = 0u, ns = 0u, sidx = 0u;
                            wire_unpack_strip_tag(rf.hdr.block_id, b_tag, ns, sidx);
                            const size_t exp_elems = static_cast<size_t>(cur_plan[s].rows()) * D_run;
                            const size_t got_elems = rf.is_bf16 ? rf.data_u16.size() : rf.data.size();
                            if (sidx != s || ns != cur_S || rf.hdr.rows != cur_plan[s].rows() ||
                                rf.hdr.cols != D_run || got_elems != exp_elems) {
                                run_ok = false; break;
                            }
                            const int64_t d0 = dit_now_us();
                            const auto t0 = std::chrono::steady_clock::now();
                            if (!ctx.blocks[0]->ingest_qkv_strip(cur_plan[s],
                                                                 rf.is_bf16 ? nullptr : rf.data.data(), M_full,
                                                                 &t_emb_vec, static_cast<int>(step),
                                                                 &ctx.shared_ws, pm0, nullptr,
                                                                 ctx.cached_rope_cs.data(), n_txt_pad,
                                                                 rf.is_bf16 ? rf.data_u16.data() : nullptr)) {
                                run_ok = false; break;
                            }
                            if (rf.is_bf16) rx_ch->recycle_u16(std::move(rf.data_u16));
                            else            rx_ch->recycle_f32(std::move(rf.data));
                            step_comp += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();
                            dsp_intervals.push_back(TimeIntervalUs{d0, dit_now_us()});
                        }
                        if (!run_ok) break;
                        const int64_t d1 = dit_now_us();
                        const auto tc1 = std::chrono::steady_clock::now();
                        const uint32_t ts0    = (b0 == 33u) ? n_txt_pad : 0u;
                        const uint32_t te0    = (b0 == 33u) ? (n_txt_pad + n_img) : 0u;
                        const bool keep0      = (b1 - b0 > 1u);
                        const bool b1_uses_op90 = keep0 && ctx.blocks[1]->raw().route_for_step(static_cast<int>(step)).v6x_qkv_f32;
                        const float *next_an1 = (keep0 && !b1_uses_op90 && ts0 == 0u && te0 == 0u) ? adaln_cache.get(step, 1u) : nullptr;
                        if (!ctx.blocks[0]->finish_global_attn_and_ffn(
                                M_full, ctx.cached_rope_cs.data(), static_cast<int>(step), &ctx.shared_ws,
                                keep0 ? nullptr : &h_state, nullptr, ts0, te0, keep0, n_txt_pad, false, next_an1)) {
                            run_ok = false; break;
                        }
                        blocks_exec.fetch_add(1u);
                        first_done_on_dsp = true;
                        prev_fused_norm1  = (next_an1 != nullptr);
                        step_comp += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tc1).count();
                        dsp_intervals.push_back(TimeIntervalUs{d1, dit_now_us()});
                    } else if (cur_S == 1u) {
                        AsyncRxFrame rf{};
                        uint64_t w_us = 0u;
                        if (!rx_ch->pop(rf, &w_us) ||
                            (rf.hdr.msg_type != HF_WIRE_MSG_ACT_STRIP && rf.hdr.msg_type != HF_WIRE_MSG_ACT_FRAME) ||
                            rf.hdr.step_idx != step) {
                            run_ok = false; break;
                        }
                        const size_t got_elems = rf.is_bf16 ? rf.data_u16.size() : rf.data.size();
                        if (got_elems != static_cast<size_t>(M_full) * D_run) {
                            run_ok = false; break;
                        }
                        if (first_work_recorded) wait_rx_us += w_us;
                        mark_work_start();
                        if (rf.is_bf16) h_state_u16 = std::move(rf.data_u16);
                        else            h_state     = std::move(rf.data);
                    } else {
                        if (rx_use_bf16) h_state_u16 = rx_ch->acquire_u16(static_cast<size_t>(M_full) * D_run);
                        else             h_state.resize(static_cast<size_t>(M_full) * D_run);
                        for (uint32_t s = 0u; s < cur_S; ++s) {
                            AsyncRxFrame rf{};
                            uint64_t w_us = 0u;
                            if (!rx_ch->pop(rf, &w_us) || rf.hdr.msg_type != HF_WIRE_MSG_ACT_STRIP ||
                                rf.hdr.step_idx != step) {
                                run_ok = false; break;
                            }
                            if (first_work_recorded) wait_rx_us += w_us;
                            mark_work_start();
                            const size_t exp_elems = static_cast<size_t>(cur_plan[s].rows()) * D_run;
                            if (rx_use_bf16) {
                                if (!rf.is_bf16 || rf.data_u16.size() != exp_elems) { run_ok = false; break; }
                                uint16_t *dst_p = h_state_u16.data() + static_cast<size_t>(cur_plan[s].row_begin) * D_run;
                                if ((exp_elems & 1u) == 0u) {
                                    dit_v5_math::parallel_stream_copy_f32_neon(
                                        reinterpret_cast<float *>(dst_p),
                                        reinterpret_cast<const float *>(rf.data_u16.data()), exp_elems / 2u);
                                } else {
                                    std::memcpy(dst_p, rf.data_u16.data(), exp_elems * sizeof(uint16_t));
                                }
                                rx_ch->recycle_u16(std::move(rf.data_u16));
                            } else {
                                if (rf.data.size() != exp_elems) { run_ok = false; break; }
                                dit_v5_math::parallel_stream_copy_f32_neon(
                                    h_state.data() + static_cast<size_t>(cur_plan[s].row_begin) * D_run,
                                    rf.data.data(), exp_elems);
                                rx_ch->recycle_f32(std::move(rf.data));
                            }
                        }
                        if (!run_ok) break;
                    }

                    const int64_t d2 = dit_now_us();
                    const auto tc2 = std::chrono::steady_clock::now();
                    tr("w_tail_begin", step, cur_S);
                    if (!run_worker_real_tail_and_emit(step, 0u, first_done_on_dsp, prev_fused_norm1,
                                                       h_state, t_emb_vec, wenc, tx_ch, final_ch, wait_tx_us,
                                                       true,
                                                       h_state_u16.empty() ? nullptr : &h_state_u16)) {
                        tr("w_tail_FAIL", step, cur_S);
                        run_ok = false; break;
                    }
                    if (!h_state.empty()) rx_ch->recycle_f32(std::move(h_state));
                    if (!h_state_u16.empty()) rx_ch->recycle_u16(std::move(h_state_u16));
                    tr("w_tail_done", step, cur_S);
                    step_comp += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tc2).count();
                    dsp_intervals.push_back(TimeIntervalUs{d2, dit_now_us()});
                    dit_compute_ms += step_comp;
                    mark_work_end();
                }
            }
        }
        }

        if (!run_ok) {
            mesh.broadcast_job_abort(job.job_id, 20u);
            final_ch.abort_and_join();
            tx_ch.abort_and_join();
            if (rx_ch) rx_ch->abort_and_join();
        } else {
            tr("mode_a_closing", 0u, 0u);
            final_ch.close_and_join();
            tx_ch.close_and_join();
            if (rx_ch) rx_ch->join();
        }
        adaln_cache.join();
        tr("mode_a_joined", run_ok ? 1u : 0u, 0u);
        finalize_overlap_metrics(tx_ch, rx_ch.get());
        dit_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dit0).count();
        if (!run_ok || !final_ch.ok() || !tx_ch.ok() || (rx_ch && !rx_ch->ok())) return false;

        if (rank == 0u) {
            if (!no_file_dump) {
                out.final_latents.resize(1u);
                out.final_latents[0] = ode_st.x_pred;
            }
            out.batch_dit_done_ms.push_back(dit_wall_ms);
            if (!skip_vae) {
                if (stream_cb && stream_cb->on_dit_complete) {
                    stream_cb->on_dit_complete();
                }
                if (stream_cb && stream_cb->on_final_latent && stream_cb->wait_final_vae) {

                    if (no_file_dump) {
                        stream_cb->on_final_latent(0u, h_lat, w_lat, std::move(ode_st.x_pred));
                    } else {
                        std::vector<float> lat_copy = ode_st.x_pred;
                        stream_cb->on_final_latent(0u, h_lat, w_lat, std::move(lat_copy));
                    }
                    double v_tail = 0.0, v_sum = 0.0, v_hid = 0.0;
                    uint32_t v_nans = 0u;
                    if (!stream_cb->wait_final_vae(v_tail, v_sum, v_hid, v_nans)) return false;
                    total_nans.fetch_add(v_nans);
                    vae_wall_ms              = v_tail;
                    out.vae_sum_ms           = v_sum;
                    out.vae_overlap_saved_ms = v_hid;
                } else {
                    const auto tv0 = std::chrono::steady_clock::now();
                    ctx.async_vae.begin_job_overlap(1u);
                    if (no_file_dump) {
                        ctx.async_vae.submit(AsyncGpuVaeQueue::DecodeItem{0u, h_lat, w_lat, eff_vae_delay, std::move(ode_st.x_pred), false});
                    } else {
                        ctx.async_vae.submit(AsyncGpuVaeQueue::DecodeItem{0u, h_lat, w_lat, eff_vae_delay, ode_st.x_pred, false});
                    }
                    std::vector<AsyncGpuVaeQueue::DecodeResult> vres;
                    ctx.async_vae.wait_all(vres);
                    vae_wall_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tv0).count();
                    if (vres.size() != 1u || !vres[0].ok) return false;
                    out.vae_sum_ms = vres[0].wall_ms;
                    if (!vres[0].is_u8 && !vres[0].rgb_chw.empty()) {
                        total_nans.fetch_add(count_nonfinite_vec(vres[0].rgb_chw));
                        if (!no_file_dump) {
                            out.final_rgbs.resize(1u);
                            out.final_rgbs[0] = std::move(vres[0].rgb_chw);
                        }
                    }
                }
            }
        }
    } else {

        const uint32_t total_frames = steps * total_imgs;

        const size_t ring_cap = std::max<size_t>(32u, static_cast<size_t>(std::max(max_step_S, max_wire_chunks)) * 4u);
        const bool use_direct_tx = tx_direct_inplace_enabled() && !(rank < final_rank && async_tx_b4_enabled());
        PipelinedTxChannel tx_ch(mesh, ring_cap, pipelined_codec, eff_S, rank,
                                 static_cast<double>(job.delay_wire_ms),
                                 static_cast<double>(job.wire_codec_delay_ms),
                                 res_wire_scale, t_dit0, &step_strips,
                                 res_img_scale, use_direct_tx);
        AsyncFinalLayerChannel final_ch(ctx, tx_ch, h_lat, w_lat, lat_el,
                                        v6_async_final_layer_enabled() && (rank == final_rank));

        bool run_ok = true;
        if (rank == 0u) {
            if (init_latents_r0.size() != total_imgs) {
                final_ch.abort_and_join();
                tx_ch.abort_and_join();
                adaln_cache.join();
                return false;
            }
            if (!skip_vae) {
                ctx.async_vae.begin_job_overlap(total_imgs);
            }
            std::vector<SaOdeImageState> ode_states(total_imgs);
            for (uint32_t img = 0u; img < total_imgs; ++img) {
                if (init_latents_r0[img].size() != lat_el) {
                    final_ch.abort_and_join();
                    tx_ch.abort_and_join();
                    adaln_cache.join();
                    return false;
                }
                ode_states[img].init(init_latents_r0[img]);
            }

            struct PreparedWork {
                uint32_t                 step                  = 0u;
                uint32_t                 img                   = 0u;
                std::vector<float>       x_pred;
                const std::vector<float> *x_pred_ref           = nullptr;
                std::vector<float>       pre_embedded;
                std::vector<uint16_t>    pre_embedded_bf16;
                bool                     has_pre_embedded      = false;
                bool                     has_pre_embedded_bf16 = false;
                double                   prep_ms               = 0.0;
                const std::vector<float> &view() const { return x_pred_ref ? *x_pred_ref : x_pred; }
            };
            bool r0_pre_emb_bf16 = (dit_v6x::resolve_v6x_res_mode() == dit_v6x::V6xResMode::BF16 && b1 > 2u);
            if (r0_pre_emb_bf16) {
                for (uint32_t s_chk = 0u; s_chk < steps && r0_pre_emb_bf16; ++s_chk) {
                    for (uint32_t b = 2u; b < b1; ++b) {
                        if (!ctx.blocks[b - b0] ||
                            !ctx.blocks[b - b0]->raw().route_for_step(static_cast<int>(s_chk)).full_5op_bf16) {
                            r0_pre_emb_bf16 = false;
                            break;
                        }
                    }
                }
            }
            const bool allow_direct_embed = async_embed_prep;
            std::mutex r0_sched_mu;
            std::condition_variable r0_cv_embed, r0_cv_main, r0_cv_prep_space;
            std::deque<ReadyWorkItem> r0_ready_dq;
            std::deque<ReadyWorkItem> r0_direct_dq;
            std::deque<PreparedWork>  r0_prep_dq;
            bool r0_embed_busy    = false;
            bool r0_main_waiting  = false;
            bool r0_sched_closed  = false;
            bool r0_sched_aborted = false;

            auto sched_push_ready = [&](ReadyWorkItem rw, bool force_direct = false) -> bool {
                std::lock_guard<std::mutex> lk(r0_sched_mu);
                if (r0_sched_aborted || r0_sched_closed) return false;
                if (!async_embed_prep) {
                    r0_direct_dq.push_back(std::move(rw));
                    r0_cv_main.notify_one();
                    return true;
                }
                const bool can_direct = allow_direct_embed &&
                                        r0_ready_dq.empty() && r0_prep_dq.empty() &&
                                        r0_direct_dq.empty() && (!r0_embed_busy) &&
                                        (force_direct || r0_main_waiting);
                if (can_direct) {
                    r0_direct_dq.push_back(std::move(rw));
                    r0_cv_main.notify_one();
                } else {
                    r0_ready_dq.push_back(std::move(rw));
                    r0_cv_embed.notify_one();
                }
                return true;
            };
            auto sched_close = [&]() {
                {
                    std::lock_guard<std::mutex> lk(r0_sched_mu);
                    r0_sched_closed = true;
                }
                r0_cv_embed.notify_all();
                r0_cv_main.notify_all();
                r0_cv_prep_space.notify_all();
            };
            auto sched_abort = [&]() {
                {
                    std::lock_guard<std::mutex> lk(r0_sched_mu);
                    r0_sched_aborted = true;
                }
                r0_cv_embed.notify_all();
                r0_cv_main.notify_all();
                r0_cv_prep_space.notify_all();
            };

            auto make_ready_item = [&](uint32_t stp, uint32_t im) -> ReadyWorkItem {
                if (v6_on) {
                    return ReadyWorkItem{stp, im, {}, &ode_states[im].x_pred};
                }
                return ReadyWorkItem{stp, im, ode_states[im].x_pred, nullptr};
            };

            std::vector<std::atomic<bool>> te_batch_ready(num_batches);
            for (uint32_t b = 0u; b < num_batches; ++b) te_batch_ready[b].store(false);
            std::atomic<bool> te_abort{false};
            std::mutex te_mu;
            std::condition_variable te_cv;
            std::thread te_prefetch_thr;

            const uint32_t init_b0_end = std::min<uint32_t>(B_per_batch, in_flight_w);
            for (uint32_t img = 0u; img < init_b0_end; ++img) {

                sched_push_ready(make_ready_item(0u, img), (img == 0u));
            }

            te_batch_ready[0].store(true);
            if (eff_te_delay > 0.0 && num_batches > 1u && async_te_prefetch) {
                te_prefetch_thr = std::thread([&]() {
                    cpu_aff::pin_this_thread(cpu_aff::ThreadRole::ADALN_PRECOMP, 0u);
                    for (uint32_t b = 1u; b < num_batches; ++b) {
                        if (te_abort.load(std::memory_order_relaxed)) return;
                        syn_dit_v4::busy_or_sleep_ms(eff_te_delay);
                        {
                            std::lock_guard<std::mutex> lk(te_mu);
                            te_batch_ready[b].store(true);
                        }
                        te_cv.notify_all();
                        const uint32_t b_start = b * B_per_batch;
                        const uint32_t b_end   = std::min<uint32_t>((b + 1u) * B_per_batch, in_flight_w);
                        for (uint32_t img = b_start; img < b_end; ++img) {
                            if (!sched_push_ready(make_ready_item(0u, img))) return;
                        }
                    }
                });
            } else {
                for (uint32_t b = 1u; b < num_batches; ++b) {
                    if (eff_te_delay <= 0.0) te_batch_ready[b].store(true);
                }
                for (uint32_t img = init_b0_end; img < in_flight_w; ++img) {
                    const uint32_t bi = img / B_per_batch;
                    if (eff_te_delay > 0.0 && bi < num_batches && !te_batch_ready[bi].load()) {
                        syn_dit_v4::busy_or_sleep_ms(eff_te_delay);
                        te_exposed_ms += eff_te_delay;
                        te_batch_ready[bi].store(true);
                    }
                    sched_push_ready(make_ready_item(0u, img));
                }
            }

            auto ensure_batch_te_ready = [&](uint32_t img_idx) {
                const uint32_t bi = img_idx / B_per_batch;
                if (bi >= num_batches || te_batch_ready[bi].load()) return;
                if (async_te_prefetch) {
                    const auto tw0 = std::chrono::steady_clock::now();
                    std::unique_lock<std::mutex> lk(te_mu);
                    te_cv.wait(lk, [&]() { return te_batch_ready[bi].load() || te_abort.load(); });
                    const double waited = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tw0).count();
                    te_exposed_ms += waited;
                } else if (eff_te_delay > 0.0) {
                    syn_dit_v4::busy_or_sleep_ms(eff_te_delay);
                    te_exposed_ms += eff_te_delay;
                    te_batch_ready[bi].store(true);
                }
            };

            uint32_t next_inject_img = in_flight_w;

            std::thread embed_thr;
            if (async_embed_prep) {
                embed_thr = std::thread([&]() {
                    cpu_aff::pin_this_thread(cpu_aff::ThreadRole::BOUNDARY_PRIME, 0u);
                    for (;;) {
                        ReadyWorkItem rw{};
                        {
                            std::unique_lock<std::mutex> lk(r0_sched_mu);
                            r0_cv_embed.wait(lk, [&]() {
                                return r0_sched_aborted || !r0_ready_dq.empty() || r0_sched_closed;
                            });
                            if (r0_sched_aborted || (r0_ready_dq.empty() && r0_sched_closed)) {
                                r0_cv_main.notify_all();
                                return;
                            }
                            rw = std::move(r0_ready_dq.front());
                            r0_ready_dq.pop_front();
                            r0_embed_busy = true;
                        }
                        PreparedWork pw{};
                        pw.step       = rw.step;
                        pw.img        = rw.img;
                        pw.x_pred     = std::move(rw.x_pred);
                        pw.x_pred_ref = rw.x_pred_ref;
                        const auto &xp_ref = pw.view();
                        const auto te0 = std::chrono::steady_clock::now();
                        if (r0_pre_emb_bf16) {
                            uint32_t ni = 0u, nipe = 0u;
                            const size_t need_el = static_cast<size_t>(M_img_pad) * D_run;
                            pw.pre_embedded_bf16 = RecycleU16VecPool::global().acquire(need_el);
                            if (ctx.embedders.embed_x_into_bf16(xp_ref.data(), h_lat, w_lat, ni, nipe,
                                                                pw.pre_embedded_bf16.data(), pw.pre_embedded_bf16.size())) {
                                pw.has_pre_embedded_bf16 = true;
                                pw.has_pre_embedded      = true;
                            }
                        } else {
                            uint32_t ni = 0u, nipe = 0u;
                            const size_t need_el = static_cast<size_t>(M_img_pad) * D_run;
                            pw.pre_embedded = RecycleFloatVecPool::global().acquire(need_el);
                            if (ctx.embedders.embed_x_into(xp_ref.data(), h_lat, w_lat, ni, nipe,
                                                           pw.pre_embedded.data(), pw.pre_embedded.size())) {
                                pw.has_pre_embedded = true;
                            }
                        }
                        pw.prep_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - te0).count();
                        {
                            std::unique_lock<std::mutex> lk(r0_sched_mu);
                            r0_cv_prep_space.wait(lk, [&]() {
                                return r0_sched_aborted || r0_prep_dq.size() < 2u;
                            });
                            r0_embed_busy = false;
                            if (r0_sched_aborted) {
                                if (!pw.pre_embedded.empty()) RecycleFloatVecPool::global().recycle(std::move(pw.pre_embedded));
                                if (!pw.pre_embedded_bf16.empty()) RecycleU16VecPool::global().recycle(std::move(pw.pre_embedded_bf16));
                                r0_cv_main.notify_all();
                                return;
                            }
                            r0_prep_dq.push_back(std::move(pw));
                        }
                        r0_cv_main.notify_one();
                    }
                });
            }

            const auto vae_sched   = hf::v7_tail::parse_v7_vae_schedule_env();
            const auto vae_trigger = hf::v7_tail::parse_v7_vae_drain_trigger_env();
            std::atomic<bool>     r0_compute_done{false};
            std::atomic<bool>     vae_drain_released{false};
            std::atomic<uint32_t> completed_final_shared{0u};
            auto maybe_release_vae_drain = [&]() {
                if (vae_sched != hf::v7_tail::V7VaeSchedule::DRAIN) return;
                if (vae_drain_released.load(std::memory_order_acquire)) return;
                if (!r0_compute_done.load(std::memory_order_acquire)) return;
                const uint32_t cf = completed_final_shared.load(std::memory_order_acquire);
                uint32_t req_cf = 0u;
                if (vae_trigger == hf::v7_tail::V7VaeDrainTrigger::R1_DONE) {
                    req_cf = (total_imgs >= 2u) ? (total_imgs - 2u) : 0u;
                } else if (vae_trigger == hf::v7_tail::V7VaeDrainTrigger::R2_DONE) {
                    req_cf = (total_imgs >= 1u) ? (total_imgs - 1u) : 0u;
                }
                if (cf >= req_cf) {
                    bool expected = false;
                    if (vae_drain_released.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                        ctx.async_vae.release_drain_window();
                        if (stream_cb && stream_cb->on_vae_drain_ready) {
                            stream_cb->on_vae_drain_ready();
                        }
                    }
                }
            };

            std::vector<uint32_t> batch_completed_cnt(num_batches, 0u);
            out.batch_dit_done_ms.assign(num_batches, 0.0);
            std::atomic<bool> r0_rx_ok{true};
            std::thread r0_rx_thr([&]() {
                cpu_aff::pin_this_thread(cpu_aff::ThreadRole::RX_SOCKET, 0u);
                std::vector<float> vel(lat_el);
                std::vector<uint32_t> step_done_cnt(steps, 0u);
                uint32_t frames_done_cnt = 0u;
                uint32_t completed_final = 0u;
                for (uint32_t k = 0u; k < total_frames; ++k) {
                    HfWireHeader vhdr{};
                    if (mesh.recv_latent_frame_into(final_rank, vhdr, vel.data(), vel.size()) != HF_WIRE_OK ||
                        vhdr.msg_type != HF_WIRE_MSG_LATENT || vhdr.image_id >= total_imgs ||
                        vhdr.step_idx >= steps || static_cast<size_t>(vhdr.rows) * vhdr.cols != lat_el) {
                        r0_rx_ok.store(false);
                        mesh.broadcast_job_abort(job.job_id, 21u);
                        sched_abort();
                        return;
                    }
                    total_nans.fetch_add(count_nonfinite_vec(vel));
                    const uint32_t s   = vhdr.step_idx;
                    const uint32_t img = vhdr.image_id;
                    if (s == 0u && img == 0u) out.step0_vpred = vel;
                    ode_states[img].apply_velocity(s, vel, ocfg, sigmas, lambdas);
                    ++frames_done_cnt;
                    ++step_done_cnt[s];
                    if (stream_cb && stream_cb->on_step && step_done_cnt[s] == total_imgs) {
                        stream_cb->on_step(s + 1u, steps, img, frames_done_cnt, total_frames);
                    }
                    if (s + 1u < steps) {
                        if (!sched_push_ready(make_ready_item(s + 1u, img))) {
                            r0_rx_ok.store(false);
                            return;
                        }
                    } else {
                        ++completed_final;
                        completed_final_shared.store(completed_final, std::memory_order_release);
                        const bool dit_still_running = (completed_final < total_imgs);
                        const uint32_t bi = img / B_per_batch;
                        if (bi < num_batches) {
                            ++batch_completed_cnt[bi];
                            if (batch_completed_cnt[bi] == B_per_batch) {
                                out.batch_dit_done_ms[bi] = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_dit0).count();
                            }
                        }
                        if (!dit_still_running) {
                            ctx.async_vae.notify_dit_complete();
                            if (stream_cb && stream_cb->on_dit_complete) {
                                stream_cb->on_dit_complete();
                            }
                        }

                        if (!skip_vae) {
                            if (stream_cb && stream_cb->on_final_latent && stream_cb->wait_final_vae) {
                                if (no_file_dump) {
                                    stream_cb->on_final_latent(img, h_lat, w_lat, std::move(ode_states[img].x_pred));
                                } else {
                                    std::vector<float> lat_copy = ode_states[img].x_pred;
                                    stream_cb->on_final_latent(img, h_lat, w_lat, std::move(lat_copy));
                                }
                            } else if (no_file_dump) {
                                ctx.async_vae.submit(AsyncGpuVaeQueue::DecodeItem{
                                    img, h_lat, w_lat, eff_vae_delay, std::move(ode_states[img].x_pred), dit_still_running});
                            } else {
                                ctx.async_vae.submit(AsyncGpuVaeQueue::DecodeItem{
                                    img, h_lat, w_lat, eff_vae_delay, ode_states[img].x_pred, dit_still_running});
                            }
                            if (dit_still_running) {
                                maybe_release_vae_drain();
                            }
                        }

                        if (next_inject_img < total_imgs) {
                            const uint32_t inj = next_inject_img++;
                            ensure_batch_te_ready(inj);
                            if (!sched_push_ready(make_ready_item(0u, inj))) {
                                r0_rx_ok.store(false);
                                return;
                            }
                        }
                        if (completed_final == total_imgs) sched_close();
                    }
                }
            });

            {
            cpu_aff::ScopedLocalDitActive r0_dit_act_guard;
            for (uint32_t k = 0u; k < total_frames && run_ok; ++k) {
                PreparedWork pw{};
                uint64_t pop_wait_us = 0u;
                {
                    std::unique_lock<std::mutex> lk(r0_sched_mu);
                    if (k > 0u && r0_direct_dq.empty() && r0_prep_dq.empty()) {

                        lk.unlock();
                        preclean_rank0_dx_and_txt();
                        lk.lock();
                    }
                    if (!r0_sched_aborted && r0_direct_dq.empty() && r0_prep_dq.empty()) {
                        r0_main_waiting = true;
                        const auto tw0 = std::chrono::steady_clock::now();
                        r0_cv_main.wait(lk, [&]() {
                            return r0_sched_aborted || !r0_direct_dq.empty() || !r0_prep_dq.empty() ||
                                   (r0_sched_closed && r0_ready_dq.empty() && !r0_embed_busy);
                        });
                        r0_main_waiting = false;
                        if (!r0_sched_aborted && (!r0_direct_dq.empty() || !r0_prep_dq.empty())) {
                            pop_wait_us = static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - tw0).count());
                        }
                    }
                    if (r0_sched_aborted || (r0_direct_dq.empty() && r0_prep_dq.empty())) {
                        run_ok = false;
                        break;
                    }
                    if (!r0_direct_dq.empty()) {

                        ReadyWorkItem rw = std::move(r0_direct_dq.front());
                        r0_direct_dq.pop_front();
                        pw.step             = rw.step;
                        pw.img              = rw.img;
                        pw.x_pred           = std::move(rw.x_pred);
                        pw.x_pred_ref       = rw.x_pred_ref;
                        pw.has_pre_embedded = false;
                    } else {
                        pw = std::move(r0_prep_dq.front());
                        r0_prep_dq.pop_front();
                        r0_cv_prep_space.notify_one();
                    }
                }
                if (k > 0u) {
                    ring_closure_us += pop_wait_us;
                    if (pw.has_pre_embedded) {
                        embed_overlap_saved_ms += std::max(0.0, pw.prep_ms - static_cast<double>(pop_wait_us) / 1000.0);
                    }
                }
                mark_work_start();

                const auto    &meta     = step_metas[pw.step];
                const std::vector<float> t_emb_vec(meta.t_emb, meta.t_emb + 256u);
                const auto wenc = static_cast<HfWireEncoding>(meta.wire_enc);

                const int64_t dsp_t0 = dit_now_us();
                const auto tc0 = std::chrono::steady_clock::now();
                {
                    if (!run_rank0_real_blocks(pw.step, pw.img, pw.view(),
                                               (pw.has_pre_embedded && !pw.has_pre_embedded_bf16) ? &pw.pre_embedded : nullptr,
                                               t_emb_vec, wenc, tx_ch, blocks_exec, wait_tx_us,
                                               pw.has_pre_embedded_bf16 ? &pw.pre_embedded_bf16 : nullptr)) {
                        run_ok = false;
                        break;
                    }
                    if (!pw.pre_embedded.empty()) {
                        RecycleFloatVecPool::global().recycle(std::move(pw.pre_embedded));
                    }
                    if (!pw.pre_embedded_bf16.empty()) {
                        RecycleU16VecPool::global().recycle(std::move(pw.pre_embedded_bf16));
                    }
                }
                const int64_t dsp_t1 = dit_now_us();
                dsp_intervals.push_back(TimeIntervalUs{dsp_t0, dsp_t1});
                dit_compute_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tc0).count();
                mark_work_end();
            }
            }

            if (!run_ok) {
                te_abort.store(true);
                te_cv.notify_all();
                mesh.broadcast_job_abort(job.job_id, 22u);
                final_ch.abort_and_join();
                tx_ch.abort_and_join();
                sched_abort();
            } else {
                if (cpu_aff::vae_tail_fix_enabled()) {

                    r0_compute_done.store(true, std::memory_order_release);
                    maybe_release_vae_drain();
                }
                final_ch.close_and_join();
                tx_ch.close_and_join();

                r0_compute_done.store(true, std::memory_order_release);
                maybe_release_vae_drain();
            }
            r0_rx_thr.join();
            if (embed_thr.joinable()) embed_thr.join();
            if (te_prefetch_thr.joinable()) te_prefetch_thr.join();
            adaln_cache.join();
            ctx.async_vae.notify_dit_complete();
            if (stream_cb && stream_cb->on_dit_complete) {
                stream_cb->on_dit_complete();
            }

            if (num_batches > 1u && async_te_prefetch && eff_te_delay > 0.0) {
                const double ideal_hidden = static_cast<double>(num_batches - 1u) * eff_te_delay;
                const double extra_wait   = std::max(0.0, te_exposed_ms - eff_te_delay);
                te_overlap_saved_ms       = std::max(0.0, ideal_hidden - extra_wait);
            }
            finalize_overlap_metrics(tx_ch, nullptr);
            dit_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dit0).count();
            if (!run_ok || !final_ch.ok() || !tx_ch.ok() || !r0_rx_ok.load()) {
                if (!skip_vae && stream_cb && stream_cb->on_job_abort) {
                    stream_cb->on_job_abort();
                }
                return false;
            }

            if (!no_file_dump) {
                out.final_latents.resize(total_imgs);
                for (uint32_t img = 0u; img < total_imgs; ++img) out.final_latents[img] = ode_states[img].x_pred;
            }

            if (!skip_vae) {
                if (stream_cb && stream_cb->on_final_latent && stream_cb->wait_final_vae) {
                    double v_tail = 0.0, v_sum = 0.0, v_hid = 0.0;
                    uint32_t v_nans = 0u;
                    if (!stream_cb->wait_final_vae(v_tail, v_sum, v_hid, v_nans)) return false;
                    total_nans.fetch_add(v_nans);
                    vae_wall_ms              = v_tail;
                    out.vae_sum_ms           = v_sum;
                    out.vae_overlap_saved_ms = v_hid;
                } else {
                    const auto tv_wait0 = std::chrono::steady_clock::now();
                    std::vector<AsyncGpuVaeQueue::DecodeResult> vres;
                    ctx.async_vae.wait_all(vres);
                    const double tail_wait_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tv_wait0).count();
                    if (vres.size() != total_imgs) return false;
                    if (!no_file_dump) out.final_rgbs.resize(total_imgs);
                    double sum_vae_ms = 0.0;
                    for (auto &vr : vres) {
                        if (!vr.ok || vr.image_id >= total_imgs) return false;
                        sum_vae_ms += vr.wall_ms;
                        if (!vr.is_u8 && !vr.rgb_chw.empty()) {
                            total_nans.fetch_add(count_nonfinite_vec(vr.rgb_chw));
                            if (!no_file_dump) out.final_rgbs[vr.image_id] = std::move(vr.rgb_chw);
                        }
                    }
                    vae_wall_ms              = tail_wait_ms;
                    out.vae_sum_ms           = sum_vae_ms;
                    out.vae_overlap_saved_ms = std::max(0.0, sum_vae_ms - tail_wait_ms);
                }
            }
        } else {

            PipelinedRxChannel rx_ch(mesh, static_cast<uint16_t>(rank - 1u), expected_rx_wire_msgs,
                                     ring_cap, pipelined_codec, eff_S,
                                     static_cast<double>(job.wire_codec_delay_ms), res_wire_scale,
                                     t_dit0, M_full, s1_wire_chunks, &step_strips,
                                     local_strips, total_imgs, rx_use_bf16);

            {
            cpu_aff::ScopedLocalDitActive worker_dit_act_guard;
            for (uint32_t k = 0u; k < total_frames && run_ok; ++k) {
                AsyncRxFrame rf0{};
                uint64_t w0_us = 0u;
                {
                    cpu_aff::ScopedLocalDitWaitRx rx_wait_guard;
                    if (!rx_ch.pop(rf0, &w0_us) || rf0.hdr.step_idx >= steps) { run_ok = false; break; }
                }
                if (first_work_recorded) wait_rx_us += w0_us;
                mark_work_start();

                const uint32_t s        = rf0.hdr.step_idx;
                const uint32_t img      = rf0.hdr.image_id;
                const uint32_t cur_S    = frame_strips_fn(s, img);
                const auto    &cur_plan = (cur_S == s4_headtail_plan.size()) ? s4_headtail_plan : step_plans[s];
                const auto    &meta     = step_metas[s];
                const std::vector<float> t_emb_vec(meta.t_emb, meta.t_emb + 256u);
                const auto wenc = static_cast<HfWireEncoding>(meta.wire_enc);
                double frame_comp = 0.0;

                {
                    const bool guard_stream = guard_frame && w4_overlap && cur_S > 1u &&
                        os2_fast_guard_enabled() && rx_use_bf16 && all_range_bf16(s, b0, b1);
                    const bool use_true_strips = (!guard_frame || guard_stream) && (cur_S > 1u) &&
                                                 HfResidentBlockV5::supports_true_microstrip();
                    std::vector<float> h_state;
                    std::vector<uint16_t> h_state_u16;
                    bool first_done_on_dsp = false;
                    bool prev_fused_norm1  = false;

                    if (use_true_strips) {
                        const float *pm0 = adaln_cache.get(s, 0u);
                        for (uint32_t si = 0u; si < cur_S; ++si) {
                            AsyncRxFrame rf{};
                            if (si == 0u) {
                                rf = std::move(rf0);
                            } else {
                                uint64_t w_us = 0u;
                                if (!rx_ch.pop(rf, &w_us) || rf.hdr.step_idx != s || rf.hdr.image_id != img) {
                                    run_ok = false; break;
                                }
                                wait_rx_us += w_us;
                            }
                            const int64_t d0 = dit_now_us();
                            const auto t0 = std::chrono::steady_clock::now();
                            const auto &sr = cur_plan[si];
                            const size_t got = rf.is_bf16 ? rf.data_u16.size() : rf.data.size();
                            if (img >= total_imgs || rf.hdr.msg_type != HF_WIRE_MSG_ACT_STRIP ||
                                rf.hdr.block_id != wire_pack_strip_tag(b0, cur_S, si) ||
                                rf.hdr.rows != sr.rows() || rf.hdr.cols != D_run ||
                                got != static_cast<size_t>(sr.rows()) * D_run ||
                                (guard_stream && !rf.is_bf16)) { run_ok = false; break; }
                            if (!ctx.blocks[0]->ingest_qkv_strip(cur_plan[si],
                                                                 rf.is_bf16 ? nullptr : rf.data.data(), M_full,
                                                                 &t_emb_vec, static_cast<int>(s),
                                                                 &ctx.shared_ws, pm0, nullptr,
                                                                 ctx.cached_rope_cs.data(), n_txt_pad,
                                                                 rf.is_bf16 ? rf.data_u16.data() : nullptr)) {
                                run_ok = false; break;
                            }
                            if (guard_stream) guard_parts.push_back(std::move(rf.data_u16));
                            else if (rf.is_bf16) rx_ch.recycle_u16(std::move(rf.data_u16));
                            else rx_ch.recycle_f32(std::move(rf.data));
                            frame_comp += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();
                            dsp_intervals.push_back(TimeIntervalUs{d0, dit_now_us()});
                        }
                        if (!run_ok) break;
                        const int64_t d1 = dit_now_us();
                        const auto tc1 = std::chrono::steady_clock::now();
                        const uint32_t ts0    = (b0 == 33u) ? n_txt_pad : 0u;
                        const uint32_t te0    = (b0 == 33u) ? (n_txt_pad + n_img) : 0u;
                        const bool keep0      = (b1 - b0 > 1u);
                        const bool b1_uses_op90 = keep0 && ctx.blocks[1]->raw().route_for_step(static_cast<int>(s)).v6x_qkv_f32;
                        const float *next_an1 = (keep0 && !b1_uses_op90 && ts0 == 0u && te0 == 0u) ? adaln_cache.get(s, 1u) : nullptr;
                        if (!ctx.blocks[0]->finish_global_attn_and_ffn(
                                M_full, ctx.cached_rope_cs.data(), static_cast<int>(s), &ctx.shared_ws,
                                keep0 ? nullptr : &h_state, nullptr, ts0, te0, keep0, n_txt_pad, false, next_an1)) {
                            run_ok = false; break;
                        }
                        blocks_exec.fetch_add(1u);
                        first_done_on_dsp = true;
                        prev_fused_norm1  = (next_an1 != nullptr);
                        frame_comp += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tc1).count();
                        dsp_intervals.push_back(TimeIntervalUs{d1, dit_now_us()});
                    } else if (cur_S == 1u) {
                        if (rf0.is_bf16) h_state_u16 = std::move(rf0.data_u16);
                        else             h_state     = std::move(rf0.data);
                    } else {
                        if (rf0.is_bf16) {
                            h_state_u16 = rx_ch.acquire_u16(static_cast<size_t>(M_full) * D_run);
                            for (uint32_t si = 0u; si < cur_S; ++si) {
                                AsyncRxFrame rf{};
                                if (si == 0u) {
                                    rf = std::move(rf0);
                                } else {
                                    uint64_t w_us = 0u;
                                    if (!rx_ch.pop(rf, &w_us) || rf.hdr.step_idx != s || rf.hdr.image_id != img) {
                                        run_ok = false; break;
                                    }
                                    wait_rx_us += w_us;
                                }
                                const size_t exp_elems = static_cast<size_t>(cur_plan[si].rows()) * D_run;
                                if (!rf.is_bf16 || rf.data_u16.size() != exp_elems) { run_ok = false; break; }
                                uint16_t *dst_p = h_state_u16.data() + static_cast<size_t>(cur_plan[si].row_begin) * D_run;
                                if ((exp_elems & 1u) == 0u) {
                                    dit_v5_math::parallel_stream_copy_f32_neon(
                                        reinterpret_cast<float *>(dst_p),
                                        reinterpret_cast<const float *>(rf.data_u16.data()), exp_elems / 2u);
                                } else {
                                    std::memcpy(dst_p, rf.data_u16.data(), exp_elems * sizeof(uint16_t));
                                }
                                rx_ch.recycle_u16(std::move(rf.data_u16));
                            }
                        } else {
                            h_state = tx_ch.acquire_f32(static_cast<size_t>(M_full) * D_run);
                            for (uint32_t si = 0u; si < cur_S; ++si) {
                                AsyncRxFrame rf{};
                                if (si == 0u) {
                                    rf = std::move(rf0);
                                } else {
                                    uint64_t w_us = 0u;
                                    if (!rx_ch.pop(rf, &w_us) || rf.hdr.step_idx != s || rf.hdr.image_id != img) {
                                        run_ok = false; break;
                                    }
                                    wait_rx_us += w_us;
                                }
                                const size_t exp_elems = static_cast<size_t>(cur_plan[si].rows()) * D_run;
                                if (rf.data.size() != exp_elems) { run_ok = false; break; }
                                dit_v5_math::parallel_stream_copy_f32_neon(
                                    h_state.data() + static_cast<size_t>(cur_plan[si].row_begin) * D_run,
                                    rf.data.data(), exp_elems);
                                rx_ch.recycle_f32(std::move(rf.data));
                            }
                        }
                        if (!run_ok) break;
                    }

                    const int64_t d2 = dit_now_us();
                    const auto tc2 = std::chrono::steady_clock::now();
                    const bool r3_direct_fl = (rank == final_rank) &&
                                              ((k + 1u == total_frames) || (rx_ch.approx_ready() == 0u));
                    if (!run_worker_real_tail_and_emit(s, img, first_done_on_dsp, prev_fused_norm1,
                                                       h_state, t_emb_vec, wenc, tx_ch, final_ch,
                                                       wait_tx_us, r3_direct_fl,
                                                       h_state_u16.empty() ? nullptr : &h_state_u16)) {
                        run_ok = false; break;
                    }
                    if (guard_stream) {
                        for (auto &part : guard_parts) rx_ch.recycle_u16(std::move(part));
                        guard_parts.clear();
                    }
                    if (!h_state.empty()) rx_ch.recycle_f32(std::move(h_state));
                    if (!h_state_u16.empty()) rx_ch.recycle_u16(std::move(h_state_u16));
                    frame_comp += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tc2).count();
                    dsp_intervals.push_back(TimeIntervalUs{d2, dit_now_us()});
                    dit_compute_ms += frame_comp;
                    mark_work_end();
                }
            }
            }

            if (!run_ok) {
                mesh.broadcast_job_abort(job.job_id, 23u);
                final_ch.abort_and_join();
                tx_ch.abort_and_join();
                rx_ch.abort_and_join();
            } else {
                final_ch.close_and_join();
                tx_ch.close_and_join();
                rx_ch.join();
            }
            adaln_cache.join();
            finalize_overlap_metrics(tx_ch, &rx_ch);
            dit_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dit0).count();
            if (!run_ok || !final_ch.ok() || !tx_ch.ok() || !rx_ch.ok()) return false;
        }
    }

    const double total_req_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_req0).count();
    if (ctx.backend.op_breakdown_active()) {
        ctx.backend.dump_op_breakdown(rank, job.job_id);
    }
    const auto ws = mesh.stats();
    const auto ts = mesh.timing_stats();
    total_nans.fetch_add(mesh.nonfinite_sent());

    RankTelemetryWire tel{};
    tel.job_id                 = job.job_id;
    tel.rank                   = rank;
    tel.blocks_executed        = blocks_exec.load();
    tel.nan_count              = total_nans.load();
    tel.crc_errors             = static_cast<uint32_t>(ws.crc_errors);
    tel.frames_sent            = static_cast<uint32_t>(ws.frames_sent);
    tel.frames_recv            = static_cast<uint32_t>(ws.frames_recv);
    tel.effective_rail0_pct    = ts.current_rail0_pct;
    tel.bytes_rail0            = ws.bytes_rail0_eth0;
    tel.bytes_rail1            = ws.bytes_rail1_aware;
    tel.cdsp_va_bytes          = ctx.va_budget.total_bytes();
    tel.weights_load_ms        = (ctx.requests_served == 0u) ? ctx.cold_weights_load_ms : 0.0;
    tel.mesh_init_ms           = (ctx.requests_served == 0u) ? ctx.cold_mesh_init_ms    : 0.0;
    tel.dit_compute_ms         = dit_compute_ms;
    tel.dit_wall_ms            = dit_wall_ms;
    tel.tcp_send_ms            = ts.send_ms;
    tel.tcp_recv_ms            = ts.recv_ms;
    tel.vae_wall_ms            = vae_wall_ms;
    tel.total_req_wall_ms      = total_req_ms;
    tel.wire_encode_ms         = ts.encode_ms;
    tel.wire_decode_ms         = ts.decode_ms;
    tel.rail1_relayed_mask     = ts.rail1_relayed_mask;
    tel.hub_rank               = ts.hub_rank;

    tel.wait_rx_bubble_ms      = static_cast<double>(wait_rx_us) / 1000.0;
    tel.wait_tx_bubble_ms      = static_cast<double>(wait_tx_us) / 1000.0;
    tel.ring_closure_bubble_ms = static_cast<double>(ring_closure_us) / 1000.0;
    tel.ramp_up_bubble_ms      = ramp_up_ms;

    tel.ramp_down_bubble_ms    = active_end_ms;
    tel.codec_overlap_saved_ms = codec_overlap_saved_ms;
    tel.embed_overlap_saved_ms = embed_overlap_saved_ms;
    tel.te_overlap_saved_ms    = te_overlap_saved_ms;
    tel.chained_calls          = chained_calls.load();
    tel.chained_blocks         = chained_blocks.load();
    tel.chained_fastrpc_calls  = chained_fastrpc_calls.load();
    tel.chained_ops_dispatched = chained_ops_dispatched.load();

    out.te_exposed_ms             = te_exposed_ms;
    out.te_overlap_saved_ms       = te_overlap_saved_ms;
    out.tx_overlap_saved_ms       = tx_overlap_saved_ms;
    out.tx_codec_overlap_saved_ms = tx_codec_overlap_saved_ms;
    out.rx_codec_overlap_saved_ms = rx_codec_overlap_saved_ms;
    out.eff_hop_tx_bw_mbs         = ts.eff_tx_bw_mbs;
    out.my_tel                    = tel;

    if (rank == 0u) {
        out.all_tels[0] = tel;
        for (uint16_t r = 1u; r < P_ranks; ++r) {
            if (mesh.recv_rank_telemetry(r, out.all_tels[r]) != HF_WIRE_OK) return false;
        }

        const double cluster_dit_wall = out.all_tels[0].dit_wall_ms;
        for (uint32_t r = 0u; r < P_ranks; ++r) {
            const double end_ms = out.all_tels[r].ramp_down_bubble_ms;
            out.all_tels[r].ramp_down_bubble_ms = std::max(0.0, cluster_dit_wall - end_ms);
            const uint64_t tb = out.all_tels[r].bytes_rail0 + out.all_tels[r].bytes_rail1;
            const double tms  = out.all_tels[r].tcp_send_ms;
            out.hop_eff_bw_mbs[r] = (tms > 0.05) ? ((static_cast<double>(tb) / 1e6) / (tms / 1000.0)) : 0.0;
        }
        out.my_tel = out.all_tels[0];
        std::string hop_bw_s = "[";
        for (uint32_t r = 0u; r < static_cast<uint32_t>(P_ranks); ++r) {
            char nb[32];
            std::snprintf(nb, sizeof(nb), "%s%.1f", r ? "," : "", out.hop_eff_bw_mbs[r]);
            hop_bw_s += nb;
        }
        hop_bw_s += "]";
        std::fprintf(stderr,
                     "[SPD05-TEL-J%u] P=%u B=%u S0=%u s1_chunks=%u dit=%.1fms rc=%.1fms "
                     "tx_ov_saved=%.1fms codec_ov_r0=%.1fms hop_bw=%sMB/s "
                     "prio_tx=%llu prio_rx=%llu\n",
                     job.job_id, static_cast<unsigned>(P_ranks), total_imgs, eff_S, s1_wire_chunks,
                     cluster_dit_wall, out.all_tels[0].ring_closure_bubble_ms,
                     tx_overlap_saved_ms, codec_overlap_saved_ms, hop_bw_s.c_str(),
                     static_cast<unsigned long long>(ts.prio_frames_sent),
                     static_cast<unsigned long long>(ts.prio_frames_recv));
    } else {
        if (mesh.send_rank_telemetry(0u, tel) != HF_WIRE_OK) return false;
    }

    ++ctx.requests_served;
    out.ok = (tel.nan_count == 0u && tel.crc_errors == 0u);
    job_abort_guard.committed = true;
    return out.ok;
}
#endif

}

#endif
