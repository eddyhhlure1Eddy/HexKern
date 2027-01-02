#ifndef HF_IMGGEN_BOUNDARY_V5_H
#define HF_IMGGEN_BOUNDARY_V5_H
#ifndef HF_IMGGEN_BOUNDARY_H
#  define HF_IMGGEN_BOUNDARY_H
#endif

#include "hf_safetensors.h"
#include "hf_model_loader.h"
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
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__ARM_NEON)
#  include <arm_neon.h>
#endif

namespace hf {

namespace bnd_math {

class BoundaryThreadPool {
public:
    static constexpr uint32_t kMaxThreads = 8u;

    static BoundaryThreadPool &instance() {
        static BoundaryThreadPool pool;
        return pool;
    }

    uint32_t num_threads() const { return num_threads_; }

    void parallel_run(uint32_t ntasks, const std::function<void(uint32_t, uint32_t)> &fn) {
        const uint32_t eff = std::min<uint32_t>(ntasks, num_threads_);
        if (eff <= 1u || workers_.empty()) {
            fn(0u, 1u);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_     = &fn;
            cur_ntasks_ = eff;
            remaining_.store(eff - 1u, std::memory_order_release);
            ++gen_;
        }
        cv_go_.notify_all();

        fn(0u, eff);

        for (int sp = 0; sp < 2500; ++sp) {
            if (remaining_.load(std::memory_order_acquire) == 0u) return;
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0u; });
    }

private:
    BoundaryThreadPool() {

        const uint32_t rec = cpu_aff::AffinityManager::instance().recommended_boundary_threads();
        num_threads_ = std::clamp<uint32_t>(rec, 1u, kMaxThreads);
        workers_.reserve(num_threads_ > 1u ? (num_threads_ - 1u) : 0u);
        for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
            workers_.emplace_back([this, tid]() {
                cpu_aff::pin_this_thread(cpu_aff::ThreadRole::BOUNDARY_POOL_WORKER, tid);
                worker_loop(tid);
            });
        }
    }

    ~BoundaryThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_go_.notify_all();
        for (auto &w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void worker_loop(uint32_t tid) {
        uint64_t my_gen = 0u;
        for (;;) {
            const std::function<void(uint32_t, uint32_t)> *fn = nullptr;
            uint32_t nt = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                fn = cur_fn_;
                nt = cur_ntasks_;
            }
            if (tid < nt && fn) {
                (*fn)(tid, nt);
                if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    uint32_t                                        num_threads_ = 1u;
    std::vector<std::thread>                        workers_;
    std::mutex                                      call_mu_;
    std::mutex                                      mu_;
    std::condition_variable                         cv_go_;
    std::condition_variable                         cv_done_;
    const std::function<void(uint32_t, uint32_t)>  *cur_fn_     = nullptr;
    uint32_t                                        cur_ntasks_ = 0u;
    std::atomic<uint32_t>                           remaining_{0u};
    uint64_t                                        gen_  = 0u;
    bool                                            stop_ = false;
};

inline void linear_nt_range(const float *x, const float *w, const float *b, float *y,
                            uint32_t r0, uint32_t r1, uint32_t N, uint32_t K) {

    hotpath_v5p2::linear_nt_4x4_f32_neon(x, w, b, y, r0, r1, N, K);
    return;
#if defined(__ARM_NEON)
    if ((K & 3u) == 0u) {
        uint32_t r = r0;
        for (; r + 3u < r1; r += 4u) {
            const float *x0 = x + static_cast<size_t>(r + 0u) * K;
            const float *x1 = x + static_cast<size_t>(r + 1u) * K;
            const float *x2 = x + static_cast<size_t>(r + 2u) * K;
            const float *x3 = x + static_cast<size_t>(r + 3u) * K;
            float *y0 = y + static_cast<size_t>(r + 0u) * N;
            float *y1 = y + static_cast<size_t>(r + 1u) * N;
            float *y2 = y + static_cast<size_t>(r + 2u) * N;
            float *y3 = y + static_cast<size_t>(r + 3u) * N;

            uint32_t n = 0u;
            for (; n + 3u < N; n += 4u) {
                const float *w0 = w + static_cast<size_t>(n + 0u) * K;
                const float *w1 = w + static_cast<size_t>(n + 1u) * K;
                const float *w2 = w + static_cast<size_t>(n + 2u) * K;
                const float *w3 = w + static_cast<size_t>(n + 3u) * K;
                float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                for (uint32_t k = 0u; k < K; k += 4u) {
                    const float32x4_t vx0 = vld1q_f32(x0 + k);
                    const float32x4_t vx1 = vld1q_f32(x1 + k);
                    const float32x4_t vx2 = vld1q_f32(x2 + k);
                    const float32x4_t vx3 = vld1q_f32(x3 + k);
                    const float32x4_t vw0 = vld1q_f32(w0 + k);
                    const float32x4_t vw1 = vld1q_f32(w1 + k);
                    const float32x4_t vw2 = vld1q_f32(w2 + k);
                    const float32x4_t vw3 = vld1q_f32(w3 + k);
                    c00 = vfmaq_f32(c00, vx0, vw0); c01 = vfmaq_f32(c01, vx0, vw1); c02 = vfmaq_f32(c02, vx0, vw2); c03 = vfmaq_f32(c03, vx0, vw3);
                    c10 = vfmaq_f32(c10, vx1, vw0); c11 = vfmaq_f32(c11, vx1, vw1); c12 = vfmaq_f32(c12, vx1, vw2); c13 = vfmaq_f32(c13, vx1, vw3);
                    c20 = vfmaq_f32(c20, vx2, vw0); c21 = vfmaq_f32(c21, vx2, vw1); c22 = vfmaq_f32(c22, vx2, vw2); c23 = vfmaq_f32(c23, vx2, vw3);
                    c30 = vfmaq_f32(c30, vx3, vw0); c31 = vfmaq_f32(c31, vx3, vw1); c32 = vfmaq_f32(c32, vx3, vw2); c33 = vfmaq_f32(c33, vx3, vw3);
                }
                const float b0 = b ? b[n + 0u] : 0.0f;
                const float b1 = b ? b[n + 1u] : 0.0f;
                const float b2 = b ? b[n + 2u] : 0.0f;
                const float b3 = b ? b[n + 3u] : 0.0f;
                y0[n + 0u] = b0 + vaddvq_f32(c00); y0[n + 1u] = b1 + vaddvq_f32(c01); y0[n + 2u] = b2 + vaddvq_f32(c02); y0[n + 3u] = b3 + vaddvq_f32(c03);
                y1[n + 0u] = b0 + vaddvq_f32(c10); y1[n + 1u] = b1 + vaddvq_f32(c11); y1[n + 2u] = b2 + vaddvq_f32(c12); y1[n + 3u] = b3 + vaddvq_f32(c13);
                y2[n + 0u] = b0 + vaddvq_f32(c20); y2[n + 1u] = b1 + vaddvq_f32(c21); y2[n + 2u] = b2 + vaddvq_f32(c22); y2[n + 3u] = b3 + vaddvq_f32(c23);
                y3[n + 0u] = b0 + vaddvq_f32(c30); y3[n + 1u] = b1 + vaddvq_f32(c31); y3[n + 2u] = b2 + vaddvq_f32(c32); y3[n + 3u] = b3 + vaddvq_f32(c33);
            }
            for (; n < N; ++n) {
                const float *wn = w + static_cast<size_t>(n) * K;
                float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
                for (uint32_t k = 0u; k < K; k += 4u) {
                    const float32x4_t vw = vld1q_f32(wn + k);
                    c0 = vfmaq_f32(c0, vld1q_f32(x0 + k), vw);
                    c1 = vfmaq_f32(c1, vld1q_f32(x1 + k), vw);
                    c2 = vfmaq_f32(c2, vld1q_f32(x2 + k), vw);
                    c3 = vfmaq_f32(c3, vld1q_f32(x3 + k), vw);
                }
                const float bv = b ? b[n] : 0.0f;
                y0[n] = bv + vaddvq_f32(c0); y1[n] = bv + vaddvq_f32(c1);
                y2[n] = bv + vaddvq_f32(c2); y3[n] = bv + vaddvq_f32(c3);
            }
        }
        for (; r < r1; ++r) {
            const float *xr = x + static_cast<size_t>(r) * K;
            float *yr = y + static_cast<size_t>(r) * N;
            for (uint32_t n = 0u; n < N; ++n) {
                const float *wn = w + static_cast<size_t>(n) * K;
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (uint32_t k = 0u; k < K; k += 4u) acc = vfmaq_f32(acc, vld1q_f32(xr + k), vld1q_f32(wn + k));
                yr[n] = (b ? b[n] : 0.0f) + vaddvq_f32(acc);
            }
        }
        return;
    }
#endif
    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = x + static_cast<size_t>(r) * K;
        float       *yr = y + static_cast<size_t>(r) * N;
        for (uint32_t n = 0u; n < N; ++n) {
            const float *wr = w + static_cast<size_t>(n) * K;
            double acc = b ? static_cast<double>(b[n]) : 0.0;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
            }
            yr[n] = static_cast<float>(acc);
        }
    }
}

inline void linear_nt_mt(const float *x, const float *w, const float *b, float *y,
                         uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t nth = std::min<uint32_t>(8u, std::max<uint32_t>(1u, M / 16u));
    if (nth <= 1u) {
        linear_nt_range(x, w, b, y, 0u, M, N, K);
        return;
    }
    BoundaryThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
        const uint32_t r0 = (M * tid) / eff;
        const uint32_t r1 = (M * (tid + 1u)) / eff;
        linear_nt_range(x, w, b, y, r0, r1, N, K);
    });
}

inline void rms_norm_f64_mt(const float *x, const float *w, float *out,
                            uint32_t rows, uint32_t dim, float eps) {
    const uint32_t nth = std::min<uint32_t>(8u, std::max<uint32_t>(1u, rows / 16u));
    BoundaryThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
        const uint32_t r0 = (rows * tid) / eff;
        const uint32_t r1 = (rows * (tid + 1u)) / eff;
        for (uint32_t r = r0; r < r1; ++r) {

            hotpath_v5p2::rms_norm_row_f32_neon(x + static_cast<size_t>(r) * dim, w,
                                                out + static_cast<size_t>(r) * dim, dim, eps);
        }
    });
}

inline void layer_norm_no_affine_mod_row(const float *xr, const float *scale, float *dr,
                                         uint32_t dim, float eps) {

    hotpath_v5p2::layer_norm_no_affine_mod_row_neon(xr, scale, dr, dim, eps);
    return;
#if defined(__ARM_NEON)
    if ((dim & 7u) == 0u) {
        float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
        for (uint32_t c = 0u; c < dim; c += 8u) {
            vs0 = vaddq_f32(vs0, vld1q_f32(xr + c));
            vs1 = vaddq_f32(vs1, vld1q_f32(xr + c + 4u));
        }
        const float mean = static_cast<float>(
            (static_cast<double>(vaddvq_f32(vs0)) + static_cast<double>(vaddvq_f32(vs1))) / static_cast<double>(dim));
        const float32x4_t vm = vdupq_n_f32(mean);
        float32x4_t vv0 = vdupq_n_f32(0.0f), vv1 = vdupq_n_f32(0.0f);
        for (uint32_t c = 0u; c < dim; c += 8u) {
            const float32x4_t d0 = vsubq_f32(vld1q_f32(xr + c), vm);
            const float32x4_t d1 = vsubq_f32(vld1q_f32(xr + c + 4u), vm);
            vv0 = vfmaq_f32(vv0, d0, d0);
            vv1 = vfmaq_f32(vv1, d1, d1);
        }
        const double var = (static_cast<double>(vaddvq_f32(vv0)) + static_cast<double>(vaddvq_f32(vv1))) / static_cast<double>(dim);
        const float32x4_t vinv = vdupq_n_f32(1.0f / std::sqrt(static_cast<float>(var) + eps));
        const float32x4_t vone = vdupq_n_f32(1.0f);
        for (uint32_t c = 0u; c < dim; c += 8u) {
            const float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + c), vm), vinv);
            const float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(xr + c + 4u), vm), vinv);
            vst1q_f32(dr + c,      vmulq_f32(d0, vaddq_f32(vone, vld1q_f32(scale + c))));
            vst1q_f32(dr + c + 4u, vmulq_f32(d1, vaddq_f32(vone, vld1q_f32(scale + c + 4u))));
        }
        return;
    }
#endif
    double mean = 0.0;
    for (uint32_t c = 0u; c < dim; ++c) mean += static_cast<double>(xr[c]);
    mean /= static_cast<double>(dim);
    double var = 0.0;
    for (uint32_t c = 0u; c < dim; ++c) {
        const double d = static_cast<double>(xr[c]) - mean;
        var += d * d;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(dim)) + eps);
    for (uint32_t c = 0u; c < dim; ++c) {
        dr[c] = (static_cast<float>(static_cast<double>(xr[c]) - mean) * inv) * (1.0f + scale[c]);
    }
}

inline void layer_norm_no_affine_mod_mt(const float *x, const float *scale, float *out,
                                        uint32_t rows, uint32_t dim, float eps) {
    const uint32_t nth = std::min<uint32_t>(8u, std::max<uint32_t>(1u, rows / 16u));
    BoundaryThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
        const uint32_t r0 = (rows * tid) / eff;
        const uint32_t r1 = (rows * (tid + 1u)) / eff;
        for (uint32_t r = r0; r < r1; ++r) {
            layer_norm_no_affine_mod_row(x + static_cast<size_t>(r) * dim, scale,
                                         out + static_cast<size_t>(r) * dim, dim, eps);
        }
    });
}

inline void build_imggen_rope3d(int h_lat, int w_lat, int patch_size,
                                int n_txt_pad, int n_img_pad_extra,
                                std::vector<float> &cs_out) {
    const int h_len = h_lat / patch_size;
    const int w_len = w_lat / patch_size;
    const int n_img = h_len * w_len;
    const int total = n_txt_pad + n_img + n_img_pad_extra;
    cs_out.resize(static_cast<size_t>(total) * 128u);

    const int axes_dim[3] = {32, 48, 48};
    const double theta = 256.0;
    std::vector<float> omega[3];
    for (int a = 0; a < 3; ++a) {
        const int half = axes_dim[a] / 2;
        omega[a].resize(static_cast<size_t>(half));
        for (int j = 0; j < half; ++j) {
            omega[a][static_cast<size_t>(j)] =
                static_cast<float>(1.0 / std::pow(theta, (2.0 * static_cast<double>(j)) / static_cast<double>(axes_dim[a])));
        }
    }
    auto fill_tok = [&](int tok, float p0, float p1, float p2) {
        const float pos[3] = {p0, p1, p2};
        float *dst = cs_out.data() + static_cast<size_t>(tok) * 128u;
        int idx = 0;
        for (int a = 0; a < 3; ++a) {
            for (float om : omega[a]) {
                const float ang = pos[a] * om;
                dst[2 * idx + 0] = std::cos(ang);
                dst[2 * idx + 1] = std::sin(ang);
                ++idx;
            }
        }
    };
    for (int i = 0; i < n_txt_pad; ++i) fill_tok(i, static_cast<float>(i + 1), 0.0f, 0.0f);
    const float img_t = static_cast<float>(n_txt_pad + 1);
    for (int py = 0; py < h_len; ++py) {
        for (int px = 0; px < w_len; ++px) {
            fill_tok(n_txt_pad + py * w_len + px, img_t, static_cast<float>(py), static_cast<float>(px));
        }
    }
    for (int e = 0; e < n_img_pad_extra; ++e) {
        fill_tok(n_txt_pad + n_img + e, 0.0f, 0.0f, 0.0f);
    }
}

class CrHostThreadPool {
public:
    static constexpr uint32_t kMaxThreads = 8u;

    static CrHostThreadPool &instance() {
        static CrHostThreadPool pool;
        return pool;
    }

    uint32_t num_threads() const { return num_threads_; }

    void parallel_run(uint32_t ntasks, const std::function<void(uint32_t, uint32_t)> &fn) {
        const uint32_t eff = std::min<uint32_t>(ntasks, num_threads_);
        if (eff <= 1u || workers_.empty()) {
            fn(0u, 1u);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_     = &fn;
            cur_ntasks_ = eff;
            remaining_.store(eff - 1u, std::memory_order_release);
            ++gen_;
        }
        cv_go_.notify_all();

        fn(0u, eff);

        for (int sp = 0; sp < 4000; ++sp) {
            if (remaining_.load(std::memory_order_acquire) == 0u) return;
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0u; });
    }

private:
    CrHostThreadPool() {
        const auto &mgr  = cpu_aff::AffinityManager::instance();
        const auto &topo = mgr.topology();
        const uint32_t usable = std::max<uint32_t>(1u, topo.total_usable());
        uint32_t want = std::clamp<uint32_t>(usable, 1u, kMaxThreads);
        if (const char *env_t = std::getenv("HF_CR_THREADS")) {
            if (env_t[0] != '\0') {
                const int parsed = std::atoi(env_t);
                if (parsed >= 1) want = std::clamp<uint32_t>(static_cast<uint32_t>(parsed), 1u, kMaxThreads);
            }
        }
        num_threads_ = std::clamp<uint32_t>(want, 1u, kMaxThreads);

        std::vector<uint32_t> target_cpus;
        target_cpus.reserve(topo.prime_cpus.size() + topo.perf_cpus.size());
        for (uint32_t c : topo.prime_cpus) target_cpus.push_back(c);
        for (auto it = topo.perf_cpus.rbegin(); it != topo.perf_cpus.rend(); ++it) {
            target_cpus.push_back(*it);
        }
        const uint64_t full_allowed = topo.allowed_mask;
        const bool aff_disabled     = mgr.is_disabled();

        workers_.reserve(num_threads_ > 1u ? (num_threads_ - 1u) : 0u);
        for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
            uint64_t wmask = full_allowed;
            if (!aff_disabled && !target_cpus.empty()) {
                const uint32_t cpu = target_cpus[tid % target_cpus.size()];
                wmask = (1ULL << cpu);
            }
            workers_.emplace_back([this, tid, wmask]() {
                cpu_aff::detail::os_set_thread_name("hf_cr_neon");
                if (wmask != 0ULL) {
                    int err_ign = 0;
                    (void)cpu_aff::detail::os_apply_affinity_mask(wmask, &err_ign);
                }
                worker_loop(tid);
            });
        }
    }

    ~CrHostThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_go_.notify_all();
        for (auto &w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void worker_loop(uint32_t tid) {
        uint64_t my_gen = 0u;
        for (;;) {
            const std::function<void(uint32_t, uint32_t)> *fn = nullptr;
            uint32_t nt = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                fn = cur_fn_;
                nt = cur_ntasks_;
            }
            if (tid < nt && fn) {
                (*fn)(tid, nt);
                if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> lk(mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    uint32_t                                       num_threads_ = 1u;
    std::vector<std::thread>                       workers_;
    std::mutex                                     call_mu_;
    std::mutex                                     mu_;
    std::condition_variable                        cv_go_;
    std::condition_variable                        cv_done_;
    const std::function<void(uint32_t, uint32_t)> *cur_fn_     = nullptr;
    uint32_t                                       cur_ntasks_ = 0u;
    std::atomic<uint32_t>                          remaining_{0u};
    uint64_t                                       gen_  = 0u;
    bool                                           stop_ = false;
};

inline void linear_nt_f16w_range_neon(const float *x, const uint16_t *w_f16, float *y,
                                      uint32_t M, uint32_t n0, uint32_t n1,
                                      uint32_t N, uint32_t K) {
    if (M == 0u || n1 <= n0 || K == 0u) return;
    static constexpr uint32_t kBlockK    = 256u;
    static constexpr uint32_t kStackMaxM = 256u;

    alignas(64) float w_tile[4u][kBlockK];
    alignas(64) float y_stack[kStackMaxM * 4u];
    std::vector<float> y_heap;
    float *y_acc = y_stack;
    if (M > kStackMaxM) {
        y_heap.resize(static_cast<size_t>(M) * 4u);
        y_acc = y_heap.data();
    }

    uint32_t n = n0;
    for (; n + 4u <= n1; n += 4u) {
        std::memset(y_acc, 0, static_cast<size_t>(M) * 4u * sizeof(float));
        const uint16_t *w0 = w_f16 + static_cast<size_t>(n + 0u) * K;
        const uint16_t *w1 = w_f16 + static_cast<size_t>(n + 1u) * K;
        const uint16_t *w2 = w_f16 + static_cast<size_t>(n + 2u) * K;
        const uint16_t *w3 = w_f16 + static_cast<size_t>(n + 3u) * K;

        for (uint32_t kb = 0u; kb < K; kb += kBlockK) {
            const uint32_t kl = std::min<uint32_t>(kBlockK, K - kb);
#if defined(__ARM_NEON) || defined(__aarch64__)
            if (kb + kBlockK < K) {
                __builtin_prefetch(w0 + kb + kBlockK, 0, 0);
                __builtin_prefetch(w1 + kb + kBlockK, 0, 0);
                __builtin_prefetch(w2 + kb + kBlockK, 0, 0);
                __builtin_prefetch(w3 + kb + kBlockK, 0, 0);
                if (kb + 2u * kBlockK < K) {
                    __builtin_prefetch(w0 + kb + 2u * kBlockK, 0, 0);
                    __builtin_prefetch(w1 + kb + 2u * kBlockK, 0, 0);
                    __builtin_prefetch(w2 + kb + 2u * kBlockK, 0, 0);
                    __builtin_prefetch(w3 + kb + 2u * kBlockK, 0, 0);
                }
            }
#endif
            hotpath_v5p2::fp16_to_fp32_neon(w0 + kb, w_tile[0], kl);
            hotpath_v5p2::fp16_to_fp32_neon(w1 + kb, w_tile[1], kl);
            hotpath_v5p2::fp16_to_fp32_neon(w2 + kb, w_tile[2], kl);
            hotpath_v5p2::fp16_to_fp32_neon(w3 + kb, w_tile[3], kl);

            uint32_t r = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (; r + 4u <= M; r += 4u) {
                const float *x0 = x + static_cast<size_t>(r + 0u) * K + kb;
                const float *x1 = x + static_cast<size_t>(r + 1u) * K + kb;
                const float *x2 = x + static_cast<size_t>(r + 2u) * K + kb;
                const float *x3 = x + static_cast<size_t>(r + 3u) * K + kb;
                float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                uint32_t k = 0u;
                for (; k + 4u <= kl; k += 4u) {
                    const float32x4_t vx0 = vld1q_f32(x0 + k);
                    const float32x4_t vx1 = vld1q_f32(x1 + k);
                    const float32x4_t vx2 = vld1q_f32(x2 + k);
                    const float32x4_t vx3 = vld1q_f32(x3 + k);
                    const float32x4_t vw0 = vld1q_f32(w_tile[0] + k);
                    const float32x4_t vw1 = vld1q_f32(w_tile[1] + k);
                    const float32x4_t vw2 = vld1q_f32(w_tile[2] + k);
                    const float32x4_t vw3 = vld1q_f32(w_tile[3] + k);
                    c00 = vfmaq_f32(c00, vx0, vw0); c01 = vfmaq_f32(c01, vx0, vw1);
                    c02 = vfmaq_f32(c02, vx0, vw2); c03 = vfmaq_f32(c03, vx0, vw3);
                    c10 = vfmaq_f32(c10, vx1, vw0); c11 = vfmaq_f32(c11, vx1, vw1);
                    c12 = vfmaq_f32(c12, vx1, vw2); c13 = vfmaq_f32(c13, vx1, vw3);
                    c20 = vfmaq_f32(c20, vx2, vw0); c21 = vfmaq_f32(c21, vx2, vw1);
                    c22 = vfmaq_f32(c22, vx2, vw2); c23 = vfmaq_f32(c23, vx2, vw3);
                    c30 = vfmaq_f32(c30, vx3, vw0); c31 = vfmaq_f32(c31, vx3, vw1);
                    c32 = vfmaq_f32(c32, vx3, vw2); c33 = vfmaq_f32(c33, vx3, vw3);
                }
                const float32x4_t s0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
                const float32x4_t s1 = vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13));
                const float32x4_t s2 = vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23));
                const float32x4_t s3 = vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33));
                float *ya0 = y_acc + static_cast<size_t>(r + 0u) * 4u;
                float *ya1 = y_acc + static_cast<size_t>(r + 1u) * 4u;
                float *ya2 = y_acc + static_cast<size_t>(r + 2u) * 4u;
                float *ya3 = y_acc + static_cast<size_t>(r + 3u) * 4u;
                vst1q_f32(ya0, vaddq_f32(vld1q_f32(ya0), s0));
                vst1q_f32(ya1, vaddq_f32(vld1q_f32(ya1), s1));
                vst1q_f32(ya2, vaddq_f32(vld1q_f32(ya2), s2));
                vst1q_f32(ya3, vaddq_f32(vld1q_f32(ya3), s3));
                for (; k < kl; ++k) {
                    const float fw0 = w_tile[0][k], fw1 = w_tile[1][k], fw2 = w_tile[2][k], fw3 = w_tile[3][k];
                    ya0[0] += x0[k] * fw0; ya0[1] += x0[k] * fw1; ya0[2] += x0[k] * fw2; ya0[3] += x0[k] * fw3;
                    ya1[0] += x1[k] * fw0; ya1[1] += x1[k] * fw1; ya1[2] += x1[k] * fw2; ya1[3] += x1[k] * fw3;
                    ya2[0] += x2[k] * fw0; ya2[1] += x2[k] * fw1; ya2[2] += x2[k] * fw2; ya2[3] += x2[k] * fw3;
                    ya3[0] += x3[k] * fw0; ya3[1] += x3[k] * fw1; ya3[2] += x3[k] * fw2; ya3[3] += x3[k] * fw3;
                }
            }
            for (; r < M; ++r) {
                const float *xr = x + static_cast<size_t>(r) * K + kb;
                float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
                uint32_t k = 0u;
                for (; k + 4u <= kl; k += 4u) {
                    const float32x4_t vx = vld1q_f32(xr + k);
                    c0 = vfmaq_f32(c0, vx, vld1q_f32(w_tile[0] + k));
                    c1 = vfmaq_f32(c1, vx, vld1q_f32(w_tile[1] + k));
                    c2 = vfmaq_f32(c2, vx, vld1q_f32(w_tile[2] + k));
                    c3 = vfmaq_f32(c3, vx, vld1q_f32(w_tile[3] + k));
                }
                float *yar = y_acc + static_cast<size_t>(r) * 4u;
                const float32x4_t sr = vpaddq_f32(vpaddq_f32(c0, c1), vpaddq_f32(c2, c3));
                vst1q_f32(yar, vaddq_f32(vld1q_f32(yar), sr));
                for (; k < kl; ++k) {
                    yar[0] += xr[k] * w_tile[0][k];
                    yar[1] += xr[k] * w_tile[1][k];
                    yar[2] += xr[k] * w_tile[2][k];
                    yar[3] += xr[k] * w_tile[3][k];
                }
            }
#else
            for (; r < M; ++r) {
                const float *xr = x + static_cast<size_t>(r) * K + kb;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t k = 0u; k < kl; ++k) {
                    const float xv = xr[k];
                    a0 = hotpath_v5p2::fast_fma_f32(xv, w_tile[0][k], a0);
                    a1 = hotpath_v5p2::fast_fma_f32(xv, w_tile[1][k], a1);
                    a2 = hotpath_v5p2::fast_fma_f32(xv, w_tile[2][k], a2);
                    a3 = hotpath_v5p2::fast_fma_f32(xv, w_tile[3][k], a3);
                }
                float *yar = y_acc + static_cast<size_t>(r) * 4u;
                yar[0] += a0; yar[1] += a1; yar[2] += a2; yar[3] += a3;
            }
#endif
        }
        for (uint32_t r = 0u; r < M; ++r) {
            float *dst = y + static_cast<size_t>(r) * N + n;
            const float *src = y_acc + static_cast<size_t>(r) * 4u;
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        }
    }

    for (; n < n1; ++n) {
        const uint16_t *wn = w_f16 + static_cast<size_t>(n) * K;
        for (uint32_t r = 0u; r < M; ++r) y[static_cast<size_t>(r) * N + n] = 0.0f;
        for (uint32_t kb = 0u; kb < K; kb += kBlockK) {
            const uint32_t kl = std::min<uint32_t>(kBlockK, K - kb);
            hotpath_v5p2::fp16_to_fp32_neon(wn + kb, w_tile[0], kl);
            for (uint32_t r = 0u; r < M; ++r) {
                const float *xr = x + static_cast<size_t>(r) * K + kb;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < kl; ++k) acc = hotpath_v5p2::fast_fma_f32(xr[k], w_tile[0][k], acc);
                y[static_cast<size_t>(r) * N + n] += acc;
            }
        }
    }
}

inline void linear_nt_f16w_mt(const float *x, const uint16_t *w_f16, float *y,
                              uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t nth = std::min<uint32_t>(CrHostThreadPool::instance().num_threads(),
                                            std::max<uint32_t>(1u, N / 64u));
    if (nth <= 1u) {
        linear_nt_f16w_range_neon(x, w_f16, y, M, 0u, N, N, K);
        return;
    }
    const uint32_t n_blocks4 = (N + 3u) / 4u;
    CrHostThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
        const uint32_t b0 = (n_blocks4 * tid) / eff;
        const uint32_t b1 = (n_blocks4 * (tid + 1u)) / eff;
        const uint32_t n0 = std::min<uint32_t>(N, b0 * 4u);
        const uint32_t n1 = std::min<uint32_t>(N, b1 * 4u);
        linear_nt_f16w_range_neon(x, w_f16, y, M, n0, n1, N, K);
    });
}

inline void ffn_swiglu_f16w_range_neon(const float *x, const uint16_t *w1_f16, const uint16_t *w3_f16,
                                       float *mid_out, uint32_t M, uint32_t h0, uint32_t h1,
                                       uint32_t H, uint32_t K) {
    if (M == 0u || h1 <= h0 || K == 0u) return;
    static constexpr uint32_t kTileH = 64u;
    static constexpr uint32_t kStackMaxM = 128u;
    alignas(64) float g_stack[kStackMaxM * kTileH];
    alignas(64) float u_stack[kStackMaxM * kTileH];
    std::vector<float> g_heap;
    std::vector<float> u_heap;
    float *g_ptr = g_stack;
    float *u_ptr = u_stack;
    if (M > kStackMaxM) {
        g_heap.resize(static_cast<size_t>(M) * kTileH);
        u_heap.resize(static_cast<size_t>(M) * kTileH);
        g_ptr = g_heap.data();
        u_ptr = u_heap.data();
    }
    for (uint32_t hb = h0; hb < h1; hb += kTileH) {
        const uint32_t hl = std::min<uint32_t>(kTileH, h1 - hb);
        linear_nt_f16w_range_neon(x, w1_f16 + static_cast<size_t>(hb) * K, g_ptr, M, 0u, hl, hl, K);
        linear_nt_f16w_range_neon(x, w3_f16 + static_cast<size_t>(hb) * K, u_ptr, M, 0u, hl, hl, K);
        for (uint32_t r = 0u; r < M; ++r) {
            const float *gr = g_ptr + static_cast<size_t>(r) * hl;
            const float *ur = u_ptr + static_cast<size_t>(r) * hl;
            float       *mr = mid_out + static_cast<size_t>(r) * H + hb;
            uint32_t j = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (; j + 4u <= hl; j += 4u) {
                const float32x4_t vg = vld1q_f32(gr + j);
                const float32x4_t vu = vld1q_f32(ur + j);
                vst1q_f32(mr + j, vmulq_f32(hotpath_v5p2::silu_f32x4_neon(vg), vu));
            }
#endif
            for (; j < hl; ++j) {
                mr[j] = hotpath_v5p2::fast_silu_f32_lane(gr[j]) * ur[j];
            }
        }
    }
}

inline void ffn_swiglu_f16w_mt(const float *x, const uint16_t *w1_f16, const uint16_t *w3_f16,
                               float *mid_out, uint32_t M, uint32_t H, uint32_t K) {
    const uint32_t nth = std::min<uint32_t>(CrHostThreadPool::instance().num_threads(),
                                            std::max<uint32_t>(1u, H / 64u));
    if (nth <= 1u) {
        ffn_swiglu_f16w_range_neon(x, w1_f16, w3_f16, mid_out, M, 0u, H, H, K);
        return;
    }
    const uint32_t h_blocks4 = (H + 3u) / 4u;
    CrHostThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
        const uint32_t b0 = (h_blocks4 * tid) / eff;
        const uint32_t b1 = (h_blocks4 * (tid + 1u)) / eff;
        const uint32_t h0 = std::min<uint32_t>(H, b0 * 4u);
        const uint32_t h1 = std::min<uint32_t>(H, b1 * 4u);
        ffn_swiglu_f16w_range_neon(x, w1_f16, w3_f16, mid_out, M, h0, h1, H, K);
    });
}

inline void cr_qkv_norm_rope_attn_mt(const float *qkv, const float *qn_w, const float *kn_w,
                                     const float *pe_cs, float *o_out,
                                     uint32_t M, uint32_t H, uint32_t HD, float qk_eps = 1e-6f) {
    const uint32_t D = H * HD;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const uint32_t nth = std::min<uint32_t>(CrHostThreadPool::instance().num_threads(),
                                            std::max<uint32_t>(1u, H));
    CrHostThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
        const uint32_t h0 = (H * tid) / eff;
        const uint32_t h1 = (H * (tid + 1u)) / eff;
        std::vector<float> qh(static_cast<size_t>(M) * HD);
        std::vector<float> kh(static_cast<size_t>(M) * HD);
        std::vector<float> vh(static_cast<size_t>(M) * HD);
        std::vector<float> scores(M);
        std::vector<float> acc(HD);

        for (uint32_t h = h0; h < h1; ++h) {

            for (uint32_t m = 0u; m < M; ++m) {
                const size_t rbase = static_cast<size_t>(m) * (3u * D);
                const float *rq = qkv + rbase + static_cast<size_t>(h) * HD;
                const float *rk = qkv + rbase + static_cast<size_t>(H + h) * HD;
                const float *rv = qkv + rbase + static_cast<size_t>(2u * H + h) * HD;
                const float *pe = pe_cs + static_cast<size_t>(m) * HD;
                float *dq = qh.data() + static_cast<size_t>(m) * HD;
                float *dk = kh.data() + static_cast<size_t>(m) * HD;
                float *dv = vh.data() + static_cast<size_t>(m) * HD;

                hotpath_v5p2::rms_norm_row_f32_neon(rq, qn_w, dq, HD, qk_eps);
                hotpath_v5p2::rms_norm_row_f32_neon(rk, kn_w, dk, HD, qk_eps);
                std::memcpy(dv, rv, static_cast<size_t>(HD) * sizeof(float));

                for (uint32_t j = 0u; j < HD / 2u; ++j) {
                    const uint32_t i0 = 2u * j;
                    const float c = pe[i0 + 0u];
                    const float s = pe[i0 + 1u];
                    const float qa = dq[i0], qb = dq[i0 + 1u];
                    dq[i0]      = qa * c - qb * s;
                    dq[i0 + 1u] = qa * s + qb * c;
                    const float ka = dk[i0], kb = dk[i0 + 1u];
                    dk[i0]      = ka * c - kb * s;
                    dk[i0 + 1u] = ka * s + kb * c;
                }
            }

            for (uint32_t q = 0u; q < M; ++q) {
                const float *qp = qh.data() + static_cast<size_t>(q) * HD;
                float smax = -1e30f;
                for (uint32_t k = 0u; k < M; ++k) {
                    const float *kp = kh.data() + static_cast<size_t>(k) * HD;
                    float dot = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    if ((HD & 7u) == 0u) {
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        for (uint32_t d = 0u; d < HD; d += 8u) {
                            a0 = vfmaq_f32(a0, vld1q_f32(qp + d + 0u), vld1q_f32(kp + d + 0u));
                            a1 = vfmaq_f32(a1, vld1q_f32(qp + d + 4u), vld1q_f32(kp + d + 4u));
                        }
                        dot = vaddvq_f32(vaddq_f32(a0, a1));
                    } else
#endif
                    {
                        for (uint32_t d = 0u; d < HD; ++d) dot = hotpath_v5p2::fast_fma_f32(qp[d], kp[d], dot);
                    }
                    const float sc = dot * scale;
                    scores[k] = sc;
                    if (sc > smax) smax = sc;
                }

                double sum = 0.0;
                for (uint32_t k = 0u; k < M; ++k) {
                    const float e = std::exp(scores[k] - smax);
                    scores[k] = e;
                    sum += static_cast<double>(e);
                }
                const float inv_s = 1.0f / static_cast<float>(std::max(sum, 1e-30));

                std::fill(acc.begin(), acc.end(), 0.0f);
                for (uint32_t k = 0u; k < M; ++k) {
                    const float p = scores[k] * inv_s;
                    const float *vp = vh.data() + static_cast<size_t>(k) * HD;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    if ((HD & 7u) == 0u) {
                        const float32x4_t vp4 = vdupq_n_f32(p);
                        for (uint32_t d = 0u; d < HD; d += 8u) {
                            vst1q_f32(acc.data() + d + 0u, vfmaq_f32(vld1q_f32(acc.data() + d + 0u), vp4, vld1q_f32(vp + d + 0u)));
                            vst1q_f32(acc.data() + d + 4u, vfmaq_f32(vld1q_f32(acc.data() + d + 4u), vp4, vld1q_f32(vp + d + 4u)));
                        }
                    } else
#endif
                    {
                        for (uint32_t d = 0u; d < HD; ++d) acc[d] = hotpath_v5p2::fast_fma_f32(p, vp[d], acc[d]);
                    }
                }
                float *dst = o_out + static_cast<size_t>(q) * D + static_cast<size_t>(h) * HD;
                std::memcpy(dst, acc.data(), static_cast<size_t>(HD) * sizeof(float));
            }
        }
    });
}

inline void cr_postnorm_res_add_mt(const float *branch, float *x_inout, const float *post_w,
                                   float *next_act_out, const float *next_w,
                                   uint32_t M, uint32_t D, float eps = 1e-5f) {
    const uint32_t nth = std::min<uint32_t>(CrHostThreadPool::instance().num_threads(),
                                            std::max<uint32_t>(1u, M / 4u));
    CrHostThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
        const uint32_t r0 = (M * tid) / eff;
        const uint32_t r1 = (M * (tid + 1u)) / eff;
        alignas(64) float tmp_stack[4096];
        std::vector<float> tmp_heap;
        float *tmp_ptr = tmp_stack;
        if (D > 4096u) {
            tmp_heap.resize(D);
            tmp_ptr = tmp_heap.data();
        }
        for (uint32_t r = r0; r < r1; ++r) {
            const float *br = branch  + static_cast<size_t>(r) * D;
            float       *xr = x_inout + static_cast<size_t>(r) * D;
            hotpath_v5p2::rms_norm_row_f32_neon(br, post_w, tmp_ptr, D, eps);
            uint32_t c = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (; c + 8u <= D; c += 8u) {
                vst1q_f32(xr + c + 0u, vaddq_f32(vld1q_f32(xr + c + 0u), vld1q_f32(tmp_ptr + c + 0u)));
                vst1q_f32(xr + c + 4u, vaddq_f32(vld1q_f32(xr + c + 4u), vld1q_f32(tmp_ptr + c + 4u)));
            }
#endif
            for (; c < D; ++c) xr[c] += tmp_ptr[c];
            if (next_act_out && next_w) {
                hotpath_v5p2::rms_norm_row_f32_neon(xr, next_w,
                                                    next_act_out + static_cast<size_t>(r) * D, D, eps);
            }
        }
    });
}

inline void cr_block_forward_ref_f32(const float *x_in, float *x_out, uint32_t M,
                                     uint32_t D, uint32_t H, uint32_t HD, uint32_t FfnH,
                                     const float *an1, const float *an2,
                                     const float *fn1, const float *fn2,
                                     const float *qn,  const float *kn,
                                     const float *pe_cs,
                                     const float *w_qkv, const float *w_out,
                                     const float *w_w1,  const float *w_w3, const float *w_w2) {
    auto rms = [](const float *src, const float *w, float *dst, uint32_t n, float eps) {
        double sq = 0.0;
        for (uint32_t i = 0u; i < n; ++i) sq += static_cast<double>(src[i]) * static_cast<double>(src[i]);
        const float inv = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + static_cast<double>(eps)));
        for (uint32_t i = 0u; i < n; ++i) dst[i] = (src[i] * inv) * w[i];
    };
    auto lin = [](const float *a, const float *w, float *c, uint32_t m, uint32_t n, uint32_t k) {
        for (uint32_t r = 0u; r < m; ++r) {
            const float *ar = a + static_cast<size_t>(r) * k;
            float       *cr = c + static_cast<size_t>(r) * n;
            for (uint32_t j = 0u; j < n; ++j) {
                const float *wj = w + static_cast<size_t>(j) * k;
                double acc = 0.0;
                for (uint32_t t = 0u; t < k; ++t) acc += static_cast<double>(ar[t]) * static_cast<double>(wj[t]);
                cr[j] = static_cast<float>(acc);
            }
        }
    };

    std::vector<float> x(x_in, x_in + static_cast<size_t>(M) * D);
    std::vector<float> act(static_cast<size_t>(M) * D);
    for (uint32_t r = 0u; r < M; ++r) rms(x.data() + static_cast<size_t>(r) * D, an1, act.data() + static_cast<size_t>(r) * D, D, 1e-5f);

    std::vector<float> qkv(static_cast<size_t>(M) * 3u * D);
    lin(act.data(), w_qkv, qkv.data(), M, 3u * D, D);

    std::vector<float> o_attn(static_cast<size_t>(M) * D, 0.0f);
    const float sc = 1.0f / std::sqrt(static_cast<float>(HD));
    std::vector<float> qh(static_cast<size_t>(M) * HD), kh(static_cast<size_t>(M) * HD), vh(static_cast<size_t>(M) * HD);
    std::vector<double> scores(M);
    for (uint32_t h = 0u; h < H; ++h) {
        for (uint32_t m = 0u; m < M; ++m) {
            const size_t rb = static_cast<size_t>(m) * 3u * D;
            rms(qkv.data() + rb + static_cast<size_t>(h) * HD, qn, qh.data() + static_cast<size_t>(m) * HD, HD, 1e-6f);
            rms(qkv.data() + rb + static_cast<size_t>(H + h) * HD, kn, kh.data() + static_cast<size_t>(m) * HD, HD, 1e-6f);
            std::memcpy(vh.data() + static_cast<size_t>(m) * HD, qkv.data() + rb + static_cast<size_t>(2u * H + h) * HD, HD * sizeof(float));
            const float *pe = pe_cs + static_cast<size_t>(m) * HD;
            float *dq = qh.data() + static_cast<size_t>(m) * HD;
            float *dk = kh.data() + static_cast<size_t>(m) * HD;
            for (uint32_t j = 0u; j < HD / 2u; ++j) {
                const uint32_t i0 = 2u * j;
                const float c = pe[i0], s = pe[i0 + 1u];
                const float qa = dq[i0], qb = dq[i0 + 1u];
                dq[i0] = qa * c - qb * s; dq[i0 + 1u] = qa * s + qb * c;
                const float ka = dk[i0], kb = dk[i0 + 1u];
                dk[i0] = ka * c - kb * s; dk[i0 + 1u] = ka * s + kb * c;
            }
        }
        for (uint32_t q = 0u; q < M; ++q) {
            double smax = -1e30;
            for (uint32_t k = 0u; k < M; ++k) {
                double dot = 0.0;
                for (uint32_t d = 0u; d < HD; ++d) {
                    dot += static_cast<double>(qh[static_cast<size_t>(q) * HD + d]) *
                           static_cast<double>(kh[static_cast<size_t>(k) * HD + d]);
                }
                scores[k] = dot * static_cast<double>(sc);
                if (scores[k] > smax) smax = scores[k];
            }
            double ssum = 0.0;
            for (uint32_t k = 0u; k < M; ++k) { scores[k] = std::exp(scores[k] - smax); ssum += scores[k]; }
            for (uint32_t d = 0u; d < HD; ++d) {
                double a = 0.0;
                for (uint32_t k = 0u; k < M; ++k) a += (scores[k] / ssum) * static_cast<double>(vh[static_cast<size_t>(k) * HD + d]);
                o_attn[static_cast<size_t>(q) * D + static_cast<size_t>(h) * HD + d] = static_cast<float>(a);
            }
        }
    }

    std::vector<float> br(static_cast<size_t>(M) * D);
    lin(o_attn.data(), w_out, br.data(), M, D, D);
    std::vector<float> tmp(D);
    for (uint32_t r = 0u; r < M; ++r) {
        rms(br.data() + static_cast<size_t>(r) * D, an2, tmp.data(), D, 1e-5f);
        for (uint32_t c = 0u; c < D; ++c) x[static_cast<size_t>(r) * D + c] += tmp[c];
        rms(x.data() + static_cast<size_t>(r) * D, fn1, act.data() + static_cast<size_t>(r) * D, D, 1e-5f);
    }

    std::vector<float> g1(static_cast<size_t>(M) * FfnH), u3(static_cast<size_t>(M) * FfnH), mid(static_cast<size_t>(M) * FfnH);
    lin(act.data(), w_w1, g1.data(), M, FfnH, D);
    lin(act.data(), w_w3, u3.data(), M, FfnH, D);
    for (size_t i = 0u; i < mid.size(); ++i) {
        const double gv = static_cast<double>(g1[i]);
        mid[i] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * static_cast<double>(u3[i]));
    }

    lin(mid.data(), w_w2, br.data(), M, D, FfnH);
    for (uint32_t r = 0u; r < M; ++r) {
        rms(br.data() + static_cast<size_t>(r) * D, fn2, tmp.data(), D, 1e-5f);
        for (uint32_t c = 0u; c < D; ++c) x[static_cast<size_t>(r) * D + c] += tmp[c];
    }
    std::memcpy(x_out, x.data(), x.size() * sizeof(float));
}

}

class ImgGenEmbedders {
public:
    static constexpr uint32_t kCapDim    = 2560u;
    static constexpr uint32_t kHiddenDim = 3840u;
    static constexpr uint32_t kPatchDim  = 64u;
    static constexpr uint32_t kPadMult   = 32u;

    bool load(const std::string &st_path, std::string *err_out = nullptr) {
        SafetensorsFile sf;
        if (!sf.open(st_path, err_out)) return false;
        if (!sf.read_tensor_f32("t_embedder.mlp.0.weight", t_w0_) ||
            !sf.read_tensor_f32("t_embedder.mlp.0.bias",   t_b0_) ||
            !sf.read_tensor_f32("t_embedder.mlp.2.weight", t_w2_) ||
            !sf.read_tensor_f32("t_embedder.mlp.2.bias",   t_b2_) ||
            !sf.read_tensor_f32("cap_embedder.0.weight",   cap_w0_) ||
            !sf.read_tensor_f32("cap_embedder.1.weight",   cap_w1_) ||
            !sf.read_tensor_f32("cap_embedder.1.bias",     cap_b1_) ||
            !sf.read_tensor_f32("x_embedder.weight",       x_w_) ||
            !sf.read_tensor_f32("x_embedder.bias",         x_b_)) {
            if (err_out) *err_out = "Missing required embedder tensor in " + st_path;
            return false;
        }
        has_cap_pad_ = sf.read_tensor_f32("cap_pad_token", cap_pad_);
        has_x_pad_   = sf.read_tensor_f32("x_pad_token",   x_pad_);
        if (has_x_pad_ && x_pad_.size() == kHiddenDim) {
            x_pad_bf16_.resize(kHiddenDim);
            hotpath_v5p2::fp32_to_bf16_rne_neon(x_pad_.data(), x_pad_bf16_.data(), kHiddenDim);
        } else {
            x_pad_bf16_.clear();
        }

        patches_scratch_.assign(4096u * kPatchDim, 0.0f);
        loaded_ = true;
        return true;
    }

    bool is_loaded() const { return loaded_; }

    bool compute_t_emb(double sigma, std::vector<float> &t_emb_out) const {
        if (!loaded_) return false;
        const float t = static_cast<float>((1.0 - sigma) * 1000.0);
        float tf[256];
        const float neg_log_mp = -std::log(10000.0f);
        for (int j = 0; j < 128; ++j) {
            const float freq = std::exp(neg_log_mp * static_cast<float>(j) / 128.0f);
            const float arg  = t * freq;
            tf[j]       = std::cos(arg);
            tf[j + 128] = std::sin(arg);
        }
        float h[1024];
        bnd_math::linear_nt_range(tf, t_w0_.data(), t_b0_.data(), h, 0u, 1u, 1024u, 256u);
        for (int i = 0; i < 1024; ++i) h[i] = h[i] / (1.0f + std::exp(-h[i]));
        t_emb_out.resize(256u);
        bnd_math::linear_nt_range(h, t_w2_.data(), t_b2_.data(), t_emb_out.data(), 0u, 1u, 256u, 1024u);
        return true;
    }

    bool embed_cap(const float *cond_raw, uint32_t n_txt_raw,
                   uint32_t &n_txt_pad_out, std::vector<float> &cap_out) const {
        if (!loaded_ || !cond_raw || n_txt_raw == 0u) return false;
        cap_norm_scratch_.resize(static_cast<size_t>(n_txt_raw) * kCapDim);
        bnd_math::rms_norm_f64_mt(cond_raw, cap_w0_.data(), cap_norm_scratch_.data(), n_txt_raw, kCapDim, 1e-5f);
        const uint32_t pad_extra = (kPadMult - (n_txt_raw % kPadMult)) % kPadMult;
        n_txt_pad_out = n_txt_raw + pad_extra;
        cap_out.resize(static_cast<size_t>(n_txt_pad_out) * kHiddenDim);
        bnd_math::linear_nt_mt(cap_norm_scratch_.data(), cap_w1_.data(), cap_b1_.data(), cap_out.data(),
                               n_txt_raw, kHiddenDim, kCapDim);
        if (pad_extra > 0u) {
            for (uint32_t e = 0u; e < pad_extra; ++e) {
                float *dst = cap_out.data() + static_cast<size_t>(n_txt_raw + e) * kHiddenDim;
                if (has_cap_pad_ && cap_pad_.size() == kHiddenDim) {
                    std::memcpy(dst, cap_pad_.data(), kHiddenDim * sizeof(float));
                } else {
                    std::memset(dst, 0, kHiddenDim * sizeof(float));
                }
            }
        }
        return true;
    }

    bool embed_x_into(const float *latent_nchw, uint32_t h_lat, uint32_t w_lat,
                      uint32_t &n_img_out, uint32_t &n_img_pad_extra_out,
                      float *x_dst_ptr, size_t x_dst_cap_elems) const {
        if (!loaded_ || !latent_nchw || !x_dst_ptr || (h_lat % 2u) != 0u || (w_lat % 2u) != 0u) return false;
        const uint32_t C = 16u, p = 2u;
        const uint32_t h_len = h_lat / p, w_len = w_lat / p;
        n_img_out = h_len * w_len;
        n_img_pad_extra_out = (kPadMult - (n_img_out % kPadMult)) % kPadMult;
        const uint32_t n_tot = n_img_out + n_img_pad_extra_out;
        if (x_dst_cap_elems < static_cast<size_t>(n_tot) * kHiddenDim) return false;

        (void)C;
        const uint32_t nth = std::min<uint32_t>(
            bnd_math::BoundaryThreadPool::instance().num_threads(),
            std::max<uint32_t>(1u, h_len / 4u));
        bnd_math::BoundaryThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
            const uint32_t py0 = (h_len * tid) / eff;
            const uint32_t py1 = (h_len * (tid + 1u)) / eff;
            hotpath_v5p2::embed_x_rows_fused_neon(
                latent_nchw, h_lat, w_lat, x_w_.data(), x_b_.data(),
                x_dst_ptr, py0, py1, kHiddenDim);
        });

        if (n_img_pad_extra_out > 0u) {
            for (uint32_t e = 0u; e < n_img_pad_extra_out; ++e) {
                float *dst = x_dst_ptr + static_cast<size_t>(n_img_out + e) * kHiddenDim;
                if (has_x_pad_ && x_pad_.size() == kHiddenDim) {
                    std::memcpy(dst, x_pad_.data(), kHiddenDim * sizeof(float));
                } else {
                    std::memset(dst, 0, kHiddenDim * sizeof(float));
                }
            }
        }
        return true;
    }

    bool embed_x_into_bf16(const float *latent_nchw, uint32_t h_lat, uint32_t w_lat,
                           uint32_t &n_img_out, uint32_t &n_img_pad_extra_out,
                           uint16_t *x_dst_bf16, size_t x_dst_cap_elems) const {
        if (!loaded_ || !latent_nchw || !x_dst_bf16 || (h_lat % 2u) != 0u || (w_lat % 2u) != 0u) return false;
        const uint32_t p = 2u;
        const uint32_t h_len = h_lat / p, w_len = w_lat / p;
        n_img_out = h_len * w_len;
        n_img_pad_extra_out = (kPadMult - (n_img_out % kPadMult)) % kPadMult;
        const uint32_t n_tot = n_img_out + n_img_pad_extra_out;
        if (x_dst_cap_elems < static_cast<size_t>(n_tot) * kHiddenDim) return false;

        const uint32_t nth = std::min<uint32_t>(
            bnd_math::BoundaryThreadPool::instance().num_threads(),
            std::max<uint32_t>(1u, h_len / 4u));
        bnd_math::BoundaryThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
            const uint32_t py0 = (h_len * tid) / eff;
            const uint32_t py1 = (h_len * (tid + 1u)) / eff;
            hotpath_v5p2::embed_x_rows_fused_bf16_neon(
                latent_nchw, h_lat, w_lat, x_w_.data(), x_b_.data(),
                x_dst_bf16, py0, py1, kHiddenDim);
        });

        if (n_img_pad_extra_out > 0u) {
            for (uint32_t e = 0u; e < n_img_pad_extra_out; ++e) {
                uint16_t *dst = x_dst_bf16 + static_cast<size_t>(n_img_out + e) * kHiddenDim;
                if (has_x_pad_ && x_pad_bf16_.size() == kHiddenDim) {
                    std::memcpy(dst, x_pad_bf16_.data(), kHiddenDim * sizeof(uint16_t));
                } else {
                    std::memset(dst, 0, kHiddenDim * sizeof(uint16_t));
                }
            }
        }
        return true;
    }

    bool embed_x(const float *latent_nchw, uint32_t h_lat, uint32_t w_lat,
                 uint32_t &n_img_out, uint32_t &n_img_pad_extra_out,
                 std::vector<float> &x_out) const {
        if (!loaded_ || !latent_nchw || (h_lat % 2u) != 0u || (w_lat % 2u) != 0u) return false;
        const uint32_t n_img = (h_lat / 2u) * (w_lat / 2u);
        const uint32_t n_pad = (kPadMult - (n_img % kPadMult)) % kPadMult;
        x_out.resize(static_cast<size_t>(n_img + n_pad) * kHiddenDim);
        return embed_x_into(latent_nchw, h_lat, w_lat, n_img_out, n_img_pad_extra_out,
                            x_out.data(), x_out.size());
    }

private:
    bool                       loaded_      = false;
    bool                       has_cap_pad_ = false;
    bool                       has_x_pad_   = false;
    std::vector<float>         t_w0_, t_b0_, t_w2_, t_b2_;
    std::vector<float>         cap_w0_, cap_w1_, cap_b1_, cap_pad_;
    std::vector<float>         x_w_, x_b_, x_pad_;
    std::vector<uint16_t>      x_pad_bf16_;
    mutable std::vector<float> patches_scratch_;
    mutable std::vector<float> cap_norm_scratch_;
};

class ImgGenContextRefinerBlockHost {
public:
    static constexpr uint32_t kDefaultDim   = 3840u;
    static constexpr uint32_t kDefaultHeads = 30u;
    static constexpr uint32_t kDefaultHD    = 128u;
    static constexpr uint32_t kDefaultFfnH  = 10240u;

    bool load(const std::string &blk_st_path, const std::string &block_prefix,
              std::string *err_out = nullptr,
              uint32_t dim = kDefaultDim, uint32_t heads = kDefaultHeads,
              uint32_t hd = kDefaultHD, uint32_t ffn_h = kDefaultFfnH) {
        HfModelLoader loader;
        loader.set_cr_host_cpu(true);
        if (!loader.open_file(blk_st_path, nullptr, err_out)) return false;
        const bool ok = load_from_loader(loader, block_prefix, err_out, dim, heads, hd, ffn_h);
        loader.close();
        return ok;
    }

    bool load_from_memory_view(const uint8_t *buf, size_t len, const std::string &block_prefix,
                               std::string *err_out = nullptr,
                               uint32_t dim = kDefaultDim, uint32_t heads = kDefaultHeads,
                               uint32_t hd = kDefaultHD, uint32_t ffn_h = kDefaultFfnH) {
        HfModelLoader loader;
        loader.set_cr_host_cpu(true);
        if (!loader.open_memory_view(buf, len, nullptr, err_out)) return false;
        const bool ok = load_from_loader(loader, block_prefix, err_out, dim, heads, hd, ffn_h);
        loader.close();
        return ok;
    }

    bool load_from_f32_weights(uint32_t dim, uint32_t heads, uint32_t hd, uint32_t ffn_h,
                               const std::vector<float> &an1, const std::vector<float> &an2,
                               const std::vector<float> &fn1, const std::vector<float> &fn2,
                               const std::vector<float> &qn,  const std::vector<float> &kn,
                               const std::vector<float> &w_qkv, const std::vector<float> &w_out,
                               const std::vector<float> &w_w1,  const std::vector<float> &w_w3,
                               const std::vector<float> &w_w2) {
        unload();
        if (heads * hd != dim) return false;
        if (an1.size() != dim || an2.size() != dim || fn1.size() != dim || fn2.size() != dim ||
            qn.size() != hd || kn.size() != hd) {
            return false;
        }
        auto pack_mat = [](const std::vector<float> &src, uint32_t out_f, uint32_t in_f, HostFp16Matrix &dst) -> bool {
            const size_t n = static_cast<size_t>(out_f) * in_f;
            if (src.size() != n) return false;
            dst.out_features = out_f;
            dst.in_features  = in_f;
            dst.source_pol   = HF_POLICY_SAFE_FP16;
            dst.w_f16.resize(n);
            hotpath_v5p2::fp32_to_fp16_neon(src.data(), dst.w_f16.data(), n);
            dst.orig_dma_bytes_saved = n * sizeof(uint16_t);
            return true;
        };
        dim_ = dim; heads_ = heads; hd_ = hd; ffn_h_ = ffn_h;
        an1_ = an1; an2_ = an2; fn1_ = fn1; fn2_ = fn2; qn_ = qn; kn_ = kn;
        if (!pack_mat(w_qkv, 3u * dim, dim,   m_qkv_) ||
            !pack_mat(w_out, dim,      dim,   m_out_) ||
            !pack_mat(w_w1,  ffn_h,    dim,   m_w1_)  ||
            !pack_mat(w_w3,  ffn_h,    dim,   m_w3_)  ||
            !pack_mat(w_w2,  dim,      ffn_h, m_w2_)) {
            unload();
            return false;
        }
        loaded_ = true;
        return true;
    }

    bool forward(std::vector<float> &x_inout, uint32_t M, const float *pe_cs,
                 double *elapsed_ms_out = nullptr) const {
        if (!loaded_ || !pe_cs || M == 0u || x_inout.size() != static_cast<size_t>(M) * dim_) {
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();

        act_scratch_.resize(static_cast<size_t>(M) * dim_);
        {
            const uint32_t nth = std::min<uint32_t>(bnd_math::CrHostThreadPool::instance().num_threads(),
                                                    std::max<uint32_t>(1u, M / 4u));
            bnd_math::CrHostThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
                const uint32_t r0 = (M * tid) / eff;
                const uint32_t r1 = (M * (tid + 1u)) / eff;
                for (uint32_t r = r0; r < r1; ++r) {
                    hotpath_v5p2::rms_norm_row_f32_neon(x_inout.data() + static_cast<size_t>(r) * dim_,
                                                        an1_.data(),
                                                        act_scratch_.data() + static_cast<size_t>(r) * dim_,
                                                        dim_, 1e-5f);
                }
            });
        }

        qkv_scratch_.resize(static_cast<size_t>(M) * 3u * dim_);
        bnd_math::linear_nt_f16w_mt(act_scratch_.data(), m_qkv_.w_f16.data(), qkv_scratch_.data(),
                                    M, 3u * dim_, dim_);

        attn_o_scratch_.resize(static_cast<size_t>(M) * dim_);
        bnd_math::cr_qkv_norm_rope_attn_mt(qkv_scratch_.data(), qn_.data(), kn_.data(),
                                           pe_cs, attn_o_scratch_.data(), M, heads_, hd_, 1e-6f);

        branch_scratch_.resize(static_cast<size_t>(M) * dim_);
        bnd_math::linear_nt_f16w_mt(attn_o_scratch_.data(), m_out_.w_f16.data(), branch_scratch_.data(),
                                    M, dim_, dim_);

        bnd_math::cr_postnorm_res_add_mt(branch_scratch_.data(), x_inout.data(), an2_.data(),
                                         act_scratch_.data(), fn1_.data(), M, dim_, 1e-5f);

        mid_scratch_.resize(static_cast<size_t>(M) * ffn_h_);
        bnd_math::ffn_swiglu_f16w_mt(act_scratch_.data(), m_w1_.w_f16.data(), m_w3_.w_f16.data(),
                                     mid_scratch_.data(), M, ffn_h_, dim_);

        bnd_math::linear_nt_f16w_mt(mid_scratch_.data(), m_w2_.w_f16.data(), branch_scratch_.data(),
                                    M, dim_, ffn_h_);

        bnd_math::cr_postnorm_res_add_mt(branch_scratch_.data(), x_inout.data(), fn2_.data(),
                                         nullptr, nullptr, M, dim_, 1e-5f);

        if (elapsed_ms_out) {
            *elapsed_ms_out = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
        return true;
    }

    void unload() {
        loaded_ = false;
        prefix_.clear();
        m_qkv_.release(); m_out_.release(); m_w1_.release(); m_w3_.release(); m_w2_.release();
        an1_.clear(); an2_.clear(); fn1_.clear(); fn2_.clear(); qn_.clear(); kn_.clear();
        act_scratch_.clear(); qkv_scratch_.clear(); attn_o_scratch_.clear();
        branch_scratch_.clear(); mid_scratch_.clear();
    }

    bool   is_loaded() const         { return loaded_; }
    size_t cdsp_va_bytes() const     { return 0u; }
    size_t host_ram_bytes() const {
        return m_qkv_.host_ram_bytes() + m_out_.host_ram_bytes() +
               m_w1_.host_ram_bytes()  + m_w3_.host_ram_bytes()  + m_w2_.host_ram_bytes() +
               (an1_.size() + an2_.size() + fn1_.size() + fn2_.size() + qn_.size() + kn_.size()) * sizeof(float);
    }
    size_t cdsp_va_saved_bytes() const {
        return m_qkv_.orig_dma_bytes_saved + m_out_.orig_dma_bytes_saved +
               m_w1_.orig_dma_bytes_saved  + m_w3_.orig_dma_bytes_saved  + m_w2_.orig_dma_bytes_saved +
               (qn_.size() + kn_.size()) * sizeof(float);
    }

private:
    bool load_from_loader(const HfModelLoader &loader, const std::string &block_prefix,
                          std::string *err_out, uint32_t dim, uint32_t heads, uint32_t hd, uint32_t ffn_h) {
        unload();
        if (heads * hd != dim) {
            if (err_out) *err_out = "Invalid cr host dims";
            return false;
        }
        prefix_ = block_prefix;
        dim_ = dim; heads_ = heads; hd_ = hd; ffn_h_ = ffn_h;
        if (!loader.read_f32(prefix_ + ".attention_norm1.weight", an1_) ||
            !loader.read_f32(prefix_ + ".attention_norm2.weight", an2_) ||
            !loader.read_f32(prefix_ + ".ffn_norm1.weight",       fn1_) ||
            !loader.read_f32(prefix_ + ".ffn_norm2.weight",       fn2_) ||
            !loader.read_f32(prefix_ + ".attention.q_norm.weight", qn_) ||
            !loader.read_f32(prefix_ + ".attention.k_norm.weight", kn_)) {
            if (err_out) *err_out = "Missing norm weights in host cr block: " + prefix_;
            unload();
            return false;
        }
        if (!loader.load_matrix_host_fp16(prefix_ + ".attention.qkv",   3u * dim, dim,   HF_POLICY_SAFE_FP16, m_qkv_, err_out) ||
            !loader.load_matrix_host_fp16(prefix_ + ".attention.out",   dim,      dim,   HF_POLICY_SAFE_FP16, m_out_, err_out) ||
            !loader.load_matrix_host_fp16(prefix_ + ".feed_forward.w1", ffn_h,    dim,   HF_POLICY_SAFE_FP16, m_w1_,  err_out) ||
            !loader.load_matrix_host_fp16(prefix_ + ".feed_forward.w3", ffn_h,    dim,   HF_POLICY_SAFE_FP16, m_w3_,  err_out) ||
            !loader.load_matrix_host_fp16(prefix_ + ".feed_forward.w2", dim,      ffn_h, HF_POLICY_SAFE_FP16, m_w2_,  err_out)) {
            unload();
            return false;
        }
        loaded_ = true;
        return true;
    }

    bool             loaded_ = false;
    std::string      prefix_;
    uint32_t         dim_    = kDefaultDim;
    uint32_t         heads_  = kDefaultHeads;
    uint32_t         hd_     = kDefaultHD;
    uint32_t         ffn_h_  = kDefaultFfnH;
    std::vector<float> an1_, an2_, fn1_, fn2_, qn_, kn_;
    HostFp16Matrix   m_qkv_, m_out_, m_w1_, m_w3_, m_w2_;
    mutable std::vector<float> act_scratch_, qkv_scratch_, attn_o_scratch_, branch_scratch_, mid_scratch_;
};

class ImgGenContextRefinerHost {
public:
    static constexpr uint32_t kDim = 3840u;

    bool load_pair(const std::string &blk0_st_path, const std::string &blk1_st_path,
                   std::string *err_out = nullptr) {
        unload();
        if (!cr0_.load(blk0_st_path, "context_refiner.0", err_out)) { unload(); return false; }
        if (!cr1_.load(blk1_st_path, "context_refiner.1", err_out)) { unload(); return false; }
        loaded_ = true;
        return true;
    }

    bool load_from_dir(const std::string &weights_dir, std::string *err_out = nullptr) {
        auto resolve = [&](const std::string &fname) -> std::string {
            const std::string p1 = weights_dir + "/" + fname;
            if (std::ifstream(p1).good()) return p1;
            const std::string p2 = weights_dir + "/shards/" + fname;
            if (std::ifstream(p2).good()) return p2;
            return p1;
        };
        return load_pair(resolve("blk_00.safetensors"), resolve("blk_01.safetensors"), err_out);
    }

    void unload() {
        loaded_ = false;
        cr0_.unload();
        cr1_.unload();
        clear_cache();
    }

    bool   is_loaded() const           { return loaded_; }
    size_t cdsp_va_bytes() const       { return 0u; }
    size_t host_ram_bytes() const      { return cr0_.host_ram_bytes() + cr1_.host_ram_bytes(); }
    size_t cdsp_va_saved_bytes() const { return cr0_.cdsp_va_saved_bytes() + cr1_.cdsp_va_saved_bytes(); }

    CrHostVaSavingsSummary va_savings_summary() const {
        CrHostVaSavingsSummary s{};
        s.cr_host_cpu_enabled = default_cr_host_cpu();
        s.blocks_offloaded    = loaded_ ? 2u : 0u;
        s.matrices_offloaded  = loaded_ ? 10u : 0u;
        s.cdsp_va_saved_bytes = cdsp_va_saved_bytes();
        s.host_ram_bytes      = host_ram_bytes();
        return s;
    }

    void set_cache_enabled(bool en) {
        std::lock_guard<std::mutex> lk(cache_mu_);
        cache_enabled_ = en;
    }
    void clear_cache() {
        std::lock_guard<std::mutex> lk(cache_mu_);
        cache_.clear();
    }

    bool forward(const float *cap_in, uint32_t n_txt_pad, const float *pe_cs,
                 std::vector<float> &txt_ref_out,
                 double *elapsed_ms_out = nullptr,
                 bool *cache_hit_out = nullptr) const {
        if (cache_hit_out) *cache_hit_out = false;
        if (!loaded_ || !cap_in || !pe_cs || n_txt_pad == 0u) return false;

        const size_t n_el = static_cast<size_t>(n_txt_pad) * kDim;
        const uint64_t h_cap = fnv1a_64(cap_in, n_el * sizeof(float));
        const uint64_t h_pe  = fnv1a_64(pe_cs, static_cast<size_t>(n_txt_pad) * 128u * sizeof(float));
        const uint64_t key   = h_cap ^ (h_pe * 0x9E3779B97F4A7C15ULL) ^ static_cast<uint64_t>(n_txt_pad);

        if (cache_enabled_) {
            std::lock_guard<std::mutex> lk(cache_mu_);
            for (size_t i = 0u; i < cache_.size(); ++i) {
                if (cache_[i].key == key && cache_[i].n_txt_pad == n_txt_pad) {
                    txt_ref_out = cache_[i].txt_ref;
                    if (elapsed_ms_out) *elapsed_ms_out = 0.0;
                    if (cache_hit_out)  *cache_hit_out  = true;
                    return true;
                }
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        txt_ref_out.assign(cap_in, cap_in + n_el);
        if (!cr0_.forward(txt_ref_out, n_txt_pad, pe_cs, nullptr) ||
            !cr1_.forward(txt_ref_out, n_txt_pad, pe_cs, nullptr)) {
            return false;
        }
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (elapsed_ms_out) *elapsed_ms_out = ms;

        if (cache_enabled_) {
            std::lock_guard<std::mutex> lk(cache_mu_);
            if (cache_.size() >= kMaxCacheEntries) cache_.erase(cache_.begin());
            cache_.push_back(CacheEntry{key, n_txt_pad, txt_ref_out});
        }
        return true;
    }

    const ImgGenContextRefinerBlockHost &block0() const { return cr0_; }
    const ImgGenContextRefinerBlockHost &block1() const { return cr1_; }

private:
    static constexpr size_t kMaxCacheEntries = 8u;
    struct CacheEntry {
        uint64_t           key       = 0u;
        uint32_t           n_txt_pad = 0u;
        std::vector<float> txt_ref;
    };

    bool                                loaded_ = false;
    ImgGenContextRefinerBlockHost       cr0_;
    ImgGenContextRefinerBlockHost       cr1_;
    mutable std::mutex                  cache_mu_;
    bool                                cache_enabled_ = true;
    mutable std::vector<CacheEntry>     cache_;
};

class ImgGenFinalLayer {
public:
    static constexpr uint32_t kHiddenDim = 3840u;
    static constexpr uint32_t kPatchDim  = 64u;

    bool load(const std::string &st_path, std::string *err_out = nullptr) {
        SafetensorsFile sf;
        if (!sf.open(st_path, err_out)) return false;
        if (!sf.read_tensor_f32("final_layer.adaLN_modulation.1.weight", ada_w_) ||
            !sf.read_tensor_f32("final_layer.adaLN_modulation.1.bias",   ada_b_) ||
            !sf.read_tensor_f32("final_layer.linear.weight",             lin_w_) ||
            !sf.read_tensor_f32("final_layer.linear.bias",               lin_b_)) {
            if (err_out) *err_out = "Missing required final_layer tensor in " + st_path;
            return false;
        }
        scale_scratch_.resize(kHiddenDim);
        loaded_ = true;
        return true;
    }

    bool is_loaded() const { return loaded_; }

    bool forward_raw(const float *x_img, uint32_t n_img, const std::vector<float> &t_emb,
                     std::vector<float> &raw_m64_out) const {
        if (!loaded_ || !x_img || n_img == 0u || t_emb.size() != 256u) return false;
        if (scale_scratch_.size() < kHiddenDim) scale_scratch_.resize(kHiddenDim);
        hotpath_v5p2::final_layer_adaln_silu_linear_neon(
            t_emb.data(), ada_w_.data(), ada_b_.data(), scale_scratch_.data(), kHiddenDim, 256u);

        raw_m64_out.resize(static_cast<size_t>(n_img) * kPatchDim);
        const float *sc_ptr = scale_scratch_.data();
        const float *lw_ptr = lin_w_.data();
        const float *lb_ptr = lin_b_.data();
        float       *ro_ptr = raw_m64_out.data();

        const uint32_t nth = std::min<uint32_t>(
            bnd_math::BoundaryThreadPool::instance().num_threads(),
            std::max<uint32_t>(1u, n_img / 16u));
        bnd_math::BoundaryThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
            const uint32_t r0 = (n_img * tid) / eff;
            const uint32_t r1 = (n_img * (tid + 1u)) / eff;

            alignas(64) float tile_mod[4u * kHiddenDim];
            uint32_t r = r0;
            while (r < r1) {
                const uint32_t cnt = std::min<uint32_t>(4u, r1 - r);
                for (uint32_t k = 0u; k < cnt; ++k) {
                    hotpath_v5p2::layer_norm_no_affine_mod_row_neon(
                        x_img + static_cast<size_t>(r + k) * kHiddenDim, sc_ptr,
                        tile_mod + static_cast<size_t>(k) * kHiddenDim, kHiddenDim, 1e-6f);
                }
                hotpath_v5p2::linear_nt_4x4_f32_neon(tile_mod, lw_ptr, lb_ptr,
                                                     ro_ptr + static_cast<size_t>(r) * kPatchDim,
                                                     0u, cnt, kPatchDim, kHiddenDim);
                r += cnt;
            }
        });
        return true;
    }

    static void unpatchify_neg(const float *raw_m64, uint32_t h_lat, uint32_t w_lat,
                               std::vector<float> &vel_nchw_out) {
        const uint32_t C = 16u, p = 2u;
        const uint32_t h_len = h_lat / p, w_len = w_lat / p;
        vel_nchw_out.resize(static_cast<size_t>(C) * h_lat * w_lat);
        for (uint32_t py = 0u; py < h_len; ++py) {
            for (uint32_t px = 0u; px < w_len; ++px) {
                const float *src = raw_m64 + static_cast<size_t>(py * w_len + px) * kPatchDim;
                for (uint32_t dy = 0u; dy < p; ++dy) {
                    for (uint32_t dx = 0u; dx < p; ++dx) {
                        const uint32_t y  = py * p + dy;
                        const uint32_t xx = px * p + dx;
                        for (uint32_t c = 0u; c < C; ++c) {
                            vel_nchw_out[(static_cast<size_t>(c) * h_lat + y) * w_lat + xx] =
                                -src[(dy * p + dx) * C + c];
                        }
                    }
                }
            }
        }
    }

    bool forward_to_velocity(const float *x_img, uint32_t h_lat, uint32_t w_lat,
                             const std::vector<float> &t_emb,
                             std::vector<float> &vel_nchw_out) const {
        if (!loaded_ || !x_img || (h_lat % 2u) != 0u || (w_lat % 2u) != 0u || t_emb.size() != 256u) return false;
        const uint32_t C = 16u, p = 2u;
        const uint32_t h_len = h_lat / p, w_len = w_lat / p;
        const uint32_t n_img = h_len * w_len;

        if (scale_scratch_.size() < kHiddenDim) scale_scratch_.resize(kHiddenDim);
        hotpath_v5p2::final_layer_adaln_silu_linear_neon(
            t_emb.data(), ada_w_.data(), ada_b_.data(), scale_scratch_.data(), kHiddenDim, 256u);

        vel_nchw_out.resize(static_cast<size_t>(C) * h_lat * w_lat);
        const float *sc_ptr = scale_scratch_.data();
        const float *lw_ptr = lin_w_.data();
        const float *lb_ptr = lin_b_.data();
        float       *vo_ptr = vel_nchw_out.data();

        const uint32_t nth = std::min<uint32_t>(
            bnd_math::BoundaryThreadPool::instance().num_threads(),
            std::max<uint32_t>(1u, n_img / 16u));
        bnd_math::BoundaryThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
            const uint32_t r0 = (n_img * tid) / eff;
            const uint32_t r1 = (n_img * (tid + 1u)) / eff;
            hotpath_v5p2::final_layer_tile_range_neon(
                x_img, h_lat, w_lat, sc_ptr, lw_ptr, lb_ptr, vo_ptr, r0, r1, kHiddenDim);
        });
        return true;
    }

    bool forward_to_velocity_bf16(const uint16_t *x_img_bf16, uint32_t h_lat, uint32_t w_lat,
                                  const std::vector<float> &t_emb,
                                  std::vector<float> &vel_nchw_out) const {
        if (!loaded_ || !x_img_bf16 || (h_lat % 2u) != 0u || (w_lat % 2u) != 0u || t_emb.size() != 256u) return false;
        const uint32_t C = 16u, p = 2u;
        const uint32_t h_len = h_lat / p, w_len = w_lat / p;
        const uint32_t n_img = h_len * w_len;

        if (scale_scratch_.size() < kHiddenDim) scale_scratch_.resize(kHiddenDim);
        hotpath_v5p2::final_layer_adaln_silu_linear_neon(
            t_emb.data(), ada_w_.data(), ada_b_.data(), scale_scratch_.data(), kHiddenDim, 256u);

        vel_nchw_out.resize(static_cast<size_t>(C) * h_lat * w_lat);
        const float *sc_ptr = scale_scratch_.data();
        const float *lw_ptr = lin_w_.data();
        const float *lb_ptr = lin_b_.data();
        float       *vo_ptr = vel_nchw_out.data();

        const uint32_t nth = std::min<uint32_t>(
            bnd_math::BoundaryThreadPool::instance().num_threads(),
            std::max<uint32_t>(1u, n_img / 16u));
        bnd_math::BoundaryThreadPool::instance().parallel_run(nth, [&](uint32_t tid, uint32_t eff) {
            const uint32_t r0 = (n_img * tid) / eff;
            const uint32_t r1 = (n_img * (tid + 1u)) / eff;
            hotpath_v5p2::final_layer_tile_range_bf16_neon(
                x_img_bf16, h_lat, w_lat, sc_ptr, lw_ptr, lb_ptr, vo_ptr, r0, r1, kHiddenDim);
        });
        return true;
    }

private:
    bool                       loaded_ = false;
    std::vector<float>         ada_w_, ada_b_, lin_w_, lin_b_;
    mutable std::vector<float> scale_scratch_;
};

namespace img_io {

inline uint32_t crc32_ieee(const uint8_t *data, size_t len, uint32_t init = 0u) {
    static const std::array<uint32_t, 256> tbl = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = ~init;
    for (size_t i = 0u; i < len; ++i) c = tbl[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

inline void append_be32(std::vector<uint8_t> &v, uint32_t x) {
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >>  8) & 0xFFu));
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
}

inline void append_png_chunk(std::vector<uint8_t> &out, const char type[4],
                             const uint8_t *data, size_t len) {
    append_be32(out, static_cast<uint32_t>(len));
    const size_t tpos = out.size();
    out.insert(out.end(), type, type + 4);
    if (len > 0u) out.insert(out.end(), data, data + len);
    const uint32_t crc = crc32_ieee(out.data() + tpos, 4u + len);
    append_be32(out, crc);
}

inline bool write_rgb_u8_ppm(const std::string &path, uint32_t width, uint32_t height,
                             const uint8_t *rgb_hwc) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const std::string hdr = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    f.write(reinterpret_cast<const char *>(rgb_hwc),
            static_cast<std::streamsize>(static_cast<size_t>(width) * height * 3u));
    return static_cast<bool>(f);
}

inline bool write_rgb_u8_png(const std::string &path, uint32_t width, uint32_t height,
                             const uint8_t *rgb_hwc) {
    const size_t stride = static_cast<size_t>(width) * 3u;
    const size_t raw_len = static_cast<size_t>(height) * (1u + stride);
    std::vector<uint8_t> raw(raw_len);
    for (uint32_t y = 0u; y < height; ++y) {
        uint8_t *dst = raw.data() + static_cast<size_t>(y) * (1u + stride);
        dst[0] = 0u;
        std::memcpy(dst + 1u, rgb_hwc + static_cast<size_t>(y) * stride, stride);
    }

    uint32_t s1 = 1u, s2 = 0u;
    for (size_t i = 0u; i < raw_len; ++i) {
        s1 = (s1 + raw[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    const uint32_t adler = (s2 << 16) | s1;

    std::vector<uint8_t> zbuf;
    zbuf.reserve(raw_len + (raw_len / 65535u + 2u) * 5u + 16u);
    zbuf.push_back(0x78u);
    zbuf.push_back(0x01u);
    size_t off = 0u;
    while (off < raw_len) {
        const size_t blk = std::min<size_t>(65535u, raw_len - off);
        const uint8_t bfinal = (off + blk >= raw_len) ? 1u : 0u;
        const uint16_t l16  = static_cast<uint16_t>(blk);
        const uint16_t nl16 = static_cast<uint16_t>(~l16);
        zbuf.push_back(bfinal);
        zbuf.push_back(static_cast<uint8_t>(l16 & 0xFFu));
        zbuf.push_back(static_cast<uint8_t>((l16 >> 8) & 0xFFu));
        zbuf.push_back(static_cast<uint8_t>(nl16 & 0xFFu));
        zbuf.push_back(static_cast<uint8_t>((nl16 >> 8) & 0xFFu));
        zbuf.insert(zbuf.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                    raw.begin() + static_cast<std::ptrdiff_t>(off + blk));
        off += blk;
    }
    append_be32(zbuf, adler);

    static constexpr uint8_t kPngSig[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    std::vector<uint8_t> png;
    png.reserve(zbuf.size() + 128u);
    png.insert(png.end(), kPngSig, kPngSig + 8);

    std::vector<uint8_t> ihdr;
    append_be32(ihdr, width);
    append_be32(ihdr, height);
    ihdr.push_back(8u);
    ihdr.push_back(2u);
    ihdr.push_back(0u);
    ihdr.push_back(0u);
    ihdr.push_back(0u);
    append_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    append_png_chunk(png, "IDAT", zbuf.data(), zbuf.size());
    append_png_chunk(png, "IEND", nullptr, 0u);

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char *>(png.data()), static_cast<std::streamsize>(png.size()));
    return static_cast<bool>(f);
}

}

}

#endif
